// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Extend [object_store::ObjectStore] functionalities

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::io::ErrorKind;
use std::ops::Range;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::pin::Pin;
use std::str::FromStr;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use ::tracing::{Span, field::Empty, instrument};
use bytes::Bytes;
use chrono::{DateTime, Utc};
use futures::{FutureExt, Stream};
use futures::{StreamExt, TryStreamExt, future, stream::BoxStream};
use lance_core::deepsize::DeepSizeOf;
use lance_core::error::LanceOptionExt;
use lance_core::utils::parse::{parse_env_as_bool, str_is_truthy};
use lance_derive::async_trait;
use list_retry::ListRetryStream;
use object_store::DynObjectStore;
use object_store::ObjectStoreExt as OSObjectStoreExt;
#[cfg(feature = "aws")]
use object_store::aws::AwsCredentialProvider;
use object_store::list::PaginatedListStore;
#[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
use object_store::{ClientOptions, HeaderMap, HeaderValue};
use object_store::{
    ListResult, ObjectMeta, ObjectStore as OSObjectStore, PutMode, PutOptions, PutPayload,
    path::Path,
};
use providers::local::FileStoreProvider;
use providers::memory::MemoryStoreProvider;
use tokio::io::AsyncWriteExt;
use url::Url;

use super::local::LocalObjectReader;
#[cfg(target_os = "linux")]
use crate::direct::DirectObjectReader;
#[cfg(target_os = "linux")]
use crate::uring::{UringCurrentThreadReader, UringReader};
pub mod copy_diagnostics;
#[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
pub(crate) mod dynamic_credentials;
#[cfg(any(
    feature = "oss",
    feature = "huggingface",
    feature = "tos",
    feature = "tencent"
))]
pub(crate) mod dynamic_opendal;
use copy_diagnostics::{CopyDiagnostics, CopyOperation, CopyOperationObserver};
#[cfg(any(feature = "aws", feature = "gcp"))]
mod directory_markers;
pub(crate) mod hf_throttle;
mod list_retry;
mod local_mount;
#[doc(hidden)]
pub use local_mount::supports_local_manifest_lock;
#[cfg(unix)]
mod local_mutation;
#[cfg(unix)]
pub use local_mutation::LocalFileMutation;
mod local_staging;
#[cfg(feature = "metrics")]
pub mod metrics;
#[cfg(any(
    feature = "aws",
    feature = "gcp",
    feature = "azure",
    feature = "oss",
    feature = "tencent",
    feature = "huggingface",
    feature = "tos",
    feature = "goosefs",
))]
pub(crate) mod opendal_store;
pub mod providers;
pub(crate) mod read_dir;
pub mod storage_options;
#[cfg(all(
    test,
    any(
        feature = "aws",
        feature = "azure",
        feature = "gcp",
        feature = "oss",
        feature = "huggingface",
        feature = "tos",
        feature = "tencent",
    )
))]
pub(crate) mod test_utils;
pub mod throttle;
mod tracing;
use crate::object_reader::SmallReader;
use crate::object_writer::{LocalWriter, WriteResult};
use crate::scheduler::{SCHEDULER_ERROR_MODE_STORAGE_OPTION, SchedulerErrorMode};
use crate::traits::{Writer, copy_reader_with_progress};
use crate::utils::tracking_store::{IOTracker, IoStats};
use crate::{object_reader::CloudObjectReader, object_writer::ObjectWriter, traits::Reader};
use lance_core::{Error, Result};
use local_staging::{LocalStagingPaths, remove_local_staging_file};

/// The OpenDAL adapter decoded these filenames for directory display.
#[derive(Clone)]
struct DecodedFileNames {
    encode_for_read: bool,
}

/// Keep body retries at the reader boundary, where response metadata is checked.
#[derive(Clone)]
pub(crate) struct SnapshotGet;

/// Whether an ETag can identify one generation in a conditional read.
#[doc(hidden)]
pub fn strong_etag(etag: &str) -> bool {
    !etag.is_empty() && etag != "*" && !etag.starts_with("W/")
}

/// Rewrite the listed files of `dir` to locations that reopen them.
///
/// PrefixStore may have removed only part of the displayed parent, and file reads use the
/// directory that the caller passed to this store.
fn restore_file_locations(result: &mut ListResult, dir: &Path) {
    let Some(names) = result.extensions.remove::<DecodedFileNames>() else {
        return;
    };
    for file in &mut result.objects {
        if let Some(name) = file.location.parts().next_back() {
            file.location = if names.encode_for_read {
                dir.clone().join(name.as_ref())
            } else {
                dir.clone().join(name)
            };
        }
    }
}

// Local disks tend to do fine with a few threads
// Note: the number of threads here also impacts the number of files
// we need to read in some situations.  So keeping this at 8 keeps the
// RAM on our scanner down.
pub const DEFAULT_LOCAL_IO_PARALLELISM: usize = 8;
// Cloud disks often need many many threads to saturate the network
pub const DEFAULT_CLOUD_IO_PARALLELISM: usize = 64;

const LIST_MAX_RETRIES: usize = 5;

/// State observed for one bulk copy. Streamed byte counts advance after the
/// destination writer accepts a chunk, which may still be buffered locally.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum CopyEvent {
    /// Cumulative bytes accepted by the writer. Native copies report only the start.
    Transferring(u64),
    /// All input bytes have been accepted. The writer is about to shut down.
    Completing,
    /// The copy or shutdown returned. Destination size verification is pending.
    Validating,
    /// Destination size verification succeeded.
    Complete,
}

/// Optional per-operation diagnostics. Concurrent files have distinct destination paths.
/// Implementations should return promptly and keep file paths out of metric labels.
pub trait CopyObserver: Send + Sync {
    /// Receives ordered events for this destination and its expected size.
    fn observe(&self, destination: &Path, total_bytes: u64, event: CopyEvent);

    /// Optionally observe individual futures for this copy, including spawned upload
    /// tasks. Called once, before the source size is known. Capture the file and claim
    /// identity in the returned callback. Keep identifiers out of metric labels.
    fn operation_observer(
        &self,
        _source: &Path,
        _destination: &Path,
    ) -> Option<CopyOperationObserver> {
        None
    }
}

const SERVER_SIDE_COPY_ENABLED_ENV: &str = "LANCE_IO_SERVER_SIDE_COPY_ENABLED";

const DEFAULT_LOCAL_BLOCK_SIZE: usize = 4 * 1024; // 4KB block size
#[cfg(any(
    feature = "aws",
    feature = "gcp",
    feature = "azure",
    feature = "oss",
    feature = "tencent",
    feature = "huggingface",
    feature = "tos",
    feature = "goosefs",
))]
const DEFAULT_CLOUD_BLOCK_SIZE: usize = 64 * 1024; // 64KB block size

/// Minimum IOP size for `file+direct://` stores, so that a data page up to this
/// size is read as a single zero-copy read instead of being split.
///
/// A page is about as large as the arrays the writer hands a column: file
/// format 2.0 splits them at `max_page_bytes` (32 MiB by default), while
/// 2.1 and later produced 64 MiB pages from 64 MiB write batches. 64 MiB covers
/// what we observed; larger pages are split as on any other store.
pub const DIRECT_IO_MIN_IOP_SIZE: u64 = 64 * 1024 * 1024;

pub static DEFAULT_MAX_IOP_SIZE: std::sync::LazyLock<u64> = std::sync::LazyLock::new(|| {
    std::env::var("LANCE_MAX_IOP_SIZE")
        .map(|val| val.parse().unwrap())
        .unwrap_or(16 * 1024 * 1024)
});

pub const DEFAULT_DOWNLOAD_RETRY_COUNT: usize = 3;

/// Storage option that sets the registry-wide minimum prune threshold of the
/// object store cache; see [`StorageOptions::object_store_cache_prune_threshold`].
pub const OBJECT_STORE_CACHE_PRUNE_THRESHOLD_OPTION: &str = "object_store_cache_prune_threshold";

#[derive(Debug)]
struct StreamCopyError {
    stage: &'static str,
    source_path: String,
    destination_path: String,
    source: Box<dyn std::error::Error + Send + Sync>,
}

impl std::fmt::Display for StreamCopyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "multipart_stream_copy failed during {} from {} to {}: {}",
            self.stage, self.source_path, self.destination_path, self.source
        )
    }
}

impl std::error::Error for StreamCopyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.source.as_ref())
    }
}

fn stream_copy_error(
    stage: &'static str,
    source_path: &Path,
    destination_path: &Path,
    source: impl std::error::Error + Send + Sync + 'static,
) -> Error {
    Error::io_source(Box::new(StreamCopyError {
        stage,
        source_path: source_path.to_string(),
        destination_path: destination_path.to_string(),
        source: Box::new(source),
    }))
}

pub use providers::{CommitHandlerType, ObjectStoreProvider, ObjectStoreRegistry};
pub use read_dir::ReadDirOptions;
pub use storage_options::{
    BASE_SCOPED_OPTION_PREFIX, BaseScopedStorageOptionsProvider, EXPIRES_AT_MILLIS_KEY,
    LanceNamespaceStorageOptionsProvider, REFRESH_OFFSET_MILLIS_KEY, StorageOptionsAccessor,
    StorageOptionsProvider, has_base_scoped_options, parse_base_scoped_key,
    resolve_base_scoped_options,
};

#[async_trait]
pub trait ObjectStoreExt {
    /// Returns true if the file exists.
    async fn exists(&self, path: &Path) -> Result<bool>;

    /// Read all files (start from base directory) recursively
    ///
    /// unmodified_since can be specified to only return files that have not been modified since the given time.
    fn read_dir_all<'a, 'b>(
        &'a self,
        dir_path: impl Into<&'b Path> + Send,
        unmodified_since: Option<DateTime<Utc>>,
    ) -> BoxStream<'a, Result<ObjectMeta>>;
}

#[async_trait]
pub(super) trait LocalDirOperations: std::fmt::Debug + Send + Sync {
    fn directory_to_filesystem(&self, path: &Path) -> Result<PathBuf>;
    async fn remove_dir_all(&self, path: &Path) -> Result<()>;
    async fn canonicalize(&self, path: &Path) -> Result<Option<PathBuf>>;
}

pub(crate) fn canonicalize_local_io_result(
    result: std::io::Result<PathBuf>,
) -> Result<Option<PathBuf>> {
    match result {
        Ok(path) => Ok(Some(path)),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

/// A permission denial returned by a backend deleting one specific object.
/// Bulk request errors must never be wrapped in this type.
#[doc(hidden)]
#[derive(Debug)]
pub struct DeletePermissionDenied(object_store::Error);

impl std::fmt::Display for DeletePermissionDenied {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

impl std::error::Error for DeletePermissionDenied {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.0)
    }
}

fn delete_permission_denied(location: &Path, error: object_store::Error) -> object_store::Error {
    object_store::Error::PermissionDenied {
        path: location.to_string(),
        source: Box::new(DeletePermissionDenied(error)),
    }
}

/// Preserve "already gone" across the stream's error type.
///
/// An absent staging file is the outcome the caller wanted, but the generic
/// [`Error`]-to-[`object_store::Error`] conversion erases that, so report it as
/// [`object_store::Error::NotFound`] with the location the caller asked to delete.
fn staging_delete_error(location: &Path, error: Error) -> object_store::Error {
    if error.is_not_found() {
        object_store::Error::NotFound {
            path: location.to_string(),
            source: Box::new(error),
        }
    } else {
        error.into()
    }
}

#[async_trait]
impl<O: OSObjectStore + ?Sized> ObjectStoreExt for O {
    fn read_dir_all<'a, 'b>(
        &'a self,
        dir_path: impl Into<&'b Path> + Send,
        unmodified_since: Option<DateTime<Utc>>,
    ) -> BoxStream<'a, Result<ObjectMeta>> {
        let output = self.list(Some(dir_path.into())).map_err(|e| e.into());
        if let Some(unmodified_since_val) = unmodified_since {
            output
                .try_filter(move |file| future::ready(file.last_modified <= unmodified_since_val))
                .boxed()
        } else {
            output.boxed()
        }
    }

    async fn exists(&self, path: &Path) -> Result<bool> {
        match self.head(path).await {
            Ok(_) => Ok(true),
            Err(object_store::Error::NotFound { path: _, source: _ }) => Ok(false),
            Err(e) => Err(e.into()),
        }
    }
}

struct ExternalBlobStore {
    inner: Arc<dyn OSObjectStore>,
    view: std::sync::Mutex<std::sync::Weak<ObjectStore>>,
}

impl ExternalBlobStore {
    fn new(inner: Arc<dyn OSObjectStore>) -> Self {
        Self {
            inner,
            view: Default::default(),
        }
    }
}

impl Clone for ExternalBlobStore {
    fn clone(&self) -> Self {
        // A cloned ObjectStore is a separate binding and must derive its own view.
        Self::new(self.inner.clone())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MutationBackend {
    Local {
        external_tag_coordination: bool,
    },
    ETag,
    Memory,
    // Requires Lance's transport: a custom connector could replay a write below the SDK guard.
    #[cfg(any(feature = "gcp", feature = "azure"))]
    SinglePutGeneration {
        use_version_id: bool,
    },
    #[cfg(feature = "aws")]
    OpenDalS3,
}

/// Wraps [ObjectStore](object_store::ObjectStore)
#[derive(Clone)]
pub struct ObjectStore {
    // Inner object store
    pub inner: Arc<dyn OSObjectStore>,
    // The same physical store with external-blob wrapping rules.
    external_blob_inner: Option<ExternalBlobStore>,
    // Keep the registry's weak binding alive while only an external view is held.
    _external_blob_origin: Option<Arc<Self>>,
    // A capability belongs to the selected physical backend. Public callers
    // can replace `inner` on a clone, in which case the capability no longer applies.
    mutation_backend: Option<(MutationBackend, std::sync::Weak<dyn OSObjectStore>)>,
    // Set by the provider that constructs the OpenDAL adapter. Keep it bound
    // to the inner store so a caller replacing `inner` cannot inherit it.
    opendal_path_encoding: Option<std::sync::Weak<dyn OSObjectStore>>,
    // Bind the provider's commit policy to the selected inner store as well.
    commit_handler_type: Option<(CommitHandlerType, std::sync::Weak<dyn OSObjectStore>)>,
    // Preserve provenance through known store layers. A custom provider can
    // replace `inner` directly without clearing the native S3 lister.
    native_s3_lister_backend: Option<std::sync::Weak<dyn OSObjectStore>>,
    // Set when constructed by a built-in physical provider; cleared if `inner` is replaced.
    builtin_physical_store: Option<(
        providers::BuiltinPhysicalStoreKind,
        std::sync::Weak<dyn OSObjectStore>,
    )>,
    // Provider-owned native directory operations for rooted local stores.
    local_dir_operations: Option<Arc<dyn LocalDirOperations>>,
    // A delete-only view of marker keys, bound to the selected physical store.
    // It passes through the same wrappers as file operations.
    directory_store: Option<(Arc<dyn OSObjectStore>, std::sync::Weak<dyn OSObjectStore>)>,
    // Whether local writes sync file data and directory entries before returning.
    local_fsync: bool,
    scheme: String,
    block_size: usize,
    has_explicit_block_size: bool,
    max_iop_size: u64,
    /// Whether to use constant size upload parts for multipart uploads. This
    /// is only necessary for Cloudflare R2.
    pub use_constant_size_upload_parts: bool,
    /// Whether we can assume that the list of files is lexically ordered. This
    /// is true for object stores, but not for local filesystems.
    pub list_is_lexically_ordered: bool,
    io_parallelism: Arc<IoParallelism>,
    /// Number of times to retry a failed download
    download_retry_count: usize,
    /// Scheduler error handling validated at the store construction boundary.
    scheduler_error_mode: SchedulerErrorMode,
    /// IO tracker for monitoring read/write operations
    io_tracker: IOTracker,
    /// The datastore prefix that uniquely identifies this object store. It encodes information
    /// which usually cannot be found in the URL such as Azure account name. The prefix plus the
    /// path uniquely identifies any object inside the store.
    pub store_prefix: String,
    /// The backend's paginated listing API, when it has one. `None` means
    /// [`Self::read_dir_page`] has to list a directory in full to page through it.
    pub(crate) paginated_lister: Option<Arc<dyn PaginatedListStore>>,
}

#[derive(Debug)]
struct IoParallelism {
    default: usize,
    environment: Option<usize>,
    // Shared by clones so an existing reader's limit cannot be changed later.
    // None preserves transport-specific defaults (notably io_uring's).
    configured: OnceLock<Option<usize>>,
}

impl IoParallelism {
    fn override_value(&self) -> Option<usize> {
        *self.configured.get_or_init(|| self.environment)
    }
}

// Hand-written because `PaginatedListStore` is not `Debug`.
impl std::fmt::Debug for ObjectStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ObjectStore")
            .field("inner", &self.inner)
            .field("scheme", &self.scheme)
            .field("local_fsync", &self.local_fsync)
            .field("block_size", &self.block_size)
            .field("max_iop_size", &self.max_iop_size)
            .field(
                "use_constant_size_upload_parts",
                &self.use_constant_size_upload_parts,
            )
            .field("list_is_lexically_ordered", &self.list_is_lexically_ordered)
            .field("io_parallelism", &self.io_parallelism)
            .field("download_retry_count", &self.download_retry_count)
            .field("io_tracker", &self.io_tracker)
            .field("store_prefix", &self.store_prefix)
            .field("paginated_lister", &self.paginated_lister.is_some())
            .field("commit_handler_type", &self.commit_handler_type())
            .finish()
    }
}

impl DeepSizeOf for ObjectStore {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        // We aren't counting `inner` here which is problematic but an ObjectStore
        // shouldn't be too big.  The only exception might be the write cache but, if
        // the writer cache has data, it means we're using it somewhere else that isn't
        // a cache and so that doesn't really count.
        self.scheme.deep_size_of_children(context) + self.block_size.deep_size_of_children(context)
    }
}

impl std::fmt::Display for ObjectStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ObjectStore({})", self.scheme)
    }
}

pub trait WrappingObjectStore: std::fmt::Debug + Send + Sync {
    /// Wrap an object store with additional functionality
    ///
    /// The store_prefix is a string which uniquely identifies the object
    /// store being wrapped.
    fn wrap(&self, store_prefix: &str, original: Arc<dyn OSObjectStore>) -> Arc<dyn OSObjectStore>;

    /// Wrap the provider's directory-removal view, when available.
    ///
    /// Lance uses the returned view for single-path deletes through
    /// [`OSObjectStore::delete_stream`]. The supplied view interprets each path
    /// as a directory marker and applies the provider's path encoding.
    ///
    /// The default calls [`Self::wrap`] so existing path rewrites, access checks,
    /// and metrics also apply to marker cleanup. For example, a mirror can use
    /// a directory-removal capability on its secondary and forward the primary
    /// delete through `directory_store`.
    fn wrap_directory_removal(
        &self,
        store_prefix: &str,
        directory_store: Arc<dyn OSObjectStore>,
    ) -> Arc<dyn OSObjectStore> {
        self.wrap(store_prefix, directory_store)
    }

    /// Wrap a store used to read mutable, externally owned blob payloads.
    ///
    /// The default retains `wrapped`, including authorization and observation.
    /// `original` is the external view before this wrapper; `wrapped` is after
    /// applying the regular wrapper to that view. Immutable caches should return
    /// `original`, or apply a cache with explicit freshness validation.
    /// Managed payloads continue through [`Self::wrap`].
    fn wrap_external_blob(
        &self,
        _store_prefix: &str,
        _original: Arc<dyn OSObjectStore>,
        wrapped: Arc<dyn OSObjectStore>,
    ) -> Arc<dyn OSObjectStore> {
        wrapped
    }

    /// Apply a wrapper to the regular and external views of one physical store.
    /// Shared inputs are wrapped once. Chains preserve each component's policy.
    #[doc(hidden)]
    fn wrap_with_external_blobs(
        &self,
        store_prefix: &str,
        original: Arc<dyn OSObjectStore>,
        external: Arc<dyn OSObjectStore>,
    ) -> (Arc<dyn OSObjectStore>, Arc<dyn OSObjectStore>) {
        let wrapped = self.wrap(store_prefix, original.clone());
        let external_wrapped = if Arc::ptr_eq(&original, &external) {
            wrapped.clone()
        } else {
            self.wrap(store_prefix, external.clone())
        };
        let external = self.wrap_external_blob(store_prefix, external, external_wrapped);
        (wrapped, external)
    }

    /// Wrap the paginated listing API that goes with the store, if it has one.
    ///
    /// [`ObjectStore::read_dir_page`] pushes the page size and the resume position into
    /// [`PaginatedListStore`], which is a separate trait from [`OSObjectStore`] and so cannot
    /// be reached through the store [`Self::wrap`] returns. A listing that is pushed down
    /// therefore does not pass through [`Self::wrap`], and this is where a wrapper says what
    /// should happen instead:
    ///
    /// - `Some(lister)` keeps the pushdown, wrapping the lister or handing back the one
    ///   given. Right for a wrapper that observes rather than intercepts — metering, caching,
    ///   mirroring writes.
    /// - `None` gives up the pushdown, so listings go through [`Self::wrap`] as a full
    ///   directory read. Right for a wrapper that hides, rewrites or fails paths, which a
    ///   pushed-down listing would otherwise walk straight past.
    ///
    /// A wrapper that keeps the pushdown must leave the listing itself alone: setting
    /// [`offset`](object_store::list::PaginatedListOptions::offset) or changing the delimiter
    /// breaks paging, since `read_dir_page` reads one directory level and resumes by the token
    /// it got back.
    ///
    /// There is deliberately no default: getting this wrong is either a silent loss of speed
    /// or a silent loss of the wrapper, and neither announces itself.
    fn wrap_paginated(
        &self,
        store_prefix: &str,
        original: Arc<dyn PaginatedListStore>,
    ) -> Option<Arc<dyn PaginatedListStore>>;
}

#[derive(Debug, Clone)]
pub struct ChainedWrappingObjectStore {
    wrappers: Vec<Arc<dyn WrappingObjectStore>>,
}

impl ChainedWrappingObjectStore {
    pub fn new(wrappers: Vec<Arc<dyn WrappingObjectStore>>) -> Self {
        Self { wrappers }
    }

    pub fn add_wrapper(&mut self, wrapper: Arc<dyn WrappingObjectStore>) {
        self.wrappers.push(wrapper);
    }
}

impl WrappingObjectStore for ChainedWrappingObjectStore {
    fn wrap(&self, store_prefix: &str, original: Arc<dyn OSObjectStore>) -> Arc<dyn OSObjectStore> {
        self.wrappers
            .iter()
            .fold(original, |acc, wrapper| wrapper.wrap(store_prefix, acc))
    }

    fn wrap_directory_removal(
        &self,
        store_prefix: &str,
        directory_store: Arc<dyn OSObjectStore>,
    ) -> Arc<dyn OSObjectStore> {
        self.wrappers
            .iter()
            .fold(directory_store, |store, wrapper| {
                wrapper.wrap_directory_removal(store_prefix, store)
            })
    }

    fn wrap_with_external_blobs(
        &self,
        store_prefix: &str,
        original: Arc<dyn OSObjectStore>,
        external: Arc<dyn OSObjectStore>,
    ) -> (Arc<dyn OSObjectStore>, Arc<dyn OSObjectStore>) {
        self.wrappers
            .iter()
            .fold((original, external), |(original, external), wrapper| {
                wrapper.wrap_with_external_blobs(store_prefix, original, external)
            })
    }

    // One wrapper giving up the pushdown gives it up for the chain: the listing has to go
    // through `wrap`, which is every wrapper in the chain at once.
    fn wrap_paginated(
        &self,
        store_prefix: &str,
        original: Arc<dyn PaginatedListStore>,
    ) -> Option<Arc<dyn PaginatedListStore>> {
        self.wrappers.iter().try_fold(original, |acc, wrapper| {
            wrapper.wrap_paginated(store_prefix, acc)
        })
    }
}

/// Parameters to create an [ObjectStore]
///
#[derive(Debug, Clone)]
pub struct ObjectStoreParams {
    pub block_size: Option<usize>,
    /// I/O request parallelism, at least 1. `Some` overrides `LANCE_IO_THREADS`;
    /// `None` uses that variable, then the provider's default. Invalid values
    /// return an error when constructing the store. See [`ObjectStore::with_io_parallelism`].
    ///
    /// ```
    /// use lance_io::object_store::ObjectStoreParams;
    /// let params = ObjectStoreParams { io_parallelism: Some(8), ..Default::default() };
    /// assert_eq!(params.io_parallelism, Some(8));
    /// ```
    pub io_parallelism: Option<usize>,
    #[deprecated(note = "Implement an ObjectStoreProvider instead")]
    pub object_store: Option<(Arc<DynObjectStore>, Url)>,
    /// Refresh offset for AWS credentials when using the legacy AWS credentials path.
    /// For StorageOptionsAccessor, use `refresh_offset_millis` storage option instead.
    pub s3_credentials_refresh_offset: Duration,
    #[cfg(feature = "aws")]
    pub aws_credentials: Option<AwsCredentialProvider>,
    pub object_store_wrapper: Option<Arc<dyn WrappingObjectStore>>,
    /// The connector that native S3, GCS and Azure stores open their HTTP clients with.
    ///
    /// Lance's own HTTP layers (the AIMD throttle and the metrics) wrap it, so it sees every
    /// attempt object_store's retry loop makes, and the [`ClientOptions`] lance resolved from
    /// the storage options. `None` is object_store's `ReqwestConnector`.
    ///
    /// object_store also opens its credential clients (IMDS, STS web identity, GCP metadata) with
    /// it, while S3 bucket-region lookup and the GCS external-account token exchange open their
    /// own clients and bypass it. Stores and AIMD state are shared only between params that hold
    /// the same `Arc`, so reuse one connector for one bucket.
    #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
    pub http_connector: Option<Arc<dyn object_store::client::HttpConnector>>,
    /// Unified storage options accessor with caching and automatic refresh
    ///
    /// Provides storage options and optionally a dynamic provider for automatic
    /// credential refresh. Use `StorageOptionsAccessor::with_static_options()` for static
    /// options or `StorageOptionsAccessor::with_initial_and_provider()` for dynamic refresh.
    pub storage_options_accessor: Option<Arc<StorageOptionsAccessor>>,
    /// Use constant size upload parts for multipart uploads. Only necessary
    /// for Cloudflare R2, which doesn't support variable size parts. When this
    /// is false, max upload size is 2.5TB. When this is true, the max size is
    /// 50GB.
    pub use_constant_size_upload_parts: bool,
    pub list_is_lexically_ordered: Option<bool>,
}

impl Default for ObjectStoreParams {
    fn default() -> Self {
        #[allow(deprecated)]
        Self {
            object_store: None,
            block_size: None,
            io_parallelism: None,
            s3_credentials_refresh_offset: Duration::from_secs(60),
            #[cfg(feature = "aws")]
            aws_credentials: None,
            object_store_wrapper: None,
            #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
            http_connector: None,
            storage_options_accessor: None,
            use_constant_size_upload_parts: false,
            list_is_lexically_ordered: None,
        }
    }
}

impl ObjectStoreParams {
    fn resolved_io_parallelism(&self, default: usize) -> Result<Arc<IoParallelism>> {
        if let Some(value) = self.io_parallelism {
            validate_io_parallelism(value)?;
            return Ok(Arc::new(IoParallelism {
                default,
                environment: None,
                configured: OnceLock::from(Some(value)),
            }));
        }
        let environment = if let Ok(raw) = std::env::var("LANCE_IO_THREADS") {
            let value = raw.trim().parse::<usize>().map_err(|error| {
                Error::invalid_input(format!(
                    "environment variable LANCE_IO_THREADS must be an integer, got {raw:?}: {error}"
                ))
            })?;
            if value == 0 {
                return Err(Error::invalid_input(
                    "environment variable LANCE_IO_THREADS must be at least 1, got 0",
                ));
            }
            Some(value)
        } else {
            None
        };
        Ok(Arc::new(IoParallelism {
            default,
            environment,
            configured: OnceLock::new(),
        }))
    }

    /// Get the StorageOptionsAccessor from the params
    pub fn get_accessor(&self) -> Option<Arc<StorageOptionsAccessor>> {
        self.storage_options_accessor.clone()
    }

    /// Get storage options from the accessor, if any
    ///
    /// Returns the initial storage options from the accessor without triggering refresh.
    pub fn storage_options(&self) -> Option<&HashMap<String, String>> {
        self.storage_options_accessor
            .as_ref()
            .and_then(|a| a.initial_storage_options())
    }

    /// The block size to use: the explicit `block_size` parameter, else the
    /// `block_size` storage option, else `None` for the store's default.
    pub fn resolved_block_size(&self) -> Result<Option<usize>> {
        if self.block_size.is_some() {
            return Ok(self.block_size);
        }
        match self.storage_options() {
            Some(options) => StorageOptions(options.clone()).block_size(),
            None => Ok(None),
        }
    }

    pub(crate) fn scheduler_error_mode(&self) -> Result<SchedulerErrorMode> {
        parse_scheduler_error_mode(self.storage_options())
    }

    /// Resolve these params for a single base path scope.
    ///
    /// Storage options may carry base-scoped entries (`base_<id>.<key>`) that
    /// apply only to one registered base path; see
    /// [`StorageOptionsAccessor::scoped_to_base`]. Returns the params unchanged
    /// when the storage options contain no base-scoped entries.
    pub fn scoped_to_base(&self, base_id: Option<u32>) -> Cow<'_, Self> {
        let Some(accessor) = &self.storage_options_accessor else {
            return Cow::Borrowed(self);
        };
        let scoped = accessor.scoped_to_base(base_id);
        if Arc::ptr_eq(&scoped, accessor) {
            Cow::Borrowed(self)
        } else {
            Cow::Owned(Self {
                storage_options_accessor: Some(scoped),
                ..self.clone()
            })
        }
    }
}

fn validate_io_parallelism(value: usize) -> Result<()> {
    if value == 0 {
        return Err(Error::invalid_input(
            "io_parallelism must be at least 1, got 0",
        ));
    }
    Ok(())
}

fn parse_scheduler_error_mode(
    storage_options: Option<&HashMap<String, String>>,
) -> Result<SchedulerErrorMode> {
    let value = storage_options.and_then(|options| {
        options
            .get(SCHEDULER_ERROR_MODE_STORAGE_OPTION)
            .or_else(|| {
                options.iter().find_map(|(key, value)| {
                    key.eq_ignore_ascii_case(SCHEDULER_ERROR_MODE_STORAGE_OPTION)
                        .then_some(value)
                })
            })
    });
    value.map_or(Ok(SchedulerErrorMode::BestEffort), |value| value.parse())
}

fn allocation_ptr<T: ?Sized>(arc: &Arc<T>) -> *const () {
    // Trait object pointers include vtable metadata, which is not stable across codegen units.
    // Cache identity must follow the Arc allocation instead.
    Arc::as_ptr(arc).cast::<()>()
}

// We implement hash for caching
impl std::hash::Hash for ObjectStoreParams {
    #[allow(deprecated)]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        // For hashing, we use pointer values for ObjectStore, S3 credentials, wrapper
        self.block_size.hash(state);
        self.io_parallelism.hash(state);
        if let Some((store, url)) = &self.object_store {
            Arc::as_ptr(store).hash(state);
            url.hash(state);
        }
        self.s3_credentials_refresh_offset.hash(state);
        #[cfg(feature = "aws")]
        if let Some(aws_credentials) = &self.aws_credentials {
            Arc::as_ptr(aws_credentials).hash(state);
        }
        if let Some(wrapper) = &self.object_store_wrapper {
            allocation_ptr(wrapper).hash(state);
        }
        #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
        if let Some(connector) = &self.http_connector {
            allocation_ptr(connector).hash(state);
        }
        if let Some(accessor) = &self.storage_options_accessor {
            accessor.accessor_id().hash(state);
        }
        self.use_constant_size_upload_parts.hash(state);
        self.list_is_lexically_ordered.hash(state);
    }
}

// We implement eq for caching
impl Eq for ObjectStoreParams {}
impl PartialEq for ObjectStoreParams {
    #[allow(deprecated)]
    fn eq(&self, other: &Self) -> bool {
        #[cfg(feature = "aws")]
        if self.aws_credentials.is_some() != other.aws_credentials.is_some() {
            return false;
        }
        #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
        if self.http_connector.as_ref().map(allocation_ptr)
            != other.http_connector.as_ref().map(allocation_ptr)
        {
            return false;
        }

        // For equality, we use pointer comparison for ObjectStore, S3 credentials, wrapper
        // For accessor, we use accessor_id() for semantic equality
        self.block_size == other.block_size
            && self.io_parallelism == other.io_parallelism
            && self
                .object_store
                .as_ref()
                .map(|(store, url)| (Arc::as_ptr(store), url))
                == other
                    .object_store
                    .as_ref()
                    .map(|(store, url)| (Arc::as_ptr(store), url))
            && self.s3_credentials_refresh_offset == other.s3_credentials_refresh_offset
            && self.object_store_wrapper.as_ref().map(allocation_ptr)
                == other.object_store_wrapper.as_ref().map(allocation_ptr)
            && self
                .storage_options_accessor
                .as_ref()
                .map(|a| a.accessor_id())
                == other
                    .storage_options_accessor
                    .as_ref()
                    .map(|a| a.accessor_id())
            && self.use_constant_size_upload_parts == other.use_constant_size_upload_parts
            && self.list_is_lexically_ordered == other.list_is_lexically_ordered
    }
}

/// Convert a URI string or local path to a URL
///
/// This function handles both proper URIs (with schemes like `file://`, `s3://`, etc.)
/// and plain local filesystem paths. On Windows, it correctly handles drive letters
/// that might be parsed as URL schemes.
///
/// # Examples
///
/// ```
/// # use lance_io::object_store::uri_to_url;
/// // URIs are preserved
/// let url = uri_to_url("s3://bucket/path").unwrap();
/// assert_eq!(url.scheme(), "s3");
///
/// // Local paths are converted to file:// URIs
/// # #[cfg(unix)]
/// let url = uri_to_url("/tmp/data").unwrap();
/// # #[cfg(unix)]
/// assert_eq!(url.scheme(), "file");
/// ```
pub fn uri_to_url(uri: &str) -> Result<Url> {
    match Url::parse(uri) {
        Ok(url) if url.scheme().len() == 1 && cfg!(windows) => {
            // On Windows, the drive is parsed as a scheme
            local_path_to_url(uri)
        }
        Ok(url) => Ok(url),
        Err(_) => local_path_to_url(uri),
    }
}

/// Resolve a relative or `~` local path to an absolute path.
///
/// Use this for a location that outlives the process, such as a base path
/// recorded in a manifest: a relative path would name another directory for
/// every reader with a different working directory. URIs and paths that are
/// already absolute are returned unchanged, so their spelling is preserved.
///
/// ```
/// # use lance_io::object_store::absolute_uri;
/// assert_eq!(absolute_uri("s3://bucket/path").unwrap(), "s3://bucket/path");
/// # #[cfg(unix)]
/// assert_eq!(absolute_uri("/tmp/data").unwrap(), "/tmp/data");
///
/// let absolute = absolute_uri("data").unwrap();
/// assert!(std::path::Path::new(absolute.as_ref()).is_absolute());
/// ```
pub fn absolute_uri(uri: &str) -> Result<Cow<'_, str>> {
    // On Windows a drive letter parses as a one-letter URL scheme, as in
    // `uri_to_url`. Such a path, like `C:base` (relative to the current
    // directory of drive C) or `\base` (on the current drive), is resolved
    // unless it has both a drive and a root.
    let is_url = Url::parse(uri).is_ok_and(|url| !(cfg!(windows) && url.scheme().len() == 1));
    let path = std::path::Path::new(uri);
    if is_url || path.is_absolute() {
        return Ok(Cow::Borrowed(uri));
    }
    // `path_abs` turns these into verbatim (`\\?\`) paths, so resolve them
    // the way Windows does.
    let partial_windows_path = cfg!(windows)
        && (path.has_root()
            || matches!(
                path.components().next(),
                Some(std::path::Component::Prefix(_))
            ));
    let absolute = if partial_windows_path {
        std::path::absolute(path)?
    } else {
        expand_path(uri)?
    };
    absolute
        .into_os_string()
        .into_string()
        .map(Cow::Owned)
        .map_err(|path| {
            Error::invalid_input(format!(
                "Local path '{uri}' resolves to a path that is not valid UTF-8: {}",
                path.to_string_lossy()
            ))
        })
}

fn expand_path(str_path: impl AsRef<str>) -> Result<std::path::PathBuf> {
    let str_path = str_path.as_ref();
    let expanded = expand_tilde_path(str_path).unwrap_or_else(|| str_path.into());

    let mut expanded_path = path_abs::PathAbs::new(expanded)
        .map_err(|err| {
            Error::invalid_input(format!(
                "Invalid table location: '{str_path}' could not be resolved to an absolute path: {err}"
            ))
        })?
        .as_path()
        .to_path_buf();
    // path_abs::PathAbs::new(".") returns an empty string.
    if let Some(s) = expanded_path.as_path().to_str()
        && s.is_empty()
    {
        expanded_path = std::env::current_dir()?;
    }

    Ok(expanded_path)
}

fn expand_tilde_path(path: &str) -> Option<std::path::PathBuf> {
    let home_dir = std::env::home_dir()?;
    if path == "~" {
        return Some(home_dir);
    }
    if let Some(stripped) = path.strip_prefix("~/") {
        return Some(home_dir.join(stripped));
    }
    #[cfg(windows)]
    if let Some(stripped) = path.strip_prefix("~\\") {
        return Some(home_dir.join(stripped));
    }

    None
}

fn local_path_to_url(str_path: &str) -> Result<Url> {
    let expanded_path = expand_path(str_path)?;

    Url::from_directory_path(expanded_path).map_err(|_| {
        Error::invalid_input_source(format!("Invalid table location: '{}'", str_path).into())
    })
}

/// Default Hugging Face revision when neither the URL nor storage options specify one.
pub(crate) const HF_DEFAULT_REVISION: &str = "main";

/// Repository type prefixes accepted by Hugging Face URLs, mapped to the
/// singular names OpenDAL expects.
const HF_REPO_TYPE_PREFIXES: [(&str, &str); 8] = [
    ("datasets", "dataset"),
    ("dataset", "dataset"),
    ("models", "model"),
    ("model", "model"),
    ("spaces", "space"),
    ("space", "space"),
    ("buckets", "bucket"),
    ("bucket", "bucket"),
];

#[cfg(feature = "huggingface")]
pub(crate) fn is_hf_repo_type_prefix(host: &str) -> bool {
    HF_REPO_TYPE_PREFIXES
        .iter()
        .any(|(prefix, _)| *prefix == host)
}

/// The components of an `hf://` URL.
///
/// The supported form is
/// `hf://(datasets|models|spaces|buckets)/<owner>/<repo>@<revision>/<path>`,
/// where `@<revision>` is optional and singular repository type aliases are
/// accepted. The legacy `hf://<owner>/<repo>/<path>` form is accepted and
/// treated as a model repository. Only the repository segment is split on `@`,
/// so an `@` in the path remains part of the path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedHfUrl {
    pub repo_type: String,
    pub repo_id: String,
    pub revision: Option<String>,
    pub relative_path: String,
}

pub(crate) fn parse_hf_url(url: &Url) -> Result<ParsedHfUrl> {
    let host = url.host_str().ok_or_else(|| {
        Error::invalid_input("Huggingface URL must contain a repository type or owner")
    })?;
    let mut segments = url.path().trim_start_matches('/').split('/');

    let (repo_type, owner, repo_with_revision) = match HF_REPO_TYPE_PREFIXES
        .iter()
        .find(|(prefix, _)| *prefix == host)
    {
        Some((_, canonical)) => {
            let owner = segments
                .next()
                .filter(|segment| !segment.is_empty())
                .ok_or_else(|| Error::invalid_input("Huggingface URL must contain owner"))?;
            let repo = segments
                .next()
                .filter(|segment| !segment.is_empty())
                .ok_or_else(|| {
                    Error::invalid_input("Huggingface URL must contain repository name")
                })?;
            (canonical.to_string(), owner, repo)
        }
        // A host that is not a known repository type is the legacy owner form.
        None => {
            let repo = segments
                .next()
                .filter(|segment| !segment.is_empty())
                .ok_or_else(|| {
                    Error::invalid_input("Huggingface URL must contain repository name")
                })?;
            ("model".to_string(), host, repo)
        }
    };

    let relative_path = segments.collect::<Vec<_>>().join("/");
    // Bucket repositories have no revision and use `namespace/name` before the
    // path. Keep `@` literal there, matching how bucket URLs resolved before
    // this parser was centralized.
    if repo_type == "bucket" {
        return Ok(ParsedHfUrl {
            repo_type,
            repo_id: format!("{owner}/{repo_with_revision}"),
            revision: None,
            relative_path,
        });
    }

    let (repo_name, revision) = match repo_with_revision.split_once('@') {
        Some((repo_name, revision)) => {
            if repo_name.is_empty() {
                return Err(Error::invalid_input(
                    "Huggingface URL must contain repository name before '@'",
                ));
            }
            validate_hf_url_revision(revision)?;
            (repo_name, Some(revision.to_string()))
        }
        None => (repo_with_revision, None),
    };

    Ok(ParsedHfUrl {
        repo_type,
        repo_id: format!("{owner}/{repo_name}"),
        revision,
        relative_path,
    })
}

/// Reject revisions that cannot be represented unambiguously in an `hf://`
/// path. A revision that needs a slash or URL escaping can still be selected
/// with the `hf_revision` or `revision` storage option.
fn validate_hf_url_revision(revision: &str) -> Result<()> {
    if revision.is_empty() {
        return Err(Error::invalid_input(
            "Huggingface URL revision must not be empty; write '<repo>@<revision>/<path>' or omit '@'",
        ));
    }
    if let Some(character) = revision
        .chars()
        .find(|character| !character.is_ascii_graphic() || matches!(character, '@' | '/' | '%'))
    {
        return Err(Error::invalid_input(format!(
            "Invalid Huggingface URL revision {revision:?}: character {character:?} is not supported; pass the revision through the hf_revision or revision storage option instead"
        )));
    }
    Ok(())
}

pub(crate) fn validate_hf_revision_option(key: &str, revision: &str) -> Result<()> {
    if revision.is_empty() || revision.chars().all(char::is_whitespace) {
        return Err(Error::invalid_input(format!(
            "Huggingface storage option {key} must not be empty"
        )));
    }
    if revision.chars().any(char::is_control) {
        return Err(Error::invalid_input(format!(
            "Huggingface storage option {key} contains control characters: {revision:?}"
        )));
    }
    Ok(())
}

/// The revision selected for one `hf://` base, or the option that contradicts
/// a revision in the URL.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum HfRevisionResolution {
    Selected(Option<String>),
    Conflict {
        key: &'static str,
        option_revision: String,
        url_revision: String,
    },
}

/// Select the revision used by an `hf://` base.
///
/// A revision in the URL wins over storage options. Supplying the same revision
/// under either option name is accepted, while a different revision is
/// reported as a conflict so a pin cannot silently change. Without a URL
/// revision, `hf_revision` keeps precedence over `revision`, matching the
/// documented option aliases.
pub(crate) fn resolve_hf_revision_inner(
    url_revision: Option<&str>,
    storage_options: Option<&HashMap<String, String>>,
) -> Result<HfRevisionResolution> {
    let prefixed = storage_options.and_then(|options| options.get("hf_revision"));
    let unprefixed = storage_options.and_then(|options| options.get("revision"));

    if let Some(revision) = prefixed {
        validate_hf_revision_option("hf_revision", revision)?;
    }
    if let Some(revision) = unprefixed {
        validate_hf_revision_option("revision", revision)?;
    }

    if let Some(url_revision) = url_revision {
        for (key, option_revision) in [("hf_revision", prefixed), ("revision", unprefixed)] {
            if let Some(option_revision) = option_revision
                && option_revision != url_revision
            {
                return Ok(HfRevisionResolution::Conflict {
                    key,
                    option_revision: option_revision.clone(),
                    url_revision: url_revision.to_string(),
                });
            }
        }
        return Ok(HfRevisionResolution::Selected(Some(
            url_revision.to_string(),
        )));
    }

    Ok(HfRevisionResolution::Selected(
        prefixed.or(unprefixed).cloned(),
    ))
}

pub(crate) fn resolve_hf_revision(
    url_revision: Option<&str>,
    storage_options: Option<&HashMap<String, String>>,
) -> Result<Option<String>> {
    match resolve_hf_revision_inner(url_revision, storage_options)? {
        HfRevisionResolution::Selected(revision) => Ok(revision),
        HfRevisionResolution::Conflict {
            key,
            option_revision,
            url_revision,
        } => Err(Error::invalid_input(format!(
            "Huggingface storage option {key}={option_revision:?} conflicts with revision {url_revision:?} in the URL"
        ))),
    }
}

fn hf_storage_authority(
    parsed: &ParsedHfUrl,
    storage_options: Option<&HashMap<String, String>>,
) -> Result<String> {
    if parsed.repo_type == "bucket" {
        return Ok(format!("bucket/{}", parsed.repo_id));
    }
    let revision = resolve_hf_revision(parsed.revision.as_deref(), storage_options)?;
    Ok(format!(
        "{}/{}@{}",
        parsed.repo_type,
        parsed.repo_id,
        revision.as_deref().unwrap_or(HF_DEFAULT_REVISION)
    ))
}

/// Returns true if `uri` targets local filesystem storage.
#[doc(hidden)]
pub fn is_local_storage_uri(uri: &str) -> Result<bool> {
    let url = uri_to_url(uri)?;
    Ok(matches!(
        url.scheme(),
        "file" | "file-object-store" | "file+uring" | "file+direct"
    ))
}

/// Map equivalent storage scheme aliases to one canonical scheme for authority comparison.
#[doc(hidden)]
pub fn canonical_storage_scheme(scheme: &str) -> &str {
    match scheme {
        "file" | "file-object-store" | "file+uring" | "file+direct" => "file",
        "s3+ddb" => "s3",
        "cosn" => "cos",
        other => other,
    }
}

/// Normalize a storage URI into `(canonical_scheme, authority, path)` for
/// store-boundary and prefix-grant matching.
#[doc(hidden)]
pub fn normalized_storage_location(
    uri: &str,
    storage_options: Option<&HashMap<String, String>>,
) -> Result<(String, String, Path)> {
    storage_location_from_url(&uri_to_url(uri)?, storage_options)
}

fn storage_location_from_url(
    url: &Url,
    storage_options: Option<&HashMap<String, String>>,
) -> Result<(String, String, Path)> {
    let scheme = canonical_storage_scheme(url.scheme()).to_string();
    match scheme.as_str() {
        "file" => {
            let path = Path::from_url_path(url.path()).map_err(|e| {
                Error::invalid_input(format!("Invalid path in URL '{}': {}", url.path(), e))
            })?;
            Ok((scheme, String::new(), path))
        }
        "memory" => {
            let mut output = String::new();
            if let Some(domain) = url.domain() {
                output.push_str(domain);
            }
            output.push_str(url.path());
            Ok((scheme, String::new(), Path::from(output)))
        }
        "hf" => {
            let parsed = parse_hf_url(url)?;
            let authority = hf_storage_authority(&parsed, storage_options)?;
            let path = Path::from_url_path(&parsed.relative_path).map_err(|_| {
                Error::invalid_input(format!("Invalid path in Huggingface URL: {}", url.path()))
            })?;
            Ok((scheme, authority, path))
        }
        _ => {
            let authority = url.authority().to_ascii_lowercase();
            let path = Path::from_url_path(url.path()).map_err(|e| {
                Error::invalid_input(format!("Invalid path in URL '{}': {}", url.path(), e))
            })?;
            Ok((scheme, authority, path))
        }
    }
}

/// Returns true if `target_uri` belongs to the same storage authority as
/// `primary_uri` (same canonical scheme and normalized authority/bucket/repo+revision).
#[doc(hidden)]
pub fn is_same_storage_authority(
    primary_uri: &str,
    primary_options: Option<&HashMap<String, String>>,
    target_uri: &str,
) -> Result<bool> {
    let (primary_scheme, primary_authority, _) =
        normalized_storage_location(primary_uri, primary_options)?;
    let (target_scheme, target_authority, _) = normalized_storage_location(target_uri, None)?;
    Ok(primary_scheme == target_scheme && primary_authority == target_authority)
}

/// A registered read base can inherit an explicit primary revision option
/// when its Hugging Face URI does not specify a revision. URI pins and
/// independent prefix grants keep their own revision identity.
#[doc(hidden)]
pub fn is_same_registered_base_authority(
    primary_uri: &str,
    primary_options: Option<&HashMap<String, String>>,
    base_uri: &str,
) -> Result<bool> {
    let base_url = uri_to_url(base_uri)?;
    let base_options = if base_url.scheme() == "hf" && parse_hf_url(&base_url)?.revision.is_none() {
        primary_options
    } else {
        None
    };
    let (primary_scheme, primary_authority, _) =
        normalized_storage_location(primary_uri, primary_options)?;
    let (base_scheme, base_authority, _) = storage_location_from_url(&base_url, base_options)?;
    Ok(primary_scheme == base_scheme && primary_authority == base_authority)
}

/// If `grant_prefix` authorizes `target_uri` (same canonical scheme and
/// authority, and `target_uri`'s path is under `grant_prefix`'s path), returns
/// a specificity score (higher means a more specific prefix).
#[doc(hidden)]
pub fn storage_prefix_match(grant_prefix: &str, target_uri: &str) -> Result<Option<usize>> {
    let (grant_scheme, grant_authority, grant_path) =
        normalized_storage_location(grant_prefix, None)?;
    let (target_scheme, target_authority, target_path) =
        normalized_storage_location(target_uri, None)?;
    if grant_scheme != target_scheme || grant_authority != target_authority {
        return Ok(None);
    }
    if grant_path.as_ref().is_empty() {
        return Ok(Some(1));
    }
    if target_path.prefix_matches(&grant_path) {
        return Ok(Some(grant_path.parts().count() + 1));
    }
    Ok(None)
}

impl ObjectStore {
    /// Parse from a string URI.
    ///
    /// Returns the ObjectStore instance and the absolute path to the object.
    ///
    /// This uses the default [ObjectStoreRegistry] to find the object store. To
    /// allow for potential re-use of object store instances, it's recommended to
    /// create a shared [ObjectStoreRegistry] and pass that to [Self::from_uri_and_params].
    pub async fn from_uri(uri: &str) -> Result<(Arc<Self>, Path)> {
        let registry = Arc::new(ObjectStoreRegistry::default());

        Self::from_uri_and_params(registry, uri, &ObjectStoreParams::default()).await
    }

    /// Parse from a string URI.
    ///
    /// Returns the ObjectStore instance and the absolute path to the object.
    pub async fn from_uri_and_params(
        registry: Arc<ObjectStoreRegistry>,
        uri: &str,
        params: &ObjectStoreParams,
    ) -> Result<(Arc<Self>, Path)> {
        Self::from_uri_and_params_impl(registry, uri, params, true, false).await
    }

    /// Parse a URI and build a fresh object store outside the registry cache.
    ///
    /// The caller must retain the returned store for as long as its
    /// provider-local state should be reused.
    #[doc(hidden)]
    pub async fn from_uri_and_params_uncached(
        registry: Arc<ObjectStoreRegistry>,
        uri: &str,
        params: &ObjectStoreParams,
    ) -> Result<(Arc<Self>, Path)> {
        Self::from_uri_and_params_impl(registry, uri, params, false, false).await
    }

    /// Parse a URI for an authorized table or base read, keeping mutable remote
    /// revisions (such as unpinned Hugging Face stores) pinned across refreshes.
    #[doc(hidden)]
    pub async fn from_uri_and_params_for_authorized_read(
        registry: Arc<ObjectStoreRegistry>,
        uri: &str,
        params: &ObjectStoreParams,
    ) -> Result<(Arc<Self>, Path)> {
        Self::from_uri_and_params_impl(registry, uri, params, true, true).await
    }

    /// Uncached variant of [`Self::from_uri_and_params_for_authorized_read`].
    #[doc(hidden)]
    pub async fn from_uri_and_params_for_authorized_read_uncached(
        registry: Arc<ObjectStoreRegistry>,
        uri: &str,
        params: &ObjectStoreParams,
    ) -> Result<(Arc<Self>, Path)> {
        Self::from_uri_and_params_impl(registry, uri, params, false, true).await
    }

    async fn from_uri_and_params_impl(
        registry: Arc<ObjectStoreRegistry>,
        uri: &str,
        params: &ObjectStoreParams,
        use_registry_cache: bool,
        authorized_read: bool,
    ) -> Result<(Arc<Self>, Path)> {
        #[allow(deprecated)]
        if let Some((store, path)) = params.object_store.as_ref() {
            let mut inner = store.clone();
            let store_prefix =
                registry.calculate_object_store_prefix(uri, params.storage_options())?;

            let mut io_tracker = IOTracker::default();
            meter_store(
                &mut inner,
                &mut io_tracker,
                &metrics_base(&store_prefix, path),
            );

            let external_blob_inner = if let Some(wrapper) = params.object_store_wrapper.as_ref() {
                let (wrapped, external) =
                    wrapper.wrap_with_external_blobs(&store_prefix, inner.clone(), inner);
                inner = wrapped;
                Some(ExternalBlobStore::new(io_tracker.wrap("", external)))
            } else {
                None
            };

            // Always wrap with IO tracking
            let tracked_store = io_tracker.wrap("", inner);

            let resolved_block_size = params.resolved_block_size()?;
            let store = Self {
                inner: tracked_store,
                external_blob_inner,
                _external_blob_origin: None,
                mutation_backend: None,
                opendal_path_encoding: None,
                commit_handler_type: None,
                native_s3_lister_backend: None,
                builtin_physical_store: None,
                local_dir_operations: None,
                directory_store: None,
                local_fsync: false,
                scheme: path.scheme().to_string(),
                block_size: resolved_block_size.unwrap_or(64 * 1024),
                has_explicit_block_size: resolved_block_size.is_some(),
                max_iop_size: *DEFAULT_MAX_IOP_SIZE,
                use_constant_size_upload_parts: params.use_constant_size_upload_parts,
                list_is_lexically_ordered: params.list_is_lexically_ordered.unwrap_or_default(),
                io_parallelism: params.resolved_io_parallelism(DEFAULT_CLOUD_IO_PARALLELISM)?,
                download_retry_count: DEFAULT_DOWNLOAD_RETRY_COUNT,
                scheduler_error_mode: params.scheduler_error_mode()?,
                io_tracker,
                store_prefix,
                // Type-erased on the way in, so there is no telling if it can paginate.
                paginated_lister: None,
            };
            let path = Path::parse(path.path())?;
            return Ok((Arc::new(store), path));
        }
        let url = uri_to_url(uri)?;

        let store = match (use_registry_cache, authorized_read) {
            (true, false) => registry.get_store(url.clone(), params).await?,
            (false, false) => registry.new_store(url.clone(), params).await?,
            (true, true) => {
                registry
                    .get_store_for_authorized_read(url.clone(), params)
                    .await?
            }
            (false, true) => {
                registry
                    .new_store_for_authorized_read(url.clone(), params)
                    .await?
            }
        };
        // We know the scheme is valid if we got a store back.
        let provider = registry.get_provider(url.scheme()).expect_ok()?;
        let path = provider.extract_path(&url)?;

        Ok((store, path))
    }

    /// Extract the path component from a URI without initializing the object store.
    ///
    /// This is a synchronous operation that only parses the URI and extracts the path,
    /// without creating or initializing any object store instance.
    ///
    /// # Arguments
    ///
    /// * `registry` - The object store registry to get the provider
    /// * `uri` - The URI to extract the path from
    ///
    /// # Returns
    ///
    /// The extracted path component
    pub fn extract_path_from_uri(registry: Arc<ObjectStoreRegistry>, uri: &str) -> Result<Path> {
        let url = uri_to_url(uri)?;
        let provider = registry
            .get_provider(url.scheme())
            .ok_or_else(|| Error::invalid_input(format!("Unknown scheme: {}", url.scheme())))?;
        provider.extract_path(&url)
    }

    #[deprecated(note = "Use `from_uri` instead")]
    pub fn from_path(str_path: &str) -> Result<(Arc<Self>, Path)> {
        Self::from_uri_and_params(
            Arc::new(ObjectStoreRegistry::default()),
            str_path,
            &Default::default(),
        )
        .now_or_never()
        .unwrap()
    }

    /// Local object store.
    pub fn local() -> Self {
        let provider = FileStoreProvider;
        provider
            .new_store(Url::parse("file:///").unwrap(), &Default::default())
            .now_or_never()
            .unwrap()
            .unwrap()
    }

    /// Create a in-memory object store directly for testing.
    pub fn memory() -> Self {
        let provider = MemoryStoreProvider;
        provider
            .new_store(Url::parse("memory:///").unwrap(), &Default::default())
            .now_or_never()
            .unwrap()
            .unwrap()
    }

    /// Return the commit policy bound to this store, if one was selected at
    /// construction. A directly supplied or replaced backend may have no policy.
    ///
    /// ```
    /// # use lance_core::Result;
    /// # use lance_io::object_store::{CommitHandlerType, ObjectStore};
    /// # async fn example() -> Result<()> {
    /// let (store, _) = ObjectStore::from_uri("memory://").await?;
    /// assert_eq!(store.commit_handler_type(), Some(CommitHandlerType::ConditionalPut));
    /// # Ok(())
    /// # }
    /// ```
    pub fn commit_handler_type(&self) -> Option<CommitHandlerType> {
        self.commit_handler_type
            .as_ref()
            .and_then(|(kind, original)| {
                original
                    .ptr_eq(&Arc::downgrade(&self.inner))
                    .then_some(*kind)
            })
    }

    /// Returns true if the object store pointed to a local file system.
    pub fn is_local(&self) -> bool {
        self.scheme == "file" || self.scheme == "file+uring" || self.scheme == "file+direct"
    }

    /// Returns true when object paths directly encode absolute local filesystem paths.
    ///
    /// Local stores rooted below the filesystem root, such as UNC-backed stores, use
    /// their inner object-store implementation instead of direct filesystem access.
    pub fn has_direct_local_paths(&self) -> bool {
        self.has_absolute_local_mapping() && self.is_local() && !self.has_wrapper()
    }

    /// File durability policy for an unwrapped native store with absolute paths.
    #[doc(hidden)]
    pub fn native_initial_manifest_fsync(&self) -> Option<bool> {
        (self.has_absolute_local_mapping()
            && matches!(
                self.selected_mutation_backend(),
                Some(MutationBackend::Local { .. })
            ))
        .then_some(self.local_fsync)
    }

    fn has_absolute_local_mapping(&self) -> bool {
        matches!(
            self.mutation_backend,
            Some((MutationBackend::Local { .. }, _))
        ) && self.store_prefix == self.scheme
    }

    fn selected_mutation_backend(&self) -> Option<MutationBackend> {
        if self.has_wrapper() {
            return None;
        }
        self.mutation_backend.as_ref().and_then(|(kind, original)| {
            original
                .ptr_eq(&Arc::downgrade(&self.inner))
                .then_some(*kind)
        })
    }

    /// Read a small object together with the version to use for a conditional
    /// replacement. Returns `None` when the configured backend cannot supply
    /// both a coherent read and an atomic conditional put.
    ///
    /// ```
    /// # use lance_io::object_store::ObjectStore;
    /// # use object_store::path::Path;
    /// # async fn update(store: &ObjectStore, path: &Path) -> object_store::Result<()> {
    /// if let Some((current, version)) = store.read_for_update(path).await? {
    ///     let value = [current.as_ref(), b"\n"].concat();
    ///     store.replace_if_current(path, value.into(), version).await?;
    /// }
    /// # Ok(()) }
    /// ```
    pub async fn read_for_update(
        &self,
        path: &Path,
    ) -> object_store::Result<Option<(Bytes, object_store::UpdateVersion)>> {
        let if_match: Option<String> = match self.selected_mutation_backend() {
            Some(MutationBackend::ETag | MutationBackend::Memory) => None,
            #[cfg(feature = "aws")]
            Some(MutationBackend::OpenDalS3) => {
                // The OpenDAL bridge can obtain metadata and bytes in separate
                // requests. Bind both to the ETag used to replace the object.
                let etag = self
                    .stat(path)
                    .await?
                    .e_tag
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| object_store::Error::Generic {
                        store: "S3",
                        source: format!("missing ETag for conditional update of {path}").into(),
                    })?;
                Some(etag)
            }
            _ => return Ok(None),
        };
        self.read_update_version(path, if_match).await.map(Some)
    }

    /// Read a document with a per-write generation for [Self::replace_if_current].
    /// Returns `None` when a backend can reuse a validator for identical writes.
    pub async fn read_for_generation_update(
        &self,
        path: &Path,
    ) -> object_store::Result<Option<(Bytes, object_store::UpdateVersion)>> {
        let use_version_id = match self.selected_mutation_backend() {
            Some(MutationBackend::Memory) => false,
            #[cfg(any(feature = "gcp", feature = "azure"))]
            Some(MutationBackend::SinglePutGeneration { use_version_id }) => use_version_id,
            _ => return Ok(None),
        };
        let (bytes, version) = self.read_update_version(path, None).await?;
        let valid = if use_version_id {
            version
                .version
                .as_deref()
                .and_then(|s| s.parse::<std::num::NonZeroU64>().ok())
                .is_some()
        } else {
            version.e_tag.as_deref().is_some_and(strong_etag)
        };
        if !valid {
            return Err(object_store::Error::Generic {
                store: "ObjectStore",
                source: format!("missing or invalid generation for {path}").into(),
            });
        }
        Ok(Some((bytes, version)))
    }

    async fn read_update_version(
        &self,
        path: &Path,
        if_match: Option<String>,
    ) -> object_store::Result<(Bytes, object_store::UpdateVersion)> {
        let options = object_store::GetOptions {
            if_match: if_match.clone(),
            ..Default::default()
        };
        let (bytes, meta) = crate::object_reader::read_with_meta(
            self.inner.clone(),
            path,
            options,
            self.download_retry_count,
        )
        .await
        .map_err(|error| match error {
            object_store::Error::NotFound { path, source } if if_match.is_some() => {
                object_store::Error::Precondition { path, source }
            }
            error => error,
        })?;
        if if_match.is_some() && if_match != meta.e_tag {
            return Err(object_store::Error::Precondition {
                path: path.to_string(),
                source: format!("ETag changed during conditional read of {path}").into(),
            });
        }
        if meta.e_tag.as_deref().is_none_or(str::is_empty) {
            return Err(object_store::Error::Generic {
                store: "ObjectStore",
                source: format!("missing ETag for conditional update of {path}").into(),
            });
        }
        Ok((
            bytes,
            object_store::UpdateVersion {
                e_tag: meta.e_tag,
                version: meta.version,
            },
        ))
    }

    /// Replace a document using the validator from [Self::read_for_update].
    /// Large S3 documents use the same write condition at multipart completion.
    /// See [Self::read_for_update] for a complete example.
    pub async fn replace_if_current(
        &self,
        path: &Path,
        payload: PutPayload,
        version: object_store::UpdateVersion,
    ) -> object_store::Result<WriteResult> {
        let options = object_store::PutOptions::from(PutMode::Update(version));
        #[cfg(any(feature = "gcp", feature = "azure"))]
        if matches!(
            self.selected_mutation_backend(),
            Some(MutationBackend::SinglePutGeneration { .. })
        ) {
            // Multipart completion need not implement the single PUT's precondition.
            let limit = crate::object_writer::initial_upload_size();
            if payload.content_length() > limit {
                return Err(object_store::Error::NotSupported {
                    source: format!("conditional replacement of {path} exceeds the single PUT threshold of {limit} bytes").into(),
                });
            }
            let mut options = options;
            options
                .extensions
                .insert(throttle::GenerationPut::default());
            return self.put_payload_opts(path, payload, options).await;
        }
        #[cfg(feature = "aws")]
        if matches!(self.scheme(), "s3" | "s3+ddb") && self.selected_mutation_backend().is_some() {
            let mut options = options;
            use providers::aws::{ConditionalUpdate, MultipartUpdate};
            let update = match MultipartUpdate::for_payload(&options, payload.content_length())? {
                Some(update) => ConditionalUpdate::Multipart(update),
                None => ConditionalUpdate::Single,
            };
            options.extensions.insert(update);
            return self
                .put_payload_opts(path, payload, options)
                .await
                .map_err(|error| {
                    if providers::aws::is_conditional_put_conflict(&error) {
                        object_store::Error::Precondition {
                            path: path.to_string(),
                            source: Box::new(error),
                        }
                    } else {
                        error
                    }
                });
        }
        self.put_payload_opts(path, payload, options).await
    }

    fn has_wrapper(&self) -> bool {
        self.external_blob_inner.is_some() || self._external_blob_origin.is_some()
    }

    /// Canonicalize a local object path, resolving rooted and UNC stores through
    /// their filesystem root mapping.
    ///
    /// Returns `Ok(None)` for non-local stores and when the filesystem identity cannot
    /// be resolved, including missing paths and unsupported local root mappings. Other
    /// local filesystem errors are returned to the caller.
    ///
    /// ```
    /// # use lance_core::Result;
    /// # use lance_io::object_store::ObjectStore;
    /// # use object_store::path::Path;
    /// # async fn same_directory(store: &ObjectStore, a: &Path, b: &Path) -> Result<bool> {
    /// let a = store.canonicalize_local_path(a).await?;
    /// let b = store.canonicalize_local_path(b).await?;
    /// # Ok(a.is_some() && a == b)
    /// # }
    /// ```
    pub async fn canonicalize_local_path(&self, path: &Path) -> Result<Option<PathBuf>> {
        if let Some(local_dir_operations) = &self.local_dir_operations {
            return local_dir_operations.canonicalize(path).await;
        }
        if self.has_absolute_local_mapping() {
            return canonicalize_local_io_result(
                tokio::fs::canonicalize(super::local::to_local_path(path)).await,
            );
        }
        Ok(None)
    }

    /// Resolve a local reference even when its final components do not exist.
    /// A dangling symlink has no proven physical identity.
    #[doc(hidden)]
    pub async fn resolve_local_reference(&self, path: &Path) -> Result<Option<PathBuf>> {
        let local = if let Some(operations) = &self.local_dir_operations {
            operations.directory_to_filesystem(path)?
        } else if self.has_absolute_local_mapping() {
            PathBuf::from(super::local::to_local_path(path))
        } else {
            return Ok(None);
        };
        tokio::task::spawn_blocking(move || {
            for ancestor in local.ancestors() {
                match ancestor.canonicalize() {
                    Ok(root) if ancestor == local => return Ok(Some(root)),
                    Ok(root) => {
                        let suffix = local.strip_prefix(ancestor).unwrap();
                        if suffix
                            .components()
                            .all(|c| matches!(c, std::path::Component::Normal(_)))
                        {
                            return Ok(Some(root.join(suffix)));
                        }
                        return Ok(None);
                    }
                    Err(e) if e.kind() == ErrorKind::NotFound => {
                        // canonicalize follows links. Only peel off a component
                        // when the directory entry itself is absent.
                        match ancestor.symlink_metadata() {
                            Err(e) if e.kind() == ErrorKind::NotFound => continue,
                            Err(e) => return Err(e.into()),
                            Ok(_) => return Ok(None),
                        }
                    }
                    Err(e) => return Err(e.into()),
                }
            }
            Ok(None)
        })
        .await
        .map_err(|e| Error::io(format!("Failed to resolve local reference {path}: {e}")))?
    }

    pub fn is_cloud(&self) -> bool {
        if self.is_local() || self.scheme == "memory" || self.scheme == "shared-memory" {
            return false;
        }
        true
    }

    /// Whether reads from this store use direct I/O (`file+direct://`): each
    /// read is one `O_DIRECT` read returned as a zero-copy buffer, so
    /// splitting a request into smaller reads only adds a reassembly copy.
    pub fn is_direct_io(&self) -> bool {
        self.scheme == "file+direct"
    }

    /// Whether this object store prefers the lite scheduler.
    ///
    /// The lite scheduler is designed for backends like io_uring where
    /// tasks should only be polled when the consumer polls them.
    pub fn prefers_lite_scheduler(&self) -> bool {
        self.scheme == "file+uring" && self.has_direct_local_paths()
    }

    pub fn scheme(&self) -> &str {
        &self.scheme
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub(crate) fn has_explicit_block_size(&self) -> bool {
        self.has_explicit_block_size
    }

    /// Bytes one multipart upload of `total_bytes` to this store can hold in
    /// memory at once. See [`crate::object_writer::upload_memory_bound_bytes`].
    pub fn upload_memory_bound_bytes(&self, total_bytes: u64) -> u64 {
        crate::object_writer::upload_memory_bound_bytes(
            total_bytes,
            self.use_constant_size_upload_parts,
        )
    }

    pub fn max_iop_size(&self) -> u64 {
        self.max_iop_size
    }

    #[cfg(any(test, feature = "test-util"))]
    pub fn with_max_iop_size_for_test(&self, max_iop_size: u64) -> Self {
        let mut cloned = self.clone();
        cloned.max_iop_size = max_iop_size;
        cloned
    }

    /// Return this store with a different block-size hint.
    ///
    /// The backing object store and I/O tracker are shared. Only the block size
    /// used to plan reads changes.
    pub fn with_block_size(&self, block_size: usize) -> Self {
        let mut cloned = self.clone();
        cloned.block_size = block_size;
        cloned.has_explicit_block_size = true;
        cloned
    }

    /// Set this store's I/O request parallelism before its first use.
    ///
    /// Overrides `LANCE_IO_THREADS` and the provider default. Returns
    /// [`Error::InvalidInput`] for 0 or if the limit was already configured or
    /// read, including through a clone or an opened reader. For stores obtained
    /// through a registry, set [`ObjectStoreParams::io_parallelism`] instead.
    ///
    /// ```
    /// use lance_io::object_store::ObjectStore;
    /// # fn example() -> lance_core::Result<()> {
    /// let store = ObjectStore::memory().with_io_parallelism(8)?;
    /// assert_eq!(store.io_parallelism(), 8);
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_io_parallelism(self, io_parallelism: usize) -> Result<Self> {
        validate_io_parallelism(io_parallelism)?;
        self.io_parallelism
            .configured
            .set(Some(io_parallelism))
            .map_err(|_| {
                Error::invalid_input(
                    "io_parallelism is already fixed by configuration or first use",
                )
            })?;
        Ok(self)
    }

    /// Return this store with `lister` serving [`Self::read_dir_page`].
    ///
    /// `lister` must list the same objects as [`Self::inner`], through the backend's native
    /// paging API. Directory pages are then pushed down to the backend instead of listing
    /// the whole directory to page through it. [`Self::try_new`] cannot tell whether a
    /// type-erased store can page natively, so providers outside this crate attach the lister
    /// here. A wrapper the registry applies later wraps the lister along with `inner`.
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use lance_io::object_store::ObjectStore;
    /// use object_store::list::PaginatedListStore;
    ///
    /// fn with_native_paging(store: ObjectStore, lister: Arc<dyn PaginatedListStore>) -> ObjectStore {
    ///     store.with_paginated_lister(lister)
    /// }
    /// ```
    pub fn with_paginated_lister(mut self, lister: Arc<dyn PaginatedListStore>) -> Self {
        self.paginated_lister = Some(lister);
        self
    }

    /// The amount of parallelism to use for I/O operations, always at least 1.
    ///
    /// The first call fixes the limit for this store and its clones. Without an
    /// explicit override, uses `LANCE_IO_THREADS` as read at store construction,
    /// then the provider default. Use the fallible [`Self::from_uri`] or
    /// [`Self::from_uri_and_params`] constructors to receive invalid-environment
    /// errors; the infallible [`Self::local`] and [`Self::memory`] constructors panic.
    pub fn io_parallelism(&self) -> usize {
        self.io_parallelism
            .override_value()
            .unwrap_or(self.default_io_parallelism())
    }

    /// Return the provider's default I/O parallelism before store and environment overrides.
    ///
    /// ```
    /// # use lance_io::object_store::{ObjectStore, DEFAULT_LOCAL_IO_PARALLELISM};
    /// assert_eq!(ObjectStore::local().default_io_parallelism(), DEFAULT_LOCAL_IO_PARALLELISM);
    /// ```
    pub fn default_io_parallelism(&self) -> usize {
        self.io_parallelism.default
    }

    pub(crate) fn has_explicit_io_parallelism(&self) -> bool {
        self.io_parallelism.override_value().is_some()
    }

    pub(crate) fn scheduler_error_mode(&self) -> SchedulerErrorMode {
        self.scheduler_error_mode
    }

    /// Get the IO tracker for this object store
    ///
    /// The IO tracker can be used to get statistics about read/write operations
    /// performed on this object store.
    pub fn io_tracker(&self) -> &IOTracker {
        &self.io_tracker
    }

    /// A cumulative counter named `name` on the `metrics` facade, labelled
    /// like this store's object store metrics (`base`, and `dataset` in
    /// dataset mode) so work on the store's data is attributed the way its IO
    /// is. Unlabelled for a store that is not metered (see `meter_store`); a
    /// no-op without the `metrics` feature.
    ///
    /// # Examples
    ///
    /// ```
    /// # use lance_io::object_store::ObjectStore;
    /// # fn example(store: &ObjectStore) {
    /// let counter = store.counter("lance_example_items_total");
    /// counter.increment(1);
    /// # }
    /// ```
    #[cfg(feature = "metrics")]
    pub fn counter(&self, name: &'static str) -> StoreCounter {
        let labels = self
            .io_tracker
            .metrics_base()
            .map(metrics::store_labels)
            .unwrap_or_default();
        StoreCounter(::metrics::counter!(name, labels))
    }

    #[cfg(not(feature = "metrics"))]
    pub fn counter(&self, _name: &'static str) -> StoreCounter {
        StoreCounter()
    }

    /// Get a snapshot of current IO statistics without resetting counters
    ///
    /// Returns the current IO statistics without modifying the internal state.
    /// Use this when you need to check stats without resetting them.
    pub fn io_stats_snapshot(&self) -> IoStats {
        self.io_tracker.stats()
    }

    /// Get incremental IO statistics since the last call to this method
    ///
    /// Returns the accumulated statistics since the last call and resets the
    /// counters to zero. This is useful for tracking IO operations between
    /// different stages of processing.
    pub fn io_stats_incremental(&self) -> IoStats {
        self.io_tracker.incremental_stats()
    }

    /// Whether the backing adapter percent-decodes path parts for storage.
    ///
    /// This follows the selected OpenDAL implementation through Lance wrappers
    /// and is independent of the store URI scheme.
    #[doc(hidden)]
    pub fn uses_opendal_path_encoding(&self) -> bool {
        self.opendal_path_encoding
            .as_ref()
            .is_some_and(|inner| inner.ptr_eq(&Arc::downgrade(&self.inner)))
    }

    /// Returns the key used by this adapter for comparisons within the same store.
    /// OpenDAL may accept multiple request paths for the same object.
    #[doc(hidden)]
    pub fn object_key<'a>(&self, path: &'a Path) -> Cow<'a, str> {
        let raw = path.as_ref();
        #[cfg(any(
            feature = "aws",
            feature = "gcp",
            feature = "azure",
            feature = "oss",
            feature = "tencent",
            feature = "huggingface",
            feature = "tos",
            feature = "goosefs",
        ))]
        if self.uses_opendal_path_encoding() && (raw.contains('%') || raw.trim() != raw) {
            return Cow::Owned(opendal::raw::normalize_path(
                &opendal::raw::percent_decode_path(raw),
            ));
        }
        Cow::Borrowed(raw)
    }

    fn set_opendal_path_encoding(&mut self, uses_opendal_path_encoding: bool) {
        self.opendal_path_encoding =
            uses_opendal_path_encoding.then(|| Arc::downgrade(&self.inner));
    }

    fn selected_directory_store(&self) -> Option<Arc<dyn OSObjectStore>> {
        self.directory_store.as_ref().and_then(|(store, backend)| {
            backend
                .ptr_eq(&Arc::downgrade(&self.inner))
                .then(|| store.clone())
        })
    }

    fn set_directory_store(&mut self, store: Option<Arc<dyn OSObjectStore>>) {
        self.directory_store = store.map(|store| (store, Arc::downgrade(&self.inner)));
    }

    fn has_native_s3_lister(&self) -> bool {
        self.native_s3_lister_backend
            .as_ref()
            .is_some_and(|inner| inner.ptr_eq(&Arc::downgrade(&self.inner)))
    }

    fn set_native_s3_lister(&mut self, native_s3_lister_backend: bool) {
        self.native_s3_lister_backend =
            native_s3_lister_backend.then(|| Arc::downgrade(&self.inner));
    }

    /// Built-in physical backend kind when `inner` still comes from a built-in local or cloud provider.
    #[doc(hidden)]
    pub fn builtin_physical_store_kind(&self) -> Option<providers::BuiltinPhysicalStoreKind> {
        self.builtin_physical_store
            .as_ref()
            .filter(|(_, inner)| inner.ptr_eq(&Arc::downgrade(&self.inner)))
            .map(|(kind, _)| *kind)
    }

    pub(crate) fn set_builtin_physical_store(
        &mut self,
        builtin_physical_store: Option<providers::BuiltinPhysicalStoreKind>,
    ) {
        self.builtin_physical_store =
            builtin_physical_store.map(|kind| (kind, Arc::downgrade(&self.inner)));
    }

    /// Apply a [`WrappingObjectStore`] to the file, external-blob, directory-removal,
    /// and paginated listing views.
    ///
    /// If [`WrappingObjectStore::wrap_paginated`] returns `None`,
    /// [`Self::read_dir_page`] falls back to the wrapped store.
    pub fn apply_wrapper(&mut self, wrapper: &dyn WrappingObjectStore) {
        let uses_opendal_path_encoding = self.uses_opendal_path_encoding();
        let commit_handler_type = self.commit_handler_type();
        let native_s3_lister_backend = self.has_native_s3_lister();
        let builtin_physical_store = self.builtin_physical_store_kind();
        let external = self
            .external_blob_inner
            .as_ref()
            .map(|external| &external.inner)
            .unwrap_or(&self.inner)
            .clone();
        let directory_store = self
            .selected_directory_store()
            .map(|store| wrapper.wrap_directory_removal(&self.store_prefix, store));
        let (inner, external) =
            wrapper.wrap_with_external_blobs(&self.store_prefix, self.inner.clone(), external);
        self.inner = inner;
        self.set_directory_store(directory_store);
        self.set_opendal_path_encoding(uses_opendal_path_encoding);
        self.commit_handler_type =
            commit_handler_type.map(|kind| (kind, Arc::downgrade(&self.inner)));
        self.external_blob_inner = Some(ExternalBlobStore::new(external));
        self.paginated_lister = self
            .paginated_lister
            .take()
            .and_then(|lister| wrapper.wrap_paginated(&self.store_prefix, lister));
        self.set_native_s3_lister(native_s3_lister_backend && self.paginated_lister.is_some());
        self.set_builtin_physical_store(builtin_physical_store);
    }

    /// Derive an external-blob read view without reopening the provider.
    ///
    /// The physical store, credentials, endpoint, and connection pool are retained.
    /// Only wrapper behavior changes through [`WrappingObjectStore::wrap_external_blob`].
    /// Managed blobs must keep using the original store. Repeated calls reuse the
    /// same view while it is held by a reader or scheduler. The cached reference
    /// is weak so the view can retain this registry binding without a cycle.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance_io::object_store::ObjectStore;
    /// let store = Arc::new(ObjectStore::memory());
    /// let external = store.for_external_blobs();
    /// assert_eq!(external.store_prefix, store.store_prefix);
    /// ```
    pub fn for_external_blobs(self: &Arc<Self>) -> Arc<Self> {
        let Some(external) = self.external_blob_inner.as_ref() else {
            return self.clone();
        };
        let mut view = external
            .view
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Some(store) = view.upgrade() {
            return store;
        }
        let mut store = self.as_ref().clone();
        store.inner = external.inner.clone();
        store.set_opendal_path_encoding(self.uses_opendal_path_encoding());
        store.paginated_lister = None;
        store.external_blob_inner = None;
        store._external_blob_origin = Some(self.clone());
        let store = Arc::new(store);
        *view = Arc::downgrade(&store);
        store
    }

    /// Open a file for path.
    ///
    /// Parameters
    /// - ``path``: Absolute path to the file.
    pub async fn open(&self, path: &Path) -> Result<Box<dyn Reader>> {
        self.open_range_reader(path, None).await
    }

    /// Open a reader that can fetch individual ranges even for small files.
    ///
    /// `known_size` is the file length in bytes. Pass `Some` to use a stored
    /// length without checking it against the object. With `None`, the reader
    /// looks up the length when it needs it.
    ///
    /// Use [`Self::open_with_size_u64`] to allow whole-file buffering for small files.
    ///
    /// ```
    /// # use lance_io::object_store::ObjectStore;
    /// # use object_store::path::Path;
    /// # async fn example(store: &ObjectStore, path: &Path) -> lance_core::Result<()> {
    /// let reader = store.open_range_reader(path, Some(1024)).await?;
    /// let bytes = reader.get_range_u64(1000..1024).await?;
    /// # Ok(()) }
    /// ```
    pub async fn open_range_reader(
        &self,
        path: &Path,
        known_size: Option<u64>,
    ) -> Result<Box<dyn Reader>> {
        self.open_range_reader_inner(path, known_size, false).await
    }

    pub(crate) async fn open_admitted_range_reader(
        &self,
        path: &Path,
        known_size: Option<u64>,
    ) -> Result<Box<dyn Reader>> {
        self.open_range_reader_inner(path, known_size, true).await
    }

    async fn open_range_reader_inner(
        &self,
        path: &Path,
        known_size: Option<u64>,
        limit_body: bool,
    ) -> Result<Box<dyn Reader>> {
        let io_parallelism = self.io_parallelism();
        match self.scheme.as_str() {
            "file" if self.has_direct_local_paths() => {
                LocalObjectReader::open_with_tracker(
                    path,
                    self.block_size,
                    known_size,
                    Arc::new(self.io_tracker.clone()),
                    io_parallelism,
                    None,
                )
                .await
            }
            #[cfg(target_os = "linux")]
            "file+direct" if self.has_direct_local_paths() => {
                DirectObjectReader::open_with_tracker(
                    path,
                    self.block_size,
                    known_size,
                    Arc::new(self.io_tracker.clone()),
                    io_parallelism,
                )
                .await
            }
            #[cfg(target_os = "linux")]
            "file+uring" if self.has_direct_local_paths() => {
                // Check if current-thread mode enabled
                let use_current_thread = std::env::var("LANCE_URING_CURRENT_THREAD")
                    .map(|v| str_is_truthy(&v))
                    .unwrap_or(false);

                if use_current_thread {
                    UringCurrentThreadReader::open(
                        path,
                        self.block_size,
                        known_size,
                        Arc::new(self.io_tracker.clone()),
                        self.io_parallelism.override_value(),
                    )
                    .await
                } else {
                    UringReader::open(
                        path,
                        self.block_size,
                        known_size,
                        Arc::new(self.io_tracker.clone()),
                        self.io_parallelism.override_value(),
                    )
                    .await
                }
            }
            _ => Ok(Box::new(
                CloudObjectReader::new_with_size_u64(
                    self.inner.clone(),
                    path.clone(),
                    self.block_size,
                    known_size,
                    self.download_retry_count,
                )?
                .with_transport_stats(self.is_cloud())
                .with_range_body_limit(limit_body)
                .with_io_parallelism(io_parallelism),
            )),
        }
    }

    /// Open a reader for a file with known size.
    ///
    /// This size may either have been retrieved from a list operation or
    /// cached metadata. By passing in the known size, we can skip a HEAD / metadata
    /// call.
    #[deprecated(note = "Use `open_with_size_u64` to pass the full file length")]
    pub async fn open_with_size(&self, path: &Path, known_size: usize) -> Result<Box<dyn Reader>> {
        self.open_with_size_u64(path, known_size as u64).await
    }

    /// Open a reader using the known byte length, including files larger than the address space.
    ///
    /// ```
    /// # use lance_io::object_store::ObjectStore;
    /// # use object_store::path::Path;
    /// # async fn example(store: &ObjectStore, path: &Path) -> lance_core::Result<()> {
    /// let reader = store.open_with_size_u64(path, (1u64 << 32) + 8).await?;
    /// let tail = reader.get_range_u64((1u64 << 32)..(1u64 << 32) + 8).await?;
    /// # Ok(()) }
    /// ```
    pub async fn open_with_size_u64(
        &self,
        path: &Path,
        known_size: u64,
    ) -> Result<Box<dyn Reader>> {
        // If we know the file is really small, we can read the whole thing
        // as a single request.
        if known_size <= self.block_size.min(isize::MAX as usize) as u64 {
            // Opening a reader fixes the store's I/O parallelism on first use.
            self.io_parallelism();
            let known_size = known_size as usize;
            let reader = if self.is_cloud() {
                SmallReader::new_with_transport_stats(
                    self.inner.clone(),
                    path.clone(),
                    self.download_retry_count,
                    known_size,
                )
            } else {
                SmallReader::new(
                    self.inner.clone(),
                    path.clone(),
                    self.download_retry_count,
                    known_size,
                )
            };
            return Ok(Box::new(reader));
        }

        self.open_range_reader(path, Some(known_size)).await
    }

    /// Read an immutable published object with the generation from its listing.
    #[doc(hidden)]
    pub async fn open_with_expected_generation(
        &self,
        path: &Path,
        size: u64,
        etag: &str,
    ) -> Result<Box<dyn Reader>> {
        let io_parallelism = self.io_parallelism();
        if self.has_direct_local_paths() {
            return LocalObjectReader::open_with_tracker(
                path,
                self.block_size,
                Some(size),
                Arc::new(self.io_tracker.clone()),
                io_parallelism,
                Some(etag),
            )
            .await;
        }
        Ok(Box::new(
            CloudObjectReader::new_with_size_u64(
                self.inner.clone(),
                path.clone(),
                self.block_size,
                Some(size),
                self.download_retry_count,
            )?
            .with_transport_stats(self.is_cloud())
            .with_io_parallelism(io_parallelism)
            .with_expected_generation(etag, size),
        ))
    }

    /// Open a file after verifying its complete length against a checkpoint.
    ///
    /// Files within the existing small-file threshold are checked and buffered
    /// by the same GET. Larger files retain the metadata check and range reader.
    /// This does not pin a version of a mutable large file across later reads.
    ///
    /// ```
    /// # use lance_io::object_store::ObjectStore;
    /// # use object_store::path::Path;
    /// # async fn example(store: &ObjectStore, path: &Path) -> lance_core::Result<()> {
    /// let reader = store.open_with_expected_size(path, 1024).await?;
    /// let bytes = reader.get_range_u64(0..16).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn open_with_expected_size(
        &self,
        path: &Path,
        expected_size: u64,
    ) -> Result<Box<dyn Reader>> {
        self.io_parallelism();
        if expected_size <= self.block_size.min(isize::MAX as usize) as u64 {
            let reader = SmallReader::open_with_expected_size(
                self.inner.clone(),
                path.clone(),
                self.download_retry_count,
                expected_size as usize,
            )
            .await?;
            return Ok(Box::new(reader));
        }
        let actual_size = self.size(path).await?;
        if actual_size != expected_size {
            return Err(Error::invalid_input(format!(
                "object at '{path}' has {actual_size} bytes, checkpoint expects {expected_size}"
            )));
        }
        self.open_with_size_u64(path, actual_size).await
    }

    /// Create an [ObjectWriter] from local [std::path::Path]
    pub async fn create_local_writer(path: &std::path::Path) -> Result<ObjectWriter> {
        let object_store = Self::local();
        let absolute_path = expand_path(path.to_string_lossy())?;
        let os_path = Path::from_absolute_path(absolute_path)?;
        ObjectWriter::new(&object_store, &os_path).await
    }

    /// Open an [Reader] from local [std::path::Path]
    pub async fn open_local(path: &std::path::Path) -> Result<Box<dyn Reader>> {
        let object_store = Self::local();
        let absolute_path = expand_path(path.to_string_lossy())?;
        let os_path = Path::from_absolute_path(absolute_path)?;
        object_store.open(&os_path).await
    }

    /// Create a new file.
    pub async fn create(&self, path: &Path) -> Result<Box<dyn Writer>> {
        self.create_with_diagnostics(path, &CopyDiagnostics::default())
            .await
    }

    /// Open a writer for a generated dataset data-file path.
    ///
    /// Native S3 uses an atomic create-only PUT for single-request uploads when
    /// conditional PUT is enabled. Multipart uploads use the existing writer.
    #[doc(hidden)]
    pub async fn create_new_data_file(&self, path: &Path) -> Result<Box<dyn Writer>> {
        self.create_new_data_file_with_pending_collector(path, None)
            .await
    }

    /// Open a writer for a generated dataset data-file path, optionally binding
    /// a [`crate::object_writer::PendingSinglePutCollector`] directly to the
    /// created [`ObjectWriter`] without ambient task-local state.
    #[doc(hidden)]
    pub async fn create_new_data_file_with_pending_collector(
        &self,
        path: &Path,
        pending_single_puts: Option<crate::object_writer::PendingSinglePutCollector>,
    ) -> Result<Box<dyn Writer>> {
        if matches!(self.scheme(), "s3" | "s3+ddb")
            && self.selected_mutation_backend() == Some(MutationBackend::ETag)
        {
            let mut writer = ObjectWriter::new(self, path)
                .await?
                .with_single_put_mode(PutMode::Create);
            if let Some(collector) = pending_single_puts {
                writer = writer.with_pending_single_put_collector(collector);
            }
            return Ok(Box::new(writer));
        }
        if let Some(collector) = pending_single_puts
            && !(self.scheme == "file" && self.has_direct_local_paths())
        {
            let writer = ObjectWriter::new(self, path)
                .await?
                .with_pending_single_put_collector(collector);
            return Ok(Box::new(writer));
        }
        self.create(path).await
    }

    async fn create_with_diagnostics(
        &self,
        path: &Path,
        diagnostics: &CopyDiagnostics,
    ) -> Result<Box<dyn Writer>> {
        match self.scheme.as_str() {
            "file" if self.has_direct_local_paths() => {
                let local_path = super::local::to_local_path(path);
                let local_path = std::path::PathBuf::from(&local_path);
                let parent = local_path
                    .parent()
                    .expect("file path must have parent")
                    .to_owned();
                let local_fsync = self.local_fsync;
                let named_temp = tokio::task::spawn_blocking(move || {
                    if local_fsync {
                        super::local::create_dir_all_durable(&parent)?;
                    } else {
                        std::fs::create_dir_all(&parent)?;
                    }
                    #[cfg(unix)]
                    {
                        // NamedTempFile defaults to 0o600. Use ordinary file creation permissions so the published file honors the caller's umask.
                        tempfile::Builder::new()
                            .permissions(std::fs::Permissions::from_mode(0o666))
                            .tempfile_in(parent)
                    }
                    #[cfg(not(unix))]
                    tempfile::NamedTempFile::new_in(parent)
                })
                .await
                .map_err(|e| Error::io(format!("spawn_blocking failed: {}", e)))??;
                let (std_file, temp_path) = named_temp.into_parts();
                let file = tokio::fs::File::from_std(std_file);
                Ok(Box::new(
                    LocalWriter::new(
                        file,
                        path.clone(),
                        temp_path,
                        Arc::new(self.io_tracker.clone()),
                    )
                    .with_fsync(local_fsync),
                ))
            }
            _ => {
                let mut writer = ObjectWriter::new(self, path).await?;
                writer.diagnostics = diagnostics.clone();
                Ok(Box::new(writer))
            }
        }
    }

    /// Read an object directly, preserving request and body errors separately.
    pub async fn read_object(&self, path: &Path) -> object_store::Result<object_store::GetResult> {
        self.inner.get(path).await
    }

    /// Open a validated byte range and its metadata from the same response.
    /// A failed body resumes within the configured retry budget when a
    /// supported object validator can pin the remaining bytes.
    ///
    /// ```
    /// # use lance_io::object_store::ObjectStore;
    /// # use object_store::path::Path;
    /// # async fn read(store: &ObjectStore, path: &Path) -> object_store::Result<()> {
    /// let (meta, range, body) = store.read_object_stream(path, Default::default()).await?;
    /// assert_eq!(range, 0..meta.size);
    /// # drop(body);
    /// # Ok(()) }
    /// ```
    pub async fn read_object_stream(
        &self,
        path: &Path,
        options: object_store::GetOptions,
    ) -> object_store::Result<(ObjectMeta, Range<u64>, crate::traits::ByteStream)> {
        crate::object_reader::read_stream_with_meta(
            self.inner.clone(),
            path,
            options,
            self.download_retry_count,
        )
        .await
    }

    /// Read a snapshot whose body retries must verify the resumed generation.
    #[doc(hidden)]
    pub async fn read_snapshot_stream(
        &self,
        path: &Path,
        mut options: object_store::GetOptions,
    ) -> object_store::Result<(ObjectMeta, Range<u64>, crate::traits::ByteStream)> {
        options.extensions.insert(SnapshotGet);
        self.read_object_stream(path, options).await
    }

    /// Publish a payload without buffering it through a Lance writer.
    pub async fn put_payload(
        &self,
        path: &Path,
        payload: PutPayload,
    ) -> object_store::Result<WriteResult> {
        self.put_payload_opts(path, payload, Default::default())
            .await
    }

    /// Publish a payload with the caller's preconditions.
    pub async fn put_payload_opts(
        &self,
        path: &Path,
        payload: PutPayload,
        options: object_store::PutOptions,
    ) -> object_store::Result<WriteResult> {
        let size = payload.content_length();
        let result = self.inner.put_opts(path, payload, options).await?;
        Ok(WriteResult {
            size,
            e_tag: result.e_tag,
        })
    }

    /// List objects with a single backend stream.
    pub fn list_objects(
        &self,
        prefix: Option<&Path>,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    /// Read one byte range in a single backend request.
    pub async fn read_range(&self, path: &Path, range: Range<u64>) -> object_store::Result<Bytes> {
        self.inner.get_range(path, range).await
    }

    /// Read metadata without fetching the object body.
    pub async fn stat(&self, path: &Path) -> object_store::Result<ObjectMeta> {
        self.inner.head(path).await
    }

    /// Rename an object using the provider's replacement semantics.
    pub async fn rename(&self, from: &Path, to: &Path) -> object_store::Result<()> {
        self.inner.rename(from, to).await
    }

    /// Publish by rename only if the destination is absent.
    pub async fn rename_if_not_exists(&self, from: &Path, to: &Path) -> object_store::Result<()> {
        self.inner.rename_if_not_exists(from, to).await
    }

    /// Copy only if the destination is absent.
    pub async fn copy_if_not_exists(&self, from: &Path, to: &Path) -> object_store::Result<()> {
        self.inner.copy_if_not_exists(from, to).await
    }

    /// A helper function to create a file and write content to it.
    pub async fn put(&self, path: &Path, content: &[u8]) -> Result<WriteResult> {
        let mut writer = self.create(path).await?;
        writer.write_all(content).await?;
        Writer::shutdown(writer.as_mut()).await
    }

    /// Atomically creates an object without replacing an existing object.
    ///
    /// Local stores publish a uniquely named staging object with a conditional
    /// rename. Other stores use their conditional create operation. Tencent COS
    /// is rejected because it can silently ignore conditional create requests.
    ///
    /// Returns [`object_store::Error::NotSupported`] without writing when the
    /// backend cannot reliably provide put-if-absent semantics.
    pub async fn put_if_absent(
        &self,
        path: &Path,
        content: PutPayload,
    ) -> object_store::Result<()> {
        if self.scheme == "cos" {
            return Err(object_store::Error::NotSupported {
                source: "Tencent COS does not reliably enforce put-if-absent after bucket \
                         versioning has ever been enabled"
                    .into(),
            });
        }

        if self.is_local() {
            let name = format!("lance-io.staging.{}", uuid::Uuid::new_v4().simple());
            let staging_path = path.parent().unwrap_or_default().join(name.as_str());
            self.inner.put(&staging_path, content).await?;
            let result = self.inner.rename_if_not_exists(&staging_path, path).await;
            if result.is_err()
                && let Err(error) = self.inner.delete(&staging_path).await
            {
                log::warn!(
                    "Failed to remove staging object {} after atomic create failed: {}",
                    staging_path,
                    error
                );
            }
            result
        } else {
            self.inner
                .put_opts(
                    path,
                    content,
                    PutOptions {
                        mode: PutMode::Create,
                        ..Default::default()
                    },
                )
                .await
                .map(|_| ())
        }
    }

    /// Delete an object, including a local staging file hidden from normal listings.
    ///
    /// See [`Self::read_local_staging_files`] for an example of finding and removing
    /// old staging files after an interrupted write.
    pub async fn delete(&self, path: &Path) -> Result<()> {
        if let Some(local_path) = self.local_staging_path(path)? {
            // LocalFileSystem rejects its reserved staging names, even for deletion.
            return remove_local_staging_file(path, &local_path, &self.io_tracker).await;
        }
        self.inner.delete(path).await?;
        Ok(())
    }

    /// Delete every location in `locations`, using the backend's bulk delete when it
    /// has one.
    ///
    /// The returned stream reports locations the backend removed; order is not
    /// preserved. A backend may coalesce paths into one request (S3: up to 1000 paths
    /// per `DeleteObjects`), and some report a failed request as one error that ends
    /// the stream, so inputs after it and inputs omitted from a partial response are
    /// never reported. Callers must therefore treat an input without a reported
    /// outcome as failed, and not as removed. Paths that were already absent are
    /// reported as not-found errors.
    ///
    /// Hidden local staging files (see [`Self::read_local_staging_files`]) are removed
    /// through the same local filesystem path as [`Self::delete`], because the backend
    /// rejects their names. Those stores have no bulk request to coalesce into, so
    /// every location is dispatched individually.
    pub fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        let Some(staging_paths) = LocalStagingPaths::for_store(self) else {
            return self.inner.delete_stream(locations);
        };
        let inner = Arc::clone(&self.inner);
        let io_tracker = self.io_tracker.clone();
        locations
            .map(move |location| {
                let staging_paths = staging_paths.clone();
                let inner = Arc::clone(&inner);
                let io_tracker = io_tracker.clone();
                async move {
                    let location = location?;
                    match staging_paths.resolve(&location)? {
                        Some(local_path) => {
                            remove_local_staging_file(&location, &local_path, &io_tracker)
                                .await
                                .map_err(|error| staging_delete_error(&location, error))?;
                        }
                        None => inner.delete(&location).await.map_err(|error| {
                            // LocalFileSystem wraps remove_file's OS error in a private
                            // error type. Preserve the key before unordered buffering.
                            if let object_store::Error::Generic {
                                store: "LocalFileSystem",
                                source,
                            } = &error
                                && let Some(io) = source
                                    .source()
                                    .and_then(|e| e.downcast_ref::<std::io::Error>())
                                && io.kind() == ErrorKind::PermissionDenied
                                && io.raw_os_error().is_some()
                            {
                                return delete_permission_denied(&location, error);
                            }
                            error
                        })?,
                    }
                    Ok(location)
                }
            })
            .buffer_unordered(self.io_parallelism())
            .boxed()
    }

    /// AWS S3 and GCS reject a single-shot server-side copy whose source is
    /// larger than this; such sources are streamed through a multipart write.
    const MAX_SINGLE_COPY_BYTES: u64 = 5 * 1024 * 1024 * 1024; // 5 GiB

    pub async fn copy(&self, from: &Path, to: &Path) -> Result<()> {
        // S3 and GCS cap single-shot server-side copies at 5 GiB and object_store
        // does not fall back to a multipart copy for larger sources
        // (https://github.com/apache/arrow-rs-object-store/issues/563). Azure and
        // other blob stores don't have this limit, so we only pay for the fallback
        // (an extra size lookup) on S3 and GCS.
        let multipart_copy_fallback = self.requires_multipart_copy();
        self.copy_impl(
            from,
            to,
            multipart_copy_fallback,
            Self::MAX_SINGLE_COPY_BYTES,
            None,
            &CopyDiagnostics::default(),
        )
        .await
    }

    /// Copy an object using the policy for bulk file movement.
    ///
    /// Streaming is the default because it works across object stores and does
    /// not require provider-native copy support. Setting
    /// `LANCE_IO_SERVER_SIDE_COPY_ENABLED` to a truthy value opts same-store
    /// copies into [`Self::copy`]. Cross-store and local copies continue to use
    /// [`Self::copy_via_stream`].
    ///
    /// ```no_run
    /// # use lance_core::Result;
    /// # use lance_io::object_store::ObjectStore;
    /// # use object_store::path::Path;
    /// # async fn copy(source: &ObjectStore, destination: &ObjectStore) -> Result<()> {
    /// source
    ///     .copy_bulk(
    ///         &Path::from("staging/index.lance"),
    ///         destination,
    ///         &Path::from("index.lance"),
    ///     )
    ///     .await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn copy_bulk(
        &self,
        source_path: &Path,
        destination_store: &Self,
        destination_path: &Path,
    ) -> Result<WriteResult> {
        self.copy_bulk_with_observer(source_path, destination_store, destination_path, None)
            .await
    }

    /// Copy with the bulk policy and an optional file-scoped observer. A failed or
    /// cancelled copy does not report [`CopyEvent::Complete`].
    ///
    /// ```no_run
    /// # use lance_core::Result;
    /// # use lance_io::object_store::{CopyObserver, ObjectStore};
    /// # use object_store::path::Path;
    /// # async fn copy(store: &ObjectStore, observer: &dyn CopyObserver) -> Result<()> {
    /// store.copy_bulk_with_observer(
    ///     &Path::from("staging/data"), store, &Path::from("final/data"), Some(observer),
    /// ).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn copy_bulk_with_observer(
        &self,
        source_path: &Path,
        destination_store: &Self,
        destination_path: &Path,
        observer: Option<&dyn CopyObserver>,
    ) -> Result<WriteResult> {
        self.copy_bulk_with_server_side_copy(
            source_path,
            destination_store,
            destination_path,
            self.uses_server_side_copy(destination_store),
            observer,
        )
        .await
    }

    fn requires_multipart_copy(&self) -> bool {
        matches!(self.scheme.as_str(), "s3" | "s3+ddb" | "gs")
    }

    fn uses_server_side_copy(&self, destination_store: &Self) -> bool {
        parse_env_as_bool(SERVER_SIDE_COPY_ENABLED_ENV, false)
            && self.can_server_side_copy_to(destination_store)
    }

    async fn copy_bulk_with_server_side_copy(
        &self,
        source_path: &Path,
        destination_store: &Self,
        destination_path: &Path,
        server_side_copy_enabled: bool,
        observer: Option<&dyn CopyObserver>,
    ) -> Result<WriteResult> {
        let diagnostics = CopyDiagnostics(
            observer
                .and_then(|observer| observer.operation_observer(source_path, destination_path)),
        );
        if !server_side_copy_enabled || !self.can_server_side_copy_to(destination_store) {
            return self
                .copy_via_stream_inner(
                    source_path,
                    destination_store,
                    destination_path,
                    observer,
                    &diagnostics,
                )
                .await;
        }

        let source_size = diagnostics
            .run(CopyOperation::SourceMetadata, self.size(source_path))
            .await?;
        let result_size = usize::try_from(source_size).map_err(|source| {
            Error::io(format!(
                "server-side copy source size conversion failed from {source_path} to \
                 {destination_path}: source_size={source_size}, error={source}"
            ))
        })?;
        if let Some(observer) = observer {
            observer.observe(destination_path, source_size, CopyEvent::Transferring(0));
        }
        destination_store
            .copy_impl(
                source_path,
                destination_path,
                destination_store.requires_multipart_copy(),
                Self::MAX_SINGLE_COPY_BYTES,
                observer,
                &diagnostics,
            )
            .await?;
        if let Some(observer) = observer {
            observer.observe(destination_path, source_size, CopyEvent::Validating);
        }
        let destination_size = diagnostics
            .run(
                CopyOperation::DestinationMetadata,
                destination_store.size(destination_path),
            )
            .await?;
        if destination_size != source_size {
            return Err(Error::io(format!(
                "server-side copy destination size mismatch from {source_path} to \
                 {destination_path}: source_size={source_size}, \
                 destination_size={destination_size}"
            )));
        }

        if let Some(observer) = observer {
            observer.observe(destination_path, source_size, CopyEvent::Complete);
        }
        Ok(WriteResult {
            size: result_size,
            e_tag: None,
        })
    }

    fn can_server_side_copy_to(&self, destination_store: &Self) -> bool {
        // Prefixes can collide across endpoints or wrappers, where native copy could
        // read or write the wrong backend. Exact client identity is required.
        self.is_cloud()
            && destination_store.is_cloud()
            && Arc::ptr_eq(&self.inner, &destination_store.inner)
    }

    /// Copy an object by streaming its bytes through Lance's multipart-aware writer.
    ///
    /// Unlike [`Self::copy`], this never delegates to a provider-native server-side
    /// copy. The source and destination may use different object stores. The copy
    /// succeeds only after the byte count reported by the writer and a destination
    /// metadata lookup both match the source size.
    /// Local copies use the filesystem's native copy unless the destination
    /// enables `local_fsync`, in which case its durable local writer is used.
    ///
    /// ```no_run
    /// # use lance_core::Result;
    /// # use lance_io::object_store::ObjectStore;
    /// # use object_store::path::Path;
    /// # async fn copy(source: &ObjectStore, destination: &ObjectStore) -> Result<()> {
    /// source
    ///     .copy_via_stream(
    ///         &Path::from("staging/index.lance"),
    ///         destination,
    ///         &Path::from("index.lance"),
    ///     )
    ///     .await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn copy_via_stream(
        &self,
        source_path: &Path,
        destination_store: &Self,
        destination_path: &Path,
    ) -> Result<WriteResult> {
        self.copy_via_stream_inner(
            source_path,
            destination_store,
            destination_path,
            None,
            &CopyDiagnostics::default(),
        )
        .await
    }

    /// Copy within this store without replacing an existing destination.
    ///
    /// This uses the provider's native conditional copy. An existing destination
    /// with the same size is treated as a successful retry.
    pub async fn copy_if_not_exists_or_same_size(
        &self,
        source_path: &Path,
        destination_path: &Path,
    ) -> Result<WriteResult> {
        let source_size = self.size(source_path).await?;
        match self
            .inner
            .copy_if_not_exists(source_path, destination_path)
            .await
        {
            Ok(()) => {}
            Err(
                object_store::Error::AlreadyExists { .. }
                | object_store::Error::Precondition { .. },
            ) => {
                let destination_size = self.size(destination_path).await?;
                if source_size != destination_size {
                    return Err(Error::io(format!(
                        "destination {destination_path} already exists with size \
                         {destination_size}, but source {source_path} has size {source_size}"
                    )));
                }
            }
            Err(error) => return Err(Error::io(error.to_string())),
        }

        Ok(WriteResult {
            size: usize::try_from(source_size).map_err(|_| {
                Error::io(format!(
                    "source {source_path} size {source_size} does not fit in usize"
                ))
            })?,
            e_tag: None,
        })
    }

    #[instrument(
        name = "multipart_stream_copy",
        level = "info",
        skip_all,
        fields(
            source = %source_path,
            destination = %destination_path,
            source_size = Empty,
            read_chunk_size = Empty,
            multipart_part_size = crate::object_writer::initial_upload_size(),
            multipart_concurrency = crate::object_writer::max_upload_parallelism(),
            part_count = Empty,
            bytes_transferred = Empty,
            destination_size = Empty,
            validation = Empty,
            elapsed_ms = Empty,
        ),
        err
    )]
    async fn copy_via_stream_inner(
        &self,
        source_path: &Path,
        destination_store: &Self,
        destination_path: &Path,
        observer: Option<&dyn CopyObserver>,
        diagnostics: &CopyDiagnostics,
    ) -> Result<WriteResult> {
        let started_at = Instant::now();
        let report = |size: usize, event| {
            if let Some(observer) = observer {
                observer.observe(destination_path, size as u64, event);
            }
        };
        if self.has_direct_local_paths()
            && destination_store.has_direct_local_paths()
            && !destination_store.local_fsync
        {
            let source_size = diagnostics
                .run(CopyOperation::SourceMetadata, async {
                    std::fs::metadata(super::local::to_local_path(source_path))
                })
                .await
                .map_err(|source| {
                    let source = if source.kind() == std::io::ErrorKind::NotFound {
                        Error::not_found(source_path.to_string())
                    } else {
                        Error::from(source)
                    };
                    stream_copy_error("source metadata", source_path, destination_path, source)
                })?
                .len();
            let source_size = usize::try_from(source_size).map_err(|source| {
                stream_copy_error(
                    "source size conversion",
                    source_path,
                    destination_path,
                    source,
                )
            })?;
            Span::current().record("source_size", source_size as u64);

            report(source_size, CopyEvent::Transferring(0));
            let metrics = destination_store.io_tracker.begin_io("copy");
            let result = diagnostics
                .run(CopyOperation::NativeCopy, async {
                    super::local::copy_file(source_path, destination_path)
                })
                .await;
            metrics.record(&result, source_size as u64);
            result.map_err(|source| {
                stream_copy_error(
                    "local filesystem copy",
                    source_path,
                    destination_path,
                    source,
                )
            })?;

            report(source_size, CopyEvent::Validating);
            let destination_size = diagnostics
                .run(
                    CopyOperation::DestinationMetadata,
                    destination_store.size(destination_path),
                )
                .await
                .map_err(|source| {
                    stream_copy_error(
                        "destination validation",
                        source_path,
                        destination_path,
                        source,
                    )
                })?;
            Span::current().record("bytes_transferred", source_size as u64);
            Span::current().record("destination_size", destination_size);
            if destination_size != source_size as u64 {
                Span::current().record("validation", "failed");
                return Err(Error::io(format!(
                    "multipart_stream_copy destination size mismatch from {source_path} to \
                     {destination_path}: source_size={source_size}, \
                     destination_size={destination_size}"
                )));
            }

            Span::current().record("validation", "passed");
            Span::current().record("elapsed_ms", started_at.elapsed().as_millis() as u64);
            report(source_size, CopyEvent::Complete);
            return Ok(WriteResult {
                size: source_size,
                e_tag: None,
            });
        }

        let reader = self.open(source_path).await.map_err(|source| {
            stream_copy_error("source open", source_path, destination_path, source)
        })?;
        let source_size = diagnostics
            .run(CopyOperation::SourceMetadata, async {
                crate::traits::checked_usize(reader.size_u64().await?)
            })
            .await
            .map_err(|source| {
                stream_copy_error("source metadata", source_path, destination_path, source)
            })?;
        Span::current().record("source_size", source_size as u64);

        report(source_size, CopyEvent::Transferring(0));
        let mut writer = destination_store
            .create_with_diagnostics(destination_path, diagnostics)
            .await
            .map_err(|source| {
                stream_copy_error(
                    "destination writer creation",
                    source_path,
                    destination_path,
                    source,
                )
            })?;
        let read_chunk_size = usize::try_from(self.max_iop_size())
            .unwrap_or(usize::MAX)
            .max(1);
        Span::current().record("read_chunk_size", read_chunk_size as u64);
        let uses_object_writer =
            destination_store.scheme != "file" || !destination_store.has_direct_local_paths();
        let mut bytes_transferred = 0usize;
        if source_size > 0 {
            let first_range = 0..read_chunk_size.min(source_size);
            let mut current_range = first_range.clone();
            let read_range = |range: Range<usize>| {
                diagnostics.run(
                    CopyOperation::ReadRange {
                        start: range.start,
                        end: range.end,
                    },
                    reader.get_range_u64(range.start as u64..range.end as u64),
                )
            };
            let mut current_bytes = read_range(first_range).await.map_err(|source| {
                stream_copy_error("source read", source_path, destination_path, source)
            })?;

            loop {
                let expected_bytes = current_range.len();
                if current_bytes.len() != expected_bytes {
                    Span::current().record("validation", "failed");
                    return Err(Error::io(format!(
                        "multipart_stream_copy source range size mismatch from {source_path} to \
                         {destination_path}: range={current_range:?}, \
                         expected_bytes={expected_bytes}, actual_bytes={}",
                        current_bytes.len()
                    )));
                }
                bytes_transferred = bytes_transferred
                    .checked_add(current_bytes.len())
                    .ok_or_else(|| {
                        Error::io(format!(
                            "multipart_stream_copy byte count overflow from {source_path} to \
                             {destination_path}"
                        ))
                    })?;

                let write_chunk = async {
                    diagnostics
                        .run(
                            CopyOperation::Write {
                                offset: current_range.start,
                            },
                            async {
                                writer.write_all(&current_bytes).await?;
                                // Keep polling multipart creation while the next read is in flight.
                                // ObjectWriter::flush lets already spawned parts continue in parallel.
                                if bytes_transferred < source_size && uses_object_writer {
                                    writer.flush().await?;
                                }
                                Ok::<_, std::io::Error>(())
                            },
                        )
                        .await
                        .map_err(|source| {
                            stream_copy_error(
                                "destination write",
                                source_path,
                                destination_path,
                                source,
                            )
                        })?;
                    report(
                        source_size,
                        CopyEvent::Transferring(bytes_transferred as u64),
                    );
                    Result::Ok(())
                };
                if bytes_transferred == source_size {
                    write_chunk.await?;
                    break;
                }

                let range_end = bytes_transferred
                    .checked_add(read_chunk_size)
                    .unwrap_or(source_size)
                    .min(source_size);
                let next_range = bytes_transferred..range_end;
                let next_read = read_range(next_range.clone());
                let (write_result, next_bytes) = tokio::join!(write_chunk, next_read);
                write_result?;
                current_bytes = next_bytes.map_err(|source| {
                    stream_copy_error("source read", source_path, destination_path, source)
                })?;
                current_range = next_range;
            }
        }
        Span::current().record("bytes_transferred", bytes_transferred as u64);

        report(source_size, CopyEvent::Completing);
        let write_result = diagnostics
            .run(CopyOperation::Shutdown, Writer::shutdown(writer.as_mut()))
            .await
            .map_err(|source| {
                stream_copy_error(
                    "destination completion",
                    source_path,
                    destination_path,
                    source,
                )
            })?;
        if write_result.size != source_size {
            Span::current().record("validation", "failed");
            return Err(Error::io(format!(
                "multipart_stream_copy writer size mismatch from {source_path} to \
                 {destination_path}: source_size={source_size}, \
                 writer_size={}",
                write_result.size
            )));
        }

        report(source_size, CopyEvent::Validating);
        let destination_size = diagnostics
            .run(
                CopyOperation::DestinationMetadata,
                destination_store.size(destination_path),
            )
            .await
            .map_err(|source| {
                stream_copy_error(
                    "destination validation",
                    source_path,
                    destination_path,
                    source,
                )
            })?;
        Span::current().record("destination_size", destination_size);
        if destination_size != source_size as u64 {
            Span::current().record("validation", "failed");
            return Err(Error::io(format!(
                "multipart_stream_copy destination size mismatch from {source_path} to \
                 {destination_path}: source_size={source_size}, \
                 destination_size={destination_size}"
            )));
        }

        Span::current().record("validation", "passed");
        Span::current().record("elapsed_ms", started_at.elapsed().as_millis() as u64);
        report(source_size, CopyEvent::Complete);
        Ok(write_result)
    }

    /// Copy `from` to `to`. When `multipart_copy_fallback` is set, a source
    /// larger than `max_single_copy` is streamed through a multipart write
    /// instead of a single-shot server-side copy. Both are parameters so tests
    /// can drive the streaming path without a multi-gigabyte fixture or an S3
    /// endpoint.
    async fn copy_impl(
        &self,
        from: &Path,
        to: &Path,
        multipart_copy_fallback: bool,
        max_single_copy: u64,
        observer: Option<&dyn CopyObserver>,
        diagnostics: &CopyDiagnostics,
    ) -> Result<()> {
        if self.has_direct_local_paths() {
            // Native filesystem copies bypass the writer's file and directory syncs.
            if self.local_fsync {
                self.copy_via_stream(from, self, to).await?;
                return Ok(());
            }
            // Use std::fs::copy for local filesystem to support cross-filesystem copies
            let metrics = self.io_tracker.begin_io("copy");
            let result = super::local::copy_file(from, to);
            metrics.record(&result, 0);
            return result;
        }
        if multipart_copy_fallback {
            // Reuse the reader for both the size lookup (a single cached HEAD)
            // and the streamed copy, avoiding a separate HEAD request.
            let reader = self.open(from).await?;
            let size = diagnostics
                .run(CopyOperation::SourceMetadata, reader.size_u64())
                .await?;
            if size > max_single_copy {
                crate::traits::checked_usize(size)?;
                let mut writer = self.create_with_diagnostics(to, diagnostics).await?;
                copy_reader_with_progress(
                    writer.as_mut(),
                    reader.as_ref(),
                    diagnostics,
                    |accepted| {
                        if let Some(observer) = observer {
                            observer.observe(to, size, CopyEvent::Transferring(accepted as u64));
                        }
                    },
                )
                .await?;
                if let Some(observer) = observer {
                    observer.observe(to, size, CopyEvent::Completing);
                }
                diagnostics
                    .run(CopyOperation::Shutdown, Writer::shutdown(writer.as_mut()))
                    .await?;
                return Ok(());
            }
        }
        Ok(diagnostics
            .run(CopyOperation::NativeCopy, self.inner.copy(from, to))
            .await?)
    }

    /// Read a directory (start from base directory) and returns all sub-paths in the directory.
    ///
    /// This enumerates the whole prefix before it returns, however many children it holds.
    /// Use [`Self::read_dir_page`] to page through a directory instead.
    pub async fn read_dir(&self, dir_path: impl Into<Path>) -> Result<Vec<String>> {
        let path = dir_path.into();
        let path = Path::parse(&path)?;
        let output = self.inner.list_with_delimiter(Some(&path)).await?;
        Ok(output
            .common_prefixes
            .iter()
            .chain(output.objects.iter().map(|o| &o.location))
            .filter_map(|s| s.filename().map(|f| f.to_string()))
            .collect())
    }

    /// Non-recursive, path-segment delimited list of a single directory level.
    ///
    /// Unlike [`Self::list`], which recurses into the entire subtree, this returns
    /// only the immediate children of `prefix`: the child "directories" as
    /// [`ListResult::common_prefixes`] and the direct child files as
    /// [`ListResult::objects`].
    pub async fn list_with_delimiter(&self, prefix: Option<&Path>) -> Result<ListResult> {
        let mut result = self.inner.list_with_delimiter(prefix).await?;
        restore_file_locations(&mut result, prefix.unwrap_or(&Path::default()));
        Ok(result)
    }

    /// List objects recursively. On unordered stores, a retryable failure after
    /// the first entry is returned to the caller because resuming by lexical
    /// offset could silently omit entries.
    pub fn list(
        &self,
        path: Option<Path>,
    ) -> Pin<Box<dyn Stream<Item = Result<ObjectMeta>> + Send>> {
        Box::pin(
            ListRetryStream::new(self.inner.clone(), path, LIST_MAX_RETRIES)
                .with_lexical_ordering(self.list_is_lexically_ordered)
                .map(|m| m.map_err(|e| e.into())),
        )
    }

    /// Read all files (start from base directory) recursively
    ///
    /// unmodified_since can be specified to only return files that have not been modified since the given time.
    pub fn read_dir_all<'a, 'b>(
        &'a self,
        dir_path: impl Into<&'b Path> + Send,
        unmodified_since: Option<DateTime<Utc>>,
    ) -> BoxStream<'a, Result<ObjectMeta>> {
        self.inner.read_dir_all(dir_path, unmodified_since)
    }

    /// Check that the backend can list a directory before a recursive delete.
    /// Native directory deletion does not require a listing.
    #[doc(hidden)]
    pub async fn preflight_remove_dir_all(&self, path: &Path) -> Result<()> {
        if self.local_dir_operations.is_some()
            || (self.has_absolute_local_mapping() && self.is_local())
        {
            return Ok(());
        }
        match self.inner.list(Some(path)).try_next().await {
            Ok(_) | Err(object_store::Error::NotFound { .. }) => Ok(()),
            Err(object_store::Error::NotSupported { source }) => {
                Err(Error::not_supported_source(source))
            }
            Err(error) => Err(error.into()),
        }
    }

    /// Remove a directory recursively.
    pub async fn remove_dir_all(&self, dir_path: impl Into<Path>) -> Result<()> {
        let path = dir_path.into();
        let path = Path::parse(&path)?;

        if let Some(local_dir_operations) = &self.local_dir_operations {
            let metrics = self.io_tracker.begin_io("delete");
            let result = local_dir_operations.remove_dir_all(&path).await;
            metrics.record(&result, 0);
            return result;
        }
        if self.has_absolute_local_mapping() && self.is_local() {
            // The local file system provider needs to delete both files and directories.
            // Counted as a single delete request, matching how `delete_stream`
            // counts one batched request regardless of how many paths it removes.
            let metrics = self.io_tracker.begin_io("delete");
            let result = super::local::remove_dir_all(&path);
            metrics.record(&result, 0);
            return result;
        }
        // Discover directories through the wrapped listing before deleting files.
        // This also finds empty directories, which files-only listings omit.
        let directory_store = self.selected_directory_store();
        let mut directories = Vec::new();
        if directory_store.is_some() {
            let mut pending = vec![path.clone()];
            while let Some(directory) = pending.pop() {
                let listed = self.inner.list_with_delimiter(Some(&directory)).await?;
                for child in listed.common_prefixes {
                    // Some hierarchical stores include the requested directory.
                    if child != directory && child.prefix_matches(&directory) {
                        pending.push(child);
                    }
                }
                directories.push(directory);
            }
        }
        let files = self.inner.list(Some(&path)).map_ok(|entry| entry.location);
        // Feed one continuous stream so each backend retains its batching and concurrency.
        self.inner
            .delete_stream(files.boxed())
            .try_for_each(|_| future::ready(Ok(())))
            .await?;
        if let Some(directory_store) = directory_store {
            // The traversal records parents before descendants; reversing it
            // ensures a hierarchical backend never sees a nonempty directory.
            for directory in directories.into_iter().rev().filter(|path| !path.is_root()) {
                match directory_store.delete(&directory).await {
                    Ok(()) | Err(object_store::Error::NotFound { .. }) => {}
                    Err(error) => return Err(error.into()),
                }
            }
        }
        if self.has_absolute_local_mapping() && self.scheme == "file-object-store" {
            // file-object-store tries to do everything as similarly as possible to the remote
            // object stores. But we still have to delete the directory entries afterwards.
            return super::local::remove_dir_all(&path);
        }
        Ok(())
    }

    /// Prune verified direct children without rescanning unrelated sidecar directories.
    #[doc(hidden)]
    pub async fn prune_empty_children(&self, root: Path, children: HashSet<Path>) -> Result<()> {
        if !self.has_absolute_local_mapping() {
            return Ok(());
        }
        tokio::task::spawn_blocking(move || {
            let local = PathBuf::from(super::local::to_local_path(&root));
            if !std::fs::symlink_metadata(&local)?.is_dir() {
                return Ok(());
            }
            for child in children {
                if child.parent().as_ref() != Some(&root) {
                    continue;
                }
                // remove_dir never follows a symlink in the final component.
                if let Err(error) = std::fs::remove_dir(super::local::to_local_path(&child))
                    && !matches!(
                        error.kind(),
                        std::io::ErrorKind::NotFound
                            | std::io::ErrorKind::DirectoryNotEmpty
                            | std::io::ErrorKind::NotADirectory
                    )
                {
                    return Err(error.into());
                }
            }
            Ok(())
        })
        .await?
    }

    /// Remove eligible materialized empty directories below a local root.
    ///
    /// This is a no-op for object stores, which do not materialize directories.
    /// Traversal does not follow symbolic links. Directories in `retained_dirs` and their
    /// descendants are preserved. Other directories are removed only if they are empty and
    /// either appear in `verified_dirs` or predate `unmodified_since`. Passing `None` for
    /// `unmodified_since` disables the age check.
    ///
    /// ```
    /// # use std::collections::HashSet;
    /// # use chrono::Utc;
    /// # use lance_core::Result;
    /// # use lance_io::object_store::ObjectStore;
    /// # async fn remove_stale_index_dirs(store: &ObjectStore) -> Result<()> {
    /// store
    ///     .remove_empty_dirs(
    ///         "dataset/_indices",
    ///         HashSet::new(),
    ///         HashSet::new(),
    ///         Some(Utc::now()),
    ///     )
    ///     .await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn remove_empty_dirs(
        &self,
        root_path: impl Into<Path>,
        retained_dirs: HashSet<Path>,
        verified_dirs: HashSet<Path>,
        unmodified_since: Option<DateTime<Utc>>,
    ) -> Result<()> {
        if !self.has_absolute_local_mapping() {
            return Ok(());
        }

        let path = Path::parse(root_path.into())?;
        let metrics = self.io_tracker.begin_io("delete");
        let result = tokio::task::spawn_blocking(move || {
            super::local::remove_empty_dirs(&path, &retained_dirs, &verified_dirs, unmodified_since)
        })
        .await
        .map_err(|error| Error::io(format!("empty-directory cleanup task failed: {error}")))?;
        metrics.record(&result, 0);
        result
    }

    /// Delete every location in the stream, up to `io_parallelism` at a time.
    ///
    /// Deleting serially costs a round trip per object — ~30/s against a cloud store,
    /// which is days for a table with millions of unreferenced files.
    ///
    /// `ObjectStore::delete_stream` would also batch (S3: 1000 keys per request) but
    /// needs a `'static` stream of `object_store::Result`; callers pass a borrowed
    /// stream of `lance_core::Result`. Using it means changing this signature.
    ///
    /// Order is not preserved; no caller may depend on it.
    ///
    /// A location that is already gone counts as removed. Callers list first and
    /// delete after, so a concurrent writer or a second cleanup can remove a path in
    /// between; failing there would abandon an entire sweep over one absent object.
    pub fn remove_stream<'a>(
        &'a self,
        locations: BoxStream<'a, Result<Path>>,
    ) -> BoxStream<'a, Result<Path>> {
        let store = Arc::clone(&self.inner);
        locations
            .map(move |location| {
                let store = Arc::clone(&store);
                async move {
                    let location = location?;
                    match store.delete(&location).await {
                        Ok(()) => Ok(location),
                        Err(object_store::Error::NotFound { .. }) => Ok(location),
                        Err(error) => Err(error.into()),
                    }
                }
            })
            .buffer_unordered(self.io_parallelism())
            .boxed()
    }

    /// Check a file exists.
    pub async fn exists(&self, path: &Path) -> Result<bool> {
        match self.inner.head(path).await {
            Ok(_) => Ok(true),
            Err(object_store::Error::NotFound { path: _, source: _ }) => Ok(false),
            Err(e) => Err(e.into()),
        }
    }

    /// Get file size.
    pub async fn size(&self, path: &Path) -> Result<u64> {
        Ok(self.inner.head(path).await?.size)
    }

    /// Convenience function to open a reader and read all the bytes
    pub async fn read_one_all(&self, path: &Path) -> Result<Bytes> {
        let reader = self.open(path).await?;
        Ok(reader.get_all().await?)
    }

    /// Convenience function open a reader and make a single request
    ///
    /// If you will be making multiple requests to the path it is more efficient to call [`Self::open`]
    /// and then call [`Reader::get_range_u64`] multiple times.
    pub async fn read_one_range(&self, path: &Path, range: Range<usize>) -> Result<Bytes> {
        let reader = self.open(path).await?;
        Ok(reader
            .get_range_u64(range.start as u64..range.end as u64)
            .await?)
    }
}

/// Options that can be set for multiple object stores
#[derive(PartialEq, Eq, Hash, Clone, Debug, Copy)]
pub enum LanceConfigKey {
    /// Number of times to retry a download that fails
    DownloadRetryCount,
}

impl FromStr for LanceConfigKey {
    type Err = Error;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "download_retry_count" => Ok(Self::DownloadRetryCount),
            _ => Err(Error::invalid_input_source(
                format!("Invalid LanceConfigKey: {}", s).into(),
            )),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct StorageOptions(pub HashMap<String, String>);

impl StorageOptions {
    #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
    fn as_cloud_options<K>(&self) -> HashMap<K, String>
    where
        K: FromStr + AsRef<str> + Eq + std::hash::Hash,
    {
        let mut options: HashMap<K, (&str, &str)> = HashMap::new();
        for (source_key, value) in &self.0 {
            let Ok(config_key) = K::from_str(&source_key.to_ascii_lowercase()) else {
                continue;
            };
            let source_key = source_key.as_str();
            let canonical_key = config_key.as_ref();
            // Rank spellings so conflicting aliases cannot depend on HashMap iteration order.
            if let Some((selected_key, _)) = options.get(&config_key)
                && (
                    !source_key.eq_ignore_ascii_case(canonical_key),
                    source_key != canonical_key,
                    source_key,
                ) >= (
                    !selected_key.eq_ignore_ascii_case(canonical_key),
                    *selected_key != canonical_key,
                    *selected_key,
                )
            {
                continue;
            }
            options.insert(config_key, (source_key, value.as_str()));
        }
        options
            .into_iter()
            .map(|(key, (_, value))| (key, value.to_string()))
            .collect()
    }

    #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
    fn merge_env_options(
        &mut self,
        env_options: impl IntoIterator<
            Item = (impl AsRef<std::ffi::OsStr>, impl AsRef<std::ffi::OsStr>),
        >,
        canonical_key: impl Fn(&str) -> Option<String>,
    ) {
        // Aliases must block environment defaults without rewriting the caller's keys.
        let mut configured_keys: HashSet<String> = self
            .0
            .keys()
            .filter_map(|key| canonical_key(&key.to_ascii_lowercase()))
            .collect();
        for (key, value) in env_options {
            if let (Some(key), Some(value)) = (key.as_ref().to_str(), value.as_ref().to_str())
                && let Some(config_key) = canonical_key(&key.to_ascii_lowercase())
                && configured_keys.insert(config_key.clone())
            {
                self.0.insert(config_key, value.to_string());
            }
        }
    }

    /// Create a new instance of [`StorageOptions`]
    ///
    /// Environment variables supply `allow_http`, `client_max_retries` and
    /// `client_retry_timeout` only when the caller has not set them, in any case
    /// or spelling the readers accept.
    pub fn new(options: HashMap<String, String>) -> Self {
        let mut options = options;
        if !options
            .keys()
            .any(|key| key.to_ascii_lowercase().contains("allow_http"))
        {
            // AWS_ALLOW_HTTP wins over the Azure variables, as before.
            let env_value = [
                "AWS_ALLOW_HTTP",
                "AZURE_STORAGE_USE_HTTP",
                "AZURE_STORAGE_ALLOW_HTTP",
            ]
            .into_iter()
            .find_map(|key| std::env::var(key).ok());
            if let Some(value) = env_value {
                options.insert("allow_http".into(), value);
            }
        }
        for (option, env_key) in [
            ("client_max_retries", "OBJECT_STORE_CLIENT_MAX_RETRIES"),
            ("client_retry_timeout", "OBJECT_STORE_CLIENT_RETRY_TIMEOUT"),
        ] {
            if !options.keys().any(|key| key.eq_ignore_ascii_case(option))
                && let Ok(value) = std::env::var(env_key)
            {
                options.insert(option.into(), value);
            }
        }
        Self(options)
    }

    /// Denotes if unsecure connections via http are allowed
    pub fn allow_http(&self) -> bool {
        self.0.iter().any(|(key, value)| {
            key.to_ascii_lowercase().contains("allow_http") & str_is_truthy(value)
        })
    }

    /// Byte gap below which the I/O scheduler merges two reads of one file
    /// into a single request, overriding the store's default.
    pub fn block_size(&self) -> Result<Option<usize>> {
        let Some((_, value)) = self
            .0
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case("block_size"))
        else {
            return Ok(None);
        };
        let block_size = value.trim().parse::<usize>().map_err(|err| {
            Error::invalid_input(format!(
                "storage option block_size must be a number of bytes, got `{value}`: {err}"
            ))
        })?;
        Ok(Some(block_size))
    }

    /// Minimum cache size at which the session's object store registry sweeps
    /// out entries whose store is no longer in use; `0` disables the sweep.
    /// See [`ObjectStoreRegistry::get_store()`].
    pub fn object_store_cache_prune_threshold(&self) -> Result<Option<usize>> {
        let Some((_, value)) = self
            .0
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(OBJECT_STORE_CACHE_PRUNE_THRESHOLD_OPTION))
        else {
            return Ok(None);
        };
        let threshold = value.trim().parse::<usize>().map_err(|err| {
            Error::invalid_input(format!(
                "storage option {OBJECT_STORE_CACHE_PRUNE_THRESHOLD_OPTION} must be a \
                 non-negative integer, got `{value}`: {err}"
            ))
        })?;
        Ok(Some(threshold))
    }

    fn local_bool(&self, option: &str) -> Result<bool> {
        let Some((_, value)) = self
            .0
            .iter()
            .filter(|(key, _)| key.eq_ignore_ascii_case(option))
            .min_by_key(|(key, _)| (key.as_str() != option, key.as_str()))
        else {
            return Ok(false);
        };
        match value.trim().to_ascii_lowercase().as_str() {
            "true" => Ok(true),
            "false" => Ok(false),
            _ => Err(Error::invalid_input(format!(
                "storage option {option} must be `true` or `false`, got `{value}`"
            ))),
        }
    }

    /// Number of times to retry a download that fails
    pub fn download_retry_count(&self) -> usize {
        self.0
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case("download_retry_count"))
            .map(|(_, value)| value.parse::<usize>().unwrap_or(3))
            .unwrap_or(3)
    }

    /// Max retry times to set in RetryConfig for object store client
    pub fn client_max_retries(&self) -> usize {
        self.0
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case("client_max_retries"))
            .and_then(|(_, value)| value.parse::<usize>().ok())
            .unwrap_or(3)
    }

    /// Seconds of timeout to set in RetryConfig for object store client
    pub fn client_retry_timeout(&self) -> u64 {
        self.0
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case("client_retry_timeout"))
            .and_then(|(_, value)| value.parse::<u64>().ok())
            .unwrap_or(180)
    }

    #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
    fn client_retry_config(&self) -> Result<object_store::RetryConfig> {
        self.resolve_client_retry_config(|key| std::env::var(key).ok())
    }

    #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
    fn resolve_client_retry_config(
        &self,
        get_env: impl Fn(&str) -> Option<String>,
    ) -> Result<object_store::RetryConfig> {
        fn resolve<T: FromStr>(
            options: &StorageOptions,
            key: &str,
            env_key: &str,
            default: T,
            get_env: &impl Fn(&str) -> Option<String>,
        ) -> Result<T> {
            let from_options = options.0.get(key).or_else(|| {
                options
                    .0
                    .iter()
                    .filter(|(candidate, _)| candidate.eq_ignore_ascii_case(key))
                    .min_by_key(|(candidate, _)| *candidate)
                    .map(|(_, value)| value)
            });
            let parse = |name: &str, value: &str| {
                value.parse().map_err(|_| {
                    Error::invalid_input(format!("Invalid value for {name}: '{value}'"))
                })
            };
            if let Some(value) = from_options {
                parse(key, value)
            } else if let Some(value) = get_env(env_key) {
                parse(env_key, &value)
            } else {
                Ok(default)
            }
        }

        let defaults = object_store::BackoffConfig::default();
        let init_ms = resolve(
            self,
            "client_backoff_init_ms",
            "LANCE_CLIENT_BACKOFF_INIT_MS",
            defaults.init_backoff.as_millis() as u64,
            &get_env,
        )?;
        let max_ms = resolve(
            self,
            "client_backoff_max_ms",
            "LANCE_CLIENT_BACKOFF_MAX_MS",
            defaults.max_backoff.as_millis() as u64,
            &get_env,
        )?;
        let base = resolve(
            self,
            "client_backoff_base",
            "LANCE_CLIENT_BACKOFF_BASE",
            defaults.base,
            &get_env,
        )?;
        if init_ms == 0 {
            return Err(Error::invalid_input(
                "client_backoff_init_ms must be greater than zero",
            ));
        }
        if init_ms > max_ms {
            return Err(Error::invalid_input(format!(
                "client_backoff_init_ms ({init_ms}) must not exceed client_backoff_max_ms ({max_ms})"
            )));
        }
        let init_backoff = Duration::from_millis(init_ms);
        let max_backoff = Duration::from_millis(max_ms);
        // object_store samples from an exclusive range bounded by delay * base.
        if init_backoff.as_secs_f64() * base <= init_backoff.as_secs_f64()
            || !(max_backoff.as_secs_f64() * base).is_finite()
        {
            return Err(Error::invalid_input(format!(
                "client_backoff_base must be greater than 1.0 and yield a finite backoff range \
                 for client_backoff_init_ms ({init_ms}) and client_backoff_max_ms ({max_ms}), got {base}"
            )));
        }
        Ok(object_store::RetryConfig {
            backoff: object_store::BackoffConfig {
                init_backoff,
                max_backoff,
                base,
            },
            max_retries: self.client_max_retries(),
            retry_timeout: Duration::from_secs(self.client_retry_timeout()),
        })
    }

    pub fn get(&self, key: &str) -> Option<&String> {
        self.0.get(key)
    }

    /// Build [`ClientOptions`] with default headers extracted from `headers.*` keys.
    ///
    /// Keys prefixed with `headers.` are parsed into HTTP headers. For example,
    /// `headers.x-ms-version = 2023-11-03` results in a default header
    /// `x-ms-version: 2023-11-03`.
    ///
    /// Returns an error if any `headers.*` key has an invalid header name or value.
    #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
    pub fn client_options(&self) -> Result<ClientOptions> {
        let mut headers = HeaderMap::new();
        for (key, value) in &self.0 {
            if let Some(header_name) = key.strip_prefix("headers.") {
                let name = header_name
                    .parse::<http::header::HeaderName>()
                    .map_err(|e| {
                        Error::invalid_input(format!("invalid header name '{header_name}': {e}"))
                    })?;
                let val = HeaderValue::from_str(value).map_err(|e| {
                    Error::invalid_input(format!("invalid header value for '{header_name}': {e}"))
                })?;
                headers.insert(name, val);
            }
        }
        let mut client_options = ClientOptions::default();
        if !headers.is_empty() {
            client_options = client_options.with_default_headers(headers);
        }
        Ok(client_options)
    }

    /// Get the expiration time in milliseconds since epoch, if present
    pub fn expires_at_millis(&self) -> Option<u64> {
        self.0
            .get(EXPIRES_AT_MILLIS_KEY)
            .and_then(|s| s.parse::<u64>().ok())
    }
}

impl From<HashMap<String, String>> for StorageOptions {
    fn from(value: HashMap<String, String>) -> Self {
        Self::new(value)
    }
}

static DEFAULT_OBJECT_STORE_REGISTRY: std::sync::LazyLock<ObjectStoreRegistry> =
    std::sync::LazyLock::new(ObjectStoreRegistry::default);

impl ObjectStore {
    /// Wrap an object store implementation with Lance I/O behavior.
    ///
    /// `storage_options` may contain `scheduler_error_mode`. Valid values are
    /// `best_effort` and `fail_fast`. Because this legacy constructor is
    /// infallible, an invalid value is logged and falls back to `best_effort`.
    /// Use [`Self::try_new`] when invalid storage options must be rejected.
    /// Invalid I/O parallelism (including `LANCE_IO_THREADS`) panics; use
    /// [`Self::try_new`] to receive a validation error instead.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        store: Arc<DynObjectStore>,
        location: Url,
        block_size: Option<usize>,
        wrapper: Option<Arc<dyn WrappingObjectStore>>,
        use_constant_size_upload_parts: bool,
        list_is_lexically_ordered: bool,
        io_parallelism: usize,
        download_retry_count: usize,
        storage_options: Option<&HashMap<String, String>>,
    ) -> Self {
        let scheduler_error_mode = match parse_scheduler_error_mode(storage_options) {
            Ok(mode) => mode,
            Err(error) => {
                log::warn!(
                    "{error}; ObjectStore::new is falling back to best_effort. Use ObjectStore::try_new to reject invalid storage options"
                );
                SchedulerErrorMode::BestEffort
            }
        };
        let store_prefix = Self::direct_store_prefix(&location, storage_options).unwrap();
        Self::new_with_scheduler_error_mode(
            store,
            location,
            block_size,
            wrapper,
            use_constant_size_upload_parts,
            list_is_lexically_ordered,
            io_parallelism,
            download_retry_count,
            scheduler_error_mode,
            store_prefix,
        )
        .unwrap_or_else(|error| panic!("{error}"))
    }

    /// Wrap an object store implementation and validate Lance storage options.
    ///
    /// This is the fallible counterpart to [`Self::new`]. Implementations of
    /// [`ObjectStoreProvider::new_store`] should use [`Self::try_new_for_provider`]
    /// to leave instrumentation to the registry. A store returned through
    /// [`ObjectStoreRegistry`] is validated by the registry independently of
    /// which constructor its provider uses.
    /// Also rejects zero I/O parallelism and invalid `LANCE_IO_THREADS` values.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::{collections::HashMap, sync::Arc};
    ///
    /// use lance_io::object_store::ObjectStore;
    /// use object_store::memory::InMemory;
    /// use url::Url;
    ///
    /// # fn build_store() -> lance_core::Result<()> {
    /// let storage_options = HashMap::from([(
    ///     "scheduler_error_mode".to_string(),
    ///     "fail_fast".to_string(),
    /// )]);
    /// let _store = ObjectStore::try_new(
    ///     Arc::new(InMemory::new()),
    ///     Url::parse("memory:///").expect("valid memory URL"),
    ///     None,
    ///     None,
    ///     false,
    ///     true,
    ///     64,
    ///     3,
    ///     Some(&storage_options),
    /// )?;
    /// # Ok(())
    /// # }
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        store: Arc<DynObjectStore>,
        location: Url,
        block_size: Option<usize>,
        wrapper: Option<Arc<dyn WrappingObjectStore>>,
        use_constant_size_upload_parts: bool,
        list_is_lexically_ordered: bool,
        io_parallelism: usize,
        download_retry_count: usize,
        storage_options: Option<&HashMap<String, String>>,
    ) -> Result<Self> {
        let scheduler_error_mode = parse_scheduler_error_mode(storage_options)?;
        let store_prefix = Self::direct_store_prefix(&location, storage_options)?;
        Self::new_with_scheduler_error_mode(
            store,
            location,
            block_size,
            wrapper,
            use_constant_size_upload_parts,
            list_is_lexically_ordered,
            io_parallelism,
            download_retry_count,
            scheduler_error_mode,
            store_prefix,
        )
    }

    /// Like [`Self::try_new`], but labels the store with the given `store_prefix`.
    ///
    /// [`Self::try_new`] asks the provider the default [`ObjectStoreRegistry`] holds for
    /// `location`'s scheme for the prefix, and logs a warning and guesses
    /// `<scheme>$<authority>` when that registry has no such provider. A provider registered
    /// under its own scheme in another registry computes the prefix itself and passes it here.
    ///
    /// `store_prefix` must be what that provider's
    /// [`ObjectStoreProvider::calculate_object_store_prefix`] returns for `location` and
    /// `storage_options`. It uniquely identifies the backing store, and wrappers and metrics
    /// key on it, so it must agree with the prefix the registry computes for the same store.
    /// It is used as given, without validation.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    ///
    /// use lance_io::object_store::ObjectStore;
    /// use object_store::memory::InMemory;
    /// use url::Url;
    ///
    /// # fn main() -> lance_core::Result<()> {
    /// let store = ObjectStore::try_new_with_store_prefix(
    ///     Arc::new(InMemory::new()),
    ///     Url::parse("example://bucket/").expect("valid URL"),
    ///     "example$bucket",
    ///     None,
    ///     None,
    ///     false,
    ///     true,
    ///     64,
    ///     3,
    ///     None,
    /// )?;
    /// assert_eq!(store.store_prefix, "example$bucket");
    /// # Ok(())
    /// # }
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn try_new_with_store_prefix(
        store: Arc<DynObjectStore>,
        location: Url,
        store_prefix: impl Into<String>,
        block_size: Option<usize>,
        wrapper: Option<Arc<dyn WrappingObjectStore>>,
        use_constant_size_upload_parts: bool,
        list_is_lexically_ordered: bool,
        io_parallelism: usize,
        download_retry_count: usize,
        storage_options: Option<&HashMap<String, String>>,
    ) -> Result<Self> {
        let scheduler_error_mode = parse_scheduler_error_mode(storage_options)?;
        Self::new_with_scheduler_error_mode(
            store,
            location,
            block_size,
            wrapper,
            use_constant_size_upload_parts,
            list_is_lexically_ordered,
            io_parallelism,
            download_retry_count,
            scheduler_error_mode,
            store_prefix.into(),
        )
    }

    /// Construct the physical store returned by [`ObjectStoreProvider::new_store`].
    ///
    /// Validates storage options and I/O parallelism, but leaves tracing, metering,
    /// wrappers and I/O tracking to [`ObjectStoreRegistry`]. For standalone use,
    /// use [`Self::try_new_with_store_prefix`] instead. `store_prefix` must be the
    /// value returned by [`ObjectStoreProvider::calculate_object_store_prefix`].
    ///
    /// ```
    /// use std::sync::Arc;
    /// use lance_io::object_store::ObjectStore;
    /// use object_store::memory::InMemory;
    /// use url::Url;
    ///
    /// # fn build_provider_store() -> lance_core::Result<()> {
    /// let store = ObjectStore::try_new_for_provider(
    ///     Arc::new(InMemory::new()),
    ///     Url::parse("example://bucket/").expect("valid URL"),
    ///     "example$bucket", None, false, true, 64, 3, None,
    /// )?;
    /// assert_eq!(store.store_prefix, "example$bucket");
    /// # Ok(())
    /// # }
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn try_new_for_provider(
        store: Arc<DynObjectStore>,
        location: Url,
        store_prefix: impl Into<String>,
        block_size: Option<usize>,
        use_constant_size_upload_parts: bool,
        list_is_lexically_ordered: bool,
        io_parallelism: usize,
        download_retry_count: usize,
        storage_options: Option<&HashMap<String, String>>,
    ) -> Result<Self> {
        Self::new_uninstrumented(
            store,
            location,
            block_size,
            use_constant_size_upload_parts,
            list_is_lexically_ordered,
            io_parallelism,
            download_retry_count,
            parse_scheduler_error_mode(storage_options)?,
            store_prefix.into(),
        )
    }

    fn direct_store_prefix(
        location: &Url,
        storage_options: Option<&HashMap<String, String>>,
    ) -> Result<String> {
        match DEFAULT_OBJECT_STORE_REGISTRY.get_provider(location.scheme()) {
            Some(provider) => provider.calculate_object_store_prefix(location, storage_options),
            None => {
                let store_prefix = format!("{}${}", location.scheme(), location.authority());
                log::warn!(
                    "Guessing that object store prefix is {}, since object store scheme is not found in registry.",
                    store_prefix
                );
                Ok(store_prefix)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_scheduler_error_mode(
        store: Arc<DynObjectStore>,
        location: Url,
        block_size: Option<usize>,
        wrapper: Option<Arc<dyn WrappingObjectStore>>,
        use_constant_size_upload_parts: bool,
        list_is_lexically_ordered: bool,
        io_parallelism: usize,
        download_retry_count: usize,
        scheduler_error_mode: SchedulerErrorMode,
        store_prefix: String,
    ) -> Result<Self> {
        let metrics_base = metrics_base(&store_prefix, &location);
        let mut store = Self::new_uninstrumented(
            store,
            location,
            block_size,
            use_constant_size_upload_parts,
            list_is_lexically_ordered,
            io_parallelism,
            download_retry_count,
            scheduler_error_mode,
            store_prefix,
        )?;
        meter_store(&mut store.inner, &mut store.io_tracker, &metrics_base);

        if let Some(wrapper) = wrapper {
            let (inner, external) = wrapper.wrap_with_external_blobs(
                &store.store_prefix,
                store.inner.clone(),
                store.inner,
            );
            store.inner = inner;
            store.external_blob_inner =
                Some(ExternalBlobStore::new(store.io_tracker.wrap("", external)));
        }

        store.inner = store.io_tracker.wrap("", store.inner);
        Ok(store)
    }

    #[allow(clippy::too_many_arguments)]
    fn new_uninstrumented(
        store: Arc<DynObjectStore>,
        location: Url,
        block_size: Option<usize>,
        use_constant_size_upload_parts: bool,
        list_is_lexically_ordered: bool,
        io_parallelism: usize,
        download_retry_count: usize,
        scheduler_error_mode: SchedulerErrorMode,
        store_prefix: String,
    ) -> Result<Self> {
        let scheme = location.scheme();
        validate_io_parallelism(io_parallelism)?;
        let io_parallelism =
            ObjectStoreParams::default().resolved_io_parallelism(io_parallelism)?;
        let has_explicit_block_size = block_size.is_some();
        let block_size = block_size.unwrap_or_else(|| infer_block_size(scheme));

        Ok(Self {
            inner: store,
            external_blob_inner: None,
            _external_blob_origin: None,
            mutation_backend: None,
            opendal_path_encoding: None,
            commit_handler_type: None,
            native_s3_lister_backend: None,
            builtin_physical_store: None,
            local_dir_operations: None,
            directory_store: None,
            local_fsync: false,
            scheme: scheme.into(),
            block_size,
            has_explicit_block_size,
            max_iop_size: *DEFAULT_MAX_IOP_SIZE,
            use_constant_size_upload_parts,
            list_is_lexically_ordered,
            io_parallelism,
            download_retry_count,
            scheduler_error_mode,
            io_tracker: IOTracker::default(),
            store_prefix,
            // Type-erased on the way in, so there is no telling if it can paginate.
            paginated_lister: None,
        })
    }
}

/// Wall time of a scan's decode tasks in nanoseconds, summed over tasks and
/// labelled like the store's object store metrics (`base`, and `dataset` in
/// dataset mode). Tasks run concurrently, so the counter's rate is the number
/// of batches decoding at once. Mirrors the scan node's `decode_time` plan
/// metric, as a cumulative counter a scrape can read while the scan runs.
pub const METRIC_SCAN_DECODE_TIME: &str = "lance_scan_decode_time_nanoseconds_total";
/// Time scan partitions spent waiting for their next batch's I/O to be
/// scheduled, in nanoseconds, labelled like [`METRIC_SCAN_DECODE_TIME`].
/// Mirrors the scan node's `task_wait_time` plan metric.
pub const METRIC_SCAN_TASK_WAIT_TIME: &str = "lance_scan_task_wait_time_nanoseconds_total";

/// A cumulative counter on the `metrics` facade carrying a store's labels; see
/// [`ObjectStore::counter`]. A no-op without the `metrics` feature.
pub struct StoreCounter(#[cfg(feature = "metrics")] ::metrics::Counter);

impl StoreCounter {
    /// Add `value` to the counter. This is a no-op without the `metrics`
    /// feature.
    pub fn increment(&self, value: u64) {
        #[cfg(feature = "metrics")]
        self.0.increment(value);
        #[cfg(not(feature = "metrics"))]
        let _ = value;
    }
}

/// Wrap `inner` so its operations publish metrics labelled by `store_prefix`,
/// and label `io_tracker` with the same prefix so the local reads and writes
/// that bypass `inner` publish under it too.
///
/// The two go together on purpose: a store metered on one path but not the other
/// would report a partial picture that reads like a complete one. Every
/// constructor that hands an [`ObjectStore`] to a caller must route its `inner`
/// through here, or through nothing at all.
#[cfg(feature = "metrics")]
fn meter_store(inner: &mut Arc<dyn OSObjectStore>, io_tracker: &mut IOTracker, base: &str) {
    use crate::object_store::metrics::ObjectStoreMetricsExt;
    io_tracker.set_metrics_base(base);
    *inner = inner.clone().metered(base.to_owned());
}

#[cfg(not(feature = "metrics"))]
fn meter_store(_inner: &mut Arc<dyn OSObjectStore>, _io_tracker: &mut IOTracker, _base: &str) {}

/// The `base` metrics label for a store opened at `location`; see
/// [`metrics::metrics_base`]. Without the `metrics` feature the label is unused
/// and the prefix keeps the registry cache keyed per bucket as before.
#[cfg(feature = "metrics")]
pub(crate) fn metrics_base(store_prefix: &str, location: &Url) -> String {
    metrics::metrics_base(metrics::base_label_mode(), store_prefix, location)
}

#[cfg(not(feature = "metrics"))]
pub(crate) fn metrics_base(store_prefix: &str, _location: &Url) -> String {
    store_prefix.to_owned()
}

fn infer_block_size(scheme: &str) -> usize {
    // Block size: On local file systems, we use 4KB block size. On cloud
    // object stores, we use 64KB block size. This is generally the largest
    // block size where we don't see a latency penalty.
    match scheme {
        "file" => 4 * 1024,
        _ => 64 * 1024,
    }
}

#[cfg(test)]
mod tests {

    #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
    #[test]
    fn test_params_with_different_http_connectors_are_not_shared() {
        use crate::object_store::test_utils::RecordingConnector;
        use std::hash::{BuildHasher, RandomState};

        let one: Arc<dyn object_store::client::HttpConnector> =
            Arc::new(RecordingConnector::default());
        let other: Arc<dyn object_store::client::HttpConnector> =
            Arc::new(RecordingConnector::default());
        let with = |connector: &Arc<dyn object_store::client::HttpConnector>| ObjectStoreParams {
            http_connector: Some(connector.clone()),
            ..Default::default()
        };
        let hasher = RandomState::new();
        assert_eq!(with(&one), with(&one));
        assert_eq!(hasher.hash_one(with(&one)), hasher.hash_one(with(&one)));
        assert_ne!(with(&one), with(&other));
        assert_ne!(with(&one), ObjectStoreParams::default());
    }
    use super::*;
    use bytes::Bytes;
    use lance_core::utils::tempfile::{TempStdDir, TempStdFile, TempStrDir};
    use lance_derive::async_trait;
    #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
    use object_store::client::{
        HttpClient, HttpConnector, HttpError, HttpRequest, HttpResponse, HttpResponseBody,
        HttpService,
    };
    use object_store::memory::InMemory;
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, PutMultipartOptions,
        PutOptions, PutPayload, PutResult, Result as OSResult, UploadPart,
    };
    use rstest::rstest;
    use serial_test::serial;

    #[cfg(any(feature = "gcp", feature = "azure"))]
    #[rstest]
    #[cfg_attr(
        feature = "gcp",
        case::gcs("gs://bucket/tag", "x-goog-if-generation-match", "17")
    )]
    #[cfg_attr(
        feature = "azure",
        case::azure("az://container/tag", "if-match", "\"write-17\"")
    )]
    #[tokio::test]
    async fn test_cloud_generation_update(
        #[case] uri: &str,
        #[case] condition: &str,
        #[case] validator: &str,
    ) {
        use wiremock::{
            Mock, MockServer, ResponseTemplate,
            matchers::{header, method},
        };
        let server = MockServer::start().await;
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([
                    ("google_base_url".into(), server.uri()),
                    ("google_storage_token".into(), "token".into()),
                    ("azure_storage_account_name".into(), "account".into()),
                    ("azure_storage_endpoint".into(), server.uri()),
                    ("azure_skip_signature".into(), "true".into()),
                    ("allow_http".into(), "true".into()),
                    ("use_opendal".into(), "false".into()),
                    ("client_max_retries".into(), "2".into()),
                    ("client_backoff_init_ms".into(), "1".into()),
                ]),
            ))),
            ..Default::default()
        };
        let (store, path) = ObjectStore::from_uri_and_params(
            Arc::new(ObjectStoreRegistry::default()),
            uri,
            &params,
        )
        .await
        .unwrap();
        let response = ResponseTemplate::new(200)
            .insert_header("last-modified", "Tue, 05 Nov 2024 15:01:15 GMT")
            .insert_header("etag", "\"write-17\"")
            .insert_header("x-goog-generation", "17")
            .set_body_bytes("old");
        Mock::given(method("GET"))
            .respond_with(response)
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("PUT"))
            .and(header(condition, validator))
            .respond_with(ResponseTemplate::new(412))
            .expect(1)
            .mount(&server)
            .await;
        let (body, version) = store
            .read_for_generation_update(&path)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(body.as_ref(), b"old");
        let chunk = Bytes::from_static(&[0; 65536]);
        let count = crate::object_writer::initial_upload_size() / chunk.len() + 1;
        let large = std::iter::repeat_n(chunk, count).collect::<PutPayload>();
        assert!(matches!(
            store
                .replace_if_current(&path, large, version.clone())
                .await,
            Err(object_store::Error::NotSupported { .. })
        ));
        assert!(matches!(
            store
                .replace_if_current(&path, "new".into(), version.clone())
                .await,
            Err(object_store::Error::Precondition { .. })
        ));
        server.verify().await;
        server.reset().await;
        // A gateway can lose the success response after the new generation is visible.
        let published = Arc::new(AtomicBool::new(false));
        let object = published.clone();
        Mock::given(method("PUT"))
            .and(header(condition, validator))
            .respond_with(move |request: &wiremock::Request| {
                assert_eq!(request.body.as_slice(), b"new");
                if object.swap(true, Ordering::Relaxed) {
                    ResponseTemplate::new(412)
                } else {
                    ResponseTemplate::new(504)
                }
            })
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .respond_with(move |_: &wiremock::Request| {
                assert!(published.load(Ordering::Relaxed));
                ResponseTemplate::new(200)
                    .insert_header("last-modified", "Tue, 05 Nov 2024 15:01:15 GMT")
                    .insert_header("etag", "\"write-18\"")
                    .insert_header("x-goog-generation", "18")
                    .set_body_bytes("new")
            })
            .expect(1)
            .mount(&server)
            .await;
        let error = store
            .replace_if_current(&path, "new".into(), version)
            .await
            .unwrap_err();
        assert!(
            matches!(error, object_store::Error::Generic { .. }),
            "{error}"
        );
        assert_eq!(
            store
                .read_for_generation_update(&path)
                .await
                .unwrap()
                .unwrap()
                .0
                .as_ref(),
            b"new"
        );
        server.verify().await;
        server.reset().await;
        Mock::given(method("GET"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("last-modified", "Tue, 05 Nov 2024 15:01:15 GMT")
                    .insert_header(
                        "etag",
                        if uri.starts_with("gs:") {
                            "\"content\""
                        } else {
                            "*"
                        },
                    )
                    .set_body_bytes("old"),
            )
            .mount(&server)
            .await;
        assert!(store.read_for_generation_update(&path).await.is_err());
    }
    use std::env::set_current_dir;
    use std::fmt::{Display, Formatter};
    use std::fs::{create_dir_all, write};
    use std::ops::Range;
    use std::path::Path as StdPath;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
    #[rstest]
    #[case::defaults(&[], &[], 100, 15_000, 2.0)]
    #[case::environment(
        &[],
        &[("LANCE_CLIENT_BACKOFF_INIT_MS", "25"), ("LANCE_CLIENT_BACKOFF_MAX_MS", "500"), ("LANCE_CLIENT_BACKOFF_BASE", "3.0")],
        25, 500, 3.0
    )]
    #[case::options_override_environment(
        &[("CLIENT_BACKOFF_INIT_MS", "50"), ("Client_Backoff_Max_Ms", "750"), ("client_backoff_base", "4.0")],
        &[("LANCE_CLIENT_BACKOFF_INIT_MS", "invalid"), ("LANCE_CLIENT_BACKOFF_MAX_MS", "invalid"), ("LANCE_CLIENT_BACKOFF_BASE", "invalid")],
        50, 750, 4.0
    )]
    #[case::per_field_fallback(
        &[("client_backoff_init_ms", "25")],
        &[("LANCE_CLIENT_BACKOFF_BASE", "3.0")],
        25, 15_000, 3.0
    )]
    #[case::equal_bounds(
        &[("client_backoff_init_ms", "250"), ("client_backoff_max_ms", "250")],
        &[], 250, 250, 2.0
    )]
    fn test_client_backoff_options(
        #[case] options: &[(&str, &str)],
        #[case] environment: &[(&str, &str)],
        #[case] init_ms: u64,
        #[case] max_ms: u64,
        #[case] base: f64,
    ) {
        let options = StorageOptions(
            options
                .iter()
                .map(|(key, value)| (key.to_string(), value.to_string()))
                .collect(),
        );
        let config = options
            .resolve_client_retry_config(|key| {
                environment
                    .iter()
                    .find(|(candidate, _)| *candidate == key)
                    .map(|(_, value)| value.to_string())
            })
            .unwrap();
        assert_eq!(config.backoff.init_backoff, Duration::from_millis(init_ms));
        assert_eq!(config.backoff.max_backoff, Duration::from_millis(max_ms));
        assert_eq!(config.backoff.base, base);
    }

    #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
    #[rstest]
    #[case::invalid_initial("client_backoff_init_ms", "invalid")]
    #[case::negative_initial("client_backoff_init_ms", "-1")]
    #[case::zero_initial("client_backoff_init_ms", "0")]
    #[case::initial_above_max("client_backoff_init_ms", "15001")]
    #[case::invalid_max("client_backoff_max_ms", "invalid")]
    #[case::zero_max("client_backoff_max_ms", "0")]
    #[case::max_below_initial("client_backoff_max_ms", "99")]
    #[case::invalid_base("client_backoff_base", "invalid")]
    #[case::unit_base("client_backoff_base", "1.0")]
    #[case::small_base("client_backoff_base", "0.5")]
    #[case::nan_base("client_backoff_base", "NaN")]
    #[case::infinite_base("client_backoff_base", "inf")]
    #[case::negative_infinite_base("client_backoff_base", "-inf")]
    #[case::overflowing_range("client_backoff_base", "1e308")]
    fn test_client_backoff_rejects_invalid_values(
        #[case] key: &str,
        #[case] value: &str,
        #[values(false, true)] from_env: bool,
    ) {
        let options = StorageOptions(if from_env {
            HashMap::new()
        } else {
            HashMap::from([(key.to_owned(), value.to_owned())])
        });
        let env_key = format!("LANCE_{}", key.to_ascii_uppercase());
        let fallback = match key {
            "client_backoff_init_ms" => "100",
            "client_backoff_max_ms" => "15000",
            _ => "2.0",
        };
        let error = options
            .resolve_client_retry_config(|candidate| {
                // An invalid explicit option must not fall through to a valid environment value.
                (candidate == env_key).then(|| if from_env { value } else { fallback }.to_owned())
            })
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().to_ascii_lowercase().contains(key),
            "{error}"
        );
    }

    #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
    #[rstest]
    #[cfg_attr(feature = "aws", case::s3("s3://bucket/object"))]
    #[cfg_attr(feature = "azure", case::azure("az://container/object"))]
    #[cfg_attr(feature = "gcp", case::gcs("gs://bucket/object"))]
    #[tokio::test(start_paused = true)]
    async fn test_native_cloud_client_uses_configured_backoff(#[case] uri: &str) {
        #[derive(Clone, Debug, Default)]
        struct RetryTiming(Arc<std::sync::Mutex<Vec<tokio::time::Instant>>>);

        impl HttpConnector for RetryTiming {
            fn connect(&self, _: &ClientOptions) -> object_store::Result<HttpClient> {
                Ok(HttpClient::new(self.clone()))
            }
        }

        #[async_trait]
        impl HttpService for RetryTiming {
            async fn call(&self, _: HttpRequest) -> std::result::Result<HttpResponse, HttpError> {
                self.0.lock().unwrap().push(tokio::time::Instant::now());
                Ok(http::Response::builder()
                    .status(503)
                    .body(HttpResponseBody::from("retry".to_owned()))
                    .unwrap())
            }
        }

        let connector = Arc::new(RetryTiming::default());
        let options = [
            ("aws_region", "us-east-1"),
            ("aws_skip_signature", "true"),
            ("azure_storage_account_name", "account"),
            ("azure_skip_signature", "true"),
            ("google_skip_signature", "true"),
            ("lance_aimd_max_retries", "0"),
            ("client_max_retries", "2"),
            ("client_backoff_init_ms", "37"),
            ("client_backoff_max_ms", "37"),
            ("client_backoff_base", "3.0"),
        ]
        .into_iter()
        .map(|(key, value)| (key.to_owned(), value.to_owned()))
        .collect();
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                options,
            ))),
            http_connector: Some(connector.clone()),
            ..Default::default()
        };
        let (store, path) = ObjectStore::from_uri_and_params(
            Arc::new(ObjectStoreRegistry::default()),
            uri,
            &params,
        )
        .await
        .unwrap();
        let error = store.inner.head(&path).await.unwrap_err();
        assert!(error.to_string().contains("503"), "{error}");
        let attempts = connector.0.lock().unwrap();
        assert_eq!(attempts.len(), 3);
        for pair in attempts.windows(2) {
            assert_eq!(pair[1] - pair[0], Duration::from_millis(37));
        }
    }

    #[test]
    fn test_canonicalize_local_io_result() {
        let path = PathBuf::from("/tmp/lance-canonical");
        assert_eq!(
            canonicalize_local_io_result(Ok(path.clone())).unwrap(),
            Some(path)
        );
        assert_eq!(
            canonicalize_local_io_result(Err(std::io::Error::from(std::io::ErrorKind::NotFound,)))
                .unwrap(),
            None
        );

        let error = canonicalize_local_io_result(Err(std::io::Error::from(
            std::io::ErrorKind::PermissionDenied,
        )))
        .unwrap_err();
        assert!(matches!(error, Error::IO { .. }), "{error:?}");
    }

    #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
    fn canonical_test_config_key<K: FromStr + AsRef<str>>(key: &str) -> Option<String> {
        K::from_str(key).ok().map(|key| key.as_ref().to_string())
    }

    #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
    #[rstest]
    #[cfg_attr(feature = "aws", case::aws("region", "aws_region", canonical_test_config_key::<object_store::aws::AmazonS3ConfigKey>))]
    #[cfg_attr(feature = "azure", case::azure("account_name", "azure_storage_account_name", canonical_test_config_key::<object_store::azure::AzureConfigKey>))]
    #[cfg_attr(feature = "gcp", case::gcp("service_account_path", "google_service_account", canonical_test_config_key::<object_store::gcp::GoogleConfigKey>))]
    fn test_merge_env_options(
        #[case] alias: &str,
        #[case] canonical: &str,
        #[case] canonical_key: fn(&str) -> Option<String>,
        #[values(false, true)] use_alias: bool,
        #[values(false, true)] uppercase: bool,
        #[values(None, Some(""), Some("explicit"))] explicit_value: Option<&str>,
    ) {
        let key = if use_alias { alias } else { canonical };
        let key = if uppercase {
            key.to_ascii_uppercase()
        } else {
            key.to_string()
        };
        let mut expected = HashMap::from([("lance_custom_option".into(), "unchanged".into())]);
        if let Some(value) = explicit_value {
            expected.insert(key, value.to_string());
        }
        let mut options = StorageOptions(expected.clone());
        if explicit_value.is_none() {
            expected.insert(canonical.to_string(), "environment".to_string());
        }
        let env_options = [
            (canonical.to_ascii_uppercase(), "environment"),
            (alias.to_string(), "second_environment_alias"),
            ("lance_custom_option".to_string(), "ignored"),
            ("unrecognized_env_option".to_string(), "ignored"),
        ];

        options.merge_env_options(
            env_options.iter().map(|(key, value)| (key, value)),
            canonical_key,
        );
        assert_eq!(options.0, expected);
        options.merge_env_options(
            env_options.iter().map(|(key, value)| (key, value)),
            canonical_key,
        );
        assert_eq!(options.0, expected);
    }

    /// Write test content to file.
    fn write_to_file(path_str: &str, contents: &str) -> std::io::Result<()> {
        let path = expand_path(path_str).map_err(std::io::Error::other)?;
        std::fs::create_dir_all(path.parent().unwrap())?;
        write(path, contents)
    }

    async fn read_from_store(store: &ObjectStore, path: &Path) -> Result<String> {
        let test_file_store = store.open(path).await.unwrap();
        let size = test_file_store.size_u64().await.unwrap();
        let bytes = test_file_store.get_range_u64(0..size).await.unwrap();
        let contents = String::from_utf8(bytes.to_vec()).unwrap();
        Ok(contents)
    }

    #[tokio::test]
    async fn test_put_if_absent() {
        let temp_dir = TempStrDir::default();
        let parent = Path::from(temp_dir.as_str()).join("目录");
        let basename = format!(".{}", "x".repeat(240));
        let path = parent.join(basename.as_str());
        let store = ObjectStore::local();
        store
            .put_if_absent(&path, Bytes::from_static(b"first").into())
            .await
            .unwrap();
        let error = store
            .put_if_absent(&path, Bytes::from_static(b"second").into())
            .await
            .unwrap_err();
        assert!(matches!(
            error,
            object_store::Error::AlreadyExists { .. } | object_store::Error::Precondition { .. }
        ));
        assert_eq!(
            store.read_one_all(&path).await.unwrap(),
            b"first".as_slice()
        );
    }

    #[rstest]
    #[case::default(None, SchedulerErrorMode::BestEffort)]
    #[case::best_effort(Some("best_effort"), SchedulerErrorMode::BestEffort)]
    #[case::fail_fast(Some("fail_fast"), SchedulerErrorMode::FailFast)]
    #[case::case_insensitive(Some("FAIL_FAST"), SchedulerErrorMode::FailFast)]
    fn test_scheduler_error_mode_storage_option(
        #[case] value: Option<&str>,
        #[case] expected: SchedulerErrorMode,
    ) {
        let storage_options_accessor = value.map(|value| {
            Arc::new(StorageOptionsAccessor::with_static_options(HashMap::from(
                [(
                    SCHEDULER_ERROR_MODE_STORAGE_OPTION.to_string(),
                    value.to_string(),
                )],
            )))
        });
        let params = ObjectStoreParams {
            storage_options_accessor,
            ..Default::default()
        };

        assert_eq!(params.scheduler_error_mode().unwrap(), expected);
    }

    #[tokio::test]
    async fn test_invalid_scheduler_error_mode_storage_option() {
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([(
                    SCHEDULER_ERROR_MODE_STORAGE_OPTION.to_string(),
                    "invalid".to_string(),
                )]),
            ))),
            ..Default::default()
        };

        let error = ObjectStore::from_uri_and_params(
            Arc::new(ObjectStoreRegistry::default()),
            "memory:///",
            &params,
        )
        .await
        .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(
            "Invalid scheduler_error_mode value 'invalid'. Valid values are: best_effort, fail_fast"
        ));
    }

    #[test]
    fn test_try_new_rejects_invalid_scheduler_error_mode() {
        let storage_options = HashMap::from([(
            SCHEDULER_ERROR_MODE_STORAGE_OPTION.to_string(),
            "invalid".to_string(),
        )]);

        let error = ObjectStore::try_new(
            Arc::new(InMemory::new()),
            Url::parse("memory:///").unwrap(),
            None,
            None,
            false,
            true,
            DEFAULT_CLOUD_IO_PARALLELISM,
            DEFAULT_DOWNLOAD_RETRY_COUNT,
            Some(&storage_options),
        )
        .unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(
            "Invalid scheduler_error_mode value 'invalid'. Valid values are: best_effort, fail_fast"
        ));
    }

    #[rstest]
    #[tokio::test]
    async fn test_direct_constructors_instrument_once(
        #[values(false, true)] explicit_prefix: bool,
    ) {
        let backend = Arc::new(InMemory::new());
        let path = Path::from("item");
        backend.put(&path, "hello".into()).await.unwrap();
        let wrapper = Arc::new(IOTracker::default());
        let store = if explicit_prefix {
            ObjectStore::try_new_with_store_prefix(
                backend,
                Url::parse("example://bucket").unwrap(),
                "example$bucket",
                None,
                Some(wrapper.clone()),
                false,
                true,
                DEFAULT_CLOUD_IO_PARALLELISM,
                DEFAULT_DOWNLOAD_RETRY_COUNT,
                None,
            )
        } else {
            ObjectStore::try_new(
                backend,
                Url::parse("memory:///").unwrap(),
                None,
                Some(wrapper.clone()),
                false,
                true,
                DEFAULT_CLOUD_IO_PARALLELISM,
                DEFAULT_DOWNLOAD_RETRY_COUNT,
                None,
            )
        }
        .unwrap();
        let store = Arc::new(store);
        for view in [store.clone(), store.for_external_blobs()] {
            store.io_stats_incremental();
            wrapper.incremental_stats();
            let bytes = view.inner.get(&path).await.unwrap().bytes().await.unwrap();
            assert_eq!(bytes.as_ref(), b"hello");
            let stats = store.io_stats_snapshot();
            assert_eq!(stats.read_iops, 1);
            assert_eq!(stats.read_bytes, 5);
            assert_eq!(wrapper.stats().read_iops, 1);
            assert_eq!(wrapper.stats().read_bytes, 5);
        }
    }

    #[tokio::test]
    async fn test_put_if_absent_rejects_cos() {
        let mut store = ObjectStore::memory();
        store.scheme = "cos".to_string();
        let path = Path::from("atomic-create");

        let error = store
            .put_if_absent(&path, Bytes::from_static(b"value").into())
            .await
            .unwrap_err();

        assert!(matches!(error, object_store::Error::NotSupported { .. }));
        assert!(!store.exists(&path).await.unwrap());
    }

    #[rstest]
    #[case::positive("3", None, Some(3))]
    #[case::whitespace(" 3 ", None, Some(3))]
    #[case::zero("0", None, None)]
    #[case::malformed("bad", None, None)]
    #[case::negative("-1", None, None)]
    #[case::overflow("999999999999999999999999999999", None, None)]
    #[case::explicit_overrides_environment("bad", Some(4), Some(4))]
    #[case::explicit_zero("3", Some(0), None)]
    #[tokio::test]
    async fn test_io_parallelism_configuration(
        #[case] io_threads: &str,
        #[case] io_parallelism: Option<usize>,
        #[case] expected: Option<usize>,
    ) {
        // Other tests read the process-wide `LANCE_IO_THREADS`, so instead of setting it here the
        // test re-runs itself in a child process that starts with it. libtest names the thread
        // after the running test, so the child's filter cannot drift from this test's name.
        const CHILD_ENV: &str = "LANCE_TEST_IO_PARALLELISM_CHILD";
        if std::env::var_os(CHILD_ENV).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    std::thread::current().name().unwrap(),
                    "--nocapture",
                ])
                .env(CHILD_ENV, "1")
                .env("LANCE_IO_THREADS", io_threads)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "child test failed: {}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
            return;
        }

        let params = ObjectStoreParams {
            io_parallelism,
            ..Default::default()
        };
        let registry = Arc::new(ObjectStoreRegistry::default());
        for uri in ["file:///", "memory://"] {
            let result = ObjectStore::from_uri_and_params(registry.clone(), uri, &params).await;
            if let Some(expected) = expected {
                let (store, _) = result.unwrap();
                assert_eq!(store.io_parallelism(), expected);
            } else {
                let error = result.unwrap_err();
                assert!(matches!(error, Error::InvalidInput { .. }));
                let name = if io_parallelism.is_some() {
                    "io_parallelism"
                } else {
                    "LANCE_IO_THREADS"
                };
                assert!(error.to_string().contains(name), "{error}");
            }
        }
        let Some(expected) = expected else {
            return;
        };

        // Readers must advertise the same effective request limit as the store.
        let (mem_store, _) =
            ObjectStore::from_uri_and_params_uncached(registry, "memory://", &params)
                .await
                .unwrap();
        let path = Path::from("/io_parallelism_probe");
        mem_store.put(&path, b"x").await.unwrap();
        assert_eq!(
            mem_store.open(&path).await.unwrap().io_parallelism(),
            expected,
            "an opened reader must honor the configured request limit"
        );
        assert_eq!(
            mem_store
                .open_with_size_u64(&path, 1024 * 1024)
                .await
                .unwrap()
                .io_parallelism(),
            expected,
            "a sized reader must honor the configured request limit"
        );
    }

    #[tokio::test]
    async fn test_io_parallelism_one_shot() {
        let store = ObjectStore::memory();
        let cloned = store.clone();
        let error = store.clone().with_io_parallelism(0).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("io_parallelism must be at least 1, got 0")
        );

        let configured = store.with_io_parallelism(3).unwrap();
        assert_eq!(cloned.io_parallelism(), 3);
        let path = Path::from("probe");
        configured.put(&path, b"x").await.unwrap();
        assert_eq!(configured.open(&path).await.unwrap().io_parallelism(), 3);
        let error = cloned.with_io_parallelism(4).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("already fixed"), "{error}");
        assert_eq!(configured.io_parallelism(), 3);
    }

    #[rstest]
    #[case::getter("getter")]
    #[case::reader("reader")]
    #[case::small_reader("small_reader")]
    #[case::verified_small_reader("verified_small_reader")]
    #[tokio::test]
    async fn test_io_parallelism_rejects_configuration_after_first_use(#[case] first_use: &str) {
        let store = ObjectStore::memory();
        let cloned = store.clone();
        if first_use == "getter" {
            store.io_parallelism();
        } else {
            let path = Path::from("probe");
            store.put(&path, b"x").await.unwrap();
            match first_use {
                "reader" => {
                    store.open(&path).await.unwrap();
                }
                "small_reader" => {
                    store.open_with_size_u64(&path, 1).await.unwrap();
                }
                "verified_small_reader" => {
                    store.open_with_expected_size(&path, 1).await.unwrap();
                }
                _ => unreachable!(),
            }
        }
        let error = cloned.with_io_parallelism(4).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("already fixed"), "{error}");
    }

    #[tokio::test]
    async fn test_io_parallelism_cache_identity() {
        let registry = Arc::new(ObjectStoreRegistry::default());
        let params = ObjectStoreParams {
            io_parallelism: Some(2),
            ..Default::default()
        };
        let (first, _) = ObjectStore::from_uri_and_params(registry.clone(), "memory://", &params)
            .await
            .unwrap();
        let (same, _) = ObjectStore::from_uri_and_params(registry.clone(), "memory://", &params)
            .await
            .unwrap();
        let params = ObjectStoreParams {
            io_parallelism: Some(3),
            ..params
        };
        let (different, _) = ObjectStore::from_uri_and_params(registry, "memory://", &params)
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&first, &same));
        assert!(!Arc::ptr_eq(&first, &different));
        assert_eq!(first.io_parallelism(), 2);
        assert_eq!(different.io_parallelism(), 3);
    }

    #[rstest]
    #[case::local("file")]
    #[cfg_attr(target_os = "linux", case::uring("file+uring"))]
    #[tokio::test]
    async fn test_io_parallelism_native_reader(#[case] scheme: &str) {
        let directory = tempfile::tempdir().unwrap();
        let file_path = directory.path().join("probe");
        std::fs::write(&file_path, b"x").unwrap();
        let uri = Url::from_file_path(&file_path).unwrap().to_string();
        let uri = uri.replacen("file:", &format!("{scheme}:"), 1);
        let params = ObjectStoreParams {
            io_parallelism: Some(3),
            ..Default::default()
        };
        let (store, path) = ObjectStore::from_uri_and_params(
            Arc::new(ObjectStoreRegistry::default()),
            &uri,
            &params,
        )
        .await
        .unwrap();
        assert_eq!(store.open(&path).await.unwrap().io_parallelism(), 3);
        assert_eq!(
            store
                .open_with_size_u64(&path, store.block_size() as u64 + 1)
                .await
                .unwrap()
                .io_parallelism(),
            3
        );
    }

    #[tokio::test]
    async fn test_absolute_paths() {
        let tmp_path = TempStrDir::default();
        write_to_file(
            &format!("{tmp_path}/bar/foo.lance/test_file"),
            "TEST_CONTENT",
        )
        .unwrap();

        // test a few variations of the same path
        for uri in &[
            format!("{tmp_path}/bar/foo.lance"),
            format!("{tmp_path}/./bar/foo.lance"),
            format!("{tmp_path}/bar/foo.lance/../foo.lance"),
        ] {
            let (store, path) = ObjectStore::from_uri(uri).await.unwrap();
            let contents = read_from_store(store.as_ref(), &path.clone().join("test_file"))
                .await
                .unwrap();
            assert_eq!(contents, "TEST_CONTENT");
        }
    }

    #[tokio::test]
    async fn test_cloud_paths() {
        let uri = "s3://bucket/foo.lance";
        let (store, path) = ObjectStore::from_uri(uri).await.unwrap();
        assert_eq!(store.scheme, "s3");
        assert_eq!(path.to_string(), "foo.lance");

        let (store, path) = ObjectStore::from_uri("s3+ddb://bucket/foo.lance")
            .await
            .unwrap();
        assert_eq!(store.scheme, "s3");
        assert_eq!(path.to_string(), "foo.lance");

        let (store, path) = ObjectStore::from_uri("gs://bucket/foo.lance")
            .await
            .unwrap();
        assert_eq!(store.scheme, "gs");
        assert_eq!(path.to_string(), "foo.lance");

        let (store, path) =
            ObjectStore::from_uri("abfss://filesystem@account.dfs.core.windows.net/foo.lance")
                .await
                .unwrap();
        assert_eq!(store.scheme, "abfss");
        assert_eq!(path.to_string(), "foo.lance");
    }

    async fn test_block_size_used_test_helper(
        uri: &str,
        storage_options: Option<HashMap<String, String>>,
        default_expected_block_size: usize,
    ) {
        // Test the default
        let registry = Arc::new(ObjectStoreRegistry::default());
        let accessor = storage_options
            .clone()
            .map(|opts| Arc::new(StorageOptionsAccessor::with_static_options(opts)));
        let params = ObjectStoreParams {
            storage_options_accessor: accessor.clone(),
            ..ObjectStoreParams::default()
        };
        let (store, _) = ObjectStore::from_uri_and_params(registry, uri, &params)
            .await
            .unwrap();
        assert_eq!(store.block_size, default_expected_block_size);

        // Ensure param is used
        let registry = Arc::new(ObjectStoreRegistry::default());
        let params = ObjectStoreParams {
            block_size: Some(1024),
            storage_options_accessor: accessor,
            ..ObjectStoreParams::default()
        };
        let (store, _) = ObjectStore::from_uri_and_params(registry, uri, &params)
            .await
            .unwrap();
        assert_eq!(store.block_size, 1024);

        // The storage option applies when no parameter is given...
        let mut options_with_block_size = storage_options.unwrap_or_default();
        options_with_block_size.insert(String::from("block_size"), String::from("2048"));
        let accessor = Arc::new(StorageOptionsAccessor::with_static_options(
            options_with_block_size,
        ));
        let registry = Arc::new(ObjectStoreRegistry::default());
        let params = ObjectStoreParams {
            storage_options_accessor: Some(accessor.clone()),
            ..ObjectStoreParams::default()
        };
        let (store, _) = ObjectStore::from_uri_and_params(registry, uri, &params)
            .await
            .unwrap();
        assert_eq!(store.block_size, 2048);

        // ...and the explicit parameter wins over it.
        let registry = Arc::new(ObjectStoreRegistry::default());
        let params = ObjectStoreParams {
            block_size: Some(1024),
            storage_options_accessor: Some(accessor),
            ..ObjectStoreParams::default()
        };
        let (store, _) = ObjectStore::from_uri_and_params(registry, uri, &params)
            .await
            .unwrap();
        assert_eq!(store.block_size, 1024);
    }

    #[tokio::test]
    async fn test_block_size_option_rejects_invalid_values() {
        let registry = Arc::new(ObjectStoreRegistry::default());
        let accessor = Arc::new(StorageOptionsAccessor::with_static_options(HashMap::from(
            [(String::from("block_size"), String::from("64KiB"))],
        )));
        let params = ObjectStoreParams {
            storage_options_accessor: Some(accessor),
            ..ObjectStoreParams::default()
        };
        let error =
            ObjectStore::from_uri_and_params(registry, "memory:///bucket/foo.lance", &params)
                .await
                .unwrap_err();
        assert!(
            matches!(error, lance_core::Error::InvalidInput { .. }),
            "{error:?}"
        );
        assert!(error.to_string().contains("block_size"), "{error}");
    }

    #[rstest]
    #[case("s3://bucket/foo.lance", None)]
    #[case("gs://bucket/foo.lance", None)]
    #[case("az://account/bucket/foo.lance",
      Some(HashMap::from([
            (String::from("account_name"), String::from("account")),
            (String::from("container_name"), String::from("container"))
           ])))]
    #[case("abfss://filesystem@account.dfs.core.windows.net/foo.lance",
      Some(HashMap::from([
            (String::from("account_name"), String::from("account")),
            (String::from("container_name"), String::from("filesystem"))
           ])))]
    #[tokio::test]
    async fn test_block_size_used_cloud(
        #[case] uri: &str,
        #[case] storage_options: Option<HashMap<String, String>>,
    ) {
        test_block_size_used_test_helper(uri, storage_options, 64 * 1024).await;
    }

    #[rstest]
    #[case("file")]
    #[case("file-object-store")]
    #[case("memory:///bucket/foo.lance")]
    #[tokio::test]
    async fn test_block_size_used_file(#[case] prefix: &str) {
        let tmp_path = TempStrDir::default();
        let path = format!("{tmp_path}/bar/foo.lance/test_file");
        write_to_file(&path, "URL").unwrap();
        let uri = format!("{prefix}:///{path}");
        test_block_size_used_test_helper(&uri, None, 4 * 1024).await;
    }

    #[tokio::test]
    async fn test_relative_paths() {
        let tmp_path = TempStrDir::default();
        write_to_file(
            &format!("{tmp_path}/bar/foo.lance/test_file"),
            "RELATIVE_URL",
        )
        .unwrap();

        // The working directory is process state, and this one is about to be
        // removed with the temp dir, so put it back as soon as the call that
        // needs it returns.
        let original_dir = std::env::current_dir().unwrap();
        set_current_dir(StdPath::new(tmp_path.as_ref())).expect("Error changing current dir");
        let opened = ObjectStore::from_uri("./bar/foo.lance").await;
        set_current_dir(&original_dir).expect("Error restoring current dir");
        let (store, path) = opened.unwrap();

        let contents = read_from_store(store.as_ref(), &path.clone().join("test_file"))
            .await
            .unwrap();
        assert_eq!(contents, "RELATIVE_URL");
    }

    /// A drive-relative path (`C:base`) and a rooted path without a drive
    /// (`\base`) both depend on process state, so they must be resolved.
    #[cfg(windows)]
    #[test]
    fn test_absolute_uri_resolves_partial_windows_paths() {
        let cwd = std::env::current_dir().unwrap();
        let drive = cwd.to_str().unwrap().chars().next().unwrap();
        for uri in [
            format!("{drive}:base"),
            "\\base".to_string(),
            "/base".to_string(),
        ] {
            let resolved = absolute_uri(&uri).unwrap();
            assert_eq!(
                StdPath::new(resolved.as_ref()),
                std::path::absolute(&uri).unwrap(),
                "{uri}"
            );
        }
        let full = format!("{drive}:\\base");
        assert_eq!(absolute_uri(&full).unwrap(), full);
        assert_eq!(
            absolute_uri("s3://bucket/base").unwrap(),
            "s3://bucket/base"
        );
    }

    #[tokio::test]
    async fn test_tilde_expansion() {
        // Resolving the path is sufficient to verify expansion and avoids writing
        // into the real user's home directory.
        let expected_path = std::env::home_dir()
            .expect("home directory should be available")
            .join("foo.lance");
        let (store, path) = ObjectStore::from_uri("~/foo.lance").await.unwrap();

        assert!(store.is_local());
        assert_eq!(
            path,
            Path::from_absolute_path(expected_path).expect("home path should be absolute")
        );
    }

    #[tokio::test]
    async fn test_read_directory() {
        let path = TempStdDir::default();
        create_dir_all(path.join("foo").join("bar")).unwrap();
        create_dir_all(path.join("foo").join("zoo")).unwrap();
        create_dir_all(path.join("foo").join("zoo").join("abc")).unwrap();
        write_to_file(
            path.join("foo").join("test_file").to_str().unwrap(),
            "read_dir",
        )
        .unwrap();
        let (store, base) = ObjectStore::from_uri(path.to_str().unwrap()).await.unwrap();

        let sub_dirs = store.read_dir(base.clone().join("foo")).await.unwrap();
        assert_eq!(sub_dirs, vec!["bar", "zoo", "test_file"]);
    }

    #[derive(Debug, Default)]
    struct BatchedDeleteStore {
        active: Arc<AtomicUsize>,
        peak: Arc<AtomicUsize>,
        deleted: Arc<AtomicUsize>,
    }

    impl Display for BatchedDeleteStore {
        fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            write!(f, "BatchedDeleteStore")
        }
    }

    #[async_trait]
    impl OSObjectStore for BatchedDeleteStore {
        async fn put_opts(&self, _: &Path, _: PutPayload, _: PutOptions) -> OSResult<PutResult> {
            unreachable!()
        }

        async fn put_multipart_opts(
            &self,
            _: &Path,
            _: PutMultipartOptions,
        ) -> OSResult<Box<dyn MultipartUpload>> {
            unreachable!()
        }

        async fn get_opts(&self, _: &Path, _: GetOptions) -> OSResult<GetResult> {
            unreachable!()
        }

        fn list(&self, _: Option<&Path>) -> BoxStream<'static, OSResult<ObjectMeta>> {
            let files = (0..20_000).map(|index| {
                (
                    Path::from(format!("dataset/data/{index:05}.lance")),
                    if index % 2 == 0 { 0 } else { 128 },
                )
            });
            futures::stream::iter(files.map(|(location, size)| {
                Ok(ObjectMeta {
                    location,
                    size,
                    last_modified: Utc::now(),
                    e_tag: None,
                    version: None,
                })
            }))
            .boxed()
        }

        fn delete_stream(
            &self,
            locations: BoxStream<'static, OSResult<Path>>,
        ) -> BoxStream<'static, OSResult<Path>> {
            let active = self.active.clone();
            let peak = self.peak.clone();
            let deleted = self.deleted.clone();
            // Match S3's batching and concurrency, without depending on cloud timing.
            locations
                .try_chunks(1000)
                .map(move |chunk| {
                    let active = active.clone();
                    let peak = peak.clone();
                    let deleted = deleted.clone();
                    async move {
                        let chunk = chunk.map_err(|error| error.1)?;
                        assert!(chunk.iter().all(|path| path.extension() == Some("lance")));
                        let count = active.fetch_add(1, Ordering::SeqCst) + 1;
                        peak.fetch_max(count, Ordering::SeqCst);
                        tokio::time::sleep(Duration::from_millis(5)).await;
                        deleted.fetch_add(chunk.len(), Ordering::SeqCst);
                        active.fetch_sub(1, Ordering::SeqCst);
                        Ok::<_, object_store::Error>(futures::stream::iter(
                            chunk.into_iter().map(Ok),
                        ))
                    }
                })
                .buffered(20)
                .try_flatten()
                .boxed()
        }

        async fn list_with_delimiter(&self, _: Option<&Path>) -> OSResult<ListResult> {
            unreachable!()
        }

        async fn copy_opts(&self, _: &Path, _: &Path, _: CopyOptions) -> OSResult<()> {
            unreachable!()
        }
    }

    #[tokio::test]
    async fn test_remove_dir_all_preserves_batch_concurrency() {
        let backend = Arc::new(BatchedDeleteStore::default());
        let mut store = ObjectStore::memory();
        store.inner = backend.clone();
        store.remove_dir_all("dataset").await.unwrap();
        assert_eq!(backend.deleted.load(Ordering::SeqCst), 20_000);
        assert_eq!(backend.peak.load(Ordering::SeqCst), 20);
    }

    #[tokio::test]
    async fn test_delete_directory_local_store() {
        test_delete_directory("").await;
    }

    #[tokio::test]
    async fn test_delete_directory_file_object_store() {
        test_delete_directory("file-object-store").await;
    }

    async fn test_delete_directory(scheme: &str) {
        let path = TempStdDir::default();
        create_dir_all(path.join("foo").join("bar")).unwrap();
        create_dir_all(path.join("foo").join("zoo")).unwrap();
        create_dir_all(path.join("foo").join("zoo").join("abc")).unwrap();
        write_to_file(
            path.join("foo")
                .join("bar")
                .join("test_file")
                .to_str()
                .unwrap(),
            "delete",
        )
        .unwrap();
        let file_url = Url::from_directory_path(&path).unwrap();
        let url = if scheme.is_empty() {
            file_url
        } else {
            let mut url = Url::parse(&format!("{scheme}:///")).unwrap();
            // Use the file:// URL's normalized path so this works on Windows too.
            url.set_path(file_url.path());
            url
        };
        let (store, base) = ObjectStore::from_uri(url.as_ref()).await.unwrap();
        store
            .remove_dir_all(base.clone().join("foo"))
            .await
            .unwrap();

        assert!(!path.join("foo").exists());
    }

    #[rstest]
    #[case("file")]
    #[case("file-object-store")]
    #[tokio::test]
    async fn test_remove_empty_directories(#[case] scheme: &str) {
        let path = TempStdDir::default();
        let stale_dir = path.join("stale");
        let nested_stale_dir = path.join("nested_stale");
        let nested_stale_child = nested_stale_dir.join("child");
        create_dir_all(&stale_dir).unwrap();
        create_dir_all(&nested_stale_child).unwrap();
        create_dir_all(path.join("retained").join("child")).unwrap();
        write_to_file(
            path.join("file_bearing")
                .join("test_file")
                .to_str()
                .unwrap(),
            "keep",
        )
        .unwrap();
        create_dir_all(path.join("file_bearing").join("empty_child")).unwrap();

        let file_url = Url::from_directory_path(&path).unwrap();
        let mut url = Url::parse(&format!("{scheme}:///")).unwrap();
        url.set_path(file_url.path());
        let (store, base) = ObjectStore::from_uri(url.as_ref()).await.unwrap();

        #[cfg(unix)]
        let unmodified_since = {
            let old_modified_time =
                std::time::SystemTime::now() - std::time::Duration::from_secs(10 * 24 * 60 * 60);
            for directory in [&stale_dir, &nested_stale_dir, &nested_stale_child] {
                std::fs::File::open(directory)
                    .unwrap()
                    .set_times(std::fs::FileTimes::new().set_modified(old_modified_time))
                    .unwrap();
            }
            DateTime::<Utc>::from(std::time::SystemTime::now())
                - chrono::TimeDelta::try_days(7).unwrap()
        };
        #[cfg(not(unix))]
        let unmodified_since = DateTime::<Utc>::from(std::time::SystemTime::now())
            + chrono::TimeDelta::try_days(1).unwrap();

        store
            .remove_empty_dirs(
                base.clone(),
                HashSet::from([base.clone().join("retained")]),
                HashSet::new(),
                Some(unmodified_since),
            )
            .await
            .unwrap();

        assert!(!path.join("stale").exists());
        assert!(!path.join("nested_stale").exists());
        assert!(path.join("retained").join("child").exists());
        assert!(path.join("file_bearing").join("empty_child").exists());

        create_dir_all(path.join("fresh")).unwrap();
        create_dir_all(path.join("verified")).unwrap();
        create_dir_all(path.join("prunable")).unwrap();
        store
            .prune_empty_children(
                base.clone(),
                HashSet::from([
                    base.clone().join("prunable"),
                    base.clone().join("file_bearing"),
                    base.clone().join("retained").join("child"),
                ]),
            )
            .await
            .unwrap();
        assert!(!path.join("prunable").exists());
        assert!(path.join("retained").join("child").exists());
        assert!(path.join("file_bearing").exists());
        store
            .remove_empty_dirs(
                base.clone(),
                HashSet::from([base.clone().join("retained")]),
                HashSet::from([base.clone().join("verified")]),
                Some(
                    DateTime::<Utc>::from(std::time::SystemTime::now())
                        - chrono::TimeDelta::try_days(7).unwrap(),
                ),
            )
            .await
            .unwrap();

        assert!(path.join("fresh").exists());
        assert!(!path.join("verified").exists());
    }

    #[rstest]
    #[tokio::test]
    async fn test_external_view_counts_reads_once(#[values(false, true)] apply_late: bool) {
        let wrapper = Arc::new(IOTracker::default());
        let params = ObjectStoreParams {
            object_store_wrapper: (!apply_late)
                .then(|| wrapper.clone() as Arc<dyn WrappingObjectStore>),
            ..Default::default()
        };
        let (store, _) = ObjectStore::from_uri_and_params(
            Arc::new(ObjectStoreRegistry::default()),
            "memory:///",
            &params,
        )
        .await
        .unwrap();
        let mut store = store.as_ref().clone();
        if apply_late {
            store.apply_wrapper(wrapper.as_ref());
        }
        let store = Arc::new(store);
        let path = Path::from("payload");
        store.put(&path, b"blob").await.unwrap();
        for view in [store.clone(), store.for_external_blobs()] {
            store.io_stats_incremental();
            wrapper.incremental_stats();
            assert_eq!(
                view.inner.get_range(&path, 0..4).await.unwrap(),
                b"blob".as_slice()
            );
            let stats = store.io_stats_snapshot();
            assert_eq!(stats.read_iops, 1);
            assert_eq!(stats.read_bytes, 4);
            assert_eq!(wrapper.stats().read_iops, 1);
        }
    }

    #[rstest]
    #[case::file("file")]
    #[case::storage("file-object-store")]
    #[cfg_attr(target_os = "linux", case::uring("file+uring"))]
    #[tokio::test]
    async fn test_local_io_uses_wrapped_backend(
        #[case] scheme: &str,
        #[values(false, true)] apply_late: bool,
    ) {
        let directory = TempStdDir::default();
        std::fs::write(directory.join("source"), b"disk").unwrap();
        let file_url = Url::from_directory_path(&directory).unwrap();
        let mut url = Url::parse(&format!("{scheme}:///")).unwrap();
        url.set_path(file_url.path());
        let replacement = Arc::new(InMemory::new());
        let wrapper = Arc::new(TestWrapper {
            called: AtomicBool::new(false),
            return_value: replacement.clone(),
        });
        let params = ObjectStoreParams {
            object_store_wrapper: (!apply_late)
                .then(|| wrapper.clone() as Arc<dyn WrappingObjectStore>),
            ..Default::default()
        };
        let (store, base) = ObjectStore::from_uri_and_params(
            Arc::new(ObjectStoreRegistry::default()),
            url.as_ref(),
            &params,
        )
        .await
        .unwrap();
        let store = if apply_late {
            let mut store = store.as_ref().clone();
            store.apply_wrapper(wrapper.as_ref());
            Arc::new(store)
        } else {
            store
        };
        assert!(!store.has_direct_local_paths());
        let source = base.clone().join("source");
        #[cfg(unix)]
        assert!(store.open_local_mutation(&source).await.unwrap().is_none());
        replacement
            .put(&source, Bytes::from_static(b"wrapped").into())
            .await
            .unwrap();

        // Both ordinary and external views must reach the selected backend,
        // including the known-size reader and local copy shortcuts.
        for view in [store.clone(), store.for_external_blobs()] {
            assert_eq!(
                view.open(&source).await.unwrap().get_all().await.unwrap(),
                b"wrapped".as_slice()
            );
            assert_eq!(
                view.open_with_size_u64(&source, 7)
                    .await
                    .unwrap()
                    .get_all()
                    .await
                    .unwrap(),
                b"wrapped".as_slice()
            );
            let destination = base.clone().join("copy");
            view.copy(&source, &destination).await.unwrap();
            assert_eq!(
                replacement
                    .get(&destination)
                    .await
                    .unwrap()
                    .bytes()
                    .await
                    .unwrap(),
                b"wrapped".as_slice()
            );
            view.copy_via_stream(&source, &view, &base.clone().join("streamed"))
                .await
                .unwrap();
            view.put(&base.clone().join("new"), b"new").await.unwrap();
            assert_eq!(
                replacement
                    .get(&base.clone().join("new"))
                    .await
                    .unwrap()
                    .bytes()
                    .await
                    .unwrap(),
                b"new".as_slice()
            );
        }
        assert_eq!(std::fs::read(directory.join("source")).unwrap(), b"disk");
        for name in ["copy", "streamed", "new"] {
            assert!(
                !directory.join(name).exists(),
                "wrapper was bypassed for {name}"
            );
        }
        assert!(wrapper.called());
    }

    #[derive(Debug)]
    struct TestWrapper {
        called: AtomicBool,

        return_value: Arc<dyn OSObjectStore>,
    }

    impl WrappingObjectStore for TestWrapper {
        fn wrap(
            &self,
            _store_prefix: &str,
            _original: Arc<dyn OSObjectStore>,
        ) -> Arc<dyn OSObjectStore> {
            self.called.store(true, Ordering::Relaxed);

            // return a mocked value so we can check if the final store is the one we expect
            self.return_value.clone()
        }

        // This one swaps the store out entirely, so a listing that went around it would be
        // listing something else.
        fn wrap_paginated(
            &self,
            _store_prefix: &str,
            _original: Arc<dyn PaginatedListStore>,
        ) -> Option<Arc<dyn PaginatedListStore>> {
            None
        }
    }

    impl TestWrapper {
        fn called(&self) -> bool {
            self.called.load(Ordering::Relaxed)
        }
    }

    /// A lister that exists only to be wrapped.
    #[derive(Debug)]
    struct StubLister;

    #[async_trait]
    impl PaginatedListStore for StubLister {
        async fn list_paginated(
            &self,
            _prefix: Option<&str>,
            _opts: object_store::list::PaginatedListOptions,
        ) -> object_store::Result<object_store::list::PaginatedListResult> {
            unimplemented!("this lister exists to be wrapped, not to list")
        }
    }

    /// Records the listers it was handed, and leaves the store alone.
    #[derive(Debug)]
    struct PaginatedTestWrapper {
        name: &'static str,
        log: Arc<std::sync::Mutex<Vec<String>>>,
    }

    impl WrappingObjectStore for PaginatedTestWrapper {
        fn wrap(
            &self,
            _store_prefix: &str,
            original: Arc<dyn OSObjectStore>,
        ) -> Arc<dyn OSObjectStore> {
            original
        }

        fn wrap_paginated(
            &self,
            store_prefix: &str,
            original: Arc<dyn PaginatedListStore>,
        ) -> Option<Arc<dyn PaginatedListStore>> {
            self.log
                .lock()
                .unwrap()
                .push(format!("{}@{store_prefix}", self.name));
            Some(original)
        }
    }

    /// A chain hands the lister to each of its wrappers in turn. One wrapper giving up the
    /// pushdown gives it up for the chain, and the wrappers after it are never asked: the
    /// listing is going through `wrap` either way, which is every wrapper at once.
    #[rstest]
    #[case::every_wrapper_keeps_it(false, vec!["first@memory", "second@memory"])]
    #[case::one_wrapper_gives_it_up(true, vec!["first@memory"])]
    fn test_a_chain_wraps_the_lister_until_one_gives_it_up(
        #[case] gives_up: bool,
        #[case] expected_log: Vec<&str>,
    ) {
        let log = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut wrappers: Vec<Arc<dyn WrappingObjectStore>> =
            vec![Arc::new(PaginatedTestWrapper {
                name: "first",
                log: log.clone(),
            })];
        if gives_up {
            wrappers.push(Arc::new(TestWrapper {
                called: AtomicBool::new(false),
                return_value: Arc::new(InMemory::new()),
            }));
        }
        wrappers.push(Arc::new(PaginatedTestWrapper {
            name: "second",
            log: log.clone(),
        }));

        let wrapped = ChainedWrappingObjectStore::new(wrappers)
            .wrap_paginated("memory", Arc::new(StubLister));

        assert_eq!(wrapped.is_none(), gives_up);
        assert_eq!(*log.lock().unwrap(), expected_log);
    }

    /// `apply_wrapper` keeps both halves of the store in sync. A wrapper that gives up the
    /// pushdown has to clear the lister too, or `read_dir_page` would keep talking to the
    /// backend behind the wrapper's back.
    #[rstest]
    #[case::gives_up_the_pushdown(true)]
    #[case::keeps_the_pushdown(false)]
    fn test_apply_wrapper_keeps_inner_and_the_lister_in_sync(#[case] gives_up: bool) {
        let replacement = Arc::new(InMemory::new());
        let giving_up = TestWrapper {
            called: AtomicBool::new(false),
            return_value: replacement.clone(),
        };
        let keeping = PaginatedTestWrapper {
            name: "passthrough",
            log: Arc::new(std::sync::Mutex::new(Vec::new())),
        };
        let wrapper: &dyn WrappingObjectStore = match gives_up {
            true => &giving_up,
            false => &keeping,
        };

        let mut store = ObjectStore::memory();
        store.paginated_lister = Some(Arc::new(StubLister) as Arc<dyn PaginatedListStore>);
        store.apply_wrapper(wrapper);

        assert_eq!(
            store.paginated_lister.is_some(),
            !gives_up,
            "the lister has to follow what the wrapper said"
        );
        // The wrapper that gives up the pushdown is also the one that swaps the store out, so
        // whether `inner` was replaced says that `wrap` ran on the same wrapper.
        assert_eq!(
            Arc::ptr_eq(&store.inner, &(replacement as Arc<dyn OSObjectStore>)),
            gives_up
        );
    }

    #[tokio::test]
    async fn test_external_view_retains_the_registry_binding() {
        let registry = Arc::new(ObjectStoreRegistry::default());
        let params = ObjectStoreParams {
            object_store_wrapper: Some(Arc::new(IOTracker::default())),
            ..Default::default()
        };
        let (store, path) =
            ObjectStore::from_uri_and_params(registry.clone(), "memory://payload", &params)
                .await
                .unwrap();
        store.put(&path, b"live").await.unwrap();
        let weak = Arc::downgrade(&store);
        let external = store.for_external_blobs();
        assert!(Arc::ptr_eq(&external, &store.for_external_blobs()));
        assert!(Arc::ptr_eq(&external, &external.for_external_blobs()));
        let cloned = Arc::new(store.as_ref().clone());
        assert!(!Arc::ptr_eq(&external, &cloned.for_external_blobs()));
        drop(cloned);
        drop(store);
        let (reopened, _) = ObjectStore::from_uri_and_params(registry, "memory://payload", &params)
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&reopened, &weak.upgrade().unwrap()));
        assert_eq!(
            external
                .open(&path)
                .await
                .unwrap()
                .get_range_u64(0..4)
                .await
                .unwrap()
                .as_ref(),
            b"live"
        );
        drop(reopened);
        drop(external);
        assert!(
            weak.upgrade().is_none(),
            "derived views must not form an Arc cycle"
        );
    }

    #[tokio::test]
    async fn test_wrapper_identity_is_stable_across_tasks() {
        let wrapper = Arc::new(TestWrapper {
            called: AtomicBool::new(false),
            return_value: Arc::new(InMemory::new()),
        });
        let initial_params = ObjectStoreParams {
            object_store_wrapper: Some(wrapper.clone()),
            ..ObjectStoreParams::default()
        };
        let task_params = tokio::spawn(async move {
            ObjectStoreParams {
                object_store_wrapper: Some(wrapper),
                ..ObjectStoreParams::default()
            }
        })
        .await
        .unwrap();

        assert_eq!(initial_params, task_params);

        let mut initial_hasher = std::hash::DefaultHasher::new();
        std::hash::Hash::hash(&initial_params, &mut initial_hasher);
        let mut task_hasher = std::hash::DefaultHasher::new();
        std::hash::Hash::hash(&task_params, &mut task_hasher);
        assert_eq!(
            std::hash::Hasher::finish(&initial_hasher),
            std::hash::Hasher::finish(&task_hasher)
        );
    }

    #[rstest]
    #[tokio::test]
    async fn test_wrapping_object_store_option_is_used(
        #[values(false, true)] is_custom_store: bool,
    ) {
        // Make a store for the inner store first
        let mock_inner_store: Arc<dyn OSObjectStore> = Arc::new(InMemory::new());
        let registry = Arc::new(ObjectStoreRegistry::default());

        assert_eq!(Arc::strong_count(&mock_inner_store), 1);

        let wrapper = Arc::new(TestWrapper {
            called: AtomicBool::new(false),
            return_value: mock_inner_store.clone(),
        });

        #[allow(deprecated)]
        let params = ObjectStoreParams {
            object_store_wrapper: Some(wrapper.clone()),
            object_store: is_custom_store.then(|| {
                (
                    Arc::new(InMemory::new()) as Arc<dyn OSObjectStore>,
                    Url::parse("memory:///").unwrap(),
                )
            }),
            ..ObjectStoreParams::default()
        };

        // not called yet
        assert!(!wrapper.called());

        let _ = ObjectStore::from_uri_and_params(registry, "memory:///", &params)
            .await
            .unwrap();

        // called after construction
        assert!(wrapper.called());

        // hard to compare two trait pointers as the point to vtables
        // using the ref count as a proxy to make sure that the store is correctly kept
        assert_eq!(Arc::strong_count(&mock_inner_store), 2);
    }

    #[tokio::test]
    async fn test_local_paths() {
        let file_path = TempStdFile::default();
        let mut writer = ObjectStore::create_local_writer(&file_path).await.unwrap();
        writer.write_all(b"LOCAL").await.unwrap();
        Writer::shutdown(&mut writer).await.unwrap();

        let reader = ObjectStore::open_local(&file_path).await.unwrap();
        let buf = reader.get_range_u64(0..5).await.unwrap();
        assert_eq!(buf.as_ref(), b"LOCAL");
    }

    #[tokio::test]
    async fn test_local_expected_generation() {
        let directory = TempStdDir::default();
        let file = directory.join("manifest");
        let replacement = directory.join("replacement");
        let data = b"published";
        write(&file, data).unwrap();
        let path = Path::from_filesystem_path(&file).unwrap();
        let store = ObjectStore::local();
        let meta = store.inner.head(&path).await.unwrap();
        let etag = meta.e_tag.unwrap();
        let bare_etag = etag.strip_prefix('"').unwrap().strip_suffix('"').unwrap();
        let reader = store
            .open_with_expected_generation(&path, meta.size, &etag)
            .await
            .unwrap();
        let legacy_reader = store
            .open_with_expected_generation(&path, meta.size, bare_etag)
            .await
            .unwrap();

        write(&replacement, b"different").unwrap();
        // Some filesystems cannot distinguish two writes made in quick succession.
        std::fs::File::options()
            .write(true)
            .open(&replacement)
            .unwrap()
            .set_modified(std::time::SystemTime::now() - Duration::from_secs(60))
            .unwrap();
        std::fs::rename(replacement, file).unwrap();
        assert_eq!(reader.get_all().await.unwrap().as_ref(), data);
        assert_eq!(legacy_reader.get_all().await.unwrap().as_ref(), data);
        let result = store
            .open_with_expected_generation(&path, meta.size, &etag)
            .await;
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("generation changed")
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_direct_local_writer_uses_standard_file_permissions() {
        let directory = TempStdDir::default();
        let reference_path = directory.join("reference");
        std::fs::File::create(&reference_path).unwrap();
        let expected_mode = std::fs::metadata(reference_path)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;

        let output_path = directory.join("output");
        let object_path = Path::from_absolute_path(&output_path).unwrap();
        let store = ObjectStore::local();
        let mut writer = store.create(&object_path).await.unwrap();
        writer.write_all(b"LOCAL").await.unwrap();
        Writer::shutdown(writer.as_mut()).await.unwrap();

        let actual_mode = std::fs::metadata(output_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(actual_mode, expected_mode);
    }

    #[tokio::test]
    async fn test_read_one() {
        let file_path = TempStdFile::default();
        let mut writer = ObjectStore::create_local_writer(&file_path).await.unwrap();
        writer.write_all(b"LOCAL").await.unwrap();
        Writer::shutdown(&mut writer).await.unwrap();

        let file_path_os = object_store::path::Path::parse(file_path.to_str().unwrap()).unwrap();
        let obj_store = ObjectStore::local();
        let buf = obj_store.read_one_all(&file_path_os).await.unwrap();
        assert_eq!(buf.as_ref(), b"LOCAL");

        let buf = obj_store.read_one_range(&file_path_os, 0..5).await.unwrap();
        assert_eq!(buf.as_ref(), b"LOCAL");
    }

    #[tokio::test]
    #[cfg(windows)]
    async fn test_windows_paths() {
        use std::path::Component;
        use std::path::Prefix;
        use std::path::Prefix::*;

        fn get_path_prefix(path: &StdPath) -> Prefix<'_> {
            match path.components().next().unwrap() {
                Component::Prefix(prefix_component) => prefix_component.kind(),
                _ => panic!(),
            }
        }

        fn get_drive_letter(prefix: Prefix) -> String {
            match prefix {
                Disk(bytes) => String::from_utf8(vec![bytes]).unwrap(),
                _ => panic!(),
            }
        }

        let tmp_path = TempStdFile::default();
        let prefix = get_path_prefix(&tmp_path);
        let drive_letter = get_drive_letter(prefix);

        write_to_file(
            &(format!("{drive_letter}:/test_folder/test.lance") + "/test_file"),
            "WINDOWS",
        )
        .unwrap();

        for uri in &[
            format!("{drive_letter}:/test_folder/test.lance"),
            format!("{drive_letter}:\\test_folder\\test.lance"),
        ] {
            let (store, base) = ObjectStore::from_uri(uri).await.unwrap();
            let contents = read_from_store(store.as_ref(), &base.clone().join("test_file"))
                .await
                .unwrap();
            assert_eq!(contents, "WINDOWS");
        }
    }

    #[tokio::test]
    async fn test_cross_filesystem_copy() {
        // Create two temporary directories that simulate different filesystems
        let source_dir = TempStdDir::default();
        let dest_dir = TempStdDir::default();

        // Create a test file in the source directory
        let source_file_name = "test_file.txt";
        let source_file = source_dir.join(source_file_name);
        std::fs::write(&source_file, b"test content").unwrap();

        // Create ObjectStore for local filesystem
        let (store, base_path) = ObjectStore::from_uri(source_dir.to_str().unwrap())
            .await
            .unwrap();

        // Create paths relative to the ObjectStore base
        let from_path = base_path.clone().join(source_file_name);

        // Use object_store::Path::parse for the destination
        let dest_file = dest_dir.join("copied_file.txt");
        let dest_str = dest_file.to_str().unwrap();
        let to_path = object_store::path::Path::parse(dest_str).unwrap();

        // Perform the copy operation
        store.copy(&from_path, &to_path).await.unwrap();

        // Verify the file was copied correctly
        assert!(dest_file.exists());
        let copied_content = std::fs::read(&dest_file).unwrap();
        assert_eq!(copied_content, b"test content");
    }

    #[rstest]
    #[case::copy("copy")]
    #[case::bulk("bulk")]
    #[case::stream("stream")]
    #[tokio::test]
    async fn test_copy_creates_parent_directories(
        #[case] mode: &str,
        #[values(false, true)] local_fsync: bool,
    ) {
        let source_dir = TempStdDir::default();
        let dest_dir = TempStdDir::default();

        // Create a test file in the source directory
        let source_file_name = "test_file.txt";
        let source_file = source_dir.join(source_file_name);
        std::fs::write(&source_file, b"test content").unwrap();

        let (source_store, base_path) = ObjectStore::from_uri(source_dir.to_str().unwrap())
            .await
            .unwrap();
        let params = ObjectStoreParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([("local_fsync".to_owned(), local_fsync.to_string())]),
            ))),
            ..Default::default()
        };
        let (destination_store, _) = ObjectStore::from_uri_and_params(
            Arc::new(ObjectStoreRegistry::default()),
            dest_dir.to_str().unwrap(),
            &params,
        )
        .await
        .unwrap();

        // Create paths
        let from_path = base_path.clone().join(source_file_name);

        // Create destination with nested directories that don't exist yet
        let dest_file = dest_dir.join("nested").join("dirs").join("copied_file.txt");
        let to_path = Path::from_absolute_path(&dest_file).unwrap();

        match mode {
            "copy" => destination_store.copy(&from_path, &to_path).await.unwrap(),
            "bulk" => {
                let result = source_store
                    .copy_bulk(&from_path, &destination_store, &to_path)
                    .await
                    .unwrap();
                assert_eq!(result.size, b"test content".len());
            }
            "stream" => {
                let result = source_store
                    .copy_via_stream(&from_path, &destination_store, &to_path)
                    .await
                    .unwrap();
                assert_eq!(result.size, b"test content".len());
            }
            _ => unreachable!(),
        }

        // Verify the file was copied correctly and directories were created
        assert!(dest_file.exists());
        assert!(dest_file.parent().unwrap().exists());
        let copied_content = std::fs::read(&dest_file).unwrap();
        assert_eq!(copied_content, b"test content");
        assert_eq!(std::fs::read(&source_file).unwrap(), b"test content");
    }

    /// Inner store that forwards everything to `InMemory` except single-shot
    /// server-side copy (`copy_opts`), which always fails. This lets a test
    /// prove that `ObjectStore::copy` fell back to a streaming multipart copy
    /// for an oversized source rather than issuing a single `CopyObject`.
    #[derive(Debug)]
    struct CopyFailingStore {
        inner: InMemory,
    }

    impl Display for CopyFailingStore {
        fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            write!(f, "CopyFailingStore")
        }
    }

    #[derive(Debug, Default)]
    struct MultipartObservations {
        pause_first_part: Option<(tokio::sync::Notify, tokio::sync::Notify)>,
        pause_completion: Option<(tokio::sync::Notify, tokio::sync::Notify)>,
        part_count: AtomicUsize,
        abort_count: AtomicUsize,
        native_copy_count: AtomicUsize,
        delete_stream_count: AtomicUsize,
        delete_in_flight: AtomicUsize,
        /// High-water mark of concurrent deletions; 1 means serial.
        delete_max_in_flight: AtomicUsize,
    }

    /// Decrements the in-flight count when its stream is dropped.
    struct InFlightGuard(Arc<MultipartObservations>);

    impl Drop for InFlightGuard {
        fn drop(&mut self) {
            self.0.delete_in_flight.fetch_sub(1, Ordering::SeqCst);
        }
    }

    #[derive(Debug)]
    struct ObservedMultipartUpload {
        inner: Box<dyn MultipartUpload>,
        observations: Arc<MultipartObservations>,
        fail_parts: bool,
    }

    #[async_trait]
    impl MultipartUpload for ObservedMultipartUpload {
        fn put_part(&mut self, data: PutPayload) -> UploadPart {
            let index = self.observations.part_count.fetch_add(1, Ordering::SeqCst);
            if self.fail_parts {
                return Box::pin(async {
                    Err(object_store::Error::Generic {
                        store: "ObservedMultipartStore",
                        source: "injected multipart part failure".into(),
                    })
                });
            }
            let future = self.inner.put_part(data);
            if index == 0 && self.observations.pause_first_part.is_some() {
                let observations = self.observations.clone();
                let submitted = copy_diagnostics::CopyOperationId::current().unwrap();
                return Box::pin(async move {
                    assert_eq!(
                        copy_diagnostics::CopyOperationId::current(),
                        Some(submitted)
                    );
                    let (paused, resume) = observations.pause_first_part.as_ref().unwrap();
                    paused.notify_one();
                    resume.notified().await;
                    future.await
                });
            }
            future
        }

        async fn complete(&mut self) -> OSResult<PutResult> {
            if let Some((paused, resume)) = &self.observations.pause_completion {
                paused.notify_one();
                resume.notified().await;
            }
            self.inner.complete().await
        }

        async fn abort(&mut self) -> OSResult<()> {
            self.observations.abort_count.fetch_add(1, Ordering::SeqCst);
            self.inner.abort().await
        }
    }

    #[derive(Debug)]
    struct ObservedMultipartStore {
        inner: InMemory,
        observations: Arc<MultipartObservations>,
        fail_parts: bool,
        destination_size_adjustment: u64,
    }

    impl Display for ObservedMultipartStore {
        fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            write!(f, "ObservedMultipartStore")
        }
    }

    #[async_trait]
    impl OSObjectStore for ObservedMultipartStore {
        async fn put_opts(
            &self,
            location: &Path,
            bytes: PutPayload,
            opts: PutOptions,
        ) -> OSResult<PutResult> {
            self.inner.put_opts(location, bytes, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> OSResult<Box<dyn MultipartUpload>> {
            // Model an asynchronous create even though the backing store is in memory.
            tokio::task::yield_now().await;
            let inner = self.inner.put_multipart_opts(location, opts).await?;
            Ok(Box::new(ObservedMultipartUpload {
                inner,
                observations: self.observations.clone(),
                fail_parts: self.fail_parts,
            }))
        }

        async fn get_opts(&self, location: &Path, options: GetOptions) -> OSResult<GetResult> {
            let is_head = options.head;
            let mut result = self.inner.get_opts(location, options).await?;
            if is_head && location.filename() == Some("destination.bin") {
                result.meta.size = result
                    .meta
                    .size
                    .checked_add(self.destination_size_adjustment)
                    .expect("test destination size should not overflow");
            }
            Ok(result)
        }

        async fn get_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> OSResult<Vec<Bytes>> {
            self.inner.get_ranges(location, ranges).await
        }

        fn delete_stream(
            &self,
            locations: BoxStream<'static, OSResult<Path>>,
        ) -> BoxStream<'static, OSResult<Path>> {
            let observations = self.observations.clone();
            observations
                .delete_stream_count
                .fetch_add(1, Ordering::SeqCst);
            let in_flight = observations.delete_in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            observations
                .delete_max_in_flight
                .fetch_max(in_flight, Ordering::SeqCst);
            let guard = InFlightGuard(observations);
            let inner = self.inner.delete_stream(locations);
            // An in-memory delete resolves on first poll, so overlap is only
            // observable if the deletion yields.
            async move {
                tokio::task::yield_now().await;
                tokio::time::sleep(Duration::from_millis(5)).await;
                inner.map(move |result| {
                    let _ = &guard;
                    result
                })
            }
            .flatten_stream()
            .boxed()
        }

        fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, OSResult<ObjectMeta>> {
            self.inner.list(prefix)
        }

        fn list_with_offset(
            &self,
            prefix: Option<&Path>,
            offset: &Path,
        ) -> BoxStream<'static, OSResult<ObjectMeta>> {
            self.inner.list_with_offset(prefix, offset)
        }

        async fn list_with_delimiter(&self, prefix: Option<&Path>) -> OSResult<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(&self, from: &Path, to: &Path, opts: CopyOptions) -> OSResult<()> {
            self.observations
                .native_copy_count
                .fetch_add(1, Ordering::SeqCst);
            self.inner.copy_opts(from, to, opts).await
        }
    }

    #[async_trait]
    impl OSObjectStore for CopyFailingStore {
        async fn put_opts(
            &self,
            location: &Path,
            bytes: PutPayload,
            opts: PutOptions,
        ) -> OSResult<PutResult> {
            self.inner.put_opts(location, bytes, opts).await
        }
        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> OSResult<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }
        async fn get_opts(&self, location: &Path, options: GetOptions) -> OSResult<GetResult> {
            self.inner.get_opts(location, options).await
        }
        async fn get_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> OSResult<Vec<Bytes>> {
            self.inner.get_ranges(location, ranges).await
        }
        fn delete_stream(
            &self,
            locations: BoxStream<'static, OSResult<Path>>,
        ) -> BoxStream<'static, OSResult<Path>> {
            self.inner.delete_stream(locations)
        }
        fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, OSResult<ObjectMeta>> {
            self.inner.list(prefix)
        }
        fn list_with_offset(
            &self,
            prefix: Option<&Path>,
            offset: &Path,
        ) -> BoxStream<'static, OSResult<ObjectMeta>> {
            self.inner.list_with_offset(prefix, offset)
        }
        async fn list_with_delimiter(&self, prefix: Option<&Path>) -> OSResult<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }
        async fn copy_opts(&self, _from: &Path, _to: &Path, _opts: CopyOptions) -> OSResult<()> {
            Err(object_store::Error::Generic {
                store: "CopyFailingStore",
                source: "single-shot copy disabled in test".into(),
            })
        }
    }

    #[tokio::test]
    async fn test_copy_streams_objects_larger_than_threshold() {
        // memory:// is non-local but isn't an S3/GCS scheme, so copy() wouldn't
        // enable the fallback on its own. Drive copy_impl directly with
        // multipart_copy_fallback = true to exercise the streaming path. The
        // inner store rejects any single-shot copy, so a successful copy can only
        // have gone through the streaming branch.
        let mut store = ObjectStore::memory();
        store.inner = Arc::new(CopyFailingStore {
            inner: InMemory::new(),
        });

        let from = Path::from("source.bin");
        let contents = b"streaming multipart copy payload well past the tiny threshold";
        store.put(&from, contents).await.unwrap();

        // Source size (61 bytes) exceeds the threshold -> must stream via a
        // multipart write rather than a single-shot server-side copy.
        let streamed = Path::from("streamed.bin");
        let events = CopyEvents::default();
        store
            .copy_impl(
                &from,
                &streamed,
                true,
                8,
                Some(&events),
                &CopyDiagnostics::default(),
            )
            .await
            .unwrap();
        let events = events.0.into_inner().unwrap();
        let size = contents.len() as u64;
        assert!(events.ends_with(&[
            (streamed.clone(), size, CopyEvent::Transferring(size)),
            (streamed.clone(), size, CopyEvent::Completing)
        ]));
        let copied = store.read_one_all(&streamed).await.unwrap();
        assert_eq!(copied.as_ref(), contents.as_slice());

        // Source size below the threshold -> single-shot copy, which the inner
        // store rejects, confirming that the streaming branch (not native copy)
        // is what made the first copy succeed.
        let native = Path::from("native.bin");
        assert!(
            store
                .copy_impl(
                    &from,
                    &native,
                    true,
                    u64::MAX,
                    None,
                    &CopyDiagnostics::default()
                )
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn test_copy_via_stream_never_uses_native_copy() {
        let mut store = ObjectStore::memory();
        store.inner = Arc::new(CopyFailingStore {
            inner: InMemory::new(),
        });

        let source = Path::from("source.bin");
        let destination = Path::from("destination.bin");
        let contents = b"stream raw bytes instead of issuing native copy";
        store.put(&source, contents).await.unwrap();

        let result = store
            .copy_via_stream(&source, &store, &destination)
            .await
            .unwrap();

        assert_eq!(result.size, contents.len());
        assert_eq!(
            store.read_one_all(&destination).await.unwrap().as_ref(),
            contents
        );
    }

    #[tokio::test]
    async fn test_copy_if_not_exists_accepts_equal_size_local_retry() {
        let directory = TempStdDir::default();
        let (store, base_path) = ObjectStore::from_uri(directory.to_str().unwrap())
            .await
            .unwrap();
        let source = base_path.clone().join("source.bin");
        let destination = base_path.join("destination.bin");
        store.put(&source, b"new").await.unwrap();
        store.put(&destination, b"old").await.unwrap();

        let result = store
            .copy_if_not_exists_or_same_size(&source, &destination)
            .await
            .unwrap();

        assert_eq!(result.size, 3);
        assert_eq!(
            store.read_one_all(&destination).await.unwrap().as_ref(),
            b"old"
        );
    }

    #[tokio::test]
    async fn test_copy_if_not_exists_uses_native_copy() {
        let observations = Arc::new(MultipartObservations::default());
        let mut store = ObjectStore::memory();
        store.inner = Arc::new(ObservedMultipartStore {
            inner: InMemory::new(),
            observations: observations.clone(),
            fail_parts: false,
            destination_size_adjustment: 0,
        });

        let source = Path::from("source.bin");
        let destination = Path::from("destination.bin");
        let contents = vec![42; crate::object_writer::initial_upload_size() + 1];
        store.put(&source, &contents).await.unwrap();
        observations.part_count.store(0, Ordering::SeqCst);

        let result = store
            .copy_if_not_exists_or_same_size(&source, &destination)
            .await
            .unwrap();

        assert_eq!(result.size, contents.len());
        assert_eq!(observations.native_copy_count.load(Ordering::SeqCst), 1);
        assert_eq!(observations.part_count.load(Ordering::SeqCst), 0);
        assert_eq!(
            store.read_one_all(&destination).await.unwrap().as_ref(),
            contents.as_slice()
        );
    }

    #[tokio::test]
    async fn test_remove_stream_removes_every_path() {
        let store = ObjectStore::memory();
        let paths: Vec<Path> = (0..64).map(|i| Path::from(format!("obj-{i:03}"))).collect();
        for path in &paths {
            store.put(path, b"x").await.unwrap();
        }

        let to_remove = futures::stream::iter(paths.clone().into_iter().map(Ok)).boxed();
        let mut reported = store
            .remove_stream(to_remove)
            .try_collect::<Vec<_>>()
            .await
            .unwrap();

        // Concurrent deletion does not preserve order.
        reported.sort_unstable();
        let mut expected = paths.clone();
        expected.sort_unstable();
        assert_eq!(reported, expected);
        for path in &paths {
            assert!(!store.exists(path).await.unwrap(), "{path} still present");
        }
    }

    #[tokio::test]
    async fn test_remove_stream_tolerates_already_deleted() {
        // Callers list first and delete after, so a path can disappear in between.
        // Failing there abandons the whole sweep over one absent object.
        let store = ObjectStore::memory();
        let present = Path::from("present");
        let absent = Path::from("never-written");
        store.put(&present, b"x").await.unwrap();

        let to_remove =
            futures::stream::iter(vec![Ok(absent.clone()), Ok(present.clone())]).boxed();
        let mut removed = store
            .remove_stream(to_remove)
            .try_collect::<Vec<_>>()
            .await
            .expect("an already-absent path must not fail the stream");

        removed.sort_unstable();
        let mut expected = vec![absent, present.clone()];
        expected.sort_unstable();
        assert_eq!(removed, expected);
        assert!(!store.exists(&present).await.unwrap());
    }

    #[tokio::test]
    async fn test_remove_stream_deletes_concurrently() {
        // Serial deletion is a round trip per object; the high-water mark is 1
        // exactly when that regression happens.
        let observations = Arc::new(MultipartObservations::default());
        let mut store = ObjectStore::memory();
        store.inner = Arc::new(ObservedMultipartStore {
            inner: InMemory::new(),
            observations: observations.clone(),
            fail_parts: false,
            destination_size_adjustment: 0,
        });

        let paths: Vec<Path> = (0..64).map(|i| Path::from(format!("obj-{i:03}"))).collect();
        for path in &paths {
            store.put(path, b"x").await.unwrap();
        }

        let to_remove = futures::stream::iter(paths.clone().into_iter().map(Ok)).boxed();
        let removed = store
            .remove_stream(to_remove)
            .try_collect::<Vec<_>>()
            .await
            .unwrap();

        assert_eq!(removed.len(), paths.len());
        assert!(
            observations.delete_max_in_flight.load(Ordering::SeqCst) > 1,
            "deletions ran one at a time; remove_stream must overlap them"
        );
    }

    #[tokio::test]
    async fn test_delete_stream_removes_every_path() {
        let store = ObjectStore::memory();
        let paths: Vec<Path> = (0..64).map(|i| Path::from(format!("obj-{i:03}"))).collect();
        for path in &paths {
            store.put(path, b"x").await.unwrap();
        }

        let to_remove = futures::stream::iter(paths.clone().into_iter().map(Ok)).boxed();
        let mut reported = store
            .delete_stream(to_remove)
            .try_collect::<Vec<_>>()
            .await
            .unwrap();

        // Bulk deletion does not preserve order.
        reported.sort_unstable();
        let mut expected = paths.clone();
        expected.sort_unstable();
        assert_eq!(reported, expected);
        for path in &paths {
            assert!(!store.exists(path).await.unwrap(), "{path} still present");
        }
    }

    #[tokio::test]
    async fn test_bulk_copy_streams_when_server_side_copy_is_disabled() {
        let observations = Arc::new(MultipartObservations::default());
        let mut store = ObjectStore::memory();
        store.inner = Arc::new(ObservedMultipartStore {
            inner: InMemory::new(),
            observations: observations.clone(),
            fail_parts: false,
            destination_size_adjustment: 0,
        });

        let source = Path::from("source.bin");
        let destination = Path::from("destination.bin");
        let contents = b"stream by default";
        store.put(&source, contents).await.unwrap();

        let result = store
            .copy_bulk_with_server_side_copy(&source, &store, &destination, false, None)
            .await
            .unwrap();

        assert_eq!(result.size, contents.len());
        assert_eq!(observations.native_copy_count.load(Ordering::SeqCst), 0);
        assert_eq!(
            store.read_one_all(&destination).await.unwrap().as_ref(),
            contents
        );
    }

    #[test]
    fn test_explicit_storage_options_override_environment_defaults() {
        // Other tests read the process environment, so instead of setting these variables here
        // the test re-runs itself in a child process that starts with them. libtest names the
        // thread after the running test, so the child's filter cannot drift from this test's name.
        const CHILD_ENV: &str = "LANCE_TEST_STORAGE_OPTIONS_ENV_CHILD";
        if std::env::var_os(CHILD_ENV).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    std::thread::current().name().unwrap(),
                    "--nocapture",
                ])
                .env(CHILD_ENV, "1")
                .env("OBJECT_STORE_CLIENT_MAX_RETRIES", "1")
                .env("OBJECT_STORE_CLIENT_RETRY_TIMEOUT", "5")
                .env("AWS_ALLOW_HTTP", "true")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "child test failed: {}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
            return;
        }

        let explicit = StorageOptions::new(HashMap::from([
            ("CLIENT_MAX_RETRIES".to_string(), "10".to_string()),
            ("client_retry_timeout".to_string(), "60".to_string()),
            ("aws_allow_http".to_string(), "false".to_string()),
        ]));
        let defaulted = StorageOptions::new(HashMap::new());

        assert_eq!(explicit.client_max_retries(), 10);
        assert_eq!(explicit.client_retry_timeout(), 60);
        assert!(!explicit.allow_http());
        // The environment still supplies values the caller did not set.
        assert_eq!(defaulted.client_max_retries(), 1);
        assert_eq!(defaulted.client_retry_timeout(), 5);
        assert!(defaulted.allow_http());
    }

    #[test]
    #[serial(server_side_copy_env)]
    fn test_server_side_copy_environment_policy() {
        let previous_value = std::env::var_os(SERVER_SIDE_COPY_ENABLED_ENV);
        let mut store = ObjectStore::memory();
        store.scheme = "test-cloud".to_string();
        let destination_store = store.clone();

        // SAFETY: this serialized test is the only test that mutates this task-specific
        // environment variable, and it restores the original value before returning.
        unsafe { std::env::remove_var(SERVER_SIDE_COPY_ENABLED_ENV) };
        assert!(!store.uses_server_side_copy(&destination_store));

        // SAFETY: see the serialized-test guarantee above.
        unsafe { std::env::set_var(SERVER_SIDE_COPY_ENABLED_ENV, "true") };
        assert!(store.uses_server_side_copy(&destination_store));

        // SAFETY: restore the process environment before the test returns.
        unsafe {
            match previous_value {
                Some(value) => std::env::set_var(SERVER_SIDE_COPY_ENABLED_ENV, value),
                None => std::env::remove_var(SERVER_SIDE_COPY_ENABLED_ENV),
            }
        }
    }

    #[tokio::test]
    async fn test_bulk_copy_uses_server_side_copy_when_enabled_for_same_store() {
        let observations = Arc::new(MultipartObservations::default());
        let mut source_store = ObjectStore::memory();
        source_store.scheme = "test-cloud".to_string();
        source_store.inner = Arc::new(ObservedMultipartStore {
            inner: InMemory::new(),
            observations: observations.clone(),
            fail_parts: false,
            destination_size_adjustment: 0,
        });
        let destination_store = source_store.clone();

        let source = Path::from("source.bin");
        let destination = Path::from("destination.bin");
        let contents = b"use native copy when explicitly enabled";
        source_store.put(&source, contents).await.unwrap();

        let events = CopyEvents::default();
        let result = source_store
            .copy_bulk_with_server_side_copy(
                &source,
                &destination_store,
                &destination,
                true,
                Some(&events),
            )
            .await
            .unwrap();

        assert_eq!(result.size, contents.len());
        assert_eq!(observations.native_copy_count.load(Ordering::SeqCst), 1);
        let expected = [
            CopyEvent::Transferring(0),
            CopyEvent::Validating,
            CopyEvent::Complete,
        ]
        .map(|event| (destination.clone(), contents.len() as u64, event));
        assert_eq!(events.0.lock().unwrap().as_slice(), expected);
        assert_eq!(
            destination_store
                .read_one_all(&destination)
                .await
                .unwrap()
                .as_ref(),
            contents
        );
    }

    #[tokio::test]
    async fn test_bulk_copy_streams_for_distinct_clients_with_same_prefix() {
        let shared_inner = InMemory::new();
        let source_observations = Arc::new(MultipartObservations::default());
        let mut source_store = ObjectStore::memory();
        source_store.scheme = "test-cloud".to_string();
        source_store.store_prefix = "test-cloud$bucket".to_string();
        source_store.inner = Arc::new(ObservedMultipartStore {
            inner: shared_inner.clone(),
            observations: source_observations.clone(),
            fail_parts: false,
            destination_size_adjustment: 0,
        });
        let destination_observations = Arc::new(MultipartObservations::default());
        let mut destination_store = ObjectStore::memory();
        destination_store.scheme = "test-cloud".to_string();
        destination_store.store_prefix = "test-cloud$bucket".to_string();
        destination_store.inner = Arc::new(ObservedMultipartStore {
            inner: shared_inner,
            observations: destination_observations.clone(),
            fail_parts: false,
            destination_size_adjustment: 0,
        });

        let source = Path::from("source.bin");
        let destination = Path::from("destination.bin");
        let contents = b"use native copy when explicitly enabled";
        source_store.put(&source, contents).await.unwrap();

        let result = source_store
            .copy_bulk_with_server_side_copy(&source, &destination_store, &destination, true, None)
            .await
            .unwrap();

        assert_eq!(result.size, contents.len());
        assert_eq!(
            source_observations.native_copy_count.load(Ordering::SeqCst),
            0
        );
        assert_eq!(
            destination_observations
                .native_copy_count
                .load(Ordering::SeqCst),
            0
        );
        assert_eq!(
            destination_store
                .read_one_all(&destination)
                .await
                .unwrap()
                .as_ref(),
            contents
        );
    }

    #[tokio::test]
    async fn test_bulk_copy_rejects_server_side_destination_size_mismatch() {
        let observations = Arc::new(MultipartObservations::default());
        let mut source_store = ObjectStore::memory();
        source_store.scheme = "test-cloud".to_string();
        source_store.inner = Arc::new(ObservedMultipartStore {
            inner: InMemory::new(),
            observations: observations.clone(),
            fail_parts: false,
            destination_size_adjustment: 1,
        });
        let destination_store = source_store.clone();

        let source = Path::from("source.bin");
        let destination = Path::from("destination.bin");
        source_store
            .put(&source, b"validate native copy")
            .await
            .unwrap();

        let error = source_store
            .copy_bulk_with_server_side_copy(&source, &destination_store, &destination, true, None)
            .await
            .unwrap_err();

        assert!(
            error.to_string().contains("destination size mismatch"),
            "expected validation failure, got: {error}"
        );
        assert_eq!(observations.native_copy_count.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn test_bulk_copy_streams_across_stores_when_server_side_copy_is_enabled() {
        let source_store = ObjectStore::memory();
        let observations = Arc::new(MultipartObservations::default());
        let mut destination_store = ObjectStore::memory();
        destination_store.inner = Arc::new(ObservedMultipartStore {
            inner: InMemory::new(),
            observations: observations.clone(),
            fail_parts: false,
            destination_size_adjustment: 0,
        });

        let source = Path::from("source.bin");
        let destination = Path::from("destination.bin");
        let contents = b"cross-store copies must stream";
        source_store.put(&source, contents).await.unwrap();

        let result = source_store
            .copy_bulk_with_server_side_copy(&source, &destination_store, &destination, true, None)
            .await
            .unwrap();

        assert_eq!(result.size, contents.len());
        assert_eq!(observations.native_copy_count.load(Ordering::SeqCst), 0);
        assert_eq!(
            destination_store
                .read_one_all(&destination)
                .await
                .unwrap()
                .as_ref(),
            contents
        );
    }

    #[tokio::test]
    async fn test_copy_via_stream_preserves_local_not_found() {
        let directory = TempStdDir::default();
        let (store, base_path) = ObjectStore::from_uri(directory.to_str().unwrap())
            .await
            .unwrap();
        let source = base_path.clone().join("missing.bin");
        let destination = base_path.join("destination.bin");

        let error = store
            .copy_via_stream(&source, &store, &destination)
            .await
            .unwrap_err();

        assert!(
            error.is_not_found(),
            "expected not-found error, got: {error}"
        );
    }

    #[derive(Default)]
    struct CopyEvents(
        std::sync::Mutex<Vec<(Path, u64, CopyEvent)>>,
        Option<CopyOperationObserver>,
    );

    impl CopyObserver for CopyEvents {
        fn operation_observer(
            &self,
            source: &Path,
            destination: &Path,
        ) -> Option<CopyOperationObserver> {
            if self.1.is_some() {
                assert_eq!(source.as_ref(), "source.bin");
                assert_eq!(destination.as_ref(), "destination.bin");
            }
            self.1.clone()
        }

        fn observe(&self, destination: &Path, total: u64, event: CopyEvent) {
            self.0
                .lock()
                .unwrap()
                .push((destination.clone(), total, event));
        }
    }

    #[tokio::test]
    async fn test_bulk_copy_reports_bytes_while_multipart_completion_is_pending() {
        let mut source_store = ObjectStore::memory();
        // End the first write exactly at the multipart boundary.
        source_store.max_iop_size = crate::object_writer::initial_upload_size() as u64;
        let observations = Arc::new(MultipartObservations {
            pause_first_part: Some(Default::default()),
            pause_completion: Some(Default::default()),
            ..Default::default()
        });
        let mut destination_store = ObjectStore::memory();
        destination_store.inner = Arc::new(ObservedMultipartStore {
            inner: InMemory::new(),
            observations: observations.clone(),
            fail_parts: false,
            destination_size_adjustment: 0,
        });

        let source = Path::from("source.bin");
        let destination = Path::from("destination.bin");
        let contents = vec![42; crate::object_writer::initial_upload_size() * 2 + 1];
        source_store.put(&source, &contents).await.unwrap();

        use copy_diagnostics::CopyOperationEvent as Event;
        let (diagnostics, operations) = CopyDiagnostics::recording();
        let returned = Arc::new(tokio::sync::Notify::new());
        let part_returned = returned.clone();
        let record = diagnostics.0.unwrap();
        let events = CopyEvents(
            Default::default(),
            Some(Arc::new(move |obs| {
                let first_returned =
                    matches!(obs.operation, CopyOperation::UploadPart { index: 0, .. })
                        && obs.event == (Event::Returned { success: true });
                record(obs);
                if first_returned {
                    part_returned.notify_one();
                }
            })),
        );
        let copy = source_store.copy_bulk_with_observer(
            &source,
            &destination_store,
            &destination,
            Some(&events),
        );
        tokio::pin!(copy);
        let (uploading, release_part) = observations.pause_first_part.as_ref().unwrap();
        tokio::select! {
            _ = uploading.notified() => {},
            result = &mut copy => panic!("copy returned with a blocked part: {result:?}"),
        }
        release_part.notify_one();
        // The part task can finish while the copy (and therefore the writer) is unpolled.
        returned.notified().await;
        let first_part = CopyOperation::UploadPart {
            index: 0,
            bytes: crate::object_writer::initial_upload_size(),
        };
        {
            let ops = operations.lock().unwrap();
            let submitted = ops
                .iter()
                .find(|op| op.operation == first_part && op.event == Event::Submitted)
                .unwrap();
            let child = ops
                .iter()
                .find(|op| op.id == submitted.id && op.event == Event::Wake)
                .unwrap()
                .task;
            assert!(child.is_some());
            assert_ne!(child, submitted.task);
            assert!(
                ops.iter()
                    .any(|op| op.id == submitted.id && op.task == child && op.event == Event::Poll)
            );
            assert!(
                !ops.iter()
                    .any(|op| op.id == submitted.id && op.event == Event::Collected)
            );
            assert!(
                !ops.iter()
                    .any(|op| op.operation == CopyOperation::CompleteMultipart)
            );
        }
        let (paused, resume) = observations.pause_completion.as_ref().unwrap();
        tokio::select! {
            _ = paused.notified() => {},
            result = &mut copy => panic!("copy returned before multipart completion: {result:?}"),
        }
        let total = contents.len() as u64;
        let mut expected = vec![(destination.clone(), total, CopyEvent::Transferring(0))];
        for start in (0..contents.len()).step_by(source_store.max_iop_size() as usize) {
            let accepted = (start as u64 + source_store.max_iop_size()).min(total);
            expected.push((
                destination.clone(),
                total,
                CopyEvent::Transferring(accepted),
            ));
        }
        expected.push((destination.clone(), total, CopyEvent::Completing));
        assert_eq!(*events.0.lock().unwrap(), expected);
        {
            let ops = operations.lock().unwrap();
            assert!(
                ops.iter()
                    .any(|op| op.operation == first_part && op.event == Event::Collected)
            );
            assert!(
                ops.iter()
                    .any(|op| op.operation == CopyOperation::CompleteMultipart
                        && op.event == Event::Poll)
            );
            assert!(
                !ops.iter()
                    .any(|op| op.operation == CopyOperation::DestinationMetadata)
            );
        }
        assert!(!destination_store.exists(&destination).await.unwrap());
        resume.notify_one();
        let result = copy.await.unwrap();
        {
            let ops = operations.lock().unwrap();
            let finished: Vec<_> = ops
                .iter()
                .filter(|op| op.event == (Event::Returned { success: true }))
                .map(|op| op.operation)
                .collect();
            assert_eq!(finished.first(), Some(&CopyOperation::SourceMetadata));
            let first_write = finished
                .iter()
                .position(|op| *op == CopyOperation::Write { offset: 0 })
                .unwrap();
            assert!(
                finished[..first_write].contains(&CopyOperation::CreateMultipart),
                "the first chunk should drive multipart creation to completion"
            );
            assert!(finished.contains(&CopyOperation::ReadRange {
                start: 0,
                end: source_store.max_iop_size() as usize
            }));
            assert!(finished.ends_with(&[
                CopyOperation::CompleteMultipart,
                CopyOperation::Shutdown,
                CopyOperation::DestinationMetadata
            ]));
        }
        expected.push((destination.clone(), total, CopyEvent::Validating));
        expected.push((destination.clone(), total, CopyEvent::Complete));
        assert_eq!(*events.0.lock().unwrap(), expected);
        assert_eq!(result.size, contents.len());
        assert!(
            observations.part_count.load(Ordering::SeqCst) >= 2,
            "stream copy should split a large destination into multiple upload parts"
        );
        assert_eq!(
            destination_store
                .read_one_all(&destination)
                .await
                .unwrap()
                .as_ref(),
            contents.as_slice()
        );
    }

    #[tokio::test]
    async fn test_copy_via_stream_aborts_failed_upload_and_retains_source() {
        let source_store = ObjectStore::memory();
        let observations = Arc::new(MultipartObservations::default());
        let mut destination_store = ObjectStore::memory();
        destination_store.inner = Arc::new(ObservedMultipartStore {
            inner: InMemory::new(),
            observations: observations.clone(),
            fail_parts: true,
            destination_size_adjustment: 0,
        });

        let source = Path::from("source.bin");
        let destination = Path::from("destination.bin");
        let contents = vec![7; crate::object_writer::initial_upload_size() * 2];
        source_store.put(&source, &contents).await.unwrap();

        let error = source_store
            .copy_via_stream(&source, &destination_store, &destination)
            .await
            .unwrap_err();
        let error_message = error.to_string();
        assert!(
            (error_message.contains("destination write")
                || error_message.contains("destination completion"))
                && error_message.contains("injected multipart part failure"),
            "expected upload-stage context and the underlying error, got: {error}"
        );

        tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                if observations.abort_count.load(Ordering::SeqCst) > 0 {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("multipart abort should complete");
        assert_eq!(observations.abort_count.load(Ordering::SeqCst), 1);
        assert_eq!(
            source_store.read_one_all(&source).await.unwrap().as_ref(),
            contents.as_slice()
        );
        assert!(!destination_store.exists(&destination).await.unwrap());
    }

    #[tokio::test]
    async fn test_copy_via_stream_rejects_destination_size_mismatch() {
        let source_store = ObjectStore::memory();
        let mut destination_store = ObjectStore::memory();
        destination_store.inner = Arc::new(ObservedMultipartStore {
            inner: InMemory::new(),
            observations: Arc::new(MultipartObservations::default()),
            fail_parts: false,
            destination_size_adjustment: 1,
        });

        let source = Path::from("source.bin");
        let destination = Path::from("destination.bin");
        let contents = b"validate the destination after completion";
        source_store.put(&source, contents).await.unwrap();

        let events = CopyEvents::default();
        let error = source_store
            .copy_bulk_with_observer(&source, &destination_store, &destination, Some(&events))
            .await
            .unwrap_err();
        assert_eq!(
            events.0.lock().unwrap().last().unwrap().2,
            CopyEvent::Validating
        );
        assert!(
            error.to_string().contains("destination size mismatch"),
            "expected validation failure, got: {error}"
        );
    }

    #[test]
    #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
    fn test_client_options_extracts_headers() {
        let opts = StorageOptions(HashMap::from([
            ("headers.x-custom-foo".to_string(), "bar".to_string()),
            ("headers.x-ms-version".to_string(), "2023-11-03".to_string()),
            ("region".to_string(), "us-west-2".to_string()),
        ]));
        #[cfg(not(feature = "gcp"))]
        opts.client_options().unwrap();

        // Verify non-header keys are not consumed as headers by creating
        // another StorageOptions with no headers.* keys.
        let opts_no_headers = StorageOptions(HashMap::from([(
            "region".to_string(),
            "us-west-2".to_string(),
        )]));
        opts_no_headers.client_options().unwrap();

        // Smoke test: the client_options with headers should be usable
        // in a builder (we can't inspect the headers directly, but building
        // should not fail).
        #[cfg(feature = "gcp")]
        {
            use object_store::gcp::GoogleCloudStorageBuilder;
            let _builder = GoogleCloudStorageBuilder::new()
                .with_client_options(opts.client_options().unwrap())
                .with_url("gs://test-bucket");
        }
    }

    #[test]
    #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
    fn test_client_options_rejects_invalid_header_name() {
        let opts = StorageOptions(HashMap::from([(
            "headers.bad header".to_string(),
            "value".to_string(),
        )]));
        let err = opts.client_options().unwrap_err();
        assert!(err.to_string().contains("invalid header name"));
    }

    #[test]
    #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
    fn test_client_options_rejects_invalid_header_value() {
        let opts = StorageOptions(HashMap::from([(
            "headers.x-good-name".to_string(),
            "bad\x01value".to_string(),
        )]));
        let err = opts.client_options().unwrap_err();
        assert!(err.to_string().contains("invalid header value"));
    }

    #[test]
    #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
    fn test_client_options_empty_when_no_header_keys() {
        let opts = StorageOptions(HashMap::from([
            ("region".to_string(), "us-east-1".to_string()),
            ("access_key_id".to_string(), "AKID".to_string()),
        ]));
        opts.client_options().unwrap();
    }

    #[test]
    fn test_storage_authority_and_prefix_matching() {
        assert!(is_local_storage_uri("/tmp/table.lance").unwrap());
        assert!(is_local_storage_uri("file:///tmp/table.lance").unwrap());
        assert!(is_local_storage_uri("file-object-store:///tmp/table.lance").unwrap());
        assert!(is_local_storage_uri("file+uring:///tmp/table.lance").unwrap());
        assert!(!is_local_storage_uri("s3://bucket/table.lance").unwrap());
        assert!(!is_local_storage_uri("memory://table.lance").unwrap());
        assert!(!is_local_storage_uri("hf://datasets/acme/repo/table.lance").unwrap());

        assert!(is_same_storage_authority("/tmp/a", None, "file-object-store:///var/b").unwrap());
        assert!(
            is_same_storage_authority("s3+ddb://bucket/a", None, "s3://bucket/other/b").unwrap()
        );
        assert!(!is_same_storage_authority("s3://bucket-a/a", None, "s3://bucket-b/a").unwrap());
        assert!(is_same_storage_authority("cosn://bucket/a", None, "cos://bucket/b").unwrap());
        assert!(is_same_storage_authority("memory://table-a", None, "memory://table-b").unwrap());
        assert!(
            is_same_storage_authority(
                "hf://datasets/acme/repo/a",
                None,
                "hf://datasets/acme/repo@main/b",
            )
            .unwrap()
        );
        assert!(
            !is_same_storage_authority(
                "hf://datasets/acme/repo@rev-a/a",
                None,
                "hf://datasets/acme/repo@rev-b/b",
            )
            .unwrap()
        );
        let pinned_opts = HashMap::from([("hf_revision".to_string(), "rev-a".to_string())]);
        assert!(
            is_same_storage_authority(
                "hf://datasets/acme/repo/a",
                Some(&pinned_opts),
                "hf://datasets/acme/repo@rev-a/b",
            )
            .unwrap()
        );
        assert!(
            !is_same_storage_authority(
                "hf://datasets/acme/repo/a",
                Some(&pinned_opts),
                "hf://datasets/acme/repo/b",
            )
            .unwrap()
        );

        assert!(
            is_same_registered_base_authority(
                "hf://datasets/acme/repo/a",
                Some(&pinned_opts),
                "hf://datasets/acme/repo/b",
            )
            .unwrap()
        );
        assert!(
            !is_same_registered_base_authority(
                "hf://datasets/acme/repo/a",
                Some(&pinned_opts),
                "hf://datasets/acme/repo@rev-b/b",
            )
            .unwrap()
        );
        assert_eq!(
            storage_prefix_match("hf://datasets/acme/repo@rev-a", "hf://datasets/acme/repo/b",)
                .unwrap(),
            None
        );

        let bucket_score = storage_prefix_match("s3://bucket", "s3://bucket/dir/sub/file")
            .unwrap()
            .unwrap();
        let dir_score = storage_prefix_match("s3://bucket/dir", "s3://bucket/dir/sub/file")
            .unwrap()
            .unwrap();
        let sub_score = storage_prefix_match("s3://bucket/dir/sub", "s3://bucket/dir/sub/file")
            .unwrap()
            .unwrap();
        assert!(bucket_score < dir_score && dir_score < sub_score);
        assert!(
            storage_prefix_match("s3://bucket/dir", "s3://bucket/dir2/file")
                .unwrap()
                .is_none()
        );
        assert!(
            storage_prefix_match("s3://bucket-a/dir", "s3://bucket-b/dir/file")
                .unwrap()
                .is_none()
        );
    }
}
