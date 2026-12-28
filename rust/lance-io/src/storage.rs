// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Lance storage, scheduling, and instrumentation.
//!
//! A [`StorageRegistry`] resolves URI schemes through [`StorageProvider`]s.
//! Each provider supplies a [`StorageBackend`] that can be decorated by
//! [`BackendWrapper`]s. Use [`backend::object_store`] to adapt an existing
//! Apache Arrow object store. Applications use [`Storage`] for I/O.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::io::ErrorKind;
use std::ops::Range;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use ::tracing::{Span, field::Empty, instrument};
use bytes::Bytes;
use chrono::{DateTime, Utc};
use futures::FutureExt;
use futures::{StreamExt, TryStreamExt, future, stream::BoxStream};
use lance_core::deepsize::DeepSizeOf;
use lance_core::error::LanceOptionExt;
use lance_core::utils::parse::{parse_env_as_bool, str_is_truthy};
use lance_derive::async_trait;
use list_retry::ListRetryStream;
#[cfg(feature = "aws")]
use object_store::aws::AwsCredentialProvider;
#[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
use object_store::{ClientOptions, HeaderMap, HeaderValue};
pub mod backend;
#[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
pub mod transport;
mod types;

pub use backend::{BackendWrapper, MultipartUpload, StorageBackend};
pub use lance_core::storage::{Error, Path, Result, path, path::PathPart};
use tokio::io::AsyncWriteExt;
pub use types::*;
use url::Url;

use super::local::LocalObjectReader;
#[cfg(target_os = "linux")]
use crate::direct::DirectObjectReader;
#[cfg(target_os = "linux")]
use crate::uring::{UringCurrentThreadReader, UringReader};
mod copy;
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
pub(crate) mod physical_id;
pub use physical_id::PhysicalStoreId;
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
use crate::object_reader::{ConditionalGetSupport, SmallReader, read_exact_range_stream};
use crate::object_writer::{LocalWriter, WriteResult};
use crate::scheduler::{SCHEDULER_ERROR_MODE_STORAGE_OPTION, SchedulerErrorMode};
use crate::traits::{Writer, copy_reader_with_progress};
use crate::utils::tracking_store::{IOTracker, IoStats};
use crate::{object_reader::CloudObjectReader, object_writer::ObjectWriter, traits::Reader};
use lance_core::{Error as LanceError, Result as LanceResult};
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

/// Optional bounds for a recursive [`Storage::list_with_options`] listing.
/// By default all files under the prefix are included.
#[derive(Clone, Debug, Default)]
pub struct ListOptions {
    offset: Option<Path>,
    unmodified_since: Option<DateTime<Utc>>,
}

impl ListOptions {
    /// Start strictly after this full object key, including the listing prefix.
    pub fn with_offset(mut self, offset: Path) -> Self {
        self.offset = Some(offset);
        self
    }

    /// Include files last modified at or before the cutoff. Pass `None` to clear it.
    pub fn with_unmodified_since(mut self, cutoff: impl Into<Option<DateTime<Utc>>>) -> Self {
        self.unmodified_since = cutoff.into();
        self
    }
}

/// Metadata and capabilities from the source HEAD. Keep its stream payload
/// out of the copy future: the payload is Send, but borrowing it is not.
struct AdmittedCopySource {
    meta: ObjectMeta,
    conditions: Option<ConditionalGetSupport>,
    route: BulkCopyRoute,
}

enum BulkCopyRoute {
    Native,
    SingleRangeStream,
    BufferedRanges,
}

enum StreamCopyReader<'a> {
    Buffered(Box<dyn Reader>),
    SingleRange(&'a AdmittedCopySource),
}

impl AdmittedCopySource {
    fn read_options(&self) -> GetOptions {
        let mut options = GetOptions {
            range: Some(0..self.meta.size),
            ..Default::default()
        };
        // Keep body retries at the reader boundary even when the backend
        // cannot supply a usable condition.
        options.extensions.insert(SnapshotGet);
        options.if_match =
            self.meta.e_tag.clone().filter(|etag| {
                strong_etag(etag) && self.conditions.is_none_or(|cap| cap.has_if_match)
            });
        if options.if_match.is_none() {
            options.version = self.meta.version.clone().filter(|version| {
                !version.is_empty()
                    && version != "null"
                    && self.conditions.is_none_or(|cap| cap.has_version)
            });
        }
        options
    }
}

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
    lance_core::utils::parse::parse_env_int_or("LANCE_MAX_IOP_SIZE", 16 * 1024 * 1024, 0)
});

pub const DEFAULT_DOWNLOAD_RETRY_COUNT: usize = 3;

/// Storage option that sets the registry-wide minimum prune threshold of the
/// object store cache; see [`StorageOptions::storage_cache_prune_threshold`].
pub const STORAGE_CACHE_PRUNE_THRESHOLD_OPTION: &str = "object_store_cache_prune_threshold";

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
    source: Error,
) -> Error {
    // Preserve actionable backend errors, adding copy context only to opaque failures.
    let store = match &source {
        Error::Generic { store, .. } => *store,
        Error::External { .. } => "copy",
        _ => return source,
    };
    Error::Generic {
        store,
        source: Box::new(StreamCopyError {
            stage,
            source_path: source_path.to_string(),
            destination_path: destination_path.to_string(),
            source: Box::new(source),
        }),
    }
}

pub use providers::{
    BackendConfig, CommitHandlerType, LocalIo, RangeReaderFactory, ReaderOpenContext,
    StorageProvider, StorageRegistry, StorageRegistryStats,
};
pub use read_dir::ReadDirOptions;
pub use storage_options::{
    BASE_SCOPED_OPTION_PREFIX, BaseScopedStorageOptionsProvider, EXPIRES_AT_MILLIS_KEY,
    LanceNamespaceStorageOptionsProvider, REFRESH_OFFSET_MILLIS_KEY, StorageOptionsAccessor,
    StorageOptionsProvider, has_base_scoped_options, parse_base_scoped_key,
    resolve_base_scoped_options,
};

#[async_trait]
pub trait StorageExt {
    /// Returns true if the file exists.
    async fn exists(&self, path: &Path) -> Result<bool>;
}

#[async_trait]
pub(super) trait LocalDirOperations: std::fmt::Debug + Send + Sync {
    fn file_to_filesystem(&self, path: &Path) -> LanceResult<PathBuf>;
    fn directory_to_filesystem(&self, path: &Path) -> LanceResult<PathBuf>;
    async fn remove_dir_all(&self, path: &Path) -> LanceResult<()>;
    async fn canonicalize(&self, path: &Path) -> LanceResult<Option<PathBuf>>;
}

pub(crate) fn canonicalize_local_io_result(
    result: std::io::Result<PathBuf>,
) -> LanceResult<Option<PathBuf>> {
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
pub struct DeletePermissionDenied(Error);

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

fn delete_permission_denied(location: &Path, error: Error) -> Error {
    Error::PermissionDenied {
        path: location.to_string(),
        source: Box::new(DeletePermissionDenied(error)),
    }
}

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
fn delete_permission_denied_os(
    location: &object_store::path::Path,
    error: object_store::Error,
) -> object_store::Error {
    object_store::Error::PermissionDenied {
        path: location.to_string(),
        source: Box::new(DeletePermissionDenied(
            crate::storage::backend::object_store::from_error(error),
        )),
    }
}

fn invalid_input(source: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> Error {
    Error::InvalidInput {
        source: source.into(),
    }
}

fn local_error(source: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> Error {
    Error::Generic {
        store: "local",
        source: source.into(),
    }
}

fn copy_error(message: String) -> Error {
    Error::Generic {
        store: "copy",
        source: message.into(),
    }
}

// Providers, readers and writers also serve callers that use lance_core::Result.
// Recover the storage category when crossing back into the storage API.
fn storage_error(error: LanceError) -> Error {
    match error {
        LanceError::InvalidInput { source, .. } => Error::InvalidInput { source },
        LanceError::NotSupported { source, .. } => Error::NotSupported { source },
        LanceError::IO { source, .. } => match source.downcast::<Error>() {
            Ok(error) => *error,
            Err(source) => match source.downcast::<path::Error>() {
                Ok(source) => Error::InvalidPath { source },
                Err(source) => Error::External { source },
            },
        },
        other => other.into(),
    }
}

pub(crate) fn local_storage_error(error: LanceError) -> Error {
    match storage_error(error) {
        Error::External { source } => local_error(source),
        other => other,
    }
}

#[async_trait]
impl<B: StorageBackend + ?Sized> StorageExt for B {
    async fn exists(&self, path: &Path) -> Result<bool> {
        match self
            .get_opts(
                path,
                GetOptions {
                    head: true,
                    ..Default::default()
                },
            )
            .await
        {
            Ok(_) => Ok(true),
            Err(Error::NotFound { path: _, source: _ }) => Ok(false),
            Err(e) => Err(e),
        }
    }
}

struct ExternalBlobStore {
    inner: Arc<dyn StorageBackend>,
    view: std::sync::Mutex<std::sync::Weak<Storage>>,
}

impl ExternalBlobStore {
    fn new(inner: Arc<dyn StorageBackend>) -> Self {
        Self {
            inner,
            view: Default::default(),
        }
    }
}

impl Clone for ExternalBlobStore {
    fn clone(&self) -> Self {
        // A cloned Storage is a separate binding and must derive its own view.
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

/// Wraps a [`StorageBackend`] with Lance I/O behavior.
///
/// All fallible methods return [`lance_io::storage::Result`](Result), including
/// each item in a listing or removal stream. Match [`Error`] here to distinguish
/// missing objects, invalid input, and conditional write failures. Conversion
/// to [`lance_core::Error`] preserves [`Error::NotFound`], [`Error::InvalidInput`]
/// and [`Error::NotSupported`]. Other storage errors become I/O errors.
#[derive(Clone)]
pub struct Storage {
    inner: Arc<dyn StorageBackend>,
    // The same physical store with external-blob wrapping rules.
    external_blob_inner: Option<ExternalBlobStore>,
    // Keep the registry's weak binding alive while only an external view is held.
    _external_blob_origin: Option<Arc<Self>>,
    mutation_backend: Option<MutationBackend>,
    opendal_path_encoding: bool,
    commit_handler_type: Option<CommitHandlerType>,
    native_s3_lister_backend: bool,
    builtin_physical_store: Option<providers::BuiltinPhysicalStoreKind>,
    physical_store_id: Option<PhysicalStoreId>,
    // Provider-owned native directory operations for rooted local stores.
    local_dir_operations: Option<Arc<dyn LocalDirOperations>>,
    // A delete-only view of marker keys, passed through the same wrappers as file operations.
    directory_backend: Option<Arc<dyn StorageBackend>>,
    // Whether local writes sync file data and directory entries before returning.
    local_fsync: bool,
    direct_local_io: bool,
    local_io: LocalIo,
    is_local: bool,
    is_remote: bool,
    prefers_lite_scheduler: bool,
    max_single_copy_size: Option<u64>,
    scheme: String,
    block_size: usize,
    has_explicit_block_size: bool,
    max_iop_size: u64,
    range_reader_factory: Option<Arc<dyn RangeReaderFactory>>,
    whole_page_reads: bool,
    has_backend_wrapper: bool,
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

impl std::fmt::Debug for Storage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Storage")
            .field("inner", &self.inner)
            .field("scheme", &self.scheme)
            .field("local_fsync", &self.local_fsync)
            .field("block_size", &self.block_size)
            .field("max_iop_size", &self.max_iop_size)
            .field(
                "has_range_reader_factory",
                &self.range_reader_factory.is_some(),
            )
            .field("whole_page_reads", &self.whole_page_reads)
            .field("has_backend_wrapper", &self.has_backend_wrapper)
            .field(
                "use_constant_size_upload_parts",
                &self.use_constant_size_upload_parts,
            )
            .field("list_is_lexically_ordered", &self.list_is_lexically_ordered)
            .field("io_parallelism", &self.io_parallelism)
            .field("download_retry_count", &self.download_retry_count)
            .field("io_tracker", &self.io_tracker)
            .field("store_prefix", &self.store_prefix)
            .field("commit_handler_type", &self.commit_handler_type())
            .finish()
    }
}

impl DeepSizeOf for Storage {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        // We aren't counting `inner` here which is problematic but a Storage
        // shouldn't be too big.  The only exception might be the write cache but, if
        // the writer cache has data, it means we're using it somewhere else that isn't
        // a cache and so that doesn't really count.
        self.scheme.deep_size_of_children(context) + self.block_size.deep_size_of_children(context)
    }
}

impl std::fmt::Display for Storage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Storage({})", self.scheme)
    }
}

/// Weak identity handle for a [`Storage`]'s underlying backend instance.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct BackendIdentity(std::sync::Weak<dyn StorageBackend>);

impl BackendIdentity {
    /// Address key for bucketing identities in a map.
    pub fn addr(&self) -> usize {
        self.0.as_ptr() as *const () as usize
    }

    /// Whether the underlying backend is still alive.
    pub fn is_alive(&self) -> bool {
        self.0.strong_count() > 0
    }

    /// Whether two handles refer to the same backend allocation.
    pub fn ptr_eq(&self, other: &Self) -> bool {
        std::sync::Weak::ptr_eq(&self.0, &other.0)
    }
}

/// Parameters to create a [Storage] binding.
#[derive(Clone)]
pub struct StorageParams {
    pub block_size: Option<usize>,
    /// I/O request parallelism, at least 1. `Some` overrides `LANCE_IO_THREADS`;
    /// `None` uses that variable, then the provider's default. Invalid values
    /// return an error when constructing the store. See [`Storage::with_io_parallelism`].
    ///
    /// ```
    /// use lance_io::storage::StorageParams;
    /// let params = StorageParams { io_parallelism: Some(8), ..Default::default() };
    /// assert_eq!(params.io_parallelism, Some(8));
    /// ```
    pub io_parallelism: Option<usize>,
    /// Refresh offset for AWS credentials when using the legacy AWS credentials path.
    /// For StorageOptionsAccessor, use `refresh_offset_millis` storage option instead.
    pub s3_credentials_refresh_offset: Duration,
    /// Explicit process-local credentials for native S3 and its DynamoDB commit store.
    /// When absent, credentials come from the storage options or AWS provider chain.
    /// This provider is separate from exported storage options. Reuse its allocation
    /// across opens that share an identity.
    /// Exhaustive struct literals and patterns must include this field when AWS
    /// support is enabled. Struct update syntax uses the default of `None`.
    ///
    /// ```
    /// # #[cfg(feature = "aws")]
    /// # fn bind(provider: object_store::aws::AwsCredentialProvider) {
    /// use lance_io::storage::StorageParams;
    /// let params = StorageParams {
    ///     aws_credentials: Some(provider),
    ///     ..Default::default()
    /// };
    /// assert!(params.storage_options().is_none());
    /// # }
    /// ```
    #[cfg(feature = "aws")]
    pub aws_credentials: Option<AwsCredentialProvider>,
    /// Storage backend decorators applied in order before I/O tracking.
    pub backend_wrappers: Vec<Arc<dyn BackendWrapper>>,
    /// Customizes each configured HTTP client opened by native S3, GCS, and Azure stores.
    ///
    /// Lance's own HTTP layers (the AIMD throttle and the metrics) wrap it, so it sees every
    /// attempt the provider's retry loop makes. Stores and AIMD state are shared only between
    /// params that hold the same `Arc`, so reuse one wrapper for one bucket.
    #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
    pub http_client_wrapper: Option<Arc<dyn crate::storage::transport::HttpClientWrapper>>,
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

impl std::fmt::Debug for StorageParams {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut debug = f.debug_struct("StorageParams");
        debug
            .field("block_size", &self.block_size)
            .field("io_parallelism", &self.io_parallelism)
            .field(
                "s3_credentials_refresh_offset",
                &self.s3_credentials_refresh_offset,
            )
            .field("backend_wrappers", &self.backend_wrappers);
        #[cfg(feature = "aws")]
        debug.field("has_aws_credentials", &self.aws_credentials.is_some());
        #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
        debug.field("http_client_wrapper", &self.http_client_wrapper);
        debug
            .field("storage_options_accessor", &self.storage_options_accessor)
            .field(
                "use_constant_size_upload_parts",
                &self.use_constant_size_upload_parts,
            )
            .field("list_is_lexically_ordered", &self.list_is_lexically_ordered)
            .finish()
    }
}

impl Default for StorageParams {
    fn default() -> Self {
        Self {
            block_size: None,
            io_parallelism: None,
            s3_credentials_refresh_offset: Duration::from_secs(60),
            #[cfg(feature = "aws")]
            aws_credentials: None,
            backend_wrappers: Vec::new(),
            #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
            http_client_wrapper: None,
            storage_options_accessor: None,
            use_constant_size_upload_parts: false,
            list_is_lexically_ordered: None,
        }
    }
}

impl StorageParams {
    /// Resolve an inherited base binding without transferring the primary's
    /// local credentials to a different authority.
    #[doc(hidden)]
    pub fn for_inherited_base(
        &self,
        primary_uri: Option<&str>,
        base_uri: &str,
        base_id: u32,
        trusted_native_branch: bool,
    ) -> LanceResult<Self> {
        let mut scoped = self.scoped_to_base(Some(base_id)).into_owned();
        #[cfg(feature = "aws")]
        if self.aws_credentials.is_some() {
            let url = uri_to_url(base_uri)?;
            if self.local_aws_base_scope().is_some() {
                self.validate_local_aws_base(&url, Some(base_id))?;
                return Ok(scoped);
            }
            scoped.aws_credentials = providers::aws::base_aws_credentials(
                self,
                &scoped,
                primary_uri,
                base_uri,
                base_id,
                trusted_native_branch,
            )?;
            scoped.storage_options_accessor =
                Some(Arc::new(StorageOptionsAccessor::for_local_aws_base(
                    scoped.storage_options().cloned().unwrap_or_default(),
                    url,
                    base_id,
                )));
        }
        #[cfg(not(feature = "aws"))]
        let _ = (primary_uri, base_uri, trusted_native_branch, &mut scoped);
        Ok(scoped)
    }

    #[doc(hidden)]
    pub fn has_local_aws_credentials(&self) -> bool {
        #[cfg(feature = "aws")]
        return self.aws_credentials.is_some();
        #[cfg(not(feature = "aws"))]
        false
    }

    #[cfg(feature = "aws")]
    fn local_aws_base_scope(&self) -> Option<&(Url, u32)> {
        self.storage_options_accessor
            .as_ref()?
            .local_aws_base_scope
            .as_ref()
    }

    /// Check that an inferred authorization still refers to its original base.
    #[doc(hidden)]
    pub fn validate_local_aws_base(&self, uri: &Url, id: Option<u32>) -> LanceResult<()> {
        self.validate_local_aws_base_uri(uri)?;
        #[cfg(feature = "aws")]
        if let Some((_, bound_id)) = self.local_aws_base_scope()
            && id != Some(*bound_id)
        {
            return Err(LanceError::invalid_input(
                "The process-local S3 binding is restricted to its original base",
            ));
        }
        #[cfg(not(feature = "aws"))]
        let _ = id;
        Ok(())
    }

    fn validate_local_aws_base_uri(&self, uri: &Url) -> LanceResult<()> {
        #[cfg(feature = "aws")]
        if self
            .local_aws_base_scope()
            .is_some_and(|(bound_uri, _)| bound_uri != uri)
        {
            return Err(LanceError::invalid_input(
                "The process-local S3 binding is restricted to its original URI",
            ));
        }
        #[cfg(not(feature = "aws"))]
        let _ = uri;
        Ok(())
    }

    pub(crate) fn has_http_client_wrapper(&self) -> bool {
        #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
        {
            self.http_client_wrapper.is_some()
        }
        #[cfg(not(any(feature = "aws", feature = "azure", feature = "gcp")))]
        {
            false
        }
    }
    fn resolved_io_parallelism(&self, default: usize) -> LanceResult<Arc<IoParallelism>> {
        if let Some(value) = self.io_parallelism {
            validate_io_parallelism(value)?;
            return Ok(Arc::new(IoParallelism {
                default,
                environment: None,
                configured: OnceLock::from(Some(value)),
            }));
        }
        let environment = if let Ok(raw) = std::env::var("LANCE_IO_THREADS") {
            let value = lance_core::utils::parse::parse_env_int("LANCE_IO_THREADS", &raw, 1)
                .map_err(LanceError::invalid_input)?;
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
    pub fn resolved_block_size(&self) -> LanceResult<Option<usize>> {
        if self.block_size.is_some() {
            return Ok(self.block_size);
        }
        match self.storage_options() {
            Some(options) => StorageOptions(options.clone()).block_size(),
            None => Ok(None),
        }
    }

    pub(crate) fn scheduler_error_mode(&self) -> LanceResult<SchedulerErrorMode> {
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

fn validate_io_parallelism(value: usize) -> LanceResult<()> {
    if value == 0 {
        return Err(LanceError::invalid_input(
            "io_parallelism must be at least 1, got 0",
        ));
    }
    Ok(())
}

fn parse_scheduler_error_mode(
    storage_options: Option<&HashMap<String, String>>,
) -> LanceResult<SchedulerErrorMode> {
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
impl std::hash::Hash for StorageParams {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.block_size.hash(state);
        self.io_parallelism.hash(state);
        self.s3_credentials_refresh_offset.hash(state);
        #[cfg(feature = "aws")]
        self.aws_credentials
            .as_ref()
            .map(allocation_ptr)
            .hash(state);
        self.backend_wrappers.len().hash(state);
        for wrapper in &self.backend_wrappers {
            allocation_ptr(wrapper).hash(state);
        }
        #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
        if let Some(wrapper) = &self.http_client_wrapper {
            allocation_ptr(wrapper).hash(state);
        }
        if let Some(accessor) = &self.storage_options_accessor {
            accessor.accessor_id().hash(state);
        }
        self.use_constant_size_upload_parts.hash(state);
        self.list_is_lexically_ordered.hash(state);
    }
}

// We implement eq for caching
impl Eq for StorageParams {}
impl PartialEq for StorageParams {
    fn eq(&self, other: &Self) -> bool {
        #[cfg(feature = "aws")]
        if self.aws_credentials.as_ref().map(allocation_ptr)
            != other.aws_credentials.as_ref().map(allocation_ptr)
        {
            return false;
        }
        #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
        if self.http_client_wrapper.as_ref().map(allocation_ptr)
            != other.http_client_wrapper.as_ref().map(allocation_ptr)
        {
            return false;
        }

        // For equality, we use pointer comparison for wrappers and HTTP client wrapper.
        // For accessor, we use accessor_id() for semantic equality.
        self.block_size == other.block_size
            && self.io_parallelism == other.io_parallelism
            && self.s3_credentials_refresh_offset == other.s3_credentials_refresh_offset
            && self.backend_wrappers.len() == other.backend_wrappers.len()
            && self
                .backend_wrappers
                .iter()
                .zip(other.backend_wrappers.iter())
                .all(|(left, right)| allocation_ptr(left) == allocation_ptr(right))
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
/// # use lance_io::storage::uri_to_url;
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
pub fn uri_to_url(uri: &str) -> LanceResult<Url> {
    match Url::parse(uri) {
        Ok(url) if url.scheme().len() == 1 && cfg!(windows) => {
            // On Windows, the drive is parsed as a scheme
            local_path_to_url(uri)
        }
        Ok(url) => Ok(url),
        Err(error)
            if uri
                .split_once("://")
                .is_some_and(|(scheme, _)| !scheme.contains('/')) =>
        {
            Err(LanceError::invalid_input(format!(
                "Invalid storage URI: {error}"
            )))
        }
        Err(_) => local_path_to_url(uri),
    }
}

fn expand_path(str_path: impl AsRef<str>) -> LanceResult<std::path::PathBuf> {
    let str_path = str_path.as_ref();
    let expanded = expand_tilde_path(str_path).unwrap_or_else(|| str_path.into());

    let mut expanded_path = path_abs::PathAbs::new(expanded)
        .map_err(|err| {
            LanceError::invalid_input(format!(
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

fn local_path_to_url(str_path: &str) -> LanceResult<Url> {
    let expanded_path = expand_path(str_path)?;

    Url::from_directory_path(expanded_path).map_err(|_| {
        LanceError::invalid_input_source(format!("Invalid table location: '{}'", str_path).into())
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

pub(crate) fn parse_hf_url(url: &Url) -> LanceResult<ParsedHfUrl> {
    let host = url.host_str().ok_or_else(|| {
        LanceError::invalid_input("Huggingface URL must contain a repository type or owner")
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
                .ok_or_else(|| LanceError::invalid_input("Huggingface URL must contain owner"))?;
            let repo = segments
                .next()
                .filter(|segment| !segment.is_empty())
                .ok_or_else(|| {
                    LanceError::invalid_input("Huggingface URL must contain repository name")
                })?;
            (canonical.to_string(), owner, repo)
        }
        // A host that is not a known repository type is the legacy owner form.
        None => {
            let repo = segments
                .next()
                .filter(|segment| !segment.is_empty())
                .ok_or_else(|| {
                    LanceError::invalid_input("Huggingface URL must contain repository name")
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
                return Err(LanceError::invalid_input(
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
fn validate_hf_url_revision(revision: &str) -> LanceResult<()> {
    if revision.is_empty() {
        return Err(LanceError::invalid_input(
            "Huggingface URL revision must not be empty; write '<repo>@<revision>/<path>' or omit '@'",
        ));
    }
    if let Some(character) = revision
        .chars()
        .find(|character| !character.is_ascii_graphic() || matches!(character, '@' | '/' | '%'))
    {
        return Err(LanceError::invalid_input(format!(
            "Invalid Huggingface URL revision {revision:?}: character {character:?} is not supported; pass the revision through the hf_revision or revision storage option instead"
        )));
    }
    Ok(())
}

pub(crate) fn validate_hf_revision_option(key: &str, revision: &str) -> LanceResult<()> {
    if revision.is_empty() || revision.chars().all(char::is_whitespace) {
        return Err(LanceError::invalid_input(format!(
            "Huggingface storage option {key} must not be empty"
        )));
    }
    if revision.chars().any(char::is_control) {
        return Err(LanceError::invalid_input(format!(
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
) -> LanceResult<HfRevisionResolution> {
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
) -> LanceResult<Option<String>> {
    match resolve_hf_revision_inner(url_revision, storage_options)? {
        HfRevisionResolution::Selected(revision) => Ok(revision),
        HfRevisionResolution::Conflict {
            key,
            option_revision,
            url_revision,
        } => Err(LanceError::invalid_input(format!(
            "Huggingface storage option {key}={option_revision:?} conflicts with revision {url_revision:?} in the URL"
        ))),
    }
}

fn hf_storage_authority(
    parsed: &ParsedHfUrl,
    storage_options: Option<&HashMap<String, String>>,
) -> LanceResult<String> {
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
pub fn is_local_storage_uri(uri: &str) -> LanceResult<bool> {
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
) -> LanceResult<(String, String, Path)> {
    storage_location_from_url(&uri_to_url(uri)?, storage_options)
}

fn storage_location_from_url(
    url: &Url,
    storage_options: Option<&HashMap<String, String>>,
) -> LanceResult<(String, String, Path)> {
    let scheme = canonical_storage_scheme(url.scheme()).to_string();
    match scheme.as_str() {
        "file" => {
            let path = Path::from_url_path(url.path()).map_err(|e| {
                LanceError::invalid_input(format!("Invalid path in URL '{}': {}", url.path(), e))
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
                LanceError::invalid_input(format!(
                    "Invalid path in Huggingface URL: {}",
                    url.path()
                ))
            })?;
            Ok((scheme, authority, path))
        }
        _ => {
            let authority = url.authority().to_ascii_lowercase();
            let path = Path::from_url_path(url.path()).map_err(|e| {
                LanceError::invalid_input(format!("Invalid path in URL '{}': {}", url.path(), e))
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
) -> LanceResult<bool> {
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
) -> LanceResult<bool> {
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
pub fn storage_prefix_match(grant_prefix: &str, target_uri: &str) -> LanceResult<Option<usize>> {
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

impl Storage {
    /// Parse from a string URI.
    ///
    /// Returns the Storage instance and the absolute path to the object.
    ///
    /// This uses the default [StorageRegistry] to find the object store. To
    /// allow for potential re-use of object store instances, it's recommended to
    /// create a shared [StorageRegistry] and pass that to [Self::from_uri_and_params].
    pub async fn from_uri(uri: &str) -> Result<(Arc<Self>, Path)> {
        let registry = Arc::new(StorageRegistry::default());

        Self::from_uri_and_params(registry, uri, &StorageParams::default()).await
    }

    /// Parse from a string URI.
    ///
    /// Returns the Storage instance and the absolute path to the object.
    pub async fn from_uri_and_params(
        registry: Arc<StorageRegistry>,
        uri: &str,
        params: &StorageParams,
    ) -> Result<(Arc<Self>, Path)> {
        Self::from_uri_and_params_impl(registry, uri, params, true, false).await
    }

    /// Parse a URI and build a fresh object store outside the registry cache.
    ///
    /// The caller must retain the returned store for as long as its
    /// provider-local state should be reused.
    #[doc(hidden)]
    pub async fn from_uri_and_params_uncached(
        registry: Arc<StorageRegistry>,
        uri: &str,
        params: &StorageParams,
    ) -> Result<(Arc<Self>, Path)> {
        Self::from_uri_and_params_impl(registry, uri, params, false, false).await
    }

    /// Parse a URI for an authorized table or base read, keeping mutable remote
    /// revisions (such as unpinned Hugging Face stores) pinned across refreshes.
    #[doc(hidden)]
    pub async fn from_uri_and_params_for_authorized_read(
        registry: Arc<StorageRegistry>,
        uri: &str,
        params: &StorageParams,
    ) -> Result<(Arc<Self>, Path)> {
        Self::from_uri_and_params_impl(registry, uri, params, true, true).await
    }

    /// Uncached variant of [`Self::from_uri_and_params_for_authorized_read`].
    #[doc(hidden)]
    pub async fn from_uri_and_params_for_authorized_read_uncached(
        registry: Arc<StorageRegistry>,
        uri: &str,
        params: &StorageParams,
    ) -> Result<(Arc<Self>, Path)> {
        Self::from_uri_and_params_impl(registry, uri, params, false, true).await
    }

    async fn from_uri_and_params_impl(
        registry: Arc<StorageRegistry>,
        uri: &str,
        params: &StorageParams,
        use_registry_cache: bool,
        authorized_read: bool,
    ) -> Result<(Arc<Self>, Path)> {
        let url = uri_to_url(uri).map_err(storage_error)?;

        let store = match (use_registry_cache, authorized_read) {
            (true, false) => registry.get_store(url.clone(), params).await,
            (false, false) => registry.new_store(url.clone(), params).await,
            (true, true) => {
                registry
                    .get_store_for_authorized_read(url.clone(), params)
                    .await
            }
            (false, true) => {
                registry
                    .new_store_for_authorized_read(url.clone(), params)
                    .await
            }
        }
        .map_err(storage_error)?;
        // We know the scheme is valid if we got a store back.
        let provider = registry.get_provider(url.scheme()).expect_ok()?;
        let path = provider.extract_path(&url).map_err(storage_error)?;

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
    pub fn extract_path_from_uri(registry: Arc<StorageRegistry>, uri: &str) -> Result<Path> {
        let url = uri_to_url(uri).map_err(storage_error)?;
        let provider = registry
            .get_provider(url.scheme())
            .ok_or_else(|| invalid_input(format!("Unknown scheme: {}", url.scheme())))?;
        provider.extract_path(&url).map_err(storage_error)
    }

    #[deprecated(note = "Use `from_uri` instead")]
    pub fn from_path(str_path: &str) -> Result<(Arc<Self>, Path)> {
        Self::from_uri_and_params(
            Arc::new(StorageRegistry::default()),
            str_path,
            &Default::default(),
        )
        .now_or_never()
        .unwrap()
    }

    /// Local object store.
    pub fn local() -> Self {
        StorageRegistry::local()
    }

    /// Create an in-memory object store directly for testing.
    pub fn memory() -> Self {
        StorageRegistry::memory()
    }

    /// Whether two [`Storage`] handles share the same underlying backend instance.
    pub fn same_backend(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Return a weak identity handle for the underlying backend instance.
    #[doc(hidden)]
    pub fn backend_identity(&self) -> BackendIdentity {
        BackendIdentity(Arc::downgrade(&self.inner))
    }

    pub(crate) fn backend(&self) -> Arc<dyn StorageBackend> {
        self.inner.clone()
    }

    #[cfg(test)]
    pub(crate) fn with_test_backend(mut self, backend: Arc<dyn StorageBackend>) -> Self {
        self.inner = backend;
        self.physical_store_id = None;
        self.builtin_physical_store = None;
        self
    }

    fn track_io(&mut self) {
        if let Some(external) = &mut self.external_blob_inner {
            external.inner = self.io_tracker.wrap("", external.inner.clone());
        }
        if let Some(directory_backend) = self.directory_backend.take() {
            self.directory_backend = Some(self.io_tracker.wrap("", directory_backend));
        }
        self.inner = self.io_tracker.wrap("", self.inner.clone());
    }

    /// Return the commit policy bound to this store, if one was selected at
    /// construction.
    ///
    /// ```
    /// # use lance_io::storage::Result;
    /// # use lance_io::storage::{CommitHandlerType, Storage};
    /// # async fn example() -> Result<()> {
    /// let (store, _) = Storage::from_uri("memory://").await?;
    /// assert_eq!(store.commit_handler_type(), Some(CommitHandlerType::ConditionalPut));
    /// # Ok(())
    /// # }
    /// ```
    pub fn commit_handler_type(&self) -> Option<CommitHandlerType> {
        self.commit_handler_type
    }

    /// Returns true if the object store pointed to a local file system.
    pub fn is_local(&self) -> bool {
        self.is_local
    }

    /// Returns true when object paths directly encode absolute local filesystem paths.
    ///
    /// Local stores rooted below the filesystem root, such as UNC-backed stores, use
    /// their inner storage backend instead of direct filesystem access.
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
        self.direct_local_io
            && matches!(self.mutation_backend, Some(MutationBackend::Local { .. }))
            && self.store_prefix == self.scheme
    }

    fn selected_mutation_backend(&self) -> Option<MutationBackend> {
        if self.has_wrapper() {
            return None;
        }
        self.mutation_backend
    }

    /// Read a small object together with the version to use for a conditional
    /// replacement. Returns `None` when the configured backend cannot supply
    /// both a coherent read and an atomic conditional put.
    ///
    /// ```
    /// # use lance_io::storage::Storage;
    /// # use lance_io::storage::Path;
    /// # async fn update(store: &Storage, path: &Path) -> lance_io::storage::Result<()> {
    /// if let Some((current, version)) = store.read_for_update(path).await? {
    ///     let value = [current.as_ref(), b"\n"].concat();
    ///     store.replace_if_current(path, value.into(), version).await?;
    /// }
    /// # Ok(()) }
    /// ```
    pub async fn read_for_update(&self, path: &Path) -> Result<Option<(Bytes, UpdateVersion)>> {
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
                    .ok_or_else(|| Error::Generic {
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
    ) -> Result<Option<(Bytes, UpdateVersion)>> {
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
            return Err(Error::Generic {
                store: "Storage",
                source: format!("missing or invalid generation for {path}").into(),
            });
        }
        Ok(Some((bytes, version)))
    }

    async fn read_update_version(
        &self,
        path: &Path,
        if_match: Option<String>,
    ) -> Result<(Bytes, UpdateVersion)> {
        let options = GetOptions {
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
            Error::NotFound { path, source } if if_match.is_some() => {
                Error::Precondition { path, source }
            }
            error => error,
        })?;
        if if_match.is_some() && if_match != meta.e_tag {
            return Err(Error::Precondition {
                path: path.to_string(),
                source: format!("ETag changed during conditional read of {path}").into(),
            });
        }
        if meta.e_tag.as_deref().is_none_or(str::is_empty) {
            return Err(Error::Generic {
                store: "Storage",
                source: format!("missing ETag for conditional update of {path}").into(),
            });
        }
        Ok((
            bytes,
            UpdateVersion {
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
        version: UpdateVersion,
    ) -> Result<WriteResult> {
        let options = PutOptions::from(PutMode::Update(version));
        #[cfg(any(feature = "gcp", feature = "azure"))]
        if matches!(
            self.selected_mutation_backend(),
            Some(MutationBackend::SinglePutGeneration { .. })
        ) {
            // Multipart completion need not implement the single PUT's precondition.
            let limit = crate::object_writer::initial_upload_size();
            if payload.content_length() > limit {
                return Err(Error::NotSupported {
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
                        Error::Precondition {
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
    /// # use lance_io::storage::Result;
    /// # use lance_io::storage::Storage;
    /// # use lance_io::storage::Path;
    /// # async fn same_directory(store: &Storage, a: &Path, b: &Path) -> Result<bool> {
    /// let a = store.canonicalize_local_path(a).await?;
    /// let b = store.canonicalize_local_path(b).await?;
    /// # Ok(a.is_some() && a == b)
    /// # }
    /// ```
    pub async fn canonicalize_local_path(&self, path: &Path) -> Result<Option<PathBuf>> {
        if let Some(local_dir_operations) = &self.local_dir_operations {
            return local_dir_operations
                .canonicalize(path)
                .await
                .map_err(local_storage_error);
        }
        if self.has_absolute_local_mapping() {
            return canonicalize_local_io_result(
                tokio::fs::canonicalize(super::local::to_local_path(path)).await,
            )
            .map_err(local_storage_error);
        }
        Ok(None)
    }

    /// Resolve a local reference even when its final components do not exist.
    /// A dangling symlink has no proven physical identity.
    #[doc(hidden)]
    pub async fn resolve_local_reference(&self, path: &Path) -> Result<Option<PathBuf>> {
        let local = if let Some(operations) = &self.local_dir_operations {
            operations
                .directory_to_filesystem(path)
                .map_err(local_storage_error)?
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
                            Err(e) => return Err(local_error(e)),
                            Ok(_) => return Ok(None),
                        }
                    }
                    Err(e) => return Err(local_error(e)),
                }
            }
            Ok(None)
        })
        .await
        .map_err(local_error)?
    }

    pub fn is_cloud(&self) -> bool {
        self.is_remote
    }

    /// Whether reads from this store use direct I/O (`file+direct://`): each
    /// read is one `O_DIRECT` read returned as a zero-copy buffer, so
    /// splitting a request into smaller reads only adds a reassembly copy.
    pub fn is_direct_io(&self) -> bool {
        self.local_io == LocalIo::DirectIo
    }

    /// Whether reads from this store may use whole-page, unchunked reads.
    pub fn supports_whole_page_reads(&self) -> bool {
        self.is_direct_io() || self.whole_page_reads
    }

    /// Whether this object store prefers the lite scheduler.
    ///
    /// The lite scheduler is designed for backends like io_uring where
    /// tasks should only be polled when the consumer polls them. Memory
    /// stores prefer it too: their reads complete when issued, so the
    /// standard scheduler's I/O loop and request limit only add overhead.
    ///
    /// ```
    /// # use lance_io::storage::Storage;
    /// assert!(Storage::memory().prefers_lite_scheduler());
    /// assert!(!Storage::local().prefers_lite_scheduler());
    /// ```
    pub fn prefers_lite_scheduler(&self) -> bool {
        (self.local_io == LocalIo::Uring && self.has_direct_local_paths())
            || self.prefers_lite_scheduler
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

    #[cfg(any(test, feature = "test-util"))]
    pub fn with_whole_page_reads_for_test(&self, whole_page_reads: bool) -> Self {
        let mut cloned = self.clone();
        cloned.whole_page_reads = whole_page_reads;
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
    /// through a registry, set [`StorageParams::io_parallelism`] instead.
    ///
    /// ```
    /// use lance_io::storage::Storage;
    /// # fn example() -> lance_io::storage::Result<()> {
    /// let store = Storage::memory().with_io_parallelism(8)?;
    /// assert_eq!(store.io_parallelism(), 8);
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_io_parallelism(self, io_parallelism: usize) -> Result<Self> {
        validate_io_parallelism(io_parallelism).map_err(storage_error)?;
        self.io_parallelism
            .configured
            .set(Some(io_parallelism))
            .map_err(|_| {
                invalid_input("io_parallelism is already fixed by configuration or first use")
            })?;
        Ok(self)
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
    /// # use lance_io::storage::{Storage, DEFAULT_LOCAL_IO_PARALLELISM};
    /// assert_eq!(Storage::local().default_io_parallelism(), DEFAULT_LOCAL_IO_PARALLELISM);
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
    /// # use lance_io::storage::Storage;
    /// # fn example(store: &Storage) {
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

    pub(crate) fn has_native_s3_lister(&self) -> bool {
        self.native_s3_lister_backend
    }

    /// Built-in physical backend kind when `inner` still comes from a built-in local or cloud provider.
    #[doc(hidden)]
    pub fn builtin_physical_store_kind(&self) -> Option<providers::BuiltinPhysicalStoreKind> {
        self.builtin_physical_store
    }

    /// Opaque identifier for the verified physical storage target, when known.
    ///
    /// Returns `None` when physical target identity or stability cannot be
    /// confirmed (for example, dynamic/custom providers, non-identity-preserving
    /// [`BackendWrapper`]s, custom HTTP connectors/headers/proxies, or custom
    /// range-reader factories).
    pub fn physical_store_id(&self) -> Option<PhysicalStoreId> {
        self.physical_store_id
    }

    /// Apply a [`BackendWrapper`] to the file, external-blob, and directory-removal views.
    pub fn apply_wrapper(&mut self, wrapper: &dyn BackendWrapper) {
        self.has_backend_wrapper = true;
        if !wrapper.preserves_physical_store_identity() {
            self.physical_store_id = None;
        }
        let external = self
            .external_blob_inner
            .as_ref()
            .map(|external| &external.inner)
            .unwrap_or(&self.inner)
            .clone();
        let directory_backend = self
            .directory_backend
            .take()
            .map(|backend| wrapper.wrap_directory_removal(&self.store_prefix, backend));
        let (inner, external) =
            wrapper.wrap_with_external_blobs(&self.store_prefix, self.inner.clone(), external);
        self.inner = inner;
        self.directory_backend = directory_backend;
        self.external_blob_inner = Some(ExternalBlobStore::new(external));
    }

    /// Derive an external-blob read view without reopening the provider.
    ///
    /// The physical store, credentials, endpoint, and connection pool are retained.
    /// Only wrapper behavior changes through [`BackendWrapper::wrap_external_blob`].
    /// Managed blobs must keep using the original store. Repeated calls reuse the
    /// same view while it is held by a reader or scheduler. The cached reference
    /// is weak so the view can retain this registry binding without a cycle.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use lance_io::storage::Storage;
    /// let store = Arc::new(Storage::memory());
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
        store.native_s3_lister_backend = false;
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

    fn reader_open_context<'a>(
        &'a self,
        path: &'a Path,
        known_size: Option<u64>,
        expected_etag: Option<&'a str>,
        io_parallelism: usize,
    ) -> ReaderOpenContext<'a> {
        ReaderOpenContext::new(
            self.scheme(),
            &self.store_prefix,
            path,
            known_size,
            expected_etag,
            self.block_size,
            io_parallelism,
            self.io_parallelism.override_value(),
            Arc::new(self.io_tracker.clone()),
        )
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
    /// # use lance_io::storage::Storage;
    /// # use lance_io::storage::Path;
    /// # async fn example(store: &Storage, path: &Path) -> lance_io::storage::Result<()> {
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
        if !limit_body
            && !self.has_backend_wrapper
            && let Some(factory) = &self.range_reader_factory
        {
            let ctx = self.reader_open_context(path, known_size, None, io_parallelism);
            if let Some(reader) = factory.open_range_reader(ctx).await? {
                return Ok(reader);
            }
        }
        if self.has_direct_local_paths() {
            match self.local_io {
                LocalIo::Direct => {
                    return LocalObjectReader::open_with_tracker(
                        path,
                        self.block_size,
                        known_size,
                        Arc::new(self.io_tracker.clone()),
                        io_parallelism,
                        None,
                    )
                    .await
                    .map_err(local_storage_error);
                }
                #[cfg(target_os = "linux")]
                LocalIo::DirectIo => {
                    return DirectObjectReader::open_with_tracker(
                        path,
                        self.block_size,
                        known_size,
                        Arc::new(self.io_tracker.clone()),
                        io_parallelism,
                    )
                    .await
                    .map_err(local_storage_error);
                }
                #[cfg(target_os = "linux")]
                LocalIo::Uring => {
                    // Check if current-thread mode enabled
                    let use_current_thread = std::env::var("LANCE_URING_CURRENT_THREAD")
                        .map(|v| str_is_truthy(&v))
                        .unwrap_or(false);

                    return if use_current_thread {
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
                    .map_err(local_storage_error);
                }
                _ => {}
            }
        }
        Ok(Box::new(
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
        ))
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
    /// # use lance_io::storage::Storage;
    /// # use lance_io::storage::Path;
    /// # async fn example(store: &Storage, path: &Path) -> lance_io::storage::Result<()> {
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
        if !self.has_backend_wrapper
            && let Some(factory) = &self.range_reader_factory
        {
            let ctx = self.reader_open_context(path, Some(size), Some(etag), io_parallelism);
            if let Some(reader) = factory.open_range_reader(ctx).await? {
                return Ok(reader);
            }
        }
        if self.has_direct_local_paths() {
            return LocalObjectReader::open_with_tracker(
                path,
                self.block_size,
                Some(size),
                Arc::new(self.io_tracker.clone()),
                io_parallelism,
                Some(etag),
            )
            .await
            .map_err(local_storage_error);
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
    /// # use lance_io::storage::Storage;
    /// # use lance_io::storage::Path;
    /// # async fn example(store: &Storage, path: &Path) -> lance_io::storage::Result<()> {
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
            .await
            .map_err(storage_error)?;
            return Ok(Box::new(reader));
        }
        let actual_size = self.size(path).await?;
        if actual_size != expected_size {
            return Err(invalid_input(format!(
                "object at '{path}' has {actual_size} bytes, checkpoint expects {expected_size}"
            )));
        }
        self.open_with_size_u64(path, actual_size).await
    }

    /// Create an [ObjectWriter] from local [std::path::Path]
    pub async fn create_local_writer(path: &std::path::Path) -> Result<ObjectWriter> {
        let storage = Self::local();
        let absolute_path = expand_path(path.to_string_lossy()).map_err(local_storage_error)?;
        let os_path = Path::from_absolute_path(absolute_path)?;
        ObjectWriter::new(&storage, &os_path)
            .await
            .map_err(local_storage_error)
    }

    /// Open an [Reader] from local [std::path::Path]
    pub async fn open_local(path: &std::path::Path) -> Result<Box<dyn Reader>> {
        let storage = Self::local();
        let absolute_path = expand_path(path.to_string_lossy()).map_err(local_storage_error)?;
        let os_path = Path::from_absolute_path(absolute_path)?;
        storage.open(&os_path).await
    }

    /// Create charged native output with a separate create-only publication right.
    #[doc(hidden)]
    pub async fn create_staged_with_resources(
        &self,
        path: &Path,
        resources: Arc<dyn crate::spill::SpillResources>,
    ) -> LanceResult<(Box<dyn Writer>, crate::object_writer::StagedLocalOutput)> {
        if !self.is_local() || self.has_wrapper() {
            return Err(LanceError::not_supported(format!(
                "resource-aware file output requires native local storage, got {} for {path}",
                self.scheme(),
            )));
        }
        let destination = if let Some(operations) = &self.local_dir_operations {
            operations.file_to_filesystem(path)?
        } else if self.has_direct_local_paths() {
            crate::local::path_to_filesystem(path)?
        } else {
            return Err(LanceError::not_supported(format!(
                "no native local mapping for {path}"
            )));
        };
        crate::object_writer::StagedLocalOutput::create(destination, self.local_fsync, resources)
            .await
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
            && !(self.local_io == LocalIo::Direct && self.has_direct_local_paths())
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
        if self.local_io == LocalIo::Direct && self.has_direct_local_paths() {
            let local_path = super::local::to_local_path(path);
            let local_path = std::path::PathBuf::from(&local_path);
            let parent = local_path
                .parent()
                .ok_or_else(|| invalid_input(format!("Missing parent directory for {path}")))?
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
                {
                    #[cfg(windows)]
                    let parent = super::local::tempfile_path(&parent)?;
                    tempfile::NamedTempFile::new_in(parent)
                }
            })
            .await
            .map_err(local_error)?
            .map_err(local_error)?;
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
        } else {
            let mut writer = ObjectWriter::new(self, path).await?;
            writer.diagnostics = diagnostics.clone();
            Ok(Box::new(writer))
        }
    }

    /// Read an object directly, preserving request and body errors separately.
    pub async fn read_object(&self, path: &Path) -> Result<GetResult> {
        self.inner.get(path).await
    }

    /// Open a validated byte range and its metadata from the same response.
    /// A failed body resumes within the configured retry budget when a
    /// supported object validator can pin the remaining bytes.
    ///
    /// ```
    /// # use lance_io::storage::Storage;
    /// # use lance_io::storage::Path;
    /// # async fn read(store: &Storage, path: &Path) -> lance_io::storage::Result<()> {
    /// let (meta, range, body) = store.read_object_stream(path, Default::default()).await?;
    /// assert_eq!(range, 0..meta.size);
    /// # drop(body);
    /// # Ok(()) }
    /// ```
    pub async fn read_object_stream(
        &self,
        path: &Path,
        options: GetOptions,
    ) -> Result<(ObjectMeta, Range<u64>, crate::traits::ByteStream)> {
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
        mut options: GetOptions,
    ) -> Result<(ObjectMeta, Range<u64>, crate::traits::ByteStream)> {
        options.extensions.insert(SnapshotGet);
        self.read_object_stream(path, options).await
    }

    /// Publish a payload without buffering it through a Lance writer.
    pub async fn put_payload(&self, path: &Path, payload: PutPayload) -> Result<WriteResult> {
        self.put_payload_opts(path, payload, Default::default())
            .await
    }

    /// Publish a payload with the caller's preconditions.
    pub async fn put_payload_opts(
        &self,
        path: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> Result<WriteResult> {
        let size = payload.content_length();
        let result = self.inner.put_opts(path, payload, options).await?;
        Ok(WriteResult {
            size,
            e_tag: result.e_tag,
        })
    }

    /// Read a half-open byte range through the configured reader.
    ///
    /// [`Self::open`] selects the local I/O implementation (normally `pread`
    /// on Unix) or a backend reader with request and download retries.
    /// Reads use the same I/O accounting as that reader. For repeated reads,
    /// open once and reuse [`Reader::get_range_u64`].
    ///
    /// ```
    /// # use lance_io::storage::{Path, Storage};
    /// # async fn example(store: &Storage, path: &Path) -> lance_io::storage::Result<()> {
    /// let header = store.read_range(path, 0..16).await?;
    /// # Ok(()) }
    /// ```
    pub async fn read_range(&self, path: &Path, range: Range<u64>) -> Result<Bytes> {
        self.open(path).await?.get_range_u64(range).await
    }

    /// Issue one backend GET for a half-open byte range and return its response.
    ///
    /// Use this when the caller handles backend-specific behavior such as a
    /// short read at EOF. Backend retries and instrumentation still apply.
    /// This skips [`Self::open`], including native local I/O, reader-level
    /// retries and reader-specific accounting.
    ///
    /// ```
    /// # use lance_io::storage::{Path, Storage};
    /// # async fn example(store: &Storage, path: &Path) -> lance_io::storage::Result<()> {
    /// let tail = store.read_range_raw(path, 64..128).await?;
    /// # Ok(()) }
    /// ```
    pub async fn read_range_raw(&self, path: &Path, range: Range<u64>) -> Result<Bytes> {
        self.inner.get_range(path, range).await
    }

    /// Read metadata without fetching the object body.
    pub async fn stat(&self, path: &Path) -> Result<ObjectMeta> {
        self.inner.head(path).await
    }

    /// Rename an object using the provider's replacement semantics.
    pub async fn rename(&self, from: &Path, to: &Path) -> Result<()> {
        self.inner.rename(from, to).await
    }

    /// Publish by rename only if the destination is absent.
    pub async fn rename_if_not_exists(&self, from: &Path, to: &Path) -> Result<()> {
        self.inner.rename_if_not_exists(from, to).await
    }

    /// Copy only if the destination is absent.
    pub async fn copy_if_not_exists(&self, from: &Path, to: &Path) -> Result<()> {
        self.inner.copy_if_not_exists(from, to).await
    }

    /// A helper function to create a file and write content to it.
    pub async fn put(&self, path: &Path, content: &[u8]) -> Result<WriteResult> {
        let mut writer = self.create(path).await?;
        let direct_local = self.local_io == LocalIo::Direct && self.has_direct_local_paths();
        writer.write_all(content).await.map_err(|source| {
            if direct_local {
                local_error(source)
            } else {
                Error::External {
                    source: Box::new(source),
                }
            }
        })?;
        Writer::shutdown(writer.as_mut())
            .await
            .map_err(if direct_local {
                local_storage_error
            } else {
                storage_error
            })
    }

    /// Atomically creates an object without replacing an existing object.
    ///
    /// Local stores publish a uniquely named staging object with a conditional
    /// rename. Other stores use their conditional create operation. Tencent COS
    /// is rejected because it can silently ignore conditional create requests.
    ///
    /// Returns [`Error::NotSupported`] without writing when the
    /// backend cannot reliably provide put-if-absent semantics.
    pub async fn put_if_absent(&self, path: &Path, content: PutPayload) -> Result<()> {
        if self.scheme == "cos" {
            return Err(Error::NotSupported {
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
        locations: BoxStream<'static, Result<Path>>,
    ) -> BoxStream<'static, Result<Path>> {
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
                            remove_local_staging_file(&location, &local_path, &io_tracker).await?;
                        }
                        None => inner.delete(&location).await.map_err(|error| {
                            // LocalFileSystem wraps remove_file's OS error in a private
                            // error type. Preserve the key before unordered buffering.
                            if let Error::Generic {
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
        let (multipart_copy_fallback, max_single_copy) = match self.max_single_copy_size {
            Some(limit) => (true, limit),
            None => (false, Self::MAX_SINGLE_COPY_BYTES),
        };
        self.copy_impl(
            from,
            to,
            multipart_copy_fallback,
            max_single_copy,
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
    /// # use lance_io::storage::Result;
    /// # use lance_io::storage::Storage;
    /// # use lance_io::storage::Path;
    /// # async fn copy(source: &Storage, destination: &Storage) -> Result<()> {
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
    /// # use lance_io::storage::Result;
    /// # use lance_io::storage::{CopyObserver, Storage};
    /// # use lance_io::storage::Path;
    /// # async fn copy(store: &Storage, observer: &dyn CopyObserver) -> Result<()> {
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
        self.max_single_copy_size.is_some()
    }

    fn uses_server_side_copy(&self, destination_store: &Self) -> bool {
        parse_env_as_bool(SERVER_SIDE_COPY_ENABLED_ENV, false)
            && self.can_server_side_copy_to(destination_store)
    }

    /// Streaming read memory and optional single-write chunk limit for bulk copy.
    /// Native provider copies have no streaming plan.
    #[doc(hidden)]
    pub fn bulk_copy_read_plan(
        &self,
        destination_store: Option<&Self>,
        source_size: u64,
        enabled: Option<bool>,
        admitted: bool,
    ) -> Option<(u64, Option<u64>)> {
        let enabled =
            enabled.unwrap_or_else(|| parse_env_as_bool(SERVER_SIDE_COPY_ENABLED_ENV, false));
        let chunk = self.max_iop_size().max(1);
        match self.bulk_copy_route(destination_store, source_size, enabled, admitted) {
            BulkCopyRoute::Native => None,
            BulkCopyRoute::SingleRangeStream => Some((source_size, None)),
            BulkCopyRoute::BufferedRanges => {
                let peak = if admitted && !self.has_direct_local_paths() {
                    // While writing the current range, the next read can hold
                    // its assembly buffer and the incoming body chunk.
                    source_size
                        .min(chunk)
                        .saturating_add(source_size.saturating_sub(chunk).min(chunk))
                        .saturating_add(source_size.min(chunk))
                } else {
                    source_size.min(chunk.saturating_mul(2))
                };
                Some((peak, Some(chunk)))
            }
        }
    }

    fn bulk_copy_route(
        &self,
        destination_store: Option<&Self>,
        source_size: u64,
        enabled: bool,
        admitted: bool,
    ) -> BulkCopyRoute {
        if let Some(destination_store) =
            destination_store.filter(|dest| enabled && self.can_server_side_copy_to(dest))
        {
            if Self::fits_native_copy(source_size, destination_store.max_single_copy_size) {
                return BulkCopyRoute::Native;
            }
            if admitted
                && source_size >= crate::object_writer::initial_upload_size() as u64
                && source_size <= self.max_iop_size().max(1)
            {
                return BulkCopyRoute::SingleRangeStream;
            }
        }
        BulkCopyRoute::BufferedRanges
    }

    fn fits_native_copy(source_size: u64, limit: Option<u64>) -> bool {
        limit.is_none_or(|limit| source_size <= limit)
    }

    /// Copy an immutable index file using the size used for memory admission.
    /// The fallback reads bounded ranges instead of consuming a provider stream.
    #[doc(hidden)]
    pub async fn copy_admitted_index_file(
        &self,
        source_path: &Path,
        destination_store: &Self,
        destination_path: &Path,
        expected_size: Option<u64>,
    ) -> Result<WriteResult> {
        self.copy_admitted_index_file_inner(
            source_path,
            destination_store,
            destination_path,
            expected_size,
            parse_env_as_bool(SERVER_SIDE_COPY_ENABLED_ENV, false),
            None,
        )
        .await
    }

    async fn copy_admitted_index_file_inner(
        &self,
        source_path: &Path,
        destination_store: &Self,
        destination_path: &Path,
        expected_size: Option<u64>,
        native_copy_enabled: bool,
        observer: Option<&dyn CopyObserver>,
    ) -> Result<WriteResult> {
        let diagnostics = CopyDiagnostics(
            observer
                .and_then(|observer| observer.operation_observer(source_path, destination_path)),
        );
        if self.has_direct_local_paths()
            && destination_store.has_direct_local_paths()
            && !destination_store.local_fsync
        {
            return self
                .copy_via_stream_inner(
                    source_path,
                    destination_store,
                    destination_path,
                    observer,
                    &diagnostics,
                    None,
                )
                .await;
        }

        let source = {
            ::tracing::debug!("requesting admitted copy source metadata");
            let head = diagnostics
                .run(
                    CopyOperation::SourceMetadata,
                    self.inner.get_opts(
                        source_path,
                        GetOptions {
                            head: true,
                            ..Default::default()
                        },
                    ),
                )
                .await?;
            AdmittedCopySource {
                route: self.bulk_copy_route(
                    Some(destination_store),
                    head.meta.size,
                    native_copy_enabled,
                    true,
                ),
                meta: head.meta,
                conditions: head.extensions.get::<ConditionalGetSupport>().copied(),
            }
        };
        let meta = &source.meta;
        if expected_size != Some(meta.size) {
            return Err(copy_error(format!(
                "admitted copy source size changed for {source_path}: expected {expected_size:?}, found {}",
                meta.size
            )));
        }
        if !matches!(source.route, BulkCopyRoute::Native) {
            return self
                .copy_via_stream_inner(
                    source_path,
                    destination_store,
                    destination_path,
                    observer,
                    &diagnostics,
                    Some(&source),
                )
                .await;
        }

        let result_size = crate::traits::checked_usize(meta.size)?;
        if let Some(observer) = observer {
            observer.observe(destination_path, meta.size, CopyEvent::Transferring(0));
        }
        diagnostics
            .run(
                CopyOperation::NativeCopy,
                destination_store.inner.copy(source_path, destination_path),
            )
            .await?;
        destination_store
            .finish_bulk_native_copy(
                source_path,
                destination_path,
                meta.size,
                result_size,
                observer,
                &diagnostics,
            )
            .await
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
                    None,
                )
                .await;
        }

        let source_size = diagnostics
            .run(CopyOperation::SourceMetadata, self.size(source_path))
            .await?;
        let result_size = usize::try_from(source_size).map_err(|source| {
            copy_error(format!(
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
                destination_store
                    .max_single_copy_size
                    .unwrap_or(Self::MAX_SINGLE_COPY_BYTES),
                observer,
                &diagnostics,
            )
            .await?;
        destination_store
            .finish_bulk_native_copy(
                source_path,
                destination_path,
                source_size,
                result_size,
                observer,
                &diagnostics,
            )
            .await
    }

    async fn finish_bulk_native_copy(
        &self,
        source_path: &Path,
        destination_path: &Path,
        source_size: u64,
        result_size: usize,
        observer: Option<&dyn CopyObserver>,
        diagnostics: &CopyDiagnostics,
    ) -> Result<WriteResult> {
        if let Some(observer) = observer {
            observer.observe(destination_path, source_size, CopyEvent::Validating);
        }
        let destination_size = diagnostics
            .run(
                CopyOperation::DestinationMetadata,
                self.size(destination_path),
            )
            .await?;
        if destination_size != source_size {
            return Err(copy_error(format!(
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
    /// # use lance_io::storage::Result;
    /// # use lance_io::storage::Storage;
    /// # use lance_io::storage::Path;
    /// # async fn copy(source: &Storage, destination: &Storage) -> Result<()> {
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
            None,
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
            Err(Error::AlreadyExists { .. } | Error::Precondition { .. }) => {
                let destination_size = self.size(destination_path).await?;
                if source_size != destination_size {
                    return Err(copy_error(format!(
                        "destination {destination_path} already exists with size \
                         {destination_size}, but source {source_path} has size {source_size}"
                    )));
                }
            }
            Err(error) => return Err(error),
        }

        Ok(WriteResult {
            size: usize::try_from(source_size).map_err(|_| {
                copy_error(format!(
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
        admitted_source: Option<&AdmittedCopySource>,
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
                    if source.kind() == ErrorKind::NotFound {
                        Error::NotFound {
                            path: source_path.to_string(),
                            source: Box::new(source),
                        }
                    } else {
                        local_error(source)
                    }
                })?
                .len();
            let source_size = usize::try_from(source_size).map_err(|source| {
                stream_copy_error(
                    "source size conversion",
                    source_path,
                    destination_path,
                    local_error(source),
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
            result.map_err(local_storage_error).map_err(|source| {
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
                return Err(copy_error(format!(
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

        let (reader, source_size) = if let Some(source) = admitted_source {
            let meta = &source.meta;
            let source_size = crate::traits::checked_usize(meta.size)?;
            if matches!(source.route, BulkCopyRoute::SingleRangeStream) {
                (StreamCopyReader::SingleRange(source), source_size)
            } else {
                let reader: Box<dyn Reader> = if self.has_direct_local_paths() {
                    self.open_admitted_range_reader(source_path, Some(meta.size))
                        .await?
                } else {
                    let reader = CloudObjectReader::new_with_size_u64(
                        self.inner.clone(),
                        source_path.clone(),
                        self.block_size,
                        Some(meta.size),
                        self.download_retry_count,
                    )?
                    .with_transport_stats(self.is_cloud())
                    .with_range_body_limit(true)
                    .with_io_parallelism(self.io_parallelism());
                    let options = source.read_options();
                    let reader = if let Some(etag) = options.if_match.as_deref() {
                        reader.with_expected_generation(etag, meta.size)
                    } else if let Some(version) = options.version.as_deref() {
                        reader.with_expected_version(version, meta.size)
                    } else {
                        reader
                    };
                    Box::new(reader)
                };
                (StreamCopyReader::Buffered(reader), source_size)
            }
        } else {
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
            (StreamCopyReader::Buffered(reader), source_size)
        };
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
        let uses_object_writer = destination_store.local_io != LocalIo::Direct
            || !destination_store.has_direct_local_paths();
        let write_chunk = async |writer: &mut dyn Writer, offset: usize, bytes: &[u8]| {
            diagnostics
                .run(CopyOperation::Write { offset }, async {
                    writer.write_all(bytes).await?;
                    // Drive multipart creation while reads proceed. Already
                    // submitted parts can continue in the background.
                    if uses_object_writer && offset + bytes.len() < source_size {
                        writer.flush().await?;
                    }
                    Ok::<_, std::io::Error>(())
                })
                .await
                .map_err(|source| {
                    stream_copy_error(
                        "destination write",
                        source_path,
                        destination_path,
                        if uses_object_writer {
                            Error::External {
                                source: Box::new(source),
                            }
                        } else {
                            local_error(source)
                        },
                    )
                })?;
            report(
                source_size,
                CopyEvent::Transferring((offset + bytes.len()) as u64),
            );
            Ok::<_, Error>(())
        };
        let mut bytes_transferred = 0usize;
        if let StreamCopyReader::SingleRange(source) = reader {
            ::tracing::debug!(source_size, "streaming one admitted copy range");
            diagnostics
                .run(
                    CopyOperation::ReadRange {
                        start: 0,
                        end: source_size,
                    },
                    async {
                        let read_error = |source| {
                            stream_copy_error("source read", source_path, destination_path, source)
                        };
                        let mut body = read_exact_range_stream(
                            self.inner.clone(),
                            source_path,
                            source.read_options(),
                            source.meta.size,
                            self.download_retry_count,
                        )
                        .await
                        .map_err(read_error)?;
                        // Check EOF even after all expected bytes arrived. The stream
                        // rejects excess chunks, and is dropped before shutdown.
                        while let Some(bytes) = body.try_next().await.map_err(read_error)? {
                            write_chunk(writer.as_mut(), bytes_transferred, &bytes).await?;
                            bytes_transferred += bytes.len();
                        }
                        ::tracing::debug!(
                            body_bytes = bytes_transferred,
                            "read admitted copy range body"
                        );
                        Ok::<_, Error>(())
                    },
                )
                .await?;
        } else if let StreamCopyReader::Buffered(reader) = reader
            && source_size > 0
        {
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
                    return Err(copy_error(format!(
                        "multipart_stream_copy source range size mismatch from {source_path} to \
                         {destination_path}: range={current_range:?}, \
                         expected_bytes={expected_bytes}, actual_bytes={}",
                        current_bytes.len()
                    )));
                }
                bytes_transferred = bytes_transferred
                    .checked_add(current_bytes.len())
                    .ok_or_else(|| {
                        copy_error(format!(
                            "multipart_stream_copy byte count overflow from {source_path} to \
                             {destination_path}"
                        ))
                    })?;

                let write = write_chunk(writer.as_mut(), current_range.start, &current_bytes);
                if bytes_transferred == source_size {
                    write.await?;
                    break;
                }

                let range_end = bytes_transferred
                    .checked_add(read_chunk_size)
                    .unwrap_or(source_size)
                    .min(source_size);
                let next_range = bytes_transferred..range_end;
                let next_read = read_range(next_range.clone());
                let (write_result, next_bytes) = tokio::join!(write, next_read);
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
                    if uses_object_writer {
                        storage_error(source)
                    } else {
                        local_storage_error(source)
                    },
                )
            })?;
        if write_result.size != source_size {
            Span::current().record("validation", "failed");
            return Err(copy_error(format!(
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
            return Err(copy_error(format!(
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
            let result = super::local::copy_file(from, to).map_err(local_storage_error);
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
            if !Self::fits_native_copy(size, Some(max_single_copy)) {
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
        diagnostics
            .run(CopyOperation::NativeCopy, self.inner.copy(from, to))
            .await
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

    /// Recursively list files under `prefix`, or the entire store for `None`.
    ///
    /// Retries transient failures before the first file. After that, retries
    /// require offsets that preserve listing order. Unordered stores and OpenDAL
    /// return the error to avoid skipping unseen keys.
    /// Use [`Self::list_with_delimiter`] for one level.
    ///
    /// ```
    /// # use lance_io::storage::{Path, Storage};
    /// # fn example(store: &Storage) {
    /// let files = store.list(Some(&Path::from("data")));
    /// # }
    /// ```
    pub fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, Result<ObjectMeta>> {
        self.list_with_options(prefix, ListOptions::default())
    }

    /// Like [`Self::list`], with an exclusive start key and an inclusive modification cutoff.
    /// When safe, retries resume after the last file scanned, including files newer than the cutoff.
    ///
    /// ```
    /// # use lance_io::storage::{ListOptions, Path, Storage};
    /// # fn example(store: &Storage, cutoff: chrono::DateTime<chrono::Utc>) {
    /// let options = ListOptions::default()
    ///     .with_offset(Path::from("data/a"))
    ///     .with_unmodified_since(cutoff);
    /// let files = store.list_with_options(Some(&Path::from("data")), options);
    /// # }
    /// ```
    pub fn list_with_options(
        &self,
        prefix: Option<&Path>,
        options: ListOptions,
    ) -> BoxStream<'static, Result<ObjectMeta>> {
        let files = ListRetryStream::new(self, prefix.cloned(), options.offset, LIST_MAX_RETRIES);
        match options.unmodified_since {
            Some(cutoff) => files
                .try_filter(move |file| future::ready(file.last_modified <= cutoff))
                .boxed(),
            None => files.boxed(),
        }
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
        match self.list(Some(path)).try_next().await {
            Ok(_) | Err(Error::NotFound { .. }) => Ok(()),
            Err(error) => Err(error),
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
            return result.map_err(local_storage_error);
        }
        if self.has_absolute_local_mapping() && self.is_local() {
            // The local file system provider needs to delete both files and directories.
            // Counted as a single delete request, matching how `delete_stream`
            // counts one batched request regardless of how many paths it removes.
            let metrics = self.io_tracker.begin_io("delete");
            let result = super::local::remove_dir_all(&path);
            metrics.record(&result, 0);
            return result.map_err(local_storage_error);
        }
        // Discover directories through the wrapped listing before deleting files.
        // This also finds empty directories, which files-only listings omit.
        let directory_backend = self.directory_backend.clone();
        let mut directories = Vec::new();
        if directory_backend.is_some() {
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
        let files = self.list(Some(&path)).map_ok(|entry| entry.location);
        // Feed one continuous stream so each backend retains its batching and concurrency.
        self.inner
            .delete_stream(files.boxed())
            .try_for_each(|_| future::ready(Ok(())))
            .await?;
        if let Some(directory_backend) = directory_backend {
            // The traversal records parents before descendants; reversing it
            // ensures a hierarchical backend never sees a nonempty directory.
            for directory in directories.into_iter().rev().filter(|path| !path.is_root()) {
                match directory_backend.delete(&directory).await {
                    Ok(()) | Err(Error::NotFound { .. }) => {}
                    Err(error) => return Err(error),
                }
            }
        }
        if self.has_absolute_local_mapping() && self.scheme == "file-object-store" {
            // file-object-store tries to do everything as similarly as possible to the remote
            // object stores. But we still have to delete the directory entries afterwards.
            return super::local::remove_dir_all(&path).map_err(local_storage_error);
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
            if !std::fs::symlink_metadata(&local)
                .map_err(local_error)?
                .is_dir()
            {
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
                    return Err(local_error(error));
                }
            }
            Ok(())
        })
        .await
        .map_err(local_error)?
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
    /// # use lance_io::storage::Result;
    /// # use lance_io::storage::Storage;
    /// # async fn remove_stale_index_dirs(store: &Storage) -> Result<()> {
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
        .map_err(local_error)?
        .map_err(local_storage_error);
        metrics.record(&result, 0);
        result
    }

    /// Delete every location in the stream, up to `io_parallelism` at a time.
    ///
    /// Deleting serially costs a round trip per object — ~30/s against a cloud store,
    /// which is days for a table with millions of unreferenced files.
    ///
    /// Unlike [`Self::delete_stream`], this accepts a stream borrowing from the caller.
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
                        Err(Error::NotFound { .. }) => Ok(location),
                        Err(error) => Err(error),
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
            Err(Error::NotFound { path: _, source: _ }) => Ok(false),
            Err(e) => Err(e),
        }
    }

    /// Get file size.
    pub async fn size(&self, path: &Path) -> Result<u64> {
        Ok(self.inner.head(path).await?.size)
    }

    /// Convenience function to open a reader and read all the bytes
    pub async fn read_one_all(&self, path: &Path) -> Result<Bytes> {
        let reader = self.open(path).await?;
        reader.get_all().await
    }
}

/// Options that can be set for multiple object stores
#[derive(PartialEq, Eq, Hash, Clone, Debug, Copy)]
pub enum LanceConfigKey {
    /// Number of times to retry a download that fails
    DownloadRetryCount,
}

impl FromStr for LanceConfigKey {
    type Err = LanceError;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "download_retry_count" => Ok(Self::DownloadRetryCount),
            _ => Err(LanceError::invalid_input_source(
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
    pub fn block_size(&self) -> LanceResult<Option<usize>> {
        let Some((_, value)) = self
            .0
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case("block_size"))
        else {
            return Ok(None);
        };
        let block_size = value.trim().parse::<usize>().map_err(|err| {
            LanceError::invalid_input(format!(
                "storage option block_size must be a number of bytes, got `{value}`: {err}"
            ))
        })?;
        Ok(Some(block_size))
    }

    /// Minimum cache size at which the session's object store registry sweeps
    /// out entries whose store is no longer in use; `0` disables the sweep.
    /// See [`StorageRegistry::get_store()`].
    pub fn storage_cache_prune_threshold(&self) -> LanceResult<Option<usize>> {
        let Some((_, value)) = self
            .0
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(STORAGE_CACHE_PRUNE_THRESHOLD_OPTION))
        else {
            return Ok(None);
        };
        let threshold = value.trim().parse::<usize>().map_err(|err| {
            LanceError::invalid_input(format!(
                "storage option {STORAGE_CACHE_PRUNE_THRESHOLD_OPTION} must be a \
                 non-negative integer, got `{value}`: {err}"
            ))
        })?;
        Ok(Some(threshold))
    }

    fn local_bool(&self, option: &str) -> LanceResult<bool> {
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
            _ => Err(LanceError::invalid_input(format!(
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
    fn client_retry_config(&self) -> LanceResult<object_store::RetryConfig> {
        self.resolve_client_retry_config(|key| std::env::var(key).ok())
    }

    #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
    fn resolve_client_retry_config(
        &self,
        get_env: impl Fn(&str) -> Option<String>,
    ) -> LanceResult<object_store::RetryConfig> {
        fn resolve<T: FromStr>(
            options: &StorageOptions,
            key: &str,
            env_key: &str,
            default: T,
            get_env: &impl Fn(&str) -> Option<String>,
        ) -> LanceResult<T> {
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
                    LanceError::invalid_input(format!("Invalid value for {name}: '{value}'"))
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
            return Err(LanceError::invalid_input(
                "client_backoff_init_ms must be greater than zero",
            ));
        }
        if init_ms > max_ms {
            return Err(LanceError::invalid_input(format!(
                "client_backoff_init_ms ({init_ms}) must not exceed client_backoff_max_ms ({max_ms})"
            )));
        }
        let init_backoff = Duration::from_millis(init_ms);
        let max_backoff = Duration::from_millis(max_ms);
        // object_store samples from an exclusive range bounded by delay * base.
        if init_backoff.as_secs_f64() * base <= init_backoff.as_secs_f64()
            || !(max_backoff.as_secs_f64() * base).is_finite()
        {
            return Err(LanceError::invalid_input(format!(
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
    pub(crate) fn client_options(&self) -> LanceResult<ClientOptions> {
        let mut headers = HeaderMap::new();
        for (key, value) in &self.0 {
            if let Some(header_name) = key.strip_prefix("headers.") {
                let name = header_name
                    .parse::<http::header::HeaderName>()
                    .map_err(|e| {
                        LanceError::invalid_input(format!(
                            "invalid header name '{header_name}': {e}"
                        ))
                    })?;
                let val = HeaderValue::from_str(value).map_err(|e| {
                    LanceError::invalid_input(format!(
                        "invalid header value for '{header_name}': {e}"
                    ))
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
/// [`Storage::counter`]. A no-op without the `metrics` feature.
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
/// constructor that hands a [`Storage`] to a caller must route its `inner`
/// through here, or through nothing at all.
#[cfg(feature = "metrics")]
fn meter_store(inner: &mut Arc<dyn StorageBackend>, io_tracker: &mut IOTracker, base: &str) {
    use crate::storage::metrics::StorageBackendMetricsExt;
    io_tracker.set_metrics_base(base);
    *inner = inner.clone().metered(base.to_owned());
}

#[cfg(not(feature = "metrics"))]
fn meter_store(_inner: &mut Arc<dyn StorageBackend>, _io_tracker: &mut IOTracker, _base: &str) {}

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

#[cfg(test)]
mod tests {

    #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
    #[test]
    fn test_params_with_different_http_connectors_are_not_shared() {
        use crate::storage::test_utils::RecordingConnector;
        use crate::storage::transport::HttpClientWrapper;
        use std::hash::{BuildHasher, RandomState};

        let one: Arc<dyn HttpClientWrapper> = Arc::new(RecordingConnector::default());
        let other: Arc<dyn HttpClientWrapper> = Arc::new(RecordingConnector::default());
        let with = |connector: &Arc<dyn HttpClientWrapper>| StorageParams {
            http_client_wrapper: Some(connector.clone()),
            ..Default::default()
        };
        let hasher = RandomState::new();
        assert_eq!(with(&one), with(&one));
        assert_eq!(hasher.hash_one(with(&one)), hasher.hash_one(with(&one)));
        assert_ne!(with(&one), with(&other));
        assert_ne!(with(&one), StorageParams::default());
    }
    use super::*;
    use bytes::Bytes;
    use lance_core::utils::tempfile::{TempStdDir, TempStdFile, TempStrDir};
    use lance_derive::async_trait;
    use rstest::rstest;
    use serial_test::serial;

    #[cfg(feature = "aws")]
    #[tokio::test]
    async fn local_aws_credentials_partition_storage_params_and_stay_private() {
        use object_store::StaticCredentialProvider;
        use object_store::aws::AwsCredential;

        let provider = || {
            Arc::new(StaticCredentialProvider::new(AwsCredential {
                key_id: "catalog-id".into(),
                secret_key: "catalog-secret".into(),
                token: Some("catalog-token".into()),
            })) as AwsCredentialProvider
        };
        let params = StorageParams {
            aws_credentials: Some(provider()),
            ..Default::default()
        };
        let other = StorageParams {
            aws_credentials: Some(provider()),
            ..params.clone()
        };
        assert_ne!(params, other);
        assert!(params.storage_options().is_none());
        assert!(!format!("{params:?}").contains("catalog-"));

        // Open the native clients against a local endpoint. No request is
        // needed to test whether the registry shares the cached store.
        let accessor = Arc::new(StorageOptionsAccessor::with_static_options(HashMap::from(
            [
                ("aws_endpoint".into(), "http://127.0.0.1:1".into()),
                ("aws_allow_http".into(), "true".into()),
                ("aws_region".into(), "us-east-1".into()),
            ],
        )));
        let params = StorageParams {
            storage_options_accessor: Some(accessor.clone()),
            ..params
        };
        let other = StorageParams {
            storage_options_accessor: Some(accessor),
            ..other
        };
        let registry = Arc::new(StorageRegistry::default());
        let uri = "s3://fixture/probe";
        let (first, _) = Storage::from_uri_and_params(registry.clone(), uri, &params)
            .await
            .unwrap();
        let (same, _) = Storage::from_uri_and_params(registry.clone(), uri, &params)
            .await
            .unwrap();
        let (different, _) = Storage::from_uri_and_params(registry, uri, &other)
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&first, &same));
        assert!(!Arc::ptr_eq(&first, &different));
    }

    use crate::storage::{
        CopyOptions, Error as StorageError, GetOptions, GetResult, ListResult, MultipartUpload,
        PaginatedListOptions, PaginatedListResult, PutMultipartOptions, PutOptions, PutPayload,
        PutResult, RenameOptions, Result as StorageResult, StorageBackend, UploadPart,
        backend::object_store::from_object_store,
    };

    fn memory_backend() -> Arc<dyn StorageBackend> {
        from_object_store(Arc::new(object_store::memory::InMemory::new()))
    }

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
        let params = StorageParams {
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
        let (store, path) =
            Storage::from_uri_and_params(Arc::new(StorageRegistry::default()), uri, &params)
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
            Err(StorageError::NotSupported { .. })
        ));
        assert!(matches!(
            store
                .replace_if_current(&path, "new".into(), version.clone())
                .await,
            Err(StorageError::Precondition { .. })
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
        assert!(matches!(error, StorageError::Generic { .. }), "{error}");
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
        assert!(matches!(error, LanceError::InvalidInput { .. }), "{error}");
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
        use crate::storage::transport::{
            HttpClient, HttpClientWrapper, HttpError, HttpRequest, HttpResponse,
        };
        use http_body_util::BodyExt;

        #[derive(Clone, Debug, Default)]
        struct RetryTiming(Arc<std::sync::Mutex<Vec<tokio::time::Instant>>>);

        impl HttpClientWrapper for RetryTiming {
            fn wrap(&self, _client: Arc<dyn HttpClient>) -> LanceResult<Arc<dyn HttpClient>> {
                Ok(Arc::new(self.clone()))
            }
        }

        #[async_trait]
        impl HttpClient for RetryTiming {
            async fn execute(
                &self,
                _: HttpRequest,
            ) -> std::result::Result<HttpResponse, HttpError> {
                self.0.lock().unwrap().push(tokio::time::Instant::now());
                let body = http_body_util::Full::new(Bytes::from_static(b"retry"))
                    .map_err(|never| match never {})
                    .boxed();
                Ok(http::Response::builder().status(503).body(body).unwrap())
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
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                options,
            ))),
            http_client_wrapper: Some(connector.clone()),
            ..Default::default()
        };
        let (store, path) =
            Storage::from_uri_and_params(Arc::new(StorageRegistry::default()), uri, &params)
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
        assert!(matches!(error, LanceError::IO { .. }), "{error:?}");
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

    async fn read_from_store(store: &Storage, path: &Path) -> Result<String> {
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
        let store = Storage::local();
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
            StorageError::AlreadyExists { .. } | StorageError::Precondition { .. }
        ));
        assert_eq!(
            store.read_one_all(&path).await.unwrap(),
            b"first".as_slice()
        );
    }

    #[tokio::test]
    async fn test_put_long_local_path() {
        // Longer than MAX_PATH (260) on Windows, with each component under 255.
        let temp_dir = TempStrDir::default();
        let path = Path::from(temp_dir.as_str())
            .join("x".repeat(200).as_str())
            .join("y".repeat(100).as_str());
        let store = Storage::local();
        store.put(&path, b"long").await.unwrap();
        assert_eq!(store.read_one_all(&path).await.unwrap(), b"long".as_slice());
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
        let params = StorageParams {
            storage_options_accessor,
            ..Default::default()
        };

        assert_eq!(params.scheduler_error_mode().unwrap(), expected);
    }

    #[tokio::test]
    async fn test_invalid_scheduler_error_mode_storage_option() {
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([(
                    SCHEDULER_ERROR_MODE_STORAGE_OPTION.to_string(),
                    "invalid".to_string(),
                )]),
            ))),
            ..Default::default()
        };

        let error = Storage::from_uri_and_params(
            Arc::new(StorageRegistry::default()),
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

    #[tokio::test]
    async fn test_put_if_absent_rejects_cos() {
        let mut store = Storage::memory();
        store.scheme = "cos".to_string();
        let path = Path::from("atomic-create");

        let error = store
            .put_if_absent(&path, Bytes::from_static(b"value").into())
            .await
            .unwrap_err();

        assert!(matches!(error, StorageError::NotSupported { .. }));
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

        let params = StorageParams {
            io_parallelism,
            ..Default::default()
        };
        let registry = Arc::new(StorageRegistry::default());
        for uri in ["file:///", "memory://"] {
            let result = Storage::from_uri_and_params(registry.clone(), uri, &params).await;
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
        let (mem_store, _) = Storage::from_uri_and_params_uncached(registry, "memory://", &params)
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
    async fn storage_reports_invalid_uri_and_path() {
        let error = Storage::from_uri("s3://[invalid").await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("Invalid storage URI"));

        let error = Storage::from_uri("file:///%FF").await.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("%FF"), "{error}");
        assert!(matches!(
            LanceError::from(error),
            LanceError::InvalidInput { .. }
        ));
    }

    #[cfg(feature = "aws")]
    #[tokio::test]
    async fn storage_preserves_unsupported_provider_options() {
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([
                    ("use_opendal".to_string(), "true".to_string()),
                    ("aws_provider_scheme".to_string(), "ecs".to_string()),
                ]),
            ))),
            ..Default::default()
        };
        let error = Storage::from_uri_and_params(
            Arc::new(StorageRegistry::default()),
            "s3://bucket/file.lance",
            &params,
        )
        .await
        .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
        assert!(error.to_string().contains("provider_scheme"), "{error}");
        assert!(matches!(
            LanceError::from(error),
            LanceError::NotSupported { .. }
        ));
    }

    #[tokio::test]
    async fn test_io_parallelism_one_shot() {
        let store = Storage::memory();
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
        let store = Storage::memory();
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
        let registry = Arc::new(StorageRegistry::default());
        let params = StorageParams {
            io_parallelism: Some(2),
            ..Default::default()
        };
        let (first, _) = Storage::from_uri_and_params(registry.clone(), "memory://", &params)
            .await
            .unwrap();
        let (same, _) = Storage::from_uri_and_params(registry.clone(), "memory://", &params)
            .await
            .unwrap();
        let params = StorageParams {
            io_parallelism: Some(3),
            ..params
        };
        let (different, _) = Storage::from_uri_and_params(registry, "memory://", &params)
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
        let params = StorageParams {
            io_parallelism: Some(3),
            ..Default::default()
        };
        let (store, path) =
            Storage::from_uri_and_params(Arc::new(StorageRegistry::default()), &uri, &params)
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
            let (store, path) = Storage::from_uri(uri).await.unwrap();
            let contents = read_from_store(store.as_ref(), &path.clone().join("test_file"))
                .await
                .unwrap();
            assert_eq!(contents, "TEST_CONTENT");
        }
    }

    #[tokio::test]
    async fn test_cloud_paths() {
        // Without a region, opening an S3 URL asks AWS for the bucket's region
        // over the network (see `resolve_s3_region`). This test only parses paths.
        let s3_params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([(String::from("region"), String::from("us-east-1"))]),
            ))),
            ..StorageParams::default()
        };
        for uri in ["s3://bucket/foo.lance", "s3+ddb://bucket/foo.lance"] {
            let (store, path) = Storage::from_uri_and_params(Default::default(), uri, &s3_params)
                .await
                .unwrap();
            assert_eq!(store.scheme, "s3");
            assert_eq!(path.to_string(), "foo.lance");
        }

        let (store, path) = Storage::from_uri("gs://bucket/foo.lance").await.unwrap();
        assert_eq!(store.scheme, "gs");
        assert_eq!(path.to_string(), "foo.lance");

        let (store, path) =
            Storage::from_uri("abfss://filesystem@account.dfs.core.windows.net/foo.lance")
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
        let registry = Arc::new(StorageRegistry::default());
        let accessor = storage_options
            .clone()
            .map(|opts| Arc::new(StorageOptionsAccessor::with_static_options(opts)));
        let params = StorageParams {
            storage_options_accessor: accessor.clone(),
            ..StorageParams::default()
        };
        let (store, _) = Storage::from_uri_and_params(registry, uri, &params)
            .await
            .unwrap();
        assert_eq!(store.block_size, default_expected_block_size);

        // Ensure param is used
        let registry = Arc::new(StorageRegistry::default());
        let params = StorageParams {
            block_size: Some(1024),
            storage_options_accessor: accessor,
            ..StorageParams::default()
        };
        let (store, _) = Storage::from_uri_and_params(registry, uri, &params)
            .await
            .unwrap();
        assert_eq!(store.block_size, 1024);

        // The storage option applies when no parameter is given...
        let mut options_with_block_size = storage_options.unwrap_or_default();
        options_with_block_size.insert(String::from("block_size"), String::from("2048"));
        let accessor = Arc::new(StorageOptionsAccessor::with_static_options(
            options_with_block_size,
        ));
        let registry = Arc::new(StorageRegistry::default());
        let params = StorageParams {
            storage_options_accessor: Some(accessor.clone()),
            ..StorageParams::default()
        };
        let (store, _) = Storage::from_uri_and_params(registry, uri, &params)
            .await
            .unwrap();
        assert_eq!(store.block_size, 2048);

        // ...and the explicit parameter wins over it.
        let registry = Arc::new(StorageRegistry::default());
        let params = StorageParams {
            block_size: Some(1024),
            storage_options_accessor: Some(accessor),
            ..StorageParams::default()
        };
        let (store, _) = Storage::from_uri_and_params(registry, uri, &params)
            .await
            .unwrap();
        assert_eq!(store.block_size, 1024);
    }

    #[tokio::test]
    async fn test_block_size_option_rejects_invalid_values() {
        let registry = Arc::new(StorageRegistry::default());
        let accessor = Arc::new(StorageOptionsAccessor::with_static_options(HashMap::from(
            [(String::from("block_size"), String::from("64KiB"))],
        )));
        let params = StorageParams {
            storage_options_accessor: Some(accessor),
            ..StorageParams::default()
        };
        let error = Storage::from_uri_and_params(registry, "memory:///bucket/foo.lance", &params)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains("block_size"), "{error}");
    }

    #[rstest]
    // A region keeps S3 from looking up the bucket's region over the network.
    #[case("s3://bucket/foo.lance",
      Some(HashMap::from([(String::from("region"), String::from("us-east-1"))])))]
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
        let opened = Storage::from_uri("./bar/foo.lance").await;
        set_current_dir(&original_dir).expect("Error restoring current dir");
        let (store, path) = opened.unwrap();

        let contents = read_from_store(store.as_ref(), &path.clone().join("test_file"))
            .await
            .unwrap();
        assert_eq!(contents, "RELATIVE_URL");
    }

    #[tokio::test]
    async fn test_tilde_expansion() {
        // Resolving the path is sufficient to verify expansion and avoids writing
        // into the real user's home directory.
        let expected_path = std::env::home_dir()
            .expect("home directory should be available")
            .join("foo.lance");
        let (store, path) = Storage::from_uri("~/foo.lance").await.unwrap();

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
        let (store, base) = Storage::from_uri(path.to_str().unwrap()).await.unwrap();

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
    impl StorageBackend for BatchedDeleteStore {
        async fn put_opts(
            &self,
            _: &Path,
            _: PutPayload,
            _: PutOptions,
        ) -> StorageResult<PutResult> {
            unreachable!()
        }

        async fn put_multipart_opts(
            &self,
            _: &Path,
            _: PutMultipartOptions,
        ) -> StorageResult<Box<dyn MultipartUpload>> {
            unreachable!()
        }

        async fn get_opts(&self, _: &Path, _: GetOptions) -> StorageResult<GetResult> {
            unreachable!()
        }

        async fn get_ranges(&self, _: &Path, _: &[Range<u64>]) -> StorageResult<Vec<Bytes>> {
            unreachable!()
        }

        fn list(&self, _: Option<&Path>) -> BoxStream<'static, StorageResult<ObjectMeta>> {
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

        fn list_with_offset(
            &self,
            _: Option<&Path>,
            _: &Path,
        ) -> BoxStream<'static, StorageResult<ObjectMeta>> {
            unreachable!()
        }

        fn delete_stream(
            &self,
            locations: BoxStream<'static, StorageResult<Path>>,
        ) -> BoxStream<'static, StorageResult<Path>> {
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
                        Ok::<_, StorageError>(futures::stream::iter(chunk.into_iter().map(Ok)))
                    }
                })
                .buffered(20)
                .try_flatten()
                .boxed()
        }

        async fn list_with_delimiter(&self, _: Option<&Path>) -> StorageResult<ListResult> {
            unreachable!()
        }

        async fn list_paginated(
            &self,
            _: Option<&str>,
            _: PaginatedListOptions,
        ) -> StorageResult<PaginatedListResult> {
            unreachable!()
        }

        async fn copy_opts(&self, _: &Path, _: &Path, _: CopyOptions) -> StorageResult<()> {
            unreachable!()
        }

        async fn rename_opts(&self, _: &Path, _: &Path, _: RenameOptions) -> StorageResult<()> {
            unreachable!()
        }
    }

    #[tokio::test]
    async fn test_remove_dir_all_preserves_batch_concurrency() {
        let backend = Arc::new(BatchedDeleteStore::default());
        let mut store = Storage::memory();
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
    async fn test_delete_directory_file_storage() {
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
        let (store, base) = Storage::from_uri(url.as_ref()).await.unwrap();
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
        let (store, base) = Storage::from_uri(url.as_ref()).await.unwrap();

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
        let params = StorageParams {
            backend_wrappers: if apply_late {
                Vec::new()
            } else {
                vec![wrapper.clone() as Arc<dyn BackendWrapper>]
            },
            ..Default::default()
        };
        let (store, _) = Storage::from_uri_and_params(
            Arc::new(StorageRegistry::default()),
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
        let replacement = memory_backend();
        let wrapper = Arc::new(TestWrapper {
            called: AtomicBool::new(false),
            return_value: replacement.clone(),
        });
        let params = StorageParams {
            backend_wrappers: if apply_late {
                Vec::new()
            } else {
                vec![wrapper.clone() as Arc<dyn BackendWrapper>]
            },
            ..Default::default()
        };
        let (store, base) = Storage::from_uri_and_params(
            Arc::new(StorageRegistry::default()),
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
        assert_eq!(store.is_cloud(), scheme == "file-object-store");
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
        // A late wrapper replaces the already tracked backend, while a registry
        // wrapper is itself instrumented by the registry.
        assert_eq!(store.io_stats_snapshot().read_iops == 0, apply_late);
    }

    #[derive(Debug)]
    struct TestWrapper {
        called: AtomicBool,

        return_value: Arc<dyn StorageBackend>,
    }

    impl BackendWrapper for TestWrapper {
        fn wrap(
            &self,
            _store_prefix: &str,
            _original: Arc<dyn StorageBackend>,
        ) -> Arc<dyn StorageBackend> {
            self.called.store(true, Ordering::Relaxed);

            // return a mocked value so we can check if the final store is the one we expect
            self.return_value.clone()
        }
    }

    impl TestWrapper {
        fn called(&self) -> bool {
            self.called.load(Ordering::Relaxed)
        }
    }

    #[derive(Debug)]
    struct OrderRecordingWrapper {
        name: &'static str,
        log: Arc<std::sync::Mutex<Vec<String>>>,
    }

    impl BackendWrapper for OrderRecordingWrapper {
        fn wrap(
            &self,
            store_prefix: &str,
            original: Arc<dyn StorageBackend>,
        ) -> Arc<dyn StorageBackend> {
            self.log
                .lock()
                .unwrap()
                .push(format!("{}@{store_prefix}", self.name));
            original
        }
    }

    #[tokio::test]
    async fn test_backend_wrappers_apply_in_order() {
        let log = Arc::new(std::sync::Mutex::new(Vec::new()));
        let params = StorageParams {
            backend_wrappers: vec![
                Arc::new(OrderRecordingWrapper {
                    name: "first",
                    log: log.clone(),
                }),
                Arc::new(OrderRecordingWrapper {
                    name: "second",
                    log: log.clone(),
                }),
            ],
            ..Default::default()
        };
        Storage::from_uri_and_params(Arc::new(StorageRegistry::default()), "memory:///", &params)
            .await
            .unwrap();
        assert_eq!(*log.lock().unwrap(), vec!["first@memory", "second@memory"]);
    }

    #[rstest]
    #[case::memory("memory:///")]
    #[case::shared("shared-memory:///test-lite")]
    #[tokio::test]
    async fn test_memory_prefers_lite_scheduler(#[case] uri: &str) {
        let (store, _) = Storage::from_uri(uri).await.unwrap();
        assert!(store.prefers_lite_scheduler());
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn test_uring_prefers_lite_scheduler_only_for_direct_local_paths() {
        let registry = Arc::new(StorageRegistry::default());
        let dir = TempStdDir::default();
        let file_url = Url::from_directory_path(&dir).unwrap();
        let mut uring_url = Url::parse("file+uring:///").unwrap();
        uring_url.set_path(file_url.path());

        let (unwrapped, _) = Storage::from_uri_and_params(
            registry.clone(),
            uring_url.as_ref(),
            &StorageParams::default(),
        )
        .await
        .unwrap();
        assert!(unwrapped.has_direct_local_paths());
        assert!(unwrapped.prefers_lite_scheduler());

        let wrapper = Arc::new(IOTracker::default());
        let wrapped_params = StorageParams {
            backend_wrappers: vec![wrapper],
            ..Default::default()
        };
        let (wrapped, _) =
            Storage::from_uri_and_params(registry, uring_url.as_ref(), &wrapped_params)
                .await
                .unwrap();
        assert!(!wrapped.has_direct_local_paths());
        assert!(!wrapped.prefers_lite_scheduler());
    }

    #[tokio::test]
    async fn test_external_view_retains_the_registry_binding() {
        let registry = Arc::new(StorageRegistry::default());
        let params = StorageParams {
            backend_wrappers: vec![Arc::new(IOTracker::default())],
            ..Default::default()
        };
        let (store, path) =
            Storage::from_uri_and_params(registry.clone(), "memory://payload", &params)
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
        let (reopened, _) = Storage::from_uri_and_params(registry, "memory://payload", &params)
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
            return_value: memory_backend(),
        });
        let initial_params = StorageParams {
            backend_wrappers: vec![wrapper.clone()],
            ..StorageParams::default()
        };
        let task_params = tokio::spawn(async move {
            StorageParams {
                backend_wrappers: vec![wrapper],
                ..StorageParams::default()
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

    #[tokio::test]
    async fn test_wrapping_storage_option_is_used() {
        // Make a store for the inner store first
        let mock_inner_store = memory_backend();
        let registry = Arc::new(StorageRegistry::default());

        assert_eq!(Arc::strong_count(&mock_inner_store), 1);

        let wrapper = Arc::new(TestWrapper {
            called: AtomicBool::new(false),
            return_value: mock_inner_store.clone(),
        });

        let params = StorageParams {
            backend_wrappers: vec![wrapper.clone()],
            ..StorageParams::default()
        };

        // not called yet
        assert!(!wrapper.called());

        let _ = Storage::from_uri_and_params(registry, "memory:///", &params)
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
        let mut writer = Storage::create_local_writer(&file_path).await.unwrap();
        writer.write_all(b"LOCAL").await.unwrap();
        Writer::shutdown(&mut writer).await.unwrap();

        let reader = Storage::open_local(&file_path).await.unwrap();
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
        let store = Storage::local();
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
        let store = Storage::local();
        let mut writer = store.create(&object_path).await.unwrap();
        writer.write_all(b"LOCAL").await.unwrap();
        Writer::shutdown(writer.as_mut()).await.unwrap();

        let actual_mode = std::fs::metadata(output_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(actual_mode, expected_mode);
    }

    #[tokio::test]
    async fn local_put_reports_publish_failure() {
        let directory = TempStdDir::default();
        let target = directory.join("existing");
        std::fs::create_dir(&target).unwrap();
        let path = Path::from_absolute_path(target).unwrap();
        // The staging file can be written, but it cannot replace a directory.
        let error = Storage::local().put(&path, b"data").await.unwrap_err();
        assert!(
            matches!(error, Error::Generic { store: "local", .. }),
            "{error}"
        );
    }

    #[tokio::test]
    async fn test_read_one() {
        let file_path = TempStdFile::default();
        let mut writer = Storage::create_local_writer(&file_path).await.unwrap();
        writer.write_all(b"LOCAL").await.unwrap();
        Writer::shutdown(&mut writer).await.unwrap();

        let file_path_os = Path::from_filesystem_path(&file_path).unwrap();
        let obj_store = Storage::local();
        let buf = obj_store.read_one_all(&file_path_os).await.unwrap();
        assert_eq!(buf.as_ref(), b"LOCAL");

        let before = obj_store.io_stats_snapshot();
        let buf = obj_store.read_range(&file_path_os, 1..4).await.unwrap();
        assert_eq!(buf.as_ref(), b"OCA");
        let after = obj_store.io_stats_snapshot();
        assert_eq!(after.read_iops - before.read_iops, 1);
        assert_eq!(after.read_bytes - before.read_bytes, 3);

        // A backend range can be clipped at EOF, e.g. for a stale manifest size.
        let tail = obj_store.read_range_raw(&file_path_os, 3..8).await.unwrap();
        assert_eq!(tail.as_ref(), b"AL");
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
            let (store, base) = Storage::from_uri(uri).await.unwrap();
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

        // Create Storage for local filesystem
        let (store, base_path) = Storage::from_uri(source_dir.to_str().unwrap())
            .await
            .unwrap();

        // Create paths relative to the Storage base
        let from_path = base_path.clone().join(source_file_name);

        // Use Path::parse for the destination
        let dest_file = dest_dir.join("copied_file.txt");
        let dest_str = dest_file.to_str().unwrap();
        let to_path = Path::parse(dest_str).unwrap();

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

        let (source_store, base_path) = Storage::from_uri(source_dir.to_str().unwrap())
            .await
            .unwrap();
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([("local_fsync".to_owned(), local_fsync.to_string())]),
            ))),
            ..Default::default()
        };
        let (destination_store, _) = Storage::from_uri_and_params(
            Arc::new(StorageRegistry::default()),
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
    /// prove that `Storage::copy` fell back to a streaming multipart copy
    /// for an oversized source rather than issuing a single `CopyObject`.
    #[derive(Debug)]
    struct CopyFailingStore {
        inner: Arc<dyn StorageBackend>,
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
        fail_single_put_during_completion: bool,
        part_count: AtomicUsize,
        abort_count: AtomicUsize,
        aborted: tokio::sync::Notify,
        native_copy_count: AtomicUsize,
        pump_body: Option<PumpBody>,
        pump_gets: AtomicUsize,
        delete_stream_count: AtomicUsize,
        delete_in_flight: AtomicUsize,
        /// High-water mark of concurrent deletions; 1 means serial.
        delete_max_in_flight: AtomicUsize,
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum PumpBody {
        Valid,
        Short,
        Oversized,
        WrongRange,
        ChangedSize,
        Resume,
        ChangedEtag,
        ChangedVersion,
        UnsupportedCondition,
        UnsupportedInterrupted,
        UnsupportedOnResume,
        Pending,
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
                    Err(StorageError::Generic {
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

        async fn complete(&mut self) -> StorageResult<PutResult> {
            if let Some((paused, resume)) = &self.observations.pause_completion {
                paused.notify_one();
                resume.notified().await;
            }
            self.inner.complete().await
        }

        async fn abort(&mut self) -> StorageResult<()> {
            self.observations.abort_count.fetch_add(1, Ordering::SeqCst);
            let result = self.inner.abort().await;
            self.observations.aborted.notify_one();
            result
        }
    }

    #[derive(Debug)]
    struct ObservedMultipartStore {
        inner: Arc<dyn StorageBackend>,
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
    impl StorageBackend for ObservedMultipartStore {
        async fn put_opts(
            &self,
            location: &Path,
            bytes: PutPayload,
            opts: PutOptions,
        ) -> StorageResult<PutResult> {
            if self.observations.fail_single_put_during_completion {
                let (completing, _) = self.observations.pause_completion.as_ref().unwrap();
                completing.notified().await;
                return Err(StorageError::Generic {
                    store: "ObservedMultipartStore",
                    source: "injected sibling destination PUT failure".into(),
                });
            }
            self.inner.put_opts(location, bytes, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> StorageResult<Box<dyn MultipartUpload>> {
            // Model an asynchronous create even though the backing store is in memory.
            tokio::task::yield_now().await;
            let inner = self.inner.put_multipart_opts(location, opts).await?;
            Ok(Box::new(ObservedMultipartUpload {
                inner,
                observations: self.observations.clone(),
                fail_parts: self.fail_parts,
            }))
        }

        async fn get_opts(&self, location: &Path, options: GetOptions) -> StorageResult<GetResult> {
            if let Some(body) = self.observations.pump_body
                && location.filename() == Some("source.bin")
            {
                return self.pump_get(location, options, body).await;
            }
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

        async fn get_ranges(
            &self,
            location: &Path,
            ranges: &[Range<u64>],
        ) -> StorageResult<Vec<Bytes>> {
            self.inner.get_ranges(location, ranges).await
        }

        fn delete_stream(
            &self,
            locations: BoxStream<'static, StorageResult<Path>>,
        ) -> BoxStream<'static, StorageResult<Path>> {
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

        async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StorageResult<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn list_paginated(
            &self,
            prefix: Option<&str>,
            options: PaginatedListOptions,
        ) -> StorageResult<PaginatedListResult> {
            self.inner.list_paginated(prefix, options).await
        }

        async fn copy_opts(&self, from: &Path, to: &Path, opts: CopyOptions) -> StorageResult<()> {
            self.observations
                .native_copy_count
                .fetch_add(1, Ordering::SeqCst);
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

    impl ObservedMultipartStore {
        async fn pump_get(
            &self,
            location: &Path,
            mut options: GetOptions,
            body: PumpBody,
        ) -> StorageResult<GetResult> {
            let is_head = options.head;
            let if_match = options.if_match.take();
            let version = options.version.take();
            let range = options.range.clone();
            let mut result = self.inner.get_opts(location, options).await?;
            let versioned = body == PumpBody::ChangedVersion;
            let unsupported = matches!(
                body,
                PumpBody::UnsupportedCondition | PumpBody::UnsupportedInterrupted
            );
            result.meta.e_tag = (!versioned).then(|| "\"source\"".into());
            result.meta.version = versioned.then(|| "v1".into());
            if unsupported {
                result.extensions.insert(ConditionalGetSupport {
                    has_if_match: false,
                    has_version: false,
                });
            }
            if is_head {
                return Ok(result);
            }
            if unsupported {
                assert!(if_match.is_none() && version.is_none());
            } else if versioned {
                assert_eq!(version.as_deref(), Some("v1"));
            } else {
                assert_eq!(if_match.as_deref(), Some("\"source\""));
            }

            let part_size = crate::object_writer::initial_upload_size();
            if self.observations.pump_gets.fetch_add(1, Ordering::SeqCst) > 0 {
                assert_eq!(range, Some(part_size as u64..result.meta.size));
                match body {
                    PumpBody::ChangedEtag => result.meta.e_tag = Some("\"changed\"".into()),
                    PumpBody::ChangedVersion => result.meta.version = Some("v2".into()),
                    PumpBody::UnsupportedOnResume => {
                        result.extensions.insert(ConditionalGetSupport {
                            has_if_match: false,
                            has_version: false,
                        });
                    }
                    _ => {}
                }
                return Ok(result);
            }
            assert_eq!(range, Some(0..result.meta.size));
            if body == PumpBody::WrongRange {
                result.range.start += 1;
            }
            if body == PumpBody::ChangedSize {
                result.meta.size += 1;
            }
            let tail = result.meta.size as usize - part_size;
            let first = futures::stream::iter([Ok(Bytes::from(vec![42; part_size]))]);
            let rest = match body {
                PumpBody::Short => futures::stream::empty().boxed(),
                PumpBody::Oversized => {
                    // Report excess after the expected bytes have arrived.
                    futures::stream::iter([
                        Ok(Bytes::from(vec![42; tail])),
                        Ok(Bytes::from_static(b"x")),
                    ])
                    .boxed()
                }
                PumpBody::Resume
                | PumpBody::ChangedEtag
                | PumpBody::ChangedVersion
                | PumpBody::UnsupportedInterrupted
                | PumpBody::UnsupportedOnResume => {
                    futures::stream::iter([Err(StorageError::Generic {
                        store: "ObservedMultipartStore",
                        source: "injected interrupted response".into(),
                    })])
                    .boxed()
                }
                PumpBody::Pending => futures::stream::pending().boxed(),
                _ => futures::stream::iter([Ok(Bytes::from(vec![42; tail]))]).boxed(),
            };
            result.payload = crate::storage::GetResultPayload::Stream(first.chain(rest).boxed());
            Ok(result)
        }
    }

    #[async_trait]
    impl StorageBackend for CopyFailingStore {
        async fn put_opts(
            &self,
            location: &Path,
            bytes: PutPayload,
            opts: PutOptions,
        ) -> StorageResult<PutResult> {
            self.inner.put_opts(location, bytes, opts).await
        }
        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> StorageResult<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }
        async fn get_opts(&self, location: &Path, options: GetOptions) -> StorageResult<GetResult> {
            self.inner.get_opts(location, options).await
        }
        async fn get_ranges(
            &self,
            location: &Path,
            ranges: &[Range<u64>],
        ) -> StorageResult<Vec<Bytes>> {
            self.inner.get_ranges(location, ranges).await
        }
        fn delete_stream(
            &self,
            locations: BoxStream<'static, StorageResult<Path>>,
        ) -> BoxStream<'static, StorageResult<Path>> {
            self.inner.delete_stream(locations)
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
        async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StorageResult<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }
        async fn list_paginated(
            &self,
            prefix: Option<&str>,
            options: PaginatedListOptions,
        ) -> StorageResult<PaginatedListResult> {
            self.inner.list_paginated(prefix, options).await
        }
        async fn copy_opts(
            &self,
            _from: &Path,
            _to: &Path,
            _opts: CopyOptions,
        ) -> StorageResult<()> {
            Err(StorageError::Generic {
                store: "CopyFailingStore",
                source: "single-shot copy disabled in test".into(),
            })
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

    #[tokio::test]
    async fn test_copy_streams_objects_larger_than_threshold() {
        // memory:// is non-local but isn't an S3/GCS scheme, so copy() wouldn't
        // enable the fallback on its own. Drive copy_impl directly with
        // multipart_copy_fallback = true to exercise the streaming path. The
        // inner store rejects any single-shot copy, so a successful copy can only
        // have gone through the streaming branch.
        let mut store = Storage::memory();
        store.inner = Arc::new(CopyFailingStore {
            inner: memory_backend(),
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
        let mut store = Storage::memory();
        store.inner = Arc::new(CopyFailingStore {
            inner: memory_backend(),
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
            contents.as_slice()
        );
    }

    #[tokio::test]
    async fn test_copy_if_not_exists_accepts_equal_size_local_retry() {
        let directory = TempStdDir::default();
        let (store, base_path) = Storage::from_uri(directory.to_str().unwrap())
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
        let mut store = Storage::memory();
        store.inner = Arc::new(ObservedMultipartStore {
            inner: memory_backend(),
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
        let store = Storage::memory();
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
        let store = Storage::memory();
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
        let mut store = Storage::memory();
        store.inner = Arc::new(ObservedMultipartStore {
            inner: memory_backend(),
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
        let store = Storage::memory();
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
        let mut store = Storage::memory();
        store.inner = Arc::new(ObservedMultipartStore {
            inner: memory_backend(),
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
        let mut store = Storage::memory();
        store.scheme = "test-cloud".to_string();
        store.is_remote = true;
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
        let mut source_store = Storage::memory();
        source_store.scheme = "test-cloud".to_string();
        source_store.is_remote = true;
        source_store.inner = Arc::new(ObservedMultipartStore {
            inner: memory_backend(),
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
    async fn test_admitted_index_copy_uses_backend_limit_and_rechecks_size() {
        let observations = Arc::new(MultipartObservations::default());
        let mut store = Storage::memory();
        store.scheme = "test-cloud".to_string();
        store.is_remote = true;
        store.max_single_copy_size = Some(32 << 20);
        store.max_iop_size = 4 << 20;
        store.inner = Arc::new(ObservedMultipartStore {
            inner: memory_backend(),
            observations: observations.clone(),
            fail_parts: false,
            destination_size_adjustment: 0,
        });
        let source = Path::from("admitted-source.bin");
        let destination = Path::from("admitted-destination.bin");
        let contents = vec![0x5a; (32 << 20) + 1];
        store
            .put(&source, &contents[..contents.len() - 1])
            .await
            .unwrap();
        let events = CopyEvents::default();
        store
            .copy_admitted_index_file_inner(
                &source,
                &store,
                &destination,
                Some((32 << 20) as u64),
                true,
                Some(&events),
            )
            .await
            .unwrap();
        assert_eq!(observations.native_copy_count.load(Ordering::SeqCst), 1);
        assert_eq!(
            events.0.lock().unwrap().last().unwrap().2,
            CopyEvent::Complete
        );

        store.put(&source, &contents).await.unwrap();
        let rejected = Path::from("admitted-size-changed.bin");
        let events = CopyEvents::default();
        let err = store
            .copy_admitted_index_file_inner(
                &source,
                &store,
                &rejected,
                Some((32 << 20) as u64),
                true,
                Some(&events),
            )
            .await
            .unwrap_err();
        assert!(err.to_string().contains("source size changed"));
        assert!(events.0.lock().unwrap().is_empty());
        assert!(!store.exists(&rejected).await.unwrap());
        assert_eq!(observations.native_copy_count.load(Ordering::SeqCst), 1);

        let events = CopyEvents::default();
        store
            .copy_admitted_index_file_inner(
                &source,
                &store,
                &destination,
                Some(contents.len() as u64),
                true,
                Some(&events),
            )
            .await
            .unwrap();
        assert_eq!(observations.native_copy_count.load(Ordering::SeqCst), 1);
        assert_eq!(
            events.0.lock().unwrap().last().unwrap().2,
            CopyEvent::Complete
        );
        assert_eq!(
            store.read_one_all(&destination).await.unwrap().as_ref(),
            contents.as_slice()
        );
    }

    #[rstest]
    #[case::valid(PumpBody::Valid, false, 0, None, 1)]
    #[case::short(PumpBody::Short, false, 0, Some("ended before"), 1)]
    #[case::oversized(PumpBody::Oversized, false, 0, Some("exceeds remaining range"), 1)]
    #[case::range(
        PumpBody::WrongRange,
        false,
        0,
        Some("admitted size, range or generation"),
        1
    )]
    #[case::size(
        PumpBody::ChangedSize,
        false,
        0,
        Some("admitted size, range or generation"),
        1
    )]
    #[case::resume(PumpBody::Resume, false, 0, None, 2)]
    #[case::etag(
        PumpBody::ChangedEtag,
        false,
        0,
        Some("admitted size, range or generation"),
        2
    )]
    #[case::version(
        PumpBody::ChangedVersion,
        false,
        0,
        Some("admitted size, range or generation"),
        2
    )]
    #[case::unsupported_condition(PumpBody::UnsupportedCondition, false, 0, None, 1)]
    #[case::unsupported_interrupted(
        PumpBody::UnsupportedInterrupted,
        false,
        0,
        Some("injected interrupted response"),
        1
    )]
    #[case::unsupported_resume(
        PumpBody::UnsupportedOnResume,
        false,
        0,
        Some("admitted size, range or generation"),
        2
    )]
    #[case::write_failure(PumpBody::Valid, true, 0, Some("injected multipart part failure"), 1)]
    #[case::destination_size(PumpBody::Valid, false, 1, Some("destination size mismatch"), 1)]
    #[tokio::test]
    async fn test_admitted_single_range_copy(
        #[case] body: PumpBody,
        #[case] fail_parts: bool,
        #[case] destination_size_adjustment: u64,
        #[case] error_message: Option<&str>,
        #[case] expected_gets: usize,
    ) {
        let observations = Arc::new(MultipartObservations {
            pump_body: Some(body),
            ..Default::default()
        });
        let part = crate::object_writer::initial_upload_size();
        let size = part + 64;
        let source = Path::from("source.bin");
        let destination = Path::from("destination.bin");
        let contents = Bytes::from(vec![42; size]);
        let inner = memory_backend();
        inner
            .put_opts(&source, contents.clone().into(), PutOptions::default())
            .await
            .unwrap();

        let mut store = Storage::memory();
        store.scheme = "test-cloud".into();
        store.is_remote = true;
        store.max_single_copy_size = Some(size as u64 - 1);
        store.max_iop_size = size as u64;
        store.download_retry_count =
            usize::from(expected_gets > 1 || body == PumpBody::UnsupportedInterrupted);
        store.inner = Arc::new(ObservedMultipartStore {
            inner,
            observations: observations.clone(),
            fail_parts,
            destination_size_adjustment,
        });
        let plan = |store: &Storage, size, enabled, admitted| {
            store.bulk_copy_read_plan(Some(store), size, Some(enabled), admitted)
        };
        assert_eq!(plan(&store, size as u64 - 1, true, true), None);
        assert_eq!(
            plan(&store, size as u64, true, true),
            Some((size as u64, None))
        );
        assert!(
            plan(&store, size as u64 + 1, true, true)
                .unwrap()
                .1
                .is_some()
        );
        assert!(plan(&store, size as u64, false, true).unwrap().1.is_some());
        assert!(plan(&store, size as u64, true, false).unwrap().1.is_some());
        let mut small_copy_store = store.clone();
        small_copy_store.max_single_copy_size = Some(part as u64 - 2);
        assert_eq!(
            plan(&small_copy_store, part as u64 - 1, true, true),
            Some((2 * (part as u64 - 1), Some(size as u64)))
        );
        let mut other_client = store.clone();
        other_client.inner = memory_backend();
        assert!(
            store
                .bulk_copy_read_plan(Some(&other_client), size as u64, Some(true), true)
                .unwrap()
                .1
                .is_some()
        );

        let events = CopyEvents::default();
        let result = store
            .copy_admitted_index_file_inner(
                &source,
                &store,
                &destination,
                Some(size as u64),
                true,
                Some(&events),
            )
            .await;
        assert_eq!(observations.pump_gets.load(Ordering::SeqCst), expected_gets);
        if let Some(message) = error_message {
            let error = result.unwrap_err();
            assert!(error.to_string().contains(message), "{error}");
            assert!(
                !events
                    .0
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|event| event.2 == CopyEvent::Complete)
            );
            if destination_size_adjustment == 0 {
                assert!(!store.exists(&destination).await.unwrap());
                if observations.part_count.load(Ordering::SeqCst) > 0 {
                    tokio::time::timeout(Duration::from_secs(5), observations.aborted.notified())
                        .await
                        .unwrap();
                    assert_eq!(observations.abort_count.load(Ordering::SeqCst), 1);
                }
            }
            if matches!(body, PumpBody::WrongRange | PumpBody::ChangedSize) {
                assert_eq!(observations.part_count.load(Ordering::SeqCst), 0);
                assert_eq!(observations.abort_count.load(Ordering::SeqCst), 0);
            }
        } else {
            assert_eq!(result.unwrap().size, size);
            assert_eq!(
                events.0.lock().unwrap().last().unwrap().2,
                CopyEvent::Complete
            );
            assert_eq!(
                store.read_one_all(&destination).await.unwrap().as_ref(),
                contents.as_ref()
            );
        }
    }

    #[tokio::test]
    async fn test_admitted_single_range_cancellation_aborts_in_progress_upload() {
        let observations = Arc::new(MultipartObservations {
            pump_body: Some(PumpBody::Pending),
            pause_first_part: Some(Default::default()),
            ..Default::default()
        });
        let size = crate::object_writer::initial_upload_size() + 64;
        let source = Path::from("source.bin");
        let destination = Path::from("destination.bin");
        let inner = memory_backend();
        inner
            .put_opts(&source, vec![42; size].into(), PutOptions::default())
            .await
            .unwrap();

        let mut store = Storage::memory();
        store.scheme = "test-cloud".into();
        store.is_remote = true;
        store.max_single_copy_size = Some(size as u64 - 1);
        store.max_iop_size = size as u64;
        store.inner = Arc::new(ObservedMultipartStore {
            inner,
            observations: observations.clone(),
            fail_parts: false,
            destination_size_adjustment: 0,
        });
        let (diagnostics, _) = CopyDiagnostics::recording();
        let events = CopyEvents(Default::default(), diagnostics.0);
        {
            let copy = store.copy_admitted_index_file_inner(
                &source,
                &store,
                &destination,
                Some(size as u64),
                true,
                Some(&events),
            );
            tokio::pin!(copy);
            let (part_started, _) = observations.pause_first_part.as_ref().unwrap();
            tokio::select! {
                result = &mut copy => panic!("copy finished before cancellation: {result:?}"),
                started = tokio::time::timeout(Duration::from_secs(5), part_started.notified()) => started.unwrap(),
            }
        }
        tokio::time::timeout(Duration::from_secs(5), observations.aborted.notified())
            .await
            .unwrap();
        assert_eq!(observations.abort_count.load(Ordering::SeqCst), 1);
        assert!(!store.exists(&destination).await.unwrap());
        assert!(
            !events
                .0
                .lock()
                .unwrap()
                .iter()
                .any(|event| event.2 == CopyEvent::Complete)
        );
    }

    #[tokio::test]
    async fn test_admitted_parallel_copy_aborts_sibling_pending_multipart_completion() {
        let observations = Arc::new(MultipartObservations {
            pause_completion: Some(Default::default()),
            fail_single_put_during_completion: true,
            ..Default::default()
        });
        let mut store = Storage::memory();
        store.scheme = "test-cloud".into();
        store.is_remote = true;
        let size = crate::object_writer::initial_upload_size() + 64;
        store.max_single_copy_size = Some(0);
        store.max_iop_size = size as u64;

        let large_source = Path::from("large-source.bin");
        let small_source = Path::from("small-source.bin");
        let large_destination = Path::from("large-destination.bin");
        let small_destination = Path::from("small-destination.bin");
        let inner = memory_backend();
        inner
            .put_opts(&large_source, vec![42; size].into(), PutOptions::default())
            .await
            .unwrap();
        inner
            .put_opts(
                &small_source,
                Bytes::from_static(b"small").into(),
                PutOptions::default(),
            )
            .await
            .unwrap();
        store.inner = Arc::new(ObservedMultipartStore {
            inner,
            observations: observations.clone(),
            fail_parts: false,
            destination_size_adjustment: 0,
        });

        let events = CopyEvents::default();
        let copy_budget = tokio::sync::Semaphore::new(3);
        let copy = async {
            let _admitted = copy_budget.acquire_many(3).await.unwrap();
            tokio::try_join!(
                store.copy_admitted_index_file_inner(
                    &large_source,
                    &store,
                    &large_destination,
                    Some(size as u64),
                    true,
                    Some(&events),
                ),
                store.copy_admitted_index_file_inner(
                    &small_source,
                    &store,
                    &small_destination,
                    Some(5),
                    true,
                    Some(&events),
                ),
            )
        };
        let error = tokio::time::timeout(Duration::from_secs(5), copy)
            .await
            .expect("the small PUT fails after the large upload enters completion")
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("injected sibling destination PUT failure"),
            "{error}"
        );
        assert_eq!(copy_budget.available_permits(), 3);
        tokio::time::timeout(Duration::from_secs(5), observations.aborted.notified())
            .await
            .expect("dropping the sibling completing upload must abort it");
        assert_eq!(observations.abort_count.load(Ordering::SeqCst), 1);
        assert!(observations.part_count.load(Ordering::SeqCst) > 0);
        assert!(!store.exists(&large_destination).await.unwrap());
        assert!(!store.exists(&small_destination).await.unwrap());
        assert_eq!(store.size(&large_source).await.unwrap(), size as u64);
        assert_eq!(store.size(&small_source).await.unwrap(), 5);
        let events = events.0.lock().unwrap();
        assert!(
            events
                .iter()
                .any(|event| event.0 == large_destination && event.2 == CopyEvent::Completing)
        );
        assert!(!events.iter().any(|event| event.2 == CopyEvent::Complete));
    }

    #[tokio::test]
    async fn test_bulk_copy_streams_for_distinct_clients_with_same_prefix() {
        let shared_inner = memory_backend();
        let source_observations = Arc::new(MultipartObservations::default());
        let mut source_store = Storage::memory();
        source_store.scheme = "test-cloud".to_string();
        source_store.store_prefix = "test-cloud$bucket".to_string();
        source_store.inner = Arc::new(ObservedMultipartStore {
            inner: shared_inner.clone(),
            observations: source_observations.clone(),
            fail_parts: false,
            destination_size_adjustment: 0,
        });
        let destination_observations = Arc::new(MultipartObservations::default());
        let mut destination_store = Storage::memory();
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
        let mut source_store = Storage::memory();
        source_store.scheme = "test-cloud".to_string();
        source_store.is_remote = true;
        source_store.inner = Arc::new(ObservedMultipartStore {
            inner: memory_backend(),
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
        let source_store = Storage::memory();
        let observations = Arc::new(MultipartObservations::default());
        let mut destination_store = Storage::memory();
        destination_store.inner = Arc::new(ObservedMultipartStore {
            inner: memory_backend(),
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
        let (store, base_path) = Storage::from_uri(directory.to_str().unwrap())
            .await
            .unwrap();
        let source = base_path.clone().join("missing.bin");
        let destination = base_path.join("destination.bin");

        let error = store
            .copy_via_stream(&source, &store, &destination)
            .await
            .unwrap_err();

        assert!(
            matches!(&error, Error::NotFound { path, .. } if path == source.as_ref()),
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
        let mut source_store = Storage::memory();
        // End the first write exactly at the multipart boundary.
        source_store.max_iop_size = crate::object_writer::initial_upload_size() as u64;
        let observations = Arc::new(MultipartObservations {
            pause_first_part: Some(Default::default()),
            pause_completion: Some(Default::default()),
            ..Default::default()
        });
        let mut destination_store = Storage::memory();
        destination_store.inner = Arc::new(ObservedMultipartStore {
            inner: memory_backend(),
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
        assert_eq!(observations.abort_count.load(Ordering::SeqCst), 0);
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

    #[rstest]
    #[case::ordinary(false)]
    #[case::admitted(true)]
    #[tokio::test]
    async fn test_copy_via_stream_aborts_failed_upload_and_retains_source(#[case] admitted: bool) {
        let source_store = Storage::memory();
        let observations = Arc::new(MultipartObservations::default());
        let mut destination_store = Storage::memory();
        destination_store.inner = Arc::new(ObservedMultipartStore {
            inner: memory_backend(),
            observations: observations.clone(),
            fail_parts: true,
            destination_size_adjustment: 0,
        });

        let source = Path::from("source.bin");
        let destination = Path::from("destination.bin");
        let contents = vec![7; crate::object_writer::initial_upload_size() * 2];
        source_store.put(&source, &contents).await.unwrap();

        let result = if admitted {
            source_store
                .copy_admitted_index_file(
                    &source,
                    &destination_store,
                    &destination,
                    Some(contents.len() as u64),
                )
                .await
        } else {
            source_store
                .copy_via_stream(&source, &destination_store, &destination)
                .await
        };
        let error = result.unwrap_err();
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
        let source_store = Storage::memory();
        let mut destination_store = Storage::memory();
        destination_store.inner = Arc::new(ObservedMultipartStore {
            inner: memory_backend(),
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

#[cfg(test)]
mod pr1_tests {
    use std::{
        ops::Range,
        sync::{Arc, Mutex},
    };

    use bytes::Bytes;
    use futures::future::BoxFuture;
    use lance_core::deepsize::DeepSizeOf;
    use lance_derive::async_trait;

    use super::*;
    use crate::storage::Result as StorageResult;
    use crate::traits::Reader;
    use crate::utils::tracking_store::IOTracker;

    #[derive(Debug)]
    struct FakeReader {
        path: Path,
        data: Bytes,
    }

    impl DeepSizeOf for FakeReader {
        fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
            self.data.len()
        }
    }

    #[allow(deprecated)]
    impl Reader for FakeReader {
        fn path(&self) -> &Path {
            &self.path
        }
        fn block_size(&self) -> usize {
            4
        }
        fn io_parallelism(&self) -> usize {
            1
        }
        fn size(&self) -> BoxFuture<'_, StorageResult<usize>> {
            Box::pin(async move { Ok(self.data.len()) })
        }
        fn size_u64(&self) -> BoxFuture<'_, StorageResult<u64>> {
            Box::pin(async move { Ok(self.data.len() as u64) })
        }
        fn get_range(&self, range: Range<usize>) -> BoxFuture<'static, StorageResult<Bytes>> {
            let data = self.data.clone();
            Box::pin(async move { Ok(data.slice(range)) })
        }
        fn get_all(&self) -> BoxFuture<'_, StorageResult<Bytes>> {
            Box::pin(async move { Ok(self.data.clone()) })
        }
    }

    #[derive(Debug, Clone, Copy)]
    enum FactoryReply {
        Reader,
        None,
        Error,
    }

    #[derive(Debug)]
    struct FactoryCall {
        scheme: String,
        store_prefix: String,
        path: Path,
        known_size: Option<u64>,
        expected_etag: Option<String>,
        block_size: usize,
        io_parallelism: usize,
        io_parallelism_override: Option<usize>,
    }

    #[derive(Debug)]
    struct TestFactory {
        reply: FactoryReply,
        calls: Arc<Mutex<Vec<FactoryCall>>>,
    }

    impl TestFactory {
        fn new(reply: FactoryReply) -> Self {
            Self {
                reply,
                calls: Arc::default(),
            }
        }
    }

    #[async_trait]
    impl RangeReaderFactory for TestFactory {
        async fn open_range_reader(
            &self,
            ctx: ReaderOpenContext<'_>,
        ) -> StorageResult<Option<Box<dyn Reader>>> {
            self.calls.lock().unwrap().push(FactoryCall {
                scheme: ctx.scheme().to_string(),
                store_prefix: ctx.store_prefix().to_string(),
                path: ctx.path().clone(),
                known_size: ctx.known_size(),
                expected_etag: ctx.expected_etag().map(str::to_string),
                block_size: ctx.block_size(),
                io_parallelism: ctx.io_parallelism(),
                io_parallelism_override: ctx.io_parallelism_override(),
            });
            match self.reply {
                FactoryReply::Reader => Ok(Some(Box::new(FakeReader {
                    path: ctx.path().clone(),
                    data: Bytes::from_static(b"factory-reader"),
                }))),
                FactoryReply::None => Ok(None),
                FactoryReply::Error => Err(crate::storage::Error::InvalidInput {
                    source: Box::new(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "factory failed",
                    )),
                }),
            }
        }
    }

    #[derive(Debug)]
    struct NoopWrapper;

    impl BackendWrapper for NoopWrapper {
        fn wrap(
            &self,
            _store_prefix: &str,
            original: Arc<dyn StorageBackend>,
        ) -> Arc<dyn StorageBackend> {
            original
        }
    }

    #[tokio::test]
    async fn test_factory_priority_and_fallback() {
        let factory = Arc::new(TestFactory::new(FactoryReply::Reader));
        let mut store = Storage::memory();
        store.range_reader_factory = Some(factory.clone());
        store.whole_page_reads = true;
        let path = Path::from("dummy");
        let reader = store.open_range_reader(&path, Some(12)).await.unwrap();
        assert_eq!(reader.get_all().await.unwrap().as_ref(), b"factory-reader");
        {
            let calls = factory.calls.lock().unwrap();
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].path, path);
            assert_eq!(calls[0].known_size, Some(12));
            assert_eq!(calls[0].expected_etag, None);
            assert_eq!(calls[0].scheme, store.scheme());
            assert_eq!(calls[0].store_prefix, store.store_prefix);
            assert_eq!(calls[0].block_size, store.block_size());
            assert_eq!(calls[0].io_parallelism, store.io_parallelism());
            assert_eq!(calls[0].io_parallelism_override, None);
        }

        // A factory returning Ok(None) falls back to the normal branch.
        let factory = Arc::new(TestFactory::new(FactoryReply::None));
        let mut store = Storage::memory();
        store.range_reader_factory = Some(factory.clone());
        store.put(&path, b"backend-data").await.unwrap();
        let reader = store.open_range_reader(&path, None).await.unwrap();
        assert_eq!(reader.get_all().await.unwrap().as_ref(), b"backend-data");
        assert_eq!(factory.calls.lock().unwrap().len(), 1);

        // Factory errors propagate.
        let factory = Arc::new(TestFactory::new(FactoryReply::Error));
        let mut store = Storage::memory();
        store.range_reader_factory = Some(factory.clone());
        let err = store.open_range_reader(&path, None).await.unwrap_err();
        assert!(err.to_string().contains("factory failed"));
        let err = store
            .open_with_expected_generation(&path, 4, "etag")
            .await
            .unwrap_err();
        assert!(err.to_string().contains("factory failed"));
    }

    #[tokio::test]
    async fn test_factory_takes_priority_over_direct_local_paths() {
        let factory = Arc::new(TestFactory::new(FactoryReply::Reader));
        let mut store = Storage::local();
        store.range_reader_factory = Some(factory.clone());
        assert!(store.has_direct_local_paths());
        let path = Path::from("some/local/file");
        let reader = store.open_range_reader(&path, None).await.unwrap();
        assert_eq!(reader.get_all().await.unwrap().as_ref(), b"factory-reader");
        assert_eq!(factory.calls.lock().unwrap().len(), 1);

        let factory = Arc::new(TestFactory::new(FactoryReply::None));
        let mut store = Storage::local();
        store.range_reader_factory = Some(factory.clone());
        // Fallback reaches LocalObjectReader; no physical file exists, so opening must fail.
        let err = store.open_range_reader(&path, None).await.unwrap_err();
        assert!(err.to_string().contains("some/local/file"));
        assert_eq!(factory.calls.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn test_open_with_size_u64_small_uses_small_reader_and_large_uses_factory() {
        let factory = Arc::new(TestFactory::new(FactoryReply::Reader));
        let mut store = Storage::memory();
        store.block_size = 4;
        store.range_reader_factory = Some(factory.clone());
        let small = Path::from("small");
        store.put(&small, b"tiny").await.unwrap();
        let reader = store.open_with_size_u64(&small, 4).await.unwrap();
        assert_eq!(reader.get_all().await.unwrap().as_ref(), b"tiny");
        assert!(factory.calls.lock().unwrap().is_empty());

        let large = Path::from("large");
        let reader = store.open_with_size_u64(&large, 8).await.unwrap();
        assert_eq!(reader.get_all().await.unwrap().as_ref(), b"factory-reader");
        assert_eq!(factory.calls.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn test_open_with_expected_size_small_and_large() {
        let factory = Arc::new(TestFactory::new(FactoryReply::Reader));
        let mut store = Storage::memory();
        store.block_size = 4;
        store.range_reader_factory = Some(factory.clone());
        let small = Path::from("expected-small");
        store.put(&small, b"tiny").await.unwrap();
        let reader = store.open_with_expected_size(&small, 4).await.unwrap();
        assert_eq!(reader.get_all().await.unwrap().as_ref(), b"tiny");
        assert!(factory.calls.lock().unwrap().is_empty());

        let large = Path::from("expected-large");
        store.put(&large, b"01234567").await.unwrap();
        let reader = store.open_with_expected_size(&large, 8).await.unwrap();
        assert_eq!(reader.get_all().await.unwrap().as_ref(), b"factory-reader");
        assert_eq!(factory.calls.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn test_open_with_expected_generation_ctx_and_fallback() {
        let factory = Arc::new(TestFactory::new(FactoryReply::Reader));
        let mut store = Storage::memory();
        store.range_reader_factory = Some(factory.clone());
        let path = Path::from("gen");
        let reader = store
            .open_with_expected_generation(&path, 8, "etag-1")
            .await
            .unwrap();
        assert_eq!(reader.get_all().await.unwrap().as_ref(), b"factory-reader");
        {
            let calls = factory.calls.lock().unwrap();
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].known_size, Some(8));
            assert_eq!(calls[0].expected_etag.as_deref(), Some("etag-1"));
        }

        // Ok(None) falls back to the original branch.
        let factory = Arc::new(TestFactory::new(FactoryReply::None));
        let mut store = Storage::memory();
        store.range_reader_factory = Some(factory.clone());
        store.put(&path, b"backend-gen").await.unwrap();
        let meta = store.stat(&path).await.unwrap();
        let etag = meta.e_tag.expect("memory backend etag");
        let reader = store
            .open_with_expected_generation(&path, 11, &etag)
            .await
            .unwrap();
        assert_eq!(reader.get_all().await.unwrap().as_ref(), b"backend-gen");
        assert_eq!(factory.calls.lock().unwrap().len(), 1);
    }

    #[derive(Debug)]
    struct FactoryProvider {
        factory: Arc<dyn RangeReaderFactory>,
    }

    #[async_trait]
    impl StorageProvider for FactoryProvider {
        async fn new_backend(
            &self,
            base_path: Url,
            _params: &StorageParams,
        ) -> lance_core::Result<BackendConfig> {
            let mut config = BackendConfig::new(
                backend::object_store::from_object_store(Arc::new(
                    object_store::memory::InMemory::new(),
                )),
                base_path.scheme(),
            );
            config.store_prefix = Some(format!("{}${}", base_path.scheme(), base_path.authority()));
            config.range_reader_factory = Some(self.factory.clone());
            Ok(config)
        }
    }

    #[tokio::test]
    async fn test_wrapper_gate_and_external_blob_view() {
        // Registry wrapper path: apply_wrapper must disable the factory.
        let factory = Arc::new(TestFactory::new(FactoryReply::Reader));
        let provider = Arc::new(FactoryProvider {
            factory: factory.clone(),
        });
        let registry = Arc::new(StorageRegistry::default());
        registry.insert("factorytest", provider);
        let params = StorageParams {
            backend_wrappers: vec![Arc::new(NoopWrapper)],
            ..StorageParams::default()
        };
        let (store, path) =
            Storage::from_uri_and_params(registry.clone(), "factorytest:///", &params)
                .await
                .unwrap();
        store.put(&path, b"wrapped-data").await.unwrap();
        let reader = store.open_range_reader(&path, None).await.unwrap();
        assert_eq!(reader.get_all().await.unwrap().as_ref(), b"wrapped-data");
        assert!(factory.calls.lock().unwrap().is_empty());

        // Without a wrapper the registry store reaches the factory.
        let factory = Arc::new(TestFactory::new(FactoryReply::Reader));
        let registry = Arc::new(StorageRegistry::default());
        registry.insert(
            "factorytest",
            Arc::new(FactoryProvider {
                factory: factory.clone(),
            }),
        );
        let (store, path) =
            Storage::from_uri_and_params(registry, "factorytest:///", &StorageParams::default())
                .await
                .unwrap();
        let reader = store.open_range_reader(&path, None).await.unwrap();
        assert_eq!(reader.get_all().await.unwrap().as_ref(), b"factory-reader");
        assert_eq!(factory.calls.lock().unwrap().len(), 1);

        // Late apply_wrapper.
        let factory = Arc::new(TestFactory::new(FactoryReply::Reader));
        let mut store = Storage::memory();
        store.range_reader_factory = Some(factory.clone());
        let path = Path::from("late");
        store.apply_wrapper(&NoopWrapper);
        store.put(&path, b"late-data").await.unwrap();
        let reader = store.open_range_reader(&path, None).await.unwrap();
        assert_eq!(reader.get_all().await.unwrap().as_ref(), b"late-data");
        assert!(factory.calls.lock().unwrap().is_empty());

        // No-wrapper external blob view still hits the factory.
        let factory = Arc::new(TestFactory::new(FactoryReply::Reader));
        let mut store = Storage::memory();
        store.range_reader_factory = Some(factory.clone());
        let store = Arc::new(store);
        let external = store.for_external_blobs();
        let path = Path::from("blob");
        let reader = external.open_range_reader(&path, None).await.unwrap();
        assert_eq!(reader.get_all().await.unwrap().as_ref(), b"factory-reader");
        assert_eq!(factory.calls.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn test_capabilities_and_builders() {
        let store = Storage::memory();
        assert!(!store.supports_whole_page_reads());

        let mut store = Storage::memory();
        store.whole_page_reads = true;
        assert!(store.supports_whole_page_reads());

        let factory = Arc::new(TestFactory::new(FactoryReply::Reader));
        let cfg = providers::BackendConfig::new(
            backend::object_store::from_object_store(Arc::new(
                object_store::memory::InMemory::new(),
            )),
            "test",
        )
        .with_range_reader_factory(factory)
        .with_is_remote(false)
        .with_max_iop_size(64 * 1024 * 1024)
        .with_whole_page_reads(true)
        .with_prefers_lite_scheduler(true);
        assert!(!cfg.is_remote);
        assert!(!cfg.is_local);
        assert!(cfg.range_reader_factory.is_some());
        assert_eq!(cfg.max_iop_size, 64 * 1024 * 1024);
        assert!(cfg.whole_page_reads);
        assert!(cfg.prefers_lite_scheduler);

        let bad = providers::BackendConfig::new(
            backend::object_store::from_object_store(Arc::new(
                object_store::memory::InMemory::new(),
            )),
            "test",
        )
        .with_max_iop_size(0);
        let err = providers::StorageRegistry::assemble(
            bad,
            &StorageParams::default(),
            "test",
            SchedulerErrorMode::default(),
        )
        .expect_err("zero max_iop_size must fail");
        assert!(err.to_string().contains("max_iop_size"));
    }

    #[tokio::test]
    async fn test_open_admitted_range_reader_skips_factory() {
        let factory = Arc::new(TestFactory::new(FactoryReply::Reader));
        let mut store = Storage::memory();
        store.whole_page_reads = true;
        store.range_reader_factory = Some(factory.clone());
        let path = Path::from("admitted");
        store.put(&path, b"backend").await.unwrap();
        let reader = store
            .open_admitted_range_reader(&path, Some(7))
            .await
            .unwrap();
        assert_eq!(reader.get_all().await.unwrap().as_ref(), b"backend");
        assert!(factory.calls.lock().unwrap().is_empty());
    }

    #[rstest::rstest]
    #[case::ordinary(false)]
    #[case::generation_checked(true)]
    #[tokio::test]
    async fn gate_replaced_backend_must_not_keep_factory(#[case] generation_checked: bool) {
        use crate::utils::testing::{ProxyBackend, ProxyBackendPolicy, TestStorageProvider};

        let factory = Arc::new(TestFactory::new(FactoryReply::Reader));
        let params = StorageParams::default();
        let url = Url::parse("factorytest:///").unwrap();
        let mut config = FactoryProvider {
            factory: factory.clone(),
        }
        .new_backend(url.clone(), &params)
        .await
        .unwrap();
        let path = Path::from("secret");
        config
            .backend
            .put(&path, Bytes::from_static(b"factory-reader").into())
            .await
            .unwrap();
        let meta = config.backend.head(&path).await.unwrap();
        let etag = meta.e_tag.unwrap();
        let mut policy = ProxyBackendPolicy::new();
        policy.set_before_policy(
            "deny reads",
            Arc::new(|method, _| {
                if method == "get_opts" {
                    Err(lance_core::Error::io("provider read denied"))
                } else {
                    Ok(())
                }
            }),
        );
        config.backend = Arc::new(ProxyBackend::new(
            config.backend.clone(),
            Arc::new(Mutex::new(policy)),
        ));
        let store = TestStorageProvider(config).build(url, &params);
        assert!(
            store
                .size(&path)
                .await
                .unwrap_err()
                .to_string()
                .contains("provider read denied")
        );
        let opened = if generation_checked {
            store
                .open_with_expected_generation(&path, meta.size, &etag)
                .await
        } else {
            store.open(&path).await
        };
        let result = match opened {
            Ok(reader) => reader.get_all().await,
            Err(error) => Err(error),
        };
        assert!(
            result.is_err(),
            "replaced backend denied reads, but factory returned {result:?}"
        );
    }

    #[tokio::test]
    async fn test_open_local_fallback() {
        let file = lance_core::utils::tempfile::TempStdFile::default();
        std::fs::write(&file, b"local-bytes").unwrap();
        let local_path = std::path::PathBuf::from(&*file);
        assert!(local_path.is_absolute());
        let logical_path = Path::from("logical/local");
        let tracker = Arc::new(IOTracker::default());
        let ctx = ReaderOpenContext::new(
            "test",
            "test-prefix",
            &logical_path,
            Some(11),
            None,
            4,
            3,
            Some(3),
            Arc::clone(&tracker),
        );
        assert_eq!(ctx.scheme(), "test");
        assert_eq!(ctx.store_prefix(), "test-prefix");
        assert_eq!(ctx.path(), &logical_path);
        assert_eq!(ctx.known_size(), Some(11));
        assert_eq!(ctx.expected_etag(), None);
        assert_eq!(ctx.block_size(), 4);
        assert_eq!(ctx.io_parallelism(), 3);
        assert_eq!(ctx.io_parallelism_override(), Some(3));
        assert_eq!(ctx.io_tracker().counter_id(), tracker.counter_id());

        let reader = ctx.open_local_fallback(&local_path).await.unwrap();
        assert_eq!(reader.path(), &logical_path);
        assert_eq!(
            reader.get_range_u64(0..11).await.unwrap().as_ref(),
            b"local-bytes"
        );
        let stats = tracker.incremental_stats();
        assert!(stats.read_bytes >= 11);

        // Relative paths are rejected before opening.
        let err = ctx
            .open_local_fallback(std::path::Path::new("relative/path"))
            .await
            .unwrap_err();
        assert!(matches!(err, crate::storage::Error::InvalidInput { .. }));

        // Missing files report the logical path. Use a sibling of the absolute
        // temporary path so this remains absolute on Windows too.
        let missing = local_path.with_file_name("pr1-missing-local-file");
        assert!(!missing.exists());
        let err = ctx.open_local_fallback(&missing).await.unwrap_err();
        assert!(err.to_string().contains("logical/local"));

        // Generation checks still apply.
        let metadata = std::fs::metadata(&local_path).unwrap();
        let etag = crate::object_writer::get_etag(&metadata);
        let ctx_gen = ReaderOpenContext::new(
            "test",
            "test-prefix",
            &logical_path,
            Some(11),
            Some(etag.as_str()),
            4,
            3,
            None,
            Arc::new(IOTracker::default()),
        );
        let reader = ctx_gen.open_local_fallback(&local_path).await.unwrap();
        assert_eq!(reader.path(), &logical_path);
        let bad_ctx = ReaderOpenContext::new(
            "test",
            "test-prefix",
            &logical_path,
            Some(11),
            Some("wrong-etag"),
            4,
            3,
            None,
            Arc::new(IOTracker::default()),
        );
        let err = bad_ctx.open_local_fallback(&local_path).await.unwrap_err();
        assert!(matches!(err, crate::storage::Error::Precondition { .. }));
    }

    #[derive(Debug)]
    struct DummyBudget;

    impl crate::scheduler::PayloadReadBudget for DummyBudget {
        fn reserve(&self, _bytes: u64) -> lance_core::Result<Box<dyn Send + Sync>> {
            Ok(Box::new(()))
        }
    }

    #[tokio::test]
    async fn test_whole_page_reads_payload_budget_standard_queue_accepted() {
        let store = Arc::new({
            let mut s = Storage::memory();
            s.whole_page_reads = true;
            s
        });
        let path = Path::from("budget");
        let payload = b"budgeted";
        store.put(&path, payload).await.unwrap();
        let scheduler = Arc::new(crate::scheduler::ScanScheduler::new(
            store,
            crate::scheduler::SchedulerConfig {
                // Memory stores prefer the lite queue; use the standard queue to
                // verify whole-page admission itself is not rejected.
                use_lite_scheduler: Some(false),
                ..crate::scheduler::SchedulerConfig::default_for_testing()
            },
        ));
        let file = scheduler
            .open_file_with_payload_read_budget(
                &path,
                0,
                &crate::utils::CachedFileSize::new(payload.len() as u64),
                Arc::new(DummyBudget),
            )
            .await
            .unwrap();
        assert!(file.supports_whole_page_reads());
        let bytes = file
            .submit_single(0..payload.len() as u64, 0)
            .await
            .unwrap();
        assert_eq!(bytes.as_ref(), payload.as_slice());
    }
}
