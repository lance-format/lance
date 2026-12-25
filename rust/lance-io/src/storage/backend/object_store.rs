// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Adapter for object_store SDK clients.
mod conversions;
mod deletion;
pub(in crate::storage) mod listing;
#[cfg(test)]
mod tests;
mod writer;

use super::{ReadResponse, StorageBackend, StorageWriter};
use crate::storage::{
    Capabilities, Cas, DeleteReport, DeleteTarget, Error, ListPage, ListRequest, Metadata,
    Pagination, Path, ReadGuard, ReadOptions, ReadSpan, Result, StatOptions, WriteCondition,
    WritePayload, strong_etag,
};
use ::object_store::{self as sdk, ObjectStore, list::PaginatedListStore};
use async_trait::async_trait;
pub use conversions::from_error;
use conversions::{at_path, metadata, publication};
pub(crate) use conversions::{payload, to_path};
use futures::{StreamExt, TryStreamExt, stream::BoxStream};
use std::{
    fmt::{Debug, Display},
    sync::Arc,
};
use writer::ObjectStoreWriter;

trait Paged: ObjectStore + PaginatedListStore {}
impl<T: ObjectStore + PaginatedListStore> Paged for T {}

enum Client {
    Plain(Arc<dyn ObjectStore>),
    Local(Arc<sdk::local::LocalFileSystem>),
    Paged(Arc<dyn Paged>),
    #[cfg(any(
        feature = "aws",
        feature = "azure",
        feature = "gcp",
        feature = "huggingface",
        feature = "oss",
        feature = "goosefs",
        feature = "tos",
        feature = "tencent"
    ))]
    Bridge(Arc<dyn Bridge>),
}

#[cfg(any(
    feature = "aws",
    feature = "azure",
    feature = "gcp",
    feature = "huggingface",
    feature = "oss",
    feature = "goosefs",
    feature = "tos",
    feature = "tencent"
))]
#[async_trait]
pub(crate) trait Bridge: ObjectStore {
    async fn delete_marker(&self, path: &sdk::path::Path) -> sdk::Result<()>;
    async fn read_bound(
        &self,
        path: &sdk::path::Path,
        options: sdk::GetOptions,
        snapshot: bool,
    ) -> sdk::Result<(sdk::GetResult, bool, bool)>;
}

pub(crate) struct ObjectStoreBackend {
    client: Client,
    caps: Capabilities,
    marker_client: Option<Arc<dyn ObjectStore>>,
    conditional_client: Option<Arc<dyn ObjectStore>>,
    constant_parts: bool,
}

impl ObjectStoreBackend {
    pub(crate) fn new(store: Arc<dyn ObjectStore>) -> Self {
        Self {
            client: Client::Plain(store),
            caps: Capabilities::default(),
            marker_client: None,
            conditional_client: None,
            constant_parts: false,
        }
    }

    pub(crate) fn paged<T: ObjectStore + PaginatedListStore + 'static>(store: Arc<T>) -> Self {
        Self {
            client: Client::Paged(store),
            caps: Capabilities {
                pagination: Pagination::Fixed,
                ..Default::default()
            },
            marker_client: None,
            conditional_client: None,
            constant_parts: false,
        }
    }

    #[cfg(any(
        feature = "aws",
        feature = "azure",
        feature = "gcp",
        feature = "huggingface",
        feature = "oss",
        feature = "goosefs",
        feature = "tos",
        feature = "tencent"
    ))]
    pub(crate) fn bridge(store: Arc<dyn Bridge>) -> Self {
        Self {
            client: Client::Bridge(store),
            caps: Capabilities {
                directory_markers: true,
                ..Default::default()
            },
            marker_client: None,
            conditional_client: None,
            constant_parts: false,
        }
    }

    #[cfg(any(feature = "azure", feature = "gcp"))]
    pub(crate) fn with_single_put(mut self, client: Arc<dyn ObjectStore>) -> Self {
        self.conditional_client = Some(client);
        self
    }

    pub(crate) fn local(store: Arc<sdk::local::LocalFileSystem>) -> Arc<dyn StorageBackend> {
        Arc::new(Self {
            client: Client::Local(store),
            caps: Capabilities::default(),
            marker_client: None,
            conditional_client: None,
            constant_parts: false,
        })
    }

    pub(crate) fn memory(store: Arc<dyn ObjectStore>) -> Arc<dyn StorageBackend> {
        Arc::new(Self {
            caps: Capabilities {
                cas: Cas::GenerationETag,
                ordered_list: true,
                ..Default::default()
            },
            ..Self::new(store)
        })
    }

    #[cfg(any(feature = "aws", feature = "gcp"))]
    pub(crate) fn with_markers(mut self, client: Option<Arc<dyn ObjectStore>>) -> Self {
        self.caps.directory_markers = client.is_some();
        self.marker_client = client;
        self
    }

    #[cfg(any(
        feature = "aws",
        feature = "azure",
        feature = "gcp",
        feature = "huggingface",
        feature = "oss",
        feature = "goosefs",
        feature = "tos",
        feature = "tencent"
    ))]
    pub(crate) fn configured(
        mut self,
        cas: Cas,
        ordered_list: bool,
        pagination: Pagination,
        batch: usize,
        constant_parts: bool,
    ) -> Arc<dyn StorageBackend> {
        self.caps = Capabilities {
            cas,
            ordered_list,
            pagination,
            max_delete_batch: std::num::NonZeroUsize::new(batch),
            directory_markers: self.caps.directory_markers,
        };
        self.constant_parts = constant_parts;
        Arc::new(self)
    }

    fn store(&self) -> &dyn ObjectStore {
        match &self.client {
            Client::Plain(s) => s.as_ref(),
            Client::Local(s) => s.as_ref(),
            Client::Paged(s) => s.as_ref(),
            #[cfg(any(
                feature = "aws",
                feature = "azure",
                feature = "gcp",
                feature = "huggingface",
                feature = "oss",
                feature = "goosefs",
                feature = "tos",
                feature = "tencent"
            ))]
            Client::Bridge(s) => s.as_ref(),
        }
    }
}
impl Debug for ObjectStoreBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ObjectStoreBackend")
            .field("store", &self.store())
            .field("caps", &self.caps)
            .finish_non_exhaustive()
    }
}
impl Display for ObjectStoreBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        Display::fmt(self.store(), f)
    }
}

/// Adapt a client with conservative capabilities.
///
/// ```
/// # use std::sync::Arc;
/// # use lance_io::storage::{backend::object_store::from_object_store, WriteCondition};
/// # async fn example() -> lance_io::storage::Result<()> {
/// let backend = from_object_store(Arc::new(::object_store::memory::InMemory::new()));
/// backend.write(&"data".into(), "payload".into(), WriteCondition::Create).await?;
/// assert_eq!(backend.stat(&"data".into(), Default::default()).await?.size, 7);
/// # Ok(()) }
/// ```
pub fn from_object_store(store: Arc<dyn ObjectStore>) -> Arc<dyn StorageBackend> {
    Arc::new(ObjectStoreBackend::new(store))
}

/// Use the same authenticated client for object operations and paginated lists.
pub fn from_object_store_with_pagination<T: ObjectStore + PaginatedListStore + 'static>(
    store: Arc<T>,
) -> Arc<dyn StorageBackend> {
    Arc::new(ObjectStoreBackend::paged(store))
}

fn unsupported(operation: &str) -> Error {
    Error::NotSupported {
        source: format!("unsupported {operation}").into(),
    }
}

fn guarded(guard: &Option<ReadGuard>) -> sdk::GetOptions {
    let mut options = sdk::GetOptions::default();
    match guard {
        Some(ReadGuard::IfMatch(tag)) => options.if_match = Some(tag.clone()),
        Some(ReadGuard::Version(version)) => options.version = Some(version.clone()),
        None => {}
    }
    options
}

fn verify_guard(meta: &Metadata, guard: &Option<ReadGuard>) -> Result<()> {
    let matches = match guard {
        Some(ReadGuard::IfMatch(tag)) => {
            tag == "*"
                || meta
                    .e_tag
                    .as_ref()
                    .is_some_and(|v| unquote(v) == unquote(tag))
        }
        Some(ReadGuard::Version(version)) => meta.version.as_ref() == Some(version),
        None => true,
    };
    if matches {
        Ok(())
    } else {
        Err(Error::Precondition {
            path: meta.location.to_string(),
            source: "object changed: response does not match the requested generation".into(),
        })
    }
}

pub(crate) fn unquote(tag: &str) -> &str {
    tag.strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(tag)
}

#[async_trait]
impl StorageBackend for ObjectStoreBackend {
    fn capabilities(&self) -> Capabilities {
        self.caps
    }
    async fn stat(&self, path: &Path, opts: StatOptions) -> Result<Metadata> {
        let mut options = guarded(&opts.guard);
        options.head = true;
        let response = self
            .store()
            .get_opts(&to_path(path)?, options)
            .await
            .map_err(|e| at_path(e, path.as_ref()))?;
        let meta = metadata(response.meta)?;
        verify_guard(&meta, &opts.guard)?;
        Ok(meta)
    }

    async fn read(&self, path: &Path, opts: ReadOptions) -> Result<ReadResponse> {
        let mut options = guarded(&opts.guard);
        let invalid = || Error::InvalidRange {
            path: path.to_string(),
            source: format!("invalid read span {:?}", opts.span).into(),
        };
        options.range = match &opts.span {
            ReadSpan::Full => None,
            ReadSpan::Range(r) if r.is_empty() => return Err(invalid()),
            ReadSpan::Range(r) if r.end == u64::MAX => Some(sdk::GetRange::Offset(r.start)),
            ReadSpan::Range(r) => Some(sdk::GetRange::Bounded(r.clone())),
            ReadSpan::Suffix(0) => return Err(invalid()),
            ReadSpan::Suffix(n) => Some(sdk::GetRange::Suffix(*n)),
        };
        let key = to_path(path)?;
        let (response, etag, version) = match &self.client {
            #[cfg(any(
                feature = "aws",
                feature = "azure",
                feature = "gcp",
                feature = "huggingface",
                feature = "oss",
                feature = "goosefs",
                feature = "tos",
                feature = "tencent"
            ))]
            Client::Bridge(store) => store.read_bound(&key, options, opts.snapshot).await,
            _ => self
                .store()
                .get_opts(&key, options)
                .await
                .map(|r| (r, true, true)),
        }
        .map_err(|e| at_path(e, path.as_ref()))?;
        let range = response.range.clone();
        let meta = metadata(response.meta.clone())?;
        verify_guard(&meta, &opts.guard)?;
        // object_store can retry the body internally on ETag equality, even
        // when Lance never reopens it. Only a version on the original request
        // pins those retries; a version discovered in the response cannot.
        if opts.snapshot
            && meta.e_tag.as_deref().is_some_and(|tag| !strong_etag(tag))
            && !matches!(&opts.guard, Some(ReadGuard::Version(id)) if version && !id.is_empty())
        {
            return Err(Error::Precondition {
                path: path.to_string(),
                source: "cannot verify a snapshot download with a weak ETag".into(),
            });
        }
        let expected = match &opts.span {
            ReadSpan::Full => 0..meta.size,
            ReadSpan::Range(r) if r.start >= meta.size => return Err(invalid()),
            ReadSpan::Range(r) => r.start..r.end.min(meta.size),
            ReadSpan::Suffix(n) => meta.size.saturating_sub(*n)..meta.size,
        };
        if range != expected || (opts.snapshot && meta.location != *path) {
            return Err(Error::Io {
                status: None,
                retryable: false,
                source: format!(
                    "unexpected response for {path}: {} {range:?}, expected {expected:?}",
                    meta.location
                )
                .into(),
            });
        }
        let resume = meta
            .e_tag
            .as_ref()
            .filter(|t| etag && strong_etag(t))
            .cloned()
            .map(ReadGuard::IfMatch)
            .or_else(|| {
                meta.version
                    .as_ref()
                    .filter(|v| version && !v.is_empty())
                    .cloned()
                    .map(ReadGuard::Version)
            });
        // Preserve an explicit version even when the response also carries
        // a content ETag that can recur across versions.
        let resume = match opts.guard {
            Some(ReadGuard::Version(id)) if version && !id.is_empty() => {
                Some(ReadGuard::Version(id))
            }
            _ => resume,
        };
        let body = response.into_stream().map_err(from_error).boxed();
        Ok(ReadResponse {
            meta,
            range,
            body,
            resume,
        })
    }

    async fn write(
        &self,
        path: &Path,
        data: WritePayload,
        condition: WriteCondition,
    ) -> Result<Option<String>> {
        let store = if let Some(client) = &self.conditional_client
            && condition != WriteCondition::Overwrite
        {
            if condition != WriteCondition::Create
                && data.content_length() > crate::object_writer::initial_upload_size()
            {
                return Err(unsupported(
                    "conditional replacement exceeds the single PUT threshold",
                ));
            }
            client.as_ref()
        } else {
            self.store()
        };
        let mode = match condition {
            WriteCondition::Overwrite => sdk::PutMode::Overwrite,
            WriteCondition::Create => sdk::PutMode::Create,
            WriteCondition::IfMatch(tag) => sdk::PutMode::Update(sdk::UpdateVersion {
                e_tag: Some(tag),
                version: None,
            }),
            WriteCondition::IfVersion(version) => sdk::PutMode::Update(sdk::UpdateVersion {
                e_tag: None,
                version: Some(version),
            }),
        };
        store
            .put_opts(&to_path(path)?, payload(data), mode.into())
            .await
            .map(|r| r.e_tag)
            .map_err(|e| publication(e, path))
    }

    async fn writer(
        &self,
        path: &Path,
        condition: WriteCondition,
    ) -> Result<Box<dyn StorageWriter>> {
        if condition != WriteCondition::Overwrite {
            return Err(unsupported("conditional streaming write"));
        }
        let parallelism = ObjectStoreWriter::parallelism()?;
        let upload = self
            .store()
            .put_multipart_opts(&to_path(path)?, Default::default())
            .await
            .map_err(|e| at_path(e, path.as_ref()))?;
        Ok(Box::new(ObjectStoreWriter::new(
            path.clone(),
            upload,
            self.constant_parts,
            parallelism,
        )))
    }

    async fn copy(&self, from: &Path, to: &Path, condition: WriteCondition) -> Result<()> {
        let mode = match condition {
            WriteCondition::Overwrite => sdk::CopyMode::Overwrite,
            WriteCondition::Create => sdk::CopyMode::Create,
            _ => return Err(unsupported("conditional copy")),
        };
        self.store()
            .copy_opts(
                &to_path(from)?,
                &to_path(to)?,
                sdk::CopyOptions {
                    mode,
                    ..Default::default()
                },
            )
            .await
            .map_err(|e| publication(e, to))
    }

    async fn rename(&self, from: &Path, to: &Path, condition: WriteCondition) -> Result<()> {
        // LocalFileSystem implements Create by linking and then unlinking.
        // Only the overwrite path is a single atomic rename.
        if !matches!(self.client, Client::Local(_)) || condition != WriteCondition::Overwrite {
            return Err(unsupported("atomic rename with the requested condition"));
        }
        self.store()
            .rename_opts(
                &to_path(from)?,
                &to_path(to)?,
                sdk::RenameOptions {
                    target_mode: sdk::RenameTargetMode::Overwrite,
                    ..Default::default()
                },
            )
            .await
            .map_err(|e| publication(e, to))
    }

    fn list(&self, req: ListRequest) -> BoxStream<'static, Result<ListPage>> {
        self.pages(req)
    }
    async fn delete(&self, targets: &[DeleteTarget]) -> Result<DeleteReport> {
        self.remove(targets).await
    }
}
