// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The common contract for providers and middleware.
use super::*;
use async_trait::async_trait;
use bytes::{Bytes, BytesMut};
use futures::{TryStreamExt, stream::BoxStream};
use std::{
    fmt::{Debug, Display},
    ops::Range,
    sync::Arc,
};
pub mod object_store;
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
pub(crate) mod opendal;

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

fn verify_read(meta: &Metadata, opts: &ReadOptions) -> Result<()> {
    verify_guard(meta, &opts.guard)?;
    // A weak ETag can match different byte representations on a body retry,
    // including retries internal to the SDK. A version discovered on the
    // response cannot pin the original request.
    if opts.snapshot
        && meta.e_tag.as_deref().is_some_and(|tag| !strong_etag(tag))
        && !matches!(&opts.guard, Some(ReadGuard::Version(id)) if !id.is_empty())
    {
        return Err(Error::Precondition {
            path: meta.location.to_string(),
            source: "cannot verify a snapshot download with a weak ETag".into(),
        });
    }
    Ok(())
}

fn unquote(tag: &str) -> &str {
    tag.strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(tag)
}

fn resume_guard(
    meta: &Metadata,
    guard: Option<ReadGuard>,
    etag: bool,
    version: bool,
) -> Option<ReadGuard> {
    // Preserve an explicit version even if a content ETag recurs across versions.
    if let Some(ReadGuard::Version(id)) = guard
        && version
        && !id.is_empty()
    {
        return Some(ReadGuard::Version(id));
    }
    meta.e_tag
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
        })
}

#[async_trait]
/// Operations on a single authorized storage binding.
///
/// Publish conditional writes atomically. If a request may have succeeded but
/// the acknowledgement was lost, return [Error::OutcomeUnknown]. Callers must
/// reconcile the destination before retrying.
///
/// ```
/// # use lance_io::storage::{Path, StorageBackend, Result, WriteCondition};
/// # async fn example(store: &dyn StorageBackend, key: &Path) -> Result<()> {
/// store.write(key, "first".into(), WriteCondition::Create).await?;
/// let response = store.read(key, Default::default()).await?;
/// assert_eq!(response.bytes().await?, "first");
/// # Ok(())
/// # }
/// ```
pub trait StorageBackend: Debug + Display + Send + Sync + 'static {
    /// Guarantees of the wrapped backend, including any middleware restrictions.
    fn capabilities(&self) -> Capabilities;

    /// Fetch metadata and enforce any supplied guard.
    async fn stat(&self, path: &Path, opts: StatOptions) -> Result<Metadata>;
    /// Open the requested span. Snapshot metadata must describe this body.
    async fn read(&self, path: &Path, opts: ReadOptions) -> Result<ReadResponse>;

    /// Publish one payload, returning its ETag when available.
    async fn write(
        &self,
        path: &Path,
        data: WritePayload,
        condition: WriteCondition,
    ) -> Result<Option<String>>;
    /// Begin a private upload. Reject unsupported conditions before accepting data.
    async fn writer(
        &self,
        path: &Path,
        condition: WriteCondition,
    ) -> Result<Box<dyn StorageWriter>>;

    /// Copy to a destination subject to the supplied publication condition.
    async fn copy(&self, from: &Path, to: &Path, condition: WriteCondition) -> Result<()>;
    /// Atomically move an object. Return [Error::NotSupported] if unavailable.
    async fn rename(&self, from: &Path, to: &Path, condition: WriteCondition) -> Result<()>;

    /// Stream the listing. An explicit page request returns at most one page.
    fn list(&self, req: ListRequest) -> BoxStream<'static, Result<ListPage>>;
    /// Return one outcome per target, in input order, including duplicate keys.
    async fn delete(&self, targets: &[DeleteTarget]) -> Result<DeleteReport>;
}

#[async_trait]
/// One streaming upload. Finish consumes the handle, even on ambiguous publication.
/// Dropping a writer or cancelling a pending write must release staged resources.
/// Once publication starts, cancellation must not blindly abort or replay it.
pub trait StorageWriter: Debug + Send + 'static {
    /// Append in call order. The backend controls part size, concurrency and backpressure.
    async fn write(&mut self, data: Bytes) -> Result<()>;
    /// Flush outstanding parts and publish the object exactly once.
    async fn finish(self: Box<Self>) -> Result<Option<String>>;
    /// Cancel staged work and release private resources.
    async fn abort(self: Box<Self>) -> Result<()>;
}

/// Middleware applied once to all operations on a binding.
pub trait BackendWrapper: Debug + Send + Sync {
    fn wrap(&self, store_prefix: &str, inner: Arc<dyn StorageBackend>) -> Arc<dyn StorageBackend>;
}

/// Bytes and metadata for a single read. Only `resume` authorizes reopening a failed body.
pub struct ReadResponse {
    pub meta: Metadata,
    pub range: Range<u64>,
    pub body: BoxStream<'static, Result<Bytes>>,
    pub resume: Option<ReadGuard>,
}

impl Debug for ReadResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReadResponse")
            .field("meta", &self.meta)
            .field("range", &self.range)
            .field("resume", &self.resume)
            .finish_non_exhaustive()
    }
}
impl ReadResponse {
    /// Consume the response and verify its advertised byte count.
    pub async fn bytes(self) -> Result<Bytes> {
        collect_body(self.range, self.body).await
    }

    /// Stream the response without collecting it in memory.
    pub fn into_stream(self) -> BoxStream<'static, Result<Bytes>> {
        self.body
    }
}

pub(crate) async fn collect_body(
    range: Range<u64>,
    body: BoxStream<'static, Result<Bytes>>,
) -> Result<Bytes> {
    let expected = range
        .end
        .checked_sub(range.start)
        .ok_or_else(|| Error::Io {
            status: None,
            retryable: false,
            source: format!("Invalid response range {:?}", range).into(),
        })?;
    let size_hint = usize::try_from(expected)
        .ok()
        .filter(|n| *n <= isize::MAX as usize)
        .ok_or_else(|| Error::InvalidInput {
            source: format!("response of {expected} bytes cannot fit in a buffer").into(),
        })?;
    collect_sized_body(size_hint, body, &mut 0, false).await
}

pub(crate) async fn collect_sized_body(
    size: usize,
    body: BoxStream<'static, Result<Bytes>>,
    observed: &mut u64,
    retry_overflow: bool,
) -> Result<Bytes> {
    let expected = size as u64;
    let mut stream = body.and_then(|chunk| {
        *observed = observed.saturating_add(chunk.len() as u64);
        futures::future::ready(if *observed > expected {
            Err(Error::Io {
                status: None,
                retryable: retry_overflow,
                source: format!("expected {expected} bytes, got {observed} before end of stream")
                    .into(),
            })
        } else {
            Ok(chunk)
        })
    });
    let first = stream.try_next().await?.unwrap_or_default();
    let bytes = match stream.try_next().await? {
        None => first,
        Some(second) => {
            let mut buffer = BytesMut::with_capacity(size.min(8 * 1024 * 1024));
            buffer.extend_from_slice(&first);
            buffer.extend_from_slice(&second);
            // Release consumed chunks instead of retaining a second complete body.
            drop((first, second));
            while let Some(chunk) = stream.try_next().await? {
                buffer.extend_from_slice(&chunk);
            }
            buffer.freeze()
        }
    };
    let actual = bytes.len() as u64;
    if actual < expected {
        return Err(Error::Io {
            status: None,
            retryable: true,
            source: format!("expected {expected} bytes, got {actual}").into(),
        });
    }
    Ok(bytes)
}
