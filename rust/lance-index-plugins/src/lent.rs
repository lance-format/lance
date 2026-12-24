// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Lets existing index code run on the files and cache a host lends.
//!
//! Lance's readers expect a `Storage` and a `LanceCache`. Both accept custom
//! backends, so the readers run unchanged on top of these two.

use std::fmt::{Debug, Display, Formatter};
use std::ops::Range;
use std::pin::Pin;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use async_trait::async_trait;
use bytes::Bytes;
use chrono::DateTime;
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt};
use lance_core::Result as LanceResult;
use lance_core::cache::{
    CacheBackend, CacheCodec, CacheEntry, CacheLoader, InternalCacheKey, LanceCache,
};
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index_api::{
    BatchStream, Error, OpenContext, ROW, Result, SegmentCache, SegmentReader, SegmentWriter,
};
use lance_io::storage::backend::{BackendWrapper, MultipartUpload, StorageBackend};
use lance_io::storage::path::Path;
use lance_io::storage::{
    CopyOptions, Error as StorageError, GetOptions, GetResult, GetResultPayload, ListResult,
    ObjectMeta, PaginatedListOptions, PaginatedListResult, PutMultipartOptions, PutOptions,
    PutPayload, PutResult, RenameOptions, Result as StorageResult, Storage,
};

use crate::plugin_error;

const COPY_BYTES: u64 = 8 * 1024 * 1024;

/// A read-only view of the files a host lent, as a `Storage`.
pub fn storage(files: Arc<dyn SegmentReader>) -> Storage {
    let mut storage = Storage::memory();
    storage.apply_wrapper(&ReplaceWith(Arc::new(LentFiles(files))));
    storage
}

/// The files and cache a host lent, in the forms Lance's index readers expect.
pub fn open_store(context: OpenContext) -> (Arc<LanceIndexStore>, LanceCache) {
    let cache = LanceCache::with_backend(Arc::new(LentCache(context.cache)));
    let store = LanceIndexStore::new(
        Arc::new(storage(context.files)),
        Path::default(),
        Arc::new(cache.clone()),
    );
    (Arc::new(store), cache)
}

/// Somewhere to build an index before its files are handed to the host.
///
/// Builders rename, reread and delete files as they go. The contract offers
/// none of that, because a host may be writing to object storage.
pub struct Scratch {
    storage: Arc<Storage>,
}

impl Scratch {
    pub fn new() -> Self {
        Self {
            storage: Arc::new(Storage::memory()),
        }
    }

    pub fn storage(&self) -> &Storage {
        &self.storage
    }

    pub fn store(&self) -> LanceIndexStore {
        LanceIndexStore::new(
            self.storage.clone(),
            Path::default(),
            Arc::new(LanceCache::no_cache()),
        )
    }

    /// Hand the finished files to the host.
    pub async fn publish(
        &self,
        files: impl IntoIterator<Item = String>,
        output: &dyn SegmentWriter,
    ) -> Result<()> {
        for file in files {
            let reader = self
                .storage
                .open(&Path::from(file.as_str()))
                .await
                .map_err(plugin_error)?;
            let size = reader.size_u64().await.map_err(plugin_error)?;
            let mut writer = output.create(&file).await?;
            let mut start = 0;
            while start < size {
                let end = (start + COPY_BYTES).min(size);
                let bytes = reader
                    .get_range_u64(start..end)
                    .await
                    .map_err(plugin_error)?;
                writer.append(bytes).await?;
                start = end;
            }
            writer.finish().await?;
        }
        Ok(())
    }
}

/// Give a batch's two columns the contract's names, or Lance's.
pub fn rename_columns(batch: &RecordBatch, names: [&str; 2]) -> Result<RecordBatch> {
    let schema = batch.schema();
    if batch.num_columns() != names.len() {
        return Err(Error::Internal(format!(
            "expected columns {names:?}, got {schema}"
        )));
    }
    let fields = schema
        .fields()
        .iter()
        .zip(names)
        .map(|(field, name)| field.as_ref().clone().with_name(name))
        .collect::<Vec<_>>();
    // Row numbers are never null, whatever the producer declared.
    let fields = fields
        .into_iter()
        .map(|field| match field.name().as_str() {
            ROW => field.with_nullable(false),
            _ => field,
        })
        .collect::<Vec<_>>();
    Ok(RecordBatch::try_new(
        Arc::new(arrow_schema::Schema::new(fields)),
        batch.columns().to_vec(),
    )?)
}

/// Rename the columns of a task's rows, and look ahead for their schema.
pub async fn with_names(rows: BatchStream, names: [&'static str; 2]) -> Result<Rows> {
    let mut batches = rows
        .map(move |batch| rename_columns(&batch?, names))
        .boxed()
        .peekable();
    let schema = match Pin::new(&mut batches).peek().await {
        Some(Ok(batch)) => batch.schema(),
        Some(Err(error)) => return Err(error.clone()),
        None => {
            return Err(Error::Invalid(
                "a build needs at least one batch, even an empty one, to know its schema"
                    .to_string(),
            ));
        }
    };
    Ok(Rows {
        schema,
        batches: batches.boxed(),
    })
}

/// Rows whose schema is known before the first batch is taken.
pub struct Rows {
    pub schema: SchemaRef,
    pub batches: BatchStream,
}

#[derive(Debug)]
struct ReplaceWith(Arc<LentFiles>);

impl BackendWrapper for ReplaceWith {
    fn wrap(&self, _: &str, _: Arc<dyn StorageBackend>) -> Arc<dyn StorageBackend> {
        self.0.clone()
    }
}

struct LentFiles(Arc<dyn SegmentReader>);

impl Debug for LentFiles {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str("LentFiles")
    }
}

impl Display for LentFiles {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str("LentFiles")
    }
}

fn storage_error(path: &Path, error: Error) -> StorageError {
    match error {
        Error::NotFound(_) => StorageError::NotFound {
            path: path.to_string(),
            source: error.into(),
        },
        error => StorageError::Generic {
            store: "LentFiles",
            source: error.into(),
        },
    }
}

fn read_only(operation: &str) -> StorageError {
    StorageError::NotSupported {
        source: format!("the files of a finished segment are read-only: {operation}").into(),
    }
}

#[async_trait]
impl StorageBackend for LentFiles {
    async fn put_opts(&self, _: &Path, _: PutPayload, _: PutOptions) -> StorageResult<PutResult> {
        Err(read_only("put"))
    }

    async fn put_multipart_opts(
        &self,
        _: &Path,
        _: PutMultipartOptions,
    ) -> StorageResult<Box<dyn MultipartUpload>> {
        Err(read_only("put_multipart"))
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> StorageResult<GetResult> {
        let error = |error| storage_error(location, error);
        let size = self.0.size(location.as_ref()).await.map_err(error)?;
        let range = match (options.range, options.suffix) {
            (Some(range), _) => range.start..range.end.min(size),
            (None, Some(suffix)) => size.saturating_sub(suffix)..size,
            (None, None) => 0..size,
        };
        let bytes = if options.head {
            Bytes::new()
        } else {
            self.0
                .read(location.as_ref(), std::slice::from_ref(&range))
                .await
                .map_err(error)?
                .into_iter()
                .next()
                .unwrap_or_default()
        };
        Ok(GetResult {
            payload: GetResultPayload::Stream(
                futures::stream::once(async move { Ok(bytes) }).boxed(),
            ),
            meta: ObjectMeta {
                location: location.clone(),
                // Segments never change, so any constant will do.
                last_modified: DateTime::UNIX_EPOCH,
                size,
                e_tag: None,
                version: None,
            },
            range,
            attributes: Default::default(),
            extensions: Default::default(),
        })
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> StorageResult<Vec<Bytes>> {
        self.0
            .read(location.as_ref(), ranges)
            .await
            .map_err(|error| storage_error(location, error))
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, StorageResult<Path>>,
    ) -> BoxStream<'static, StorageResult<Path>> {
        locations
            .and_then(|_| std::future::ready(Err(read_only("delete"))))
            .boxed()
    }

    fn list(&self, _: Option<&Path>) -> BoxStream<'static, StorageResult<ObjectMeta>> {
        futures::stream::once(async { Err(read_only("list")) }).boxed()
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        _: &Path,
    ) -> BoxStream<'static, StorageResult<ObjectMeta>> {
        self.list(prefix)
    }

    async fn list_with_delimiter(&self, _: Option<&Path>) -> StorageResult<ListResult> {
        Err(read_only("list"))
    }

    async fn list_paginated(
        &self,
        _: Option<&str>,
        _: PaginatedListOptions,
    ) -> StorageResult<PaginatedListResult> {
        Err(read_only("list"))
    }

    async fn copy_opts(&self, _: &Path, _: &Path, _: CopyOptions) -> StorageResult<()> {
        Err(read_only("copy"))
    }

    async fn rename_opts(&self, _: &Path, _: &Path, _: RenameOptions) -> StorageResult<()> {
        Err(read_only("rename"))
    }
}

struct LentCache(Arc<dyn SegmentCache>);

impl Debug for LentCache {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str("LentCache")
    }
}

#[async_trait]
impl CacheBackend for LentCache {
    async fn get(&self, key: &InternalCacheKey, _: Option<CacheCodec>) -> Option<CacheEntry> {
        self.0.get(key.as_bytes()).await
    }

    async fn insert(
        &self,
        key: &InternalCacheKey,
        entry: CacheEntry,
        size_bytes: usize,
        _: Option<CacheCodec>,
    ) {
        self.0.insert(key.as_bytes(), entry, size_bytes).await;
    }

    async fn get_or_insert<'a>(
        &self,
        key: &InternalCacheKey,
        loader: CacheLoader<'a>,
        _: Option<CacheCodec>,
    ) -> LanceResult<(CacheEntry, bool)> {
        if let Some(entry) = self.0.get(key.as_bytes()).await {
            return Ok((entry, true));
        }
        let (entry, size_bytes) = loader.await?;
        self.0
            .insert(key.as_bytes(), entry.clone(), size_bytes)
            .await;
        Ok((entry, false))
    }

    // The host owns the entries, along with every other segment's.
    async fn clear(&self) {}

    async fn num_entries(&self) -> usize {
        0
    }

    async fn size_bytes(&self) -> usize {
        0
    }
}
