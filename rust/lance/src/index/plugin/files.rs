// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The files and memory Lance lends to a plugin.

use std::any::Any;
use std::borrow::Cow;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use futures::future::try_join_all;
use lance_core::cache::{CacheKey, LanceCache, WeakLanceCache};
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_core::{Error, Result};
use lance_derive::async_trait;
use lance_index_api::{
    Error as PluginError, FileWriter, IndexSegment, Result as PluginResult, SegmentCache,
    SegmentReader, SegmentWriter,
};
use lance_io::storage::{Error as StorageError, Storage, path::Path};
use lance_io::traits::{Reader, Writer};
use lance_table::format::{IndexFile, IndexMetadata};
use tokio::io::AsyncWriteExt;

use super::host_error;
use crate::Dataset;

/// Files under one directory of the dataset's storage.
pub struct DatasetFiles {
    storage: Arc<Storage>,
    dir: Path,
    /// Sizes the manifest records, which save a request each.
    sizes: HashMap<String, u64>,
    readers: Mutex<HashMap<String, Arc<dyn Reader>>>,
}

impl DatasetFiles {
    pub fn new(storage: Arc<Storage>, dir: Path) -> Self {
        Self {
            storage,
            dir,
            sizes: HashMap::new(),
            readers: Mutex::default(),
        }
    }

    pub async fn for_segment(dataset: &Dataset, index: &IndexMetadata) -> Result<Self> {
        let dir = dataset
            .indice_files_dir(index)?
            .join(index.uuid.to_string());
        Ok(Self {
            sizes: index.file_size_map(),
            ..Self::new(dataset.storage_for_index(index).await?, dir)
        })
    }

    async fn reader(&self, file: &str) -> PluginResult<Arc<dyn Reader>> {
        let opened = |readers: &Mutex<HashMap<String, Arc<dyn Reader>>>| {
            readers
                .lock()
                .map(|readers| readers.get(file).cloned())
                .map_err(host_error)
        };
        if let Some(reader) = opened(&self.readers)? {
            return Ok(reader);
        }
        let path = join(&self.dir, file)?;
        let reader: Arc<dyn Reader> = self
            .storage
            .open_range_reader(&path, self.sizes.get(file).copied())
            .await
            .map_err(|error| read_error(file, error))?
            .into();
        self.readers
            .lock()
            .map_err(host_error)?
            .insert(file.to_string(), reader.clone());
        Ok(reader)
    }
}

/// A plugin names files relative to the directory it was lent, and must not be
/// able to name one outside it.
fn join(dir: &Path, file: &str) -> PluginResult<Path> {
    let relative = Path::parse(file).map_err(|error| PluginError::Invalid(error.to_string()))?;
    if relative.parts().next().is_none() {
        return Err(PluginError::Invalid("empty index file name".to_string()));
    }
    Ok(relative
        .parts()
        .fold(dir.clone(), |path, part| path.join(part)))
}

fn read_error(file: &str, error: StorageError) -> PluginError {
    match error {
        StorageError::NotFound { .. } => PluginError::NotFound(file.to_string()),
        other => host_error(other),
    }
}

#[async_trait]
impl SegmentReader for DatasetFiles {
    async fn size(&self, file: &str) -> PluginResult<u64> {
        if let Some(size) = self.sizes.get(file) {
            return Ok(*size);
        }
        let reader = self.reader(file).await?;
        reader
            .size_u64()
            .await
            .map_err(|error| read_error(file, error))
    }

    async fn read(&self, file: &str, ranges: &[Range<u64>]) -> PluginResult<Vec<Bytes>> {
        let reader = self.reader(file).await?;
        try_join_all(ranges.iter().map(|range| {
            let read = reader.get_range_u64(range.clone());
            async move { read.await.map_err(|error| read_error(file, error)) }
        }))
        .await
    }
}

/// Writes files under one directory and records what was written, which is what
/// the manifest needs to know about a segment's files.
pub struct FileRecorder {
    storage: Arc<Storage>,
    dir: Path,
    written: Arc<Mutex<Vec<IndexFile>>>,
}

impl FileRecorder {
    pub fn new(storage: Arc<Storage>, dir: Path) -> Self {
        Self {
            storage,
            dir,
            written: Arc::default(),
        }
    }

    /// The files finished so far, which this forgets.
    pub fn take_files(&self) -> Result<Vec<IndexFile>> {
        let mut written = self
            .written
            .lock()
            .map_err(|error| Error::internal(error.to_string()))?;
        let mut files = std::mem::take(&mut *written);
        files.sort_by(|a, b| a.path.cmp(&b.path));
        Ok(files)
    }
}

#[async_trait]
impl SegmentWriter for FileRecorder {
    async fn create(&self, file: &str) -> PluginResult<Box<dyn FileWriter>> {
        let path = join(&self.dir, file)?;
        Ok(Box::new(RecordedFile {
            name: file.to_string(),
            size: 0,
            writer: self.storage.create(&path).await.map_err(host_error)?,
            written: self.written.clone(),
        }))
    }
}

struct RecordedFile {
    name: String,
    size: u64,
    writer: Box<dyn Writer>,
    written: Arc<Mutex<Vec<IndexFile>>>,
}

#[async_trait]
impl FileWriter for RecordedFile {
    async fn append(&mut self, data: Bytes) -> PluginResult<()> {
        self.size += data.len() as u64;
        self.writer.write_all(&data).await.map_err(host_error)
    }

    async fn finish(&mut self) -> PluginResult<()> {
        Writer::shutdown(self.writer.as_mut())
            .await
            .map_err(host_error)?;
        self.written.lock().map_err(host_error)?.push(IndexFile {
            path: self.name.clone(),
            size_bytes: self.size,
            file_metadata_size_bytes: None,
        });
        Ok(())
    }
}

/// Memory for one segment, charged to the session's index cache.
///
/// Open segments live in that same cache and hold on to this, so the reference
/// back is weak.
pub struct SessionCache(WeakLanceCache);

impl SessionCache {
    pub fn new(cache: &LanceCache) -> Self {
        Self(WeakLanceCache::from(cache))
    }
}

struct PluginEntryKey<'a>(&'a [u8]);

struct PluginEntry {
    value: Arc<dyn Any + Send + Sync>,
    bytes: usize,
}

impl DeepSizeOf for PluginEntry {
    fn deep_size_of_children(&self, _context: &mut Context) -> usize {
        self.bytes
    }
}

impl CacheKey for PluginEntryKey<'_> {
    type ValueType = PluginEntry;

    fn key(&self) -> Cow<'_, str> {
        Cow::Owned(self.0.iter().map(|byte| format!("{byte:02x}")).collect())
    }

    fn type_name() -> &'static str {
        "IndexPluginEntry"
    }
}

#[async_trait]
impl SegmentCache for SessionCache {
    async fn get(&self, key: &[u8]) -> Option<Arc<dyn Any + Send + Sync>> {
        let entry = self.0.get_with_key(&PluginEntryKey(key)).await?;
        Some(entry.value.clone())
    }

    async fn insert(&self, key: &[u8], value: Arc<dyn Any + Send + Sync>, bytes: usize) {
        self.0
            .insert_with_key(&PluginEntryKey(key), Arc::new(PluginEntry { value, bytes }))
            .await;
    }
}

pub struct OpenSegmentKey<'a>(pub &'a str);

/// Charged a nominal size: a plugin keeps anything large in its [`SegmentCache`].
pub struct OpenSegment(pub Arc<dyn IndexSegment>);

impl DeepSizeOf for OpenSegment {
    fn deep_size_of_children(&self, _context: &mut Context) -> usize {
        1024
    }
}

impl CacheKey for OpenSegmentKey<'_> {
    type ValueType = OpenSegment;

    fn key(&self) -> Cow<'_, str> {
        Cow::Borrowed(self.0)
    }

    fn type_name() -> &'static str {
        "OpenIndexPluginSegment"
    }
}
