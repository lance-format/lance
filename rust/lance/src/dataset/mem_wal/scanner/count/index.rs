// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::any::Any;
use std::collections::{HashMap, VecDeque};
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use arrow_array::RecordBatch;
use async_trait::async_trait;
use datafusion::common::ScalarValue;
use lance_core::cache::LanceCache;
use lance_core::datatypes::Schema;
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_core::utils::tokio::with_compute_concurrency;
use lance_core::{Error, Result};
use lance_file::versions::{
    reader_projection_from_column_names, reader_projection_from_whole_schema,
};
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::scalar::btree::{BTREE_INDEX_VERSION, BTREE_LOOKUP_NAME, BTreeIndex};
use lance_index::scalar::{IndexFile, IndexReader, IndexStore, IndexWriter, ScalarIndex};
use lance_io::object_store::ObjectStore;
use object_store::path::Path;

use super::metadata::{CountFileMetadata, read_current};
use super::page::{CountPageCache, read_projected_batch};
use super::{CountBudget, Reservation, exhausted};
use crate::dataset::mem_wal::util::PK_INDEX_DIR;
use crate::index::scalar::SCALAR_INDEX_PLUGIN_REGISTRY;

#[derive(Debug, Default)]
pub(super) struct CountIndexCache {
    entries: Mutex<VecDeque<(String, Arc<CountIndex>)>>,
}

impl CountIndexCache {
    pub(super) fn get(&self, path: &str) -> Option<Arc<CountIndex>> {
        let mut entries = self.entries.lock().unwrap();
        let position = entries.iter().position(|(key, _)| key == path)?;
        let entry = entries.remove(position).unwrap();
        let index = entry.1.clone();
        entries.push_back(entry);
        Some(index)
    }

    pub(super) fn insert(&self, path: &str, index: Arc<CountIndex>) {
        self.entries
            .lock()
            .unwrap()
            .push_back((path.to_owned(), index));
    }

    pub(super) fn evict_idle(&self) -> bool {
        let mut entries = self.entries.lock().unwrap();
        let position = entries
            .iter()
            .position(|(_, entry)| Arc::strong_count(entry) == 1);
        position
            .and_then(|position| entries.remove(position))
            .is_some()
    }
}

#[derive(Debug)]
pub(super) struct CountIndex {
    index: Arc<dyn ScalarIndex>,
    state: Arc<IndexMemory>,
    _memory: Reservation,
}

impl CountIndex {
    pub(super) async fn open(
        store: Arc<ObjectStore>,
        base: &Path,
        budget: &Arc<CountBudget>,
    ) -> Result<Arc<Self>> {
        let memory = budget.reserve(512 + 4 * base.as_ref().len() as u64, "count BTree handles")?;
        let state = Arc::new(IndexMemory {
            budget: budget.clone(),
            lookup_pages: AtomicU64::new(0),
            files: Mutex::new(HashMap::new()),
            directories: Mutex::new(HashMap::new()),
            page: Mutex::new(None),
        });
        let store = Arc::new(CountIndexStore {
            store,
            dir: base.clone().join(PK_INDEX_DIR),
            state: state.clone(),
        });
        let plugin = SCALAR_INDEX_PLUGIN_REGISTRY.get_plugin_by_name("BTree")?;
        let details = prost_types::Any::from_msg(&lance_index::pbold::BTreeIndexDetails::default())
            .map_err(|error| Error::io(error.to_string()))?;
        let index = plugin
            .load_index(
                store,
                &details,
                BTREE_INDEX_VERSION,
                None,
                &LanceCache::no_cache(),
            )
            .await?;
        Ok(Arc::new(Self {
            index,
            state,
            _memory: memory,
        }))
    }

    pub(super) async fn contains(&self, keys: &[ScalarValue]) -> Result<Vec<bool>> {
        let result = self.probe(keys).await;
        // The BTree page cache is disabled and serial probes no longer
        // reference a decoded page after this call has resolved.
        self.state.page.lock().unwrap().take();
        result
    }

    async fn probe(&self, keys: &[ScalarValue]) -> Result<Vec<bool>> {
        let budget = &self.state.budget;
        let _results = budget.reserve(keys.len() as u64, "count index mask")?;
        let btree = self
            .index
            .as_any()
            .downcast_ref::<BTreeIndex>()
            .ok_or_else(|| Error::internal("count primary-key sidecar is not a BTree"))?;
        let pages = self.state.lookup_pages.load(Ordering::Relaxed);
        let mut mask = Vec::with_capacity(keys.len());
        let mut offset = 0;
        while offset < keys.len() {
            let available = budget.available() / 2;
            let mut bytes = 0u64;
            let mut end = offset;
            for key in &keys[offset..] {
                // Every key can touch every directory page. Charge cloned keys,
                // lookup scratch, grouped entries, and all collected page masks.
                let key_bytes = (key.size() as u64)
                    .saturating_add(128)
                    .saturating_mul(pages.saturating_add(1))
                    .saturating_mul(6);
                let next = bytes.saturating_add(key_bytes);
                if next > available {
                    break;
                }
                bytes = next;
                end += 1;
            }
            if end == offset {
                if budget.evict_index() {
                    continue;
                }
                return Err(exhausted("count index cannot admit one primary key"));
            }
            let _grouping = budget.reserve(bytes, "count BTree probe")?;
            let partial = with_compute_concurrency(
                NonZeroUsize::MIN,
                btree.contains_keys(&keys[offset..end], &NoOpMetricsCollector),
            )
            .await?;
            mask.extend(partial);
            offset = end;
        }
        Ok(mask)
    }
}

#[derive(Debug)]
struct IndexMemory {
    budget: Arc<CountBudget>,
    lookup_pages: AtomicU64,
    files: Mutex<HashMap<Path, Arc<CountFileMetadata>>>,
    directories: Mutex<HashMap<Path, Reservation>>,
    page: Mutex<Option<Reservation>>,
}

#[derive(Clone, Debug)]
struct CountIndexStore {
    store: Arc<ObjectStore>,
    dir: Path,
    state: Arc<IndexMemory>,
}

impl DeepSizeOf for CountIndexStore {
    fn deep_size_of_children(&self, _: &mut Context) -> usize {
        self.dir.as_ref().len()
    }
}

fn read_only() -> Error {
    Error::not_supported("count index store is read-only")
}

#[async_trait]
impl IndexStore for CountIndexStore {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn clone_arc(&self) -> Arc<dyn IndexStore> {
        Arc::new(self.clone())
    }

    fn io_parallelism(&self) -> usize {
        1
    }

    fn with_io_priority(&self, _priority: u64) -> Arc<dyn IndexStore> {
        self.clone_arc()
    }

    fn with_io_buffer_size(&self, _bytes: u64) -> Arc<dyn IndexStore> {
        self.clone_arc()
    }

    async fn open_index_file(&self, name: &str) -> Result<Arc<dyn IndexReader>> {
        let path = Path::parse(format!("{}/{name}", self.dir))?;
        let cached = self.state.files.lock().unwrap().get(&path).cloned();
        let lookup = name.ends_with(BTREE_LOOKUP_NAME);
        let metadata = match cached {
            Some(metadata) => metadata,
            None => {
                let metadata =
                    Arc::new(read_current(self.store.clone(), &path, &self.state.budget).await?);
                if lookup {
                    self.state
                        .lookup_pages
                        .fetch_add(metadata.data.num_rows, Ordering::Relaxed);
                }
                self.state
                    .files
                    .lock()
                    .unwrap()
                    .insert(path.clone(), metadata.clone());
                metadata
            }
        };
        Ok(Arc::new(CountIndexReader {
            store: self.store.clone(),
            path,
            metadata,
            state: self.state.clone(),
            lookup,
        }))
    }

    async fn new_index_file(
        &self,
        _name: &str,
        _schema: arrow_schema::SchemaRef,
    ) -> Result<Box<dyn IndexWriter>> {
        Err(read_only())
    }

    async fn copy_index_file(
        &self,
        _name: &str,
        _dest_store: &dyn IndexStore,
    ) -> Result<IndexFile> {
        Err(read_only())
    }

    async fn rename_index_file(&self, _name: &str, _new_name: &str) -> Result<IndexFile> {
        Err(read_only())
    }

    async fn delete_index_file(&self, _name: &str) -> Result<()> {
        Err(read_only())
    }

    async fn list_files_with_sizes(&self) -> Result<Vec<IndexFile>> {
        Err(read_only())
    }
}

struct CountIndexReader {
    store: Arc<ObjectStore>,
    path: Path,
    metadata: Arc<CountFileMetadata>,
    state: Arc<IndexMemory>,
    lookup: bool,
}

#[async_trait]
impl IndexReader for CountIndexReader {
    async fn read_record_batch(&self, n: u64, batch_size: u64) -> Result<RecordBatch> {
        let start = n.saturating_mul(batch_size);
        let end = start
            .saturating_add(batch_size)
            .min(self.metadata.data.num_rows);
        self.read_range(start as usize..end as usize, None).await
    }

    async fn read_range(&self, range: Range<usize>, names: Option<&[&str]>) -> Result<RecordBatch> {
        // BTree page execution is serial and uncached in this reader. The
        // prior result from this file cannot survive into the next page read.
        self.state.page.lock().unwrap().take();
        let version = self.metadata.data.version;
        let schema = self.schema();
        let projection = match names {
            Some(names) => reader_projection_from_column_names(version, schema, names)?,
            None => reader_projection_from_whole_schema(schema, version),
        };
        let schema = Arc::new(arrow_schema::Schema::from(projection.schema.as_ref()));
        if range.end < range.start || range.end > self.num_rows() {
            return Err(Error::corrupt_file(
                self.path.clone(),
                "invalid BTree page row range",
            ));
        }
        let mut pieces = Vec::new();
        let mut batches = Vec::new();
        let mut bytes = 0u64;
        let mut offset = range.start as u64;
        let end = range.end as u64;
        let mut cache = CountPageCache::default();
        while offset < end {
            let batch = read_projected_batch(
                &self.store,
                &self.path,
                &self.metadata,
                &projection,
                offset..end.min(offset + 1024),
                &self.state.budget,
                &mut cache,
            )
            .await?;
            offset += batch.batch.num_rows() as u64;
            bytes = bytes.saturating_add(batch.batch.get_array_memory_size() as u64);
            pieces.extend(batch.columns);
            batches.push(batch.batch);
        }
        if self.lookup {
            // The BTree loader retains the lookup arrays and builds per-page
            // lists and bitmaps over the complete directory.
            bytes = bytes.saturating_add((range.len() as u64).saturating_mul(128));
        }
        let result = self.state.budget.reserve(bytes, "count BTree result")?;
        let batch = arrow_select::concat::concat_batches(&schema, &batches)?;
        drop(batches);
        drop(pieces);
        if self.lookup {
            self.state
                .directories
                .lock()
                .unwrap()
                .insert(self.path.clone(), result);
        } else {
            *self.state.page.lock().unwrap() = Some(result);
        }
        Ok(batch)
    }

    async fn num_batches(&self, batch_size: u64) -> u32 {
        self.metadata.data.num_rows.div_ceil(batch_size) as u32
    }

    fn num_rows(&self) -> usize {
        self.metadata.data.num_rows as usize
    }

    fn schema(&self) -> &Schema {
        &self.metadata.data.file_schema
    }
}
