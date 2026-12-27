// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Dataset file inspection APIs.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_array::builder::{
    Int64Builder, StringBuilder, StringDictionaryBuilder, TimestampMicrosecondBuilder,
};
use arrow_array::types::Int32Type;
use datafusion::execution::SendableRecordBatchStream;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use either::Either;
use futures::stream::FuturesUnordered;
use futures::{StreamExt, TryStreamExt};
use lance_file::version::ConcreteFileVersion;
use lance_io::storage::Path;
use lance_table::format::{DataFile, IndexMetadata, Manifest};
use lance_table::utils::LanceIteratorExtension;
use lance_table_runtime::blob::locate::data_file_key_from_path;
use lance_table_runtime::blob::{ColumnBlobReferences, blob_leaf_paths, column_blob_references};
use lance_table_runtime::{FragmentReadContext, TableStorage};
use uuid::Uuid;

use crate::Dataset;
use crate::dataset::files::arrow::{TRACKED_FILES_SCHEMA, TrackedFileBatch};
use crate::dataset::files::file_types::FileType;
use crate::dataset::files::scan::{ManifestScan, scan_manifests};
use crate::dataset::{DATA_DIR, INDICES_DIR, TRANSACTIONS_DIR};
use lance_core::utils::blob::blob_path;
use lance_core::{Error, Result};
use lance_table::io::deletion::relative_deletion_file_path;

mod arrow;
mod file_types;
pub(crate) mod scan;

const BATCH_SIZE: usize = 4096;

fn remove_prefix(path: &Path, prefix: &Path) -> Path {
    match path.prefix_match(prefix) {
        Some(parts) => Path::from_iter(parts),
        None => path.clone(),
    }
}

/// A single row destined for the `tracked_files` output.
struct FileRow<'a> {
    version: u64,
    base_uri: Cow<'a, str>,
    path: Cow<'a, str>,
    file_type: FileType,
}

struct ResolvedFileBase<'a> {
    uri: &'a str,
    is_dataset_root: bool,
}

/// Resolve the base a file lives under. Files referenced from a shallow clone
/// carry a `base_id` pointing into `manifest.base_paths`; otherwise they live
/// under this dataset's own root.
fn resolve_file_base<'a>(
    manifest: &'a lance_table::format::Manifest,
    base_id: Option<u32>,
    base_uri: &'a str,
) -> ResolvedFileBase<'a> {
    base_id
        .and_then(|id| manifest.base_paths.get(&id))
        .map(|base_path| ResolvedFileBase {
            uri: base_path.path.as_str(),
            is_dataset_root: base_path.is_dataset_root,
        })
        .unwrap_or(ResolvedFileBase {
            uri: base_uri,
            is_dataset_root: true,
        })
}

fn manifest_file_rows<'a>(
    manifest: &'a lance_table::format::Manifest,
    base_uri: &'a str,
    manifest_path: &'a str,
) -> Box<dyn ExactSizeIterator<Item = FileRow<'a>> + Send + 'a> {
    let mut files = 1;
    let manifest_row = FileRow {
        version: manifest.version,
        base_uri: Cow::Borrowed(base_uri),
        path: Cow::Borrowed(manifest_path),
        file_type: FileType::Manifest,
    };
    let iter = std::iter::once(manifest_row);

    let iter = if let Some(txn_file) = &manifest.transaction_file {
        files += 1;
        let txn_row = FileRow {
            version: manifest.version,
            base_uri: Cow::Borrowed(base_uri),
            path: Cow::Owned(format!("{}/{}", TRANSACTIONS_DIR, txn_file)),
            file_type: FileType::TransactionFile,
        };
        Either::Left(iter.chain(std::iter::once(txn_row)))
    } else {
        Either::Right(iter)
    };

    for fragment in manifest.fragments.iter() {
        // Precount with the same accessor as the iterator below, or `exact_size`
        // drifts.
        files += fragment.referenced_lance_files().count();

        if fragment
            .deletion_file
            .as_ref()
            .is_some_and(|file| !file.is_inline())
        {
            files += 1;
        }
    }

    let data_files = manifest.fragments.iter().flat_map(move |fragment| {
        fragment.referenced_lance_files().map(move |data_file| {
            let resolved_base = resolve_file_base(manifest, data_file.base_id, base_uri);
            let path = if resolved_base.is_dataset_root {
                Cow::Owned(format!("{}/{}", DATA_DIR, data_file.path))
            } else {
                Cow::Borrowed(data_file.path.as_str())
            };
            FileRow {
                version: manifest.version,
                base_uri: Cow::Borrowed(resolved_base.uri),
                path,
                file_type: FileType::DataFile,
            }
        })
    });

    let deletion_files = manifest.fragments.iter().filter_map(|fragment| {
        let del_file = fragment.deletion_file.as_ref().filter(|f| !f.is_inline())?;
        Some(FileRow {
            version: manifest.version,
            base_uri: Cow::Borrowed(resolve_file_base(manifest, del_file.base_id, base_uri).uri),
            path: Cow::Owned(relative_deletion_file_path(fragment.id, del_file)),
            file_type: FileType::DeletionFile,
        })
    });

    Box::new(
        iter.chain(data_files)
            .chain(deletion_files)
            .exact_size(files),
    )
}

fn manifest_file_batches<'a>(
    manifest: &'a lance_table::format::Manifest,
    base_uri: &'a str,
    manifest_path: &'a str,
) -> Box<dyn ExactSizeIterator<Item = Result<RecordBatch>> + Send + 'a> {
    let mut builder = TrackedFileBatch::with_capacity(BATCH_SIZE);

    let mut iter = manifest_file_rows(manifest, base_uri, manifest_path);
    let size = iter.len().div_ceil(BATCH_SIZE);

    let mut flushed = false;
    Box::new(
        std::iter::from_fn(move || {
            if flushed {
                return None;
            }
            while let Some(row) = iter.next() {
                builder.append(&row);
                if builder.len() == BATCH_SIZE {
                    let next_size = iter.len().div_ceil(BATCH_SIZE);
                    let old_builder =
                        std::mem::replace(&mut builder, TrackedFileBatch::with_capacity(next_size));
                    return Some(old_builder.finish());
                }
            }
            // Flush the remaining partial batch.
            flushed = true;
            if builder.len() != 0 {
                let partial = std::mem::replace(&mut builder, TrackedFileBatch::with_capacity(0));
                Some(partial.finish())
            } else {
                None
            }
        })
        .exact_size(size),
    )
}

/// The storage root URI an index lives under: its registered base, or the
/// dataset root for `None`.
fn index_base_uri(dataset: &Dataset, base_id: Option<u32>) -> Result<String> {
    match base_id {
        Some(base_id) => dataset
            .manifest
            .base_paths
            .get(&base_id)
            .map(|base| base.path.clone())
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "index references base id {base_id} which is not registered on this dataset"
                ))
            }),
        None => Ok(dataset.uri().to_string()),
    }
}

async fn get_index_files(
    uuids: impl IntoIterator<Item = Uuid>,
    dataset: &Dataset,
    base_id: Option<u32>,
    cache: &mut HashMap<(Option<u32>, Uuid), Vec<Path>>,
) -> Result<Vec<Path>> {
    let uuids: Vec<Uuid> = uuids.into_iter().collect();

    // Index files live in the index directory of the base recorded in the
    // index metadata: the dataset root for `None`, a base's `_indices` for a
    // dataset-root base, or the base root for a data-only base. Paths are
    // emitted relative to that base's URI.
    let (storage, index_dir, is_dataset_root) = match base_id {
        Some(base_id) => {
            let base_path = dataset.manifest.base_paths.get(&base_id).ok_or_else(|| {
                Error::invalid_input(format!(
                    "index references base id {base_id} which is not registered on this dataset"
                ))
            })?;
            (
                dataset.storage(Some(base_id)).await?,
                dataset.index_dir_for_base(Some(base_id))?,
                base_path.is_dataset_root,
            )
        }
        None => (
            dataset.table_state.storage.clone(),
            dataset.indices_dir(),
            true,
        ),
    };

    // Phase 1: list uncached UUID directories concurrently.
    let uncached: Vec<Uuid> = uuids
        .iter()
        .filter(|uuid| !cache.contains_key(&(base_id, **uuid)))
        .copied()
        .collect();
    if !uncached.is_empty() {
        let parallelism = storage.io_parallelism();
        // Clone for use in async move closures (Storage is Arc-backed).
        let index_dir_owned = index_dir.clone();
        let os = storage.clone();
        let new_entries: Vec<(Uuid, Vec<Path>)> = futures::stream::iter(uncached)
            .map(|uuid| {
                let index_dir = index_dir_owned.clone();
                let os = os.clone();
                async move {
                    let prefix = index_dir.clone().join(uuid.to_string());
                    let files: Vec<lance_io::storage::ObjectMeta> =
                        os.list(Some(&prefix)).try_collect().await?;
                    let paths = files
                        .iter()
                        .map(|meta| {
                            let relative = remove_prefix(&meta.location, &index_dir);
                            if is_dataset_root {
                                let mut path = Path::from(INDICES_DIR);
                                path.extend(relative.parts());
                                path
                            } else {
                                relative
                            }
                        })
                        .collect::<Vec<_>>();
                    lance_core::Result::Ok((uuid, paths))
                }
            })
            .buffer_unordered(parallelism)
            .try_collect()
            .await?;

        // Phase 2: insert results into cache (serial, no contention).
        cache.extend(
            new_entries
                .into_iter()
                .map(|(uuid, paths)| ((base_id, uuid), paths)),
        );
    }

    // Phase 3: collect paths for the requested UUIDs in order.
    let mut paths = Vec::new();
    for uuid in &uuids {
        paths.extend(cache[&(base_id, *uuid)].iter().cloned());
    }
    Ok(paths)
}

async fn index_file_batch(version: u64, base_uri: &str, paths: &[Path]) -> Result<RecordBatch> {
    let mut builder = TrackedFileBatch::with_capacity(paths.len());
    for path in paths {
        builder.append(&FileRow {
            version,
            base_uri: Cow::Borrowed(base_uri),
            path: Cow::Owned(path.to_string()),
            file_type: FileType::IndexFile,
        });
    }
    builder.finish()
}

/// Maximum memory retained by the cross-manifest blob column reference cache.
const BLOB_REF_CACHE_MAX_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct BlobColumnCacheKey {
    base_uri: String,
    is_dataset_root: bool,
    file_path: String,
    field_id: i32,
    column_index: Option<i32>,
}

/// Byte-bounded FIFO cache for physical Blob v2 column references across
/// manifest versions. Entries larger than `max_bytes` are streamed without
/// caching, and evicted columns are rescanned if referenced again later.
struct BlobColumnCache {
    entries: HashMap<Arc<BlobColumnCacheKey>, (ColumnBlobReferences, usize)>,
    order: VecDeque<Arc<BlobColumnCacheKey>>,
    current_bytes: usize,
    max_bytes: usize,
}

impl BlobColumnCache {
    fn new() -> Self {
        Self::with_max_bytes(BLOB_REF_CACHE_MAX_BYTES)
    }

    fn with_max_bytes(max_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            current_bytes: 0,
            max_bytes,
        }
    }

    fn estimate_entry_bytes(key: &BlobColumnCacheKey, refs: &ColumnBlobReferences) -> usize {
        size_of::<BlobColumnCacheKey>()
            + key.base_uri.capacity()
            + key.file_path.capacity()
            + size_of::<ColumnBlobReferences>()
            + refs.managed.capacity() * size_of::<(Option<u32>, String)>()
            + refs
                .managed
                .iter()
                .map(|(_, uri)| uri.capacity())
                .sum::<usize>()
            + refs.sidecars.serialized_size()
    }

    fn get(&self, key: &BlobColumnCacheKey) -> Option<&ColumnBlobReferences> {
        self.entries.get(key).map(|(refs, _)| refs)
    }

    fn insert(&mut self, key: BlobColumnCacheKey, refs: ColumnBlobReferences) {
        if self.entries.contains_key(&key) {
            return;
        }
        let bytes = Self::estimate_entry_bytes(&key, &refs);
        if bytes > self.max_bytes {
            return;
        }
        while self.current_bytes.saturating_add(bytes) > self.max_bytes {
            let Some(evicted_key) = self.order.pop_front() else {
                break;
            };
            if let Some((_, evicted_bytes)) = self.entries.remove(&evicted_key) {
                self.current_bytes -= evicted_bytes;
            }
        }
        let key = Arc::new(key);
        self.current_bytes += bytes;
        self.order.push_back(Arc::clone(&key));
        self.entries.insert(key, (refs, bytes));
    }

    #[cfg(test)]
    fn current_bytes(&self) -> usize {
        self.current_bytes
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }
}

fn resolve_blob_base<'a>(
    manifest: &'a Manifest,
    base_id: Option<u32>,
    base_uri: &'a str,
) -> Result<ResolvedFileBase<'a>> {
    match base_id {
        Some(id) => {
            let base_path = manifest.base_paths.get(&id).ok_or_else(|| {
                Error::invalid_input(format!("Blob file references unknown base_id {id}"))
            })?;
            Ok(ResolvedFileBase {
                uri: base_path.path.as_str(),
                is_dataset_root: base_path.is_dataset_root,
            })
        }
        None => Ok(ResolvedFileBase {
            uri: base_uri,
            is_dataset_root: true,
        }),
    }
}

async fn flush_blob_batch(
    builder: &mut TrackedFileBatch,
    tx: &tokio::sync::mpsc::Sender<datafusion::error::Result<RecordBatch>>,
) -> Result<bool> {
    if builder.len() == 0 {
        return Ok(!tx.is_closed());
    }
    let finished =
        std::mem::replace(builder, TrackedFileBatch::with_capacity(BATCH_SIZE)).finish()?;
    Ok(tx.send(Ok(finished)).await.is_ok())
}

async fn emit_column_blob_refs(
    manifest: &Manifest,
    base_uri: &str,
    data_file: &DataFile,
    refs: &ColumnBlobReferences,
    seen: &mut HashSet<(String, String)>,
    builder: &mut TrackedFileBatch,
    tx: &tokio::sync::mpsc::Sender<datafusion::error::Result<RecordBatch>>,
) -> Result<bool> {
    for (desc_base_id, blob_uri) in &refs.managed {
        let resolved_base =
            resolve_blob_base(manifest, desc_base_id.or(data_file.base_id), base_uri)?;
        let key = (resolved_base.uri.to_string(), blob_uri.clone());
        if seen.insert(key) {
            builder.append(&FileRow {
                version: manifest.version,
                base_uri: Cow::Borrowed(resolved_base.uri),
                path: Cow::Borrowed(blob_uri.as_str()),
                file_type: FileType::BlobFile,
            });
            if builder.len() == BATCH_SIZE && !flush_blob_batch(builder, tx).await? {
                return Ok(false);
            }
        }
    }
    if !refs.sidecars.is_empty() {
        let resolved_base = resolve_blob_base(manifest, data_file.base_id, base_uri)?;
        let data_file_key = data_file_key_from_path(&data_file.path);
        let dir = if resolved_base.is_dataset_root {
            Path::from(DATA_DIR)
        } else {
            Path::ROOT
        };
        for blob_id in &refs.sidecars {
            let path = blob_path(&dir, data_file_key, blob_id).to_string();
            let key = (resolved_base.uri.to_string(), path.clone());
            if seen.insert(key) {
                builder.append(&FileRow {
                    version: manifest.version,
                    base_uri: Cow::Borrowed(resolved_base.uri),
                    path: Cow::Borrowed(path.as_str()),
                    file_type: FileType::BlobFile,
                });
                if builder.len() == BATCH_SIZE && !flush_blob_batch(builder, tx).await? {
                    return Ok(false);
                }
            }
        }
    }
    Ok(true)
}

/// Stream deduplicated Blob v2 file rows for one manifest into `tx` in bounded
/// batches as columns complete. Returns `Ok(false)` immediately if the receiver
/// is closed so in-flight and queued column reads are cancelled.
async fn emit_manifest_blob_files(
    manifest: &Arc<Manifest>,
    base_uri: &str,
    storage: &Arc<TableStorage>,
    parallelism: usize,
    cache: &mut BlobColumnCache,
    tx: &tokio::sync::mpsc::Sender<datafusion::error::Result<RecordBatch>>,
) -> Result<bool> {
    if tx.is_closed() {
        return Ok(false);
    }

    let blob_field_ids: HashSet<i32> = blob_leaf_paths(&manifest.schema)
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    if blob_field_ids.is_empty() {
        return Ok(true);
    }

    let mut seen: HashSet<(String, String)> = HashSet::new();
    let mut builder = TrackedFileBatch::with_capacity(BATCH_SIZE);
    let mut uncached_files: HashMap<BlobColumnCacheKey, Vec<DataFile>> = HashMap::new();
    let mut scan_queue: Vec<(usize, DataFile, i32, BlobColumnCacheKey)> = Vec::new();

    for (frag_idx, fragment) in manifest.fragments.iter().enumerate() {
        if tx.is_closed() {
            return Ok(false);
        }
        for data_file in fragment.referenced_lance_files() {
            match data_file.file_version()? {
                ConcreteFileVersion::V1 | ConcreteFileVersion::V2_0 | ConcreteFileVersion::V2_1 => {
                    continue;
                }
                ConcreteFileVersion::V2_2 | ConcreteFileVersion::V2_3 => {}
            }
            let resolved_base = resolve_blob_base(manifest, data_file.base_id, base_uri)?;
            for (slot, &field_id) in data_file.fields.iter().enumerate() {
                if !blob_field_ids.contains(&field_id) {
                    continue;
                }
                let key = BlobColumnCacheKey {
                    base_uri: resolved_base.uri.to_string(),
                    is_dataset_root: resolved_base.is_dataset_root,
                    file_path: data_file.path.clone(),
                    field_id,
                    column_index: data_file.column_indices.get(slot).copied(),
                };
                if let Some(refs) = cache.get(&key) {
                    if !emit_column_blob_refs(
                        manifest,
                        base_uri,
                        data_file,
                        refs,
                        &mut seen,
                        &mut builder,
                        tx,
                    )
                    .await?
                    {
                        return Ok(false);
                    }
                } else {
                    match uncached_files.entry(key.clone()) {
                        std::collections::hash_map::Entry::Vacant(entry) => {
                            entry.insert(vec![data_file.clone()]);
                            scan_queue.push((frag_idx, data_file.clone(), field_id, key));
                        }
                        std::collections::hash_map::Entry::Occupied(mut entry) => {
                            entry.get_mut().push(data_file.clone());
                        }
                    }
                }
            }
        }
    }

    // Flush any rows from cached columns before awaiting uncached descriptor reads.
    if !scan_queue.is_empty() && !flush_blob_batch(&mut builder, tx).await? {
        return Ok(false);
    }

    if !scan_queue.is_empty() {
        let context = Arc::new(FragmentReadContext::from_manifest(
            storage.clone(),
            manifest.clone(),
        ));
        let max_in_flight = parallelism.max(1);
        let mut pending = scan_queue.into_iter();
        let mut in_flight = FuturesUnordered::new();

        let make_scan =
            |frag_idx: usize, data_file: DataFile, field_id: i32, key: BlobColumnCacheKey| {
                let context = context.clone();
                let manifest = manifest.clone();
                async move {
                    let fragment = &manifest.fragments[frag_idx];
                    let refs =
                        column_blob_references(&context, fragment, &data_file, field_id).await?;
                    Ok::<_, Error>((key, refs))
                }
            };

        for (frag_idx, data_file, field_id, key) in pending.by_ref().take(max_in_flight) {
            in_flight.push(make_scan(frag_idx, data_file, field_id, key));
        }

        while !in_flight.is_empty() {
            let scanned = tokio::select! {
                biased;
                _ = tx.closed() => return Ok(false),
                next = in_flight.next() => match next {
                    Some(result) => result?,
                    None => break,
                },
            };
            let (key, refs) = scanned;
            if let Some(data_files) = uncached_files.remove(&key) {
                for data_file in &data_files {
                    if !emit_column_blob_refs(
                        manifest,
                        base_uri,
                        data_file,
                        &refs,
                        &mut seen,
                        &mut builder,
                        tx,
                    )
                    .await?
                    {
                        return Ok(false);
                    }
                }
            }
            cache.insert(key, refs);

            // Deliver this column's rows right away rather than waiting for slower
            // in-flight columns to finish.
            if !flush_blob_batch(&mut builder, tx).await? {
                return Ok(false);
            }

            if tx.is_closed() {
                return Ok(false);
            }
            if let Some((frag_idx, data_file, field_id, key)) = pending.next() {
                in_flight.push(make_scan(frag_idx, data_file, field_id, key));
            }
        }
    }

    flush_blob_batch(&mut builder, tx).await
}

/// Progress update for [`Dataset::tracked_files_with_options`].
#[derive(Debug, Clone)]
pub struct TrackedFilesProgress {
    /// Number of manifests processed so far.
    pub manifests_processed: usize,
    /// Total number of manifests, if known. This becomes `Some` once the
    /// listing stream is exhausted; until then it is `None`.
    pub manifests_total: Option<usize>,
}

/// Options for [`Dataset::tracked_files_with_options`].
#[derive(Default)]
pub struct TrackedFilesOptions {
    /// If set, only include manifests with `version >= min_version`.
    pub min_version: Option<u64>,
    /// If set, called each time a manifest has been fully processed. The
    /// callback runs on a background tokio task, so it must not block (it
    /// will stall the manifest reader pipeline). Order is the order in which
    /// manifests finish processing, which is not the version order.
    pub progress: Option<Box<dyn Fn(TrackedFilesProgress) + Send + Sync>>,
}

impl Dataset {
    /// Returns one row per (version, file) for every file referenced in any manifest.
    ///
    /// Each row contains the manifest version, the storage root URI, the file path
    /// relative to that URI, and the file type.
    ///
    /// # Schema
    ///
    /// | Column     | Type                              | Notes |
    /// |------------|-----------------------------------|-------|
    /// | `version`  | `Int64` (non-null)                | Manifest version number |
    /// | `base_uri` | `Dictionary(Int32, Utf8)` (non-null) | Storage root for this file |
    /// | `path`     | `Utf8` (non-null)                 | Relative to `base_uri` |
    /// | `type`     | `Dictionary(Int8, Utf8)` (non-null)  | One of: `data file`, `manifest`, `deletion file`, `transaction file`, `index file`, `blob file` |
    ///
    /// `blob file` rows cover Lance-owned out-of-line Blob v2 files (managed blobs and
    /// packed/dedicated sidecar files). Inline blobs live inside data files, and externally
    /// owned blob references are not included.
    ///
    /// Output order is non-deterministic. On named branches the stream checks
    /// the branch identity before scanning and again at completion. Consume
    /// the entire stream and discard all rows on error, even after progress
    /// reaches the total. Concurrent commits on the same branch remain possible.
    pub async fn tracked_files(&self) -> SendableRecordBatchStream {
        self.tracked_files_with_options(TrackedFilesOptions::default())
            .await
    }

    /// Like [`Self::tracked_files`], but with additional options for filtering
    /// and progress reporting.
    pub async fn tracked_files_with_options(
        &self,
        options: TrackedFilesOptions,
    ) -> SendableRecordBatchStream {
        if let Err(error) = self.table_view().ensure_branch_exists().await {
            return Box::pin(RecordBatchStreamAdapter::new(
                TRACKED_FILES_SCHEMA.clone(),
                futures::stream::once(std::future::ready(Err(error.into()))),
            ));
        }

        let uri = self.uri().to_string();
        let storage = self.table_state.storage.clone();
        let table_storage = Arc::new(self.table_state.to_storage());

        // Pipeline architecture:
        //
        // scan_manifests ──► Emitter ──┬──► tx (output)
        //                              ├──► tx_indexes ──► IndexLister ──► tx (output)
        //                              └──► tx_blobs   ──► BlobScanner ──► tx (output)
        //
        // The Lister and Reader stages live in `scan::scan_manifests`, shared
        // with the keep-set walk.
        let ManifestScan { stream, total, .. } = scan_manifests(self, options.min_version);

        // Output channel: Emitter, IndexLister, and BlobScanner all send batches here.
        let (tx, rx) = tokio::sync::mpsc::channel::<datafusion::error::Result<RecordBatch>>(4);
        // Index channel: Emitter -> IndexLister.
        let (tx_indexes, mut rx_indexes) =
            tokio::sync::mpsc::channel::<(u64, Vec<IndexMetadata>)>(8);
        // Blob channel: Emitter -> BlobScanner (only receives manifests with Blob v2 fields).
        let (tx_blobs, mut rx_blobs) = tokio::sync::mpsc::channel::<Arc<Manifest>>(4);

        // --- Emitter task ---
        // Converts scanned manifests into file-row batches, forwards index
        // metadata to the IndexLister and blob-bearing manifests to the
        // BlobScanner, and reports progress. Dropping each `ScannedManifest`
        // releases its share of the scan's memory budget.
        let tx_emitter = tx.clone();
        let uri_emitter = uri.clone();
        let progress_cb = options.progress;
        lance_core::utils::tokio::spawn(async move {
            let mut stream = stream;
            let mut processed = 0usize;
            while let Some(scanned) = stream.next().await {
                let mut scanned = match scanned {
                    Ok(scanned) => scanned,
                    Err(e) => {
                        let _ = tx_emitter
                            .send(Err(datafusion::error::DataFusionError::from(e)))
                            .await;
                        return;
                    }
                };

                let batches =
                    manifest_file_batches(&scanned.manifest, &uri_emitter, &scanned.manifest_path);
                for batch_result in batches {
                    let df_result = batch_result.map_err(datafusion::error::DataFusionError::from);
                    if tx_emitter.send(df_result).await.is_err() {
                        return;
                    }
                }

                // Fan out to the index lister and blob scanner only after this
                // manifest's rows are out and its scan memory permit is released.
                // Doing it earlier would block file-row output on a full
                // downstream channel while still holding the manifest's share
                // of the scan's memory budget.
                let version = scanned.manifest.version;
                let indexes = std::mem::take(&mut scanned.indexes);
                let blob_manifest = (!blob_leaf_paths(&scanned.manifest.schema).is_empty())
                    .then(|| Arc::clone(&scanned.manifest));
                drop(scanned);

                if !indexes.is_empty() && tx_indexes.send((version, indexes)).await.is_err() {
                    return;
                }
                if let Some(manifest) = blob_manifest
                    && tx_blobs.send(manifest).await.is_err()
                {
                    return;
                }

                processed += 1;
                if let Some(ref cb) = progress_cb {
                    cb(TrackedFilesProgress {
                        manifests_processed: processed,
                        manifests_total: total.get().copied(),
                    });
                }
            }
        });

        // --- IndexLister task ---
        // Lists index directories and emits index file batches. Index files may
        // live on different bases (root, a root-global index moved to a base,
        // or a group-owned index on its group's base), so each batch is grouped
        // by the base recorded in the index metadata and carries that base URI.
        let tx_idx = tx.clone();
        let ds_idx = self.clone();
        lance_core::utils::tokio::spawn(async move {
            let mut uuid_cache: HashMap<(Option<u32>, Uuid), Vec<Path>> = HashMap::new();
            while let Some((version, indexes)) = rx_indexes.recv().await {
                let mut by_base: Vec<(Option<u32>, Vec<Uuid>)> = Vec::new();
                for index in &indexes {
                    match by_base
                        .iter_mut()
                        .find(|(base_id, _)| *base_id == index.base_id)
                    {
                        Some((_, uuids)) => uuids.push(index.uuid),
                        None => by_base.push((index.base_id, vec![index.uuid])),
                    }
                }
                for (base_id, uuids) in by_base {
                    let base_uri = match index_base_uri(&ds_idx, base_id) {
                        Ok(base_uri) => base_uri,
                        Err(e) => {
                            let _ = tx_idx
                                .send(Err(datafusion::error::DataFusionError::from(e)))
                                .await;
                            return;
                        }
                    };
                    match get_index_files(uuids, &ds_idx, base_id, &mut uuid_cache).await {
                        Ok(index_paths) if !index_paths.is_empty() => {
                            match index_file_batch(version, &base_uri, &index_paths).await {
                                Ok(batch) => {
                                    if tx_idx.send(Ok(batch)).await.is_err() {
                                        return;
                                    }
                                }
                                Err(e) => {
                                    let _ = tx_idx
                                        .send(Err(datafusion::error::DataFusionError::from(e)))
                                        .await;
                                    return;
                                }
                            }
                        }
                        Err(e) => {
                            let _ = tx_idx
                                .send(Err(datafusion::error::DataFusionError::from(e)))
                                .await;
                            return;
                        }
                        _ => {}
                    }
                }
            }
        });

        // --- BlobScanner task ---
        // Scans Blob v2 descriptor columns with a byte-bounded cache across
        // manifests, emitting bounded batches as columns complete and stopping
        // immediately if the caller drops the output stream.
        let tx_blob = tx;
        let uri_blob = uri;
        let blob_parallelism = storage.io_parallelism();
        lance_core::utils::tokio::spawn(async move {
            let mut blob_cache = BlobColumnCache::new();
            loop {
                let manifest = tokio::select! {
                    biased;
                    _ = tx_blob.closed() => return,
                    maybe_manifest = rx_blobs.recv() => match maybe_manifest {
                        Some(manifest) => manifest,
                        None => return,
                    },
                };
                match emit_manifest_blob_files(
                    &manifest,
                    &uri_blob,
                    &table_storage,
                    blob_parallelism,
                    &mut blob_cache,
                    &tx_blob,
                )
                .await
                {
                    Ok(true) => {}
                    Ok(false) => return,
                    Err(e) => {
                        let _ = tx_blob
                            .send(Err(datafusion::error::DataFusionError::from(e)))
                            .await;
                        return;
                    }
                }
            }
        });

        if self.manifest.branch.is_none() {
            return Box::pin(RecordBatchStreamAdapter::new(
                TRACKED_FILES_SCHEMA.clone(),
                tokio_stream::wrappers::ReceiverStream::new(rx),
            ));
        }

        // Only the receiver sees completion of all three producers and delivery
        // of their buffered batches. A worker error must take precedence.
        let stream = futures::stream::try_unfold(
            (rx, Box::new(self.clone())),
            |(mut rx, branch)| async move {
                if let Some(batch) = rx.recv().await {
                    return Ok(Some((batch?, (rx, branch))));
                }
                branch.table_view().ensure_branch_exists().await?;
                Ok(None)
            },
        );
        Box::pin(RecordBatchStreamAdapter::new(
            TRACKED_FILES_SCHEMA.clone(),
            stream,
        ))
    }

    /// Returns one row per file that physically exists at the dataset's base URI.
    ///
    /// This scans the primary object store root only. Additional `base_paths`
    /// entries in the manifest (for externally-located data files) are not
    /// scanned by this method.
    ///
    /// # Schema
    ///
    /// | Column          | Type                                       | Notes |
    /// |-----------------|--------------------------------------------|-------|
    /// | `base_uri`      | `Dictionary(Int32, Utf8)` (non-null)       | Storage root |
    /// | `path`          | `Utf8` (non-null)                          | Relative to `base_uri` |
    /// | `size_bytes`    | `Int64` (non-null)                         | File size in bytes |
    /// | `last_modified` | `Timestamp(Microsecond, "UTC")` (non-null) | Last modification time |
    pub async fn all_files(&self) -> SendableRecordBatchStream {
        let base = self.table_state.base.clone();
        let uri = self.uri().to_string();
        let storage = self.table_state.storage.clone();

        let stream = storage
            .list(Some(&base))
            .try_chunks(4000)
            .map_err(|err| Error::from(err.1))
            .and_then(
                move |chunk| match build_all_files_batch(&chunk, &base, &uri) {
                    Ok(batch) => futures::future::ok(batch),
                    Err(e) => futures::future::err(e),
                },
            )
            .map_err(datafusion::error::DataFusionError::from);

        Box::pin(RecordBatchStreamAdapter::new(
            arrow::ALL_FILES_SCHEMA.clone(),
            stream,
        ))
    }
}

fn build_all_files_batch(
    chunk: &[lance_io::storage::ObjectMeta],
    base: &Path,
    uri: &str,
) -> Result<RecordBatch> {
    let n = chunk.len();
    let mut base_uri_builder = StringDictionaryBuilder::<Int32Type>::with_capacity(n, 1, uri.len());
    let path_capacity = chunk.iter().map(|m| m.location.as_ref().len()).sum();
    let mut path_builder = StringBuilder::with_capacity(n, path_capacity);
    let mut size_builder = Int64Builder::with_capacity(n);
    let mut ts_builder = TimestampMicrosecondBuilder::with_capacity(n).with_timezone("UTC");

    for meta in chunk {
        let rel = remove_prefix(&meta.location, base);
        base_uri_builder.append_value(uri);
        path_builder.append_value(rel.as_ref());
        size_builder.append_value(meta.size as i64);
        ts_builder.append_value(meta.last_modified.timestamp_micros());
    }

    RecordBatch::try_new(
        arrow::ALL_FILES_SCHEMA.clone(),
        vec![
            Arc::new(base_uri_builder.finish()),
            Arc::new(path_builder.finish()),
            Arc::new(size_builder.finish()),
            Arc::new(ts_builder.finish()),
        ],
    )
    .map_err(Into::into)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Dataset;
    use crate::index::DatasetIndexExt;
    use crate::index::vector::VectorIndexParams;
    use arrow_array::{Array, Int32Array, RecordBatchIterator, StringArray};
    use arrow_schema::{DataType, Field, Schema as ArrowSchema, TimeUnit};
    use futures::TryStreamExt;
    use lance_index::IndexType;
    use lance_linalg::distance::MetricType;
    use lance_testing::datagen::some_batch;
    use std::collections::HashSet;

    async fn collect_rows(stream: SendableRecordBatchStream) -> Vec<RecordBatch> {
        stream.try_collect::<Vec<_>>().await.unwrap()
    }

    fn count_rows(batches: &[RecordBatch]) -> usize {
        batches.iter().map(|b| b.num_rows()).sum()
    }

    fn dict_value_at(col: &dyn arrow_array::Array, i: usize) -> String {
        if let Some(dict) = col
            .as_any()
            .downcast_ref::<arrow_array::DictionaryArray<arrow_array::types::Int8Type>>()
        {
            let values = dict
                .values()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            values.value(dict.keys().value(i) as usize).to_string()
        } else if let Some(dict) = col
            .as_any()
            .downcast_ref::<arrow_array::DictionaryArray<arrow_array::types::Int32Type>>()
        {
            let values = dict
                .values()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            values.value(dict.keys().value(i) as usize).to_string()
        } else {
            panic!("expected a dictionary array with Int8 or Int32 keys");
        }
    }

    fn collect_column_values(batches: &[RecordBatch], col: &str) -> Vec<String> {
        batches
            .iter()
            .flat_map(|b| {
                let col = b.column_by_name(col).unwrap();
                (0..col.len()).map(|i| dict_value_at(col.as_ref(), i))
            })
            .collect()
    }

    fn make_simple_batch() -> impl arrow_array::RecordBatchReader {
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
        )
        .unwrap();
        RecordBatchIterator::new(vec![Ok(batch)], schema)
    }

    #[tokio::test]
    async fn test_tracked_files_basic() {
        let uri = "memory://test_tracked_files_basic";

        // Create then append twice to get 3 manifest versions.
        let mut ds = Dataset::write(make_simple_batch(), uri, None)
            .await
            .unwrap();
        ds.append(make_simple_batch(), None).await.unwrap();
        ds.append(make_simple_batch(), None).await.unwrap();

        let stream = ds.tracked_files().await;
        let schema = stream.schema();
        let batches = collect_rows(stream).await;

        // Schema is correct.
        assert_eq!(schema.field(0).name(), "version");
        assert_eq!(schema.field(1).name(), "base_uri");
        assert_eq!(schema.field(2).name(), "path");
        assert_eq!(schema.field(3).name(), "type");

        let n = count_rows(&batches);
        // At minimum: 3 manifests + 3 data files = 6 rows
        assert!(n >= 6, "expected at least 6 rows, got {n}");

        let types: HashSet<String> = collect_column_values(&batches, "type")
            .into_iter()
            .collect();
        assert!(types.contains("manifest"), "missing 'manifest' rows");
        assert!(types.contains("data file"), "missing 'data file' rows");
    }

    #[tokio::test]
    async fn test_tracked_files_rejects_recreated_branch() {
        let mut root = Dataset::write(make_simple_batch(), "memory://", None)
            .await
            .unwrap();
        let branch = root.create_branch("exp", 1, None).await.unwrap();
        let mut stream = branch.tracked_files().await;
        assert!(stream.try_next().await.unwrap().is_some());

        // Replace the branch after delivery, before the consumer polls for EOF.
        root.delete_branch("exp").await.unwrap();
        let replacement = root.create_branch("exp", 1, None).await.unwrap();
        let err = Error::from(stream.try_next().await.unwrap_err());
        assert!(matches!(err, Error::RefNotFound { .. }), "{err}");
        assert!(err.to_string().contains("deleted and recreated"), "{err}");
        assert!(stream.next().await.is_none());

        let batches = collect_rows(replacement.tracked_files().await).await;
        assert!(count_rows(&batches) > 0);
    }

    #[rstest::rstest]
    #[case::index("list", "_indices")]
    #[case::blob("get_opts", ".lance")]
    // Advance the index listing retry delays without waiting on wall time.
    #[tokio::test(start_paused = true)]
    async fn test_tracked_files_branch_worker_error(
        #[case] method: &'static str,
        #[case] path: &'static str,
    ) {
        use crate::utils::test::FailingProxyStore;
        use lance_index::scalar::ScalarIndexParams;

        let dir = lance_core::utils::tempfile::TempStrDir::default();
        let mut root = write_n_fragment_managed_blob_dataset(dir.as_str(), 2).await;
        let mut branch = root.create_branch("exp", 1, None).await.unwrap();
        branch
            .create_index(
                &["id"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        let failures = Arc::new(FailingProxyStore::new());
        failures.fail_when(method, path, "file worker failed");
        failures.fail_after_n(
            "get_opts",
            "branches/exp.json",
            1,
            "unexpected final lookup",
        );
        let branch =
            branch.with_backend_wrappers([failures as Arc<dyn lance_io::storage::BackendWrapper>]);
        let mut stream = branch.tracked_files().await;
        let err = stream
            .by_ref()
            .try_for_each(|_| async { Ok(()) })
            .await
            .unwrap_err();
        assert!(err.to_string().contains("file worker failed"), "{err}");
        assert!(stream.next().await.is_none());
    }

    #[tokio::test]
    async fn test_tracked_files_deletion() {
        let uri = "memory://test_tracked_files_deletion";

        let mut ds = Dataset::write(make_simple_batch(), uri, None)
            .await
            .unwrap();
        ds.delete("id = 2").await.unwrap();

        let stream = ds.tracked_files().await;
        let batches = collect_rows(stream).await;

        let types: HashSet<String> = collect_column_values(&batches, "type")
            .into_iter()
            .collect();
        assert!(
            types.contains("deletion file"),
            "missing 'deletion file' rows after delete; got types: {:?}",
            types
        );
    }

    #[tokio::test]
    async fn test_tracked_files_transaction() {
        let uri = "memory://test_tracked_files_transaction";

        // Normal writes record transaction files by default.
        let mut ds = Dataset::write(make_simple_batch(), uri, None)
            .await
            .unwrap();
        ds.append(make_simple_batch(), None).await.unwrap();

        let stream = ds.tracked_files().await;
        let batches = collect_rows(stream).await;

        let types: HashSet<String> = collect_column_values(&batches, "type")
            .into_iter()
            .collect();
        assert!(
            types.contains("transaction file"),
            "expected 'transaction file' rows; got types: {:?}",
            types
        );
    }

    #[tokio::test]
    async fn test_tracked_files_index() {
        let uri = "memory://test_tracked_files_index";

        let mut ds = Dataset::write(some_batch(), uri, None).await.unwrap();
        let params = VectorIndexParams::ivf_pq(2, 8, 2, MetricType::L2, 5);
        ds.create_index(&["indexable"], IndexType::Vector, None, &params, true)
            .await
            .unwrap();

        let stream = ds.tracked_files().await;
        let batches = collect_rows(stream).await;

        let types: HashSet<String> = collect_column_values(&batches, "type")
            .into_iter()
            .collect();
        assert!(
            types.contains("index file"),
            "expected 'index file' rows after vector index creation; got types: {:?}",
            types
        );
    }

    fn collect_versions(batches: &[RecordBatch]) -> Vec<i64> {
        batches
            .iter()
            .flat_map(|b| {
                let col = b
                    .column_by_name("version")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<arrow_array::Int64Array>()
                    .unwrap();
                (0..col.len()).map(|i| col.value(i)).collect::<Vec<_>>()
            })
            .collect()
    }

    #[tokio::test]
    async fn test_tracked_files_min_version() {
        let uri = "memory://test_tracked_files_min_version";

        // Create 3 versions.
        let mut ds = Dataset::write(make_simple_batch(), uri, None)
            .await
            .unwrap();
        ds.append(make_simple_batch(), None).await.unwrap();
        ds.append(make_simple_batch(), None).await.unwrap();

        // Without filter: should have rows from versions 1, 2, 3.
        let stream = ds.tracked_files().await;
        let all_batches = collect_rows(stream).await;
        let all_versions: HashSet<i64> = collect_versions(&all_batches).into_iter().collect();
        assert!(all_versions.contains(&1));
        assert!(all_versions.contains(&2));
        assert!(all_versions.contains(&3));

        // With min_version=3: should only have version 3.
        let stream = ds
            .tracked_files_with_options(TrackedFilesOptions {
                min_version: Some(3),
                ..Default::default()
            })
            .await;
        let filtered_batches = collect_rows(stream).await;
        let filtered_versions: HashSet<i64> =
            collect_versions(&filtered_batches).into_iter().collect();
        assert_eq!(filtered_versions, HashSet::from([3]));

        // With min_version=2: should have versions 2 and 3.
        let stream = ds
            .tracked_files_with_options(TrackedFilesOptions {
                min_version: Some(2),
                ..Default::default()
            })
            .await;
        let filtered_batches = collect_rows(stream).await;
        let filtered_versions: HashSet<i64> =
            collect_versions(&filtered_batches).into_iter().collect();
        assert_eq!(filtered_versions, HashSet::from([2, 3]));
    }

    #[tokio::test]
    async fn test_tracked_files_progress() {
        let uri = "memory://test_tracked_files_progress";

        let mut ds = Dataset::write(make_simple_batch(), uri, None)
            .await
            .unwrap();
        ds.append(make_simple_batch(), None).await.unwrap();
        ds.append(make_simple_batch(), None).await.unwrap();

        let updates = Arc::new(std::sync::Mutex::new(Vec::new()));
        let updates_clone = updates.clone();

        let stream = ds
            .tracked_files_with_options(TrackedFilesOptions {
                progress: Some(Box::new(move |p| {
                    updates_clone.lock().unwrap().push(p);
                })),
                ..Default::default()
            })
            .await;
        // Consume the full stream to drive all tasks to completion.
        let _batches = collect_rows(stream).await;

        let updates = updates.lock().unwrap();
        // Should have exactly 3 progress updates (one per manifest).
        assert_eq!(updates.len(), 3, "expected 3 progress updates");
        // Processed counts should be monotonically increasing.
        for (i, u) in updates.iter().enumerate() {
            assert_eq!(u.manifests_processed, i + 1);
        }
        // The last update should know the total.
        let last = updates.last().unwrap();
        assert_eq!(last.manifests_total, Some(3));
    }

    fn make_multi_row_batch(rows: usize) -> impl arrow_array::RecordBatchReader {
        let schema = Arc::new(ArrowSchema::new(vec![Field::new(
            "id",
            DataType::Int32,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(0..rows as i32))],
        )
        .unwrap();
        RecordBatchIterator::new(vec![Ok(batch)], schema)
    }

    /// Multi-fragment scenario: write 6 rows split across 3 fragments, delete
    /// one row to produce a deletion file, then assert that every path
    /// `tracked_files` emits for the latest version actually exists in the
    /// `all_files` listing of the dataset directory.
    #[tokio::test]
    async fn test_tracked_files_paths_match_disk() {
        use crate::dataset::WriteParams;

        let uri = "memory://test_tracked_files_paths_match_disk";

        let write_params = WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        };
        let mut ds = Dataset::write(make_multi_row_batch(6), uri, Some(write_params))
            .await
            .unwrap();
        // Triggers a deletion file on one of the fragments.
        ds.delete("id = 1").await.unwrap();
        let latest_version = ds.version().version as i64;

        // Sanity-check the multi-fragment setup: 3 data files in the latest manifest.
        assert_eq!(
            ds.get_fragments().len(),
            3,
            "expected 3 fragments from max_rows_per_file=2 over 6 rows"
        );

        let tracked = collect_rows(ds.tracked_files().await).await;
        let all = collect_rows(ds.all_files().await).await;

        let all_paths: HashSet<String> = all
            .iter()
            .flat_map(|b| {
                let col = b
                    .column_by_name("path")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap();
                (0..col.len()).map(|i| col.value(i).to_string())
            })
            .collect();

        // Collect tracked paths grouped by type for the latest version only.
        let mut tracked_at_latest: HashMap<String, Vec<String>> = HashMap::new();
        for batch in &tracked {
            let versions = batch
                .column_by_name("version")
                .unwrap()
                .as_any()
                .downcast_ref::<arrow_array::Int64Array>()
                .unwrap();
            let paths = batch
                .column_by_name("path")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            let types = batch.column_by_name("type").unwrap();
            for i in 0..batch.num_rows() {
                if versions.value(i) == latest_version {
                    tracked_at_latest
                        .entry(dict_value_at(types.as_ref(), i))
                        .or_default()
                        .push(paths.value(i).to_string());
                }
            }
        }

        // Every file tracked at the latest version must exist on disk.
        for (file_type, paths) in &tracked_at_latest {
            for p in paths {
                assert!(
                    all_paths.contains(p),
                    "tracked {file_type} path {p:?} not present in all_files (got {all_paths:?})"
                );
            }
        }

        // The latest manifest references one manifest, 3 data files, and 1 deletion file.
        assert_eq!(
            tracked_at_latest.get("manifest").map(Vec::len),
            Some(1),
            "expected 1 manifest row at latest version"
        );
        assert_eq!(
            tracked_at_latest.get("data file").map(Vec::len),
            Some(3),
            "expected 3 data files at latest version"
        );
        assert_eq!(
            tracked_at_latest.get("deletion file").map(Vec::len),
            Some(1),
            "expected 1 deletion file at latest version"
        );

        // Path shapes are as documented (relative to base_uri, no leading slash).
        for p in tracked_at_latest.get("data file").unwrap() {
            assert!(
                p.starts_with("data/"),
                "data file path {p:?} should start with data/"
            );
        }
        let manifest_path = &tracked_at_latest.get("manifest").unwrap()[0];
        assert!(
            manifest_path.starts_with("_versions/") && manifest_path.ends_with(".manifest"),
            "manifest path {manifest_path:?} should match _versions/<n>.manifest"
        );
        let deletion_path = &tracked_at_latest.get("deletion file").unwrap()[0];
        assert!(
            deletion_path.starts_with("_deletions/"),
            "deletion path {deletion_path:?} should start with _deletions/"
        );
    }

    /// Each `DataFile` inside a fragment carries its own `base_id`; both the
    /// emitted `base_uri` and relative path must honor that base's layout.
    #[test]
    fn test_manifest_file_rows_per_file_base_id() {
        use lance_core::datatypes::{Field as LanceField, Schema as LanceSchema};
        use lance_io::utils::CachedFileSize;
        use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
        use lance_table::format::{
            BasePath, DataFile, DataStorageFormat, DeletionFile, DeletionFileType, Fragment,
            Manifest,
        };

        let schema = LanceSchema {
            fields: vec![LanceField::try_from(&Field::new("id", DataType::Int32, false)).unwrap()],
            metadata: Default::default(),
        };

        let mk_file = |path: &str, base_id: Option<u32>| DataFile {
            path: path.to_string(),
            fields: Arc::from(vec![0]),
            column_indices: Arc::from(Vec::<i32>::new()),
            file_major_version: 2,
            file_minor_version: 0,
            file_size_bytes: CachedFileSize::unknown(),
            file_metadata_size_bytes: None,
            base_id,
        };

        let fragment = Fragment {
            id: 0,
            files: vec![
                mk_file("a.lance", Some(1)),
                mk_file("b.lance", Some(2)),
                // No base_id -> falls back to the dataset base_uri.
                mk_file("c.lance", None),
            ],
            // An overlay's data file is reported like any other, and resolves
            // its own base_id.
            overlays: vec![DataOverlayFile {
                data_file: mk_file("d.lance", Some(1)),
                coverage: OverlayCoverage::Shared(Arc::new(Default::default())),
                committed_version: 1,
            }],
            // Deletion files also carry a base_id when they originate from a
            // shallow clone, and must resolve against base_paths too.
            deletion_file: Some(DeletionFile {
                read_version: 1,
                id: 7,
                file_type: DeletionFileType::Bitmap,
                num_deleted_rows: Some(1),
                base_id: Some(2),
                path: None,
                inline: None,
            }),
            row_id_meta: None,
            physical_rows: Some(3),
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        };

        let mut base_paths = HashMap::new();
        base_paths.insert(
            1,
            BasePath::new(1, "s3://bucket-a/root".to_string(), None, false),
        );
        base_paths.insert(
            2,
            BasePath::new(2, "s3://bucket-b/root".to_string(), None, true),
        );

        let manifest = Manifest::new(
            schema,
            Arc::new(vec![fragment]),
            DataStorageFormat::default(),
            base_paths,
        );

        let rows: Vec<_> =
            manifest_file_rows(&manifest, "memory://main", "_versions/1.manifest").collect();
        let by_path: HashMap<&str, &str> = rows
            .iter()
            .filter(|r| matches!(r.file_type, FileType::DataFile))
            .map(|r| (r.path.as_ref(), r.base_uri.as_ref()))
            .collect();

        assert_eq!(by_path.get("a.lance"), Some(&"s3://bucket-a/root"));
        assert_eq!(by_path.get("data/b.lance"), Some(&"s3://bucket-b/root"));
        assert_eq!(by_path.get("data/c.lance"), Some(&"memory://main"));
        assert_eq!(by_path.get("d.lance"), Some(&"s3://bucket-a/root"));

        let deletion = rows
            .iter()
            .find(|r| matches!(r.file_type, FileType::DeletionFile))
            .expect("deletion file row");
        assert_eq!(deletion.path.as_ref(), "_deletions/0-1-7.bin");
        assert_eq!(deletion.base_uri.as_ref(), "s3://bucket-b/root");
    }

    #[test]
    fn test_manifest_file_rows_excludes_inline_deletions_from_exact_size() {
        use lance_core::datatypes::{Field as LanceField, Schema as LanceSchema};
        use lance_io::utils::CachedFileSize;
        use lance_table::format::{
            DataFile, DataStorageFormat, DeletionFile, DeletionFileType, Fragment, Manifest,
        };

        let schema = LanceSchema {
            fields: vec![LanceField::try_from(&Field::new("id", DataType::Int32, false)).unwrap()],
            metadata: Default::default(),
        };
        let fragment = Fragment {
            id: 0,
            files: vec![DataFile {
                path: "data.lance".to_string(),
                fields: Arc::from(vec![0]),
                column_indices: Arc::from(Vec::<i32>::new()),
                file_major_version: 2,
                file_minor_version: 0,
                file_size_bytes: CachedFileSize::unknown(),
                file_metadata_size_bytes: None,
                base_id: None,
            }],
            deletion_file: Some(DeletionFile {
                read_version: 1,
                id: 7,
                file_type: DeletionFileType::Bitmap,
                num_deleted_rows: Some(1),
                base_id: None,
                path: None,
                inline: Some(bytes::Bytes::from_static(&[0])),
            }),
            physical_rows: Some(3),
            ..Fragment::new(0)
        };
        let manifest = Manifest::new(
            schema,
            Arc::new(vec![fragment]),
            DataStorageFormat::default(),
            HashMap::new(),
        );

        let mut rows = manifest_file_rows(&manifest, "memory://main", "_versions/1.manifest");
        let expected = rows.len();
        let row_types = rows.by_ref().map(|row| row.file_type).collect::<Vec<_>>();
        assert_eq!(expected, row_types.len());
        assert!(
            !row_types
                .iter()
                .any(|file_type| matches!(file_type, FileType::DeletionFile))
        );
        assert_eq!(
            row_types
                .iter()
                .filter(|file_type| matches!(file_type, FileType::DataFile))
                .count(),
            1
        );
    }

    #[tokio::test]
    async fn test_all_files_basic() {
        let uri = "memory://test_all_files_basic";
        let ds = Dataset::write(make_simple_batch(), uri, None)
            .await
            .unwrap();

        let stream = ds.all_files().await;
        let schema = stream.schema();
        let batches = collect_rows(stream).await;

        assert_eq!(schema.field(0).name(), "base_uri");
        assert_eq!(schema.field(1).name(), "path");
        assert_eq!(schema.field(2).name(), "size_bytes");
        assert_eq!(schema.field(3).name(), "last_modified");

        let n = count_rows(&batches);
        // A dataset always has at least a manifest and a data file.
        assert!(n >= 2, "expected at least 2 physical files, got {n}");

        // Verify sizes and timestamps are populated (non-zero).
        for batch in &batches {
            let sizes = batch
                .column_by_name("size_bytes")
                .unwrap()
                .as_any()
                .downcast_ref::<arrow_array::Int64Array>()
                .unwrap();
            for i in 0..sizes.len() {
                assert!(
                    sizes.value(i) > 0,
                    "size_bytes should be positive, got {}",
                    sizes.value(i)
                );
            }

            let ts = batch
                .column_by_name("last_modified")
                .unwrap()
                .as_any()
                .downcast_ref::<arrow_array::TimestampMicrosecondArray>()
                .unwrap();
            for i in 0..ts.len() {
                assert!(
                    ts.value(i) > 0,
                    "last_modified should be positive, got {}",
                    ts.value(i)
                );
            }
        }
    }

    #[tokio::test]
    async fn test_all_files_schema() {
        let uri = "memory://test_all_files_schema";
        let ds = Dataset::write(make_simple_batch(), uri, None)
            .await
            .unwrap();

        let stream = ds.all_files().await;
        let schema = stream.schema();

        assert_eq!(schema.fields().len(), 4);
        assert_eq!(schema.field(0).name(), "base_uri");
        assert!(matches!(
            schema.field(0).data_type(),
            DataType::Dictionary(_, _)
        ));
        assert_eq!(schema.field(1).name(), "path");
        assert_eq!(schema.field(1).data_type(), &DataType::Utf8);
        assert_eq!(schema.field(2).name(), "size_bytes");
        assert_eq!(schema.field(2).data_type(), &DataType::Int64);
        assert_eq!(schema.field(3).name(), "last_modified");
        assert!(matches!(
            schema.field(3).data_type(),
            DataType::Timestamp(TimeUnit::Microsecond, _)
        ));
    }

    #[tokio::test]
    async fn test_tracked_files_managed_blobs() {
        use crate::BlobArrayBuilder;
        use crate::dataset::WriteParams;
        use lance_arrow::{
            BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY, BLOB_INLINE_SIZE_THRESHOLD_META_KEY,
        };
        use lance_file::version::LanceFileVersion;

        let uri = "memory://test_tracked_files_managed_blobs";
        let blob_field = crate::blob_field("blob", true).with_metadata(HashMap::from([
            ("ARROW:extension:name".into(), "lance.blob.v2".into()),
            (BLOB_INLINE_SIZE_THRESHOLD_META_KEY.into(), "8".into()),
            (BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY.into(), "24".into()),
        ]));
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            blob_field,
        ]));

        // Two packed blobs (16B each -> 1 pack file), one dedicated blob (32B -> 1 file),
        // one inline blob (4B -> no blob file), one empty blob, and one null blob.
        let mut blobs = BlobArrayBuilder::new(6);
        blobs.push_bytes(vec![1u8; 16]).unwrap();
        blobs.push_bytes(vec![2u8; 16]).unwrap();
        blobs.push_bytes(vec![3u8; 32]).unwrap();
        blobs.push_bytes(vec![4u8; 4]).unwrap();
        blobs.push_empty().unwrap();
        blobs.push_null().unwrap();

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5, 6])),
                blobs.finish().unwrap(),
            ],
        )
        .unwrap();

        let ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            uri,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert!(ds.manifest.has_managed_blobs());

        let all = collect_rows(ds.all_files().await).await;
        let disk_blobs: HashSet<String> = all
            .iter()
            .flat_map(|b| {
                let col = b
                    .column_by_name("path")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap();
                (0..col.len())
                    .map(|i| col.value(i).to_string())
                    .filter(|p| p.ends_with(".blob"))
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(disk_blobs.len(), 2, "expected 1 pack + 1 dedicated .blob");

        let tracked = collect_rows(ds.tracked_files().await).await;
        let mut tracked_blobs = Vec::new();
        for batch in &tracked {
            let paths = batch
                .column_by_name("path")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            let types = batch.column_by_name("type").unwrap();
            for i in 0..batch.num_rows() {
                if dict_value_at(types.as_ref(), i) == "blob file" {
                    tracked_blobs.push(paths.value(i).to_string());
                }
            }
        }
        assert_eq!(
            tracked_blobs.len(),
            disk_blobs.len(),
            "expected one deduplicated tracked blob row per .blob file, got {tracked_blobs:?}"
        );
        let tracked_blob_set: HashSet<String> = tracked_blobs.into_iter().collect();
        assert_eq!(tracked_blob_set, disk_blobs);
        assert!(
            tracked_blob_set
                .iter()
                .all(|p| p.starts_with("_blobs/") && p.ends_with(".blob")),
            "expected managed blob paths under _blobs/, got {tracked_blob_set:?}"
        );
    }

    fn collect_blob_rows(batches: &[RecordBatch]) -> Vec<(i64, String, String)> {
        let mut rows = Vec::new();
        for batch in batches {
            let versions = batch
                .column_by_name("version")
                .unwrap()
                .as_any()
                .downcast_ref::<arrow_array::Int64Array>()
                .unwrap();
            let base_uris = batch.column_by_name("base_uri").unwrap();
            let paths = batch
                .column_by_name("path")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            let types = batch.column_by_name("type").unwrap();
            for i in 0..batch.num_rows() {
                if dict_value_at(types.as_ref(), i) == "blob file" {
                    rows.push((
                        versions.value(i),
                        dict_value_at(base_uris.as_ref(), i),
                        paths.value(i).to_string(),
                    ));
                }
            }
        }
        rows
    }

    fn collect_disk_blob_paths(batches: &[RecordBatch]) -> HashSet<String> {
        batches
            .iter()
            .flat_map(|b| {
                let col = b
                    .column_by_name("path")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap();
                (0..col.len())
                    .map(|i| col.value(i).to_string())
                    .filter(|p| p.ends_with(".blob"))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    #[tokio::test]
    async fn test_tracked_files_unmanaged_sidecar_blobs() {
        use crate::BlobArrayBuilder;
        use crate::dataset::WriteParams;
        use lance_arrow::{
            BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY, BLOB_INLINE_SIZE_THRESHOLD_META_KEY,
        };
        use lance_file::version::LanceFileVersion;

        let uri = "memory://test_tracked_files_unmanaged_sidecar_blobs";
        let blob_field = crate::blob_field("blob", true).with_metadata(HashMap::from([
            ("ARROW:extension:name".into(), "lance.blob.v2".into()),
            (BLOB_INLINE_SIZE_THRESHOLD_META_KEY.into(), "8".into()),
            (BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY.into(), "24".into()),
        ]));
        let schema = Arc::new(ArrowSchema::new_with_metadata(
            vec![Field::new("id", DataType::Int32, false), blob_field],
            HashMap::from([(
                lance_table::feature_flags::MANAGED_BLOBS_META_KEY.to_string(),
                "false".to_string(),
            )]),
        ));

        // 4 rows across 2 fragments: fragment 0 has 2 packed blobs (1 sidecar),
        // fragment 1 has 1 dedicated blob (1 sidecar) + 1 inline blob (0 sidecars).
        let mut blobs = BlobArrayBuilder::new(4);
        blobs.push_bytes(vec![1u8; 16]).unwrap();
        blobs.push_bytes(vec![2u8; 16]).unwrap();
        blobs.push_bytes(vec![3u8; 32]).unwrap();
        blobs.push_bytes(vec![4u8; 4]).unwrap();

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
                blobs.finish().unwrap(),
            ],
        )
        .unwrap();

        let ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            uri,
            Some(WriteParams {
                max_rows_per_file: 2,
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert!(!ds.manifest.has_managed_blobs());
        assert_eq!(ds.get_fragments().len(), 2);

        let disk_blobs = collect_disk_blob_paths(&collect_rows(ds.all_files().await).await);
        assert_eq!(disk_blobs.len(), 2, "expected 2 sidecar .blob files");

        let tracked_rows = collect_blob_rows(&collect_rows(ds.tracked_files().await).await);
        assert_eq!(tracked_rows.len(), disk_blobs.len());
        let tracked_paths: HashSet<String> = tracked_rows.into_iter().map(|(_, _, p)| p).collect();
        assert_eq!(tracked_paths, disk_blobs);
        assert!(
            tracked_paths
                .iter()
                .all(|p| p.starts_with("data/") && p.ends_with(".blob")),
            "expected sidecar paths under data/, got {tracked_paths:?}"
        );
    }

    #[tokio::test]
    async fn test_tracked_files_nested_and_external_blobs() {
        use crate::BlobArrayBuilder;
        use crate::dataset::WriteParams;
        use arrow_array::{ListArray, StructArray};
        use arrow_buffer::{NullBuffer, OffsetBuffer};
        use lance_arrow::{
            BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY, BLOB_INLINE_SIZE_THRESHOLD_META_KEY,
        };
        use lance_file::version::LanceFileVersion;

        let uri = "memory://test_tracked_files_nested_and_external_blobs";
        let blob_meta = HashMap::from([
            ("ARROW:extension:name".into(), "lance.blob.v2".into()),
            (BLOB_INLINE_SIZE_THRESHOLD_META_KEY.into(), "8".into()),
            (BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY.into(), "24".into()),
        ]);
        let struct_blob_field =
            Arc::new(crate::blob_field("inner", true).with_metadata(blob_meta.clone()));
        let list_item_field = Arc::new(crate::blob_field("item", true).with_metadata(blob_meta));
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "wrapped",
                DataType::Struct(vec![struct_blob_field.clone()].into()),
                true,
            ),
            Field::new("items", DataType::List(list_item_field.clone()), true),
        ]));

        // Row 0: struct has dedicated blob (32B), list has [packed 16B, external URI].
        // Row 1: struct is NULL (must suppress child), list is empty.
        // Row 2: struct has inline blob (4B), list is NULL.
        let mut struct_blobs = BlobArrayBuilder::new(3);
        struct_blobs.push_bytes(vec![1u8; 32]).unwrap();
        struct_blobs.push_bytes(vec![9u8; 32]).unwrap();
        struct_blobs.push_bytes(vec![2u8; 4]).unwrap();
        let wrapped = StructArray::new(
            vec![struct_blob_field].into(),
            vec![struct_blobs.finish().unwrap()],
            Some(NullBuffer::from(vec![true, false, true])),
        );

        let mut list_blobs = BlobArrayBuilder::new(2);
        list_blobs.push_bytes(vec![3u8; 16]).unwrap();
        list_blobs
            .push_uri("s3://external-bucket/object.bin")
            .unwrap();
        let items = ListArray::new(
            list_item_field,
            OffsetBuffer::new(vec![0i32, 2, 2, 2].into()),
            list_blobs.finish().unwrap(),
            Some(NullBuffer::from(vec![true, true, false])),
        );

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(wrapped),
                Arc::new(items),
            ],
        )
        .unwrap();

        let ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            uri,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                allow_external_blob_outside_bases: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let disk_blobs = collect_disk_blob_paths(&collect_rows(ds.all_files().await).await);
        assert_eq!(
            disk_blobs.len(),
            2,
            "expected 2 managed .blob files on disk"
        );

        let tracked_rows = collect_blob_rows(&collect_rows(ds.tracked_files().await).await);
        assert_eq!(tracked_rows.len(), disk_blobs.len());
        let tracked_paths: HashSet<String> = tracked_rows.into_iter().map(|(_, _, p)| p).collect();
        assert_eq!(tracked_paths, disk_blobs);
        assert!(
            !tracked_paths.iter().any(|p| p.contains("external-bucket")),
            "external blob URIs should not be emitted as tracked blob files"
        );
    }

    #[tokio::test]
    async fn test_tracked_files_blobs_versions_delete_and_drop_column() {
        use crate::BlobArrayBuilder;
        use crate::dataset::WriteParams;
        use lance_arrow::{
            BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY, BLOB_INLINE_SIZE_THRESHOLD_META_KEY,
        };
        use lance_file::version::LanceFileVersion;

        let uri = "memory://test_tracked_files_blobs_versions_delete_and_drop_column";
        let blob_field = crate::blob_field("blob", true).with_metadata(HashMap::from([
            ("ARROW:extension:name".into(), "lance.blob.v2".into()),
            (BLOB_INLINE_SIZE_THRESHOLD_META_KEY.into(), "8".into()),
            (BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY.into(), "24".into()),
        ]));
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            blob_field,
        ]));

        let mut blobs = BlobArrayBuilder::new(2);
        blobs.push_bytes(vec![1u8; 16]).unwrap();
        blobs.push_bytes(vec![2u8; 32]).unwrap();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                blobs.finish().unwrap(),
            ],
        )
        .unwrap();

        // Version 1: 2 managed blob files.
        let mut ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            uri,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        // Version 2: soft-delete row 2; deletion vector does not release blob payloads.
        ds.delete("id = 2").await.unwrap();
        // Version 3: drop the blob column; v3 no longer tracks blob files.
        ds.drop_columns(&["blob"]).await.unwrap();

        let rows = collect_blob_rows(&collect_rows(ds.tracked_files().await).await);
        let mut by_version: HashMap<i64, HashSet<String>> = HashMap::new();
        for (v, _, p) in rows {
            by_version.entry(v).or_default().insert(p);
        }
        assert_eq!(by_version.get(&1).map(HashSet::len), Some(2));
        assert_eq!(by_version.get(&2), by_version.get(&1));
        assert!(!by_version.contains_key(&3));

        // Verify min_version filtering skips version 1's blob rows.
        let filtered = collect_blob_rows(
            &collect_rows(
                ds.tracked_files_with_options(TrackedFilesOptions {
                    min_version: Some(2),
                    ..Default::default()
                })
                .await,
            )
            .await,
        );
        let filtered_versions: HashSet<i64> = filtered.iter().map(|(v, _, _)| *v).collect();
        assert_eq!(filtered_versions, HashSet::from([2]));
        assert_eq!(filtered.len(), 2);
    }

    #[tokio::test]
    async fn test_tracked_files_blobs_shallow_clone() {
        use crate::BlobArrayBuilder;
        use crate::dataset::WriteParams;
        use lance_arrow::{
            BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY, BLOB_INLINE_SIZE_THRESHOLD_META_KEY,
        };
        use lance_core::utils::tempfile::TempStrDir;
        use lance_file::version::LanceFileVersion;

        let source_dir = TempStrDir::default();
        let clone_dir = TempStrDir::default();
        let blob_field = crate::blob_field("blob", true).with_metadata(HashMap::from([
            ("ARROW:extension:name".into(), "lance.blob.v2".into()),
            (BLOB_INLINE_SIZE_THRESHOLD_META_KEY.into(), "8".into()),
            (BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY.into(), "24".into()),
        ]));
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            blob_field,
        ]));

        let make_batch = |id: i32, byte: u8| {
            let mut blobs = BlobArrayBuilder::new(1);
            blobs.push_bytes(vec![byte; 32]).unwrap();
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![id])),
                    blobs.finish().unwrap(),
                ],
            )
            .unwrap();
            RecordBatchIterator::new(vec![Ok(batch)], schema.clone())
        };

        let mut source = Dataset::write(
            make_batch(1, 1),
            source_dir.as_str(),
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let source_blobs = collect_disk_blob_paths(&collect_rows(source.all_files().await).await);
        assert_eq!(source_blobs.len(), 1);

        let mut cloned = source
            .shallow_clone(clone_dir.as_str(), 1u64, None)
            .await
            .unwrap();
        cloned.append(make_batch(2, 2), None).await.unwrap();
        let clone_own_blobs =
            collect_disk_blob_paths(&collect_rows(cloned.all_files().await).await);
        assert_eq!(clone_own_blobs.len(), 1);

        let rows = collect_blob_rows(&collect_rows(cloned.tracked_files().await).await);
        // Version 1 of clone references source's blob under source's base_uri;
        // Version 2 references both source's blob (under source's base_uri) and
        // clone's newly appended blob (under clone's base_uri).
        let v2_rows: HashSet<(String, String)> = rows
            .iter()
            .filter(|(v, _, _)| *v == 2)
            .map(|(_, base_uri, path)| (base_uri.clone(), path.clone()))
            .collect();
        let source_base_uri = cloned
            .manifest
            .base_paths
            .values()
            .next()
            .expect("shallow clone should record parent base_path")
            .path
            .clone();
        let expected_v2: HashSet<(String, String)> = source_blobs
            .into_iter()
            .map(|p| (source_base_uri.clone(), p))
            .chain(
                clone_own_blobs
                    .into_iter()
                    .map(|p| (cloned.uri().to_string(), p)),
            )
            .collect();
        assert_eq!(v2_rows, expected_v2);
    }

    #[tokio::test]
    async fn test_tracked_files_legacy_blob_v1() {
        use crate::dataset::WriteParams;
        use arrow_array::LargeBinaryArray;
        use lance_arrow::BLOB_META_KEY;
        use lance_file::version::LanceFileVersion;

        let uri = "memory://test_tracked_files_legacy_blob_v1";
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("blob", DataType::LargeBinary, true).with_metadata(HashMap::from([(
                BLOB_META_KEY.to_string(),
                "true".to_string(),
            )])),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(LargeBinaryArray::from_opt_vec(vec![
                    Some(b"legacy blob payload".as_slice()),
                    None,
                ])),
            ],
        )
        .unwrap();

        let ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            uri,
            Some(WriteParams {
                data_storage_version: Some(LanceFileVersion::V2_1),
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let tracked = collect_rows(ds.tracked_files().await).await;
        let blob_rows = collect_blob_rows(&tracked);
        assert!(
            blob_rows.is_empty(),
            "legacy Blob v1 stores payloads inside data files, expected 0 blob file rows, got {blob_rows:?}"
        );
    }

    #[derive(Debug)]
    struct BlockingFileState {
        blocked_substrs: Vec<String>,
        entered: std::sync::atomic::AtomicBool,
        active: std::sync::atomic::AtomicUsize,
        entered_notify: tokio::sync::Notify,
        dropped_notify: tokio::sync::Notify,
        released: std::sync::atomic::AtomicBool,
        release_notify: tokio::sync::Notify,
        read_paths: std::sync::Mutex<Vec<String>>,
    }

    impl BlockingFileState {
        fn new(blocked_substrs: Vec<String>) -> Arc<Self> {
            Arc::new(Self {
                blocked_substrs,
                entered: std::sync::atomic::AtomicBool::new(false),
                active: std::sync::atomic::AtomicUsize::new(0),
                entered_notify: tokio::sync::Notify::new(),
                dropped_notify: tokio::sync::Notify::new(),
                released: std::sync::atomic::AtomicBool::new(false),
                release_notify: tokio::sync::Notify::new(),
                read_paths: std::sync::Mutex::new(Vec::new()),
            })
        }

        async fn on_read(&self, location: &lance_io::storage::Path) {
            use std::sync::atomic::Ordering;

            let path = location.as_ref().to_string();
            self.read_paths.lock().unwrap().push(path.clone());
            if !self.blocked_substrs.iter().any(|s| path.contains(s)) {
                return;
            }
            struct ActiveGuard<'a>(&'a BlockingFileState);
            impl Drop for ActiveGuard<'_> {
                fn drop(&mut self) {
                    self.0.active.fetch_sub(1, Ordering::AcqRel);
                    self.0.dropped_notify.notify_waiters();
                }
            }
            self.active.fetch_add(1, Ordering::AcqRel);
            let _guard = ActiveGuard(self);
            self.entered.store(true, Ordering::Release);
            self.entered_notify.notify_waiters();
            loop {
                let notified = self.release_notify.notified();
                if self.released.load(Ordering::Acquire) {
                    return;
                }
                notified.await;
            }
        }

        fn release(&self) {
            use std::sync::atomic::Ordering;
            self.released.store(true, Ordering::Release);
            self.release_notify.notify_waiters();
        }

        async fn wait_entered(&self) {
            use std::sync::atomic::Ordering;
            loop {
                let notified = self.entered_notify.notified();
                if self.entered.load(Ordering::Acquire) {
                    return;
                }
                notified.await;
            }
        }

        async fn wait_all_finished(&self) {
            use std::sync::atomic::Ordering;
            loop {
                let notified = self.dropped_notify.notified();
                if self.active.load(Ordering::Acquire) == 0 {
                    return;
                }
                notified.await;
            }
        }
    }

    #[derive(Debug)]
    struct BlockingFileStore {
        inner: Arc<dyn lance_io::storage::StorageBackend>,
        state: Arc<BlockingFileState>,
    }

    impl std::fmt::Display for BlockingFileStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "BlockingFileStore({})", self.inner)
        }
    }

    #[lance_derive::async_trait]
    impl lance_io::storage::StorageBackend for BlockingFileStore {
        async fn put_opts(
            &self,
            location: &lance_io::storage::Path,
            payload: lance_io::storage::PutPayload,
            opts: lance_io::storage::PutOptions,
        ) -> lance_io::storage::Result<lance_io::storage::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &lance_io::storage::Path,
            opts: lance_io::storage::PutMultipartOptions,
        ) -> lance_io::storage::Result<Box<dyn lance_io::storage::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &lance_io::storage::Path,
            options: lance_io::storage::GetOptions,
        ) -> lance_io::storage::Result<lance_io::storage::GetResult> {
            if !options.head {
                self.state.on_read(location).await;
            }
            self.inner.get_opts(location, options).await
        }

        async fn get_ranges(
            &self,
            location: &lance_io::storage::Path,
            ranges: &[std::ops::Range<u64>],
        ) -> lance_io::storage::Result<Vec<bytes::Bytes>> {
            self.state.on_read(location).await;
            self.inner.get_ranges(location, ranges).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                lance_io::storage::Result<lance_io::storage::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, lance_io::storage::Result<lance_io::storage::Path>>
        {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&lance_io::storage::Path>,
        ) -> futures::stream::BoxStream<
            'static,
            lance_io::storage::Result<lance_io::storage::ObjectMeta>,
        > {
            self.inner.list(prefix)
        }

        fn list_with_offset(
            &self,
            prefix: Option<&lance_io::storage::Path>,
            offset: &lance_io::storage::Path,
        ) -> futures::stream::BoxStream<
            'static,
            lance_io::storage::Result<lance_io::storage::ObjectMeta>,
        > {
            self.inner.list_with_offset(prefix, offset)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&lance_io::storage::Path>,
        ) -> lance_io::storage::Result<lance_io::storage::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn list_paginated(
            &self,
            prefix: Option<&str>,
            options: lance_io::storage::PaginatedListOptions,
        ) -> lance_io::storage::Result<lance_io::storage::PaginatedListResult> {
            self.inner.list_paginated(prefix, options).await
        }

        async fn copy_opts(
            &self,
            from: &lance_io::storage::Path,
            to: &lance_io::storage::Path,
            opts: lance_io::storage::CopyOptions,
        ) -> lance_io::storage::Result<()> {
            self.inner.copy_opts(from, to, opts).await
        }

        async fn rename_opts(
            &self,
            from: &lance_io::storage::Path,
            to: &lance_io::storage::Path,
            opts: lance_io::storage::RenameOptions,
        ) -> lance_io::storage::Result<()> {
            self.inner.rename_opts(from, to, opts).await
        }
    }

    #[derive(Debug)]
    struct BlockingFileWrapper(Arc<BlockingFileState>);

    impl lance_io::storage::BackendWrapper for BlockingFileWrapper {
        fn wrap(
            &self,
            _store_prefix: &str,
            original: Arc<dyn lance_io::storage::StorageBackend>,
        ) -> Arc<dyn lance_io::storage::StorageBackend> {
            Arc::new(BlockingFileStore {
                inner: original,
                state: self.0.clone(),
            })
        }
    }

    async fn write_n_fragment_managed_blob_dataset(dir: &str, num_fragments: usize) -> Dataset {
        use crate::BlobArrayBuilder;
        use crate::dataset::WriteParams;
        use lance_arrow::{
            BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY, BLOB_INLINE_SIZE_THRESHOLD_META_KEY,
        };
        use lance_file::version::LanceFileVersion;

        let blob_field = crate::blob_field("blob", true).with_metadata(HashMap::from([
            ("ARROW:extension:name".into(), "lance.blob.v2".into()),
            (BLOB_INLINE_SIZE_THRESHOLD_META_KEY.into(), "8".into()),
            (BLOB_DEDICATED_SIZE_THRESHOLD_META_KEY.into(), "24".into()),
        ]));
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            blob_field,
        ]));
        let mut blobs = BlobArrayBuilder::new(num_fragments);
        for i in 0..num_fragments {
            blobs
                .push_bytes(vec![(i as u8).wrapping_add(1); 32])
                .unwrap();
        }
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..num_fragments as i32)),
                blobs.finish().unwrap(),
            ],
        )
        .unwrap();
        let ds = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            dir,
            Some(WriteParams {
                max_rows_per_file: 1,
                data_storage_version: Some(LanceFileVersion::V2_2),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(ds.get_fragments().len(), num_fragments);
        ds
    }

    /// Holding later fragments' descriptor files open must not prevent an
    /// earlier fragment's blob file row from streaming out, and dropping the
    /// `tracked_files()` stream must stop the scanner so queued columns never
    /// start even after the blocked reads are released.
    #[tokio::test]
    async fn test_tracked_files_blobs_early_delivery_and_cancellation() {
        use crate::dataset::{ReadParams, builder::DatasetBuilder};
        use lance_core::utils::tempfile::TempStrDir;
        use lance_io::storage::StorageParams;
        use std::sync::atomic::Ordering;
        use std::time::Duration;

        // Fix io_parallelism = 2 with 4 fragments: fragment 0 runs unblocked,
        // fragments 1..=2 fill both concurrency slots and stay blocked, and
        // fragment 3 stays queued behind them.
        const PARALLELISM: usize = 2;
        let dir = TempStrDir::default();
        let ds = write_n_fragment_managed_blob_dataset(dir.as_str(), PARALLELISM + 2).await;
        let blocked_files: Vec<String> = ds.manifest.fragments[1..=PARALLELISM]
            .iter()
            .map(|f| f.files[0].path.clone())
            .collect();
        let queued_file = ds.manifest.fragments[PARALLELISM + 1].files[0].path.clone();

        // Discover fragment 0's blob URI so we can confirm the early delivery came from it.
        let blob_field_id = ds.schema().field("blob").unwrap().id;
        let ctx = FragmentReadContext::from_manifest(
            Arc::new(ds.table_state.to_storage()),
            ds.manifest.clone(),
        );
        let f0_refs = column_blob_references(
            &ctx,
            &ds.manifest.fragments[0],
            &ds.manifest.fragments[0].files[0],
            blob_field_id,
        )
        .await
        .unwrap();
        let f0_blob_uri = f0_refs.managed[0].1.clone();
        drop(ds);

        let block_state = BlockingFileState::new(blocked_files);
        let wrapped = DatasetBuilder::from_uri(dir.as_str())
            .with_read_params(ReadParams {
                store_params: Some(StorageParams {
                    io_parallelism: Some(PARALLELISM),
                    backend_wrappers: vec![Arc::new(BlockingFileWrapper(block_state.clone()))],
                    ..Default::default()
                }),
                ..Default::default()
            })
            .load()
            .await
            .unwrap();
        assert_eq!(wrapped.table_state.storage.io_parallelism(), PARALLELISM);

        let mut stream = wrapped.tracked_files().await;

        // Fragment 0 delivers its blob file row while fragments 1..=p are held open.
        let mut early_blob_path = None;
        tokio::time::timeout(Duration::from_secs(5), async {
            while let Some(batch) = stream.next().await {
                let batch = batch.unwrap();
                let blobs = collect_blob_rows(&[batch]);
                if let Some((_, _, path)) = blobs.into_iter().next() {
                    early_blob_path = Some(path);
                    break;
                }
            }
        })
        .await
        .expect("timed out waiting for early blob row while later columns are held open");

        tokio::time::timeout(Duration::from_secs(5), block_state.wait_entered())
            .await
            .expect("expected blocked column reads to be in flight");

        assert_eq!(
            early_blob_path.as_deref(),
            Some(f0_blob_uri.as_str()),
            "early row must come from unblocked fragment 0 while later fragments are held open"
        );
        assert!(
            block_state.active.load(Ordering::Acquire) > 0,
            "blocked fragment reads should still be held open before dropping the stream"
        );

        // Drop the stream so BlobScanner cancels on tx.closed(), then release
        // the already-dispatched ScanScheduler RPCs and confirm the queued
        // trailing fragment is never read.
        drop(stream);
        tokio::time::sleep(Duration::from_millis(50)).await;
        block_state.release();
        tokio::time::timeout(Duration::from_secs(5), block_state.wait_all_finished())
            .await
            .expect("released RPCs should finish cleanly");
        tokio::time::sleep(Duration::from_millis(50)).await;

        let read_paths = block_state.read_paths.lock().unwrap();
        assert!(
            !read_paths.iter().any(|p| p.contains(&queued_file)),
            "queued fragment ({queued_file}) should never be read after dropping stream"
        );
    }

    /// With bounded concurrency, dropping the receiver while column 1 is held
    /// open must stop `emit_manifest_blob_files` immediately (without waiting
    /// for column 1's blocked read) and never start reading column 2.
    #[tokio::test]
    async fn test_emit_manifest_blob_files_cancels_remaining_columns() {
        use crate::dataset::{ReadParams, builder::DatasetBuilder};
        use lance_core::utils::tempfile::TempStrDir;
        use lance_io::storage::StorageParams;
        use std::time::Duration;

        let dir = TempStrDir::default();
        let ds = write_n_fragment_managed_blob_dataset(dir.as_str(), 3).await;
        let f1_path = ds.manifest.fragments[1].files[0].path.clone();
        let f2_path = ds.manifest.fragments[2].files[0].path.clone();
        drop(ds);

        let block_state = BlockingFileState::new(vec![f1_path]);
        let wrapped = DatasetBuilder::from_uri(dir.as_str())
            .with_read_params(ReadParams {
                store_params: Some(StorageParams {
                    backend_wrappers: vec![Arc::new(BlockingFileWrapper(block_state.clone()))],
                    ..Default::default()
                }),
                ..Default::default()
            })
            .load()
            .await
            .unwrap();

        let (tx, mut rx) = tokio::sync::mpsc::channel(4);
        let manifest = wrapped.manifest.clone();
        let uri = wrapped.uri().to_string();
        let storage = Arc::new(wrapped.table_state.to_storage());
        let task = tokio::spawn(async move {
            let mut cache = BlobColumnCache::new();
            emit_manifest_blob_files(&manifest, &uri, &storage, 1, &mut cache, &tx).await
        });

        // Fragment 0 delivers immediately while fragment 1 blocks.
        let first_batch = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("timed out waiting for fragment 0 blob batch")
            .expect("expected blob batch from fragment 0")
            .unwrap();
        assert_eq!(collect_blob_rows(&[first_batch]).len(), 1);

        tokio::time::timeout(Duration::from_secs(5), block_state.wait_entered())
            .await
            .expect("expected fragment 1 read to block");

        // Close receiver while fragment 1 is still held open: emit_manifest_blob_files
        // must stop and return Ok(false) immediately without waiting for release().
        drop(rx);
        let completed = tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .expect("emit_manifest_blob_files did not stop on receiver close")
            .unwrap()
            .unwrap();
        assert!(!completed, "expected Ok(false) on receiver cancellation");

        // Release the already-dispatched ScanScheduler RPC cleanly and verify
        // fragment 2 was never started.
        block_state.release();
        tokio::time::timeout(Duration::from_secs(5), block_state.wait_all_finished())
            .await
            .expect("released RPC should finish cleanly");

        let read_paths = block_state.read_paths.lock().unwrap();
        assert!(
            !read_paths.iter().any(|p| p.contains(&f2_path)),
            "fragment 2 ({f2_path}) should never be read after cancellation; reads: {read_paths:?}"
        );
    }

    #[tokio::test]
    async fn test_blob_column_cache_bounded_eviction_and_rescan() {
        use lance_core::utils::tempfile::TempStrDir;

        let dir = TempStrDir::default();
        let ds = write_n_fragment_managed_blob_dataset(dir.as_str(), 3).await;
        let expected_blobs = collect_disk_blob_paths(&collect_rows(ds.all_files().await).await);
        assert_eq!(expected_blobs.len(), 3);

        let storage = Arc::new(ds.table_state.to_storage());
        let uri = ds.uri().to_string();

        // Measure the size of a single cached column entry so we can pick a cap
        // that fits at most 1 entry and forces FIFO eviction across 3 fragments.
        let mut probe_cache = BlobColumnCache::new();
        let (tx, mut rx) = tokio::sync::mpsc::channel(16);
        assert!(
            emit_manifest_blob_files(&ds.manifest, &uri, &storage, 1, &mut probe_cache, &tx)
                .await
                .unwrap()
        );
        drop(tx);
        while rx.recv().await.is_some() {}
        assert_eq!(probe_cache.len(), 3);
        let one_entry_budget = probe_cache.current_bytes() / 2;

        // With a cap holding at most 1 entry, emitting across all 3 fragments
        // evicts older entries and keeps cache memory strictly bounded.
        let mut bounded_cache = BlobColumnCache::with_max_bytes(one_entry_budget);
        for _ in 0..2 {
            let (tx, mut rx) = tokio::sync::mpsc::channel(16);
            assert!(
                emit_manifest_blob_files(&ds.manifest, &uri, &storage, 2, &mut bounded_cache, &tx)
                    .await
                    .unwrap()
            );
            drop(tx);
            let mut batches = Vec::new();
            while let Some(batch) = rx.recv().await {
                let batch = batch.unwrap();
                assert!(batch.num_rows() <= BATCH_SIZE);
                batches.push(batch);
            }
            let got: HashSet<String> = collect_blob_rows(&batches)
                .into_iter()
                .map(|(_, _, p)| p)
                .collect();
            assert_eq!(got, expected_blobs);
            assert!(bounded_cache.current_bytes() <= one_entry_budget);
            assert!(
                bounded_cache.len() < 3,
                "expected FIFO eviction under bounded budget, got {} cached entries",
                bounded_cache.len()
            );
        }

        // An entry larger than max_bytes must still stream out without being cached.
        let mut tiny_cache = BlobColumnCache::with_max_bytes(1);
        let (tx, mut rx) = tokio::sync::mpsc::channel(16);
        assert!(
            emit_manifest_blob_files(&ds.manifest, &uri, &storage, 2, &mut tiny_cache, &tx)
                .await
                .unwrap()
        );
        drop(tx);
        let mut batches = Vec::new();
        while let Some(batch) = rx.recv().await {
            batches.push(batch.unwrap());
        }
        let got: HashSet<String> = collect_blob_rows(&batches)
            .into_iter()
            .map(|(_, _, p)| p)
            .collect();
        assert_eq!(got, expected_blobs);
        assert_eq!(tiny_cache.len(), 0);
        assert_eq!(tiny_cache.current_bytes(), 0);
    }
}
