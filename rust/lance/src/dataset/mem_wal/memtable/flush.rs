// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! MemTable flush to persistent storage.

mod recovery;

use std::any::Any;
use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::RecordBatch;
use bytes::Bytes;
use datafusion::physical_plan::SendableRecordBatchStream;
use lance_core::cache::LanceCache;
use lance_core::memory::{ObservedOperation, OperationScope, StageReporter};
use lance_core::utils::deletion::DeletionVector;
use lance_core::utils::tokio::{get_num_compute_intensive_cpus, spawn_cpu};
use lance_core::{Error, Result};
use lance_datafusion::utils::StreamingWriteSource;
use lance_file::version::ConcreteFileVersion;
use lance_file::writer::FileWriterOptions;
use lance_index::mem_wal::{ShardManifest, SsTable};
use lance_index::progress::{IndexBuildProgress, noop_progress};
use lance_io::object_store::{ObjectStore, ObjectStoreParams};
use lance_table::format::IndexMetadata;
use lance_table::io::commit::{CommitError, write_manifest_file_to_path};
use lance_table::io::deletion::write_deletion_file;
use object_store::path::Path;
use roaring::RoaringBitmap;
use tokio::sync::{OnceCell, watch};
use tracing::{debug, info, instrument, warn};
use uuid::Uuid;

use super::super::index::{FlushContext, FlushOutcome, GenerationWrite, IndexStore, MemIndexSpec};
use super::super::memtable::MemTable;
use crate::Dataset;
use crate::dataset::blob::prepared_sidecar_bytes;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::mem_wal::manifest::ShardManifestStore;
use crate::dataset::mem_wal::nested_btree::NestedBTree;
use crate::dataset::mem_wal::scanner::SsTableWarmer;
use crate::dataset::mem_wal::scanner::exec::{compute_pk_hash, validate_pk_types};
use crate::dataset::mem_wal::util::{
    derived_store_params, generate_random_hash, shard_base_path, sstable_path,
};
use crate::dataset::write::InsertBuilder;
use crate::index::CreateIndexBuilder;
use crate::index::memory_progress::observing_progress;
use crate::session::Session;

#[derive(Debug, Clone)]
pub struct FlushResult {
    pub sstable: SsTable,
    pub rows_flushed: usize,
    pub covered_wal_entry_position: u64,
}

/// Build the within-generation deletion vector for forward-written flush data.
///
/// `batches` are in on-disk (insert) order, so the newest version of each
/// primary key is at the largest offset: the last occurrence of a PK hash is
/// kept and every earlier occurrence is marked deleted. Keys are hashed
/// (collisions accepted, consistent with the read path).
fn compute_dedup_deletions(batches: &[RecordBatch], pk_indices: &[usize]) -> RoaringBitmap {
    let mut deleted = RoaringBitmap::new();
    let mut latest: HashMap<u64, u32> = HashMap::new();
    let mut offset: u32 = 0;
    for batch in batches {
        for row in 0..batch.num_rows() {
            let pk_hash = compute_pk_hash(batch, pk_indices, row);
            if let Some(previous) = latest.insert(pk_hash, offset) {
                // An earlier (older) occurrence of this PK is now superseded.
                deleted.insert(previous);
            }
            offset += 1;
        }
    }
    deleted
}

pub struct MemTableFlusher {
    /// The store and path of the MemWAL root.
    object_store: Arc<ObjectStore>,
    base_path: Path,
    /// URI of `base_path`. Without `base_dataset` it is also the base table's
    /// URI: a detached writer's MemWAL root is the table root.
    base_uri: String,
    /// The original base dataset, when opened through `Dataset::mem_wal_writer`.
    /// Detached writers resolve their supplied URI instead.
    base_dataset: Option<Dataset>,
    /// The MemWAL's `dir_id`; generations are written under its directory.
    dir_id: String,
    shard_id: Uuid,
    manifest_store: Arc<ShardManifestStore>,
    /// When present, each new generation is warmed before it is committed, so
    /// the first query sees zero cold reads. `None` => no warming.
    warmer: Option<Arc<dyn SsTableWarmer>>,
    /// Store params the base dataset was opened with, reused for the flusher's
    /// own opens + writes. Used verbatim only for the base's own URI; generation
    /// URIs go through [`derived_store_params`]. `None` opens by URI alone.
    store_params: Option<ObjectStoreParams>,
    /// Session for those opens, sharing the base's store registry. `None` opens
    /// with a fresh session.
    session: Option<Arc<Session>>,
    /// Params for generation URIs when the MemWAL root is not the base table's,
    /// already adapted. `None` derives them from `store_params`.
    generation_store_params: Option<ObjectStoreParams>,
    /// The store generations are written through, held so the session's
    /// registry, which keeps stores only weakly, reuses it across flushes.
    generation_store: Arc<OnceCell<Arc<ObjectStore>>>,
}

/// What a flushed generation holds, for the manifest entry recording it.
///
/// Read off the memtable being flushed, which is frozen. That matters: an
/// appending store bumps these counters before it publishes the batch, so only
/// a frozen one agrees with what a scan of it will see.
#[derive(Clone, Copy)]
struct FlushedSize {
    in_memory_bytes: Option<u64>,
    physical_rows: Option<u64>,
    primary_key_bytes: Option<u64>,
}

impl FlushedSize {
    /// Zero reads as unmeasured. An empty memtable is refused before a flush
    /// gets here, so a flushed generation always holds rows and a zero can only
    /// mean the accounting failed.
    fn of(memtable: &MemTable) -> Result<Self> {
        // Blob payloads in packed and dedicated sidecars sit outside the
        // batches, but a reader of this generation reads them back too.
        let mut sidecar_bytes = 0u64;
        for stored in memtable.batch_store().iter() {
            sidecar_bytes = sidecar_bytes.saturating_add(prepared_sidecar_bytes(&stored.data)?);
        }
        Ok(Self {
            // `row_bytes`, not the store's retained heap: the window being
            // written is what a reader of this generation gets back.
            in_memory_bytes: Some(
                (memtable.batch_store().row_bytes() as u64).saturating_add(sidecar_bytes),
            )
            .filter(|b| *b > 0),
            physical_rows: Some(memtable.row_count() as u64).filter(|r| *r > 0),
            // Zero means the table has no primary key, which is not a
            // measurement of one.
            primary_key_bytes: Some(memtable.pk_bytes() as u64).filter(|b| *b > 0),
        })
    }

    fn sstable(self, generation: u64, path: String) -> SsTable {
        SsTable {
            generation,
            path,
            in_memory_bytes: self.in_memory_bytes,
            physical_rows: self.physical_rows,
            primary_key_bytes: self.primary_key_bytes,
        }
    }
}

/// The commit of the generation flushed just before this one.
///
/// A flush that has a predecessor writes its data, index, and filter files
/// while the predecessor is still flushing, and waits for it only before
/// committing the shard manifest, so generations still commit in order.
#[derive(Debug, Clone, Default)]
pub(crate) struct PredecessorCommit(Option<watch::Receiver<Option<bool>>>);

impl PredecessorCommit {
    /// `committed` turns to `Some(true)` when the predecessor commits and to
    /// `Some(false)` when it fails; a dropped sender also counts as a failure.
    pub(crate) fn new(committed: Option<watch::Receiver<Option<bool>>>) -> Self {
        Self(committed)
    }

    /// Whether a predecessor exists and has not failed. One that committed
    /// after the cached manifest was read also counts.
    fn may_commit_first(&self) -> bool {
        self.0
            .as_ref()
            .is_some_and(|committed| *committed.borrow() != Some(false))
    }

    async fn wait(&self) -> Result<()> {
        let Some(committed) = &self.0 else {
            return Ok(());
        };
        let mut committed = committed.clone();
        match committed.wait_for(Option::is_some).await {
            Ok(outcome) if *outcome == Some(true) => Ok(()),
            _ => Err(Error::internal(
                "an earlier MemTable generation failed to flush",
            )),
        }
    }
}

/// Rows per training batch handed to an index builder at flush.
const TRAINING_BATCH_SIZE: usize = 8192;

impl MemTableFlusher {
    /// Create a flusher writing `shard_id`'s generations under the MemWAL `dir_id`.
    pub fn new(
        object_store: Arc<ObjectStore>,
        base_path: Path,
        base_uri: impl Into<String>,
        dir_id: impl Into<String>,
        shard_id: Uuid,
        manifest_store: Arc<ShardManifestStore>,
    ) -> Self {
        Self {
            object_store,
            base_path,
            base_uri: base_uri.into(),
            base_dataset: None,
            dir_id: dir_id.into(),
            shard_id,
            manifest_store,
            warmer: None,
            store_params: None,
            session: None,
            generation_store_params: None,
            generation_store: Arc::default(),
        }
    }

    /// Params generation URIs are opened and written with.
    fn generation_params(&self) -> Option<ObjectStoreParams> {
        self.generation_store_params
            .clone()
            .or_else(|| self.store_params.as_ref().map(derived_store_params))
    }

    /// Resolve and hold the store generations are written through.
    ///
    /// Without a held reference every flush builds a new client and fetches
    /// credentials again. The first call also makes one request, so the
    /// credentials and a connection are ready before the first flush needs
    /// them. A no-op without a session, whose writes use a fresh registry.
    pub(crate) async fn warm_generation_store(&self) -> Result<()> {
        let Some(session) = &self.session else {
            return Ok(());
        };
        self.generation_store
            .get_or_try_init(|| async {
                let shard_path = shard_base_path(&self.base_path, &self.dir_id, &self.shard_id);
                let params = self.generation_params().unwrap_or_default();
                let (store, path) = ObjectStore::from_uri_and_params(
                    session.store_registry(),
                    &self.path_to_uri(&shard_path),
                    &params,
                )
                .await?;
                if let Err(error) = store.exists(&path).await {
                    debug!("warming the MemWAL generation store failed: {error}");
                }
                Ok::<_, Error>(store)
            })
            .await?;
        Ok(())
    }

    /// Attach the warmer fired pre-commit for each new generation.
    pub fn with_warmer(mut self, warmer: Option<Arc<dyn SsTableWarmer>>) -> Self {
        self.warmer = warmer;
        self
    }

    /// Set the store params + session used for derived-URI opens. Injected by
    /// `mem_wal_writer` from the base `Dataset`.
    pub fn with_storage_context(
        mut self,
        store_params: Option<ObjectStoreParams>,
        session: Option<Arc<Session>>,
    ) -> Self {
        self.store_params = store_params;
        self.session = session;
        self
    }

    /// Set the params for generation URIs, those of the MemWAL root's store,
    /// when it is not the base table's.
    pub(in crate::dataset::mem_wal) fn with_generation_store_params(
        mut self,
        params: Option<ObjectStoreParams>,
    ) -> Self {
        self.generation_store_params = params;
        self
    }

    pub(in crate::dataset::mem_wal) fn with_base_dataset(
        mut self,
        dataset: Option<Dataset>,
    ) -> Self {
        self.base_dataset = dataset;
        self
    }

    /// Resolve the base through its original branch and commit handler. Only
    /// detached writers may flush without a committed base.
    async fn latest_base(&self) -> Result<Option<Dataset>> {
        if let Some(base) = &self.base_dataset {
            let mut base = base.clone();
            base.checkout_latest().await?;
            return Ok(Some(base));
        }
        match self
            .open_uri(&self.base_uri, self.store_params.clone())
            .await
        {
            Ok(base) => Ok(Some(base)),
            Err(Error::DatasetNotFound { .. }) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Open an SSTable in the MemWAL directory. The params must be adapted
    /// first: a path-bound store binding would redirect the open at the base
    /// table (see [`derived_store_params`]).
    async fn open_generation(&self, uri: &str) -> Result<Dataset> {
        self.open_uri(uri, self.generation_params()).await
    }

    /// Open `uri` with the injected session, or by URI alone when nothing was
    /// injected.
    async fn open_uri(
        &self,
        uri: &str,
        store_params: Option<ObjectStoreParams>,
    ) -> Result<Dataset> {
        let mut builder = DatasetBuilder::from_uri(uri);
        if let Some(params) = store_params {
            builder = builder.with_store_params(params);
        }
        if let Some(session) = &self.session {
            builder = builder.with_session(session.clone());
        }
        builder.load().await
    }

    /// Warm a just-written generation before it is committed. Best-effort: a
    /// failure is logged and the flush proceeds — warming is never a commit
    /// gate. No-op without a warmer. `uri` must be the resolved reader path
    /// (`path_to_uri(gen_path)`) so warmed entries key-match later queries.
    async fn warm_generation(&self, uri: &str, stages: &StageReporter) {
        let Some(warmer) = &self.warmer else {
            return;
        };
        let warm_stage = stages.start("warm");
        match warmer.warm(uri).await {
            Ok(()) => warm_stage.complete(),
            Err(e) => warn!("pre-commit warm failed for generation {uri}; committing cold: {e}"),
        }
    }

    /// Construct a full URI for a path within the base dataset.
    fn path_to_uri(&self, path: &Path) -> String {
        let path_str = path.as_ref();
        let base_str = self.base_path.as_ref();

        let relative = if let Some(stripped) = path_str.strip_prefix(base_str) {
            stripped.trim_start_matches('/')
        } else {
            path_str
        };

        let base = self.base_uri.trim_end_matches('/');
        if relative.is_empty() {
            base.to_string()
        } else {
            format!("{}/{}", base, relative)
        }
    }

    /// The generation's folder name, path, and reserved data file name (`None`
    /// when no target was reserved). Errors if the target is for another generation.
    fn generation_target(&self, memtable: &MemTable) -> Result<(String, Path, Option<String>)> {
        let generation = memtable.generation();
        if let Some(target) = memtable.target() {
            if target.generation != generation {
                return Err(Error::internal(format!(
                    "memtable generation {} carries data target generation {}",
                    generation, target.generation
                )));
            }
            return Ok((
                target.generation_dir.clone(),
                target.generation_path(&self.base_path, &self.dir_id, &self.shard_id),
                Some(target.data_file_name.clone()),
            ));
        }

        // Blob-free memtables do not reserve a storage identity during puts.
        // Preserve the existing flush-time random generation and file naming
        // for that path.
        let random_hash = generate_random_hash();
        Ok((
            format!("{}_gen_{}", random_hash, generation),
            sstable_path(
                &self.base_path,
                &self.dir_id,
                &self.shard_id,
                &random_hash,
                generation,
            ),
            None,
        ))
    }

    /// Flush the MemTable to storage (data files, indexes, bloom filter).
    ///
    /// `covered_wal_entry_position` is stamped into the manifest's
    /// `replay_after_wal_entry_position` so post-restart replay skips the
    /// WAL entries this generation captures. Pass 0 only for shards that
    /// have not yet appended any WAL entry — non-zero positions are
    /// 1-based (see `FIRST_WAL_ENTRY_POSITION`).
    #[instrument(name = "mt_flush_storage", level = "info", skip_all, fields(shard_id = %self.shard_id, epoch, generation = memtable.generation(), row_count = memtable.row_count()))]
    pub async fn flush(
        &self,
        memtable: &MemTable,
        epoch: u64,
        covered_wal_entry_position: u64,
        durable: usize,
    ) -> Result<FlushResult> {
        self.flush_after(
            memtable,
            epoch,
            covered_wal_entry_position,
            durable,
            &PredecessorCommit::default(),
        )
        .await
    }

    /// [`Self::flush`], committing only after `predecessor` commits.
    pub(crate) async fn flush_after(
        &self,
        memtable: &MemTable,
        epoch: u64,
        covered_wal_entry_position: u64,
        durable: usize,
        predecessor: &PredecessorCommit,
    ) -> Result<FlushResult> {
        let scope = OperationScope::start(ObservedOperation::MemWalFlush, || None)?;
        let stages = scope.stages();
        self.manifest_store.check_fenced(epoch).await?;
        if let Some(published) = self
            .already_published(memtable, covered_wal_entry_position, predecessor)
            .await?
        {
            scope.finish();
            return Ok(published);
        }

        if memtable.row_count() == 0 {
            return Err(Error::invalid_input("Cannot flush empty MemTable"));
        }

        if !memtable.all_flushed_to_wal(durable) {
            return Err(Error::invalid_input(
                "MemTable has unflushed fragments - WAL flush required first",
            ));
        }

        let generation = memtable.generation();
        let size = FlushedSize::of(memtable)?;
        let (gen_folder_name, gen_path, preassigned_data_file_name) =
            self.generation_target(memtable)?;

        info!(
            "Flushing MemTable generation {} to {} ({} rows, {} batches)",
            generation,
            gen_path,
            memtable.row_count(),
            memtable.batch_count()
        );

        // The primary-key dedup sidecar is required on the plain-flush path
        // too: the LSM scanner opens it to dedup the generation.
        let write_stage = stages.start("write_fragments");
        let (rows_flushed, deleted, dataset) = self
            .write_data_and_sidecars(
                &gen_path,
                memtable,
                preassigned_data_file_name.as_deref(),
                epoch,
                false,
            )
            .await?;
        write_stage.complete();

        let finalize_stage = stages.start("finalize");
        self.finalize_generation(&dataset, &deleted, None, epoch, memtable.target().is_some())
            .await?;
        finalize_stage.complete();

        // Warm before commit (zero cold window); no-op without a warmer.
        let warm_uri = self.path_to_uri(&gen_path);
        self.warm_generation(&warm_uri, &stages).await;

        let wait_stage = stages.start("wait_predecessor");
        predecessor.wait().await?;
        wait_stage.complete();

        let commit_stage = stages.start("commit");
        let new_manifest = self
            .update_manifest(
                epoch,
                generation,
                &gen_folder_name,
                covered_wal_entry_position,
                size,
            )
            .await?;
        commit_stage.complete();

        info!(
            "Flushed SSTable {} for shard {} (manifest version {})",
            generation, self.shard_id, new_manifest.version
        );

        scope.finish();
        Ok(FlushResult {
            sstable: size.sstable(generation, gen_folder_name),
            rows_flushed,
            covered_wal_entry_position,
        })
    }

    /// Write the generation's data file, its Bloom filter, and its standalone
    /// primary-key dedup index (a sidecar the block-list opens by path, not a
    /// manifest index).
    ///
    /// The sidecars read only the memtable, so they upload while the data file
    /// does. A reserved target can be shared with another writer epoch, so its
    /// sidecars still wait for the data file and a fence check. Both sidecars
    /// run to completion even when one fails, so neither is left half-written.
    async fn write_data_and_sidecars(
        &self,
        gen_path: &Path,
        memtable: &MemTable,
        preassigned_data_file_name: Option<&str>,
        epoch: u64,
        has_nested_btree: bool,
    ) -> Result<(usize, RoaringBitmap, Dataset)> {
        let bloom_path = gen_path.clone().join("bloom_filter.bin");
        let sidecars = async {
            let (bloom, pk_index) = tokio::join!(
                self.write_bloom_filter(&bloom_path, memtable.bloom_filter()),
                self.create_pk_index(gen_path, memtable.indexes()),
            );
            pk_index?;
            bloom
        };
        let data = self.write_data_file(
            gen_path,
            memtable,
            preassigned_data_file_name,
            epoch,
            has_nested_btree,
        );
        if memtable.target().is_none() {
            let (written, ()) = tokio::try_join!(data, sidecars)?;
            return Ok(written);
        }
        let written = data.await?;
        self.manifest_store.check_fenced(epoch).await?;
        sidecars.await?;
        Ok(written)
    }

    /// Write the data file in insert (forward) order.
    ///
    /// Returns the total number of rows written and the within-generation
    /// deletion vector marking every older duplicate of each primary key (see
    /// [`compute_dedup_deletions`]). Forward order keeps the data file, the
    /// incrementally-built indexes, and the deletion-vector offsets in one
    /// position space (newest = largest offset) with no remap.
    #[instrument(name = "mt_write_data_file", level = "debug", skip_all, fields(path = %path))]
    async fn write_data_file(
        &self,
        path: &Path,
        memtable: &MemTable,
        preassigned_data_file_name: Option<&str>,
        epoch: u64,
        has_nested_btree: bool,
    ) -> Result<(usize, RoaringBitmap, Dataset)> {
        use arrow_array::RecordBatchIterator;

        let base = self.latest_base().await?;
        // Keep SSTable data and indices on the base's format when one exists.
        let storage_version = base
            .as_ref()
            .map_or_else(lance_file::version::stable_file_version, |base| {
                base.manifest().data_storage_format.lance_file_format()
            });
        if has_nested_btree && !NestedBTree::supports_file_version(storage_version) {
            let generation = memtable.generation();
            return Err(Error::invalid_input(format!(
                "nested BTree flush of generation {generation} requires data file version 2.1 or later; found {storage_version:?}",
            )));
        }
        let pk_columns: Vec<String> = memtable
            .lance_schema()
            .unenforced_primary_key()
            .iter()
            .map(|f| f.name.clone())
            .collect();
        let replay_schema = self
            .validate_replay_schema(base.as_ref(), memtable, &pk_columns, epoch)
            .await?;

        let batches = memtable.scan_batches().await?;
        if batches.is_empty() {
            return Err(Error::internal("nonempty MemTable has no batches"));
        }
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();

        // Build the deletion vector on a CPU thread while the data file is written.
        let deleted = if pk_columns.is_empty() {
            None
        } else {
            let schema = batches[0].schema();
            // Match the read-path contract (create_dedup_plan): unsupported PK
            // types must error here rather than hit compute_pk_hash's
            // debug-format fallback, which can collapse distinct keys.
            validate_pk_types(schema.as_ref(), &pk_columns)?;
            let pk_indices = pk_columns
                .iter()
                .map(|c| {
                    schema.index_of(c).map_err(|_| {
                        Error::invalid_input(format!(
                            "Primary key column '{}' not found in flush schema",
                            c
                        ))
                    })
                })
                .collect::<Result<Vec<usize>>>()?;
            let batches = batches.clone();
            Some(spawn_cpu(move || {
                Ok::<_, Error>(compute_dedup_deletions(&batches, &pk_indices))
            }))
        };
        let deleted = async move {
            match deleted {
                Some(task) => task.await,
                None => Ok(RoaringBitmap::new()),
            }
        };

        let uri = self.path_to_uri(path);
        if let Some(preassigned_data_file_name) = preassigned_data_file_name {
            match self.open_generation(&uri).await {
                Ok(dataset) => {
                    let fragments = dataset.get_fragments();
                    let is_expected = fragments.len() == 1
                        && fragments[0].metadata().physical_rows == Some(total_rows)
                        && fragments[0]
                            .metadata()
                            .files
                            .iter()
                            .any(|file| file.path == preassigned_data_file_name);
                    if is_expected {
                        if let Some(replay_schema) = &replay_schema {
                            self.check_existing_generation_schema(
                                &dataset,
                                memtable,
                                replay_schema,
                                &pk_columns,
                                epoch,
                            )
                            .await?;
                        }
                        return Ok((total_rows, deleted.await?, dataset));
                    }
                    let physical_rows = dataset
                        .manifest()
                        .fragments
                        .iter()
                        .try_fold(0_usize, |total, fragment| {
                            total.checked_add(fragment.physical_rows?)
                        });
                    let physical_rows = physical_rows
                        .map_or_else(|| "unknown".to_string(), |rows| rows.to_string());
                    return Err(Error::invalid_input(format!(
                        "reserved generation {path} has {physical_rows} physical rows in its manifest and does not match {total_rows} replayed rows in {preassigned_data_file_name}"
                    )));
                }
                Err(Error::DatasetNotFound { .. }) => {}
                Err(error) => return Err(error),
            }
        }

        let reader =
            RecordBatchIterator::new(batches.into_iter().map(Ok), memtable.schema().clone());
        let dataset = match self
            .write_generation(&uri, preassigned_data_file_name, storage_version, reader)
            .await
        {
            Ok(dataset) => dataset,
            Err(error) => {
                let Some(replay_schema) = &replay_schema else {
                    return Err(error);
                };
                self.recover_reserved_file(
                    memtable,
                    &pk_columns,
                    epoch,
                    storage_version,
                    replay_schema,
                    error,
                )
                .await?
            }
        };
        Ok((total_rows, deleted.await?, dataset))
    }

    async fn write_generation(
        &self,
        uri: &str,
        preassigned_data_file_name: Option<&str>,
        storage_version: ConcreteFileVersion,
        source: impl StreamingWriteSource,
    ) -> Result<Dataset> {
        use crate::dataset::WriteParams;

        // A fragment stores its physical row count as u32, so this is the
        // largest limit that still guarantees one fragment per SSTable.
        // Inherit the base dataset's storage version so the SSTable
        // matches it (a 2.2 base also fixes the v2.1 miniblock 32 KiB chunk cap
        // that the dense HNSW graph List columns overflow at scale).
        let write_params = WriteParams {
            max_rows_per_file: u32::MAX as usize,
            // The memtable holds its batches in memory until the flush
            // completes, so the writer keeps them instead of copying and
            // encodes the pages of different batches and columns in parallel.
            file_writer_options: Some(FileWriterOptions {
                // One batch per compute thread keeps every thread encoding while
                // bounding the encoded pages held before they are written.
                encode_ahead_batches: Some(get_num_compute_intensive_cpus()),
                keep_original_array: Some(true),
                ..Default::default()
            }),
            data_storage_version: Some(storage_version.to_selector()),
            // Write the generation through the base's store params + session so it
            // uses the same store the base was opened with. Adapted for the
            // generation URI: a path-bound store binding would send this write at
            // the base table's own path (see [`derived_store_params`]).
            store_params: self.generation_params(),
            session: self.session.clone(),
            // Nothing reads a generation's transaction history, so keep the
            // transaction inline and save the flush one serial object write.
            disable_transaction_file: true,
            ..Default::default()
        };
        self.warm_generation_store().await?;
        // The batches carry the base table's field ids and the new table keeps
        // them, however large: reads and the merge into base find columns by id.
        let mut builder = InsertBuilder::new(uri)
            .with_params(&write_params)
            .with_inherited_field_ids()
            .with_dictionary_split_disabled()
            .without_memory_observation();
        if let Some(preassigned_data_file_name) = preassigned_data_file_name {
            builder = builder.with_preassigned_data_file_name(preassigned_data_file_name);
        }
        builder.execute_stream(source).await
    }

    /// Finalize the validated generation snapshot. A reserved Blob generation
    /// can be shared by two writer epochs, so publish a new version even when
    /// there is no index or deletion vector to record. An overwrite already
    /// submitted by a drained legacy writer then only affects the old version.
    async fn finalize_generation(
        &self,
        dataset: &Dataset,
        deleted: &RoaringBitmap,
        indexes: Option<Vec<IndexMetadata>>,
        epoch: u64,
        reserved_target: bool,
    ) -> Result<()> {
        let indexes = indexes.filter(|i| !i.is_empty());
        if !reserved_target && deleted.is_empty() && indexes.is_none() {
            return Ok(());
        }

        let mut manifest = dataset.manifest().clone();
        let deletion_file = if deleted.is_empty() {
            None
        } else {
            let dv = DeletionVector::from(deleted.clone());
            write_deletion_file(
                &dataset.table_state.base,
                0, // 1 fragment per SSTable
                dataset.version().version,
                &dv,
                dataset.table_state.object_store.as_ref(),
                dataset.inline_deletions_max_bytes()?,
            )
            .await?
        };
        if let Some(fragment) = Arc::make_mut(&mut manifest.fragments).first_mut() {
            fragment.deletion_file = deletion_file;
        }

        // Clear stale section offsets from the v1 manifest since the rewritten
        // file has a different layout (added index/deletion metadata).
        manifest.index_section = None;
        manifest.transaction_section = None;
        manifest.transaction_file = None;

        if reserved_target {
            let version = manifest
                .version
                .checked_add(1)
                .ok_or_else(|| Error::internal("generation manifest version overflow"))?;
            manifest.version = version;
            // The validated input version was captured before this check. A
            // predecessor cannot use the successor's latest snapshot after it
            // loses ownership, or reuse the same version on a collision.
            self.manifest_store.check_fenced(epoch).await?;
            return match dataset
                .commit_handler()
                .commit(
                    &mut manifest,
                    indexes,
                    &dataset.table_state.base,
                    dataset.table_state.object_store.as_ref(),
                    write_manifest_file_to_path,
                    dataset.manifest_location().naming_scheme,
                    None,
                )
                .await
            {
                Ok(_) => Ok(()),
                Err(CommitError::CommitConflict) => {
                    self.manifest_store.check_fenced(epoch).await?;
                    // The next flush attempt reopens and validates the winner.
                    Err(Error::retryable_commit_conflict_source(
                        version,
                        "competing generation finalization".into(),
                    ))
                }
                Err(CommitError::OtherError(error)) => Err(error),
            };
        }
        write_manifest_file_to_path(
            &self.object_store,
            &mut manifest,
            indexes,
            &dataset.manifest_location().path,
            None,
        )
        .await
        .map_err(|e| Error::io(format!("Failed to write generation manifest: {}", e)))?;
        Ok(())
    }

    async fn write_bloom_filter(
        &self,
        path: &Path,
        bloom: &lance_core::utils::bloomfilter::sbbf::Sbbf,
    ) -> Result<()> {
        let data = bloom.to_bytes();
        self.object_store
            .put_payload(path, Bytes::from(data).into())
            .await
            .map_err(|e| Error::io(format!("Failed to write bloom filter: {}", e)))?;
        Ok(())
    }

    /// Flush the MemTable to storage with indexes.
    ///
    /// See [`MemTableFlusher::flush`] for `covered_wal_entry_position`
    /// semantics.
    #[instrument(name = "mt_flush_with_indexes", level = "info", skip_all, fields(shard_id = %self.shard_id, epoch, generation = memtable.generation(), row_count = memtable.row_count(), index_count = index_specs.len()))]
    pub async fn flush_with_indexes(
        &self,
        memtable: &MemTable,
        epoch: u64,
        index_specs: &[MemIndexSpec],
        covered_wal_entry_position: u64,
        durable: usize,
    ) -> Result<FlushResult> {
        Box::pin(self.flush_with_indexes_after(
            memtable,
            epoch,
            index_specs,
            covered_wal_entry_position,
            durable,
            &PredecessorCommit::default(),
        ))
        .await
    }

    /// [`Self::flush_with_indexes`], committing only after `predecessor` commits.
    pub(crate) async fn flush_with_indexes_after(
        &self,
        memtable: &MemTable,
        epoch: u64,
        index_specs: &[MemIndexSpec],
        covered_wal_entry_position: u64,
        durable: usize,
        predecessor: &PredecessorCommit,
    ) -> Result<FlushResult> {
        let scope = OperationScope::start(ObservedOperation::MemWalFlush, || None)?;
        let stages = scope.stages();
        self.manifest_store.check_fenced(epoch).await?;
        if let Some(published) = self
            .already_published(memtable, covered_wal_entry_position, predecessor)
            .await?
        {
            scope.finish();
            return Ok(published);
        }

        if memtable.row_count() == 0 {
            return Err(Error::invalid_input("Cannot flush empty MemTable"));
        }

        if !memtable.all_flushed_to_wal(durable) {
            return Err(Error::invalid_input(
                "MemTable has unflushed fragments - WAL flush required first",
            ));
        }

        let generation = memtable.generation();
        let size = FlushedSize::of(memtable)?;
        let (gen_folder_name, gen_path, preassigned_data_file_name) =
            self.generation_target(memtable)?;

        info!(
            "Flushing MemTable generation {} with indexes to {} ({} rows, {} batches)",
            generation,
            gen_path,
            memtable.row_count(),
            memtable.batch_count()
        );

        let has_nested_btree = index_specs
            .iter()
            .any(|spec| (spec.params.as_ref() as &dyn Any).is::<NestedBTree>());
        let write_stage = stages.start("write_fragments");
        let (total_rows, deleted, dataset) = self
            .write_data_and_sidecars(
                &gen_path,
                memtable,
                preassigned_data_file_name.as_deref(),
                epoch,
                has_nested_btree,
            )
            .await?;
        write_stage.complete();

        let index_stage = stages.start("build_indices");
        // Dataset::write already committed the data; the indexes join it in
        // one manifest below.
        if memtable.target().is_some() {
            self.manifest_store.check_fenced(epoch).await?;
        }
        if has_nested_btree {
            NestedBTree::check_generation(&dataset, generation, total_rows)?;
        }
        let mut index_input = recovery::index_build_view(&dataset);
        let all_indexes = self
            .create_indexes(
                &mut index_input,
                &gen_path,
                index_specs,
                memtable.indexes(),
                total_rows,
                crate::dataset::versions::index_file_version(
                    dataset.manifest().data_storage_format.lance_file_format(),
                ),
                observing_progress(&stages, noop_progress()),
            )
            .await?;
        info!(
            generation,
            index_count = all_indexes.len(),
            "created indexes on SSTable"
        );

        index_stage.complete();

        let finalize_stage = stages.start("finalize");
        self.finalize_generation(
            &dataset,
            &deleted,
            Some(all_indexes),
            epoch,
            memtable.target().is_some(),
        )
        .await?;
        finalize_stage.complete();

        // Warm before commit (zero cold window); no-op without a warmer.
        let warm_uri = self.path_to_uri(&gen_path);
        self.warm_generation(&warm_uri, &stages).await;

        let wait_stage = stages.start("wait_predecessor");
        predecessor.wait().await?;
        wait_stage.complete();

        let commit_stage = stages.start("commit");
        let new_manifest = self
            .update_manifest(
                epoch,
                generation,
                &gen_folder_name,
                covered_wal_entry_position,
                size,
            )
            .await?;
        commit_stage.complete();

        info!(
            "Flushed SSTable {} for shard {} (manifest version {})",
            generation, self.shard_id, new_manifest.version
        );

        scope.finish();
        Ok(FlushResult {
            sstable: size.sstable(generation, gen_folder_name),
            rows_flushed: memtable.row_count(),
            covered_wal_entry_position,
        })
    }

    /// Build every index in `index_specs` the memtable holds into the flushed
    /// generation, one at a time.
    ///
    /// Returns index metadata without committing; the caller writes a single
    /// manifest with all of it.
    #[allow(clippy::too_many_arguments)]
    async fn create_indexes(
        &self,
        dataset: &mut Dataset,
        gen_path: &Path,
        index_specs: &[MemIndexSpec],
        mem_indexes: Option<&IndexStore>,
        total_rows: usize,
        storage_version: ConcreteFileVersion,
        progress: Arc<dyn IndexBuildProgress>,
    ) -> Result<Vec<IndexMetadata>> {
        let Some(store) = mem_indexes else {
            return Ok(vec![]);
        };

        let mut created = Vec::new();
        for spec in index_specs {
            let schema = dataset.schema();
            if spec.field_ids.iter().any(|id| {
                schema.field_by_id(*id).is_none_or(|field| {
                    field.name == super::super::TOMBSTONE
                        || lance_core::is_system_column(&field.name)
                })
            }) {
                debug!(index = %spec.name, "generation does not hold every index field");
                continue;
            }
            let Some(index) = store.get_index(&spec.name) else {
                debug!(index = %spec.name, "memtable does not hold this index; not flushed");
                continue;
            };
            let generation = GenerationWrite {
                path: gen_path,
                object_store: &self.object_store,
                dataset,
                total_rows,
                name: &spec.name,
                storage_version,
            };
            let training_data = match index
                .flush(&FlushContext {
                    batch_size: TRAINING_BATCH_SIZE,
                    generation: Some(&generation),
                })
                .await?
            {
                FlushOutcome::Skip => {
                    debug!(index = %spec.name, "index holds nothing to flush");
                    continue;
                }
                FlushOutcome::Wrote(index_meta) => {
                    // Queries find a generation's index by name and field.
                    if index_meta.name != spec.name || index_meta.keyed_fields() != spec.field_ids {
                        return Err(Error::internal(format!(
                            "index '{}' on fields {:?} recorded its file as '{}' on fields {:?}",
                            spec.name,
                            spec.field_ids,
                            index_meta.name,
                            index_meta.keyed_fields()
                        )));
                    }
                    created.push(*index_meta);
                    continue;
                }
                FlushOutcome::TrainingData(stream) => Some(stream),
                FlushOutcome::BuildFromGeneration => None,
            };
            let mut physical_spec = spec.clone();
            physical_spec.columns = spec
                .field_ids
                .iter()
                .map(|id| dataset.schema().field_path(*id))
                .collect::<Result<Vec<_>>>()?;
            created.push(
                build_scalar_index(dataset, &physical_spec, training_data, progress.clone())
                    .await?,
            );
        }
        Ok(created)
    }

    /// Write the standalone primary-key dedup index for this generation.
    ///
    /// Unlike user indexes, this is a **sidecar**: it is not registered in the
    /// manifest. The block-list opens it directly by path
    /// ([`pk_index_path`]) and probes it with `Equals`. Single-column primary
    /// keys index the typed value; composite keys index the order-preserving
    /// `Binary` encoded tuple (see [`super::super::index::encode_pk_tuple`]).
    /// Row positions line up 1:1 with the forward-written data file, so they are
    /// the SSTable row ids directly. No-op without a primary-key index.
    async fn create_pk_index(
        &self,
        gen_path: &Path,
        mem_indexes: Option<&IndexStore>,
    ) -> Result<()> {
        use datafusion::physical_plan::SendableRecordBatchStream;
        use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
        use lance_index::scalar::btree::train_btree_index;
        use lance_index::scalar::lance_format::LanceIndexStore;

        use crate::dataset::mem_wal::util::pk_index_path;

        let Some(registry) = mem_indexes else {
            return Ok(());
        };
        let batches = registry.pk_training_batches(TRAINING_BATCH_SIZE)?;
        if batches.is_empty() {
            return Ok(());
        }

        let schema = batches[0].schema();
        let store = LanceIndexStore::new(
            self.object_store.clone(),
            pk_index_path(gen_path),
            Arc::new(LanceCache::no_cache()),
        );
        let stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            futures::stream::iter(batches.into_iter().map(Ok)),
        ));
        train_btree_index(stream, &store, TRAINING_BATCH_SIZE as u64, None, None).await?;
        Ok(())
    }

    /// The flush result if `memtable`'s generation is already published, `None`
    /// if it is next to publish.
    ///
    /// Errors when an earlier generation is unpublished and no `predecessor`
    /// will commit it first: publishing would move the replay position past its
    /// WAL entries. Reads the cached manifest, so
    /// call after `check_fenced` refreshes it.
    async fn already_published(
        &self,
        memtable: &MemTable,
        covered_wal_entry_position: u64,
        predecessor: &PredecessorCommit,
    ) -> Result<Option<FlushResult>> {
        let generation = memtable.generation();
        let manifest = self.manifest_store.latest().await?.ok_or_else(|| {
            Error::io(format!(
                "Shard manifest not found for shard {}",
                self.shard_id
            ))
        })?;
        match manifest.current_generation.cmp(&generation) {
            std::cmp::Ordering::Equal => Ok(None),
            // An earlier generation still flushing commits first.
            std::cmp::Ordering::Less if predecessor.may_commit_first() => Ok(None),
            std::cmp::Ordering::Less => Err(Error::internal(format!(
                "MemTable generation {generation} cannot flush before generation {} of shard {}, \
                 which has not flushed",
                manifest.current_generation, self.shard_id
            ))),
            std::cmp::Ordering::Greater => {
                // A compactor may already have drained the SSTable from the
                // manifest, leaving no path to report.
                let sstable = match manifest
                    .sstables
                    .into_iter()
                    .find(|sstable| sstable.generation == generation)
                {
                    Some(sstable) => sstable,
                    None => FlushedSize::of(memtable)?.sstable(generation, String::new()),
                };
                Ok(Some(FlushResult {
                    sstable,
                    rows_flushed: memtable.row_count(),
                    covered_wal_entry_position,
                }))
            }
        }
    }

    /// Update the shard manifest with the new SSTable.
    async fn update_manifest(
        &self,
        epoch: u64,
        generation: u64,
        gen_path: &str,
        covered_wal_entry_position: u64,
        size: FlushedSize,
    ) -> Result<ShardManifest> {
        let gen_path = gen_path.to_string();

        self.manifest_store
            .try_commit_update(epoch, |current| {
                // Advancing over a failed generation would make WAL replay
                // skip rows that never reached an SSTable. Check inside the CAS loop.
                if generation != current.current_generation {
                    return Err(Error::invalid_input(format!(
                        "Cannot flush generation {generation} for shard {}: expected current_generation={}",
                        self.shard_id, current.current_generation
                    )));
                }
                let next_generation = generation.checked_add(1).ok_or_else(|| {
                    Error::invalid_input(format!(
                        "Generation {generation} overflows for shard {}",
                        self.shard_id
                    ))
                })?;
                let mut sstables = current.sstables.clone();
                sstables.push(size.sstable(generation, gen_path.clone()));

                Ok(ShardManifest {
                    version: current.next_version(),
                    replay_after_wal_entry_position: covered_wal_entry_position,
                    wal_entry_position_last_seen: current
                        .wal_entry_position_last_seen
                        .max(covered_wal_entry_position),
                    current_generation: next_generation,
                    sstables,
                    ..current.clone()
                })
            })
            .await
    }
}

/// Message driving the background memtable-flush task.
pub enum TriggerMemTableFlush {
    /// Flush a frozen memtable to Lance storage.
    Flush {
        /// The frozen memtable to flush.
        memtable: Arc<MemTable>,
        /// The indexes the memtable was built with. Not read from the writer,
        /// whose set changes with the schema while this memtable keeps the old one.
        index_specs: Arc<[MemIndexSpec]>,
        /// Optional channel to notify when flush completes.
        done: Option<tokio::sync::oneshot::Sender<Result<FlushResult>>>,
    },
}

impl std::fmt::Debug for TriggerMemTableFlush {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Flush {
                memtable,
                index_specs,
                done,
            } => f
                .debug_struct("TriggerMemTableFlush::Flush")
                .field("memtable_gen", &memtable.generation())
                .field("memtable_rows", &memtable.row_count())
                .field("index_count", &index_specs.len())
                .field("has_done", &done.is_some())
                .finish(),
        }
    }
}

/// Build a scalar index on the generation from `training_data`, or from its
/// rows without any, reporting its stages to `progress`.
async fn build_scalar_index(
    dataset: &mut Dataset,
    spec: &MemIndexSpec,
    training_data: Option<SendableRecordBatchStream>,
    progress: Arc<dyn IndexBuildProgress>,
) -> Result<IndexMetadata> {
    let index_type = spec.plugin.flush_index_type();
    if !index_type.is_scalar() {
        return Err(Error::invalid_input(format!(
            "index '{}' asked the flush to build a {index_type} index, but the flush builds \
             only scalar types; plugin '{}' must write it and return FlushOutcome::Wrote",
            spec.name,
            spec.plugin.name()
        )));
    }
    // Replay uses the current schema, but an unpublished generation can
    // already have its data file under the names it had before a rename.
    let stored_nested =
        if let Some(nested) = (spec.params.as_ref() as &dyn Any).downcast_ref::<NestedBTree>() {
            Some(nested.in_schema(dataset.schema()).ok_or_else(|| {
                Error::internal(format!(
                    "nested BTree '{}' could not resolve field id {} in its flush generation",
                    spec.name,
                    nested.field_id(),
                ))
            })?)
        } else {
            None
        };
    let columns: Vec<&str> = match &stored_nested {
        Some(nested) => vec![nested.path()],
        None => spec.columns.iter().map(String::as_str).collect(),
    };
    let params = spec.plugin.flush_params(spec)?;
    let mut builder = CreateIndexBuilder::new(dataset, &columns, index_type, &params)
        .name(spec.name.clone())
        .progress(progress)
        .without_memory_observation();
    if let Some(stream) = training_data {
        // Memtable positions are the flushed file's row ids, so no remap.
        builder = builder.preprocessed_stream(stream, spec.plugin.training_criteria());
    }
    builder.execute_uncommitted().await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::WriteParams;
    use crate::dataset::mem_wal::MemTableDataTarget;
    use crate::dataset::mem_wal::index::test_plugin::{Deviation, wrapped};
    use crate::dataset::mem_wal::nested_btree_tests::rows;
    use crate::index::DatasetIndexExt;
    use arrow_array::{
        DictionaryArray, Int8Array, Int32Array, RecordBatch, RecordBatchIterator, StringArray,
        types::Int8Type,
    };
    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use lance_index::scalar::inverted::INVERTED_INDEX_VERSION_V2;
    use rstest::rstest;
    use std::sync::Arc;
    use tempfile::TempDir;

    async fn create_local_store() -> (Arc<ObjectStore>, Path, String, TempDir) {
        let temp_dir = tempfile::tempdir().unwrap();
        let uri = format!("file://{}", temp_dir.path().display());
        let (store, path) = ObjectStore::from_uri(&uri).await.unwrap();
        (store, path, uri, temp_dir)
    }

    /// A local store with one claimed shard and a flusher over it.
    ///
    /// Every flush test in this module repeats this setup.
    struct FlushFixture {
        manifest_store: Arc<ShardManifestStore>,
        flusher: MemTableFlusher,
        epoch: u64,
        _temp_dir: TempDir,
    }

    impl FlushFixture {
        async fn new() -> Self {
            let (store, base_path, base_uri, temp_dir) = create_local_store().await;
            let shard_id = Uuid::new_v4();
            let manifest_store = Arc::new(ShardManifestStore::new(
                store.clone(),
                &base_path,
                "",
                shard_id,
                2,
            ));
            let (epoch, _) = manifest_store.claim_epoch(0).await.unwrap();
            let flusher = MemTableFlusher::new(
                store,
                base_path,
                base_uri,
                "",
                shard_id,
                manifest_store.clone(),
            );
            Self {
                manifest_store,
                flusher,
                epoch,
                _temp_dir: temp_dir,
            }
        }

        /// Flush `memtable` and read the entry it wrote back **off storage**.
        ///
        /// Through `read_version`, not `latest`: the store caches the manifest
        /// it just wrote, so `latest` returns that same Rust value and would
        /// pass even for a field that never reached the protobuf.
        async fn flush_and_read_back(&self, memtable: &MemTable, durable: usize) -> SsTable {
            let result = self
                .flusher
                .flush(memtable, self.epoch, 1, durable)
                .await
                .unwrap();
            let version = self.manifest_store.latest().await.unwrap().unwrap().version;
            self.manifest_store
                .read_version(version)
                .await
                .unwrap()
                .sstables
                .into_iter()
                .find(|sstable| sstable.generation == result.sstable.generation)
                .expect("the flush recorded its generation")
        }
    }

    #[rstest]
    #[case::legacy_file(lance_file::version::LanceFileVersion::Legacy, 0)]
    #[case::wrong_fragment(lance_file::version::LanceFileVersion::V2_1, 1)]
    #[tokio::test]
    async fn test_nested_btree_flush_rejects_invalid_retry_before_publication(
        #[case] file_version: lance_file::version::LanceFileVersion,
        #[case] fragment_id: u64,
    ) {
        let fixture = FlushFixture::new().await;
        let flusher = &fixture.flusher;
        let before = fixture.manifest_store.latest().await.unwrap().unwrap();
        let generation = before.current_generation;
        let target = MemTableDataTarget::new(generation, fixture.epoch, 8);
        let uri = flusher.path_to_uri(&target.generation_path(
            &flusher.base_path,
            &flusher.dir_id,
            &flusher.shard_id,
        ));
        let batch = rows(&[(1, false, Some(7), 99)]);
        let write_params = WriteParams {
            data_storage_version: Some(file_version),
            ..Default::default()
        };
        let dataset = InsertBuilder::new(uri.as_str())
            .with_params(&write_params)
            .with_preassigned_data_file_name(&target.data_file_name)
            .execute_stream(RecordBatchIterator::new(
                [Ok(batch.clone())],
                batch.schema(),
            ))
            .await
            .unwrap();
        if fragment_id != 0 {
            let mut manifest = dataset.manifest().clone();
            Arc::make_mut(&mut manifest.fragments)[0].id = fragment_id;
            manifest.transaction_section = None;
            write_manifest_file_to_path(
                &flusher.object_store,
                &mut manifest,
                None,
                &dataset.manifest_location().path,
                None,
            )
            .await
            .unwrap();
        }

        let mut memtable = MemTable::with_capacity_at_target(
            batch.schema(),
            generation,
            vec![0],
            Default::default(),
            8,
            0,
            Some(target),
        )
        .unwrap();
        let position = memtable.insert(batch).await.unwrap();
        let schema = lance_core::datatypes::Schema::try_from(memtable.schema().as_ref()).unwrap();
        let id = schema.field("attrs.code").unwrap().id;
        let mut spec = MemIndexSpec::btree("nested", id, "attrs.code");
        spec.params = Arc::new(NestedBTree::resolve(&spec.name, &schema, id).unwrap());

        let error = flusher
            .flush_with_indexes(&memtable, fixture.epoch, &[spec], 1, position + 1)
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("Struct-valid fragment 0"),
            "{error}"
        );
        assert_eq!(
            fixture
                .manifest_store
                .refresh_latest()
                .await
                .unwrap()
                .unwrap(),
            before
        );
        let generation = flusher.open_generation(&uri).await.unwrap();
        assert!(generation.load_indices().await.unwrap().is_empty());
    }

    /// The shard schema these tests build their memtables against.
    fn test_lance_schema() -> lance_core::datatypes::Schema {
        lance_core::datatypes::Schema::try_from(create_test_schema().as_ref()).unwrap()
    }

    fn create_test_schema() -> Arc<ArrowSchema> {
        Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("name", DataType::Utf8, true),
        ]))
    }

    /// Schema with `id` marked as the unenforced primary key, so the flush
    /// computes a within-generation deletion vector.
    fn create_pk_schema() -> Arc<ArrowSchema> {
        let mut id_metadata = std::collections::HashMap::new();
        id_metadata.insert(
            "lance-schema:unenforced-primary-key".to_string(),
            "true".to_string(),
        );
        let id_field = Field::new("id", DataType::Int32, false).with_metadata(id_metadata);
        Arc::new(ArrowSchema::new(vec![
            id_field,
            Field::new("name", DataType::Utf8, true),
        ]))
    }

    fn create_test_batch(schema: &ArrowSchema, num_rows: usize) -> RecordBatch {
        RecordBatch::try_new(
            Arc::new(schema.clone()),
            vec![
                Arc::new(Int32Array::from_iter_values(0..num_rows as i32)),
                Arc::new(StringArray::from_iter_values(
                    (0..num_rows).map(|i| format!("name_{}", i)),
                )),
            ],
        )
        .unwrap()
    }

    #[tokio::test]
    async fn test_flusher_requires_wal_flush() {
        let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let manifest_store = Arc::new(ShardManifestStore::new(
            store.clone(),
            &base_path,
            "",
            shard_id,
            2,
        ));

        // Claim shard
        let (epoch, _manifest) = manifest_store.claim_epoch(0).await.unwrap();

        let schema = create_test_schema();
        let mut memtable = MemTable::new(schema.clone(), 1, vec![]).unwrap();
        memtable
            .insert(create_test_batch(&schema, 10))
            .await
            .unwrap();

        // Nothing is durable yet, so the SSTable flush must refuse.
        let durable = 0;
        assert!(!memtable.all_flushed_to_wal(durable));

        let flusher =
            MemTableFlusher::new(store, base_path, base_uri, "", shard_id, manifest_store);
        let result = flusher.flush(&memtable, epoch, 0, 0).await;

        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("unflushed fragments")
        );
    }

    #[tokio::test]
    async fn test_flusher_empty_memtable() {
        let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let manifest_store = Arc::new(ShardManifestStore::new(
            store.clone(),
            &base_path,
            "",
            shard_id,
            2,
        ));

        // Claim shard
        let (epoch, _manifest) = manifest_store.claim_epoch(0).await.unwrap();

        let schema = create_test_schema();
        let memtable = MemTable::new(schema, 1, vec![]).unwrap();

        let flusher =
            MemTableFlusher::new(store, base_path, base_uri, "", shard_id, manifest_store);
        let result = flusher.flush(&memtable, epoch, 0, 0).await;

        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("empty MemTable"));
    }

    #[tokio::test]
    async fn test_flusher_success() {
        let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let manifest_store = Arc::new(ShardManifestStore::new(
            store.clone(),
            &base_path,
            "",
            shard_id,
            2,
        ));

        // Claim shard
        let (epoch, _manifest) = manifest_store.claim_epoch(0).await.unwrap();

        let schema = create_test_schema();
        let mut memtable = MemTable::new(schema.clone(), 1, vec![]).unwrap();
        let frag_id = memtable
            .insert(create_test_batch(&schema, 10))
            .await
            .unwrap();

        // Simulate WAL flush
        let durable = frag_id + 1;
        assert!(memtable.all_flushed_to_wal(durable));

        let flusher = MemTableFlusher::new(
            store.clone(),
            base_path.clone(),
            base_uri,
            "",
            shard_id,
            manifest_store.clone(),
        );
        let result = flusher.flush(&memtable, epoch, 1, durable).await.unwrap();

        assert_eq!(result.sstable.generation, 1);
        assert_eq!(result.rows_flushed, 10);
        assert_eq!(result.covered_wal_entry_position, 1);

        // The generation keeps its transaction inline in the manifest.
        let files: Vec<_> = futures::TryStreamExt::try_collect(store.inner.list(Some(&base_path)))
            .await
            .unwrap();
        assert!(
            files
                .iter()
                .any(|f| f.location.as_ref().ends_with(".manifest"))
        );
        assert!(
            !files
                .iter()
                .any(|f| f.location.as_ref().contains("/_transactions/")),
            "{files:?}"
        );

        // Verify manifest was updated
        let updated_manifest = manifest_store.latest().await.unwrap().unwrap();
        assert_eq!(updated_manifest.version, 2);
        assert_eq!(updated_manifest.replay_after_wal_entry_position, 1);
        assert_eq!(updated_manifest.current_generation, 2);
        assert_eq!(updated_manifest.sstables.len(), 1);
    }

    #[rstest]
    #[case::gap(2)]
    #[case::stale(0)]
    #[tokio::test]
    async fn test_flusher_requires_contiguous_generation(#[case] generation: u64) {
        let fixture = FlushFixture::new().await;
        let before = fixture.manifest_store.latest().await.unwrap().unwrap();
        let size = FlushedSize {
            in_memory_bytes: Some(4),
            physical_rows: Some(1),
            primary_key_bytes: None,
        };
        let error = fixture
            .flusher
            .update_manifest(fixture.epoch, generation, "uncommitted_gen", 2, size)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains(&format!("Cannot flush generation {generation} for shard"))
        );
        assert!(error.to_string().contains("expected current_generation=1"));
        let after = fixture
            .manifest_store
            .refresh_latest()
            .await
            .unwrap()
            .unwrap();
        assert_eq!(after.version, before.version);
        assert_eq!(after.current_generation, before.current_generation);
        assert_eq!(
            after.replay_after_wal_entry_position,
            before.replay_after_wal_entry_position
        );
        assert!(after.sstables.is_empty());
    }

    /// A later generation is refused; a published one is reported without a
    /// second commit.
    #[tokio::test]
    async fn a_flush_publishes_only_the_next_generation() {
        let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let manifest_store = Arc::new(ShardManifestStore::new(
            store.clone(),
            &base_path,
            "",
            shard_id,
            2,
        ));
        let (epoch, _manifest) = manifest_store.claim_epoch(0).await.unwrap();
        let flusher = MemTableFlusher::new(
            store.clone(),
            base_path,
            base_uri,
            "",
            shard_id,
            manifest_store.clone(),
        );
        let schema = create_test_schema();
        let mut first = MemTable::new(schema.clone(), 1, vec![]).unwrap();
        let durable = first.insert(create_test_batch(&schema, 10)).await.unwrap() + 1;
        let mut second = MemTable::new(schema.clone(), 2, vec![]).unwrap();
        second.insert(create_test_batch(&schema, 10)).await.unwrap();

        let refused = flusher.flush(&second, epoch, 2, durable).await.unwrap_err();
        assert!(
            refused
                .to_string()
                .contains("cannot flush before generation 1"),
            "{refused}"
        );
        let untouched = manifest_store.latest().await.unwrap().unwrap();
        assert_eq!(untouched.current_generation, 1);
        assert!(untouched.sstables.is_empty());

        flusher.flush(&first, epoch, 1, durable).await.unwrap();
        let published = manifest_store.latest().await.unwrap().unwrap();
        let again = flusher.flush(&first, epoch, 1, durable).await.unwrap();
        assert_eq!(again.sstable, published.sstables[0]);
        assert_eq!(manifest_store.latest().await.unwrap().unwrap(), published);
    }

    /// A generation flushed behind a pending predecessor writes its files,
    /// then commits only after the predecessor, and never after a failed one.
    #[tokio::test]
    async fn a_flush_behind_a_predecessor_commits_after_it() {
        let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let manifest_store = Arc::new(ShardManifestStore::new(
            store.clone(),
            &base_path,
            "",
            shard_id,
            2,
        ));
        let (epoch, _manifest) = manifest_store.claim_epoch(0).await.unwrap();
        let flusher = Arc::new(MemTableFlusher::new(
            store.clone(),
            base_path,
            base_uri,
            "",
            shard_id,
            manifest_store.clone(),
        ));
        let schema = create_test_schema();
        let mut first = MemTable::new(schema.clone(), 1, vec![]).unwrap();
        let durable = first.insert(create_test_batch(&schema, 10)).await.unwrap() + 1;
        let mut second = MemTable::new(schema.clone(), 2, vec![]).unwrap();
        second.insert(create_test_batch(&schema, 10)).await.unwrap();
        let mut third = MemTable::new(schema.clone(), 3, vec![]).unwrap();
        third.insert(create_test_batch(&schema, 10)).await.unwrap();

        let (first_tx, first_rx) = watch::channel(None);
        let second_flush = tokio::spawn({
            let flusher = flusher.clone();
            async move {
                flusher
                    .flush_after(
                        &second,
                        epoch,
                        2,
                        durable,
                        &PredecessorCommit::new(Some(first_rx)),
                    )
                    .await
            }
        });
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        assert!(!second_flush.is_finished());
        assert_eq!(
            manifest_store
                .latest()
                .await
                .unwrap()
                .unwrap()
                .current_generation,
            1
        );

        flusher.flush(&first, epoch, 1, durable).await.unwrap();
        first_tx.send_replace(Some(true));
        second_flush.await.unwrap().unwrap();
        let published = manifest_store.latest().await.unwrap().unwrap();
        assert_eq!(published.current_generation, 3);
        assert_eq!(
            published
                .sstables
                .iter()
                .map(|sstable| sstable.generation)
                .collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert_eq!(published.replay_after_wal_entry_position, 2);

        let (failed_tx, failed_rx) = watch::channel(None);
        failed_tx.send_replace(Some(false));
        let refused = flusher
            .flush_after(
                &third,
                epoch,
                3,
                durable,
                &PredecessorCommit::new(Some(failed_rx)),
            )
            .await
            .unwrap_err();
        assert!(matches!(refused, Error::Internal { .. }), "{refused}");
        assert_eq!(manifest_store.latest().await.unwrap().unwrap(), published);
    }

    /// A flushed generation records what it holds, read back off storage.
    ///
    /// The read goes through the persisted protobuf on purpose: a consumer
    /// decides whether to open a generation from these numbers, so a field that
    /// never reached storage is the failure worth catching.
    #[tokio::test]
    async fn flushed_sstable_records_what_it_holds() {
        let fixture = FlushFixture::new().await;
        let schema = create_test_schema();
        let mut memtable = MemTable::new(schema.clone(), 1, vec![]).unwrap();
        let rows = 10;
        let frag_id = memtable
            .insert(create_test_batch(&schema, rows))
            .await
            .unwrap();
        let accounted = memtable.batch_store().row_bytes() as u64;

        let entry = fixture.flush_and_read_back(&memtable, frag_id + 1).await;

        assert_eq!(entry.physical_rows, Some(rows as u64));
        assert_eq!(entry.in_memory_bytes, Some(accounted));
        // The MemTable's own accounting, so above the raw payload (4 bytes per
        // `id`) and not the encoded file size.
        let payload = rows as u64 * std::mem::size_of::<i32>() as u64;
        assert!(
            entry.in_memory_bytes.unwrap() > payload,
            "recorded {:?} should exceed the raw payload {payload}",
            entry.in_memory_bytes
        );
        // No primary key here: absent, not zero, which a consumer would read as
        // costing nothing.
        assert_eq!(entry.primary_key_bytes, None);
    }

    /// Blob payloads in packed and dedicated sidecars count on top of the
    /// MemTable's rows; an inline payload is already in them.
    #[tokio::test]
    async fn flushed_sstable_counts_blob_sidecar_payloads() {
        use crate::blob::{BlobDescriptor, BlobDescriptorArrayBuilder};

        let fixture = FlushFixture::new().await;
        let mut blobs = BlobDescriptorArrayBuilder::new("blob");
        for blob in [
            BlobDescriptor::Inline { data: "abc".into() },
            BlobDescriptor::Packed {
                blob_id: 1,
                offset: 0,
                size: 20,
            },
            BlobDescriptor::Dedicated {
                blob_id: 2,
                size: 1000,
            },
        ] {
            blobs.push(blob).unwrap();
        }
        let (field, blobs) = blobs.finish().unwrap().into_parts();
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            field,
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3])), blobs],
        )
        .unwrap();
        let mut memtable = MemTable::new(schema, 1, vec![]).unwrap();
        let frag_id = memtable.insert(batch).await.unwrap();
        let rows = memtable.batch_store().row_bytes() as u64;

        let entry = fixture.flush_and_read_back(&memtable, frag_id + 1).await;

        assert_eq!(entry.in_memory_bytes, Some(rows + 20 + 1000));
    }

    /// With a primary key, its size is recorded too -- the term neither of the
    /// others carries, since a narrow key over many rows and a wide key over
    /// few weigh the same in `in_memory_bytes`.
    #[tokio::test]
    async fn flushed_sstable_records_its_primary_key_size() {
        let fixture = FlushFixture::new().await;
        let schema = create_pk_schema();
        let mut memtable = MemTable::new(schema.clone(), 1, vec![0]).unwrap();
        let rows = 10;
        let frag_id = memtable
            .insert(create_test_batch(&schema, rows))
            .await
            .unwrap();

        let entry = fixture.flush_and_read_back(&memtable, frag_id + 1).await;

        // `id` is a non-nullable Int32, so the key columns hold at least four
        // bytes a row and cannot reach the whole MemTable's size.
        let key_bytes = entry.primary_key_bytes.expect("a keyed table records it");
        assert!(
            key_bytes >= rows as u64 * std::mem::size_of::<i32>() as u64,
            "recorded {key_bytes} is below the raw key payload"
        );
        assert!(
            key_bytes < entry.in_memory_bytes.unwrap(),
            "keys ({key_bytes}) cannot outweigh the whole MemTable ({:?})",
            entry.in_memory_bytes
        );
    }

    /// A `SsTableWarmer` that counts calls and optionally fails.
    #[derive(Debug)]
    struct CountingWarmer {
        calls: Arc<std::sync::atomic::AtomicUsize>,
        fail: bool,
    }

    #[lance_derive::async_trait]
    impl SsTableWarmer for CountingWarmer {
        async fn warm(&self, _path: &str) -> Result<()> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if self.fail {
                Err(Error::io("simulated warm failure".to_string()))
            } else {
                Ok(())
            }
        }
    }

    /// Warming is a best-effort optimization, never a commit gate: a warmer that
    /// errors pre-commit must still let the flush commit the generation. The
    /// warm fires exactly once on the pre-commit path.
    #[tokio::test]
    async fn test_flusher_commits_when_warm_fails() {
        let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let manifest_store = Arc::new(ShardManifestStore::new(
            store.clone(),
            &base_path,
            "",
            shard_id,
            2,
        ));
        let (epoch, _manifest) = manifest_store.claim_epoch(0).await.unwrap();

        let schema = create_test_schema();
        let mut memtable = MemTable::new(schema.clone(), 1, vec![]).unwrap();
        let frag_id = memtable
            .insert(create_test_batch(&schema, 10))
            .await
            .unwrap();
        let durable = frag_id + 1;

        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let warmer: Arc<dyn SsTableWarmer> = Arc::new(CountingWarmer {
            calls: calls.clone(),
            fail: true,
        });

        let flusher = MemTableFlusher::new(
            store.clone(),
            base_path,
            base_uri,
            "",
            shard_id,
            manifest_store.clone(),
        )
        .with_warmer(Some(warmer));
        // Flush must succeed despite the warmer erroring.
        let result = flusher.flush(&memtable, epoch, 1, durable).await.unwrap();

        assert_eq!(result.sstable.generation, 1);
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "pre-commit warm fires exactly once"
        );
        let updated = manifest_store.latest().await.unwrap().unwrap();
        assert_eq!(
            updated.sstables.len(),
            1,
            "generation still committed after a failed warm"
        );
    }

    /// Flushing a generation with within-generation duplicate PKs writes a
    /// deletion vector so the SSTable dataset exposes newest-per-PK on scan.
    #[tokio::test]
    async fn test_flush_writes_dedup_deletion_vector() {
        use futures::TryStreamExt;

        let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let manifest_store = Arc::new(ShardManifestStore::new(
            store.clone(),
            &base_path,
            "",
            shard_id,
            2,
        ));
        let (epoch, _manifest) = manifest_store.claim_epoch(0).await.unwrap();

        let schema = create_pk_schema();
        let mut memtable = MemTable::new(schema.clone(), 1, vec![0]).unwrap();
        // Append order (newest last): id=1 a->a2, id=2 b, id=3 c->c2.
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3, 1, 3])),
                Arc::new(StringArray::from(vec!["a", "b", "c", "a2", "c2"])),
            ],
        )
        .unwrap();
        let frag_id = memtable.insert(batch).await.unwrap();
        let durable = frag_id + 1;

        let flusher = MemTableFlusher::new(
            store.clone(),
            base_path,
            base_uri.clone(),
            "",
            shard_id,
            manifest_store,
        );
        let result = flusher.flush(&memtable, epoch, 1, durable).await.unwrap();
        assert_eq!(result.rows_flushed, 5, "all physical rows are written");

        // Scanning the SSTable must honor the deletion vector and
        // return only the newest version of each PK.
        let gen_uri = format!(
            "{}/_mem_wal/{}/{}",
            base_uri.trim_end_matches('/'),
            shard_id,
            result.sstable.path
        );
        let dataset = Dataset::open(&gen_uri).await.unwrap();
        let batches: Vec<RecordBatch> = dataset
            .scan()
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        let mut rows = std::collections::HashMap::new();
        for b in &batches {
            let ids = b
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let names = b
                .column_by_name("name")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            for i in 0..b.num_rows() {
                rows.insert(ids.value(i), names.value(i).to_string());
            }
        }

        assert_eq!(
            rows.len(),
            3,
            "deletion vector should leave newest-per-PK, got {:?}",
            rows
        );
        assert_eq!(rows.get(&1), Some(&"a2".to_string()));
        assert_eq!(rows.get(&2), Some(&"b".to_string()));
        assert_eq!(rows.get(&3), Some(&"c2".to_string()));
    }

    /// A rejected insert must leave the generation flushable as one fragment.
    #[rstest]
    #[case::indexed("indexed")]
    #[case::batch_only("batch_only")]
    #[case::batches_only("batches_only")]
    #[tokio::test]
    async fn test_dictionary_capacity_rejected_before_insert(#[case] mode: &str) {
        let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let manifest_store = Arc::new(ShardManifestStore::new(
            store.clone(),
            &base_path,
            "",
            shard_id,
            2,
        ));
        let (epoch, _manifest) = manifest_store.claim_epoch(0).await.unwrap();

        let schema = Arc::new(ArrowSchema::new(vec![
            create_pk_schema().field(0).clone(),
            Field::new(
                "name",
                DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)),
                true,
            ),
        ]));
        let mut memtable = MemTable::new(schema.clone(), 1, vec![0]).unwrap();
        let batch = |start| {
            let values =
                StringArray::from_iter_values((start..start + 100).map(|i| format!("v{i}")));
            let names = DictionaryArray::<Int8Type>::try_new(
                (0..100).collect::<Int8Array>(),
                Arc::new(values),
            )
            .unwrap();
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from_iter_values(start..start + 100)),
                    Arc::new(names),
                ],
            )
            .unwrap()
        };
        memtable.insert(batch(0)).await.unwrap();
        let pk_bytes = memtable.pk_bytes();
        let error = match mode {
            "indexed" => memtable.insert(batch(100)).await.map(|_| ()),
            "batch_only" => memtable.insert_batch_only(batch(100)).await.map(|_| ()),
            "batches_only" => memtable
                .insert_batches_only(vec![batch(100)])
                .await
                .map(|_| ()),
            _ => unreachable!(),
        }
        .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("200 distinct encoded values"));
        assert!(error.to_string().contains("capacity of 128"));
        assert_eq!(memtable.row_count(), 100);
        assert_eq!(memtable.batch_count(), 1);
        assert_eq!(memtable.pk_bytes(), pk_bytes);

        let flusher = MemTableFlusher::new(
            store,
            base_path,
            base_uri.clone(),
            "",
            shard_id,
            manifest_store,
        );
        let result = flusher.flush(&memtable, epoch, 1, 1).await.unwrap();
        let uri = format!("{base_uri}/_mem_wal/{shard_id}/{}", result.sstable.path);
        let dataset = Dataset::open(&uri).await.unwrap();
        assert_eq!(dataset.get_fragments().len(), 1);
        let scanned = dataset.scan().try_into_batch().await.unwrap();
        assert_eq!(scanned.num_rows(), 100);
        let expected = batch(0);
        assert_eq!(&scanned["id"], &expected["id"]);
        assert_eq!(&scanned["name"], &expected["name"]);
    }

    /// Flushing a memtable with a primary-key index writes a standalone sidecar
    /// BTree at `{gen}/_pk_index` that the block-list can reopen by path and
    /// probe by value — including for a within-gen-superseded PK (existence,
    /// not visibility).
    #[tokio::test]
    async fn sstable_pk_index_sidecar_is_probeable() {
        use lance_core::cache::LanceCache;
        use lance_index::metrics::NoOpMetricsCollector;
        use lance_index::registry::IndexPluginRegistry;
        use lance_index::scalar::lance_format::LanceIndexStore;
        use lance_index::scalar::{SargableQuery, SearchResult};

        use super::super::super::index::IndexStore;
        use crate::dataset::mem_wal::util::pk_index_path;
        use datafusion::common::ScalarValue;

        let (store, base_path, _base_uri, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let manifest_store = Arc::new(ShardManifestStore::new(
            store.clone(),
            &base_path,
            "",
            shard_id,
            2,
        ));
        let (epoch, _manifest) = manifest_store.claim_epoch(0).await.unwrap();

        // Primary-key index on `id`, no user indexes.
        let schema = create_pk_schema();
        let mut memtable = MemTable::new(schema.clone(), 1, vec![0]).unwrap();
        let mut registry = IndexStore::new();
        registry.enable_pk_index(&[("id".to_string(), 0)]);
        memtable.set_indexes(registry);

        // id=1 updated in-gen (a -> a2); id=2 unique.
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 1])),
                Arc::new(StringArray::from(vec!["a", "b", "a2"])),
            ],
        )
        .unwrap();
        let frag_id = memtable.insert(batch).await.unwrap();
        let durable = frag_id + 1;

        let flusher = MemTableFlusher::new(
            store.clone(),
            base_path.clone(),
            _base_uri.clone(),
            "",
            shard_id,
            manifest_store.clone(),
        );
        let result = flusher
            .flush_with_indexes(&memtable, epoch, &[], 1, durable)
            .await
            .unwrap();

        // Reopen the sidecar directly by path (the block-list's route).
        let gen_path = base_path
            .clone()
            .join("_mem_wal")
            .join(shard_id.to_string())
            .join(result.sstable.path.as_str());
        let index_store = Arc::new(LanceIndexStore::new(
            store.clone(),
            pk_index_path(&gen_path),
            Arc::new(LanceCache::no_cache()),
        ));
        let registry = IndexPluginRegistry::with_default_plugins();
        let plugin = registry.get_plugin_by_name("BTree").unwrap();
        let details =
            prost_types::Any::from_msg(&lance_index::pbold::BTreeIndexDetails::default()).unwrap();
        let index = plugin
            .load_index(
                index_store,
                &details,
                lance_index::scalar::btree::BTREE_INDEX_VERSION,
                None,
                &LanceCache::no_cache(),
            )
            .await
            .unwrap();

        let contains = |id: i32| {
            let index = index.clone();
            async move {
                let result = index
                    .search(
                        &SargableQuery::Equals(ScalarValue::Int32(Some(id))),
                        &NoOpMetricsCollector,
                    )
                    .await
                    .unwrap();
                match result {
                    SearchResult::Exact(s) | SearchResult::AtMost(s) | SearchResult::AtLeast(s) => {
                        !s.is_empty()
                    }
                }
            }
        };
        // Both PKs present (id=1 even though its first version was superseded);
        // an absent PK is not.
        assert!(contains(1).await);
        assert!(contains(2).await);
        assert!(!contains(99).await);
    }

    /// Regression: production dispatches a PK-only flush (a primary key, no
    /// secondary index) to `flush`, not `flush_with_indexes`. `flush` must still
    /// write the PK dedup sidecar, otherwise cross-generation dedup fails with
    /// `page_lookup.lance not found`.
    #[tokio::test]
    async fn plain_flush_writes_pk_sidecar() {
        use lance_core::cache::LanceCache;
        use lance_index::metrics::NoOpMetricsCollector;
        use lance_index::registry::IndexPluginRegistry;
        use lance_index::scalar::lance_format::LanceIndexStore;
        use lance_index::scalar::{SargableQuery, SearchResult};

        use super::super::super::index::IndexStore;
        use crate::dataset::mem_wal::util::pk_index_path;
        use datafusion::common::ScalarValue;

        let (store, base_path, _base_uri, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let manifest_store = Arc::new(ShardManifestStore::new(
            store.clone(),
            &base_path,
            "",
            shard_id,
            2,
        ));
        let (epoch, _manifest) = manifest_store.claim_epoch(0).await.unwrap();

        // Primary-key index on `id`, no user indexes.
        let schema = create_pk_schema();
        let mut memtable = MemTable::new(schema.clone(), 1, vec![0]).unwrap();
        let mut registry = IndexStore::new();
        registry.enable_pk_index(&[("id".to_string(), 0)]);
        memtable.set_indexes(registry);

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(StringArray::from(vec!["a", "b"])),
            ],
        )
        .unwrap();
        let frag_id = memtable.insert(batch).await.unwrap();
        let durable = frag_id + 1;

        let flusher = MemTableFlusher::new(
            store.clone(),
            base_path.clone(),
            _base_uri.clone(),
            "",
            shard_id,
            manifest_store.clone(),
        );
        // The plain-flush path — what the writer dispatches to with no indexes.
        let result = flusher.flush(&memtable, epoch, 1, durable).await.unwrap();

        let gen_path = base_path
            .clone()
            .join("_mem_wal")
            .join(shard_id.to_string())
            .join(result.sstable.path.as_str());
        let index_store = Arc::new(LanceIndexStore::new(
            store.clone(),
            pk_index_path(&gen_path),
            Arc::new(LanceCache::no_cache()),
        ));
        let registry = IndexPluginRegistry::with_default_plugins();
        let plugin = registry.get_plugin_by_name("BTree").unwrap();
        let details =
            prost_types::Any::from_msg(&lance_index::pbold::BTreeIndexDetails::default()).unwrap();
        let index = plugin
            .load_index(
                index_store,
                &details,
                lance_index::scalar::btree::BTREE_INDEX_VERSION,
                None,
                &LanceCache::no_cache(),
            )
            .await
            .unwrap();

        let contains = |id: i32| {
            let index = index.clone();
            async move {
                let result = index
                    .search(
                        &SargableQuery::Equals(ScalarValue::Int32(Some(id))),
                        &NoOpMetricsCollector,
                    )
                    .await
                    .unwrap();
                match result {
                    SearchResult::Exact(s) | SearchResult::AtMost(s) | SearchResult::AtLeast(s) => {
                        !s.is_empty()
                    }
                }
            }
        };
        assert!(contains(1).await);
        assert!(contains(2).await);
        assert!(!contains(99).await);
    }

    /// Covers `finalize_generation` writing both a deletion vector *and*
    /// indexes into the same manifest — the deletion-only and index-only
    /// paths are exercised by sibling tests.
    #[tokio::test]
    async fn test_flush_with_indexes_and_dedup_deletion_vector() {
        use super::super::super::index::IndexStore;
        use crate::index::DatasetIndexExt;
        use futures::TryStreamExt;

        let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let manifest_store = Arc::new(ShardManifestStore::new(
            store.clone(),
            &base_path,
            "",
            shard_id,
            2,
        ));
        let (epoch, _manifest) = manifest_store.claim_epoch(0).await.unwrap();

        // BTree on the non-PK `name` column so the index sees the dedup set.
        let index_specs = vec![MemIndexSpec::btree("name_btree", 1, "name")];

        let schema = create_pk_schema();
        let mut memtable = MemTable::new(schema.clone(), 1, vec![0]).unwrap();
        let registry =
            IndexStore::from_specs(&index_specs, &test_lance_schema(), 100_000, 1_000).unwrap();
        memtable.set_indexes(registry);

        // Duplicate PKs in append order: id=1 a->a2, id=2 b, id=3 c->c2.
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3, 1, 3])),
                Arc::new(StringArray::from(vec!["a", "b", "c", "a2", "c2"])),
            ],
        )
        .unwrap();
        let frag_id = memtable.insert(batch).await.unwrap();
        let durable = frag_id + 1;

        let flusher = MemTableFlusher::new(
            store.clone(),
            base_path.clone(),
            base_uri.clone(),
            "",
            shard_id,
            manifest_store.clone(),
        );
        let result = flusher
            .flush_with_indexes(&memtable, epoch, &index_specs, 1, durable)
            .await
            .unwrap();
        assert_eq!(result.rows_flushed, 5, "all physical rows are written");

        let gen_uri = format!(
            "{}/_mem_wal/{}/{}",
            base_uri.trim_end_matches('/'),
            shard_id,
            result.sstable.path
        );
        let dataset = Dataset::open(&gen_uri).await.unwrap();
        assert_eq!(
            dataset.version().version,
            1,
            "SSTable dataset must be a single-version dataset"
        );

        // Index half of the combined manifest.
        let indices = dataset.load_indices().await.unwrap();
        assert_eq!(indices.len(), 1);
        assert_eq!(indices[0].name, "name_btree");

        // Deletion-vector half: scan returns newest-per-PK.
        let batches: Vec<RecordBatch> = dataset
            .scan()
            .try_into_stream()
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let mut rows = std::collections::HashMap::new();
        for b in &batches {
            let ids = b
                .column_by_name("id")
                .unwrap()
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let names = b
                .column_by_name("name")
                .unwrap()
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            for i in 0..b.num_rows() {
                rows.insert(ids.value(i), names.value(i).to_string());
            }
        }
        assert_eq!(
            rows.len(),
            3,
            "deletion vector should leave newest-per-PK, got {:?}",
            rows
        );
        assert_eq!(rows.get(&1), Some(&"a2".to_string()));
        assert_eq!(rows.get(&2), Some(&"b".to_string()));
        assert_eq!(rows.get(&3), Some(&"c2".to_string()));

        // The BTree on `name` must not surface a stale value: a hit for the
        // pre-update "a" would mean the indexed path ignored the deletion
        // vector.
        let stale_hits = dataset
            .scan()
            .filter("name = 'a'")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(
            stale_hits.num_rows(),
            0,
            "older name 'a' for id=1 must be filtered out by the deletion vector"
        );
        let fresh_hits = dataset
            .scan()
            .filter("name = 'a2'")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(fresh_hits.num_rows(), 1);
    }

    #[tokio::test]
    async fn test_flusher_with_btree_index() {
        use super::super::super::index::IndexStore;
        use crate::index::DatasetIndexExt;

        let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let manifest_store = Arc::new(ShardManifestStore::new(
            store.clone(),
            &base_path,
            "",
            shard_id,
            2,
        ));

        // Claim shard
        let (epoch, _manifest) = manifest_store.claim_epoch(0).await.unwrap();

        // Create index config for the 'id' column (field_id = 0)
        let index_specs = vec![MemIndexSpec::btree("id_btree", 0, "id")];

        let schema = create_test_schema();
        let mut memtable = MemTable::new(schema.clone(), 1, vec![]).unwrap();

        // Set up in-memory index registry so preprocessed data path is used
        let registry =
            IndexStore::from_specs(&index_specs, &test_lance_schema(), 100_000, 1_000).unwrap();
        memtable.set_indexes(registry);

        let frag_id = memtable
            .insert(create_test_batch(&schema, 10))
            .await
            .unwrap();

        // Simulate WAL flush
        let durable = frag_id + 1;

        let flusher = MemTableFlusher::new(
            store.clone(),
            base_path.clone(),
            base_uri.clone(),
            "",
            shard_id,
            manifest_store.clone(),
        );
        let result = flusher
            .flush_with_indexes(&memtable, epoch, &index_specs, 1, durable)
            .await
            .unwrap();

        assert_eq!(result.sstable.generation, 1);
        assert_eq!(result.rows_flushed, 10);

        // Verify the SSTable dataset is a single-version dataset with the BTree index
        let gen_uri = format!("{}/_mem_wal/{}/{}", base_uri, shard_id, result.sstable.path);
        let dataset = Dataset::open(&gen_uri).await.unwrap();
        assert_eq!(
            dataset.version().version,
            1,
            "SSTable dataset must be a single-version dataset"
        );
        let indices = dataset.load_indices().await.unwrap();

        assert_eq!(indices.len(), 1);
        assert_eq!(indices[0].name, "id_btree");

        // Verify query results are correct
        // The test data has ids 0-9, so querying for id = 5 should return 1 row
        let batch = dataset
            .scan()
            .filter("id = 5")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(batch.num_rows(), 1);
        let id_col = batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow_array::Int32Array>()
            .unwrap();
        assert_eq!(id_col.value(0), 5);

        // Verify the query plan uses the BTree index
        let mut scan = dataset.scan();
        scan.filter("id = 5").unwrap();
        scan.prefilter(true);
        let plan = scan.create_plan().await.unwrap();
        crate::utils::test::assert_plan_node_equals(
            plan,
            "LanceRead: ...full_filter=id = Int32(5)...
  ScalarIndexQuery: query=[id = 5]@id_btree(BTree), indexed_rows=10/10",
        )
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn test_flusher_with_hnsw_index() {
        use super::super::super::index::IndexStore;
        use crate::index::DatasetIndexExt;
        use arrow_array::{FixedSizeListArray, Float32Array};
        use lance_linalg::distance::DistanceType;

        let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let manifest_store = Arc::new(ShardManifestStore::new(
            store.clone(),
            &base_path,
            "",
            shard_id,
            2,
        ));

        // Claim shard
        let (epoch, _manifest) = manifest_store.claim_epoch(0).await.unwrap();

        let vector_dim = 8;
        let num_vectors = 300;

        let vector_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, false)),
                    vector_dim as i32,
                ),
                false,
            ),
        ]));

        // Generate random-ish vectors.
        let vectors: Vec<f32> = (0..num_vectors * vector_dim)
            .map(|i| ((i as f32 * 0.1).sin() + (i as f32 * 0.05).cos()) * 0.5)
            .collect();
        let vectors_array = Float32Array::from(vectors);

        // Create HNSW index config (field_id = 1 for vector column)
        let index_specs = vec![MemIndexSpec::hnsw(
            "vector_hnsw",
            1,
            "vector",
            DistanceType::L2,
        )];

        let mut memtable = MemTable::new(vector_schema.clone(), 1, vec![]).unwrap();
        let registry =
            IndexStore::from_specs(&index_specs, &test_lance_schema(), num_vectors, 100).unwrap();
        memtable.set_indexes(registry);

        // Create test batch with vectors
        let ids = Int32Array::from_iter_values(0..num_vectors as i32);
        // Use the field from the schema to ensure nullability matches
        let inner_field = Arc::new(Field::new("item", DataType::Float32, false));
        let vectors_fsl_data = FixedSizeListArray::try_new(
            inner_field,
            vector_dim as i32,
            Arc::new(vectors_array),
            None,
        )
        .unwrap();
        let batch = RecordBatch::try_new(
            vector_schema.clone(),
            vec![Arc::new(ids), Arc::new(vectors_fsl_data)],
        )
        .unwrap();

        let frag_id = memtable.insert(batch).await.unwrap();

        // Simulate WAL flush
        let durable = frag_id + 1;

        let flusher = MemTableFlusher::new(
            store.clone(),
            base_path.clone(),
            base_uri.clone(),
            "",
            shard_id,
            manifest_store.clone(),
        );
        let result = flusher
            .flush_with_indexes(&memtable, epoch, &index_specs, 1, durable)
            .await
            .unwrap();

        assert_eq!(result.sstable.generation, 1);
        assert_eq!(result.rows_flushed, num_vectors);

        // Verify the SSTable dataset is a single-version dataset with the HNSW index
        let gen_uri = format!("{}/_mem_wal/{}/{}", base_uri, shard_id, result.sstable.path);
        let dataset = Dataset::open(&gen_uri).await.unwrap();
        assert_eq!(
            dataset.version().version,
            1,
            "SSTable dataset must be a single-version dataset"
        );
        let indices = dataset.load_indices().await.unwrap();

        assert_eq!(indices.len(), 1);
        assert_eq!(indices[0].name, "vector_hnsw");

        // End-to-end query: pick a row from the SSTable dataset, query for
        // it, and verify the index path returns it as the nearest neighbor.
        // This exercises the on-disk HNSW + SQ8 format including the IVF
        // partition routing and the storage_metadata ScalarQuantizationMetadata
        // deserialization.
        let scanned: Vec<RecordBatch> = {
            use futures::TryStreamExt;
            dataset
                .scan()
                .try_into_stream()
                .await
                .unwrap()
                .try_collect()
                .await
                .unwrap()
        };
        let total_scanned: usize = scanned.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total_scanned, num_vectors);

        // Query with the first vector in the dataset; it must come back as
        // the nearest neighbor with distance ~0.
        let first_vec_values: Vec<f32> = (0..vector_dim)
            .map(|i| ((i as f32 * 0.1).sin() + (i as f32 * 0.05).cos()) * 0.5)
            .collect();
        let query = Float32Array::from(first_vec_values);
        let mut scan = dataset.scan();
        scan.nearest("vector", &query, 5).unwrap();
        scan.fast_search();
        let batch = scan.try_into_batch().await.unwrap();
        assert!(batch.num_rows() > 0, "query returned no rows");
        let dist_col = batch
            .column_by_name("_distance")
            .expect("_distance column missing")
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap();
        assert!(
            dist_col.value(0) < 1e-3,
            "expected near-zero distance for self-match, got {}",
            dist_col.value(0)
        );

        // Verify the query plan uses the HNSW vector index
        let mut scan = dataset.scan();
        scan.nearest("vector", &query, 5).unwrap();
        scan.fast_search();
        let plan = scan.create_plan().await.unwrap();
        let plan_str = format!(
            "{}",
            datafusion::physical_plan::displayable(plan.as_ref()).indent(true)
        );
        assert!(
            plan_str.contains("ANNSubIndex: name=vector_hnsw, k=5"),
            "query plan must use HNSW index, got: {plan_str}"
        );
        assert!(
            plan_str.contains("ANNIvfPartition:"),
            "query plan must use IVF partition, got: {plan_str}"
        );
    }

    /// A flushed cosine index ranks L2 against a normalized query, so it must
    /// store normalized vectors.
    #[tokio::test]
    async fn test_flusher_cosine_index_ranks_unnormalized_vectors() {
        use super::super::super::index::IndexStore;
        use arrow_array::{FixedSizeListArray, Float32Array};
        use lance_linalg::distance::DistanceType;

        let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let manifest_store = Arc::new(ShardManifestStore::new(
            store.clone(),
            &base_path,
            "",
            shard_id,
            2,
        ));
        let (epoch, _manifest) = manifest_store.claim_epoch(0).await.unwrap();

        // Norms spread over 0.2..5.0, so ranking by L2 against raw vectors
        // would disagree with cosine.
        let (dim, num_vectors) = (32usize, 2000usize);
        let mut seed: u64 = 42;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        let mut vectors = Vec::with_capacity(num_vectors * dim);
        for _ in 0..num_vectors {
            let row: Vec<f32> = (0..dim).map(|_| next()).collect();
            let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            let target = 0.2 + 4.8 * (next() * 0.5 + 0.5);
            vectors.extend(row.iter().map(|x| x * target / norm));
        }
        let query: Vec<f32> = (0..dim).map(|_| next()).collect();
        let cosine_distance = |id: usize| {
            lance_linalg::distance::cosine_distance(&query, &vectors[id * dim..][..dim])
        };
        let mut by_distance: Vec<usize> = (0..num_vectors).collect();
        by_distance.sort_by(|a, b| cosine_distance(*a).total_cmp(&cosine_distance(*b)));
        let nearest: std::collections::HashSet<i32> =
            by_distance[..10].iter().map(|id| *id as i32).collect();

        let item = Arc::new(Field::new("item", DataType::Float32, false));
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(item.clone(), dim as i32),
                false,
            ),
        ]));
        let index_specs = vec![MemIndexSpec::hnsw(
            "vector_hnsw",
            1,
            "vector",
            DistanceType::Cosine,
        )];
        let mut memtable = MemTable::new(schema.clone(), 1, vec![]).unwrap();
        let lance_schema = lance_core::datatypes::Schema::try_from(schema.as_ref()).unwrap();
        memtable.set_indexes(
            IndexStore::from_specs(&index_specs, &lance_schema, num_vectors, 100).unwrap(),
        );
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from_iter_values(0..num_vectors as i32)),
                Arc::new(
                    FixedSizeListArray::try_new(
                        item,
                        dim as i32,
                        Arc::new(Float32Array::from(vectors.clone())),
                        None,
                    )
                    .unwrap(),
                ),
            ],
        )
        .unwrap();
        let frag_id = memtable.insert(batch).await.unwrap();

        let flusher = MemTableFlusher::new(
            store.clone(),
            base_path.clone(),
            base_uri.clone(),
            "",
            shard_id,
            manifest_store.clone(),
        );
        let result = flusher
            .flush_with_indexes(&memtable, epoch, &index_specs, 1, frag_id + 1)
            .await
            .unwrap();
        let gen_uri = format!("{}/_mem_wal/{}/{}", base_uri, shard_id, result.sstable.path);
        let dataset = Dataset::open(&gen_uri).await.unwrap();

        let mut scan = dataset.scan();
        scan.nearest("vector", &Float32Array::from(query.clone()), 10)
            .unwrap();
        scan.distance_metric(DistanceType::Cosine);
        // A wide search list keeps graph recall out of what this measures.
        scan.ef(500);
        scan.fast_search();
        let batch = scan.try_into_batch().await.unwrap();
        let ids = batch["id"].as_any().downcast_ref::<Int32Array>().unwrap();
        let distances = batch["_distance"]
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap();

        let found = ids
            .values()
            .iter()
            .filter(|id| nearest.contains(id))
            .count();
        assert!(found >= 9, "recall@10 was {found}/10");
        // The scanner converts SQ scores to public cosine distance units.
        for (id, distance) in ids.values().iter().zip(distances.values()) {
            let expected = cosine_distance(*id as usize);
            assert!(
                (distance - expected).abs() < 0.025,
                "id={id} reported {distance}, expected {expected}"
            );
        }
    }

    #[tokio::test]
    async fn test_flusher_with_fts_index() {
        use super::super::super::index::IndexStore;
        use crate::index::DatasetIndexExt;
        use arrow_array::StringArray;
        use arrow_schema::{DataType, Field, Schema as ArrowSchema};
        use std::sync::Arc;

        let (store, base_path, base_uri, _temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let manifest_store = Arc::new(ShardManifestStore::new(
            store.clone(),
            &base_path,
            "",
            shard_id,
            2,
        ));

        // Claim shard
        let (epoch, _manifest) = manifest_store.claim_epoch(0).await.unwrap();

        // Create schema with text column
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("text", DataType::Utf8, true),
        ]));

        // Create FTS index config (field_id = 1 for text column)
        let index_specs = vec![MemIndexSpec::fts("text_fts", 1, "text")];

        let mut memtable = MemTable::new(schema.clone(), 1, vec![]).unwrap();

        // Set up in-memory index registry
        let registry =
            IndexStore::from_specs(&index_specs, &test_lance_schema(), 100_000, 1_000).unwrap();
        memtable.set_indexes(registry);

        // Create test batch with text data
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(arrow_array::Int32Array::from(vec![1, 2, 3])),
                Arc::new(StringArray::from(vec![
                    "hello world",
                    "quick brown fox",
                    "lazy dog jumps",
                ])),
            ],
        )
        .unwrap();

        let frag_id = memtable.insert(batch).await.unwrap();

        // Simulate WAL flush
        let durable = frag_id + 1;

        let flusher = MemTableFlusher::new(
            store.clone(),
            base_path.clone(),
            base_uri.clone(),
            "",
            shard_id,
            manifest_store.clone(),
        );
        let result = flusher
            .flush_with_indexes(&memtable, epoch, &index_specs, 1, durable)
            .await
            .unwrap();

        assert_eq!(result.sstable.generation, 1);
        assert_eq!(result.rows_flushed, 3);
        // The posting merge runs on the CPU pool, never on this runtime's thread,
        // so it cannot stall the runtime's timers and I/O.
        assert_eq!(
            super::super::super::index::posting_merges_on_this_thread(),
            0
        );

        // Verify the SSTable dataset is a single-version dataset with the FTS index
        let gen_uri = format!("{}/_mem_wal/{}/{}", base_uri, shard_id, result.sstable.path);
        let dataset = Dataset::open(&gen_uri).await.unwrap();
        assert_eq!(
            dataset.version().version,
            1,
            "SSTable dataset must be a single-version dataset"
        );
        let indices = dataset.load_indices().await.unwrap();

        assert_eq!(indices.len(), 1);
        assert_eq!(indices[0].name, "text_fts");
        assert_eq!(indices[0].index_version, INVERTED_INDEX_VERSION_V2 as i32);

        // Verify FTS query returns correct results
        // Searching for "hello" should find the first document
        use lance_index::scalar::FullTextSearchQuery;
        let batch = dataset
            .scan()
            .full_text_search(FullTextSearchQuery::new("hello".to_owned()))
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(batch.num_rows(), 1);
        let id_col = batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow_array::Int32Array>()
            .unwrap();
        assert_eq!(
            id_col.value(0),
            1,
            "Should find document with 'hello world'"
        );

        // Searching for "fox" should find the second document
        let batch = dataset
            .scan()
            .full_text_search(FullTextSearchQuery::new("fox".to_owned()))
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(batch.num_rows(), 1);
        let id_col = batch
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow_array::Int32Array>()
            .unwrap();
        assert_eq!(
            id_col.value(0),
            2,
            "Should find document with 'quick brown fox'"
        );

        // Verify the query plan uses the FTS index
        let mut scan = dataset.scan();
        scan.full_text_search(FullTextSearchQuery::new("hello".to_owned()))
            .unwrap();
        let plan = scan.create_plan().await.unwrap();
        crate::utils::test::assert_plan_node_equals(
            plan,
            "ProjectionExec: expr=[id@2 as id, text@3 as text, _score@1 as _score]
  LanceRead: ..., source=stream(_rowaddr)
    MatchQuery: column=text, query=[hello]",
        )
        .await
        .unwrap();
    }

    /// Flush one memtable holding `batch`, maintaining `spec`, and return the
    /// indexes the generation records.
    async fn flush_one(spec: MemIndexSpec, batch: RecordBatch) -> Result<Vec<IndexMetadata>> {
        use crate::index::DatasetIndexExt;

        let (generation, _dir) = flush_generation(spec, batch).await?;
        Ok(generation.load_indices().await?.as_ref().clone())
    }

    /// The generation written by flushing `batch` with the index `spec`, and the
    /// directory holding it.
    async fn flush_generation(
        spec: MemIndexSpec,
        batch: RecordBatch,
    ) -> Result<(Dataset, TempDir)> {
        use crate::dataset::mem_wal::index::IndexStore;

        let (store, base_path, base_uri, temp_dir) = create_local_store().await;
        let shard_id = Uuid::new_v4();
        let manifest_store = Arc::new(ShardManifestStore::new(
            store.clone(),
            &base_path,
            "",
            shard_id,
            2,
        ));
        let (epoch, _manifest) = manifest_store.claim_epoch(0).await.unwrap();
        let specs = vec![spec];
        let lance_schema =
            lance_core::datatypes::Schema::try_from(batch.schema().as_ref()).unwrap();
        let mut memtable = MemTable::new(batch.schema(), 1, vec![]).unwrap();
        memtable.set_indexes(IndexStore::from_specs(&specs, &lance_schema, 1000, 16).unwrap());
        let durable = memtable.insert(batch).await.unwrap() + 1;
        let result = MemTableFlusher::new(
            store,
            base_path,
            base_uri.clone(),
            "",
            shard_id,
            manifest_store,
        )
        .flush_with_indexes(&memtable, epoch, &specs, 1, durable)
        .await?;
        let generation = Dataset::open(&format!(
            "{}/_mem_wal/{}/{}",
            base_uri.trim_end_matches('/'),
            shard_id,
            result.sstable.path
        ))
        .await?;
        Ok((generation, temp_dir))
    }

    /// An index holding nothing writes no index: an empty list-element
    /// full-text index is not rebuilt as a whole-row one.
    #[tokio::test]
    async fn an_empty_index_is_left_out_of_the_generation() {
        use arrow_array::Array;
        use arrow_array::builder::{ListBuilder, StringBuilder};
        use lance_index::scalar::InvertedIndexParams;
        use lance_index::scalar::inverted::DocumentGranularity;

        let mut tags = ListBuilder::new(StringBuilder::new());
        tags.append(false);
        tags.append(true);
        let tags = tags.finish();
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("tags", tags.data_type().clone(), true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(Int32Array::from(vec![1, 2])), Arc::new(tags)],
        )
        .unwrap();
        let spec = MemIndexSpec::fts_with_params(
            "tags_fts",
            1,
            "tags",
            InvertedIndexParams::default().document_granularity(DocumentGranularity::ListElement),
        );
        assert!(flush_one(spec, batch).await.unwrap().is_empty());
    }

    /// The flush builds only scalar indexes; a vector plugin asking it to is
    /// refused by name.
    #[tokio::test]
    async fn a_vector_plugin_asking_the_flush_to_build_it_is_an_error() {
        use arrow_array::{FixedSizeListArray, Float32Array};
        use lance_linalg::distance::DistanceType;

        let item = Arc::new(Field::new("item", DataType::Float32, false));
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("vector", DataType::FixedSizeList(item.clone(), 2), false),
        ]));
        let vectors = FixedSizeListArray::try_new(
            item,
            2,
            Arc::new(Float32Array::from_iter_values((0..20).map(|i| i as f32))),
            None,
        )
        .unwrap();
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from((0..10).collect::<Vec<_>>())),
                Arc::new(vectors),
            ],
        )
        .unwrap();
        let spec = wrapped(
            MemIndexSpec::hnsw("vector_hnsw", 1, "vector", DistanceType::L2),
            Deviation::AsksForABuild,
        );
        let error = flush_one(spec, batch).await.unwrap_err();
        assert!(
            error.to_string().contains("vector_hnsw") && error.to_string().contains("Wrote"),
            "{error}"
        );
    }

    fn text_batch(texts: &[&str]) -> RecordBatch {
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("text", DataType::Utf8, true),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from_iter_values(0..texts.len() as i32)),
                Arc::new(StringArray::from(texts.to_vec())),
            ],
        )
        .unwrap()
    }

    /// A failed index flush fails the generation, and an index recorded under
    /// a name or fields other than its own is refused.
    #[rstest::rstest]
    #[case::fails(Deviation::FailsToFlush, "flush failed")]
    #[case::another_name(Deviation::RecordsAnotherName, "another_name")]
    #[tokio::test]
    async fn an_index_that_does_not_flush_as_itself_fails_the_flush(
        #[case] deviation: Deviation,
        #[case] message: &str,
    ) {
        let spec = wrapped(MemIndexSpec::fts("text_fts", 1, "text"), deviation);
        let error = flush_one(spec, text_batch(&["hello world"]))
            .await
            .unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
    }

    /// A flushed full-text index with word positions answers a phrase query.
    #[tokio::test]
    async fn a_full_text_index_with_positions_answers_phrases_once_flushed() {
        use lance_index::scalar::FullTextSearchQuery;
        use lance_index::scalar::InvertedIndexParams;
        use lance_index::scalar::inverted::query::{FtsQuery, PhraseQuery};

        let spec = MemIndexSpec::fts_with_params(
            "text_fts",
            1,
            "text",
            InvertedIndexParams::default().with_position(true),
        );
        let (generation, _dir) =
            flush_generation(spec, text_batch(&["quick brown fox", "brown quick"]))
                .await
                .unwrap();
        let found = generation
            .scan()
            .full_text_search(FullTextSearchQuery::new_query(FtsQuery::Phrase(
                PhraseQuery::new("quick brown".to_string()).with_column(Some("text".to_string())),
            )))
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let ids = found
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values()
            .to_vec();
        assert_eq!(ids, vec![0]);
    }

    /// A scalar build uses the plugin's flush parameters, whether the index
    /// hands over its rows or asks the flush to read the generation.
    #[rstest::rstest]
    #[case::training_data(Deviation::None)]
    #[case::build_from_generation(Deviation::AsksForABuild)]
    #[tokio::test]
    async fn a_scalar_build_uses_the_plugin_flush_params(#[case] deviation: Deviation) {
        use crate::dataset::mem_wal::index::test_plugin::wrapped_with_flush_params;
        use crate::index::{DatasetIndexExt, loading::DatasetIndexInternalExt};
        use lance_index::metrics::NoOpMetricsCollector;
        use lance_index::scalar::btree::BTreeParameters;
        use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};

        const ZONE_SIZE: u64 = 4;
        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree)
            .with_params(&serde_json::json!({ "zone_size": ZONE_SIZE }));
        let spec = wrapped_with_flush_params(
            MemIndexSpec::btree("id_btree", 0, "id"),
            deviation,
            Some(params),
        );
        let (generation, _dir) =
            flush_generation(spec, create_test_batch(&create_test_schema(), 10))
                .await
                .unwrap();

        let indices = generation.load_indices().await.unwrap();
        let built = indices
            .iter()
            .find(|index| index.name == "id_btree")
            .expect("the flush built the index");
        let derived = generation
            .open_scalar_index("id", &built.uuid, &NoOpMetricsCollector)
            .await
            .unwrap()
            .derive_index_params()
            .unwrap();
        let derived: BTreeParameters =
            serde_json::from_str(&derived.params.expect("B-tree parameters")).unwrap();
        assert_eq!(derived.zone_size, Some(ZONE_SIZE));
    }
}
