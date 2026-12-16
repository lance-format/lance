// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! SSTable compaction by reference.
//!
//! Compacts a shard's oldest SSTables into the base table with merge-insert
//! (keyed upsert) semantics without rewriting rows. Each SSTable's data file
//! joins the base where it lies, as a new fragment whose data file points at
//! the generation's `data/` directory through a registered base path. For a table with a
//! primary key, the compactor reads only the key and `_tombstone` columns,
//! looks up the incoming keys in the base, and writes deletion vectors for
//! replaced base rows and for superseded or deleted SSTable rows. The commit
//! that adopts the files also advances the shard's compaction watermark.
//!
//! ```text
//! _{dir_id}_mem_wal/{shard}/{random}_gen_{g}/data/{file}.lance
//!           │  adopted in place through the base path
//!           │  "__mem_wal_{dir_id}/{shard}/{random}_gen_{g}"
//!           ▼
//! Operation::Update { new_fragments: adopted files + deletion vectors,
//!                     updated_fragments: base rows replaced by incoming keys,
//!                     compacted_sstables: {shard: g} }
//! ```
//!
//! Index segments the SSTables carry are adopted afterwards, best effort,
//! when they are compatible with the base index, as one merged segment per
//! index and pass; every other index catches up through `optimize_indices`.
//!
//! Each generation's base is flagged `remove_when_unreferenced`: the commit
//! that drops its last reference removes it, whether that is a later pass
//! superseding the generation's rows, `compact_files`, or a delete.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use arrow_array::{Array, ArrayRef, RecordBatch};
use arrow_row::{OwnedRow, RowConverter, SortField};
use chrono::Utc;
use datafusion::common::{Column, ScalarValue};
use datafusion::logical_expr::{Expr, lit};
use futures::TryStreamExt;
use lance_core::utils::address::RowAddress;
use lance_core::utils::deletion::DeletionVector;
use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_core::{Error, ROW_ADDR, Result};
use lance_index::mem_wal::{CompactedSsTable, MemWalIndexDetails, SsTable};
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::scalar::RowAddrTranslator;
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_select::RowAddrTreeMap;
use lance_table::format::overlay::TOMBSTONE_FIELD_ID;
use lance_table::format::{BasePath, DataFile, Fragment, IndexMetadata};
use lance_table::io::deletion::{relative_deletion_file_path, write_deletion_file};
use lance_table_runtime::write::{AppliedDeletions, apply_deletions};
use log::{info, warn};
use roaring::{RoaringBitmap, RoaringTreemap};
use uuid::Uuid;

use super::TOMBSTONE;
use super::api::DatasetMemWalExt;
use super::util::{derived_store_params, sstable_uri};
use crate::Dataset;
use crate::dataset::DATA_DIR;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::index::LanceIndexStoreExt;
use crate::dataset::transaction::{Operation, Transaction, UpdateMode};
use crate::dataset::write::CommitBuilder;
use crate::index::{DatasetIndexExt, DatasetIndexInternalExt};

/// Prefix of the name of the base path that holds adopted SSTable files.
pub const MEM_WAL_BASE_NAME_PREFIX: &str = "__mem_wal";

/// Keys looked up in the base per scan; each scan probes the primary-key index
/// with one `IN` list of this many values.
const LOOKUP_CHUNK: usize = 8192;

/// A pass whose distinct keys number at least the base's rows divided by this
/// reads the base's key columns once instead of probing the index. Planning an
/// `IN` list costs about as much per key as scanning ten to twenty base rows.
const SCAN_LOOKUP_ROWS_PER_KEY: u64 = 16;

/// A fragment id that never appears in a manifest, used only to name the
/// deletion file of a fragment whose id is assigned at commit. The name is
/// then pinned through [`DeletionFile::path`](lance_table::format::DeletionFile).
const UNASSIGNED_FRAGMENT_ID: u64 = u64::MAX;

/// Name of the base path registered for the `data/` directory of the SSTable
/// at `folder` of shard `shard_id` in the MemWAL directory `dir_id`.
///
/// A data file path is a single object key segment on most stores, so each
/// adopted generation needs its own base rather than one per MemWAL directory.
pub fn mem_wal_base_name(dir_id: &str, shard_id: &Uuid, folder: &str) -> String {
    if dir_id.is_empty() {
        format!("{MEM_WAL_BASE_NAME_PREFIX}/{shard_id}/{folder}")
    } else {
        format!("{MEM_WAL_BASE_NAME_PREFIX}_{dir_id}/{shard_id}/{folder}")
    }
}

/// Whether `base` was registered for an adopted MemWAL SSTable.
pub fn is_mem_wal_base(base: &BasePath) -> bool {
    !base.is_dataset_root
        && base.name.as_deref().is_some_and(|name| {
            name.strip_prefix(MEM_WAL_BASE_NAME_PREFIX)
                .is_some_and(|rest| rest.starts_with('/') || rest.starts_with('_'))
        })
}

/// What one committed pass did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompactByReferenceStats {
    /// Base table version the pass committed.
    pub version: u64,
    /// Base table version of the separate commit that adopted the SSTables'
    /// index segments, made after [`Self::version`]. `None` when no segment
    /// was adopted. A caller continuing from the pass should read at least
    /// this version, or a commit planned on [`Self::version`] can conflict
    /// with the adoption.
    pub index_version: Option<u64>,
    /// Generation the shard's compaction watermark now covers.
    pub compacted_generation: u64,
    /// SSTables adopted as base fragments. An SSTable whose rows are all
    /// superseded or deleted is not adopted.
    pub adopted_fragments: usize,
    /// Live rows the adopted fragments contribute.
    pub adopted_rows: u64,
    /// Base rows deleted because an incoming key replaced or deleted them.
    pub deleted_base_rows: u64,
    /// SSTable rows hidden because a newer generation superseded them or they
    /// are tombstones.
    pub deleted_sstable_rows: u64,
    /// SSTable index segments adopted into base indexes. The segments a pass
    /// adopts for one index are merged, so each index gains one segment.
    pub adopted_index_segments: usize,
    /// Base paths of earlier adopted generations removed by the pass's commit,
    /// because its deletions dropped their last reference.
    pub removed_bases: usize,
    /// Commit attempts, counting the one that succeeded.
    pub attempts: u32,
    /// Wall-clock time of each step of the pass.
    pub timings: CompactByReferenceTimings,
}

/// Milliseconds a pass spent in each step. Steps that repeat on a commit
/// conflict sum over the attempts.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompactByReferenceTimings {
    /// Reading the SSTables' keys and resolving them newest-first.
    pub read_keys_ms: u64,
    /// Registering the generations' base paths (`UpdateBases`).
    pub register_bases_ms: u64,
    /// Looking up the incoming keys in the base.
    pub lookup_ms: u64,
    /// Writing deletion vectors and committing the `Update`.
    pub commit_ms: u64,
    /// Merging and committing the adopted index segments.
    pub adopt_indexes_ms: u64,
}

/// Result of [`CompactSsTablesByReference::execute`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompactByReferenceOutcome {
    /// The pass committed.
    Committed(CompactByReferenceStats),
    /// Another compactor already compacted every requested generation.
    Skipped {
        /// The shard's compaction watermark at the version that was read.
        compacted_generation: u64,
    },
}

/// Compact a shard's SSTables into the base table by reference.
///
/// ```no_run
/// # use std::sync::Arc;
/// # use lance::{Dataset, Result};
/// # use lance::dataset::mem_wal::compaction::{CompactSsTablesByReference, CompactByReferenceOutcome};
/// # use lance_index::mem_wal::SsTable;
/// # async fn run(dataset: Arc<Dataset>, dir_id: String, shard: uuid::Uuid, sstables: Vec<SsTable>) -> Result<()> {
/// let outcome = CompactSsTablesByReference::new(dataset, dir_id, shard, sstables)
///     .execute()
///     .await?;
/// if let CompactByReferenceOutcome::Committed(stats) = outcome {
///     println!("adopted {} rows at version {}", stats.adopted_rows, stats.version);
/// }
/// # Ok(()) }
/// ```
///
/// Returns [`Error::NotSupported`] when the pass cannot be done by reference,
/// so callers can fall back to a merge-insert compaction:
///
/// * the table uses stable row ids, whose updates must keep row ids;
/// * an SSTable is not one fragment with one data file in the base's data
///   storage version;
/// * the base has a non-nullable field that an SSTable does not hold.
#[derive(Debug, Clone)]
pub struct CompactSsTablesByReference {
    dataset: Arc<Dataset>,
    dir_id: String,
    shard_id: Uuid,
    sstables: Vec<SsTable>,
    adopt_indexes: bool,
    max_incoming_keys: usize,
    retry_timeout: Duration,
}

/// One SSTable, read for a pass.
struct LoadedSsTable {
    sstable: SsTable,
    fragment: Fragment,
    data_file: DataFile,
    physical_rows: u64,
    /// Offsets of the rows the SSTable's own deletion vector keeps.
    live: RoaringBitmap,
    /// Offsets the pass hides: superseded rows and tombstones.
    hidden: RoaringBitmap,
    dataset: Arc<Dataset>,
}

impl LoadedSsTable {
    /// Offsets of the rows the pass adopts.
    fn visible(&self) -> RoaringBitmap {
        &self.live - &self.hidden
    }
}

/// Incoming keys of a pass, in the row encoding of the primary key.
struct IncomingKeys {
    converter: RowConverter,
    keys: HashSet<OwnedRow>,
    /// Distinct values of the first key column, probed through its index.
    probe_values: Vec<ScalarValue>,
}

impl CompactSsTablesByReference {
    /// Compact `sstables` of shard `shard_id` of the MemWAL `dir_id`.
    ///
    /// Generations at or below the shard's compaction watermark are dropped;
    /// the rest must be consecutive and start right after the watermark.
    pub fn new(
        dataset: Arc<Dataset>,
        dir_id: impl Into<String>,
        shard_id: Uuid,
        sstables: Vec<SsTable>,
    ) -> Self {
        Self {
            dataset,
            dir_id: dir_id.into(),
            shard_id,
            sstables,
            adopt_indexes: true,
            max_incoming_keys: 50_000_000,
            retry_timeout: Duration::from_secs(300),
        }
    }

    /// Adopt compatible SSTable index segments after the pass commits.
    /// Default `true`.
    pub fn adopt_indexes(mut self, adopt_indexes: bool) -> Self {
        self.adopt_indexes = adopt_indexes;
        self
    }

    /// Reject a pass holding more distinct incoming keys than this, which
    /// bounds the memory of the key set. Default 50,000,000.
    pub fn max_incoming_keys(mut self, max_incoming_keys: usize) -> Self {
        self.max_incoming_keys = max_incoming_keys;
        self
    }

    /// Wall-clock budget for the whole pass to rebase and retry its
    /// conflicting commits: registering base paths, the adoption itself, and
    /// adopting index segments. Default 300 seconds.
    pub fn retry_timeout(mut self, retry_timeout: Duration) -> Self {
        self.retry_timeout = retry_timeout;
        self
    }

    /// Run the pass.
    pub async fn execute(self) -> Result<CompactByReferenceOutcome> {
        let started = Instant::now();
        let mut dataset = (*self.dataset).clone();
        dataset.checkout_latest().await?;

        if dataset.manifest().uses_stable_row_ids() {
            return Err(Error::not_supported(
                "compaction by reference does not support tables with stable row ids",
            ));
        }

        let details = self.details(&dataset).await?;
        let watermark = compacted_generation(&details, &self.shard_id);
        let mut sstables = self.sstables.clone();
        sstables.sort_by_key(|sstable| sstable.generation);
        sstables.dedup_by_key(|sstable| sstable.generation);
        sstables.retain(|sstable| watermark.is_none_or(|w| sstable.generation > w));
        let Some(last) = sstables.last().map(|sstable| sstable.generation) else {
            return Ok(CompactByReferenceOutcome::Skipped {
                compacted_generation: watermark.unwrap_or(0),
            });
        };
        check_consecutive(&sstables, watermark)?;
        let start_watermark = watermark;

        let pk_ids: Vec<i32> = dataset
            .schema()
            .unenforced_primary_key()
            .iter()
            .map(|field| field.id)
            .collect();
        let mut timings = CompactByReferenceTimings::default();
        let step = Instant::now();
        let mut loaded = Vec::with_capacity(sstables.len());
        for sstable in sstables {
            loaded.push(self.load(&dataset, sstable, &pk_ids).await?);
        }
        let incoming = if pk_ids.is_empty() {
            None
        } else {
            Some(
                self.resolve_incoming(&dataset, &mut loaded, &pk_ids)
                    .await?,
            )
        };

        timings.read_keys_ms = elapsed_ms(step);

        // After every SSTable is known to be adoptable, so a pass that falls
        // back to rewriting leaves no base path behind.
        let step = Instant::now();
        let base_ids = self
            .ensure_bases(
                &mut dataset,
                &loaded,
                self.retry_timeout.saturating_sub(started.elapsed()),
            )
            .await
            .map_err(|error| in_step("registering base paths", error))?;
        timings.register_bases_ms = elapsed_ms(step);

        let mut attempts = 0u32;
        loop {
            attempts += 1;
            let step = Instant::now();
            let replaced = match &incoming {
                Some(incoming) => lookup_base(&dataset, &pk_ids, incoming).await?,
                None => RoaringTreemap::new(),
            };
            timings.lookup_ms += elapsed_ms(step);
            let step = Instant::now();
            let (new_fragments, adopted_rows) =
                self.adopted_fragments(&dataset, &loaded, &base_ids).await?;
            let AppliedDeletions {
                updated_fragments,
                removed_fragment_ids,
            } = apply_deletions(dataset.table_view(), &replaced).await?;
            let operation = Operation::Update {
                removed_fragment_ids,
                updated_fragments,
                new_fragments: new_fragments.iter().map(|(_, f)| f.clone()).collect(),
                fields_modified: vec![],
                compacted_sstables: vec![CompactedSsTable::new(self.shard_id, last)],
                mem_wal_dir_id: Some(self.dir_id.clone()),
                fields_for_preserving_frag_bitmap: dataset
                    .schema()
                    .fields_pre_order()
                    .map(|field| field.id as u32)
                    .collect(),
                update_mode: Some(UpdateMode::RewriteRows),
                inserted_rows_filter: None,
                updated_fragment_offsets: None,
            };
            let transaction = Transaction::new(dataset.manifest().version, operation, None);
            let remaining = self.retry_timeout.saturating_sub(started.elapsed());
            let committed = CommitBuilder::new(Arc::new(dataset.clone()))
                .with_affected_rows(RowAddrTreeMap::from(replaced.clone()))
                .with_retry_timeout(remaining)
                .with_skip_auto_cleanup(true)
                .execute(transaction)
                .await;
            timings.commit_ms += elapsed_ms(step);
            match committed {
                Ok(committed) => {
                    let removed_bases = dataset
                        .manifest()
                        .base_paths
                        .values()
                        .filter(|base| {
                            base.remove_when_unreferenced
                                && !committed.manifest().base_paths.contains_key(&base.id)
                        })
                        .count();
                    let mut stats = CompactByReferenceStats {
                        version: committed.manifest().version,
                        index_version: None,
                        compacted_generation: last,
                        adopted_fragments: new_fragments.len(),
                        adopted_rows,
                        deleted_base_rows: replaced.len(),
                        deleted_sstable_rows: loaded.iter().map(|s| s.hidden.len()).sum(),
                        adopted_index_segments: 0,
                        removed_bases,
                        attempts,
                        timings: timings.clone(),
                    };
                    info!(
                        "compacted shard {} through generation {} by reference at version {} \
                         ({} rows adopted, {} base rows replaced)",
                        self.shard_id,
                        last,
                        stats.version,
                        stats.adopted_rows,
                        stats.deleted_base_rows
                    );
                    if self.adopt_indexes {
                        let adopted = new_fragments
                            .iter()
                            .map(|(index, _)| (&loaded[*index], base_ids[*index]))
                            .collect::<Vec<_>>();
                        let remaining = self.retry_timeout.saturating_sub(started.elapsed());
                        let step = Instant::now();
                        match adopt_index_segments(committed, &adopted, remaining).await {
                            Ok(Some((count, version))) => {
                                stats.adopted_index_segments = count;
                                stats.index_version = Some(version);
                            }
                            Ok(None) => {}
                            Err(error) => warn!(
                                "adopting SSTable index segments failed; indexes will catch \
                                 up by append: {}",
                                in_step("adopting index segments", error)
                            ),
                        }
                        stats.timings.adopt_indexes_ms = elapsed_ms(step);
                    }
                    return Ok(CompactByReferenceOutcome::Committed(stats));
                }
                Err(error) if is_conflict(&error) && started.elapsed() < self.retry_timeout => {
                    dataset.checkout_latest().await?;
                    let details = self.details(&dataset).await?;
                    let watermark = compacted_generation(&details, &self.shard_id);
                    if watermark.is_some_and(|w| w >= last) {
                        return Ok(CompactByReferenceOutcome::Skipped {
                            compacted_generation: watermark.unwrap_or(0),
                        });
                    }
                    // A moved watermark (a concurrent compaction, or a restore) or
                    // a lost base path invalidates the plan: replan from scratch.
                    let bases_lost = base_ids
                        .iter()
                        .flatten()
                        .any(|id| !dataset.manifest().base_paths.contains_key(id));
                    if watermark != start_watermark || bases_lost {
                        return Err(Error::retryable_commit_conflict_source(
                            dataset.manifest().version,
                            format!(
                                "shard {} changed concurrently (compacted generation {:?}, \
                                 was {:?}; base paths lost: {bases_lost})",
                                self.shard_id, watermark, start_watermark
                            )
                            .into(),
                        ));
                    }
                    info!(
                        "compaction by reference of shard {} conflicted ({error}); retrying at \
                         version {}",
                        self.shard_id,
                        dataset.manifest().version
                    );
                }
                Err(error) => return Err(in_step("committing the update", error)),
            }
        }
    }

    async fn details(&self, dataset: &Dataset) -> Result<MemWalIndexDetails> {
        let details = dataset
            .mem_wal_index_details()
            .await?
            .ok_or_else(|| Error::invalid_input("the table has no MemWAL"))?;
        if details.dir_id != self.dir_id {
            return Err(Error::stale_mem_wal(format!(
                "MemWAL {:?} was replaced by {:?}",
                self.dir_id, details.dir_id
            )));
        }
        Ok(details)
    }

    /// Register a base path for the `data/` directory of every SSTable the
    /// pass adopts, unless an earlier attempt already did. Returns the base id
    /// of each SSTable in `loaded`, `None` for one with no row to adopt.
    async fn ensure_bases(
        &self,
        dataset: &mut Dataset,
        loaded: &[LoadedSsTable],
        retry_timeout: Duration,
    ) -> Result<Vec<Option<u32>>> {
        let wanted = loaded
            .iter()
            .map(|sstable| {
                (!sstable.visible().is_empty()).then(|| {
                    (
                        mem_wal_base_name(&self.dir_id, &self.shard_id, &sstable.sstable.path),
                        format!(
                            "{}/{}",
                            sstable.dataset.uri().trim_end_matches('/'),
                            DATA_DIR
                        ),
                    )
                })
            })
            .collect::<Vec<_>>();
        let missing = |dataset: &Dataset| -> Result<Vec<BasePath>> {
            let mut missing = Vec::new();
            for (name, path) in wanted.iter().flatten() {
                if find_base(dataset, name, path)?.is_none() {
                    // Removed by the commit that drops its last reference,
                    // once a later pass, rewrite or delete supersedes the
                    // generation's rows.
                    missing.push(
                        BasePath::new(0, path.clone(), Some(name.clone()), false)
                            .removed_when_unreferenced(),
                    );
                }
            }
            Ok(missing)
        };
        let new_bases = missing(dataset)?;
        if !new_bases.is_empty() {
            let transaction = Transaction::new(
                dataset.manifest().version,
                Operation::UpdateBases { new_bases },
                None,
            );
            // Other shards' passes and index catch-up commit to the same
            // base, so registering the bases waits out contention like the pass.
            match CommitBuilder::new(Arc::new(dataset.clone()))
                .with_retry_timeout(retry_timeout)
                .with_skip_auto_cleanup(true)
                .execute(transaction)
                .await
            {
                Ok(committed) => *dataset = committed,
                // A concurrent compactor of the same shard may have registered
                // them first.
                Err(error) => {
                    dataset.checkout_latest().await?;
                    if !missing(dataset)?.is_empty() {
                        return Err(error);
                    }
                }
            }
        }
        wanted
            .iter()
            .map(|wanted| match wanted {
                Some((name, path)) => find_base(dataset, name, path)?.map(Some).ok_or_else(|| {
                    Error::internal(format!("base path {name:?} was not registered"))
                }),
                None => Ok(None),
            })
            .collect()
    }

    async fn load(
        &self,
        base: &Dataset,
        sstable: SsTable,
        pk_ids: &[i32],
    ) -> Result<LoadedSsTable> {
        let uri = sstable_uri(base.uri(), &self.dir_id, &self.shard_id, &sstable.path);
        let mut builder = DatasetBuilder::from_uri(&uri).with_session(base.session());
        if let Some(params) = base.store_params() {
            builder = builder.with_store_params(derived_store_params(params));
        }
        let dataset = Arc::new(builder.load().await?);
        let generation = sstable.generation;
        let unsupported = |reason: String| {
            Error::not_supported(format!(
                "SSTable generation {generation} of shard {} cannot be compacted by reference: \
                 {reason}",
                self.shard_id
            ))
        };
        // Managed blob descriptors address payloads under the SSTable's own
        // `_blobs/`, which the base cannot resolve.
        if dataset.manifest().has_managed_blobs() {
            return Err(unsupported("it stores managed blobs".to_string()));
        }
        let fragments = dataset.manifest().fragments.as_slice();
        let [fragment] = fragments else {
            return Err(unsupported(format!("it has {} fragments", fragments.len())));
        };
        let [data_file] = fragment.files.as_slice() else {
            return Err(unsupported(format!(
                "it has {} data files",
                fragment.files.len()
            )));
        };
        if data_file.base_id.is_some() || data_file.path.contains('/') {
            return Err(unsupported(format!(
                "its data file is at {:?}",
                data_file.path
            )));
        }
        let base_version = base.manifest().data_storage_format.lance_file_format();
        if data_file.file_version()? != base_version {
            return Err(unsupported(format!(
                "its data file version differs from the table's {base_version:?}"
            )));
        }
        let physical_rows = fragment
            .physical_rows
            .ok_or_else(|| unsupported("its row count is not recorded".to_string()))?
            as u64;

        let data_file = adopted_data_file(base, &dataset, data_file);
        let kept: HashSet<i32> = data_file
            .fields
            .iter()
            .copied()
            .filter(|id| *id != TOMBSTONE_FIELD_ID)
            .collect();
        if let Some(field) = base
            .schema()
            .fields_pre_order()
            .find(|field| !field.nullable && !kept.contains(&field.id))
        {
            return Err(unsupported(format!(
                "it does not hold the non-nullable field {:?}",
                field.name
            )));
        }
        for id in pk_ids {
            if !kept.contains(id) {
                return Err(unsupported(format!(
                    "it does not hold primary-key field {id}"
                )));
            }
        }

        let mut live = RoaringBitmap::new();
        live.insert_range(0..physical_rows as u32);
        let deletions = dataset
            .get_fragment(fragment.id as usize)
            .ok_or_else(|| Error::internal("SSTable fragment not found"))?
            .get_deletion_vector()
            .await?;
        if let Some(deletions) = deletions {
            live -= RoaringBitmap::from(deletions.as_ref());
        }
        Ok(LoadedSsTable {
            sstable,
            fragment: fragment.clone(),
            data_file,
            physical_rows,
            live,
            hidden: RoaringBitmap::new(),
            dataset,
        })
    }

    /// Resolve keys across the pass, newest generation first: an older row of
    /// a key a newer generation holds is superseded, and a tombstone is never
    /// adopted. Returns every key the pass carries, tombstoned ones included.
    async fn resolve_incoming(
        &self,
        base: &Dataset,
        loaded: &mut [LoadedSsTable],
        pk_ids: &[i32],
    ) -> Result<IncomingKeys> {
        let fields = pk_ids
            .iter()
            .map(|id| {
                let field = base
                    .schema()
                    .field_by_id(*id)
                    .ok_or_else(|| Error::internal(format!("primary-key field {id} not found")))?;
                Ok(SortField::new(field.data_type()))
            })
            .collect::<Result<Vec<_>>>()?;
        let converter = RowConverter::new(fields)?;
        let mut keys: HashSet<OwnedRow> = HashSet::new();
        let mut probe_values: HashSet<ScalarValue> = HashSet::new();
        for sstable in loaded.iter_mut().rev() {
            let schema = sstable.dataset.schema();
            let mut columns = pk_ids
                .iter()
                .map(|id| schema.field_path(*id))
                .collect::<Result<Vec<_>>>()?;
            let has_tombstone = schema.field(TOMBSTONE).is_some();
            if has_tombstone {
                columns.push(TOMBSTONE.to_string());
            }
            let mut scanner = sstable.dataset.scan();
            scanner.project(&columns)?;
            scanner.with_row_address();
            let mut stream = scanner.try_into_stream().await?;
            while let Some(batch) = stream.try_next().await? {
                let key_columns: Vec<ArrayRef> =
                    (0..pk_ids.len()).map(|i| batch.column(i).clone()).collect();
                let rows = converter.convert_columns(&key_columns)?;
                let tombstones =
                    has_tombstone.then(|| batch.column(pk_ids.len()).as_boolean().clone());
                let offsets = row_offsets(&batch)?;
                for (row, offset) in offsets.into_iter().enumerate() {
                    let is_tombstone = tombstones
                        .as_ref()
                        .is_some_and(|t| t.is_valid(row) && t.value(row));
                    let key = rows.row(row).owned();
                    if keys.contains(&key) {
                        sstable.hidden.insert(offset);
                        continue;
                    }
                    if is_tombstone {
                        sstable.hidden.insert(offset);
                    }
                    probe_values.insert(ScalarValue::try_from_array(&key_columns[0], row)?);
                    keys.insert(key);
                }
            }
            if keys.len() > self.max_incoming_keys {
                return Err(Error::invalid_input(format!(
                    "compaction by reference of shard {} holds more than {} incoming keys; \
                     compact fewer SSTables per pass",
                    self.shard_id, self.max_incoming_keys
                )));
            }
        }
        Ok(IncomingKeys {
            converter,
            keys,
            probe_values: probe_values.into_iter().collect(),
        })
    }

    /// The fragments this pass adds, each with the index of its SSTable in
    /// `loaded`, and the live rows they contribute.
    async fn adopted_fragments(
        &self,
        dataset: &Dataset,
        loaded: &[LoadedSsTable],
        base_ids: &[Option<u32>],
    ) -> Result<(Vec<(usize, Fragment)>, u64)> {
        let mut fragments = Vec::with_capacity(loaded.len());
        let mut adopted_rows = 0u64;
        for (index, (sstable, base_id)) in loaded.iter().zip(base_ids).enumerate() {
            let visible = sstable.visible();
            let Some(base_id) = base_id else {
                continue;
            };
            adopted_rows += visible.len();
            let mut deleted = RoaringBitmap::new();
            deleted.insert_range(0..sstable.physical_rows as u32);
            deleted -= &visible;
            let deletion_file = if deleted.is_empty() {
                None
            } else {
                let file = write_deletion_file(
                    &dataset.table_state.base,
                    UNASSIGNED_FRAGMENT_ID,
                    dataset.manifest().version,
                    &DeletionVector::from(deleted),
                    dataset.table_state.object_store.as_ref(),
                    dataset.inline_deletions_max_bytes()?,
                )
                .await?;
                file.map(|mut file| {
                    if file.inline.is_none() && file.path.is_none() {
                        file.path =
                            Some(relative_deletion_file_path(UNASSIGNED_FRAGMENT_ID, &file));
                    }
                    file
                })
            };
            let mut data_file = sstable.data_file.clone();
            data_file.base_id = Some(*base_id);
            let fragment = Fragment {
                id: 0,
                files: vec![data_file],
                overlays: vec![],
                deletion_file,
                row_id_meta: None,
                physical_rows: Some(sstable.physical_rows as usize),
                last_updated_at_version_meta: None,
                created_at_version_meta: None,
                ..sstable.fragment.clone()
            };
            fragments.push((index, fragment));
        }
        Ok((fragments, adopted_rows))
    }
}

fn compacted_generation(details: &MemWalIndexDetails, shard_id: &Uuid) -> Option<u64> {
    details
        .compacted_sstables
        .iter()
        .find(|sstable| sstable.shard_id == *shard_id)
        .map(|sstable| sstable.generation)
}

fn check_consecutive(sstables: &[SsTable], watermark: Option<u64>) -> Result<()> {
    let mut expected = watermark.map(|w| w + 1);
    for sstable in sstables {
        if let Some(expected) = expected
            && sstable.generation != expected
        {
            return Err(Error::invalid_input(format!(
                "SSTables must be compacted in generation order: expected generation \
                 {expected}, got {}",
                sstable.generation
            )));
        }
        expected = Some(sstable.generation + 1);
    }
    Ok(())
}

/// Id of the base path named `name`. `path` is where it must lie; a base of
/// that name bound elsewhere is an error rather than a place to adopt into.
fn find_base(dataset: &Dataset, name: &str, path: &str) -> Result<Option<u32>> {
    let Some(base) = dataset
        .manifest()
        .base_paths
        .values()
        .find(|base| base.name.as_deref() == Some(name))
    else {
        return Ok(None);
    };
    let bound = base.path.trim_end_matches('/');
    if base.is_dataset_root || !(bound == path || bound.ends_with(path.trim_start_matches('/'))) {
        return Err(Error::invalid_input(format!(
            "base path {name:?} is bound to {bound:?}, not to the SSTable data directory {path:?}"
        )));
    }
    Ok(Some(base.id))
}

fn is_conflict(error: &Error) -> bool {
    matches!(
        error,
        Error::CommitConflict { .. }
            | Error::RetryableCommitConflict { .. }
            | Error::IncompatibleTransaction { .. }
            | Error::TooMuchWriteContention { .. }
    )
}

/// The SSTable's data file as a base data file: a column the base does not
/// define with the same type -- `_tombstone`, or a field dropped since -- is
/// hidden with [`TOMBSTONE_FIELD_ID`].
fn adopted_data_file(base: &Dataset, sstable: &Dataset, file: &DataFile) -> DataFile {
    let fields = file
        .fields
        .iter()
        .map(|id| {
            let Some(field) = sstable.schema().field_by_id(*id) else {
                return TOMBSTONE_FIELD_ID;
            };
            match base.schema().field_by_id(*id) {
                Some(base_field)
                    if field.name != TOMBSTONE
                        && !lance_core::is_system_column(&field.name)
                        && base_field.data_type() == field.data_type() =>
                {
                    *id
                }
                _ => TOMBSTONE_FIELD_ID,
            }
        })
        .collect::<Vec<_>>();
    DataFile {
        fields: Arc::from(fields),
        ..file.clone()
    }
}

/// Physical offsets of the rows of `batch`, from its `_rowaddr` column.
fn row_offsets(batch: &RecordBatch) -> Result<Vec<u32>> {
    let column = batch
        .column_by_name(ROW_ADDR)
        .ok_or_else(|| Error::internal("scan did not return row addresses"))?;
    Ok(column
        .as_primitive::<UInt64Type>()
        .values()
        .iter()
        .map(|addr| RowAddress::from(*addr).row_offset())
        .collect())
}

fn elapsed_ms(since: Instant) -> u64 {
    since.elapsed().as_millis() as u64
}

/// Name the commit a pass gave up on in a contention error, keeping its kind.
fn in_step(step: &str, error: Error) -> Error {
    match error {
        Error::TooMuchWriteContention { message, .. } => {
            Error::too_much_write_contention(format!("{step}: {message}"))
        }
        error => error,
    }
}

/// Live base rows holding an incoming key. A pass with few keys for the base's
/// size probes the key's index with chunked `IN` lists, which scan the key
/// columns of the fragments the index does not cover; a pass with many keys
/// reads the base's key columns once.
async fn lookup_base(
    dataset: &Dataset,
    pk_ids: &[i32],
    incoming: &IncomingKeys,
) -> Result<RoaringTreemap> {
    let columns = pk_ids
        .iter()
        .map(|id| dataset.schema().field_path(*id))
        .collect::<Result<Vec<_>>>()?;
    let base_rows: u64 = dataset
        .manifest()
        .fragments
        .iter()
        .map(|fragment| fragment.physical_rows.unwrap_or(0) as u64)
        .sum();
    let filters: Vec<Option<Expr>> =
        if incoming.probe_values.len() as u64 * SCAN_LOOKUP_ROWS_PER_KEY >= base_rows {
            vec![None]
        } else {
            incoming
                .probe_values
                .chunks(LOOKUP_CHUNK)
                .map(|chunk| {
                    Some(
                        Expr::Column(Column::new_unqualified(columns[0].clone()))
                            .in_list(chunk.iter().cloned().map(lit).collect(), false),
                    )
                })
                .collect()
        };
    let mut replaced = RoaringTreemap::new();
    for filter in filters {
        let mut scanner = dataset.scan();
        scanner.project(&columns)?;
        scanner.with_row_address();
        if let Some(filter) = filter {
            scanner.filter_expr(filter);
        }
        let mut stream = scanner.try_into_stream().await?;
        while let Some(batch) = stream.try_next().await? {
            let key_columns: Vec<ArrayRef> =
                (0..pk_ids.len()).map(|i| batch.column(i).clone()).collect();
            let rows = incoming.converter.convert_columns(&key_columns)?;
            let addrs = batch
                .column_by_name(ROW_ADDR)
                .ok_or_else(|| Error::internal("scan did not return row addresses"))?
                .as_primitive::<UInt64Type>();
            for row in 0..batch.num_rows() {
                if incoming.keys.contains(&rows.row(row).owned()) {
                    replaced.insert(addrs.value(row));
                }
            }
        }
    }
    Ok(replaced)
}

/// Adopt each SSTable index segment that is compatible with a base index
/// segment of the same name -- same type, details, and version -- by remapping
/// its row addresses to the adopted fragment. Returns the segments committed.
///
/// Vector segments are never compatible: an SSTable holds a one-partition
/// IVF model, not the base index's trained centroids.
async fn adopt_index_segments(
    dataset: Dataset,
    adopted: &[(&LoadedSsTable, Option<u32>)],
    retry_timeout: Duration,
) -> Result<Option<(usize, u64)>> {
    let base_indices = dataset.load_indices().await?;
    let mut new_indices = Vec::new();
    for (sstable, base_id) in adopted {
        let Some(fragment_id) =
            base_id.and_then(|base_id| adopted_fragment_id(&dataset, &sstable.data_file, base_id))
        else {
            continue;
        };
        let visible = sstable.visible();
        for segment in sstable.dataset.load_indices().await?.iter() {
            let Some(base_segment) = base_indices.iter().find(|base| {
                base.name == segment.name
                    && base.fields == segment.fields
                    && base.index_version == segment.index_version
                    && base.index_details == segment.index_details
            }) else {
                continue;
            };
            let field_path = sstable.dataset.schema().field_path(segment.fields[0])?;
            // Not a scalar index, or one this build cannot open.
            let Ok(index) = sstable
                .dataset
                .open_scalar_index(&field_path, &segment.uuid, &NoOpMetricsCollector)
                .await
            else {
                continue;
            };
            let mapping: HashMap<u64, Option<u64>> = (0..sstable.physical_rows as u32)
                .map(|offset| {
                    let from = u64::from(RowAddress::new_from_parts(0, offset));
                    let to = visible
                        .contains(offset)
                        .then(|| u64::from(RowAddress::new_from_parts(fragment_id, offset)));
                    (from, to)
                })
                .collect();
            // Written under the base table's own `_indices/` with no base_id,
            // like the segment merged from these below, so no index segment
            // ever references a generation's base: its data file is the base's
            // only reference.
            let uuid = Uuid::new_v4();
            let store = LanceIndexStore::from_dataset_for_new(&dataset, &uuid)?;
            let created = index
                .remap_streaming(
                    &RowAddrTranslator::sync(RowAddrRemap::direct(mapping)),
                    &store,
                )
                .await?;
            new_indices.push(IndexMetadata {
                uuid,
                name: base_segment.name.clone(),
                fields: base_segment.fields.clone(),
                dataset_version: dataset.manifest().version,
                fragment_bitmap: Some(RoaringBitmap::from_iter([fragment_id])),
                index_details: Some(Arc::new(created.index_details)),
                index_version: created.index_version as i32,
                created_at: Some(Utc::now()),
                base_id: None,
                files: Some(store.enrich_table_index_files(created.files)),
                local_fragment_aliases: Default::default(),
                ..segment.clone()
            });
        }
    }
    if new_indices.is_empty() {
        return Ok(None);
    }
    let count = new_indices.len();
    // A key probe searches every segment of the index, so one segment per
    // SSTable would make each later pass's base lookup slower by the number
    // of SSTables adopted. Adopt a pass's segments of one index as one.
    let mut by_name: BTreeMap<String, Vec<IndexMetadata>> = BTreeMap::new();
    for segment in new_indices {
        by_name
            .entry(segment.name.clone())
            .or_default()
            .push(segment);
    }
    let mut new_indices = Vec::with_capacity(by_name.len());
    for (_, segments) in by_name {
        if segments.len() == 1 {
            new_indices.extend(segments);
            continue;
        }
        match dataset
            .merge_existing_index_segments(segments.clone())
            .await
        {
            Ok(merged) => new_indices.push(merged),
            Err(error) => {
                warn!("merging adopted index segments failed; adopting them separately: {error}");
                new_indices.extend(segments);
            }
        }
    }
    let transaction = Transaction::new(
        dataset.manifest().version,
        Operation::CreateIndex {
            new_indices,
            removed_indices: vec![],
        },
        None,
    );
    let committed = CommitBuilder::new(Arc::new(dataset))
        .with_retry_timeout(retry_timeout)
        .with_skip_auto_cleanup(true)
        .execute(transaction)
        .await?;
    Ok(Some((count, committed.manifest().version)))
}

/// Id the commit gave the fragment that adopted `data_file`.
fn adopted_fragment_id(dataset: &Dataset, data_file: &DataFile, base_id: u32) -> Option<u32> {
    dataset
        .manifest()
        .fragments
        .iter()
        .rev()
        .find(|fragment| {
            fragment
                .files
                .iter()
                .any(|file| file.base_id == Some(base_id) && file.path == data_file.path)
        })
        .and_then(|fragment| u32::try_from(fragment.id).ok())
}

#[cfg(test)]
mod tests;
