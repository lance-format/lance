// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! MemWAL index data structures and metadata helpers.
//!
//! The MemWAL Index stores:
//! - Configuration (sharding_specs, maintained_indexes)
//! - SSTable compaction progress
//! - Shard state snapshots (eventually consistent)
//!
//! Writers no longer update the index on every write. Instead, they update
//! shard manifests directly. This module provides functions to:
//! - Load the MemWAL index
//! - Update compacted SSTables (called during merge-insert commits)

use std::collections::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

use lance_core::datatypes::{Field, Schema};
use lance_core::deepsize::DeepSizeOf;
use lance_core::{Error, Result};
use lance_io::storage::Storage;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::format::{IndexMetadata, pb};
use crate::io::commit::ManifestLocation;

pub const MEM_WAL_INDEX_NAME: &str = "__lance_mem_wal";

/// Name of the legacy MemWAL directory, used when the index carries no `dir_id`.
const LEGACY_MEM_WAL_DIR: &str = "_mem_wal";

/// Check whether a directory name is reserved for a MemWAL index.
///
/// Both legacy and directory-ID names are recognized case-insensitively.
///
/// ```
/// # use lance_table::system_index::mem_wal::is_mem_wal_dir_name;
/// assert!(is_mem_wal_dir_name("_mem_wal"));
/// assert!(is_mem_wal_dir_name("_a1b2c3d4_MEM_WAL"));
/// ```
pub fn is_mem_wal_dir_name(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    name == LEGACY_MEM_WAL_DIR
        || name
            .strip_prefix('_')
            .and_then(|name| name.strip_suffix(LEGACY_MEM_WAL_DIR))
            .is_some_and(|dir_id| !dir_id.is_empty())
}

/// Name of the MemWAL directory for `dir_id`: `_{dir_id}_mem_wal`, or the
/// legacy `_mem_wal` when `dir_id` is empty.
///
/// ```
/// # use lance_table::system_index::mem_wal::mem_wal_dir_name;
/// assert_eq!(mem_wal_dir_name("a1b2c3d4"), "_a1b2c3d4_mem_wal");
/// ```
pub fn mem_wal_dir_name(dir_id: &str) -> String {
    if dir_id.is_empty() {
        LEGACY_MEM_WAL_DIR.to_string()
    } else {
        format!("_{dir_id}{LEGACY_MEM_WAL_DIR}")
    }
}

/// Generate an eight-digit hexadecimal ID for a [MemWAL directory](mem_wal_dir_name).
/// Callers must check for collisions and retry if the directory is already in use.
///
/// ```
/// # use lance_table::system_index::mem_wal::generate_mem_wal_dir_id;
/// let id = generate_mem_wal_dir_id("memory://table");
/// assert_eq!(id.len(), 8);
/// assert!(id.bytes().all(|b| b.is_ascii_hexdigit()));
/// ```
pub fn generate_mem_wal_dir_id(base_uri: &str) -> String {
    let random: u64 = rand::random();
    let mut hasher = DefaultHasher::new();
    random.hash(&mut hasher);
    base_uri.hash(&mut hasher);
    format!("{:08x}", hasher.finish() as u32)
}

/// Type alias for shard identifier (UUID v4).
pub type ShardId = Uuid;

/// An SSTable: the immutable result of flushing a MemTable, stored as a Lance dataset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, DeepSizeOf)]
pub struct SsTable {
    pub generation: u64,
    pub path: String,
    /// Payload size of the rows, as the writer's MemTable accounted for them,
    /// plus the payload of the blob values the generation keeps in packed and
    /// dedicated sidecar files.
    ///
    /// An estimate of the payload, not a bound on what reading the SSTable
    /// costs: it excludes the per-array structure a reader materializes, so a
    /// consumer budgeting memory from it must add its own headroom.
    ///
    /// `None` on an SSTable written before these fields existed, which a reader
    /// must carry as unmeasured rather than as zero. The same applies to the two
    /// below.
    pub in_memory_bytes: Option<u64>,
    /// Rows held, counting the older duplicates of a primary key that the
    /// generation's deletion vector masks.
    pub physical_rows: Option<u64>,
    /// Total payload size of the primary-key columns over every row in
    /// [`Self::physical_rows`] -- not a per-row size, which varies for a
    /// variable-length key. Carries the same estimate caveat as
    /// [`Self::in_memory_bytes`], and is also `None` on a table with no primary
    /// key.
    pub primary_key_bytes: Option<u64>,
    /// Earliest write wall-clock time covered by this SSTable, in UTC
    /// milliseconds since the Unix epoch. `None` on legacy SSTables.
    pub oldest_write_millis: Option<i64>,
    /// Total payload size of out-of-line blob values (managed blobs or legacy
    /// sidecars) referenced by this SSTable, summed over every row in
    /// [`Self::physical_rows`]. `None` when the SSTable has no out-of-line
    /// blobs or predates this field.
    pub blob_bytes: Option<u64>,
}

impl SsTable {
    /// An SSTable whose contents were not measured at flush.
    pub fn unmeasured(generation: u64, path: String) -> Self {
        Self {
            generation,
            path,
            in_memory_bytes: None,
            physical_rows: None,
            primary_key_bytes: None,
            oldest_write_millis: None,
            blob_bytes: None,
        }
    }
}

impl From<&SsTable> for pb::SsTable {
    fn from(sstable: &SsTable) -> Self {
        Self {
            generation: sstable.generation,
            path: sstable.path.clone(),
            in_memory_bytes: sstable.in_memory_bytes,
            physical_rows: sstable.physical_rows,
            primary_key_bytes: sstable.primary_key_bytes,
            oldest_write_millis: sstable.oldest_write_millis,
            blob_bytes: sstable.blob_bytes,
        }
    }
}

impl From<pb::SsTable> for SsTable {
    fn from(sstable: pb::SsTable) -> Self {
        Self {
            generation: sstable.generation,
            path: sstable.path,
            in_memory_bytes: sstable.in_memory_bytes,
            physical_rows: sstable.physical_rows,
            primary_key_bytes: sstable.primary_key_bytes,
            oldest_write_millis: sstable.oldest_write_millis,
            blob_bytes: sstable.blob_bytes,
        }
    }
}

/// A pointer to the latest SSTable compacted for a shard.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Hash, Serialize, Deserialize)]
pub struct CompactedSsTable {
    pub shard_id: Uuid,
    pub generation: u64,
}

impl DeepSizeOf for CompactedSsTable {
    fn deep_size_of_children(&self, _context: &mut lance_core::deepsize::Context) -> usize {
        0 // UUID is 16 bytes fixed size, no heap allocations
    }
}

impl CompactedSsTable {
    pub fn new(shard_id: Uuid, generation: u64) -> Self {
        Self {
            shard_id,
            generation,
        }
    }
}

impl From<&CompactedSsTable> for pb::CompactedSsTable {
    fn from(sstable: &CompactedSsTable) -> Self {
        Self {
            shard_id: Some((&sstable.shard_id).into()),
            generation: sstable.generation,
        }
    }
}

impl TryFrom<pb::CompactedSsTable> for CompactedSsTable {
    type Error = Error;

    fn try_from(sstable: pb::CompactedSsTable) -> lance_core::Result<Self> {
        let shard_id = sstable
            .shard_id
            .as_ref()
            .map(Uuid::try_from)
            .ok_or_else(|| Error::invalid_input("Missing shard_id in CompactedSsTable"))??;
        Ok(Self {
            shard_id,
            generation: sstable.generation,
        })
    }
}

/// Tracks which compacted SSTable generation a base table index covers.
/// Used to determine whether to read from SSTable indexes or base table.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, DeepSizeOf)]
pub struct IndexCatchupProgress {
    pub index_name: String,
    pub caught_up_generations: Vec<CompactedSsTable>,
}

impl IndexCatchupProgress {
    pub fn new(index_name: String, caught_up_generations: Vec<CompactedSsTable>) -> Self {
        Self {
            index_name,
            caught_up_generations,
        }
    }

    /// Get the caught up generation for a specific shard.
    /// Returns None if the shard is not present (assumed fully caught up).
    pub fn caught_up_generation_for_shard(&self, shard_id: &Uuid) -> Option<u64> {
        self.caught_up_generations
            .iter()
            .find(|sstable| &sstable.shard_id == shard_id)
            .map(|sstable| sstable.generation)
    }
}

impl From<&IndexCatchupProgress> for pb::IndexCatchupProgress {
    fn from(icp: &IndexCatchupProgress) -> Self {
        Self {
            index_name: icp.index_name.clone(),
            caught_up_generations: icp
                .caught_up_generations
                .iter()
                .map(|sstable| sstable.into())
                .collect(),
        }
    }
}

impl TryFrom<pb::IndexCatchupProgress> for IndexCatchupProgress {
    type Error = Error;

    fn try_from(icp: pb::IndexCatchupProgress) -> lance_core::Result<Self> {
        Ok(Self {
            index_name: icp.index_name,
            caught_up_generations: icp
                .caught_up_generations
                .into_iter()
                .map(CompactedSsTable::try_from)
                .collect::<lance_core::Result<_>>()?,
        })
    }
}

/// Lifecycle status of a WAL shard, persisted in [`ShardManifest`].
///
/// `Sealed` is the durable in-doubt record for drop-table two-phase
/// commit: a sealed shard refuses new writer claims (enforced in
/// `claim_epoch`) but is reversible back to `Active` on rollback.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShardStatus {
    /// Normal: the shard accepts writer claims.
    #[default]
    Active,
    /// A drop is in flight: claims are refused. Reversible.
    Sealed,
}

impl ShardStatus {
    /// Map to the protobuf enum discriminant (`pb::ShardStatus`).
    fn to_i32(self) -> i32 {
        match self {
            Self::Active => 0,
            Self::Sealed => 1,
        }
    }

    /// Map from the protobuf enum discriminant; unknown values decode as
    /// `Active` (forward-compatible default).
    fn from_i32(v: i32) -> Self {
        match v {
            1 => Self::Sealed,
            _ => Self::Active,
        }
    }
}

/// Shard manifest containing epoch-based fencing and WAL state.
/// Each shard has exactly one active writer at any time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardManifest {
    pub shard_id: Uuid,
    pub version: u64,
    pub shard_spec_id: u32,
    /// Computed shard field values as raw Arrow scalar bytes, keyed by field id.
    /// The byte encoding follows Arrow's little-endian convention: int32 is 4 LE
    /// bytes, utf8 is raw UTF-8 bytes, etc. The result_type in the corresponding
    /// ShardingField from the ShardingSpec determines how to interpret each value.
    pub shard_field_values: HashMap<String, Vec<u8>>,
    pub writer_epoch: u64,
    /// The most recent WAL entry position flushed to a MemTable.
    /// Recovery replays from `replay_after_wal_entry_position + 1`. The
    /// default value 0 means "no flush has ever stamped this shard" — WAL
    /// positions themselves are 1-based, so 0 is never a valid covered
    /// position.
    pub replay_after_wal_entry_position: u64,
    /// The most recent WAL entry position observed at manifest write time.
    /// Default 0 means "no entry has been written yet"; WAL positions are
    /// 1-based.
    pub wal_entry_position_last_seen: u64,
    pub current_generation: u64,
    pub sstables: Vec<SsTable>,
    /// Lifecycle status (drop-table 2PC). Defaults to `Active`; preserved
    /// across claims via `..base` so only fresh constructions set it.
    pub status: ShardStatus,
    /// The operation holding the seal; set with `Sealed`, cleared on unseal.
    pub sealed_by: Option<SealedBy>,
}

/// The holder of a shard's seal, persisted in [`ShardManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SealedBy {
    /// Caller-chosen id of the operation that sealed the shard.
    pub txn: String,
    /// When the seal was taken, in Unix milliseconds.
    pub sealed_at_millis: i64,
}

impl ShardManifest {
    /// The version a manifest built on this one must carry.
    ///
    /// Manifest versions are CAS-allocated and must stay gap-free: a reader
    /// scans forward and stops at the first version it cannot find, so a gap
    /// hides everything past it.
    pub fn next_version(&self) -> u64 {
        self.version + 1
    }
}

impl DeepSizeOf for ShardManifest {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.shard_field_values.deep_size_of_children(context)
            + self.sstables.deep_size_of_children(context)
    }
}

impl From<&ShardManifest> for pb::ShardManifest {
    fn from(rm: &ShardManifest) -> Self {
        Self {
            shard_id: Some((&rm.shard_id).into()),
            version: rm.version,
            shard_spec_id: rm.shard_spec_id,
            shard_field_entries: rm
                .shard_field_values
                .iter()
                .map(|(k, v)| pb::ShardFieldEntry {
                    field_id: k.clone(),
                    value: v.clone(),
                })
                .collect(),
            writer_epoch: rm.writer_epoch,
            replay_after_wal_entry_position: rm.replay_after_wal_entry_position,
            wal_entry_position_last_seen: rm.wal_entry_position_last_seen,
            current_generation: rm.current_generation,
            sstables: rm.sstables.iter().map(|sstable| sstable.into()).collect(),
            status: rm.status.to_i32(),
            sealed_by: rm.sealed_by.as_ref().map(|sealed_by| pb::SealedBy {
                txn: sealed_by.txn.clone(),
                sealed_at_millis: sealed_by.sealed_at_millis,
            }),
        }
    }
}

impl TryFrom<pb::ShardManifest> for ShardManifest {
    type Error = Error;

    fn try_from(rm: pb::ShardManifest) -> lance_core::Result<Self> {
        let shard_id = rm
            .shard_id
            .as_ref()
            .map(Uuid::try_from)
            .ok_or_else(|| Error::invalid_input("Missing shard_id in ShardManifest"))??;
        let shard_field_values = rm
            .shard_field_entries
            .into_iter()
            .map(|e| (e.field_id, e.value))
            .collect();
        Ok(Self {
            shard_id,
            version: rm.version,
            shard_spec_id: rm.shard_spec_id,
            shard_field_values,
            writer_epoch: rm.writer_epoch,
            replay_after_wal_entry_position: rm.replay_after_wal_entry_position,
            wal_entry_position_last_seen: rm.wal_entry_position_last_seen,
            current_generation: rm.current_generation,
            sstables: rm.sstables.into_iter().map(SsTable::from).collect(),
            status: ShardStatus::from_i32(rm.status),
            sealed_by: rm.sealed_by.map(|sealed_by| SealedBy {
                txn: sealed_by.txn,
                sealed_at_millis: sealed_by.sealed_at_millis,
            }),
        })
    }
}

/// Sharding field definition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, DeepSizeOf)]
pub struct ShardingField {
    pub field_id: String,
    pub source_ids: Vec<i32>,
    pub transform: Option<String>,
    pub expression: Option<String>,
    pub result_type: String,
    pub parameters: HashMap<String, String>,
}

impl From<&ShardingField> for pb::ShardingField {
    fn from(rf: &ShardingField) -> Self {
        Self {
            field_id: rf.field_id.clone(),
            source_ids: rf.source_ids.clone(),
            transform: rf.transform.clone(),
            expression: rf.expression.clone(),
            result_type: rf.result_type.clone(),
            parameters: rf.parameters.clone(),
        }
    }
}

impl From<pb::ShardingField> for ShardingField {
    fn from(rf: pb::ShardingField) -> Self {
        Self {
            field_id: rf.field_id,
            source_ids: rf.source_ids,
            transform: rf.transform,
            expression: rf.expression,
            result_type: rf.result_type,
            parameters: rf.parameters,
        }
    }
}

/// Sharding spec definition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, DeepSizeOf)]
pub struct ShardingSpec {
    pub spec_id: u32,
    pub fields: Vec<ShardingField>,
}

impl From<&ShardingSpec> for pb::ShardingSpec {
    fn from(rs: &ShardingSpec) -> Self {
        Self {
            spec_id: rs.spec_id,
            fields: rs.fields.iter().map(|f| f.into()).collect(),
        }
    }
}

impl From<pb::ShardingSpec> for ShardingSpec {
    fn from(rs: pb::ShardingSpec) -> Self {
        Self {
            spec_id: rs.spec_id,
            fields: rs.fields.into_iter().map(ShardingField::from).collect(),
        }
    }
}

/// Index details for MemWAL Index, stored in IndexMetadata.index_details.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, DeepSizeOf)]
pub struct MemWalIndexDetails {
    pub snapshot_ts_millis: i64,
    pub num_shards: u32,
    pub inline_snapshots: Option<Vec<u8>>,
    pub sharding_specs: Vec<ShardingSpec>,
    pub maintained_indexes: Vec<String>,
    pub maintain_all_indexes: bool,
    pub compacted_sstables: Vec<CompactedSsTable>,
    pub index_catchup: Vec<IndexCatchupProgress>,
    /// Default `ShardWriter` configuration values for this MemWAL index.
    ///
    /// Persisted so every writer — across processes and restarts — starts
    /// from the same default writer configuration. These are defaults only;
    /// an individual writer may still override any value at runtime in its
    /// own (non-persisted) `ShardWriterConfig`.
    pub writer_config_defaults: HashMap<String, String>,
    /// Names this MemWAL's storage directory (`_{dir_id}_mem_wal/`; empty is
    /// the legacy `_mem_wal/`). Minted once per initialization, so unlike the
    /// index UUID, which every rewrite re-mints, it identifies one incarnation.
    pub dir_id: String,
}

impl MemWalIndexDetails {
    /// A metadata rewrite can mint a new index UUID without changing routing.
    pub(crate) fn preserves_sharding(&self, previous: &Self) -> bool {
        self.dir_id == previous.dir_id
            && self.num_shards == previous.num_shards
            && self.sharding_specs == previous.sharding_specs
    }

    /// A new spec must resolve against the schema it lands on. For a retained
    /// spec, a source already missing before the edit must not block unrelated edits.
    pub(crate) fn check_sharding_sources(
        &self,
        before: Option<&Schema>,
        after: &Schema,
    ) -> Result<()> {
        for spec in &self.sharding_specs {
            for &id in spec.fields.iter().flat_map(|field| &field.source_ids) {
                if after.field_by_id(id).is_some() {
                    continue;
                }
                let Some(before) = before else {
                    return Err(Error::invalid_input(format!(
                        "MemWAL sharding spec {} references missing field id {id}",
                        spec.spec_id
                    )));
                };
                if before.field_by_id(id).is_none() {
                    continue;
                }
                let path = before.field_path_minimal(id)?;
                return Err(Error::invalid_input(format!(
                    "cannot drop column '{path}' (field id {id}): MemWAL sharding spec {} depends on it",
                    spec.spec_id
                )));
            }
        }
        Ok(())
    }

    /// Whether anything has been compacted; until then no index can be behind.
    pub fn tracks_coverage(&self) -> bool {
        !self.compacted_sstables.is_empty() || !self.index_catchup.is_empty()
    }

    /// Keep configuration for a fresh MemWAL incarnation on a branch or clone,
    /// clearing compaction progress, index catch-up, and snapshot fields.
    ///
    /// ```
    /// # use lance_table::system_index::mem_wal::MemWalIndexDetails;
    /// let source = MemWalIndexDetails {
    ///     num_shards: 4,
    ///     snapshot_ts_millis: 100,
    ///     ..Default::default()
    /// };
    /// let branch = source.for_new_incarnation("a1b2c3d4".into());
    /// assert_eq!(branch.num_shards, 4);
    /// assert_eq!(branch.snapshot_ts_millis, 0);
    /// ```
    pub fn for_new_incarnation(self, dir_id: String) -> Self {
        Self {
            num_shards: self.num_shards,
            sharding_specs: self.sharding_specs,
            maintained_indexes: self.maintained_indexes,
            maintain_all_indexes: self.maintain_all_indexes,
            writer_config_defaults: self.writer_config_defaults,
            dir_id,
            ..Default::default()
        }
    }
}

impl From<&MemWalIndexDetails> for pb::MemWalIndexDetails {
    fn from(details: &MemWalIndexDetails) -> Self {
        Self {
            snapshot_ts_millis: details.snapshot_ts_millis,
            num_shards: details.num_shards,
            inline_snapshots: details.inline_snapshots.clone(),
            sharding_specs: details.sharding_specs.iter().map(|rs| rs.into()).collect(),
            maintained_indexes: details.maintained_indexes.clone(),
            maintain_all_indexes: Some(details.maintain_all_indexes),
            compacted_sstables: details
                .compacted_sstables
                .iter()
                .map(|sstable| sstable.into())
                .collect(),
            index_catchup: details.index_catchup.iter().map(|icp| icp.into()).collect(),
            writer_config_defaults: details.writer_config_defaults.clone(),
            dir_id: details.dir_id.clone(),
        }
    }
}

impl TryFrom<pb::MemWalIndexDetails> for MemWalIndexDetails {
    type Error = Error;

    fn try_from(details: pb::MemWalIndexDetails) -> lance_core::Result<Self> {
        Ok(Self {
            snapshot_ts_millis: details.snapshot_ts_millis,
            num_shards: details.num_shards,
            inline_snapshots: details.inline_snapshots,
            sharding_specs: details
                .sharding_specs
                .into_iter()
                .map(ShardingSpec::from)
                .collect(),
            maintained_indexes: details.maintained_indexes,
            maintain_all_indexes: details.maintain_all_indexes.unwrap_or(false),
            compacted_sstables: details
                .compacted_sstables
                .into_iter()
                .map(CompactedSsTable::try_from)
                .collect::<lance_core::Result<_>>()?,
            index_catchup: details
                .index_catchup
                .into_iter()
                .map(IndexCatchupProgress::try_from)
                .collect::<lance_core::Result<_>>()?,
            writer_config_defaults: details.writer_config_defaults,
            dir_id: details.dir_id,
        })
    }
}

/// MemWAL Index provides access to MemWAL configuration and state.
#[derive(Debug, Clone, PartialEq, Eq, DeepSizeOf)]
pub struct MemWalIndex {
    pub details: MemWalIndexDetails,
}

impl MemWalIndex {
    pub fn new(details: MemWalIndexDetails) -> Self {
        Self { details }
    }

    pub fn compacted_generation_for_shard(&self, shard_id: &Uuid) -> Option<u64> {
        self.details
            .compacted_sstables
            .iter()
            .find(|sstable| &sstable.shard_id == shard_id)
            .map(|sstable| sstable.generation)
    }

    /// Get the caught up generation for a specific index and shard.
    /// Returns None if the index is not tracked (assumed fully caught up).
    pub fn index_caught_up_generation(&self, index_name: &str, shard_id: &Uuid) -> Option<u64> {
        self.details
            .index_catchup
            .iter()
            .find(|icp| icp.index_name == index_name)
            .and_then(|icp| icp.caught_up_generation_for_shard(shard_id))
    }
}

// Reading and updating the `IndexMetadata` entry that carries the details above.

/// Load MemWalIndexDetails from an IndexMetadata.
pub fn load_mem_wal_index_details(index: IndexMetadata) -> Result<MemWalIndexDetails> {
    if let Some(details_any) = index.index_details.as_ref() {
        if !details_any.type_url.ends_with("MemWalIndexDetails") {
            return Err(Error::index(format!(
                "Index details is not for the MemWAL index, but {}",
                details_any.type_url
            )));
        }

        Ok(MemWalIndexDetails::try_from(
            details_any.to_msg::<pb::MemWalIndexDetails>()?,
        )?)
    } else {
        Err(Error::index("Index details not found for the MemWAL index"))
    }
}

/// Read MemWAL index details from a manifest without decoding its fragments.
///
/// Returns `None` when the manifest does not contain the MemWAL system index.
///
/// # Example
///
/// ```no_run
/// # use lance_core::Result;
/// # use lance_io::storage::Storage;
/// # use lance_table::io::commit::ManifestLocation;
/// # use lance_table::system_index::mem_wal::read_mem_wal_index_details;
/// # async fn example(storage: &Storage, location: &ManifestLocation) -> Result<()> {
/// let details = read_mem_wal_index_details(storage, location).await?;
/// # let _ = details;
/// # Ok(())
/// # }
/// ```
pub async fn read_mem_wal_index_details(
    storage: &Storage,
    location: &ManifestLocation,
) -> Result<Option<MemWalIndexDetails>> {
    let indices =
        crate::io::manifest::read_manifest_index_metadata_selective(storage, location, |summary| {
            summary.name == MEM_WAL_INDEX_NAME
        })
        .await?;
    let Some(index) = indices
        .into_iter()
        .find(|index| index.summary.name == MEM_WAL_INDEX_NAME)
    else {
        return Ok(None);
    };
    index.metadata.map(load_mem_wal_index_details).transpose()
}

/// Open the MemWAL index from its metadata.
pub fn open_mem_wal_index(index: IndexMetadata) -> Result<Arc<MemWalIndex>> {
    Ok(Arc::new(MemWalIndex::new(load_mem_wal_index_details(
        index,
    )?)))
}

/// Rejects with [`Error::StaleMemWal`] unless `indices` carries the MemWAL
/// `dir_id`. Runs at manifest build, so it also catches commits that never rebase.
pub fn check_mem_wal_dir_id(indices: &[IndexMetadata], dir_id: &str) -> Result<()> {
    load_mem_wal_for_dir(indices, dir_id).map(|_| ())
}

pub(crate) fn load_mem_wal_for_dir(
    indices: &[IndexMetadata],
    dir_id: &str,
) -> Result<MemWalIndexDetails> {
    let Some(index) = indices.iter().find(|idx| idx.name == MEM_WAL_INDEX_NAME) else {
        return Err(Error::stale_mem_wal(format!(
            "the MemWAL `{dir_id}` this commit was built for was removed"
        )));
    };
    let current = load_mem_wal_index_details(index.clone())?;
    if current.dir_id != dir_id {
        return Err(Error::stale_mem_wal(format!(
            "the MemWAL `{dir_id}` this commit was built for was replaced by `{}`",
            current.dir_id
        )));
    }
    Ok(current)
}

/// Update `compacted_sstables` in the MemWAL index.
///
/// Called from the final data-changing merge-insert commit for a compaction
/// target, so the rows and the generation that describes them publish
/// together.
///
/// A proposed generation must be **strictly greater** than the one the latest
/// state records for that shard, and a stale one fails the whole transaction.
/// Accepting it while keeping the larger marker would publish that worker's row
/// mutations under a generation it did not produce, and anything reading only
/// the marker could then stop serving SSTables whose rows were never inserted.
///
/// Every other `MemWalIndexDetails` field is carried through untouched.
pub fn update_mem_wal_index_compacted_sstables(
    indices: &mut [IndexMetadata],
    dataset_version: u64,
    new_compacted_sstables: Vec<CompactedSsTable>,
) -> Result<()> {
    if new_compacted_sstables.is_empty() {
        return Ok(());
    }
    check_distinct_compacted_shards(&new_compacted_sstables)?;
    let pos = mem_wal_index_position_for_progress(indices)?;
    // Validated against a copy so a rejected update leaves `indices` exactly as
    // the caller passed it.
    let mut details = load_mem_wal_index_details(indices[pos].clone())?;
    advance_compacted_sstables(&mut details, new_compacted_sstables)?;
    // Replaced in place so the index list keeps its order.
    indices[pos] = new_mem_wal_index_meta(dataset_version, details)?;
    Ok(())
}

/// Refuse an SSTable compaction update that advances one shard twice.
pub fn check_distinct_compacted_shards(new_compacted_sstables: &[CompactedSsTable]) -> Result<()> {
    let mut seen_shards = HashSet::with_capacity(new_compacted_sstables.len());
    for sstable in new_compacted_sstables {
        if !seen_shards.insert(sstable.shard_id) {
            return Err(Error::invalid_input(format!(
                "Duplicate shard {} in one SSTable compaction update; each shard \
                 may advance at most once per transaction",
                sstable.shard_id
            )));
        }
    }
    Ok(())
}

/// Where the MemWAL index sits in `indices`, which recording compaction
/// progress requires.
pub fn mem_wal_index_position_for_progress(indices: &[IndexMetadata]) -> Result<usize> {
    // Default details would describe a table with no MemWAL shards at all, so
    // the recorded generation would name a shard nothing can corroborate.
    // Refuse instead of inventing metadata.
    indices
        .iter()
        .position(|idx| idx.name == MEM_WAL_INDEX_NAME)
        .ok_or_else(|| {
            Error::invalid_input(format!(
                "Cannot record SSTable compaction progress: the {} system index \
                 does not exist on this table",
                MEM_WAL_INDEX_NAME
            ))
        })
}

/// Record `new_compacted_sstables` in `details`, one generation per shard.
/// The shards must already be distinct; see
/// [`check_distinct_compacted_shards`].
pub fn advance_compacted_sstables(
    details: &mut MemWalIndexDetails,
    new_compacted_sstables: Vec<CompactedSsTable>,
) -> Result<()> {
    for new_sstable in new_compacted_sstables {
        match details
            .compacted_sstables
            .iter_mut()
            .find(|sstable| sstable.shard_id == new_sstable.shard_id)
        {
            Some(existing) if new_sstable.generation <= existing.generation => {
                return Err(Error::invalid_input(format!(
                    "Stale SSTable compaction for shard {}: proposed generation {} \
                     is not greater than the recorded generation {}",
                    new_sstable.shard_id, new_sstable.generation, existing.generation
                )));
            }
            Some(existing) => existing.generation = new_sstable.generation,
            None => details.compacted_sstables.push(new_sstable),
        }
    }
    Ok(())
}

/// Create a new MemWAL index metadata entry.
///
/// A fresh UUID is minted on every rewrite, including metadata-only updates.
/// The decoded-details cache is keyed on that UUID, so the change of identity
/// is what invalidates it; holding the UUID steady would leave a warmed reader
/// answering with the state from before the update.
pub fn new_mem_wal_index_meta(
    dataset_version: u64,
    details: MemWalIndexDetails,
) -> Result<IndexMetadata> {
    Ok(IndexMetadata {
        uuid: Uuid::new_v4(),
        name: MEM_WAL_INDEX_NAME.to_string(),
        fields: vec![],
        covering_fields: vec![],
        dataset_version,
        fragment_bitmap: None,
        index_details: Some(Arc::new(prost_types::Any::from_msg(
            &pb::MemWalIndexDetails::from(&details),
        )?)),
        index_version: 0,
        created_at: Some(chrono::Utc::now()),
        base_id: None,
        // Memory WAL index is inline (no files)
        files: None,
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    })
}

/// A schema change a table with a MemWAL attached cannot take. Each is a
/// change whose meaning depends on rows the commit cannot see.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnsupportedSchemaChange {
    /// A cast takes a new field id, which rows still in the WAL cannot be
    /// matched to.
    Retype,
    /// Tightening a column to non-null is validated against the committed
    /// fragments, and a row still in the MemWAL is not among them. Flushing
    /// first does not close the window: a flush covers the generations open
    /// when it starts, and writes keep arriving into the next one, so a null
    /// can be accepted after the check and before the commit. That row is then
    /// in a table whose schema forbids it, and every later merge of it fails.
    Tightening,
    /// Writers cache the primary key by name. A writer that has not seen the
    /// rename can send a row to the wrong shard or store values under the
    /// wrong field ids, and nothing later repairs it.
    RenameKey,
    /// Every LSM read and flush hashes the primary key to tell which version
    /// of a row is the newest. Rows still in the WAL carry the key, and once
    /// the base table has no such column they can no longer be matched to its
    /// rows.
    DropKey,
}

impl UnsupportedSchemaChange {
    /// The change, if any, that going from `before` to `after` makes which a
    /// table with a MemWAL attached cannot take.
    ///
    /// Judged from the schemas alone, so a commit replayed onto a version
    /// that gained a MemWAL is refused as it is built. A change that removes
    /// a field and adds one is taken for a cast, which may rename too.
    pub fn between(before: &Schema, after: &Schema) -> Option<Self> {
        let removes_a_field = before
            .fields_pre_order()
            .any(|field| after.field_by_id(field.id).is_none());
        let adds_a_field = after
            .fields_pre_order()
            .any(|field| before.field_by_id(field.id).is_none());
        let kept = |field: &Field| after.field_by_id(field.id);
        let key = before.unenforced_primary_key();
        if removes_a_field && adds_a_field {
            Some(Self::Retype)
        } else if key.iter().any(|field| kept(field).is_none()) {
            Some(Self::DropKey)
        } else if before
            .fields_pre_order()
            .any(|field| field.nullable && kept(field).is_some_and(|kept| !kept.nullable))
        {
            Some(Self::Tightening)
        } else if key
            .iter()
            .any(|field| kept(field).is_some_and(|kept| kept.name != field.name))
        {
            Some(Self::RenameKey)
        } else {
            None
        }
    }

    /// Why the change is refused, and what to do instead.
    pub fn message(self) -> &'static str {
        match self {
            Self::Retype => {
                "cannot change a column's type on a table with a MemWAL attached: a cast takes a \
                 new field id, which rows still in the WAL cannot be matched to. Drop the MemWAL, \
                 or add a column of the new type and backfill it."
            }
            Self::Tightening => {
                "cannot make a column non-nullable on a table with a MemWAL attached: the check \
                 runs against the base table, and a write admitted into the WAL while it runs is \
                 not there to be checked. Drop the MemWAL first."
            }
            Self::RenameKey => {
                "cannot rename a primary key column on a table with a MemWAL attached: the key is \
                 how a writer identifies a row, and one that has not yet seen the new name reads \
                 the same batch differently. Drop the MemWAL first."
            }
            Self::DropKey => {
                "cannot drop a primary key column on a table with a MemWAL attached: the key is \
                 how rows still in the WAL are matched to rows in the base table. Drop the MemWAL \
                 first."
            }
        }
    }
}

/// Refuse a commit that takes a table with a MemWAL attached, as `indices`
/// say, from `before` to `after` if the MemWAL cannot take the change.
pub fn check_schema_change(
    indices: &[IndexMetadata],
    before: &Schema,
    after: &Schema,
) -> Result<()> {
    let Some(index) = indices
        .iter()
        .find(|index| index.name == MEM_WAL_INDEX_NAME)
    else {
        return Ok(());
    };
    if before == after {
        return Ok(());
    }
    if let Some(change) = UnsupportedSchemaChange::between(before, after) {
        return Err(Error::invalid_input(change.message()));
    }
    load_mem_wal_index_details(index.clone())?.check_sharding_sources(Some(before), after)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An SSTable written before the size fields existed decodes as
    /// unmeasured, not as zero. A reader that saw zero would treat a full
    /// generation as costing nothing.
    #[test]
    fn an_sstable_without_the_size_fields_decodes_as_unmeasured() {
        let legacy = pb::SsTable {
            generation: 7,
            path: "aaa_gen_7".to_string(),
            in_memory_bytes: None,
            physical_rows: None,
            primary_key_bytes: None,
            oldest_write_millis: None,
            blob_bytes: None,
        };
        let decoded = SsTable::from(legacy);
        assert_eq!(decoded.generation, 7);
        assert_eq!(decoded.in_memory_bytes, None);
        assert_eq!(decoded.physical_rows, None);
        assert_eq!(decoded.primary_key_bytes, None);
        assert_eq!(decoded.oldest_write_millis, None);
        assert_eq!(decoded.blob_bytes, None);
    }

    /// All recorded flush metadata fields survive the round trip.
    #[test]
    fn the_recorded_size_survives_the_round_trip() {
        let recorded = SsTable {
            generation: 7,
            path: "aaa_gen_7".to_string(),
            in_memory_bytes: Some(4_096),
            physical_rows: Some(10),
            primary_key_bytes: Some(80),
            oldest_write_millis: Some(1_700_000_000_123),
            blob_bytes: Some(2_048),
        };
        let encoded = pb::SsTable::from(&recorded);
        assert_eq!(encoded.in_memory_bytes, Some(4_096));
        assert_eq!(encoded.physical_rows, Some(10));
        assert_eq!(encoded.primary_key_bytes, Some(80));
        assert_eq!(encoded.oldest_write_millis, Some(1_700_000_000_123));
        assert_eq!(encoded.blob_bytes, Some(2_048));
        assert_eq!(SsTable::from(encoded), recorded);
    }

    /// The seal's holder and the MemWAL `dir_id` survive the round trip; a
    /// manifest without a holder decodes as unsealed by anyone.
    #[test]
    fn the_seal_holder_and_dir_id_survive_the_round_trip() {
        let sealed = ShardManifest {
            shard_id: Uuid::new_v4(),
            version: 3,
            shard_spec_id: 0,
            shard_field_values: HashMap::new(),
            writer_epoch: 4,
            replay_after_wal_entry_position: 0,
            wal_entry_position_last_seen: 0,
            current_generation: 1,
            sstables: vec![],
            status: ShardStatus::Sealed,
            sealed_by: Some(SealedBy {
                txn: "txn-1".to_string(),
                sealed_at_millis: 1_700_000_000_000,
            }),
        };
        let decoded = ShardManifest::try_from(pb::ShardManifest::from(&sealed)).unwrap();
        assert_eq!(decoded, sealed);

        let unsealed = ShardManifest {
            status: ShardStatus::Active,
            sealed_by: None,
            ..sealed
        };
        let decoded = ShardManifest::try_from(pb::ShardManifest::from(&unsealed)).unwrap();
        assert_eq!(decoded.sealed_by, None);

        let details = MemWalIndexDetails {
            dir_id: "a1b2c3d4".to_string(),
            ..Default::default()
        };
        let decoded = MemWalIndexDetails::try_from(pb::MemWalIndexDetails::from(&details)).unwrap();
        assert_eq!(decoded.dir_id, "a1b2c3d4");
    }

    /// A new incarnation on a branch or clone keeps configuration and swaps in
    /// the new `dir_id`, while clearing compaction, catch-up, and snapshot state.
    #[test]
    fn for_new_incarnation_keeps_config_and_clears_progress() {
        let shard = Uuid::new_v4();
        let spec = ShardingSpec {
            spec_id: 1,
            fields: vec![ShardingField {
                field_id: "f1".to_string(),
                source_ids: vec![0],
                transform: Some("identity".to_string()),
                expression: None,
                result_type: "int32".to_string(),
                parameters: HashMap::new(),
            }],
        };
        let mut defaults = HashMap::new();
        defaults.insert("custom_knob".to_string(), "custom_value".to_string());

        let source = MemWalIndexDetails {
            snapshot_ts_millis: 1_700_000_000_000,
            num_shards: 4,
            inline_snapshots: Some(vec![1, 2, 3]),
            sharding_specs: vec![spec.clone()],
            maintained_indexes: vec!["vec_idx".to_string()],
            maintain_all_indexes: true,
            compacted_sstables: vec![CompactedSsTable::new(shard, 5)],
            index_catchup: vec![IndexCatchupProgress::new(
                "vec_idx".to_string(),
                vec![CompactedSsTable::new(shard, 3)],
            )],
            writer_config_defaults: defaults.clone(),
            dir_id: "aaaaaaaa".to_string(),
        };

        let cloned = source.for_new_incarnation("bbbbbbbb".to_string());
        assert_eq!(
            cloned,
            MemWalIndexDetails {
                snapshot_ts_millis: 0,
                num_shards: 4,
                inline_snapshots: None,
                sharding_specs: vec![spec],
                maintained_indexes: vec!["vec_idx".to_string()],
                maintain_all_indexes: true,
                compacted_sstables: Vec::new(),
                index_catchup: Vec::new(),
                writer_config_defaults: defaults,
                dir_id: "bbbbbbbb".to_string(),
            }
        );
    }

    #[tokio::test]
    async fn test_read_mem_wal_index_details_without_decoding_fragments() {
        use crate::io::commit::write_manifest_file_to_path;
        use crate::transaction::test_support::{sample_index_metadata, sample_manifest};

        let storage = Storage::memory();
        let location =
            ManifestLocation::from_external_path(1, "table/_versions/1.manifest").unwrap();
        let details = MemWalIndexDetails {
            snapshot_ts_millis: 42,
            num_shards: 3,
            dir_id: "a1b2c3d4".to_string(),
            ..Default::default()
        };
        let regular_index = sample_index_metadata("regular");
        let mem_wal_index = new_mem_wal_index_meta(1, details.clone()).unwrap();
        let mut manifest = sample_manifest();
        write_manifest_file_to_path(
            &storage,
            &mut manifest,
            Some(vec![mem_wal_index, regular_index.clone()]),
            &location.path,
            None,
        )
        .await
        .unwrap();

        assert_eq!(
            read_mem_wal_index_details(&storage, &location)
                .await
                .unwrap(),
            Some(details)
        );

        let missing_location =
            ManifestLocation::from_external_path(2, "table/_versions/2.manifest").unwrap();
        let mut manifest_without_mem_wal = sample_manifest();
        write_manifest_file_to_path(
            &storage,
            &mut manifest_without_mem_wal,
            Some(vec![regular_index]),
            &missing_location.path,
            None,
        )
        .await
        .unwrap();
        assert_eq!(
            read_mem_wal_index_details(&storage, &missing_location)
                .await
                .unwrap(),
            None
        );
    }
}
