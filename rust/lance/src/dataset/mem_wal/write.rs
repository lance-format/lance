// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! MemWAL write path.
//!
//! [`ShardWriter`] coordinates configuration, WAL durability, optional
//! memtables, index application, and generation flushing for one shard.
//! Configuration and validation live next to the data they govern, while
//! background task ownership and write coordination stay separate.

mod backpressure;
mod buffer;
mod config;
pub(super) mod handlers;
mod replay;
mod schema;
pub mod stats;
pub mod tasks;
pub(super) mod writer;

#[cfg(test)]
mod test_support;

#[cfg(test)]
mod tests;

pub use backpressure::{
    BackpressureController, BackpressureStats, BackpressureStatsSnapshot, BackpressureWaitGuard,
    Drain, DurabilityCell, DurabilityResult, DurabilityWatcher, LocalBackpressureController,
    ShardMemory,
};
pub use buffer::WriteBatchBuffer;
pub(crate) use config::{
    BLOB_UPLOAD_DEADLINE_KEY, MAX_IN_FLIGHT_WAL_PUTS_KEY, blob_table_settings, encode_millis,
};
pub use config::{
    DEFAULT_BLOB_UPLOAD_DEADLINE, MAX_WAL_FLUSH_INTERVAL, ShardWriterConfig, WriterOptions,
};
pub(super) use replay::{
    BudgetLease, CachedRecoveryWriterSchema, RecoveryBudgetController,
    memtable_ref_accounted_bytes, recover_shard_read_only,
};
pub(super) use schema::{WriterSchema, schema_heap_bytes};
pub use stats::{MemTableStats, WalStats, WriteStats, WriteStatsSnapshot};
pub use writer::{FreezeFence, ShardWriter, WriteResult};
