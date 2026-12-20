// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Crate-internal MemWAL items reachable from the `mem_wal_suite` integration
//! target. Same rules as the parent module.

use std::sync::Arc;

use arrow_array::RecordBatch;
use datafusion::physical_plan::ExecutionPlan;
use lance_core::Result;
use lance_core::datatypes::Schema;
use lance_table::format::IndexMetadata;

use crate::dataset::mem_wal::index::{
    BTreeMemIndex, FtsMemIndex, FtsMemIndexPlugin, HnswMemIndex, IndexStore, ResolvedIndex,
};
use crate::dataset::mem_wal::memtable::batch_store::StoredBatch;

pub use crate::dataset::mem_wal::scanner::sstable_cache::RunOnOpen;
pub use crate::dataset::mem_wal::wal::{WalTailer, WriterCursors};

/// Mirrors `dataset::mem_wal::scanner::planner::SOURCE_SCAN_BUILD_CONCURRENCY`.
pub const SOURCE_SCAN_BUILD_CONCURRENCY: usize =
    crate::dataset::mem_wal::scanner::planner::SOURCE_SCAN_BUILD_CONCURRENCY;

pub fn newest_checks(plan: &Arc<dyn ExecutionPlan>) -> usize {
    crate::dataset::mem_wal::memtable::scanner::newest_checks(plan)
}

pub trait IndexStoreInternals {
    fn set_durability(&mut self, cursors: Arc<WriterCursors>, global_offset: usize);
    fn get_btree(&self, name: &str) -> Option<&BTreeMemIndex>;
    fn get_hnsw(&self, name: &str) -> Option<&HnswMemIndex>;
    fn get_fts(&self, name: &str) -> Option<&FtsMemIndex>;
}

impl IndexStoreInternals for IndexStore {
    fn set_durability(&mut self, cursors: Arc<WriterCursors>, global_offset: usize) {
        IndexStore::set_durability(self, cursors, global_offset)
    }

    fn get_btree(&self, name: &str) -> Option<&BTreeMemIndex> {
        IndexStore::get_btree(self, name)
    }

    fn get_hnsw(&self, name: &str) -> Option<&HnswMemIndex> {
        IndexStore::get_hnsw(self, name)
    }

    fn get_fts(&self, name: &str) -> Option<&FtsMemIndex> {
        IndexStore::get_fts(self, name)
    }
}

pub trait StoredBatchInternals {
    fn estimate_batch_size(batch: &RecordBatch) -> usize;
}

impl StoredBatchInternals for StoredBatch {
    fn estimate_batch_size(batch: &RecordBatch) -> usize {
        StoredBatch::estimate_batch_size(batch)
    }
}

pub trait WriterCursorsInternals {
    fn advance_durable(&self, global_count: usize);
}

impl WriterCursorsInternals for WriterCursors {
    fn advance_durable(&self, global_count: usize) {
        WriterCursors::advance_durable(self, global_count)
    }
}

pub trait FtsMemIndexPluginInternals {
    fn resolve_from_metadata(
        name: &str,
        schema: &Schema,
        index_meta: &IndexMetadata,
    ) -> Result<ResolvedIndex>;
}

impl FtsMemIndexPluginInternals for FtsMemIndexPlugin {
    fn resolve_from_metadata(
        name: &str,
        schema: &Schema,
        index_meta: &IndexMetadata,
    ) -> Result<ResolvedIndex> {
        FtsMemIndexPlugin::resolve_from_metadata(name, schema, index_meta)
    }
}
