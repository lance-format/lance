// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Crate-internal MemWAL items reachable from the `mem_wal_suite` integration
//! target. Same rules as the parent module.

use std::sync::Arc;

use datafusion::physical_plan::ExecutionPlan;
use lance_core::Result;
use lance_core::datatypes::Schema;
use lance_table::format::IndexMetadata;

use crate::dataset::mem_wal::index::{
    BTreeMemIndex, FtsMemIndex, FtsMemIndexPlugin, HnswMemIndex, IndexStore, ResolvedIndex,
};

pub use crate::dataset::mem_wal::wal::WalTailer;

pub fn newest_checks(plan: &Arc<dyn ExecutionPlan>) -> usize {
    crate::dataset::mem_wal::memtable::scanner::newest_checks(plan)
}

pub trait IndexStoreInternals {
    fn get_btree(&self, name: &str) -> Option<&BTreeMemIndex>;
    fn get_hnsw(&self, name: &str) -> Option<&HnswMemIndex>;
    fn get_fts(&self, name: &str) -> Option<&FtsMemIndex>;
}

impl IndexStoreInternals for IndexStore {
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
