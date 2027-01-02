// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Execution plan nodes for LSM scanner.
//!
//! This module contains custom DataFusion execution plan implementations
//! for LSM tree query execution:
//!
//! - [`MemtableGenTagExec`]: Wraps a scan to add `_memtable_gen` column
//! - [`BloomFilterGuardExec`]: Guards child execution with bloom filter check
//! - [`CoalesceFirstExec`]: Returns first non-empty result with short-circuit
//! - [`FirstByPkExec`]: Keeps the first row per PK from an ordered stream (the cross-column collapse)
//! - [`PkBlockFilterExec`]: Drops rows whose PK was superseded by a newer generation (the cross-generation block-list)
//! - [`SchemaRelabelExec`]: Re-labels batches to an exact schema (the logical/storage nullability boundary)
//! - [`OrderedConcatExec`]: Merges partitions into one in partition order (a deterministic union)

mod bloom_guard;
mod coalesce_first;
mod first_by_pk;
mod generation_tag;
mod ordered_concat;
mod pk;
mod pk_block_filter;
mod reconcile;
mod schema_relabel;
mod search_refill;
mod sstable_lookup;

pub(crate) use bloom_guard::PkBloomHashes;
pub use bloom_guard::{BloomFilterGuardExec, compute_pk_hash_from_scalars};
pub use coalesce_first::CoalesceFirstExec;
pub use first_by_pk::FirstByPkExec;
pub use generation_tag::{MEMTABLE_GEN_COLUMN, MemtableGenTagExec};
pub use ordered_concat::OrderedConcatExec;
pub use pk::{
    PkHashBatch, ROW_ADDRESS_COLUMN, compute_pk_hash, is_supported_pk_type, resolve_pk_indices,
    validate_pk_types,
};
pub use pk_block_filter::PkBlockFilterExec;
pub(super) use pk_block_filter::{filter_batch as filter_blocked_keys, probe_blocked_keys};
pub(crate) use reconcile::ReconcileExec;
pub use schema_relabel::SchemaRelabelExec;
pub(super) use search_refill::SearchRefillExec;
pub(super) use sstable_lookup::SsTablePointLookupExec;
