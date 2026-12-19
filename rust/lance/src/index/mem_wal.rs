// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! MemWAL Index operations.
//!
//! The index data structures and the helpers that read and update the index's
//! `IndexMetadata` entry live in [`lance_table::system_index::mem_wal`]; this
//! module holds the dataset-level operations built on top of them.

pub(crate) use lance_table::system_index::mem_wal::{
    load_mem_wal_index_details, new_mem_wal_index_meta, open_mem_wal_index,
};
