// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

#![doc = include_str!("../README.md")]

pub mod blob;
pub mod branch_location;
pub mod builder;
pub mod caches;
pub mod commit;
#[doc(hidden)]
pub mod frag_reuse;
pub mod fragment;
pub mod io;
pub mod namespace_manifest;
pub mod optimize;
pub mod overlay;
#[doc(hidden)]
pub mod read_budget;
pub mod refs;
pub mod rowids;
pub mod session;
pub mod take;
pub mod write;

pub use write::{
    CreateColumnGroupSpec, InsertBuilder, WriteMode, WriteParams, WriteSeedHook, WrittenFragments,
};

#[doc(hidden)]
pub mod base;
#[doc(hidden)]
pub mod paths;

#[cfg(test)]
mod cold_open_tests;
mod manifest;
mod table;
#[cfg(test)]
mod test_util;

pub use base::TableStorage;
pub use builder::TableBuilder;
pub use commit::{CommitBuilder, CommitIndexHook, ReadSnapshot};
pub use fragment::{
    BaseSchedulers, FileFragment, FragReadConfig, FragmentReadContext, FragmentReader,
    FragmentSession, ScanOptions, scan_fragments,
};
#[doc(hidden)]
pub use manifest::AdmittedIndexSection;
pub use manifest::{group_base_location, group_manifest_location};
pub use session::TableSession;
pub use table::{
    Table, TableState, TableView, TransactionHistoryPage, TransactionSummary, Version, VersionRef,
    VersionTransaction,
};
pub use take::{MissingRowPolicy, TakeOptions, TakeProjection, TakeSelection};
