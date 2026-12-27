// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Physical table writers, streaming inserts, and host callbacks.

pub(crate) mod bases;
mod column_rewrites;
mod deletions;
#[doc(hidden)]
pub mod dictionary_budget;
mod file;
mod fragments;
mod insert;
mod params;
mod parts;
pub mod progress;
pub mod representation;
pub(crate) mod schema;
mod schema_adapter;
mod seeds;

#[doc(hidden)]
pub use bases::{
    PRIMARY_BASE_ID, TargetBaseInfo, resolve_initial_base_targets,
    validate_and_resolve_target_bases, validate_and_resolve_target_bases_with_primary,
};
pub use column_rewrites::{
    materialize_column_rewrites, rewritten_column_files, rewritten_column_offsets,
};
pub use deletions::{
    AppliedDeletions, DeletionArtifacts, DeletionWriteOptions, FragmentDeletion,
    UpdatedDeletionFile, apply_deletions, apply_deletions_with_options, write_deletions,
};
pub(crate) use deletions::{merge_fragment_deletions, write_fragment_deletions};
#[doc(hidden)]
pub use file::{
    GenericWriter, open_update_writer, open_update_writer_with_options, writes_blob_v2,
};
#[doc(hidden)]
pub use fragments::{
    FragmentWriteOptions, cleanup_data_files, cleanup_data_fragments, write_fragments,
};
pub use insert::{InsertBuilder, WrittenFragments};
pub use lance_table::transaction::FragmentColumnRewrite;
#[doc(hidden)]
pub use params::WriteParams as WriteParamsWithSession;
pub use params::{
    AutoCleanupParams, ColumnGroupMode, CreateColumnGroupSpec, ExternalBlobMode, WriteMode,
};

/// Options for writing a table with a [`crate::TableSession`].
pub type WriteParams = WriteParamsWithSession<crate::TableSession>;
#[doc(hidden)]
pub use bases::blob_v2_external_base_resolver;
pub(crate) use file::{WriterOptions, open_update_writer_in_base_with_options, open_writer};
pub(crate) use fragments::{write_fragments_direct, write_fragments_with_v1_buffer_accounting};
mod create_groups;
pub use parts::{DataFilePart, DataFileTarget};
pub use progress::{WriteProgressFn, WriteStats};
#[doc(hidden)]
pub use schema::{
    blob_write_comparison_schemas, promote_legacy_blob_schema, schema_compare_options,
    validate_row_limits,
};
#[doc(hidden)]
pub use schema_adapter::SchemaAdapter;
#[doc(hidden)]
pub use seeds::SeedCollector;
pub use seeds::WriteSeedHook;
