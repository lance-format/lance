// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Publish transactions over prewritten table fragments.

mod builder;
mod clustering;
mod create;
mod detached;
mod hooks;
pub(crate) mod index;
mod migration;
mod publish;
mod transaction;
mod transactions;

#[doc(hidden)]
pub mod conflict_resolver;
#[doc(hidden)]
pub mod retry;

pub use builder::{BatchCommitResult, CommitBuilder, CommitDestination, DEFAULT_COMMIT_TIMEOUT};
pub use hooks::CommitIndexHook;
pub(crate) use transaction::ManifestPublication;

#[doc(hidden)]
pub use builder::resolve_commit_handler;
pub(crate) use builder::validate_commit_handler_override;
#[doc(hidden)]
pub(crate) use create::commit_new_dataset_with_publication;
pub use create::{assign_new_table_field_ids, commit_new_dataset};
#[doc(hidden)]
pub use hooks::{CommitHooks, CommitLifecycleHook};
#[doc(hidden)]
pub use index::{load_all_indices, load_all_indices_from_metadata};
#[doc(hidden)]
pub use migration::{
    BadFragmentBitmapError, detect_overlapping_fragments, fix_schema, manifest_needs_migration,
    migrate_fragments,
};
#[doc(hidden)]
pub use publish::{
    MAX_INLINE_TRANSACTION_BYTES, read_transaction_file, write_manifest_file,
    write_transaction_file,
};
#[doc(hidden)]
pub use transaction::{
    CommitTransactionOptions, ConcurrentVersion, ReclaimOnLoss, check_versions_since_read,
    commit_attempt_budget, commit_transaction,
};
#[doc(hidden)]
pub use transactions::{TransactionReadSource, load_and_sort_new_transactions};

#[cfg(feature = "dynamodb")]
pub use lance_table::io::commit::dynamodb;
pub use lance_table::io::commit::external_manifest;

#[cfg(test)]
mod tests;
