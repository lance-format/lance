// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Publish transactions over prewritten table fragments.

mod artifacts;
mod builder;
mod create;
mod detached;
mod hooks;
pub(crate) mod index;
mod lineage;
mod migration;
mod publish;
mod read_snapshot;
mod transaction;
mod transactions;

#[doc(hidden)]
pub mod conflict_resolver;
#[doc(hidden)]
pub mod retry;

pub use artifacts::CommitArtifacts;
pub(crate) use builder::validate_commit_handler_override;
pub use builder::{
    BatchCommitResult, CommitBuilder, CommitDecision, CommitDestination, DEFAULT_COMMIT_TIMEOUT,
    PreparedCommit,
};
#[doc(hidden)]
pub use builder::{can_retry_on_conflict, resolve_commit_handler, run_decision_loop};
pub use create::{assign_new_table_field_ids, commit_new_dataset};
pub use hooks::CommitIndexHook;
#[doc(hidden)]
pub use hooks::{CommitHooks, CommitLifecycleHook, CommitVerification};
#[doc(hidden)]
pub use index::{load_all_indices, load_all_indices_from_metadata};
#[doc(hidden)]
pub use lineage::{load_last_updated_at_lineage_for_rewrites, load_rewrite_row_lineage};
#[doc(hidden)]
pub use migration::{
    BadFragmentBitmapError, detect_overlapping_fragments, fix_schema, manifest_can_skip_migration,
    manifest_needs_migration, migrate_fragments,
};
#[doc(hidden)]
pub use publish::{
    MAX_INLINE_TRANSACTION_BYTES, read_transaction_file, write_manifest_file,
    write_transaction_file,
};
pub use read_snapshot::ReadSnapshot;
pub(crate) use transaction::ManifestPublication;
#[doc(hidden)]
pub use transaction::{
    CommitStats, CommitTransactionOptions, ConcurrentVersion, ReclaimOnLoss,
    check_versions_since_read, commit_attempt_budget, commit_transaction,
    commit_transaction_with_stats,
};
#[doc(hidden)]
pub(crate) use transactions::read_rebase_parent_manifest;
#[doc(hidden)]
pub use transactions::same_read_snapshot;
pub use transactions::{TransactionReadSource, load_and_sort_new_transactions};

#[cfg(feature = "dynamodb")]
pub use lance_table::io::commit::dynamodb;
pub use lance_table::io::commit::external_manifest;

#[cfg(test)]
mod tests;
