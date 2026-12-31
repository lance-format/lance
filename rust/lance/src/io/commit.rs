// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Trait for commit implementations.
//!
//! In Lance, a transaction is committed by writing the next manifest file.
//! However, care should be taken to ensure that the manifest file is written
//! only once, even if there are concurrent writers. Different stores have
//! different abilities to handle concurrent writes, so a trait is provided
//! to allow for different implementations.
//!
//! The trait [`CommitHandler`] can be implemented to provide different commit
//! strategies. The default implementation for most object stores is
//! `ConditionalPutCommitHandler`, which writes the manifest to a temporary path, then
//! renames the temporary path to the final path if no object already exists
//! at the final path.
//!
//! When providing your own commit handler, most often you are implementing in
//! terms of a lock. The trait `CommitLock` can be implemented as a simpler
//! alternative to [`CommitHandler`].

use std::sync::Arc;

#[cfg(test)]
use lance_io::storage::Path;
use lance_io::storage::Storage;
use lance_table::format::{Manifest, ManifestBuildConfig};
#[cfg(test)]
use lance_table::io::commit::ManifestNamingScheme;
use lance_table::io::commit::{CommitHandler, ManifestLocation};
use lance_table::transaction::Transaction;

#[cfg(test)]
use crate::session::Session;
use crate::{Dataset, Result};

use lance_table_runtime::commit as runtime;

mod hooks;

pub(crate) use hooks::LanceCommitHook;
#[cfg(test)]
pub(crate) use hooks::{
    AUTO_CLEANUP_INLINE_BUDGET, AUTO_CLEANUP_TIMEOUT_COOLDOWN, CLEANUP_IN_FLIGHT,
    CLEANUP_TIMED_OUT_AT,
};
pub use lance_table_runtime::namespace_manifest;
/// Directory, relative to the dataset root, that holds transaction files.
pub use lance_table_runtime::paths::TRANSACTIONS_DIR;
/// Largest serialized transaction size that is embedded in the manifest.
///
/// A larger transaction is not inlined; [`CommitHandler::commit`] receives
/// `None` for it, and it is reachable only through its transaction file
/// (see [`read_transaction_file`]). This crate's own unit tests use a smaller
/// threshold.
#[cfg(not(test))]
pub use runtime::MAX_INLINE_TRANSACTION_BYTES;
pub(crate) use runtime::TransactionReadSource;
pub use runtime::manifest_needs_migration;
/// Read the transaction a manifest names in `Manifest::transaction_file`.
///
/// `transaction_file` is resolved under [`TRANSACTIONS_DIR`] of `base_path`.
/// A [`CommitHandler`] that receives no inline transaction can use this to
/// load it.
pub use runtime::read_transaction_file;
pub(crate) use runtime::{
    CommitTransactionOptions, ConcurrentVersion, commit_attempt_budget,
    detect_overlapping_fragments, fix_schema,
};
#[cfg(test)]
pub(crate) use runtime::{ReclaimOnLoss, write_transaction_file};

pub mod conflict_resolver;

pub(crate) async fn commit_transaction(
    dataset: &Dataset,
    storage: &Storage,
    commit_handler: &dyn CommitHandler,
    transaction: &Transaction,
    options: CommitTransactionOptions<'_>,
) -> Result<(Manifest, ManifestLocation)> {
    commit_transaction_with_local_built(
        dataset,
        storage,
        commit_handler,
        transaction,
        options,
        Vec::new(),
    )
    .await
}

pub(crate) async fn commit_transaction_with_local_built(
    dataset: &Dataset,
    storage: &Storage,
    commit_handler: &dyn CommitHandler,
    transaction: &Transaction,
    options: CommitTransactionOptions<'_>,
    local_built_indices: Vec<lance_table::format::IndexMetadata>,
) -> Result<(Manifest, ManifestLocation)> {
    let hook = LanceCommitHook::new(dataset.session.clone())
        .with_read_dataset(
            matches!(
                &transaction.operation,
                lance_table::transaction::Operation::CreateIndex { .. }
            )
            .then(|| Arc::new(dataset.clone())),
            Some(transaction.read_version),
        )
        .with_local_built_indices(local_built_indices);
    Box::pin(runtime::commit_transaction(
        &dataset.table_view().to_table(),
        storage,
        commit_handler,
        transaction,
        options,
        hook.hooks(),
    ))
    .await
}

pub(crate) async fn load_and_sort_new_transactions(
    dataset: &Dataset,
    source: TransactionReadSource,
) -> Result<(Dataset, Vec<(u64, Arc<Transaction>)>)> {
    let (table, transactions) =
        runtime::load_and_sort_new_transactions(&dataset.table_view().to_table(), source).await?;
    let dataset = Dataset::from_table_with_index_cache(
        table,
        dataset.session.clone(),
        dataset.index_cache.clone(),
    );
    Ok((dataset, transactions))
}

/// Checks `transaction`, read from `dataset`, against every version
/// committed since by the rules [`commit_transaction`] applies before it
/// rebases, and returns the latest dataset those checks covered. Writes
/// nothing.
pub(crate) async fn check_versions_since_read(
    dataset: &Dataset,
    transaction: &Transaction,
    build_config: &ManifestBuildConfig,
) -> Result<Dataset> {
    let table = runtime::check_versions_since_read(
        &dataset.table_view().to_table(),
        transaction,
        build_config,
    )
    .await?;
    Ok(Dataset::from_table_with_index_cache(
        table,
        dataset.session.clone(),
        dataset.index_cache.clone(),
    ))
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) async fn commit_new_dataset(
    storage: &Storage,
    source_store: Option<&Storage>,
    commit_handler: &Arc<dyn CommitHandler>,
    base_path: &Path,
    uri: &str,
    transaction: &Transaction,
    build_config: &ManifestBuildConfig,
    manifest_naming_scheme: ManifestNamingScheme,
    metadata_cache: &crate::session::caches::DSMetadataCache,
    session: Arc<Session>,
    inherited_field_ids: bool,
) -> Result<(Manifest, ManifestLocation)> {
    let hook = LanceCommitHook::new(session.clone());
    runtime::commit_new_dataset(
        storage,
        source_store,
        commit_handler,
        base_path,
        uri,
        transaction,
        build_config,
        manifest_naming_scheme,
        metadata_cache,
        session.table_session.clone(),
        inherited_field_ids,
        hook.hooks(),
    )
    .await
}

/// Smaller threshold so tests can exercise transaction spill with a small payload.
#[cfg(test)]
pub(crate) const MAX_INLINE_TRANSACTION_BYTES: usize = 64 * 1024;

#[cfg(test)]
mod conflict_matrix;
#[cfg(all(feature = "dynamodb_tests", test))]
mod dynamodb;
#[cfg(test)]
mod external_manifest;
#[cfg(all(feature = "aws", test))]
mod paginated_s3_test;
#[cfg(all(feature = "dynamodb", test))]
mod s3_ddb_profile_test;
#[cfg(all(feature = "dynamodb_tests", test))]
mod s3_test;
#[cfg(test)]
mod tests;
