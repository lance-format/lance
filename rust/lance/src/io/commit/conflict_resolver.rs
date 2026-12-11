// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Rebase dataset transactions over concurrent commits.

use std::sync::Arc;

use lance_select::RowAddrTreeMap;
use lance_table::transaction::coverage_repair::CommittedHistory;
use lance_table::transaction::{TaggedRewriteAssembly, Transaction};
use lance_table_runtime::commit::conflict_resolver as runtime;

use crate::{Dataset, Result};

use super::LanceCommitHook;

/// Rebase a staged transaction against a dataset's committed changes.
#[derive(Debug)]
pub struct TransactionRebase<'a>(runtime::TransactionRebase<'a>);

impl<'a> TransactionRebase<'a> {
    /// Capture the staged transaction and its read snapshot.
    pub async fn try_new(
        dataset: &Dataset,
        transaction: Transaction,
        affected_rows: Option<&'a RowAddrTreeMap>,
    ) -> Result<Self> {
        Self::try_new_with_inserted_row_count(dataset, transaction, affected_rows, None).await
    }

    /// Capture a staged write with its writer's observed number of inserted rows.
    /// When the count is unknown, an unfiltered row rewrite can require a retry
    /// even if the matched rows were disjoint.
    ///
    /// ```
    /// # use lance::{Dataset, Result, dataset::write::merge_insert::UncommittedMergeInsert};
    /// # use lance::io::commit::conflict_resolver::TransactionRebase;
    /// # async fn rebase(dataset: &Dataset, staged: UncommittedMergeInsert) -> Result<()> {
    /// let rebase = TransactionRebase::try_new_with_inserted_row_count(
    ///     dataset, staged.transaction, staged.affected_rows.as_ref(), Some(staged.stats.num_inserted_rows),
    /// ).await?;
    /// # Ok(()) }
    /// ```
    pub async fn try_new_with_inserted_row_count(
        dataset: &Dataset,
        transaction: Transaction,
        affected_rows: Option<&'a RowAddrTreeMap>,
        inserted_row_count: Option<u64>,
    ) -> Result<Self> {
        Ok(Self(
            runtime::TransactionRebase::try_new_with_inserted_row_count(
                &dataset.table_view().to_table(),
                transaction,
                affected_rows,
                inserted_row_count,
            )
            .await?,
        ))
    }

    pub(crate) fn for_staged_replay(self) -> Self {
        Self(self.0.for_staged_replay())
    }

    /// Load the landing snapshot metadata needed by the conflict checks.
    pub async fn load_current_lineage(&mut self, dataset: &Dataset) -> Result<()> {
        self.0
            .load_current_lineage(&dataset.table_view().to_table())
            .await
    }

    /// Check a committed transaction and record its effect on this rebase.
    pub fn check_txn(&mut self, transaction: &Transaction, version: u64) -> Result<()> {
        self.0.check_txn(transaction, version)
    }

    /// Check `committed`, every transaction from the one after `since` up to
    /// `latest` in version order, as a commit does. Unlike
    /// [`Self::check_txn`], this can carry the rebase across an action set.
    pub(crate) async fn check_txns(
        &mut self,
        since: &Dataset,
        latest: &Dataset,
        committed: &[(u64, &Transaction)],
    ) -> Result<()> {
        if !committed.is_empty() && self.0.needs_committed_history(committed) {
            let mut history = vec![since.manifest.clone()];
            for &(version, _) in committed {
                if version != latest.manifest.version {
                    history.push(latest.checkout_version(version).await?.manifest.clone());
                }
            }
            history.push(latest.manifest.clone());
            if let Some(history) = CommittedHistory::of(history) {
                self.0.record_history(history);
            }
        }
        self.0
            .check_txns(&since.manifest, &latest.manifest, committed)
    }

    /// Finish the rebase, writing merged deletion vectors when required.
    pub async fn finish(self, dataset: &Dataset) -> Result<Transaction> {
        Ok(self.finish_with_tagged_rewrite(dataset).await?.0)
    }

    /// Finish the rebase and return any tagged fragment-reuse history assembled
    /// for the manifest build.
    pub async fn finish_with_tagged_rewrite(
        self,
        dataset: &Dataset,
    ) -> Result<(Transaction, Option<Arc<TaggedRewriteAssembly>>)> {
        let hook = LanceCommitHook::new(dataset.session.clone());
        // Staged index replay also awaits this method. Keep the row-history
        // and index-rebase I/O state out of its caller's future.
        Box::pin(
            self.0
                .finish_with_index_hook(&dataset.table_view().to_table(), Some(&hook)),
        )
        .await
    }
}

#[cfg(test)]
mod tests;
