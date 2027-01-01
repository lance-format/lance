// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use futures::FutureExt;
use lance_core::{Error, Result};
use lance_derive::async_trait;
use lance_index::metrics::NoOpMetricsCollector;
use lance_io::storage::Path;
use lance_io::storage::Storage;
use lance_table::format::{IndexMetadata, Manifest, is_detached_version};
use lance_table::io::commit::InitialHistoryLock;
use lance_table::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use lance_table::transaction::{Operation, Transaction};
use lance_table_runtime::Table;
use lance_table_runtime::commit::{CommitHooks, CommitIndexHook, CommitLifecycleHook};
use roaring::RoaringBitmap;

use crate::dataset::cleanup::auto_cleanup_prepare;
use crate::dataset::index::frag_reuse::derive_superseded_segments;
use crate::index::field_dependencies::input_field_ids;
use crate::index::frag_reuse_reader::segment_supports_batch_remapping;
use crate::index::frag_reuse_with_stable_row_ids::{
    has_frag_reuse_with_stable_row_ids, validate_stable_row_id_user_indices,
};
use crate::index::loading::DatasetIndexInternalExt;
use crate::index::provenance::{
    CoverageWalks, StagedCoverageMode, unverified_coverage_at_commit,
    validate_srid_fri_staged_coverage,
};
use crate::index::segment::index_is_usable;
use crate::index::vector::details::{infer_missing_vector_details, needs_vector_details_inference};
use crate::index::vector::ivf::{PrevalidatedVectorContracts, validate_committed_vector_segments};
use crate::utils::temporal::timestamp_to_nanos;
use crate::{Dataset, session::Session};

/// Caps how long [`LanceCommitHook::after_commit`] blocks the triggering
/// write on automatic cleanup's read-only steps: preparing (which can itself
/// list manifests, e.g. for `retain_versions`) and `explain` (the same
/// manifest and object-store-prefix listing `execute` does, but never
/// deleting anything). A fast pass (the common case) still finishes inline
/// within this budget. A slow one -- e.g. listing a long manifest history on
/// a throttled or high-latency object store -- is cancelled instead of
/// holding the caller's `add`/`delete` call for as long as it takes, even
/// when nothing ends up removed. That no-op case is what the reported hang
/// was spent on, so bounding just these read-only steps already fixes it.
///
/// This budget never applies to the destructive `execute` step: once
/// `explain` finds something removable, `execute` always runs to completion
/// before `after_commit` returns, however long that takes. A delete request
/// already submitted to the object store backend cannot be reliably
/// cancelled client-side, so cutting it off partway through risks deleting a
/// file after a later operation (e.g. a `restore`) has republished a
/// reference to it, underneath a write that already returned successfully.
///
/// Shortened under `#[cfg(test)]` so tests can exercise the cancellation path
/// with an injected delay of tens of milliseconds instead of real seconds.
#[cfg(not(test))]
#[allow(clippy::redundant_pub_crate)] // re-exported crate-wide in `io::commit` for tests
pub(crate) const AUTO_CLEANUP_INLINE_BUDGET: Duration = Duration::from_secs(5);
#[cfg(test)]
#[allow(clippy::redundant_pub_crate)]
pub(crate) const AUTO_CLEANUP_INLINE_BUDGET: Duration = Duration::from_millis(200);

/// How long a table sits out automatic cleanup entirely after its listing
/// last missed [`AUTO_CLEANUP_INLINE_BUDGET`].
///
/// Without this, a table whose store is persistently slower than the budget
/// pays the full budget again on every single eligible commit, turning the
/// hang this budget exists to avoid into a fixed latency tax on every write
/// instead. Skipping cleanup outright for a cooldown period after a timeout
/// trades a temporarily stale cleanup state for keeping that tax occasional
/// rather than permanent; the next commit after the cooldown gets its own
/// fresh attempt, and a fast listing pass clears the cooldown immediately.
#[cfg(not(test))]
#[allow(clippy::redundant_pub_crate)] // re-exported crate-wide in `io::commit` for tests
pub(crate) const AUTO_CLEANUP_TIMEOUT_COOLDOWN: Duration = Duration::from_secs(60);
#[cfg(test)]
#[allow(clippy::redundant_pub_crate)]
pub(crate) const AUTO_CLEANUP_TIMEOUT_COOLDOWN: Duration = Duration::from_secs(60);

/// Tables with an auto-cleanup pass currently running, keyed by base table
/// URI. Bounds ownership of automatic cleanup to at most one in-flight pass
/// per table: if one commit's cleanup is still running (within its own
/// inline budget) when another commit lands on the same table -- from a
/// concurrent writer -- the second commit leaves cleanup to the pass already
/// running rather than starting a second, uncoordinated sweep over the same
/// manifest history.
#[allow(clippy::redundant_pub_crate)] // re-exported crate-wide in `io::commit` for tests
pub(crate) static CLEANUP_IN_FLIGHT: LazyLock<Mutex<HashSet<String>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

/// When each table's automatic cleanup last missed [`AUTO_CLEANUP_INLINE_BUDGET`],
/// keyed by base table URI. A table with a recent-enough entry here sits out
/// cleanup entirely for [`AUTO_CLEANUP_TIMEOUT_COOLDOWN`] instead of paying the
/// budget again on every eligible commit; the entry is cleared as soon as a
/// listing pass for that table finishes within budget.
#[allow(clippy::redundant_pub_crate)] // re-exported crate-wide in `io::commit` for tests
pub(crate) static CLEANUP_TIMED_OUT_AT: LazyLock<Mutex<HashMap<String, Instant>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Removes a table from [`CLEANUP_IN_FLIGHT`] when dropped, including on
/// panic, so a cleanup task that fails unexpectedly can never permanently
/// block future cleanups for that table.
struct CleanupInFlightGuard(String);

impl Drop for CleanupInFlightGuard {
    fn drop(&mut self) {
        CLEANUP_IN_FLIGHT.lock().unwrap().remove(&self.0);
    }
}

pub struct LanceCommitHook {
    session: Arc<Session>,
    read_dataset: Option<Arc<Dataset>>,
    transaction_read_version: Option<u64>,
    initial_history_lock: Option<InitialHistoryLock>,
    local_built_indices: Vec<IndexMetadata>,
    prevalidated_vector_contracts: Option<PrevalidatedVectorContracts>,
    coverage_walks: CoverageWalks,
    /// Each new segment's unverified coverage at the version the transaction
    /// read, with the version and the segment it was computed for.
    read_coverage: Mutex<HashMap<uuid::Uuid, (u64, IndexMetadata, RoaringBitmap)>>,
}

impl LanceCommitHook {
    pub(crate) fn new(session: Arc<Session>) -> Self {
        Self {
            session,
            read_dataset: None,
            transaction_read_version: None,
            initial_history_lock: None,
            local_built_indices: Vec::new(),
            prevalidated_vector_contracts: None,
            coverage_walks: CoverageWalks::default(),
            read_coverage: Mutex::default(),
        }
    }

    pub(crate) fn with_read_dataset(
        mut self,
        dataset: Option<Arc<Dataset>>,
        transaction_read_version: Option<u64>,
    ) -> Self {
        self.read_dataset = dataset;
        self.transaction_read_version = transaction_read_version;
        self
    }

    pub(crate) fn with_initial_history_lock(mut self, lock: Option<InitialHistoryLock>) -> Self {
        self.initial_history_lock = lock;
        self
    }

    pub(crate) fn with_local_built_indices(mut self, indices: Vec<IndexMetadata>) -> Self {
        self.local_built_indices = indices;
        self
    }

    pub(crate) fn with_prevalidated_vector_contracts(
        mut self,
        contracts: Option<PrevalidatedVectorContracts>,
    ) -> Self {
        self.prevalidated_vector_contracts = contracts;
        self
    }

    pub(crate) fn with_coverage_walks(mut self, walks: CoverageWalks) -> Self {
        self.coverage_walks = walks;
        self
    }

    pub(crate) fn hooks(&self) -> CommitHooks<'_> {
        CommitHooks {
            index: Some(self),
            lifecycle: Some(self),
        }
    }

    pub(crate) fn dataset(&self, table: &Table) -> Dataset {
        Dataset::from_committed_table(table.clone(), self.session.clone())
    }

    /// Coverage of a new segment that cannot be published on `dataset`. A
    /// history walk continues where an earlier call of this commit stopped.
    pub(crate) async fn unverified_coverage(
        &self,
        dataset: &Dataset,
        segment: &IndexMetadata,
        rebased_from: Option<u64>,
    ) -> Result<RoaringBitmap> {
        unverified_coverage_at_commit(
            dataset,
            segment,
            self.read_dataset.as_deref(),
            rebased_from,
            &self.local_built_indices,
            Some(&self.coverage_walks),
        )
        .await
    }

    /// Coverage of a new segment that could not be published on `read`, the
    /// version the transaction read. That cannot change during the commit,
    /// so it is computed once, by the preparation step or the first check.
    async fn unverified_at_read(
        &self,
        read: &Dataset,
        segment: &IndexMetadata,
    ) -> Result<RoaringBitmap> {
        let known = self
            .read_coverage
            .lock()
            .unwrap()
            .get(&segment.uuid)
            .filter(|(version, checked, _)| *version == read.version_id() && checked == segment)
            .map(|(_, _, unverified)| unverified.clone());
        if let Some(unverified) = known {
            return Ok(unverified);
        }
        // Without the walks: they continue from a newer version than `read`.
        let unverified = unverified_coverage_at_commit(
            read,
            segment,
            Some(read),
            None,
            &self.local_built_indices,
            None,
        )
        .await?;
        self.remember_read_coverage(read, segment, &unverified);
        Ok(unverified)
    }

    fn remember_read_coverage(
        &self,
        read: &Dataset,
        segment: &IndexMetadata,
        unverified: &RoaringBitmap,
    ) {
        self.read_coverage.lock().unwrap().insert(
            segment.uuid,
            (read.version_id(), segment.clone(), unverified.clone()),
        );
    }
}

#[async_trait]
impl CommitIndexHook for LanceCommitHook {
    fn usability_predicate(&self) -> fn(&IndexMetadata) -> bool {
        index_is_usable
    }

    fn needs_legacy_details(&self, table: &Table, index: &IndexMetadata) -> bool {
        needs_vector_details_inference(index, table.schema())
    }

    fn legacy_details_cache_namespace(&self) -> Option<&'static str> {
        Some("lance.vector-details")
    }

    async fn infer_legacy_details(&self, table: &Table, indices: &mut [IndexMetadata]) {
        infer_missing_vector_details(&self.dataset(table), indices).await;
    }

    async fn recover_coverage(
        &self,
        table: &Table,
        index: &IndexMetadata,
    ) -> Result<RoaringBitmap> {
        // Additional dependencies and carried columns do not change the one
        // query input used to recover the bitmap.
        let inputs = input_field_ids(index)?;
        let field = match inputs.as_ref() {
            [id] => table.schema().field_by_id(*id),
            _ => None,
        }
        .ok_or_else(|| {
            Error::internal(format!(
                "Cannot recover coverage of index {} with keyed fields {:?}",
                index.uuid, index.fields,
            ))
        })?;
        let dataset = self.dataset(table);
        dataset
            .without_foreground_cache_admission(Box::pin(async {
                let index = dataset
                    .open_generic_index(&field.name, &index.uuid, &NoOpMetricsCollector)
                    .await?;
                index.calculate_included_frags().await
            }))
            .await
    }

    async fn prepare_new_segments(&self, read: &Table, transaction: &Transaction) {
        let Operation::CreateIndex { new_indices, .. } = &transaction.operation else {
            return;
        };
        // Check the segments at the read version as an attempt would, so that
        // the attempts only walk the versions committed after it. Reading the
        // latest version here would be an ordinary read, which caches what
        // the commit's own catch-up keeps out of the transaction cache.
        let read = self.dataset(read);
        read.without_foreground_cache_admission(Box::pin(async {
            // A segment built at the read version has no history to walk yet.
            for segment in new_indices.iter().filter(|segment| {
                !lance_table::system_index::is_system_index(segment)
                    && segment.dataset_version < read.version_id()
            }) {
                match self.unverified_coverage(&read, segment, None).await {
                    Ok(unverified) => self.remember_read_coverage(&read, segment, &unverified),
                    // An attempt checks the segment again and reports the error
                    // in its usual order.
                    Err(error) => log::debug!(
                        "Preparing the coverage check of index segment {} failed: {error}",
                        segment.uuid
                    ),
                }
            }
        }))
        .await;
    }

    async fn validate_new_segments(
        &self,
        table: &Table,
        operation: &Operation,
        candidate: &Manifest,
        indices: &[IndexMetadata],
    ) -> Result<()> {
        let dataset = self.dataset(table);
        dataset
            .without_foreground_cache_admission(Box::pin(async {
                if let Operation::CreateIndex { new_indices, .. } = operation {
                    let registered = if has_frag_reuse_with_stable_row_ids(candidate, indices)
                        && new_indices
                            .iter()
                            .any(|index| !lance_table::system_index::is_system_index(index))
                    {
                        Some(table.load_index_metadata().await?)
                    } else {
                        None
                    };
                    let published_v0 = indices.iter().find(|index| {
                        index.name == FRAG_REUSE_INDEX_NAME && index.index_version == 0
                    });
                    let rebased_from = self.transaction_read_version.filter(|version| {
                        !is_detached_version(candidate.version) && *version < table.version_id()
                    });
                    for index in indices.iter().filter(|index| {
                        !lance_table::system_index::is_system_index(index)
                            && new_indices.iter().any(|new| new.uuid == index.uuid)
                    }) {
                        if let Some(registered) = &registered
                            && let Err(error) = validate_srid_fri_staged_coverage(
                                &dataset,
                                index,
                                registered,
                                published_v0,
                                &self.local_built_indices,
                                StagedCoverageMode::Commit,
                            )
                            .await
                        {
                            // Concurrent rewrites can retire coverage that was valid
                            // at the writer's snapshot. Only retry segments that
                            // passed both coverage checks at that snapshot.
                            if matches!(error, Error::InvalidInput { .. })
                                && let Some(read_dataset) = self
                                    .read_dataset
                                    .as_deref()
                                    .filter(|read| rebased_from == Some(read.version_id()))
                            {
                                let read_registered = read_dataset
                                    .table_view()
                                    .to_table()
                                    .load_index_metadata()
                                    .await?;
                                let read_published_v0 = read_registered.iter().find(|index| {
                                    index.name == FRAG_REUSE_INDEX_NAME && index.index_version == 0
                                });
                                validate_srid_fri_staged_coverage(
                                    read_dataset,
                                    index,
                                    &read_registered,
                                    read_published_v0,
                                    &self.local_built_indices,
                                    StagedCoverageMode::Commit,
                                )
                                .await?;
                                if self
                                    .unverified_at_read(read_dataset, index)
                                    .await?
                                    .is_empty()
                                {
                                    return Err(Error::retryable_commit_conflict_source(
                                        table.version_id(),
                                        format!(
                                            "This CreateIndex transaction was preempted by concurrent changes to index coverage after version {}. Please retry.",
                                            read_dataset.version_id()
                                        )
                                        .into(),
                                    ));
                                }
                            }
                            return Err(error);
                        }
                        let unverified = self
                            .unverified_coverage(&dataset, index, rebased_from)
                            .await?;
                        if !unverified.is_empty() {
                            let message = format!(
                                "CreateIndex: cannot publish unverified coverage {:?} for segment {}. Rebuild it from the current dataset",
                                unverified, index.uuid
                            );
                            // A segment valid at the writer's read snapshot can lose
                            // its coverage proof when rebased over concurrent changes.
                            // That is a commit conflict, rather than invalid input.
                            if let Some(read_dataset) = self
                                .read_dataset
                                .as_deref()
                                .filter(|read| rebased_from == Some(read.version_id()))
                                && self
                                    .unverified_at_read(read_dataset, index)
                                    .await?
                                    .is_empty()
                            {
                                return Err(Error::retryable_commit_conflict_source(
                                    table.version_id(),
                                    message.into(),
                                ));
                            }
                            return Err(Error::invalid_input(message));
                        }
                    }
                }
                validate_committed_vector_segments(
                    &dataset,
                    operation,
                    candidate,
                    indices,
                    self.prevalidated_vector_contracts.as_ref(),
                )
                .await
            }))
            .await
    }

    async fn supports_batch_remapping(
        &self,
        table: &Table,
        index: &IndexMetadata,
    ) -> Result<Option<bool>> {
        let dataset = self.dataset(table);
        dataset
            .without_foreground_cache_admission(Box::pin(async {
                segment_supports_batch_remapping(&dataset, index).await
            }))
            .await
    }

    fn validate_stable_row_id_indices(
        &self,
        manifest: &Manifest,
        indices: &[IndexMetadata],
    ) -> Result<()> {
        validate_stable_row_id_user_indices(manifest, indices)
    }

    async fn superseded_segments(&self, table: &Table) -> Result<Vec<IndexMetadata>> {
        let dataset = self.dataset(table);
        dataset
            .without_foreground_cache_admission(Box::pin(async {
                derive_superseded_segments(&dataset).await
            }))
            .await
    }
}

#[async_trait]
impl CommitLifecycleHook for LanceCommitHook {
    fn initial_history_lock(&self) -> Option<&InitialHistoryLock> {
        self.initial_history_lock.as_ref()
    }

    async fn copy_managed_blobs(
        &self,
        source: Table,
        destination_store: &Storage,
        destination_base: &Path,
        destination_uri: &str,
        manifest: &mut Manifest,
    ) -> Result<()> {
        let source = Arc::new(Dataset::from_table(source, self.session.clone()));
        crate::dataset::blob::clone::copy_blob_columns(
            source,
            Arc::new(destination_store.clone()),
            destination_base.clone(),
            destination_uri,
            manifest,
            self.initial_history_lock.as_ref(),
        )
        .await
    }

    async fn after_commit(&self, table: &Table, manifest: &Manifest) {
        let dataset = self.dataset(table);
        let table_uri = dataset.uri().to_string();
        {
            let mut in_flight = CLEANUP_IN_FLIGHT.lock().unwrap();
            if !in_flight.insert(table_uri.clone()) {
                log::debug!(
                    "Skipping auto cleanup after commit: a cleanup is already in flight \
                     for table {}",
                    table_uri
                );
                return;
            }
        }
        let _guard = CleanupInFlightGuard(table_uri.clone());
        {
            let timed_out_at = CLEANUP_TIMED_OUT_AT.lock().unwrap();
            if let Some(&last_timeout) = timed_out_at.get(&table_uri) {
                let since = last_timeout.elapsed();
                if since < AUTO_CLEANUP_TIMEOUT_COOLDOWN {
                    log::debug!(
                        "Skipping auto cleanup after commit: table {} last missed its listing \
                         budget {:?} ago, within the {:?} cooldown",
                        table_uri,
                        since,
                        AUTO_CLEANUP_TIMEOUT_COOLDOWN
                    );
                    return;
                }
            }
        }
        // Both steps here are read-only (`auto_cleanup_prepare` can itself
        // list manifests, e.g. to resolve `retain_versions`, and `explain`
        // does the same listing `execute` does but never deletes anything),
        // so it is safe to bound and cancel them together: dropping this on
        // timeout below only discards a read-only answer. This listing --
        // not any delete -- is what the reported hang (even with nothing to
        // remove) was spent on, so bounding it here already fixes that case,
        // before anything destructive is ever considered.
        dataset
            .without_foreground_cache_admission(Box::pin(async {
                let prepare_and_explain = async {
                    let Some(operation) = auto_cleanup_prepare(&dataset, manifest).await? else {
                        return Result::Ok(None);
                    };
                    let explanation = operation.explain().await?;
                    Ok(Some((operation, explanation)))
                };
                let (operation, explanation) =
                    match tokio::time::timeout(AUTO_CLEANUP_INLINE_BUDGET, prepare_and_explain)
                        .await
                    {
                        Ok(Ok(Some((operation, explanation)))) => {
                            CLEANUP_TIMED_OUT_AT.lock().unwrap().remove(&table_uri);
                            (operation, explanation)
                        }
                        Ok(Ok(None)) => {
                            CLEANUP_TIMED_OUT_AT.lock().unwrap().remove(&table_uri);
                            return;
                        }
                        Ok(Err(e)) => {
                            log::warn!(
                                "Auto cleanup failed to prepare after a successful commit: {}",
                                e
                            );
                            return;
                        }
                        Err(_) => {
                            CLEANUP_TIMED_OUT_AT
                                .lock()
                                .unwrap()
                                .insert(table_uri.clone(), Instant::now());
                            log::warn!(
                                "Auto cleanup did not finish listing within {:?} of a successful commit; \
                     skipping cleanup for this commit instead of blocking the write on it, and \
                     sitting out the next {:?} for this table",
                                AUTO_CLEANUP_INLINE_BUDGET,
                                AUTO_CLEANUP_TIMEOUT_COOLDOWN
                            );
                            return;
                        }
                    };
                if explanation.candidate_files.is_empty() && !explanation.candidate_files_truncated
                {
                    return;
                }
                // Something is eligible for removal: run the real, destructive pass
                // (which re-lists and re-evaluates against the dataset's current
                // state) to completion unconditionally, however long it takes. A
                // delete request already submitted to the object store backend
                // cannot be reliably cancelled client-side, so cutting it off
                // partway through risks deleting a file after a later operation
                // (e.g. a `restore`) has republished a reference to it, underneath
                // a write that already returned successfully.
                //
                // Bound the cleanup future's type depth in commit callers.
                match operation.execute().boxed().await {
                    Ok(stats) => log::info!("Auto cleanup triggered: {:?}", stats),
                    Err(e) => log::warn!("Auto cleanup failed after a successful commit: {}", e),
                }
            }))
            .await;
    }

    fn timestamp_nanos(&self) -> u128 {
        timestamp_to_nanos(None)
    }

    #[cfg(test)]
    fn inline_transaction_limit(&self) -> usize {
        super::MAX_INLINE_TRANSACTION_BYTES
    }
}
