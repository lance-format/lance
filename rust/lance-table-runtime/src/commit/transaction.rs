// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use chrono::DateTime;
use lance_core::utils::backoff::SlotBackoff;
use lance_core::{Error, Result};
use lance_io::object_store::ObjectStore;
use lance_select::RowAddrTreeMap;
use lance_table::feature_flags::{CoveringContract, ensure_can_write_manifest};
use lance_table::format::{
    IndexMetadata, Manifest, ManifestBuildConfig, is_detached_version, operation_may_change_schema,
    pb,
};
use lance_table::io::commit::{
    CommitConfig, CommitError, CommitHandler, ManifestLocation, ManifestNamingScheme,
};
use lance_table::io::manifest::{read_manifest, read_manifest_indexes};
use lance_table::transaction::action::ApplyError;
use lance_table::transaction::{
    FragReuseUpdate, Operation, PreparedIndices, Transaction, canonicalize_non_reusable_field_ids,
    has_writer_placed_lineage, validate_non_reusable_field_id_transition, validate_operation,
};
use prost::Message;
use uuid::Uuid;

use crate::Table;
use crate::caches::IndexMetadataKey;
use crate::frag_reuse::history::{ReadSnapshot, validate_frag_reuse_history};
use crate::rowids::load_spilled_row_lineage;

use super::conflict_resolver::{self, AppendIdempotencyKey, TransactionRebase};
use super::index::{index_usability, load_attempt_indices, validate_new_segments};
use super::migration::{check_fragment_ids, fix_schema, migrate_indices, migrate_manifest};
use super::publish::{
    CommitOutcome, cleanup_transaction_file, verify_commit_outcome, write_manifest_file,
    write_transaction_file,
};
use super::retry::{default_commit_retry_timeout, maybe_timeout, timeout_error};
use super::transactions::{
    NewTransaction, TransactionReadSource, load_and_sort_new_transactions_with_location,
};
use super::{CommitHooks, CommitIndexHook, CommitLifecycleHook};

/// The build config for one commit attempt against `dataset`'s current manifest.
///
/// Resolves the commit timestamp and loads
/// spilled row lineage when the operation needs existing lineage sequences.
pub(super) async fn build_config_for_attempt(
    dataset: &Table,
    transaction: &Transaction,
    build_config: &ManifestBuildConfig,
    hooks: CommitHooks<'_>,
) -> Result<ManifestBuildConfig> {
    let mut config = build_config
        .clone()
        .with_timestamp_nanos(hooks.timestamp_nanos());
    let reads_existing_lineage = match &transaction.operation {
        // An update resolves its new fragments' created-at versions from the
        // existing fragments unless their writer placed them, and refreshes
        // the existing last-updated-at versions of the offsets it rewrote in
        // place (`updated_fragment_offsets`).
        Operation::Update {
            new_fragments,
            updated_fragment_offsets,
            ..
        } => {
            !new_fragments.iter().all(has_writer_placed_lineage)
                || updated_fragment_offsets
                    .as_ref()
                    .is_some_and(|offsets| !offsets.0.is_empty())
        }
        Operation::DataOverlay { .. } => true,
        _ => false,
    };
    if reads_existing_lineage {
        let lineage = load_spilled_row_lineage(dataset, dataset.manifest.fragments.iter()).await?;
        config = config.with_spilled_row_lineage(lineage);
    }
    Ok(config)
}

/// Decides how the commit reports `error`, the [`ApplyError::Rejected`] raised
/// when `staged`'s step `step` was applied to the latest version, `latest`.
/// `commits` are the transactions committed since `staged` read, in version
/// order.
///
/// An action set the latest version rejects after its own read version
/// accepted it failed because of what committed in between: a fragment or
/// field it names is gone, a name it adds is now taken, or the schema it
/// publishes no longer holds. That is a conflict to retry, not invalid input.
/// A set its read version rejects too was malformed to begin with, and keeps
/// its error. Any other failure of the replay, preparing or applying it, is
/// reported as itself: the set was never judged at its read version, so
/// neither verdict holds.
#[allow(clippy::too_many_arguments)]
async fn classify_failed_apply(
    error: Error,
    step: Option<usize>,
    commits: &[(u64, Arc<Transaction>)],
    read: &Table,
    staged: &Transaction,
    build_config: &ManifestBuildConfig,
    transaction_file: &str,
    read_version_state: Option<lance_table::transaction::ReadVersionState<'_>>,
    latest: u64,
    index_hook: Option<&dyn CommitIndexHook>,
) -> Error {
    let prepared = match prepare_attempt(
        read,
        staged,
        build_config,
        FragReuseUpdate::None,
        index_hook,
    )
    .await
    {
        Ok(prepared) => prepared,
        Err(prepare_error) => return prepare_error,
    };
    let replayed = match staged.build_manifest_prepared_or_apply_error(
        Some(read.manifest.as_ref()),
        prepared,
        transaction_file,
        build_config,
        read_version_state,
    ) {
        Ok(replayed) => replayed,
        Err(replay_error) => return replay_error,
    };
    match replayed {
        Ok(_) => {}
        Err(ApplyError::Rejected { .. }) => return error,
        Err(replay_error) => return replay_error.into(),
    }
    let Operation::CompositeOperation(operation) = &staged.operation else {
        return error;
    };
    let reason = match &error {
        Error::InvalidInput { source, .. } => source.to_string(),
        Error::Schema { message, .. } => message.clone(),
        other => other.to_string(),
    };
    let commits: Vec<(u64, &Transaction)> = commits
        .iter()
        .map(|(version, transaction)| (*version, transaction.as_ref()))
        .collect();
    Error::retryable_commit_conflict_source(
        latest,
        conflict_resolver::message::replay_conflict_message(step, operation, &commits, &reason)
            .into(),
    )
}

/// Load the manifest `transactions`, committed on top of `since` in version
/// order, left as the latest, and record the window from `since` to it in
/// `rebase`, when `rebase` is checked by footprint. Only the manifests either
/// side of the commits are needed, never one per version.
pub(super) async fn load_window(
    rebase: &mut TransactionRebase<'_>,
    dataset: &Table,
    since: Arc<Manifest>,
    transactions: &[NewTransaction],
) -> Result<()> {
    if !rebase.checks_by_footprint() {
        return Ok(());
    }
    let Some((_, _, last_location)) = transactions.last() else {
        return Ok(());
    };
    let latest = Table::get_manifest(
        dataset.state.object_store.as_ref(),
        last_location,
        &dataset.state.uri,
        dataset.state.session.as_ref(),
    )
    .await?;
    rebase.record_window(since, latest);
    Ok(())
}

/// What an action-based transaction's attempt supplies for the fragment reuse
/// history: the history itself when it lives in an external file, which
/// applying the actions cannot read, and this build's notion of a usable
/// segment, which a trim judges coverage by. `None` for any other operation.
async fn composite_frag_reuse_update(
    dataset: &Table,
    transaction: &Transaction,
    index_hook: Option<&dyn CommitIndexHook>,
) -> Result<Option<FragReuseUpdate>> {
    if !matches!(transaction.operation, Operation::CompositeOperation(_)) {
        return Ok(None);
    }
    let history = crate::frag_reuse::preload_external_frag_reuse_history(dataset).await?;
    Ok(Some(FragReuseUpdate::Actions(Arc::new(
        lance_table::system_index::frag_reuse::FragReuseActionInputs {
            history,
            index_is_usable: index_usability(index_hook),
        },
    ))))
}

/// The IO a freshly built manifest still needs: an action-based history that
/// outgrew the inline limit moves to an external file. Keeping this behind one
/// await point keeps the commit loop's future under the `large_futures` limit.
pub(super) async fn finish_built_manifest(
    dataset: &Table,
    transaction: &Transaction,
    indices: &mut [IndexMetadata],
) -> Result<()> {
    if matches!(transaction.operation, Operation::CompositeOperation(_)) {
        crate::frag_reuse::spill_frag_reuse_history(dataset, indices).await?;
    }
    Ok(())
}

/// Step one of a commit attempt (`Transaction::prepare_indices`): the index
/// list as read from the manifest current at this attempt, and the prepared
/// list an in-place column rewrite has already withdrawn or pruned. For such
/// a rewrite on a table with a tagged fragment reuse history the entry's
/// history is decoded here, once per attempt, so the preparation can walk
/// the lineage without guessing; other operations never interpret the
/// entry: an append, or a merge that only adds columns, must carry a
/// history a newer writer recorded through untouched. `frag_reuse` is what
/// the rebase settled about the entry for this attempt; for an action-based
/// transaction, which settles nothing beforehand, it is derived here. Nothing
/// flows back into `transaction`.
pub(super) async fn prepare_attempt(
    dataset: &Table,
    transaction: &Transaction,
    build_config: &lance_table::format::ManifestBuildConfig,
    frag_reuse: FragReuseUpdate,
    index_hook: Option<&dyn CommitIndexHook>,
) -> Result<PreparedIndices> {
    let frag_reuse = match frag_reuse {
        FragReuseUpdate::None => composite_frag_reuse_update(dataset, transaction, index_hook)
            .await?
            .unwrap_or_default(),
        settled => settled,
    };
    let indices = load_attempt_indices(dataset, &transaction.operation, index_hook).await?;
    // Same rewrite set the preparation withdraws from; nothing else interprets the entry.
    let rewrites_in_place = !Transaction::rewritten_physical_columns(
        &transaction.operation,
        &dataset.manifest.schema,
        &dataset.manifest.fragments,
    )
    .is_empty();
    // A deferred rewrite withdrawing an undeferrable segment's coverage walks
    // the history too, to find the retired sources that reach the rewritten
    // fragments.
    let withdraws_undeferrable = matches!(
        &frag_reuse,
        FragReuseUpdate::Rewrite(assembly) if !assembly.undeferrable_segments.is_empty()
    );
    let ledger = if rewrites_in_place || withdraws_undeferrable {
        match indices
            .iter()
            .find(|index| lance_table::system_index::frag_reuse::metadata::is_tagged(index))
        {
            Some(entry) => Some(Arc::new(
                crate::frag_reuse::decode_frag_reuse_ledger(dataset, entry).await?,
            )),
            None => None,
        }
    } else {
        None
    };
    transaction.prepare_indices(
        Some(dataset.manifest.as_ref()),
        indices.as_ref().clone(),
        build_config,
        ledger,
        frag_reuse,
    )
}

/// verified-own-commit paths of [`commit_transaction`]: populate the session
/// caches and run the auto-cleanup hook.
async fn record_successful_commit(
    dataset: &Table,
    transaction: &Transaction,
    manifest: &Manifest,
    location: &ManifestLocation,
    indices: Vec<IndexMetadata>,
    skip_auto_cleanup: bool,
    lifecycle_hook: Option<&dyn CommitLifecycleHook>,
) -> Result<()> {
    dataset.view().ensure_branch_exists().await?;
    let tx_key = crate::caches::TransactionKey {
        version: manifest.version,
    };
    dataset
        .state
        .metadata_cache
        .insert_with_key(&tx_key, Arc::new(transaction.clone()))
        .await;

    let manifest_key = crate::caches::ManifestKey {
        version: location.version,
        e_tag: location.e_tag.as_deref(),
    };
    dataset
        .state
        .metadata_cache
        .insert_with_key(&manifest_key, Arc::new(manifest.clone()))
        .await;
    // Leave unreadable timestamps to the manifest reader. The decoder must be
    // able to narrow the stored u64 and reconstruct the timestamp.
    if !indices.is_empty()
        && indices.iter().all(|index| {
            index.created_at.is_none_or(|created_at| {
                let millis = created_at.timestamp_millis();
                millis >= 0 && DateTime::from_timestamp_millis(millis).is_some()
            })
        })
    {
        let key = IndexMetadataKey {
            version: manifest.version,
            store_identity: &dataset.state.object_store.store_prefix,
            e_tag: location.e_tag.as_deref(),
        };
        let contract = CoveringContract::of(manifest);
        let indices = indices
            .into_iter()
            .map(|index| index.into_stored_shape(contract))
            .collect::<Vec<_>>();
        dataset
            .index_cache()
            .insert_with_key(&key, Arc::new(indices))
            .await;
    }

    if !skip_auto_cleanup && let Some(hook) = lifecycle_hook {
        hook.after_commit(dataset, manifest).await;
    }
    dataset.view().ensure_branch_exists().await
}

/// Best-effort removal of `_indices/{uuid}` directories a commit call minted
/// before its manifest write was confirmed not to have landed.
///
/// Only call this when every manifest write was confirmed lost and the caller
/// owns the directories. A retry mints new UUIDs (see [`ReclaimOnLoss`]).
///
/// The latest manifest is re-read first as defense in depth. The candidates
/// are UUIDs generated by this call, so no other writer should reference
/// them, but a mistake in collecting candidates or in opting a caller in
/// must not remove a live index.
/// If that read fails, nothing is removed: leaving an orphaned directory for
/// GC is always safer than deleting a referenced one.
async fn cleanup_minted_index_dirs(
    dataset: &Table,
    object_store: &ObjectStore,
    candidates: &HashSet<Uuid>,
) {
    if candidates.is_empty() {
        return;
    }
    let location = match dataset
        .state
        .commit_handler
        .resolve_latest_location(&dataset.state.base, &dataset.state.object_store)
        .await
    {
        Ok(location) => location,
        Err(error) => {
            log::warn!(
                "Failed to resolve the latest version while reclaiming index directories from a \
                 failed commit; leaving them for GC: {error}"
            );
            return;
        }
    };
    // Read without touching the dataset caches: loading a manifest through
    // `Table` also decodes its inline transaction into the session cache,
    // which would replace the caller's in-memory transaction for that version.
    let manifest =
        match read_manifest(&dataset.state.object_store, &location.path, location.size).await {
            Ok(manifest) => manifest,
            Err(error) => {
                log::warn!(
                    "Failed to read the latest manifest while reclaiming index directories from a \
                 failed commit; leaving them for GC: {error}"
                );
                return;
            }
        };
    let referenced =
        match read_manifest_indexes(&dataset.state.object_store, &location, &manifest).await {
            Ok(indices) => indices
                .into_iter()
                .map(|index| index.uuid)
                .collect::<HashSet<_>>(),
            Err(error) => {
                log::warn!(
                    "Failed to read the index list of the latest manifest while reclaiming index \
                 directories from a failed commit; leaving them for GC: {error}"
                );
                return;
            }
        };
    for uuid in candidates.difference(&referenced) {
        let path = dataset.indices_dir().join(uuid.to_string());
        // A missing directory is the normal case: a fragment reuse entry, for
        // instance, is inline and never writes a directory.
        if let Err(error) = object_store.remove_dir_all(path.clone()).await
            && !error.is_not_found()
        {
            log::warn!(
                "Failed to reclaim index directory '{}' from a failed commit; leaving it for \
                 GC: {}",
                path,
                error
            );
        }
    }
}

/// Whether a failed commit may reclaim the index directories its transaction
/// minted before the commit was attempted.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum ReclaimOnLoss {
    /// Leave every minted directory for dataset GC.
    ///
    /// This is the only safe choice for a caller that may retry the same
    /// transaction, because its index UUIDs keep pointing at those
    /// directories across attempts.
    #[default]
    None,
    /// Remove the minted `_indices/{uuid}` directories once the commit is
    /// verified not to have landed. Only for callers that minted them inside
    /// the call and rebuild them (with fresh UUIDs) on a retry.
    MintedIndexDirs,
}

/// State a single [`commit_transaction`] call keeps to decide, on failure,
/// whether the index directories it minted can be reclaimed.
#[derive(Debug, Default)]
struct MintedIndexDirs {
    /// Directories minted by this call, from the input transaction and every
    /// rebased transaction.
    uuids: HashSet<Uuid>,
    /// Whether any attempted manifest write could have landed.
    has_unverified_write: bool,
}

/// The index UUIDs whose directories `operation` minted for its caller. Only
/// ids that differ from an existing index are included: a remap can decide to
/// keep the original instead of writing a new directory.
fn minted_index_uuids(operation: &Operation) -> Vec<Uuid> {
    match operation {
        Operation::Rewrite {
            rewritten_indices,
            frag_reuse_index,
            ..
        } => rewritten_indices
            .iter()
            .filter(|index| index.new_id != index.old_id)
            .map(|index| index.new_id)
            .chain(frag_reuse_index.iter().map(|index| index.uuid))
            .collect(),
        Operation::CreateIndex { new_indices, .. } => new_indices
            .iter()
            .filter(|index| index.base_id.is_none())
            .map(|index| index.uuid)
            .collect(),
        _ => Vec::new(),
    }
}

/// Options for [`commit_transaction`].
pub struct CommitTransactionOptions<'a> {
    pub build_config: &'a ManifestBuildConfig,
    pub commit_config: &'a CommitConfig,
    pub retry_timeout: Duration,
    pub manifest_naming_scheme: ManifestNamingScheme,
    pub affected_rows: Option<&'a RowAddrTreeMap>,
    inserted_row_count: Option<u64>,
    append_idempotency_key: Option<AppendIdempotencyKey<'a>>,
    pub expected_latest_version: Option<u64>,
    /// Whether this commit is a tagged fragment-reuse-index trim derived by the
    /// maintenance path against the current manifest entry (`FragReuseUpdate::Trim`).
    pub tagged_frag_reuse_trim: bool,
    reclaim_on_loss: ReclaimOnLoss,
}

impl<'a> CommitTransactionOptions<'a> {
    pub fn new(
        build_config: &'a ManifestBuildConfig,
        commit_config: &'a CommitConfig,
        manifest_naming_scheme: ManifestNamingScheme,
    ) -> Self {
        Self {
            build_config,
            commit_config,
            retry_timeout: default_commit_retry_timeout(),
            manifest_naming_scheme,
            affected_rows: None,
            inserted_row_count: None,
            append_idempotency_key: None,
            expected_latest_version: None,
            tagged_frag_reuse_trim: false,
            reclaim_on_loss: ReclaimOnLoss::None,
        }
    }

    pub fn with_retry_timeout(mut self, retry_timeout: Duration) -> Self {
        self.retry_timeout = retry_timeout;
        self
    }

    pub fn with_affected_rows(mut self, affected_rows: Option<&'a RowAddrTreeMap>) -> Self {
        self.affected_rows = affected_rows;
        self
    }

    pub(super) fn with_inserted_row_count(mut self, count: Option<u64>) -> Self {
        self.inserted_row_count = count;
        self
    }

    pub(crate) fn with_append_idempotency_key(
        mut self,
        key: Option<AppendIdempotencyKey<'a>>,
    ) -> Self {
        self.append_idempotency_key = key;
        self
    }

    pub fn with_expected_latest_version(mut self, version: u64) -> Self {
        self.expected_latest_version = Some(version);
        self
    }

    /// Set the ownership policy for index directories on a verified commit loss.
    pub fn with_reclaim_on_loss(mut self, reclaim_on_loss: ReclaimOnLoss) -> Self {
        self.reclaim_on_loss = reclaim_on_loss;
        self
    }

    pub fn with_tagged_frag_reuse_trim(mut self) -> Self {
        self.tagged_frag_reuse_trim = true;
        self
    }
}

/// The source of the retryable conflict a conditional commit reports when
/// another writer committed first: the latest version had moved past the
/// expected one, or the handler reported the target version taken. A write
/// that failed on its own reports its error as the source instead.
#[derive(Debug)]
pub struct ConcurrentVersion(String);

impl ConcurrentVersion {
    pub fn conflict(version: u64, message: String) -> Error {
        Error::retryable_commit_conflict_source(version, Box::new(Self(message)))
    }

    /// Whether `error` is a conditional commit's loss to another writer.
    pub fn caused(error: &Error) -> bool {
        matches!(
            error.find_root(),
            Error::RetryableCommitConflict { source, .. }
                if source.downcast_ref::<Self>().is_some()
        )
    }
}

impl std::fmt::Display for ConcurrentVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ConcurrentVersion {}

/// The attempts `commit_config` allows a commit that rebases.
pub fn commit_attempt_budget(commit_config: &CommitConfig) -> u32 {
    std::cmp::max(commit_config.num_retries, 1)
}

/// The read-version schema whose field identity every transaction in an
/// allocating clustering submission's window is judged against; see
/// `refuse_field_identity_change`. `None` when no such judgement applies.
fn clustering_identity_fence(
    read_version_dataset: &Table,
    build_config: &ManifestBuildConfig,
) -> Option<lance_core::datatypes::Schema> {
    (!read_version_dataset.manifest.uses_non_reusable_field_ids()
        && build_config.allocates_clustering_definitions(&read_version_dataset.manifest))
    .then(|| read_version_dataset.schema().clone())
}

/// What [`check_commit_window`] checked a transaction against.
struct CommitWindow<'a> {
    /// The latest table the checks covered.
    dataset: Table,
    /// The rebase to finish against `dataset`.
    rebase: TransactionRebase<'a>,
    other_transactions: Vec<NewTransaction>,
    latest_location: Option<ManifestLocation>,
}

/// Checks `transaction` against every version committed after `dataset` by
/// the ordinary conflict rules. Writes nothing.
#[allow(clippy::too_many_arguments)]
async fn check_commit_window<'a>(
    original_dataset: &Table,
    dataset: &Table,
    read_version_dataset: &Table,
    read_version: u64,
    transaction: Transaction,
    affected_rows: Option<&'a RowAddrTreeMap>,
    inserted_row_count: Option<u64>,
    append_idempotency_key: Option<AppendIdempotencyKey<'_>>,
    identity_fence: Option<&lance_core::datatypes::Schema>,
) -> Result<CommitWindow<'a>> {
    let checked_since = dataset.manifest.clone();
    let source = if append_idempotency_key.is_some() {
        TransactionReadSource::Storage
    } else {
        TransactionReadSource::SessionCache
    };
    let (dataset, other_transactions, latest_location) =
        load_and_sort_new_transactions_with_location(dataset, source).await?;

    ensure_can_write_manifest(&dataset.manifest)?;

    // See if we can retry the commit. Try to account for all
    // transactions that have been committed since the read_version.
    // Use small amount of backoff to handle transactions that all
    // started at exact same time better.

    let mut rebase = TransactionRebase::for_commit_attempt(
        original_dataset,
        transaction,
        affected_rows,
        (!other_transactions.is_empty()).then_some(read_version_dataset),
        inserted_row_count,
    )
    .await?
    .with_read_version_dataset(read_version_dataset);
    rebase.load_current_lineage(&dataset).await?;
    load_window(
        &mut rebase,
        &dataset,
        checked_since.clone(),
        &other_transactions,
    )
    .await?;
    let seen = other_transactions
        .iter()
        .map(|(version, _, _)| *version)
        .collect::<HashSet<_>>();
    let missing = (checked_since.version + 1..=dataset.manifest.version)
        .filter(|version| !seen.contains(version))
        .collect::<Vec<_>>();
    if let Some(key) = append_idempotency_key {
        if let Some(version) = key.committed_version(&other_transactions) {
            original_dataset.view().ensure_branch_exists().await?;
            return Err(Error::append_already_committed(version));
        }
        if !missing.is_empty() {
            return Err(Error::commit_conflict_source(
                dataset.manifest.version,
                format!(
                    "Cannot check append idempotency because the transaction history is \
                     missing at versions {missing:?}"
                )
                .into(),
            ));
        }
    }
    rebase.check_missing_versions(
        &missing,
        dataset.manifest.version,
        read_version_dataset.schema(),
        dataset.schema(),
    )?;
    // A retry's window starts after its previous attempt, so it would
    // miss the moves recorded there; not tracking only costs coverage.
    if checked_since.version == read_version && missing.is_empty() {
        rebase.track_moved_files();
    }
    // A cleaned-up version may have replaced a key field; an identity
    // window with a hole cannot be judged, so it is refused.
    if identity_fence.is_some() && !missing.is_empty() {
        return Err(Error::commit_conflict_source(
            dataset.manifest.version,
            format!(
                "versions {missing:?} between this submission's read version and the \
                 latest were cleaned up, so the field identity of its clustering keys \
                 cannot be checked; reload the table and rebuild the list"
            )
            .into(),
        ));
    }

    if let Some(read_schema) = identity_fence {
        for (other_version, other_transaction, _) in other_transactions.iter() {
            conflict_resolver::refuse_field_identity_change(
                read_schema,
                other_transaction,
                *other_version,
            )?;
        }
    }
    let committed: Vec<(u64, &Transaction)> = other_transactions
        .iter()
        .map(|(version, transaction, _)| (*version, transaction.as_ref()))
        .collect();
    rebase.check_txns(&committed)?;
    Ok(CommitWindow {
        dataset,
        rebase,
        other_transactions,
        latest_location,
    })
}

/// Checks `transaction`, read from `dataset`, against every version
/// committed since by the rules [`commit_transaction`] applies before it
/// rebases, and returns the latest table those checks covered. Writes
/// nothing.
pub async fn check_versions_since_read(
    dataset: &Table,
    transaction: &Transaction,
    build_config: &ManifestBuildConfig,
) -> Result<Table> {
    if dataset.manifest.version != transaction.read_version {
        return Err(Error::internal(format!(
            "the versions since read version {} must be checked from that version, not {}",
            transaction.read_version, dataset.manifest.version
        )));
    }
    let identity_fence = clustering_identity_fence(dataset, build_config);
    let window = check_commit_window(
        dataset,
        dataset,
        dataset,
        transaction.read_version,
        transaction.clone(),
        None,
        None,
        None,
        identity_fence.as_ref(),
    )
    .await?;
    Ok(window.dataset)
}

/// Attempt to commit a transaction, with retries and conflict resolution.
pub async fn commit_transaction(
    dataset: &Table,
    object_store: &ObjectStore,
    commit_handler: &dyn CommitHandler,
    transaction: &Transaction,
    options: CommitTransactionOptions<'_>,
    hooks: CommitHooks<'_>,
) -> Result<(Manifest, ManifestLocation)> {
    let reclaim = options.reclaim_on_loss;
    let mut minted = MintedIndexDirs {
        uuids: minted_index_uuids(&transaction.operation)
            .into_iter()
            .collect(),
        ..Default::default()
    };
    let result = Box::pin(commit_transaction_inner(
        dataset,
        object_store,
        commit_handler,
        transaction,
        options,
        hooks,
        &mut minted,
    ))
    .await;
    if result.is_err() && reclaim == ReclaimOnLoss::MintedIndexDirs && !minted.has_unverified_write
    {
        cleanup_minted_index_dirs(dataset, object_store, &minted.uuids).await;
    }
    result
}

async fn commit_transaction_inner(
    dataset: &Table,
    object_store: &ObjectStore,
    commit_handler: &dyn CommitHandler,
    transaction: &Transaction,
    options: CommitTransactionOptions<'_>,
    hooks: CommitHooks<'_>,
    minted: &mut MintedIndexDirs,
) -> Result<(Manifest, ManifestLocation)> {
    let CommitTransactionOptions {
        build_config,
        commit_config,
        retry_timeout,
        mut manifest_naming_scheme,
        affected_rows,
        inserted_row_count,
        append_idempotency_key,
        expected_latest_version,
        tagged_frag_reuse_trim,
        ..
    } = options;
    // The next attached version follows the one the transaction read. A
    // detached version has no place in the history to follow, so this is the
    // caller's mistake rather than an exhausted version space.
    if is_detached_version(transaction.read_version) {
        return Err(Error::invalid_input(format!(
            "cannot commit on top of detached version {}: detached versions are not part of \
             the dataset's history. Commit the change as detached to build on it, or restore \
             the detached version to make it the latest version first",
            transaction.read_version
        )));
    }
    if append_idempotency_key.is_some()
        && (expected_latest_version.is_some() || build_config.disable_transaction_file())
    {
        return Err(Error::invalid_input(
            "append idempotency requires conflict resolution and transaction files",
        ));
    }
    dataset.view().ensure_branch_exists().await?;
    // Note: object_store has been configured with WriteParams, but dataset.object_store.as_ref()
    // has not necessarily. So for anything involving writing, use `object_store`.
    let read_version = transaction.read_version;
    let mut target_version = read_version + 1;
    let original_dataset = dataset.clone();
    // Read-side locations are authoritative for publication only when both
    // bindings match; callers may override the write handler or store.
    let reuse_read_location = std::ptr::eq(commit_handler, dataset.state.commit_handler.as_ref())
        && std::ptr::eq(object_store, dataset.state.object_store.as_ref());
    let conditional_commit = expected_latest_version.is_some();
    if let Some(expected) = expected_latest_version
        && expected != read_version
    {
        return Err(Error::invalid_input(format!(
            "expected latest version {expected} does not match the transaction read version \
             {read_version}"
        )));
    }

    // read_version sometimes defaults to zero for overwrite.
    // If num_retries is zero, we are in "strict overwrite" mode.
    // Strict overwrites are not subject to any sort of automatic conflict resolution.
    let strict_overwrite = matches!(transaction.operation, Operation::Overwrite { .. })
        && commit_config.num_retries == 0;
    let mut dataset =
        if dataset.manifest.version != read_version && (read_version != 0 || strict_overwrite) {
            // If the dataset version is not the same as the read version, we need to
            // checkout the read version.
            dataset.checkout_version(read_version).await?
        } else {
            // If the dataset version is the same as the read version, we can use it directly.
            dataset.clone()
        };

    // The version this transaction read, captured before the retry loop moves
    // `dataset` forward. MemWAL index catch-up is derived from it: an index
    // covering every fragment live here holds every row compaction had copied
    // in by then. Fragment reuse history refusals are classified against it,
    // never against a rebased read version.
    //
    // The Arc is kept rather than cloned out: `load_all_indices` returns shared
    // cached data, so the common case is a cache hit rather than a read.
    let read_version_dataset = dataset.clone();
    let read_version_indices =
        load_attempt_indices(&read_version_dataset, &transaction.operation, hooks.index).await?;
    let read_version_state = Some(lance_table::transaction::ReadVersionState {
        manifest: read_version_dataset.manifest.as_ref(),
        indices: read_version_indices.as_slice(),
    });

    let submitted_transaction = transaction;
    let row_write = affected_rows.is_some()
        && matches!(
            &transaction.operation,
            Operation::Update { .. } | Operation::Delete { .. }
        );
    let mut transaction = transaction.clone();
    // What a rewrite on a tagged fragment reuse history assembled for the
    // attempt; handed to the manifest build, never written back into
    // `transaction`.
    let mut tagged_rewrite = None;

    let num_attempts = if conditional_commit {
        1
    } else {
        commit_attempt_budget(commit_config)
    };
    let mut backoff = SlotBackoff::default();
    // `retry_timeout` bounds the conflict-retry phase, which starts once the
    // first attempt has caught up with the versions committed since
    // `read_version`. A long-running writer (index build, compaction) on a
    // write-heavy table can be thousands of versions behind, and that initial
    // catch-up is work the commit must do however many retries it gets.
    let mut retry_start: Option<Instant> = None;

    // An allocating clustering submission from a reusable-id snapshot: judge
    // every transaction in its window for field-identity changes; see
    // `refuse_field_identity_change`. Decided from the version the transaction
    // read, not from the handle it was submitted through, which may already
    // be at a later, activated version.
    let identity_fence = clustering_identity_fence(&read_version_dataset, build_config);

    // What committed since the read version, kept across attempts so an
    // action set the latest version rejects can say what landed in between.
    let mut committed_since_read: Vec<(u64, Arc<Transaction>)> = Vec::new();

    while backoff.attempt() < num_attempts {
        let mut latest_location = None;
        // We are pessimistic here and assume there may be other transactions
        // we need to check for. We could be optimistic here and blindly
        // attempt to commit, giving faster performance for sequence writes and
        // slower performance for concurrent writes. But that makes the fast path
        // faster and the slow path slower, which makes performance less predictable
        // for users. So we always check for other transactions.
        if let Some(expected_version) = expected_latest_version {
            ensure_can_write_manifest(&dataset.manifest)?;
            let (latest_manifest, location) = dataset.latest_manifest().await?;
            latest_location = Some(location);
            if latest_manifest.version != expected_version {
                return Err(ConcurrentVersion::conflict(
                    expected_version,
                    format!(
                        "latest version advanced from the expected {expected_version} to {} \
                         before the conditional commit could be applied",
                        latest_manifest.version
                    ),
                ));
            }
        } else if !strict_overwrite {
            let checked_since = dataset.manifest.version;
            let CommitWindow {
                dataset: loaded_dataset,
                mut rebase,
                other_transactions,
                latest_location: location,
            } = check_commit_window(
                &original_dataset,
                &dataset,
                &read_version_dataset,
                read_version,
                transaction,
                affected_rows,
                inserted_row_count,
                append_idempotency_key,
                identity_fence.as_ref(),
            )
            .await?;
            dataset = loaded_dataset;
            latest_location = location;

            if matches!(
                submitted_transaction.operation,
                Operation::CompositeOperation(_)
            ) {
                committed_since_read.extend(
                    other_transactions
                        .iter()
                        .map(|(version, transaction, _)| (*version, transaction.clone())),
                );
            }

            if row_write && checked_since != read_version && !other_transactions.is_empty() {
                rebase.recheck_fragment_removals(submitted_transaction);
            }
            let (rebased, assembly) = rebase.finish_with_index_hook(&dataset, hooks.index).await?;
            transaction = rebased;
            // Restamping or trimming v0 fragment reuse history can spill details under a new UUID.
            minted
                .uuids
                .extend(minted_index_uuids(&transaction.operation));
            if let Some(assembly) = assembly.as_ref() {
                minted.uuids.insert(assembly.entry.uuid);
            }
            tagged_rewrite = assembly;
        } else {
            ensure_can_write_manifest(&dataset.manifest)?;
        }

        // Migration can rename manifests without advancing the version, leaving
        // idle writers' cached V1 locations stale. Reuse catch-up's authoritative
        // location when possible. Strict overwrites skip catch-up and must look
        // up the latest location, since their historical manifest may be pruned.
        // Keep an observed V2 scheme across retries: migration is one-way.
        if manifest_naming_scheme == ManifestNamingScheme::V1 {
            manifest_naming_scheme = match latest_location.filter(|_| reuse_read_location) {
                Some(location) => location.naming_scheme,
                None => {
                    commit_handler
                        .resolve_latest_location(&dataset.state.base, object_store)
                        .await?
                        .naming_scheme
                }
            };
        }
        let attempt_start = Instant::now();
        let retry_start = *retry_start.get_or_insert(attempt_start);

        // Merge preserves fields from the read version; Overwrite replaces all
        // fields. Allocate new IDs above the latest high-water mark.
        // Each attempt remaps its own copy of the
        // staged files, so a retry never mistakes a provisional ID for a field
        // introduced by a concurrent commit.
        // Keep the per-attempt copy out of the commit future's inline state.
        let mut attempt_transaction = Box::new(transaction.clone());
        canonicalize_non_reusable_field_ids(
            Some(&dataset.manifest),
            &mut attempt_transaction.operation,
            Some(read_version_dataset.schema()),
        )?;
        validate_operation(Some(&dataset.manifest), &attempt_transaction.operation)?;

        // Recomputed every attempt: the rebase above may have rewritten the
        // transaction.
        let pb_transaction = pb::Transaction::try_from(attempt_transaction.as_ref())?;
        let inline_transaction = hooks.inlines_transaction(
            pb_transaction.encoded_len(),
            build_config.disable_transaction_file(),
        )?;
        // Classified from the operation itself. Reading it back off the inline
        // copy would tie the verdict to the payload size instead.
        let may_change_schema = operation_may_change_schema(&pb_transaction);

        let current_transaction_file = if !build_config.disable_transaction_file() {
            // Concurrent executions can submit the very same Transaction. Each
            // keyed attempt must own its file so a loser cannot delete the
            // winner's transaction record during conflict cleanup.
            let attempt_id = append_idempotency_key.map(|_| uuid::Uuid::new_v4());
            write_transaction_file(
                object_store,
                &dataset.state.base,
                &pb_transaction,
                attempt_id,
            )
            .await?
        } else {
            String::new()
        };
        let transaction_file = current_transaction_file.as_str();

        target_version = dataset.manifest.version + 1;
        if is_detached_version(target_version) {
            return Err(Error::internal(
                "more than 2^63 versions have been created and so regular version numbers are appearing as 'detached' versions.",
            ));
        }
        // Build an up-to-date manifest from the transaction and current
        // manifest: prepare the index list against this attempt's manifest
        // first, then build from the prepared result.
        let attempt_build_config =
            build_config_for_attempt(&dataset, &attempt_transaction, build_config, hooks).await?;
        let (mut manifest, mut indices) = match attempt_transaction.operation {
            Operation::Restore { version } => {
                // A restore reinstates its snapshot's index list and entry
                // whole; nothing is prepared or withdrawn a second time.
                Transaction::restore_old_manifest(
                    object_store,
                    commit_handler,
                    &dataset.state.base,
                    version,
                    &attempt_build_config,
                    transaction_file,
                    &dataset.manifest,
                )
                .await?
            }
            _ => {
                let frag_reuse = match tagged_rewrite.take() {
                    Some(assembly) => FragReuseUpdate::Rewrite(assembly),
                    None if tagged_frag_reuse_trim => FragReuseUpdate::Trim,
                    None => FragReuseUpdate::None,
                };
                let prepared = prepare_attempt(
                    &dataset,
                    &attempt_transaction,
                    &attempt_build_config,
                    frag_reuse,
                    hooks.index,
                )
                .await?;
                let built = attempt_transaction.build_manifest_prepared_or_apply_error(
                    Some(dataset.manifest.as_ref()),
                    prepared,
                    transaction_file,
                    &attempt_build_config,
                    read_version_state,
                )?;
                // Only a rejection judges the set against the table, so only a
                // rejection can be an artifact of what committed since the
                // read. Unsupported and Internal say this build cannot apply
                // to the latest version at all, which a retry would meet again.
                // At the read version itself the replay would be this same
                // apply, so there is nothing to compare.
                //
                // Boxed whole, the failed build's error included, so nothing
                // it holds sits in the commit future across the await.
                let built = match built {
                    Err(ApplyError::Rejected { error, step })
                        if dataset.manifest.version != read_version_dataset.manifest.version =>
                    {
                        Err(Box::pin(classify_failed_apply(
                            error,
                            step,
                            &committed_since_read,
                            &read_version_dataset,
                            // The question is whether the set as written was
                            // valid where it was written, so the replay takes
                            // it as submitted, not as rebased for this attempt.
                            submitted_transaction,
                            // Derived from the latest version, but an action
                            // set's config carries nothing version-specific:
                            // only the timestamp, as no action set loads
                            // spilled row lineage.
                            &attempt_build_config,
                            transaction_file,
                            read_version_state,
                            dataset.manifest.version,
                            hooks.index,
                        ))
                        .await)
                    }
                    built => built.map_err(Error::from),
                };
                let (manifest, mut indices) = built?;
                finish_built_manifest(&dataset, &attempt_transaction, &mut indices).await?;
                (manifest, indices)
            }
        };

        // Boxed with its cleanup: an error held across the cleanup's await
        // would be stored in the commit future itself.
        Box::pin(async {
            let checked = validate_new_segments(
                hooks.index,
                &dataset,
                &attempt_transaction.operation,
                &manifest,
                &indices,
            )
            .await;
            if checked.is_err() {
                cleanup_transaction_file(
                    object_store,
                    &dataset.state.base,
                    &current_transaction_file,
                )
                .await;
            }
            checked
        })
        .await?;

        manifest.version = target_version;

        let previous_writer_version = &dataset.manifest.writer_version;
        // The versions of Lance prior to when we started writing the writer version
        // sometimes wrote incorrect `Fragment.physical_rows` values, so we should
        // make sure to recompute them.
        // See: https://github.com/lance-format/lance/issues/1531
        let recompute_stats = previous_writer_version.is_none();

        migrate_manifest(&dataset, &mut manifest, recompute_stats).await?;

        fix_schema(&mut manifest)?;
        validate_non_reusable_field_id_transition(
            &dataset.manifest,
            &manifest,
            &attempt_transaction.operation,
        )?;

        lance_table::format::storage_contract::check_manifest_storage_version_for_commit(
            &mut manifest,
        )?;
        check_fragment_ids(&manifest)?;

        // Runs after the coverage derivation and can replace a fragment bitmap
        // while keeping its UUID, so anything it narrowed loses its position.
        let recovered_coverage = migrate_indices(&dataset, &mut indices, hooks.index).await?;
        Transaction::withdraw_coverage_invalidated_after_build(
            &mut indices,
            &recovered_coverage,
            target_version,
        )?;

        // Before the write, so a refusal is final rather than a commit outcome
        // to verify. Every attempt checks against the manifest it replaces.
        if let Err(error) = validate_frag_reuse_history(
            &transaction.operation,
            &dataset,
            ReadSnapshot::Loaded {
                dataset: &read_version_dataset,
                indices: read_version_indices.as_slice(),
            },
            &manifest,
            &indices,
        )
        .await
        {
            cleanup_transaction_file(object_store, &dataset.state.base, &current_transaction_file)
                .await;
            return Err(error);
        }

        // Try to commit the manifest
        original_dataset.view().ensure_branch_exists().await?;
        let had_unverified_write = minted.has_unverified_write;
        minted.has_unverified_write = true;
        let result = write_manifest_file(
            object_store,
            commit_handler,
            &dataset.state.base,
            &mut manifest,
            if indices.is_empty() {
                None
            } else {
                Some(indices.clone())
            },
            &attempt_build_config,
            manifest_naming_scheme,
            inline_transaction.then(|| pb_transaction.into()),
            may_change_schema,
            hooks,
        )
        .await;
        // Deletion can race the manifest PUT. Never acknowledge an orphaned
        // commit, including when the handler reports an ambiguous result.
        original_dataset.view().ensure_branch_exists().await?;

        let keyed_append = append_idempotency_key.map(|key| (key, transaction_file));
        match result {
            Ok(manifest_location) => {
                record_successful_commit(
                    &dataset,
                    &attempt_transaction,
                    &manifest,
                    &manifest_location,
                    indices,
                    commit_config.skip_auto_cleanup,
                    hooks.lifecycle,
                )
                .await?;
                return Ok((manifest, manifest_location));
            }
            Err(CommitError::CommitConflict) => {
                // The store may have applied this attempt's write and still
                // reported a conflict (e.g. the response to a successful
                // conditional PUT was lost and an internal retry saw
                // "already exists"). Verify who owns the version before
                // treating the attempt as lost: deleting the artifacts of a
                // commit that actually landed corrupts the version.
                let duplicate_append = match verify_commit_outcome(
                    object_store,
                    commit_handler,
                    &dataset.state.base,
                    target_version,
                    &attempt_transaction,
                    keyed_append,
                )
                .await
                {
                    CommitOutcome::Ours {
                        manifest: committed_manifest,
                        location,
                    } => {
                        let committed_manifest = *committed_manifest;
                        record_successful_commit(
                            &dataset,
                            &attempt_transaction,
                            &committed_manifest,
                            &location,
                            indices,
                            commit_config.skip_auto_cleanup,
                            hooks.lifecycle,
                        )
                        .await?;
                        return Ok((committed_manifest, location));
                    }
                    // Confirmed loss: another writer owns the version (or,
                    // for handlers that detect conflicts before writing, the
                    // attempt never landed). Only a different key can be retried.
                    CommitOutcome::Foreign { duplicate_append } => {
                        minted.has_unverified_write = had_unverified_write;
                        duplicate_append
                    }
                    CommitOutcome::Absent => false,
                    CommitOutcome::Unknown => {
                        return Err(Error::commit_status_unknown_source(
                            target_version,
                            "commit reported a conflict but the manifest at the target \
                             version could not be read back for verification"
                                .to_string()
                                .into(),
                        ));
                    }
                };
                let next_attempt_i = backoff.attempt() + 1;

                if !duplicate_append && backoff.attempt() == 0 {
                    // We add 10% buffer here, to allow concurrent writes to complete.
                    // We pass the first attempt's time to the backoff so it's used
                    // as the unit for backoff time slots. The catch-up before the
                    // attempt is excluded: it is not the window in which concurrent
                    // writers collide with this one.
                    // See SlotBackoff implementation for more details on how this works.
                    backoff =
                        backoff.with_unit((attempt_start.elapsed().as_millis() * 11 / 10) as u32);
                }

                // The attempt lost, so no committed manifest references its file.
                cleanup_transaction_file(
                    object_store,
                    &dataset.state.base,
                    &current_transaction_file,
                )
                .await;
                if duplicate_append {
                    return Err(Error::append_already_committed(target_version));
                }
                if next_attempt_i < num_attempts {
                    if retry_start.elapsed() > retry_timeout {
                        return Err(timeout_error(retry_timeout, backoff.attempt() + 1));
                    }
                    let sleep_fut = tokio::time::sleep(backoff.next_backoff());
                    maybe_timeout(backoff.attempt(), retry_start, retry_timeout, sleep_fut).await?;
                    continue;
                } else {
                    break;
                }
            }
            Err(CommitError::OtherError(err)) => {
                match verify_commit_outcome(
                    object_store,
                    commit_handler,
                    &dataset.state.base,
                    target_version,
                    &attempt_transaction,
                    keyed_append,
                )
                .await
                {
                    CommitOutcome::Ours {
                        manifest: committed_manifest,
                        location,
                    } => {
                        let committed_manifest = *committed_manifest;
                        record_successful_commit(
                            &dataset,
                            &attempt_transaction,
                            &committed_manifest,
                            &location,
                            indices,
                            commit_config.skip_auto_cleanup,
                            hooks.lifecycle,
                        )
                        .await?;
                        if commit_handler.propagate_commit_error_after_success() {
                            return Err(err);
                        }
                        return Ok((committed_manifest, location));
                    }
                    outcome @ (CommitOutcome::Foreign { .. } | CommitOutcome::Absent) => {
                        if matches!(outcome, CommitOutcome::Foreign { .. }) {
                            minted.has_unverified_write = had_unverified_write;
                        }
                        let duplicate_append = matches!(
                            outcome,
                            CommitOutcome::Foreign {
                                duplicate_append: true
                            }
                        );
                        // The attempt certainly did not land; its
                        // transaction file is orphaned.
                        cleanup_transaction_file(
                            object_store,
                            &dataset.state.base,
                            &current_transaction_file,
                        )
                        .await;
                        if duplicate_append {
                            return Err(Error::append_already_committed(target_version));
                        }
                        if conditional_commit {
                            return Err(Error::retryable_commit_conflict_source(
                                target_version,
                                Box::new(err),
                            ));
                        }
                        return Err(err);
                    }
                    CommitOutcome::Unknown => {
                        return Err(Error::commit_status_unknown_source(
                            target_version,
                            Box::new(err),
                        ));
                    }
                }
            }
        }
    }

    let message = format!(
        "Failed to commit the transaction after {} retries.",
        commit_config.num_retries
    );
    // A conditional commit makes one attempt and reaches this point only
    // after the handler reported the target version taken.
    if conditional_commit {
        Err(ConcurrentVersion::conflict(target_version, message))
    } else {
        Err(Error::commit_conflict_source(
            target_version,
            message.into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_table::format::pb::fragment_reuse_index_details::Content;
    use lance_table::format::pb::{ExternalFile, FragmentReuseIndexDetails};
    use lance_table::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
    use lance_table::transaction::RewrittenIndex;
    use lance_table::transaction::action::{
        Action, CompositeOperation, FieldRef, Ref, TombstoneFieldData, UserStep,
    };
    use roaring::RoaringBitmap;
    fn test_index_metadata(uuid: Uuid, base_id: Option<u32>) -> IndexMetadata {
        IndexMetadata {
            uuid,
            fields: vec![0],
            covering_fields: vec![],
            name: "test_index".to_string(),
            dataset_version: 1,
            fragment_bitmap: Some(RoaringBitmap::new()),
            index_details: None,
            index_version: 0,
            created_at: None,
            base_id,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
        }
    }

    /// Only directories this transaction minted are candidates. A remap
    /// that keeps the original index and an index that replaces another one
    /// must not put either existing UUID in the set.
    #[test]
    fn test_minted_index_uuids_collects_only_new_ids() {
        let kept = Uuid::new_v4();
        let old = Uuid::new_v4();
        let remapped = Uuid::new_v4();
        let frag_reuse = Uuid::new_v4();
        let created = Uuid::new_v4();
        let replaced = Uuid::new_v4();
        let foreign = Uuid::new_v4();

        let operation = Operation::Rewrite {
            groups: vec![],
            rewritten_indices: vec![
                RewrittenIndex {
                    old_id: kept,
                    new_id: kept,
                    new_index_details: prost_types::Any::default(),
                    new_index_version: 0,
                    new_index_files: None,
                },
                RewrittenIndex {
                    old_id: old,
                    new_id: remapped,
                    new_index_details: prost_types::Any::default(),
                    new_index_version: 0,
                    new_index_files: None,
                },
            ],
            frag_reuse_index: Some(test_index_metadata(frag_reuse, None)),
        };
        assert_eq!(
            minted_index_uuids(&operation)
                .into_iter()
                .collect::<HashSet<_>>(),
            HashSet::from([remapped, frag_reuse])
        );

        let operation = Operation::CreateIndex {
            new_indices: vec![
                test_index_metadata(created, None),
                // Files of an imported index live in another base directory,
                // so this call did not mint one under `_indices`.
                test_index_metadata(foreign, Some(7)),
            ],
            removed_indices: vec![test_index_metadata(replaced, None)],
        };
        assert_eq!(minted_index_uuids(&operation), vec![created]);

        assert!(minted_index_uuids(&Operation::Append { fragments: vec![] }).is_empty());
    }

    /// When the replay at the read version cannot be prepared, the caller gets
    /// that failure rather than the apply error, which would claim the set was
    /// invalid when it was never evaluated. Here preparing fails reading the
    /// read version's external fragment reuse history, whose file is missing.
    #[tokio::test]
    async fn test_failed_apply_reports_a_replay_that_cannot_be_prepared() {
        let read = crate::test_util::test_commit_table(4, 2).await;
        let staged = Transaction::new_from_version(
            read.manifest.version,
            Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
                "step",
                vec![Action::TombstoneFieldData(TombstoneFieldData::new(
                    Ref::Committed(0),
                    vec![FieldRef::Committed(1)],
                ))],
            )])),
        );
        let build_config = build_config_for_attempt(
            &read,
            &staged,
            &ManifestBuildConfig::default(),
            CommitHooks::default(),
        )
        .await
        .unwrap();
        let indices = load_attempt_indices(&read, &staged.operation, None)
            .await
            .unwrap();
        let read_version_state = Some(lance_table::transaction::ReadVersionState {
            manifest: read.manifest.as_ref(),
            indices: indices.as_slice(),
        });
        let history = IndexMetadata {
            name: FRAG_REUSE_INDEX_NAME.to_string(),
            fields: vec![],
            fragment_bitmap: None,
            index_details: Some(Arc::new(prost_types::Any {
                type_url: "type.googleapis.com/lance.table.FragmentReuseIndexDetails".into(),
                value: FragmentReuseIndexDetails {
                    content: Some(Content::External(ExternalFile {
                        path: "missing.binpb".into(),
                        offset: 0,
                        size: 16,
                    })),
                }
                .encode_to_vec(),
            })),
            ..test_index_metadata(Uuid::new_v4(), None)
        };
        read.index_cache()
            .insert_with_key(&read.index_metadata_key(), Arc::new(vec![history]))
            .await;

        let classified = classify_failed_apply(
            Error::invalid_input("rejected at the latest version"),
            None,
            &[],
            &read,
            &staged,
            &build_config,
            "transaction_file",
            read_version_state,
            read.manifest.version + 1,
            None,
        )
        .await;

        assert!(
            matches!(&classified, Error::NotFound { uri, .. } if uri.ends_with("missing.binpb")),
            "{classified:?}"
        );
    }

    /// Only a rejection at the read version too keeps the latest version's
    /// rejection. Any other replay failure is reported as itself: here the
    /// read version cannot carry stable row ids, which is unsupported, not a
    /// sign the set was malformed.
    #[tokio::test]
    async fn test_failed_apply_reports_a_replay_that_fails_without_a_rejection() {
        let read = crate::test_util::test_commit_table(4, 2).await;
        let staged = Transaction::new_from_version(
            read.manifest.version,
            Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
                "step",
                vec![Action::TombstoneFieldData(TombstoneFieldData::new(
                    Ref::Committed(0),
                    vec![FieldRef::Committed(1)],
                ))],
            )])),
        );
        let build_config = ManifestBuildConfig::default().with_use_stable_row_ids(true);
        let indices = load_attempt_indices(&read, &staged.operation, None)
            .await
            .unwrap();
        let read_version_state = Some(lance_table::transaction::ReadVersionState {
            manifest: read.manifest.as_ref(),
            indices: indices.as_slice(),
        });

        let classified = classify_failed_apply(
            Error::invalid_input("rejected at the latest version"),
            None,
            &[],
            &read,
            &staged,
            &build_config,
            "transaction_file",
            read_version_state,
            read.manifest.version + 1,
            None,
        )
        .await;

        assert!(
            matches!(&classified, Error::NotSupported { .. })
                && classified.to_string().contains("stable row ids"),
            "{classified:?}"
        );
    }
}
