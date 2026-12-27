// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use chrono::DateTime;
use lance_core::utils::backoff::SlotBackoff;
use lance_core::{Error, Result};
use lance_io::storage::{Path, Storage, strong_etag};
use lance_select::RowAddrTreeMap;
use lance_table::feature_flags::{CoveringContract, ensure_can_write_manifest};
use lance_table::format::{
    IndexMetadata, Manifest, ManifestBuildConfig, is_detached_version, operation_may_change_schema,
    pb,
};
use lance_table::io::commit::{
    CommitConfig, CommitError, CommitHandler, ManifestLocation, ManifestNamingScheme,
    uses_version_hint,
};
use lance_table::transaction::action::{Action, ApplyError, Footprint, IndexOwners};
use lance_table::transaction::{
    FragReuseUpdate, Operation, PreparedIndices, Transaction, canonicalize_non_reusable_field_ids,
    seal_manifest_after_migration, validate_operation,
};
use prost::Message;
use tokio::time::Instant;
use uuid::Uuid;

use crate::Table;
use crate::caches::{IndexMetadataKey, ManifestTransactionKey};
use crate::frag_reuse::history::{ReadSnapshot, validate_frag_reuse_history};
use crate::manifest::etags_match;

use super::artifacts::BaseArtifactPath;
use super::conflict_resolver::{self, AppendIdempotencyKey, TransactionRebase};
use super::index::{
    finalize_index_coverage, index_usability, load_all_indices, load_attempt_indices,
    validate_new_segments,
};
use super::lineage::load_attempt_lineage;
use super::migration::migrate_manifest;
use super::publish::{
    CommitOutcome, cleanup_transaction_file, new_transaction_file_name, put_transaction_file,
    verify_commit_outcome, write_manifest_file_for_transaction_with_barrier,
};
use super::retry::{default_commit_retry_timeout, maybe_timeout, slot_backoff_unit, timeout_error};
use super::transactions::{
    TransactionReadSource, cache_catch_up_transaction,
    load_and_sort_new_transactions_with_location, prepare_managed_history,
    validate_manifest_location,
};
use super::{CommitHooks, CommitIndexHook, CommitLifecycleHook};

const MANIFEST_COMMIT_LOG_TARGET: &str = "lance::manifest_commit";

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
        .with_timestamp_nanos(hooks.timestamp_nanos())
        // The manifest this attempt builds on carries its complete logical
        // state: a commit only ever starts from an opened table, never from a
        // root-only lazy/projected snapshot. Applying a group action may then
        // trust that an empty group has no hidden data files (for example when
        // dropping a committed group placed on a false base).
        .with_column_groups_loaded(dataset.manifest.has_column_groups());
    if let Operation::DataReplacement { replacements, .. } = &transaction.operation {
        let context = dataset.read_context().without_metadata_cache();
        use futures::{StreamExt, TryStreamExt, stream};
        // Read each replacement independently of the old fragment's cached row count.
        // Preserve transaction order even when file opens finish out of order.
        let mut reads = Vec::with_capacity(replacements.len());
        for group in replacements {
            let context = &context;
            reads.push(async move {
                let mut file = lance_table::format::Fragment::new(group.0);
                file.files.push(group.1.clone());
                let reader = context
                    .open_reader(&file, &group.1, None, &Default::default(), None)
                    .await?
                    .ok_or_else(|| {
                        Error::invalid_input(format!(
                            "Replacement file {} has no matching fields",
                            group.1.path
                        ))
                    })?;
                Ok::<_, Error>(reader.footer_rows())
            });
        }
        let rows = stream::iter(reads)
            .buffered(dataset.state.storage.io_parallelism())
            .try_collect()
            .await?;
        config = config.with_replacement_rows(rows);
    }
    if let Some(lineage) = load_attempt_lineage(dataset, &transaction.operation).await? {
        config = config.with_spilled_row_lineage(lineage);
    }
    Ok(config)
}

/// Applies `submitted` to `read`, the version it read, for
/// [`classify_failed_apply`]. The outer error means the replay could not be
/// prepared or built.
async fn replay_at_read_version(
    read: &Table,
    submitted: &Transaction,
    build_config: &ManifestBuildConfig,
    transaction_file: &str,
    read_version_state: Option<lance_table::transaction::ReadVersionState<'_>>,
    hooks: CommitHooks<'_>,
) -> Result<std::result::Result<(), ApplyError>> {
    let build_config = build_config_for_attempt(read, submitted, build_config, hooks).await?;
    let prepared = prepare_attempt(
        read,
        submitted,
        &build_config,
        FragReuseUpdate::None,
        hooks.index,
    )
    .await?;
    let replayed = submitted.build_manifest_prepared_or_apply_error(
        Some(read.manifest.as_ref()),
        prepared,
        transaction_file,
        &build_config,
        read_version_state,
    )?;
    Ok(replayed.map(|_| ()))
}

/// Decides how to report `rejected`, the latest version's
/// [`ApplyError::Rejected`] in `step`, given `replay`, the result of
/// [`replay_at_read_version`]. `commits` landed since the read, in version
/// order.
///
/// If the read version accepts the set, what committed since broke it, so it
/// is a retryable conflict. If the read version rejects it too, the set was
/// malformed and keeps its error. Any other replay failure is reported as
/// itself, since the set was never judged at its read version.
fn classify_failed_apply(
    rejected: Error,
    step: Option<usize>,
    replay: Result<std::result::Result<(), ApplyError>>,
    submitted: &Transaction,
    commits: &[(u64, Arc<Transaction>)],
    latest: u64,
) -> Error {
    match replay {
        Ok(Ok(())) => {
            let Operation::CompositeOperation(submitted) = &submitted.operation else {
                return rejected;
            };
            let commits: Vec<(u64, &Transaction)> = commits
                .iter()
                .map(|(version, transaction)| (*version, transaction.as_ref()))
                .collect();
            Error::retryable_commit_conflict_source(
                latest,
                conflict_resolver::message::replay_conflict_message(
                    step, submitted, &commits, &rejected,
                )
                .into(),
            )
        }
        Ok(Err(ApplyError::Rejected { .. })) => rejected,
        Ok(Err(replay_error)) => replay_error.into(),
        Err(replay_error) => replay_error,
    }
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

/// Prepare a freshly built manifest for publication in both regular and
/// detached commit loops.
///
/// The step order is observable because it decides which error is reported
/// first and later steps inspect mutations made by earlier ones.
#[allow(clippy::too_many_arguments)]
pub(super) async fn prepare_manifest_for_commit(
    dataset: &Table,
    manifest: &mut Manifest,
    indices: &mut [IndexMetadata],
    version: u64,
    recompute_stats: bool,
    attempt_operation: &Operation,
    frag_reuse_operation: &Operation,
    read_snapshot: ReadSnapshot<'_>,
    index_hook: Option<&dyn CommitIndexHook>,
) -> Result<()> {
    manifest.version = version;

    migrate_manifest(dataset, manifest, recompute_stats).await?;
    seal_manifest_after_migration(&dataset.manifest, manifest, attempt_operation)?;

    // Runs after the coverage derivation and can replace a fragment bitmap
    // while keeping its UUID, so anything it narrowed loses its position.
    Box::pin(async {
        let recovered =
            finalize_index_coverage(dataset, attempt_operation, indices, index_hook).await?;
        Transaction::withdraw_coverage_invalidated_after_build(indices, &recovered, version)?;
        validate_frag_reuse_history(
            frag_reuse_operation,
            dataset,
            read_snapshot,
            manifest,
            indices,
        )
        .await?;
        validate_new_segments(index_hook, dataset, attempt_operation, manifest, indices).await
    })
    .await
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

struct CachedCommit {
    transaction: Arc<Transaction>,
    manifest: Arc<Manifest>,
    indices: Option<Arc<Vec<IndexMetadata>>>,
}

/// Map a branch check error after a manifest write was submitted.
///
/// `RefNotFound` means the branch was deleted or recreated and stays a
/// refusal. Any other failure leaves the commit outcome uncertain, so return
/// `CommitStatusUnknown` rather than a plain error after the manifest may have
/// landed.
pub(super) fn map_branch_error_after_publish(version: u64, error: Error) -> Error {
    match error {
        error @ Error::RefNotFound { .. } => error,
        error => Error::commit_status_unknown_source(version, Box::new(error)),
    }
}

pub(super) async fn ensure_branch_exists_after_publish(
    dataset: &Table,
    version: u64,
) -> Result<()> {
    dataset
        .view()
        .ensure_branch_exists()
        .await
        .map_err(|error| map_branch_error_after_publish(version, error))
}

/// Cache the publication and run the auto-cleanup hook once the commit succeeds.
#[allow(clippy::too_many_arguments)]
async fn record_successful_commit(
    dataset: &Table,
    storage: &Storage,
    transaction: &Transaction,
    manifest: &Manifest,
    location: &ManifestLocation,
    indices: Vec<IndexMetadata>,
    skip_auto_cleanup: bool,
    lifecycle_hook: Option<&dyn CommitLifecycleHook>,
) -> Result<CachedCommit> {
    ensure_branch_exists_after_publish(dataset, manifest.version).await?;
    let cached_transaction = Arc::new(transaction.clone());
    let cached_manifest = Arc::new(manifest.clone());
    if let Some(key) = ManifestTransactionKey::new(storage, location) {
        dataset
            .state
            .metadata_cache
            .insert_with_key(&key, cached_transaction.clone())
            .await;
    }

    let manifest_key = crate::caches::ManifestKey {
        version: location.version,
        e_tag: location.e_tag.as_deref(),
    };
    dataset
        .state
        .metadata_cache
        .insert_with_key(&manifest_key, cached_manifest.clone())
        .await;
    dataset
        .state
        .session
        .record_cached_manifest_version(&dataset.state.uri, location.version);
    // Leave unreadable timestamps to the manifest reader. The decoder must be
    // able to narrow the stored u64 and reconstruct the timestamp.
    let cached_indices = if !indices.is_empty()
        && indices.iter().all(|index| {
            index.created_at.is_none_or(|created_at| {
                let millis = created_at.timestamp_millis();
                millis >= 0 && DateTime::from_timestamp_millis(millis).is_some()
            })
        }) {
        let key = IndexMetadataKey {
            version: manifest.version,
            store_identity: &dataset.state.storage.store_prefix,
            e_tag: location.e_tag.as_deref(),
        };
        let contract = CoveringContract::of(manifest);
        let indices = Arc::new(
            indices
                .into_iter()
                .map(|index| index.into_stored_shape(contract))
                .collect::<Vec<_>>(),
        );
        dataset
            .index_cache()
            .insert_with_key(&key, indices.clone())
            .await;
        Some(indices)
    } else {
        None
    };

    if !skip_auto_cleanup && let Some(hook) = lifecycle_hook {
        hook.after_commit(dataset, manifest).await;
    }
    ensure_branch_exists_after_publish(dataset, manifest.version).await?;
    Ok(CachedCommit {
        transaction: cached_transaction,
        manifest: cached_manifest,
        indices: cached_indices,
    })
}

/// Best-effort removal of index directories a commit call minted before its
/// manifest write was confirmed not to have landed.
///
/// Only call this when every manifest write was confirmed lost and the caller
/// owns the directories. A retry mints new UUIDs (see [`ReclaimOnLoss`]).
///
/// Each candidate is resolved on its own base: the dataset root `_indices`
/// namespace for `base_id == None`, and the registered base's index directory
/// (`<base>/<uuid>/` for a data-only/fast base, `<base>/_indices/<uuid>/` for a
/// dataset-root-layout base) through that base's authorized object store. A
/// candidate whose base cannot be resolved is left for per-base GC instead of
/// being deleted through the wrong store.
///
/// The latest manifest is re-read first as defense in depth. The candidates
/// are UUIDs generated by this call, so no other writer should reference
/// them, but a mistake in collecting candidates or in opting a caller in
/// must not remove a live index. The latest manifest is loaded group-aware so
/// a live group-owned index also protects its directory; if that read fails,
/// nothing is removed: leaving an orphaned directory for GC is always safer
/// than deleting a referenced one.
pub(super) async fn cleanup_minted_index_dirs(dataset: &Table, candidates: &[MintedIndexDir]) {
    if candidates.is_empty() {
        return;
    }
    let Some((latest, indices)) = load_latest_manifest_and_indices(dataset).await else {
        return;
    };
    let referenced: HashSet<Uuid> = indices.iter().map(|index| index.uuid).collect();
    let storage = dataset.state.to_storage();
    for candidate in candidates {
        if referenced.contains(&candidate.uuid) {
            continue;
        }
        let (store, base_dir): (Arc<Storage>, Path) = match candidate.base_id {
            None => (dataset.state.storage.clone(), dataset.indices_dir()),
            Some(base_id) => {
                let Some(base_path) = latest.manifest.base_paths.get(&base_id) else {
                    log::warn!(
                        "Leaving index directory for segment {} from a failed commit: base id {base_id} is not registered on the latest manifest",
                        candidate.uuid
                    );
                    continue;
                };
                let (store, base_root) = match storage
                    .group_base_location(&latest.manifest.base_paths, base_id)
                    .await
                {
                    Ok(location) => location,
                    Err(error) => {
                        log::warn!(
                            "Leaving index directory for segment {} from a failed commit: cannot resolve base {base_id}: {error}",
                            candidate.uuid
                        );
                        continue;
                    }
                };
                let dir = if base_path.is_dataset_root {
                    base_root.join("_indices")
                } else {
                    base_root
                };
                (store, dir)
            }
        };
        let path = base_dir.join(candidate.uuid.to_string());
        // A missing directory is the normal case: a fragment reuse entry, for
        // instance, is inline and never writes a directory.
        if let Err(error) = store.remove_dir_all(path.clone()).await
            && !matches!(error, lance_io::storage::Error::NotFound { .. })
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

/// Load the latest manifest of `dataset` group-aware, together with every live
/// index segment (root/global and group-owned).
///
/// Returns `None` (after logging) when the latest version or its index list
/// cannot be read; callers must then keep every candidate instead of guessing
/// that nothing is referenced.
async fn load_latest_manifest_and_indices(
    dataset: &Table,
) -> Option<(Table, Arc<Vec<IndexMetadata>>)> {
    let location = match dataset
        .state
        .commit_handler
        .resolve_latest_location(&dataset.state.base, &dataset.state.storage)
        .await
    {
        Ok(location) => location,
        Err(error) => {
            log::warn!(
                "Failed to resolve the latest version while reclaiming artifacts from a failed \
                 commit; leaving them for GC: {error}"
            );
            return None;
        }
    };
    let storage = dataset.state.to_storage();
    let manifest = match Table::load_manifest_with_storage(
        &storage,
        &location,
        &dataset.state.session,
    )
    .await
    {
        Ok(manifest) => manifest,
        Err(error) => {
            log::warn!(
                "Failed to read the latest manifest while reclaiming artifacts from a failed \
                 commit; leaving them for GC: {error}"
            );
            return None;
        }
    };
    // The index list must be read from the manifest object that was just loaded,
    // not from the handle's own location: `with_manifest_view` keeps the old
    // location, and reading the new manifest's index offset out of the old
    // object mis-decodes the section (or fails) whenever the latest version
    // advanced after this handle was opened. Read the root section at
    // `location`, then append group-owned entries from the group objects, which
    // is exactly what `Table::load_index_metadata` does for an owned snapshot.
    let mut indices = match lance_table::io::manifest::read_manifest_indexes(
        &dataset.state.storage,
        &location,
        &manifest,
    )
    .await
    {
        Ok(indices) => indices,
        Err(error) => {
            log::warn!(
                "Failed to read the index list of the latest manifest while reclaiming artifacts \
                 from a failed commit; leaving them for GC: {error}"
            );
            return None;
        }
    };
    if let Err(error) =
        super::index::append_group_indices(&dataset.state, &manifest, &mut indices).await
    {
        log::warn!(
            "Failed to read the group-owned index list of the latest manifest while reclaiming \
             artifacts from a failed commit; leaving them for GC: {error}"
        );
        return None;
    }
    let latest = dataset.with_manifest_view(Arc::new(manifest));
    Some((latest, Arc::new(indices)))
}

/// Best-effort removal of content-addressed column-group objects this call
/// created before its manifest write was confirmed not to have landed.
///
/// The latest manifest is re-read group-aware (each group reference is resolved
/// on its definition base). A recorded object still referenced by that manifest
/// is kept, as is every object when the reference set cannot be established.
/// Objects are deleted through the store of the base they were written to, so a
/// group object on an additional base is never looked up on the root.
async fn cleanup_written_group_objects(dataset: &Table, candidates: &[BaseArtifactPath]) {
    if candidates.is_empty() {
        return;
    }
    let Some((latest, _indices)) = load_latest_manifest_and_indices(dataset).await else {
        return;
    };
    let storage = dataset.state.to_storage();
    let mut referenced: HashSet<(Option<u32>, String)> = HashSet::new();
    for reference in &latest.manifest.column_manifests {
        let base_id = latest
            .manifest
            .group_base_id(reference.group_id)
            .ok()
            .flatten();
        match storage
            .group_manifest_location(&latest.manifest, reference)
            .await
        {
            Ok((_, full_path)) => {
                referenced.insert((base_id, full_path.to_string()));
            }
            Err(error) => {
                // Without the complete reference set, deleting any candidate
                // could remove a live object; keep them all for GC.
                log::warn!(
                    "Failed to resolve the retained column-group object for group {} while \
                     reclaiming failed-commit artifacts; keeping every candidate for GC: {error}",
                    reference.group_id
                );
                return;
            }
        }
    }
    for artifact in candidates {
        if referenced.contains(&(artifact.base_id, artifact.path.to_string())) {
            continue;
        }
        let store = match artifact.base_id {
            None => dataset.state.storage.clone(),
            Some(base_id) => match storage
                .group_base_location(&latest.manifest.base_paths, base_id)
                .await
            {
                Ok((store, _)) => store,
                Err(error) => {
                    log::warn!(
                        "Leaving column-group object '{}' on base {base_id} for per-base GC: \
                         cannot resolve base store: {error}",
                        artifact.path
                    );
                    continue;
                }
            },
        };
        if let Err(error) = store.delete(&artifact.path).await
            && !matches!(error, lance_io::storage::Error::NotFound { .. })
        {
            log::warn!(
                "Failed to remove uncommitted column-group object '{}' on base {:?}; leaving \
                 it for GC: {error}",
                artifact.path,
                artifact.base_id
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

/// Publication evidence for one attached transaction, across all its retries.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum ManifestPublication {
    #[default]
    NotPublished,
    Unknown,
    Published(u64),
}

/// Tracks publication and the index directories created across rebases.
#[derive(Debug, Default)]
struct CommitAttemptState {
    /// Index directories minted by this call, from the input transaction and
    /// every rebased transaction, with the base each directory lives on.
    minted_index_dirs: Vec<MintedIndexDir>,
    /// Content-addressed column-group objects this call created while
    /// publishing, with the base that holds each object. Only objects that did
    /// not exist before this call are recorded, so reclaiming them cannot
    /// delete a retained/tagged/pre-existing object.
    written_group_objects: Vec<BaseArtifactPath>,
    /// Rows the committed Delete removed that no earlier version had removed.
    newly_deleted_rows: Option<u64>,
    publication: ManifestPublication,
    #[cfg(feature = "metrics")]
    manifest_submissions: u32,
    #[cfg(feature = "metrics")]
    retry_exhaustion: Option<&'static str>,
}

/// An index directory minted by this commit call and the base that holds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MintedIndexDir {
    base_id: Option<u32>,
    uuid: Uuid,
}

/// The index directories whose UUIDs `operation` minted for its caller. Only
/// ids that differ from an existing index are included: a remap can decide to
/// keep the original instead of writing a new directory.
///
/// CreateIndex segments keep the base recorded in their metadata so a
/// base-local build is reclaimed through that base's store and directory
/// instead of the dataset root `_indices` namespace.
pub(super) fn minted_index_dirs(operation: &Operation) -> Vec<MintedIndexDir> {
    match operation {
        Operation::Rewrite {
            rewritten_indices,
            frag_reuse_index,
            ..
        } => rewritten_indices
            .iter()
            .filter(|index| index.new_id != index.old_id)
            .map(|index| MintedIndexDir {
                base_id: None,
                uuid: index.new_id,
            })
            .chain(frag_reuse_index.iter().map(|index| MintedIndexDir {
                base_id: None,
                uuid: index.uuid,
            }))
            .collect(),
        Operation::CreateIndex { new_indices, .. } => new_indices
            .iter()
            .map(|index| MintedIndexDir {
                base_id: index.base_id,
                uuid: index.uuid,
            })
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
    pub(super) reclaim_on_loss: ReclaimOnLoss,
    allow_overwrite_rebase: bool,
    pending_data_uploads: Option<lance_io::object_writer::PendingSinglePutCollector>,
    read_snapshot: Option<&'a super::ReadSnapshot>,
    pub(super) restore_source: Option<&'a Table>,
    pub(super) publication: Option<&'a mut ManifestPublication>,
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
            allow_overwrite_rebase: false,
            pending_data_uploads: None,
            read_snapshot: None,
            restore_source: None,
            publication: None,
        }
    }

    pub(crate) fn with_pending_data_uploads(
        mut self,
        pending: Option<lance_io::object_writer::PendingSinglePutCollector>,
    ) -> Self {
        self.pending_data_uploads = pending;
        self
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

    pub(super) fn with_allow_overwrite_rebase(mut self, allow_overwrite_rebase: bool) -> Self {
        self.allow_overwrite_rebase = allow_overwrite_rebase;
        self
    }

    /// The snapshot that the committed table was checked out from.
    pub(super) fn with_read_snapshot(mut self, snapshot: Option<&'a super::ReadSnapshot>) -> Self {
        self.read_snapshot = snapshot;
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

/// The first commit attempt plus the configured number of retries, capped at `u32::MAX`.
pub fn commit_attempt_budget(commit_config: &CommitConfig) -> u32 {
    commit_config.num_retries.saturating_add(1)
}

/// The history check required by a clustering allocation from a reusable-ID
/// read version. It remains fixed even if a concurrent commit activates IDs.
enum ClusteringIdentityFence {
    Named(lance_core::datatypes::Schema),
    Actions,
}

fn clustering_identity_fence(
    read_version_dataset: &Table,
    transaction: &Transaction,
    build_config: &ManifestBuildConfig,
) -> Option<ClusteringIdentityFence> {
    if read_version_dataset.manifest.uses_non_reusable_field_ids() {
        return None;
    }
    if build_config.allocates_clustering_definitions(&read_version_dataset.manifest) {
        return Some(ClusteringIdentityFence::Named(
            read_version_dataset.schema().clone(),
        ));
    }
    match &transaction.operation {
        Operation::CompositeOperation(operation)
            if operation.iter_actions().any(|action| {
                matches!(action, Action::AddClustering(clustering)
                if clustering.columns().iter().any(|column| column.committed().is_some()))
            }) =>
        {
            Some(ClusteringIdentityFence::Actions)
        }
        _ => None,
    }
}

fn ensure_same_table(dataset: &Table, observed: &Manifest) -> Result<()> {
    let expected = dataset.manifest();
    ensure_same_table_uuid(
        dataset.uri(),
        (expected.version, expected.table_uuid),
        (observed.version, observed.table_uuid),
    )
}

/// Refuse a commit that read one table and would write to another. Each side is
/// a version and the table UUID it carries.
pub(super) fn ensure_same_table_uuid(
    uri: &str,
    (expected_version, expected): (u64, Option<Uuid>),
    (observed_version, observed): (u64, Option<Uuid>),
) -> Result<()> {
    if expected != observed {
        let message = format!(
            "Cannot commit across a change in table identity: version {expected_version} has table_uuid {expected:?}, version {observed_version} has table_uuid {observed:?}"
        );
        if expected.is_some() && observed.is_some() {
            return Err(Error::dataset_not_found(uri, message.into()));
        }
        return Err(Error::RefConflict { message });
    }
    Ok(())
}

/// Validate a head that we did not already load during rebase.
async fn validate_commit_location(
    dataset: &Table,
    storage: &Storage,
    location: &ManifestLocation,
) -> Result<()> {
    let base = dataset.manifest_location();
    // Both the attached version and the V1 to V2 migration are monotonic.
    let version_regressed =
        !is_detached_version(dataset.version_id()) && location.version < dataset.version_id();
    let scheme_regressed = base.naming_scheme == ManifestNamingScheme::V2
        && location.naming_scheme == ManifestNamingScheme::V1;
    if version_regressed || scheme_regressed {
        return Err(Error::RefConflict {
            message: format!(
                "Cannot verify table identity: manifest regressed from {:?} version {} to {:?} version {}",
                base.naming_scheme,
                dataset.version_id(),
                location.naming_scheme,
                location.version
            ),
        });
    }
    // ETags are comparable only for the same object. A rewrite can change
    // the ETag without changing the table, so confirm against the stored UUID.
    if location.version == dataset.version_id()
        && location.path == base.path
        && let (Some(previous), Some(current)) = (&base.e_tag, &location.e_tag)
        && strong_etag(previous)
        && strong_etag(current)
        && !etags_match(storage.scheme(), previous, current)
    {
        // Reassemble column groups: a grouped head must be validated against
        // its live data files, and the plain reader refuses grouped roots.
        let head_storage = dataset.state.to_storage();
        let head =
            Table::load_manifest_with_storage(&head_storage, location, &dataset.state.session)
                .await?;
        validate_manifest_location(dataset, location, &head)?;
        ensure_can_write_manifest(&head)?;
        ensure_same_table(dataset, &head)?;
    }
    Ok(())
}

/// What [`check_commit_window`] checked a transaction against.
struct CommitWindow<'a> {
    /// The latest table the checks covered.
    dataset: Table,
    /// The rebase to finish against `dataset`.
    rebase: TransactionRebase<'a>,
    other_transactions: Vec<(u64, Arc<Transaction>)>,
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
    identity_fence: Option<&ClusteringIdentityFence>,
    registered: Option<Vec<ManifestLocation>>,
) -> Result<CommitWindow<'a>> {
    let checked_since = dataset.manifest.clone();
    let source = if append_idempotency_key.is_some() {
        TransactionReadSource::Storage
    } else {
        TransactionReadSource::SessionCache
    };
    // V1 already includes the base to detect naming migrations. An ordered
    // listing sees it for free, but probing a V2 base by hint can add a HEAD.
    let include_base = dataset.manifest_location().naming_scheme == ManifestNamingScheme::V1
        || !uses_version_hint(&dataset.state.storage);
    let since_version = checked_since
        .version
        .saturating_sub(u64::from(include_base));
    let previous = dataset;
    let (dataset, other_transactions, latest_location) =
        load_and_sort_new_transactions_with_location(previous, source, registered, since_version)
            .await?;

    match &latest_location {
        Some(location) if location.version == checked_since.version => {
            validate_commit_location(&dataset, &dataset.state.storage, location).await?;
        }
        Some(_) => ensure_same_table(original_dataset, &dataset.manifest)?,
        None if include_base => {
            return Err(Error::RefConflict {
                message: format!(
                    "Cannot verify table identity: no manifest at or after version {}",
                    checked_since.version
                ),
            });
        }
        None => {}
    }
    ensure_can_write_manifest(&dataset.manifest)?;

    // See if we can retry the commit. Try to account for all
    // transactions that have been committed since the read_version.
    // Use small amount of backoff to handle transactions that all
    // started at exact same time better.

    let mut rebase = TransactionRebase::for_commit_attempt(
        original_dataset,
        previous,
        transaction,
        affected_rows,
        (!other_transactions.is_empty()).then_some(read_version_dataset),
        inserted_row_count,
    )
    .await?
    .with_read_version_dataset(read_version_dataset);
    rebase.load_current_lineage(&dataset).await?;
    let seen = other_transactions
        .iter()
        .map(|(version, _)| *version)
        .collect::<HashSet<_>>();
    if is_detached_version(dataset.manifest.version) {
        return Err(Error::internal(format!(
            "commit catch-up resolved detached version {} as latest version; \
             detached versions cannot be part of the main version history",
            dataset.manifest.version
        )));
    }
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
    rebase
        .check_missing_index_changes(&missing, read_version_dataset, &dataset)
        .await?;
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

    match identity_fence {
        Some(ClusteringIdentityFence::Named(read_schema)) => {
            for (other_version, other_transaction) in other_transactions.iter() {
                conflict_resolver::refuse_field_identity_change(
                    read_schema,
                    other_transaction,
                    *other_version,
                )?;
            }
        }
        Some(ClusteringIdentityFence::Actions) => {
            // Explicit actions retain changes later undone. The endpoint check
            // also catches implicit schema changes, such as blob promotion.
            let changed_at = other_transactions
                .iter()
                .find_map(|(version, transaction)| {
                    Footprint::of(transaction, &checked_since)
                        .changes_schema()
                        .then_some(*version)
                })
                .or_else(|| {
                    (checked_since.schema != dataset.manifest.schema
                        || checked_since.schema.metadata != dataset.manifest.schema.metadata)
                        .then_some(dataset.manifest.version)
                });
            if let Some(version) = changed_at {
                return Err(Error::retryable_commit_conflict_source(
                    version,
                    "AddClustering cannot replay committed keys from a reusable-field-ID \
                     read version across a schema change; reload the table and rebuild \
                     the definition"
                        .into(),
                ));
            }
        }
        None => {}
    }
    let committed: Vec<(u64, &Transaction)> = other_transactions
        .iter()
        .map(|(version, transaction)| (*version, transaction.as_ref()))
        .collect();
    // Index actions that name no owner on the wire (`RemoveIndexSegment`,
    // `AdjustIndexCoverage`, `DropIndex`) resolve it from the read version's
    // complete listing. The listing is cached per version, so the common case
    // is a hit; the wire is unchanged.
    let read_indices = load_all_indices(read_version_dataset, None).await?;
    let index_owners = IndexOwners::from_read(&read_version_dataset.manifest, &read_indices);
    // check_missing_versions ensured no commit up to `dataset` is missing,
    // which an action set's window check relies on.
    rebase.check_txns_with_owners(&checked_since, &dataset.manifest, &committed, &index_owners)?;
    // After the pairwise checks, so that a conflict with a transaction that
    // can still be read keeps its own error.
    rebase.check_missing_config_changes(
        &missing,
        &read_version_dataset.manifest,
        &dataset.manifest,
    )?;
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
    let mut current = dataset.clone();
    let history = prepare_managed_history(&mut current).await?;
    let identity_fence = clustering_identity_fence(&current, transaction, build_config);
    let window = check_commit_window(
        &current,
        &current,
        &current,
        transaction.read_version,
        transaction.clone(),
        None,
        None,
        None,
        identity_fence.as_ref(),
        history,
    )
    .await?;
    Ok(window.dataset)
}

/// Statistics a commit produces that only the conflict resolver can compute.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CommitStats {
    /// For a Delete, the rows this commit removed that no earlier version had
    /// removed. `None` when the transaction was not a Delete or no rebase ran;
    /// in both cases the caller's own count already equals this value.
    pub newly_deleted_rows: Option<u64>,
}

/// Attempt to commit a transaction, with retries and conflict resolution.
pub async fn commit_transaction(
    dataset: &Table,
    storage: &Storage,
    commit_handler: &dyn CommitHandler,
    transaction: &Transaction,
    options: CommitTransactionOptions<'_>,
    hooks: CommitHooks<'_>,
) -> Result<(Manifest, ManifestLocation)> {
    let (manifest, location, _) = commit_transaction_with_stats(
        dataset,
        storage,
        commit_handler,
        transaction,
        options,
        hooks,
    )
    .await?;
    Ok((manifest, location))
}

/// [`commit_transaction`], also returning what the resolver counted while
/// rebasing.
pub async fn commit_transaction_with_stats(
    dataset: &Table,
    storage: &Storage,
    commit_handler: &dyn CommitHandler,
    transaction: &Transaction,
    mut options: CommitTransactionOptions<'_>,
    hooks: CommitHooks<'_>,
) -> Result<(Manifest, ManifestLocation, CommitStats)> {
    let reclaim = options.reclaim_on_loss;
    let publication = options.publication.take();
    let pending_guard = options.pending_data_uploads.clone();
    let mut attempt = CommitAttemptState {
        minted_index_dirs: minted_index_dirs(&transaction.operation),
        ..Default::default()
    };
    let result = Box::pin(commit_transaction_inner(
        dataset,
        storage,
        commit_handler,
        transaction,
        options,
        hooks,
        &mut attempt,
    ))
    .await;
    if result.is_err()
        && let Some(pending) = pending_guard
    {
        let _ = pending.wait_all().await;
    }
    if let Some(publication) = publication {
        *publication = attempt.publication;
    }
    if result.is_err() && attempt.publication == ManifestPublication::NotPublished {
        if reclaim == ReclaimOnLoss::MintedIndexDirs {
            cleanup_minted_index_dirs(dataset, &attempt.minted_index_dirs).await;
        }
        // Group objects are content-addressed and were recorded only when this
        // call created them; a confirmed NotPublished outcome makes reclaiming
        // them safe for every caller (a retry rewrites the same bytes).
        cleanup_written_group_objects(dataset, &attempt.written_group_objects).await;
    }
    #[cfg(feature = "metrics")]
    if attempt.manifest_submissions > 0 {
        let outcome = if result.is_ok() {
            "success"
        } else {
            attempt.retry_exhaustion.unwrap_or("error")
        };
        metrics::histogram!("lance_manifest_commit_retries", "outcome" => outcome)
            .record(f64::from(attempt.manifest_submissions - 1));
    }
    result.map(|(manifest, location)| {
        (
            manifest,
            location,
            CommitStats {
                newly_deleted_rows: attempt.newly_deleted_rows,
            },
        )
    })
}

fn log_manifest_retry_exhausted(
    reason: &str,
    attempts: u32,
    versions_advanced: u64,
    retry_start: Instant,
) {
    log::info!(
        target: MANIFEST_COMMIT_LOG_TARGET,
        "Manifest commit conflict retries exhausted reason={reason} attempts={attempts} \
         versions_advanced={versions_advanced} elapsed_ms={}",
        retry_start.elapsed().as_millis()
    );
}

pub(super) fn ensure_prepared_on_published(transaction: &Transaction) -> Result<()> {
    if transaction.read_version == lance_table::format::STAGED_VERSION {
        return Err(Error::invalid_input(format!(
            "Transaction {} was prepared on an uncommitted staged dataset. Prepare it on a committed dataset",
            transaction.uuid
        )));
    }
    Ok(())
}

async fn commit_transaction_inner(
    dataset: &Table,
    storage: &Storage,
    commit_handler: &dyn CommitHandler,
    transaction: &Transaction,
    options: CommitTransactionOptions<'_>,
    hooks: CommitHooks<'_>,
    attempt: &mut CommitAttemptState,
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
        allow_overwrite_rebase,
        pending_data_uploads,
        read_snapshot,
        restore_source,
        ..
    } = options;
    let restore_source = restore_source.unwrap_or(dataset);
    commit_handler.check_can_commit()?;
    // Direct callers can supply a distinct publication handler. Only a
    // reader bound to the same catalog can select its commit history.
    if let Some(reader) = dataset.state.commit_handler.version_tag_resolver() {
        crate::table::validate_commit_handler(reader, commit_handler)?;
    } else if commit_handler.version_tag_resolver().is_some() {
        return Err(Error::invalid_input(
            "A managed commit requires a catalog reader",
        ));
    }
    // The next attached version follows the one the transaction read. A
    // detached version has no place in the history to follow, so this is the
    // caller's mistake rather than an exhausted version space.
    ensure_prepared_on_published(transaction)?;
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
    // Only the supplied storage is guaranteed to use the current WriteParams.
    let read_version = transaction.read_version;
    let mut target_version = read_version + 1;
    let original_dataset = dataset.clone();
    // Read-side locations are authoritative for publication only when both
    // bindings match; callers may override the write handler or store.
    let reuse_read_location = std::ptr::eq(commit_handler, dataset.state.commit_handler.as_ref())
        && std::ptr::eq(storage, dataset.state.storage.as_ref());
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
    // If num_retries is zero, we are in "strict overwrite" mode unless a
    // decision loop narrowed a non-zero caller budget down to its last attempt.
    // Strict overwrites are not subject to any sort of automatic conflict resolution.
    let strict_overwrite = matches!(transaction.operation, Operation::Overwrite { .. })
        && commit_config.num_retries == 0
        && !allow_overwrite_rebase;
    let mut dataset =
        if dataset.manifest.version != read_version && (read_version != 0 || strict_overwrite) {
            // If the dataset version is not the same as the read version, we need to
            // checkout the read version.
            let checked_out = dataset.checkout_version(read_version).await?;
            ensure_same_table(dataset, &checked_out.manifest)?;
            checked_out
        } else {
            // If the dataset version is the same as the read version, we can use it directly.
            dataset.clone()
        };

    // A strict overwrite skips rebase but still allocates stable row IDs
    // from its read version.
    let mut registered = prepare_managed_history(&mut dataset).await?;
    let original_dataset = if registered.is_some() {
        dataset.clone()
    } else {
        original_dataset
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
    let identity_fence =
        clustering_identity_fence(&read_version_dataset, &transaction, build_config);

    // What committed since the read version, kept across attempts so an
    // action set the latest version rejects can say what landed in between.
    let mut committed_since_read: Vec<(u64, Arc<Transaction>)> = Vec::new();

    while backoff.attempt() < num_attempts {
        let mut latest_location = None;
        if backoff.attempt() > 0 && !strict_overwrite {
            registered = prepare_managed_history(&mut dataset).await?;
        }
        // We are pessimistic here and assume there may be other transactions
        // we need to check for. We could be optimistic here and blindly
        // attempt to commit, giving faster performance for sequence writes and
        // slower performance for concurrent writes. But that makes the fast path
        // faster and the slow path slower, which makes performance less predictable
        // for users. So we always check for other transactions.
        if let Some(expected_version) = expected_latest_version {
            ensure_can_write_manifest(&dataset.manifest)?;
            let registered_head = registered.as_ref().and_then(|r| r.first());
            let location = if let Some(head) = registered_head {
                head.clone()
            } else {
                commit_handler
                    .resolve_latest_location(&dataset.state.base, storage)
                    .await?
            };
            if location.version != expected_version {
                return Err(ConcurrentVersion::conflict(
                    expected_version,
                    format!(
                        "latest version advanced from the expected {expected_version} to {} \
                         before the conditional commit could be applied",
                        location.version
                    ),
                ));
            }
            // The registered head pins the version even if the writer overrides
            // the reader's bindings. Only use a write-side location for publication.
            if registered_head.is_none() || reuse_read_location {
                validate_commit_location(&dataset, storage, &location).await?;
                latest_location = Some(location);
            }
        } else if !strict_overwrite {
            let checked_since = dataset.manifest.version;
            let window = check_commit_window(
                &original_dataset,
                &dataset,
                &read_version_dataset,
                read_version,
                transaction,
                affected_rows,
                inserted_row_count,
                append_idempotency_key,
                identity_fence.as_ref(),
                registered.take(),
            )
            .await;
            // A replacement table can reuse the same path and version numbers. Only
            // interpret newer versions, or retry, if the original is still there.
            if let Some(snapshot) = read_snapshot
                && (backoff.attempt() > 0
                    || !window
                        .as_ref()
                        .is_ok_and(|window| window.dataset.manifest.version == read_version))
            {
                snapshot.recheck_main(&read_version_dataset).await?;
            }
            let CommitWindow {
                dataset: loaded_dataset,
                mut rebase,
                other_transactions,
                latest_location: location,
            } = window?;
            dataset = loaded_dataset;
            latest_location = location.filter(|_| reuse_read_location);

            if matches!(
                submitted_transaction.operation,
                Operation::CompositeOperation(_)
            ) {
                committed_since_read.extend(
                    other_transactions
                        .iter()
                        .map(|(version, transaction)| (*version, transaction.clone())),
                );
            }

            if row_write && checked_since != read_version && !other_transactions.is_empty() {
                rebase.recheck_fragment_removals(submitted_transaction);
            }
            let (rebased, assembly, newly_deleted_rows) =
                rebase.finish_with_stats(&dataset, hooks.index).await?;
            // A later attempt can skip the deletion-vector merge once the
            // rebased transaction already carries the merged file. Keep the
            // count an earlier attempt computed instead of clearing it.
            if newly_deleted_rows.is_some() {
                attempt.newly_deleted_rows = newly_deleted_rows;
            }
            transaction = rebased;
            // Restamping or trimming v0 fragment reuse history can spill details under a new UUID.
            attempt
                .minted_index_dirs
                .extend(minted_index_dirs(&transaction.operation));
            if let Some(assembly) = assembly.as_ref() {
                attempt.minted_index_dirs.push(MintedIndexDir {
                    base_id: None,
                    uuid: assembly.entry.uuid,
                });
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
            manifest_naming_scheme = match latest_location {
                Some(location) => location.naming_scheme,
                None => {
                    let location = commit_handler
                        .resolve_latest_location(&dataset.state.base, storage)
                        .await?;
                    validate_commit_location(&dataset, storage, &location).await?;
                    location.naming_scheme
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

        // Only the name is needed until publication: the manifest records it,
        // but nothing reads the file before the manifest that names it is
        // written. Writing it just before that point means a refusal by any
        // check in between leaves nothing behind to clean up.
        let current_transaction_file = if !build_config.disable_transaction_file() {
            new_transaction_file_name(&pb_transaction)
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
        let mut attempt_build_config =
            build_config_for_attempt(&dataset, &attempt_transaction, build_config, hooks).await?;
        if matches!(identity_fence, Some(ClusteringIdentityFence::Actions))
            && expected_latest_version.is_none()
            && !strict_overwrite
        {
            // Every retry checked its complete window using the original read
            // mode. Bind the accumulated proof to the exact build versions.
            attempt_build_config = attempt_build_config
                .with_verified_clustering_schema(read_version, dataset.manifest.version);
        }
        let (mut manifest, mut indices) = match attempt_transaction.operation {
            Operation::Restore { version } => {
                // A restore reinstates its snapshot's index list and entry
                // whole; nothing is prepared or withdrawn a second time.
                super::transactions::restore_manifest(
                    restore_source,
                    &dataset,
                    storage,
                    commit_handler,
                    version,
                    &attempt_build_config,
                    transaction_file,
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
                // Only a rejection can come from a concurrent commit; Unsupported
                // and Internal would recur on retry. At the read version the
                // replay would repeat this apply.
                //
                // Boxed with the failed build's error so neither is held in the
                // commit future across the await.
                let built = match built {
                    Err(ApplyError::Rejected { error, step })
                        if dataset.manifest.version != read_version_dataset.manifest.version =>
                    {
                        Err(Box::pin(async {
                            let replay = replay_at_read_version(
                                &read_version_dataset,
                                // Judge the set as written, not as rebased
                                // for this attempt.
                                submitted_transaction,
                                build_config,
                                transaction_file,
                                read_version_state,
                                hooks,
                            )
                            .await;
                            classify_failed_apply(
                                error,
                                step,
                                replay,
                                submitted_transaction,
                                &committed_since_read,
                                dataset.manifest.version,
                            )
                        })
                        .await)
                    }
                    built => built.map_err(Error::from),
                };
                let (manifest, mut indices) = built?;
                finish_built_manifest(&dataset, &attempt_transaction, &mut indices).await?;
                (manifest, indices)
            }
        };

        let previous_writer_version = &dataset.manifest.writer_version;
        // The versions of Lance prior to when we started writing the writer version
        // sometimes wrote incorrect `Fragment.physical_rows` values, so we should
        // make sure to recompute them.
        // See: https://github.com/lance-format/lance/issues/1531
        let recompute_stats = previous_writer_version.is_none();

        prepare_manifest_for_commit(
            &dataset,
            &mut manifest,
            &mut indices,
            target_version,
            recompute_stats,
            &attempt_transaction.operation,
            &transaction.operation,
            ReadSnapshot::Loaded {
                dataset: &read_version_dataset,
                indices: read_version_indices.as_slice(),
            },
            hooks.index,
        )
        .await?;

        // Try to commit the manifest
        original_dataset.view().ensure_branch_exists().await?;
        if !current_transaction_file.is_empty() {
            put_transaction_file(
                storage,
                &dataset.state.base,
                &current_transaction_file,
                &pb_transaction,
            )
            .await?;
        }
        // Preserve `pending_data_uploads` across every retry attempt so a
        // custom `CommitHandler::commit_with_barrier` returning
        // `CommitConflict` without polling (or after partially polling) the
        // barrier can never cause a later retry to publish without waiting for
        // every deferred data PUT to succeed.
        let durability_barrier = pending_data_uploads.as_ref().map(|pending| {
            let pending = pending.clone();
            Box::pin(async move { pending.wait_all().await })
                as futures::future::BoxFuture<'static, Result<()>>
        });
        let prior_publication = attempt.publication;
        attempt.publication = ManifestPublication::Unknown;
        let mut submitted = false;
        let result = write_manifest_file_for_transaction_with_barrier(
            || dataset.state.to_storage(),
            storage,
            commit_handler,
            &dataset.state.base,
            &mut manifest,
            Some(&dataset.manifest),
            if indices.is_empty() {
                None
            } else {
                Some(indices.clone())
            },
            // The live set is known even when it is empty. Passing `None` here
            // would let publish treat previous group-owned indices as live and
            // carry them forward after `DropIndex`/`RemoveIndexSegment`.
            Some(indices.iter().map(|index| index.uuid).collect()),
            &attempt_build_config,
            manifest_naming_scheme,
            inline_transaction.then(|| pb_transaction.into()),
            &attempt_transaction,
            &mut submitted,
            None,
            may_change_schema,
            Some(dataset.state.metadata_cache.as_ref()),
            hooks,
            durability_barrier,
            &mut attempt.written_group_objects,
        )
        .await;
        let attempt_elapsed = attempt_start.elapsed();
        // A retry can fail before submission, including at the durability barrier.
        #[cfg(feature = "metrics")]
        if submitted && !conditional_commit && !strict_overwrite {
            attempt.manifest_submissions += 1;
        }
        let error = match result {
            Ok(manifest_location) => {
                ensure_branch_exists_after_publish(&original_dataset, manifest.version).await?;
                let cached = record_successful_commit(
                    &dataset,
                    storage,
                    &attempt_transaction,
                    &manifest,
                    &manifest_location,
                    indices,
                    commit_config.skip_auto_cleanup,
                    hooks.lifecycle,
                )
                .await?;
                attempt.publication = ManifestPublication::Published(manifest.version);
                if commit_handler.returns_written_manifest_etag()
                    && storage.same_backend(&dataset.state.storage)
                {
                    cache_catch_up_transaction(
                        &dataset,
                        &manifest_location,
                        cached.transaction,
                        Some(&cached.manifest),
                        cached.indices.as_ref(),
                    )
                    .await;
                }
                return Ok((manifest, manifest_location));
            }
            Err(error) if !submitted => {
                attempt.publication = prior_publication;
                cleanup_transaction_file(storage, &dataset.state.base, &current_transaction_file)
                    .await;
                return Err(error.into());
            }
            Err(error) => error,
        };

        // Even a reported conflict can be a lost acknowledgement of our PUT.
        let verify_storage = dataset.state.to_storage();
        let outcome = verify_commit_outcome(
            storage,
            commit_handler,
            &dataset.state.base,
            target_version,
            Some(manifest_naming_scheme),
            &attempt_transaction,
            append_idempotency_key.map(|key| (key, transaction_file)),
            &verify_storage,
        )
        .await;
        // A replacement branch can reuse the same path and version number.
        // Only interpret the verification read for the original generation.
        ensure_branch_exists_after_publish(&original_dataset, target_version).await?;
        match outcome {
            CommitOutcome::Ours {
                manifest: committed_manifest,
                location,
            } => {
                let committed_manifest = *committed_manifest;
                record_successful_commit(
                    &dataset,
                    storage,
                    &attempt_transaction,
                    &committed_manifest,
                    &location,
                    indices,
                    commit_config.skip_auto_cleanup,
                    hooks.lifecycle,
                )
                .await?;
                attempt.publication = ManifestPublication::Published(committed_manifest.version);
                if let CommitError::OtherError(err) = error
                    && commit_handler.propagate_commit_error_after_success()
                {
                    return Err(err);
                }
                return Ok((committed_manifest, location));
            }
            CommitOutcome::Foreign { duplicate_append } => {
                if commit_handler.is_manifest_write_once() {
                    attempt.publication = prior_publication;
                    cleanup_transaction_file(
                        storage,
                        &dataset.state.base,
                        &current_transaction_file,
                    )
                    .await;
                }
                if duplicate_append {
                    if let Some(snapshot) = read_snapshot {
                        snapshot.recheck_main(&read_version_dataset).await?;
                    }
                    return Err(Error::append_already_committed(target_version));
                }
            }
            // A timed-out PUT may still finish after the verification read.
            CommitOutcome::Absent => {}
            CommitOutcome::Unknown => {
                let source: Box<dyn std::error::Error + Send + Sync> = match error {
                    CommitError::CommitConflict => {
                        "commit reported a conflict but the manifest at the target \
                        version could not be read back for verification"
                            .into()
                    }
                    CommitError::OtherError(err) => Box::new(err),
                };
                return Err(Error::commit_status_unknown_source(target_version, source));
            }
        };
        match error {
            CommitError::CommitConflict => {
                let attempts = backoff.attempt() + 1;

                if backoff.attempt() == 0 {
                    // We add 10% buffer here, to allow concurrent writes to complete.
                    // We pass the first attempt's time to the backoff so it's used
                    // as the unit for backoff time slots. The catch-up before the
                    // attempt and the verification and cleanup after it are
                    // excluded: they are not the window in which concurrent writers
                    // collide with this one.
                    // See SlotBackoff implementation for more details on how this works.
                    backoff = backoff.with_unit(slot_backoff_unit(attempt_elapsed));
                }

                let versions_advanced = dataset
                    .manifest
                    .version
                    .saturating_sub(read_version_dataset.manifest.version);
                if attempts < num_attempts {
                    let backoff_result = if retry_start.elapsed() > retry_timeout {
                        Err(timeout_error(retry_timeout, attempts))
                    } else {
                        let sleep_fut = tokio::time::sleep(backoff.next_backoff_within(
                            retry_timeout.saturating_sub(retry_start.elapsed()),
                            num_attempts - attempts,
                        ));
                        maybe_timeout(backoff.attempt(), retry_start, retry_timeout, sleep_fut)
                            .await
                    };
                    if let Err(error) = backoff_result {
                        let reason = "timeout";
                        #[cfg(feature = "metrics")]
                        {
                            attempt.retry_exhaustion = Some(reason);
                        }
                        log_manifest_retry_exhausted(
                            reason,
                            attempts,
                            versions_advanced,
                            retry_start,
                        );
                        return Err(error);
                    }
                    // A backoff that timed out did not advance to the next iteration.
                    log::debug!(
                        target: MANIFEST_COMMIT_LOG_TARGET,
                        "Manifest commit conflict retry attempts={attempts} \
                         versions_advanced={versions_advanced} elapsed_ms={}",
                        retry_start.elapsed().as_millis()
                    );
                    continue;
                }
                if !conditional_commit && !strict_overwrite {
                    let reason = "attempt_limit";
                    #[cfg(feature = "metrics")]
                    {
                        attempt.retry_exhaustion = Some(reason);
                    }
                    log_manifest_retry_exhausted(reason, attempts, versions_advanced, retry_start);
                }
                break;
            }
            CommitError::OtherError(err) => {
                if conditional_commit {
                    return Err(Error::retryable_commit_conflict_source(
                        target_version,
                        Box::new(err),
                    ));
                }
                return Err(err);
            }
        }
    }

    let message = format!(
        "Failed to commit the transaction after {} retries.",
        commit_config.num_retries
    );
    // A conditional commit makes one attempt and reaches this point only
    // after the handler reported the target version taken. Only report a
    // retryable version conflict when verification proved our manifest did
    // not land; otherwise a delayed write may still publish.
    if conditional_commit {
        if attempt.publication == ManifestPublication::NotPublished {
            Err(ConcurrentVersion::conflict(target_version, message))
        } else {
            Err(Error::commit_status_unknown_source(
                target_version,
                message.into(),
            ))
        }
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
    use crate::CommitBuilder;
    use crate::test_util::test_commit_table;
    use lance_table::transaction::RewrittenIndex;
    use lance_table::transaction::action::{
        AddClustering, AlterField, CompositeOperation, FieldRef, UserStep,
    };
    use roaring::RoaringBitmap;
    #[rstest::rstest]
    #[tokio::test]
    async fn clustering_retry_keeps_the_original_field_identity_mode(
        #[values(false, true)] is_read_after_activation: bool,
    ) {
        let legacy = Arc::new(test_commit_table(0, 0).await);
        let cluster = |version, key| {
            Transaction::new_from_version(
                version,
                Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
                    "cluster",
                    vec![Action::AddClustering(
                        AddClustering::try_new(
                            0,
                            vec![FieldRef::Committed(key)],
                            "provider".into(),
                            1,
                        )
                        .unwrap(),
                    )],
                )])),
            )
        };
        let active = Arc::new(
            CommitBuilder::new(legacy.clone())
                .with_experimental_composite_operations(true)
                .execute(cluster(legacy.version_id(), 1))
                .await
                .unwrap(),
        );
        assert!(active.manifest.uses_non_reusable_field_ids());
        let read = if is_read_after_activation {
            active.clone()
        } else {
            legacy.clone()
        };
        let pending = cluster(read.version_id(), 0);
        let fence = clustering_identity_fence(&read, &pending, &ManifestBuildConfig::default());
        let window = check_commit_window(
            &read,
            &read,
            &read,
            read.version_id(),
            pending.clone(),
            None,
            None,
            None,
            fence.as_ref(),
            None,
        )
        .await
        .unwrap();
        assert_eq!(window.dataset.version_id(), active.version_id());

        CommitBuilder::new(active.clone())
            .with_experimental_composite_operations(true)
            .execute(Transaction::new_from_version(
                active.version_id(),
                Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
                    "rename",
                    vec![Action::AlterField(
                        AlterField::new(FieldRef::Committed(0)).with_name("renamed"),
                    )],
                )])),
            ))
            .await
            .unwrap();
        // The next attempt starts at the activated version, but its proof must
        // still enforce the mode of the snapshot the definition was built from.
        let result = check_commit_window(
            &read,
            &window.dataset,
            &read,
            read.version_id(),
            pending,
            None,
            None,
            None,
            fence.as_ref(),
            None,
        )
        .await;
        if is_read_after_activation {
            assert_eq!(
                result
                    .unwrap()
                    .dataset
                    .schema()
                    .field_by_id(0)
                    .unwrap()
                    .name,
                "renamed"
            );
        } else {
            let error = result.err().unwrap();
            assert!(
                matches!(error, Error::RetryableCommitConflict { version: 3, .. }),
                "{error:?}"
            );
            assert!(
                error.to_string().contains("across a schema change"),
                "{error}"
            );
        }
    }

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
            local_fragment_aliases: Default::default(),
            minor_version: 0,
            column_group_id: None,
            content_digest: None,
        }
    }

    /// Only directories this transaction minted are candidates. A remap
    /// that keeps the original index and an index that replaces another one
    /// must not put either existing UUID in the set. A base-local CreateIndex
    /// keeps its base so its directory is reclaimed on that base.
    #[test]
    fn test_minted_index_dirs_collects_only_new_ids_with_their_base() {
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
                    new_minor_version: None,
                },
                RewrittenIndex {
                    old_id: old,
                    new_id: remapped,
                    new_index_details: prost_types::Any::default(),
                    new_index_version: 0,
                    new_index_files: None,
                    new_minor_version: None,
                },
            ],
            frag_reuse_index: Some(test_index_metadata(frag_reuse, None)),
        };
        assert_eq!(
            minted_index_dirs(&operation)
                .into_iter()
                .map(|dir| dir.uuid)
                .collect::<HashSet<_>>(),
            HashSet::from([remapped, frag_reuse])
        );

        let operation = Operation::CreateIndex {
            new_indices: vec![
                test_index_metadata(created, None),
                // A base-local segment lives on its own base, so reclamation
                // has to target that base's directory rather than `_indices`.
                test_index_metadata(foreign, Some(7)),
            ],
            removed_indices: vec![test_index_metadata(replaced, None)],
        };
        assert_eq!(
            minted_index_dirs(&operation),
            vec![
                MintedIndexDir {
                    base_id: None,
                    uuid: created
                },
                MintedIndexDir {
                    base_id: Some(7),
                    uuid: foreign
                },
            ]
        );

        assert!(minted_index_dirs(&Operation::Append { fragments: vec![] }).is_empty());
    }

    fn submitted() -> Transaction {
        Transaction::new_from_version(
            1,
            Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
                "drop column 'b'",
                vec![],
            )])),
        )
    }

    #[test]
    fn test_a_failed_apply_its_read_version_accepts_is_a_conflict() {
        let classified = classify_failed_apply(
            Error::invalid_input("rejected at the latest version"),
            Some(0),
            Ok(Ok(())),
            &submitted(),
            &[],
            2,
        );

        assert!(
            matches!(
                classified,
                Error::RetryableCommitConflict { version: 2, .. }
            ),
            "{classified:?}"
        );
        assert!(
            classified
                .to_string()
                .contains("in step \"drop column 'b'\":"),
            "{classified}"
        );
    }

    #[rstest::rstest]
    #[case::rejected_at_read_too(
        Ok(Err(ApplyError::Rejected {
            error: Error::invalid_input("rejected at the read version"),
            step: None,
        })),
        "rejected at the latest version"
    )]
    #[case::unsupported_at_read(
        Ok(Err(ApplyError::Unsupported(Error::not_supported("stable row ids")))),
        "stable row ids"
    )]
    #[case::internal_at_read(Ok(Err(ApplyError::Internal(Error::internal("drifted")))), "drifted")]
    // For example, the read version's external fragment reuse history is missing.
    #[case::not_prepared(Err(Error::not_found("missing.binpb")), "missing.binpb")]
    fn test_a_failed_apply_otherwise_reports_its_own_error(
        #[case] replay: Result<std::result::Result<(), ApplyError>>,
        #[case] reported: &str,
    ) {
        let classified = classify_failed_apply(
            Error::invalid_input("rejected at the latest version"),
            Some(0),
            replay,
            &submitted(),
            &[],
            2,
        );

        assert!(
            !matches!(classified, Error::RetryableCommitConflict { .. })
                && classified.to_string().contains(reported),
            "{classified:?}"
        );
    }
}
