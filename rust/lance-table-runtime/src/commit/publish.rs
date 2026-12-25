// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use futures::future::BoxFuture;
use lance_core::utils::backoff::Backoff;

use lance_core::utils::tracing::{AUDIT_MODE_DELETE, AUDIT_TYPE_TRANSACTION, TRACE_FILE_AUDIT};
use lance_core::{Error, Result};
use lance_io::storage::Path;
use lance_io::storage::Storage;
use lance_table::feature_flags::{
    apply_feature_flags, apply_index_minor_versions, apply_index_object_metadata_flag,
    validate_non_reusable_field_id_flags, validate_paired_feature_flags,
};
use lance_table::format::{
    IndexMetadata, Manifest, ManifestBuildConfig, pb,
    storage_contract::finalize_manifest_storage_version,
};
use lance_table::io::commit::{
    CommitError, CommitHandler, InitialManifestPublication, ManifestLocation, ManifestNamingScheme,
    ManifestWriter, write_manifest_file_to_path, write_staged_manifest_file_to_path,
};
use lance_table::io::manifest::read_manifest;
use lance_table::system_index::is_system_index;
use lance_table::transaction::Transaction;
use prost::Message;

use crate::blob::thresholds::validate_blob_threshold_metadata;
use crate::frag_reuse::{
    apply_frag_reuse_with_stable_row_ids_flag, validate_stable_row_id_fri_shape,
};
use crate::paths::TRANSACTIONS_DIR;
use crate::write::schema::validate_decimal32_and_decimal64;

use super::CommitHooks;
use super::conflict_resolver::AppendIdempotencyKey;

/// Read the raw protobuf transaction from a transaction file.
async fn read_transaction_file_pb(
    storage: &Storage,
    base_path: &Path,
    transaction_file: &str,
) -> Result<pb::Transaction> {
    let path = base_path
        .clone()
        .join(TRANSACTIONS_DIR)
        .join(transaction_file);
    let result = storage.read_object(&path).await?;
    let data = result.bytes().await?;
    Ok(pb::Transaction::decode(data)?)
}

/// Read the transaction data from a transaction file.
pub async fn read_transaction_file(
    storage: &Storage,
    base_path: &Path,
    transaction_file: &str,
) -> Result<Transaction> {
    read_transaction_file_pb(storage, base_path, transaction_file)
        .await?
        .try_into()
}

/// Best-effort delete of a transaction file that is no longer needed.
///
/// Logs a warning on failure rather than propagating the error, since the
/// primary operation has already failed and the orphaned file will eventually
/// be removed by GC.
///
/// Callers must only invoke this for attempts whose commit is confirmed to
/// have NOT landed (see [`verify_commit_outcome`]): a landed manifest
/// references its transaction file by path, so deleting it would corrupt the
/// version.
pub(super) async fn cleanup_transaction_file(
    storage: &Storage,
    base_path: &Path,
    transaction_file: &str,
) {
    if transaction_file.is_empty() {
        return;
    }
    let path = base_path
        .clone()
        .join(TRANSACTIONS_DIR)
        .join(transaction_file);
    match storage.delete(&path).await {
        Ok(()) => {
            tracing::info!(
                target: TRACE_FILE_AUDIT,
                mode = AUDIT_MODE_DELETE,
                r#type = AUDIT_TYPE_TRANSACTION,
                path = transaction_file,
            );
        }
        Err(e) => {
            log::warn!(
                "Failed to clean up orphaned transaction file '{}': {}",
                transaction_file,
                e
            );
        }
    }
}

/// Best-effort removal of files a shallow clone staged in the target before
/// its commit conclusively failed (the relocated FRI entry's spilled
/// `details.binpb`). Never called when the commit outcome is unknown: the
/// clone may have landed and still need them.
pub(super) async fn cleanup_spilled_clone_files(storage: &Storage, spilled_files: &[Path]) {
    for path in spilled_files {
        if let Err(e) = storage.delete(path).await {
            log::warn!("Failed to clean up staged clone file '{}': {}", path, e);
        }
    }
}

/// Who owns the manifest at a version, checked after a failed commit attempt.
#[derive(Debug)]
pub(super) enum CommitOutcome {
    /// The manifest at the version is the one this attempt wrote: the commit
    /// actually landed even though the store reported a failure (e.g. the
    /// response to a successful conditional PUT was lost and an internal
    /// retry surfaced "already exists").
    Ours {
        manifest: Box<Manifest>,
        location: ManifestLocation,
    },
    /// A manifest exists at the attempted key and belongs to another writer.
    /// Only a write-once handler guarantees that our outstanding write cannot replace it.
    Foreign { duplicate_append: bool },
    /// No manifest was visible at verification time. An outstanding write
    /// may still complete after this observation.
    Absent,
    /// The verification reads themselves kept failing; whether the commit
    /// landed cannot be determined. Callers must not run destructive cleanup
    /// in this state.
    Unknown,
}

/// Maximum verification read attempts in [`verify_commit_outcome`].
const COMMIT_VERIFICATION_ATTEMPTS: u32 = 3;

/// Determine whether a failed commit attempt actually landed, by comparing
/// the manifest at `version` with this attempt. A keyed append has a unique
/// transaction file, which identifies the attempt even if another writer
/// submitted the same transaction.
///
/// For unkeyed commits, compare the durable (protobuf) forms. The in-memory
/// [`Transaction`] can carry state that is intentionally not serialized (e.g.
/// the frag reuse payload attached to a rewrite).
///
/// Never returns an error. Read failures and non-definitive not-found results
/// are retried briefly, then collapse to [`CommitOutcome::Unknown`].
pub(super) async fn verify_commit_outcome(
    storage: &Storage,
    commit_handler: &dyn CommitHandler,
    base_path: &Path,
    version: u64,
    required_scheme: Option<ManifestNamingScheme>,
    transaction: &Transaction,
    keyed_append: Option<(AppendIdempotencyKey<'_>, &str)>,
) -> CommitOutcome {
    verify_commit_outcome_with_hooks(
        storage,
        commit_handler,
        base_path,
        version,
        required_scheme,
        transaction,
        keyed_append,
        CommitHooks::default(),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn verify_commit_outcome_with_hooks(
    storage: &Storage,
    commit_handler: &dyn CommitHandler,
    base_path: &Path,
    version: u64,
    required_scheme: Option<ManifestNamingScheme>,
    transaction: &Transaction,
    keyed_append: Option<(AppendIdempotencyKey<'_>, &str)>,
    hooks: CommitHooks<'_>,
) -> CommitOutcome {
    enum VerificationFailure {
        NotFound,
        Read(Error),
    }

    // Durable form of this attempt's transaction, matching what the commit
    // path serialized. The commit path already rejected anything that fails
    // to serialize, so this cannot fail in practice; stay conservative if it does.
    let Ok(transaction_pb) = pb::Transaction::try_from(transaction) else {
        return CommitOutcome::Unknown;
    };

    if let Some(hook) = hooks.lifecycle
        && let Some(result) = hook
            .read_commit_verification(storage, commit_handler, base_path, version)
            .await
    {
        return match result {
            Ok(Some(verified))
                if required_scheme
                    .is_none_or(|scheme| verified.location.naming_scheme == scheme)
                    && validate_paired_feature_flags(&verified.manifest).is_ok() =>
            {
                if verified.transaction.as_ref() == Some(&transaction_pb) {
                    CommitOutcome::Ours {
                        manifest: Box::new(verified.manifest),
                        location: verified.location,
                    }
                } else {
                    CommitOutcome::Foreign {
                        duplicate_append: false,
                    }
                }
            }
            Ok(None) if commit_handler.is_version_not_found_definitive() => CommitOutcome::Absent,
            _ => CommitOutcome::Unknown,
        };
    }

    let mut backoff = Backoff::default();
    let failure = loop {
        let failure = match try_read_manifest_at(storage, commit_handler, base_path, version).await
        {
            Ok(Some((manifest, location))) => {
                // Only a guarded first publication can rule out a pending write
                // at the other key before inspecting the winner there.
                if required_scheme.is_some_and(|scheme| location.naming_scheme != scheme)
                    || validate_paired_feature_flags(&manifest).is_err()
                {
                    return CommitOutcome::Unknown;
                }
                if keyed_append
                    .is_some_and(|(_, file)| manifest.transaction_file.as_deref() == Some(file))
                {
                    return CommitOutcome::Ours {
                        manifest: Box::new(manifest),
                        location,
                    };
                }
                match read_manifest_transaction(storage, base_path, &manifest, &location).await {
                    Ok(Some(committed_transaction)) => {
                        return if keyed_append.is_none() && committed_transaction == transaction_pb
                        {
                            CommitOutcome::Ours {
                                manifest: Box::new(manifest),
                                location,
                            }
                        } else {
                            let duplicate_append = keyed_append.is_some_and(|(key, _)| {
                                matches!(
                                    committed_transaction.operation,
                                    Some(pb::transaction::Operation::Append(_))
                                ) && key.matches_properties(
                                    &committed_transaction.transaction_properties,
                                )
                            });
                            CommitOutcome::Foreign { duplicate_append }
                        };
                    }
                    Ok(None) => {
                        return CommitOutcome::Foreign {
                            duplicate_append: false,
                        };
                    }
                    Err(error) => VerificationFailure::Read(error),
                }
            }
            Ok(None) if commit_handler.is_version_not_found_definitive() => {
                return CommitOutcome::Absent;
            }
            Ok(None) => VerificationFailure::NotFound,
            Err(error) => VerificationFailure::Read(error),
        };

        if backoff.attempt() + 1 >= COMMIT_VERIFICATION_ATTEMPTS {
            break failure;
        }
        tokio::time::sleep(backoff.next_backoff()).await;
    };

    match failure {
        VerificationFailure::NotFound => {
            log::warn!(
                "The manifest for version {} was not visible after {} commit verification \
                 attempts, and the commit handler does not guarantee definitive not-found \
                 results; treating the commit status as unknown",
                version,
                COMMIT_VERIFICATION_ATTEMPTS
            );
            CommitOutcome::Unknown
        }
        VerificationFailure::Read(error) => {
            log::warn!(
                "Could not verify the outcome of the commit attempt for version {} after {} \
                 tries; treating the commit status as unknown: {}",
                version,
                COMMIT_VERIFICATION_ATTEMPTS,
                error
            );
            CommitOutcome::Unknown
        }
    }
}

async fn read_manifest_transaction(
    storage: &Storage,
    base_path: &Path,
    manifest: &Manifest,
    location: &ManifestLocation,
) -> Result<Option<pb::Transaction>> {
    if let Some(position) = manifest.transaction_section {
        let reader = if let Some(size) = location.size {
            storage.open_with_size_u64(&location.path, size).await?
        } else {
            storage.open(&location.path).await?
        };
        let transaction: pb::Transaction =
            lance_io::utils::read_message(reader.as_ref(), position).await?;
        Ok(Some(transaction))
    } else if let Some(transaction_file) = manifest.transaction_file.as_deref() {
        read_transaction_file_pb(storage, base_path, transaction_file)
            .await
            .map(Some)
    } else {
        Ok(None)
    }
}

/// Read the manifest at `version`, distinguishing "no such version"
/// (`Ok(None)`) from transient read failures (`Err`).
async fn try_read_manifest_at(
    storage: &Storage,
    commit_handler: &dyn CommitHandler,
    base_path: &Path,
    version: u64,
) -> Result<Option<(Manifest, ManifestLocation)>> {
    let location = match commit_handler
        .resolve_version_location(base_path, version, storage)
        .await
    {
        Ok(location) => location,
        Err(Error::NotFound { .. }) => return Ok(None),
        Err(e) => return Err(e),
    };
    match read_manifest(storage, &location.path, location.size).await {
        Ok(manifest) => Ok(Some((manifest, location))),
        Err(Error::NotFound { .. }) => Ok(None),
        Err(e) => Err(e),
    }
}

/// Write a transaction to a file and return the relative path.
///
/// Each call writes a new file. The same transaction can be submitted more
/// than once, and a failed attempt deletes its file, so sharing a name would
/// let it delete a committed version's transaction record.
pub async fn write_transaction_file(
    storage: &Storage,
    base_path: &Path,
    transaction: &pb::Transaction,
) -> Result<String> {
    let file_name = new_transaction_file_name(transaction);
    put_transaction_file(storage, base_path, &file_name, transaction, None).await?;
    Ok(file_name)
}

/// A fresh name for a transaction file, unique to this call for the reason
/// given on [`write_transaction_file`].
pub(super) fn new_transaction_file_name(transaction: &pb::Transaction) -> String {
    format!("{}-{}.txn", transaction.read_version, uuid::Uuid::new_v4())
}

pub(super) async fn put_transaction_file(
    storage: &Storage,
    base_path: &Path,
    file_name: &str,
    transaction: &pb::Transaction,
    lifecycle: Option<&dyn super::CommitLifecycleHook>,
) -> Result<()> {
    let path = base_path.clone().join(TRANSACTIONS_DIR).join(file_name);
    if let Some(hook) = lifecycle
        && let Some(result) = hook
            .write_transaction_sidecar(storage, &path, transaction)
            .await
    {
        return result;
    }
    storage.put(&path, &transaction.encode_to_vec()).await?;
    Ok(())
}

/// Transactions serialized above this size are not inlined into the manifest.
#[cfg(not(test))]
pub const MAX_INLINE_TRANSACTION_BYTES: usize = 20 * 1024 * 1024;
/// Smaller threshold for unit tests so spill coverage does not need
/// multi-megabyte payloads.
#[cfg(test)]
pub const MAX_INLINE_TRANSACTION_BYTES: usize = 64 * 1024;

/// Commit a manifest file and create a copy at the latest manifest path.
///
/// The commit handler is called through [`CommitHandler::commit`], so it is
/// not told which transaction is published. Lance's own commit paths call
/// [`CommitHandler::commit_with_transaction_id`] instead.
#[allow(clippy::too_many_arguments)]
pub async fn write_manifest_file(
    storage: &Storage,
    commit_handler: &dyn CommitHandler,
    base_path: &Path,
    manifest: &mut Manifest,
    indices: Option<Vec<IndexMetadata>>,
    config: &ManifestBuildConfig,
    naming_scheme: ManifestNamingScheme,
    transaction: Option<lance_table::format::Transaction>,
    may_change_schema: bool,
    hooks: CommitHooks<'_>,
) -> std::result::Result<ManifestLocation, CommitError> {
    publish_manifest(
        storage,
        commit_handler,
        base_path,
        manifest,
        indices,
        config,
        naming_scheme,
        transaction,
        None,
        || {
            crate::TableStorage::simple(
                std::sync::Arc::new(storage.clone()),
                base_path.clone(),
                base_path.to_string(),
            )
        },
        None,
        may_change_schema,
        hooks,
        None,
    )
    .await
}

/// [`write_manifest_file`] for a publication attempt of `attempted`, whose
/// uuid and read version reach the handler through
/// [`CommitHandler::commit_with_transaction_id`] whether or not `transaction`
/// carries an inline copy.
/// Sets `submitted` only after the manifest has passed local validation.
#[allow(clippy::too_many_arguments)]
pub(super) async fn write_manifest_file_for_transaction(
    table_storage: impl FnOnce() -> crate::TableStorage,
    storage: &Storage,
    commit_handler: &dyn CommitHandler,
    base_path: &Path,
    manifest: &mut Manifest,
    prev_manifest: Option<&Manifest>,
    indices: Option<Vec<IndexMetadata>>,
    config: &ManifestBuildConfig,
    naming_scheme: ManifestNamingScheme,
    transaction: Option<lance_table::format::Transaction>,
    attempted: &Transaction,
    submitted: &mut bool,
    initial_publication: Option<&mut InitialManifestPublication>,
    may_change_schema: bool,
    hooks: CommitHooks<'_>,
) -> std::result::Result<ManifestLocation, CommitError> {
    publish_manifest(
        storage,
        commit_handler,
        base_path,
        manifest,
        indices,
        config,
        naming_scheme,
        transaction,
        prev_manifest,
        table_storage,
        Some((attempted, submitted, initial_publication)),
        may_change_schema,
        hooks,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn write_manifest_file_for_transaction_with_barrier(
    table_storage: impl FnOnce() -> crate::TableStorage,
    storage: &Storage,
    commit_handler: &dyn CommitHandler,
    base_path: &Path,
    manifest: &mut Manifest,
    prev_manifest: Option<&Manifest>,
    indices: Option<Vec<IndexMetadata>>,
    config: &ManifestBuildConfig,
    naming_scheme: ManifestNamingScheme,
    transaction: Option<lance_table::format::Transaction>,
    attempted: &Transaction,
    submitted: &mut bool,
    initial_publication: Option<&mut InitialManifestPublication>,
    may_change_schema: bool,
    hooks: CommitHooks<'_>,
    durability_barrier: Option<BoxFuture<'static, Result<()>>>,
) -> std::result::Result<ManifestLocation, CommitError> {
    publish_manifest(
        storage,
        commit_handler,
        base_path,
        manifest,
        indices,
        config,
        naming_scheme,
        transaction,
        prev_manifest,
        table_storage,
        Some((attempted, submitted, initial_publication)),
        may_change_schema,
        hooks,
        durability_barrier,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn publish_manifest(
    storage: &Storage,
    commit_handler: &dyn CommitHandler,
    base_path: &Path,
    manifest: &mut Manifest,
    mut indices: Option<Vec<IndexMetadata>>,
    config: &ManifestBuildConfig,
    naming_scheme: ManifestNamingScheme,
    transaction: Option<lance_table::format::Transaction>,
    prev_manifest: Option<&Manifest>,
    table_storage: impl FnOnce() -> crate::TableStorage,
    attempted: Option<(
        &Transaction,
        &mut bool,
        Option<&mut InitialManifestPublication>,
    )>,
    may_change_schema: bool,
    hooks: CommitHooks<'_>,
    durability_barrier: Option<BoxFuture<'static, Result<()>>>,
) -> std::result::Result<ManifestLocation, CommitError> {
    manifest.update_max_field_id();
    validate_paired_feature_flags(manifest)?;
    if let Some(indices) = &indices {
        lance_table::system_index::frag_reuse::metadata::validate_flags(manifest, indices)?;
    }
    // Every manifest write funnels through here, including restore and clone,
    // which rebuild a manifest from a stored one rather than from an Arrow
    // schema. Validate names and primary keys at this boundary so all write
    // paths enforce them.
    //
    // Only for transactions that can change the schema. Released versions could
    // install a key on a nullable column through the metadata path, and
    // validating every write would make such a table read-only on upgrade --
    // including through the delete that removes the offending rows, which is
    // the first step of repairing it. A repair still has to pass: it changes
    // the schema, and the schema it produces is valid.
    //
    // The caller classifies the operation, rather than this reading it off
    // `transaction`, which is None whenever the encoded bytes were too large
    // to inline. Deriving it here would make the verdict depend on payload
    // size, so the same operation would be exempt while small and validated
    // once it spilled -- and a MemWAL table spills routinely, since its
    // transactions carry mem-table state.
    if may_change_schema {
        manifest
            .schema
            .validate_writable()
            .map_err(CommitError::OtherError)?;
        manifest
            .schema
            .verify_primary_key()
            .map_err(CommitError::OtherError)?;
        validate_blob_threshold_metadata(&manifest.schema).map_err(CommitError::OtherError)?;
    }
    if config.auto_set_feature_flags() {
        // build_manifest may have already set FLAG_STABLE_ROW_IDS on the manifest.
        // Preserve it here so this second apply_feature_flags call does not clear it
        // when config.use_stable_row_ids() is false (the ManifestBuildConfig default).
        let use_stable_row_ids = config.use_stable_row_ids() || manifest.uses_stable_row_ids();
        apply_feature_flags(
            manifest,
            use_stable_row_ids,
            config.disable_transaction_file(),
        )?;
        // Here as well as in `build_manifest`: the clone and restore paths reach
        // this write with their index section but without a build, and a clone
        // starts from a masked writer word.
        apply_index_object_metadata_flag(manifest, indices.as_deref().unwrap_or_default());
        // `apply_feature_flags` carries an activated flag; nothing here opts in.
        apply_index_minor_versions(manifest, indices.as_deref_mut().unwrap_or_default(), false);
    }
    // Restore and clone bypass build_manifest and may copy an older snapshot
    // that predates the writer fence.
    if let Some(indices) = &indices {
        let uses_stable_row_ids = manifest.uses_stable_row_ids();
        for index in indices {
            index
                .validate_local_fragment_aliases_for_manifest(uses_stable_row_ids)
                .map_err(CommitError::OtherError)?;
        }
        lance_table::feature_flags::apply_row_addr_index_feature_flag(manifest, indices);
        lance_table::feature_flags::apply_local_fragment_alias_flag(manifest, indices);
    }
    // The schema spec requires both bits on every commit whose schema holds such
    // a field, so this runs even when the caller skips the flag recomputation.
    lance_table::feature_flags::apply_decimal32_and_decimal64_feature_flag(manifest);
    // After the flag reset, so it judges the flags being published. Here rather
    // than in `build_manifest`, which restore and clone bypass.
    let index_metadata = indices.as_deref().unwrap_or_default();
    // The final index section determines this compatibility fence even when
    // the caller supplies the other manifest feature flags.
    apply_frag_reuse_with_stable_row_ids_flag(manifest, index_metadata);
    if validate_stable_row_id_fri_shape(manifest, index_metadata)? {
        if let Some(hook) = hooks.index {
            hook.validate_stable_row_id_indices(manifest, index_metadata)?;
        } else if index_metadata.iter().any(|index| !is_system_index(index)) {
            return Err(Error::not_supported(
                "Cannot verify user indices on a stable-row-id table with fragment reuse without a commit index hook",
            ).into());
        }
    }
    lance_table::feature_flags::validate_data_overlay_files(manifest)?;
    if !manifest.base_paths.is_empty()
        && manifest
            .schema
            .fields_pre_order()
            .any(|field| field.is_blob_v2())
    {
        Box::pin(crate::blob::managed::validate_commit_bases(
            table_storage(),
            manifest,
            prev_manifest,
        ))
        .await?;
    }

    validate_non_reusable_field_id_flags(manifest).map_err(CommitError::OtherError)?;
    finalize_manifest_storage_version(manifest)?;
    // Adding an all-null column writes no data file, so no file writer checks it.
    // This runs after finalizing, which can raise a legacy default to the files'
    // version, so it checks the version being published.
    if may_change_schema {
        validate_decimal32_and_decimal64(
            &manifest.schema,
            manifest.data_storage_format.lance_file_format(),
        )
        .map_err(CommitError::OtherError)?;
    }
    // After the user-facing check above, so a schema change on an older version
    // still reports the caller's mistake rather than a corrupt manifest.
    lance_table::feature_flags::validate_decimal32_and_decimal64_manifest(manifest)
        .map_err(CommitError::OtherError)?;

    manifest.set_timestamp(
        config
            .timestamp_nanos()
            .unwrap_or_else(|| hooks.timestamp_nanos()),
    );

    manifest.update_max_fragment_id();

    let staged_write = hooks
        .lifecycle
        .and_then(|hook| hook.staged_manifest_write());
    if staged_write.is_some() && !commit_handler.supports_bounded_local_manifest_publication() {
        return Err(Error::not_supported(
            "the commit handler does not support staged local manifest publication",
        )
        .into());
    }
    let staged_storage = staged_write.map(|write| storage.with_staged_manifest_write(write));
    let storage = staged_storage.as_ref().unwrap_or(storage);
    let writer: ManifestWriter = if staged_storage.is_some() {
        write_staged_manifest_file_to_path
    } else {
        write_manifest_file_to_path
    };

    match attempted {
        Some((attempted, submitted, Some(initial_publication))) => {
            if let Some(barrier) = durability_barrier {
                barrier.await.map_err(CommitError::OtherError)?;
            }
            *submitted = true;
            commit_handler
                .commit_new_history(
                    manifest,
                    indices,
                    base_path,
                    storage,
                    writer,
                    naming_scheme,
                    transaction,
                    &attempted.uuid,
                    attempted.read_version,
                    initial_publication,
                    hooks.lifecycle.and_then(|hook| hook.initial_history_lock()),
                )
                .await
        }
        Some((attempted, submitted, None)) => {
            let result = if let Some(barrier) = durability_barrier {
                let barrier_failed = Arc::new(AtomicBool::new(false));
                let barrier_failed_flag = barrier_failed.clone();
                let wrapped_barrier: BoxFuture<'static, Result<()>> = Box::pin(async move {
                    let res = barrier.await;
                    if res.is_err() {
                        barrier_failed_flag.store(true, Ordering::Release);
                    }
                    res
                });
                let res = commit_handler
                    .commit_with_barrier(
                        manifest,
                        indices,
                        base_path,
                        storage,
                        writer,
                        naming_scheme,
                        transaction,
                        &attempted.uuid,
                        attempted.read_version,
                        wrapped_barrier,
                    )
                    .await;
                if !barrier_failed.load(Ordering::Acquire) {
                    *submitted = true;
                }
                res
            } else {
                if staged_storage.is_none() {
                    if let Some(hook) = hooks.lifecycle {
                        hook.before_manifest_publication();
                    }
                    *submitted = true;
                }
                commit_handler
                    .commit_with_transaction_id(
                        manifest,
                        indices,
                        base_path,
                        storage,
                        writer,
                        naming_scheme,
                        transaction,
                        &attempted.uuid,
                        attempted.read_version,
                    )
                    .await
            };
            if let Some(write) = storage.staged_manifest_write() {
                *submitted = write.is_dispatched();
                if !*submitted && result.is_ok() {
                    return Err(Error::internal(
                        "commit handler reported success before dispatching the final manifest link",
                    )
                    .into());
                }
            }
            result
        }
        None => {
            if let Some(barrier) = durability_barrier {
                barrier.await.map_err(CommitError::OtherError)?;
            }
            commit_handler
                .commit(
                    manifest,
                    indices,
                    base_path,
                    storage,
                    writer,
                    naming_scheme,
                    transaction,
                )
                .await
        }
    }
}
