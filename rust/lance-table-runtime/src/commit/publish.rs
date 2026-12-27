// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use futures::future::BoxFuture;
use lance_core::utils::backoff::Backoff;

use lance_core::utils::tracing::{AUDIT_MODE_DELETE, AUDIT_TYPE_TRANSACTION, TRACE_FILE_AUDIT};
use lance_core::{Error, Result};
use lance_io::storage::Path;
use lance_io::storage::Storage;
use lance_table::feature_flags::{
    FLAG_COLUMN_GROUP_LAYOUT, apply_feature_flags, apply_index_minor_versions,
    apply_index_object_metadata_flag, ensure_can_read_manifest,
    validate_non_reusable_field_id_flags, validate_paired_feature_flags,
};
use lance_table::format::column_manifest::field_contains_blob;
use lance_table::format::{
    BasePath, ColumnGroupDefinition, ColumnGroupSplit, ColumnManifest, ColumnManifestRef,
    DEFAULT_COLUMN_GROUP_PACK_SIZE, IndexMetadata, Manifest, ManifestBuildConfig,
    file_top_level_fields, pb, storage_contract::finalize_manifest_storage_version,
    top_level_owner_map,
};
use lance_table::io::column_manifest::{
    column_manifest_path, read_column_manifest_checked, resolve_column_manifest_path,
    write_column_manifest,
};
use lance_table::io::commit::{
    CommitError, CommitHandler, InitialManifestPublication, ManifestLocation, ManifestNamingScheme,
    write_manifest_file_to_path,
};
use lance_table::io::manifest::{
    GroupManifestResolver, merge_group_index_listing, read_manifest_with_groups_on_bases,
};
use lance_table::system_index::is_system_index;
use lance_table::transaction::Transaction;
use prost::Message;
use uuid::Uuid;

use super::artifacts::BaseArtifactPath;
use crate::TableStorage;
use crate::blob::thresholds::validate_blob_threshold_metadata;
use crate::caches::{ColumnManifestKey, DSMetadataCache};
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
// The verification path receives the commit attempt as separate handles;
// folding them into a struct would only move the list to the callers.
#[allow(clippy::too_many_arguments)]
pub(super) async fn verify_commit_outcome(
    storage: &Storage,
    commit_handler: &dyn CommitHandler,
    base_path: &Path,
    version: u64,
    required_scheme: Option<ManifestNamingScheme>,
    transaction: &Transaction,
    keyed_append: Option<(AppendIdempotencyKey<'_>, &str)>,
    resolver: &dyn GroupManifestResolver,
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

    let mut backoff = Backoff::default();
    let failure = loop {
        let failure =
            match try_read_manifest_at(storage, commit_handler, base_path, version, resolver).await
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
                    match read_manifest_transaction(storage, base_path, &manifest, &location).await
                    {
                        Ok(Some(committed_transaction)) => {
                            return if keyed_append.is_none()
                                && committed_transaction == transaction_pb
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
    resolver: &dyn GroupManifestResolver,
) -> Result<Option<(Manifest, ManifestLocation)>> {
    let location = match commit_handler
        .resolve_version_location(base_path, version, storage)
        .await
    {
        Ok(location) => location,
        Err(Error::NotFound { .. }) => return Ok(None),
        Err(e) => return Err(e),
    };
    match read_manifest_with_groups_on_bases(
        storage,
        &location.path,
        base_path,
        location.size,
        resolver,
    )
    .await
    {
        Ok(read) => Ok(Some((read.manifest, location))),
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
    put_transaction_file(storage, base_path, &file_name, transaction).await?;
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
) -> Result<()> {
    let path = base_path.clone().join(TRANSACTIONS_DIR).join(file_name);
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
    Box::pin(publish_manifest(
        storage,
        commit_handler,
        base_path,
        manifest,
        indices,
        // The public helper has no separate live-index list: when it supplies
        // an index section, that list is the live set; `None` leaves the
        // inherited group ownership alone.
        None,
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
        None,
        hooks,
        None,
        None,
    ))
    .await
}

/// [`write_manifest_file`] for a publication attempt of `attempted`, whose
/// uuid and read version reach the handler through
/// [`CommitHandler::commit_with_transaction_id`] whether or not `transaction`
/// carries an inline copy.
/// Sets `submitted` only after the manifest has passed local validation.
/// Content-addressed column-group objects this attempt creates are recorded in
/// `written_group_objects` so the caller can reclaim them when publication is
/// confirmed not to have landed.
#[allow(clippy::too_many_arguments)]
pub(super) async fn write_manifest_file_for_transaction(
    table_storage: impl FnOnce() -> crate::TableStorage,
    storage: &Storage,
    commit_handler: &dyn CommitHandler,
    base_path: &Path,
    manifest: &mut Manifest,
    prev_manifest: Option<&Manifest>,
    indices: Option<Vec<IndexMetadata>>,
    live_index_uuids: Option<HashSet<Uuid>>,
    config: &ManifestBuildConfig,
    naming_scheme: ManifestNamingScheme,
    transaction: Option<lance_table::format::Transaction>,
    attempted: &Transaction,
    submitted: &mut bool,
    initial_publication: Option<&mut InitialManifestPublication>,
    may_change_schema: bool,
    group_manifest_cache: Option<&DSMetadataCache>,
    hooks: CommitHooks<'_>,
    written_group_objects: Option<&mut Vec<BaseArtifactPath>>,
) -> std::result::Result<ManifestLocation, CommitError> {
    Box::pin(publish_manifest(
        storage,
        commit_handler,
        base_path,
        manifest,
        indices,
        live_index_uuids,
        config,
        naming_scheme,
        transaction,
        prev_manifest,
        table_storage,
        Some((attempted, submitted, initial_publication)),
        may_change_schema,
        group_manifest_cache,
        hooks,
        None,
        written_group_objects,
    ))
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
    live_index_uuids: Option<HashSet<Uuid>>,
    config: &ManifestBuildConfig,
    naming_scheme: ManifestNamingScheme,
    transaction: Option<lance_table::format::Transaction>,
    attempted: &Transaction,
    submitted: &mut bool,
    initial_publication: Option<&mut InitialManifestPublication>,
    may_change_schema: bool,
    group_manifest_cache: Option<&DSMetadataCache>,
    hooks: CommitHooks<'_>,
    durability_barrier: Option<BoxFuture<'static, Result<()>>>,
    written_group_objects: &mut Vec<BaseArtifactPath>,
) -> std::result::Result<ManifestLocation, CommitError> {
    Box::pin(publish_manifest(
        storage,
        commit_handler,
        base_path,
        manifest,
        indices,
        live_index_uuids,
        config,
        naming_scheme,
        transaction,
        prev_manifest,
        table_storage,
        Some((attempted, submitted, initial_publication)),
        may_change_schema,
        group_manifest_cache,
        hooks,
        durability_barrier,
        Some(written_group_objects),
    ))
    .await
}

/// The UUIDs of index segments a `CreateIndex` operation explicitly removed.
///
/// `attempted` always carries the complete (rebased) transaction, including
/// when the transaction was spilled to a transaction file and the inline
/// `transaction` copy is therefore absent. The inline copy is only a fallback
/// for legacy direct-write callers.
fn removed_index_uuids(
    attempted: Option<&Transaction>,
    inline: Option<&lance_table::format::Transaction>,
) -> HashSet<Uuid> {
    match attempted {
        Some(transaction) => match &transaction.operation {
            lance_table::transaction::Operation::CreateIndex {
                removed_indices, ..
            } => removed_indices.iter().map(|index| index.uuid).collect(),
            _ => HashSet::new(),
        },
        None => inline
            .and_then(|transaction| transaction.as_pb().operation.as_ref())
            .and_then(|operation| match operation {
                lance_table::format::pb::transaction::Operation::CreateIndex(create) => {
                    Some(create.removed_indices.iter())
                }
                _ => None,
            })
            .map(|removed| {
                removed
                    .filter_map(|index| {
                        index
                            .uuid
                            .as_ref()
                            .and_then(|uuid| Uuid::from_slice(&uuid.uuid).ok())
                    })
                    .collect()
            })
            .unwrap_or_default(),
    }
}

/// Read the index metadata owned by the previous group manifests. It is not in
/// the root index section, so a commit has to carry it forward explicitly.
///
/// This compatibility entry point has no storage-authority context; it resolves
/// groups through a bare primary store. Commit paths use
/// [`read_group_indices_for_commit_with_storage`] so groups on an external base
/// are read through the base's authorized binding.
pub async fn read_group_indices_for_commit(
    storage: &Storage,
    base: &Path,
    manifest: &Manifest,
    group_manifest_cache: Option<&DSMetadataCache>,
) -> Result<HashMap<u32, Vec<IndexMetadata>>> {
    let table_storage =
        TableStorage::simple(Arc::new(storage.clone()), base.clone(), base.to_string());
    read_group_indices_for_commit_with_storage(&table_storage, manifest, group_manifest_cache).await
}

/// Read the index metadata owned by the previous group manifests, resolving
/// each group object on its registered base through `storage`.
pub async fn read_group_indices_for_commit_with_storage(
    storage: &TableStorage,
    manifest: &Manifest,
    group_manifest_cache: Option<&DSMetadataCache>,
) -> Result<HashMap<u32, Vec<IndexMetadata>>> {
    // The per-ref hint is the only signal now that the separate group-index
    // flag is retired: `Some(false)` proves a group owns no index metadata,
    // while `None` (unknown) is treated conservatively and opened. Avoid
    // opening every group manifest when all hints say there is nothing to
    // carry forward.
    if manifest
        .column_manifests
        .iter()
        .all(|reference| reference.has_indices == Some(false))
    {
        return Ok(HashMap::new());
    }
    // The group's data base comes from its definition: the reference only
    // carries the object path/size relative to that base.
    let definitions = manifest.effective_column_groups()?;
    let base_by_group: HashMap<u32, Option<u32>> = definitions
        .iter()
        .map(|definition| (definition.group_id, definition.base_id))
        .collect();
    // The column-group objects form one segment namespace: collecting them
    // through the shared listing helper makes a repeated UUID fail closed
    // (naming the UUID and both entries) instead of silently dropping one group
    // entry from `previous`. The legacy layout keeps its unchanged behavior.
    let column_group_layout = manifest.has_column_groups();
    let mut previous = HashMap::new();
    let mut carried_listing = Vec::new();
    for reference in &manifest.column_manifests {
        if reference.manifest_path.is_empty() || reference.has_indices == Some(false) {
            continue;
        }
        let base_id = base_by_group
            .get(&reference.group_id)
            .copied()
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "column group {} has no definition to resolve its data base",
                    reference.group_id
                ))
            })?;
        let cached = if let Some(cache) = group_manifest_cache {
            let key = ColumnManifestKey {
                path: &reference.manifest_path,
                base_id,
            };
            cache
                .get_with_key(&key)
                .await
                .filter(|group| group.group_id == reference.group_id)
        } else {
            None
        };
        let group = if let Some(group) = cached {
            group
        } else {
            let (store, path) = storage
                .group_manifest_location_for_base(manifest, reference, base_id)
                .await?;
            Arc::new(
                read_column_manifest_checked(
                    store.as_ref(),
                    &path,
                    &reference.manifest_path,
                    reference.manifest_size,
                )
                .await?,
            )
        };
        if !group.indices.is_empty() {
            if column_group_layout {
                // A mirror is only allowed between the root index section and a
                // group object, and this reader sees group objects alone; within
                // and across groups a repeated UUID is corruption.
                merge_group_index_listing(&mut carried_listing, 0, &group.indices)?;
            }
            previous.insert(reference.group_id, group.indices.clone());
        }
    }
    Ok(previous)
}

/// Render a group data base for diagnostics.
fn describe_group_base(base_id: Option<u32>) -> String {
    match base_id {
        Some(base_id) => format!("base {base_id}"),
        None => "the dataset root".to_string(),
    }
}

/// The data base each group of `manifest` declares, keyed by group id.
fn definition_bases(manifest: &Manifest) -> HashMap<u32, Option<u32>> {
    manifest
        .column_groups
        .iter()
        .map(|definition| (definition.group_id, definition.base_id))
        .collect()
}

/// Whether a logical index is root/global or owned by one group.
#[derive(Clone, Copy)]
enum LogicalOwner {
    Global,
    Group { group_id: u32, base_id: Option<u32> },
}

/// Validate the explicit ownership of the live index list against the group
/// definitions and the registered bases.
///
/// Ownership is explicit: an index is group-owned only when
/// `IndexMetadata.column_group_id` names a definition; it is never inferred
/// from `base_id` or `fields`. Every segment of a group-owned logical index
/// must share one owner and one base, while root/global segments keep the
/// upstream per-segment base freedom. A group-owned index may live at the
/// dataset root only for a root group, for the Q4 intermediate version between
/// a root group's data commit and its index relocation commit, or on restore of
/// such an intermediate version.
fn validate_index_ownership(
    indices: &[IndexMetadata],
    definitions: &[ColumnGroupDefinition],
    base_paths: &HashMap<u32, BasePath>,
    is_restore: bool,
    previous_definition_bases: &HashMap<u32, Option<u32>>,
) -> Result<()> {
    let definitions_by_id: HashMap<u32, &ColumnGroupDefinition> = definitions
        .iter()
        .map(|definition| (definition.group_id, definition))
        .collect();
    let mut owners: HashMap<&str, LogicalOwner> = HashMap::new();
    for index in indices {
        if let Some(base_id) = index.base_id {
            let Some(base) = base_paths.get(&base_id) else {
                return Err(Error::invalid_input(format!(
                    "index '{}' (segment {}) is placed on base id {base_id}, which is not \
                     registered in base_paths",
                    index.name, index.uuid
                )));
            };
            if let (Some(group_id), true) = (index.column_group_id, base.is_dataset_root) {
                return Err(Error::invalid_input(format!(
                    "column-group owned index '{}' (segment {}, group {group_id}) targets base \
                     {base_id} at '{}', a dataset-root-layout (is_dataset_root=true) base; \
                     group-owned index files may only live at the dataset root or on a false base",
                    index.name, index.uuid, base.path
                )));
            }
        }
        match index.column_group_id {
            Some(group_id) => {
                let Some(definition) = definitions_by_id.get(&group_id) else {
                    return Err(Error::invalid_input(format!(
                        "index '{}' (segment {}) is owned by column group {group_id}, which has \
                         no column-group definition in the split root",
                        index.name, index.uuid
                    )));
                };
                if index.base_id.is_none() && definition.base_id.is_some() {
                    // A root group keeps its co-located index at the root only
                    // between its Q4 data commit and its index relocation
                    // commit. A restore may reinstate that intermediate
                    // version; otherwise the previous definition had to be a
                    // root group.
                    let from_root_group = !is_restore
                        && previous_definition_bases
                            .get(&group_id)
                            .is_some_and(Option::is_none);
                    if !is_restore && !from_root_group {
                        return Err(Error::invalid_input(format!(
                            "column-group owned index '{}' (segment {}) is stored at the dataset \
                             root, but group {group_id} has data base {}; only a root group's Q4 \
                             intermediate version may keep a co-located index at the root",
                            index.name,
                            index.uuid,
                            describe_group_base(definition.base_id)
                        )));
                    }
                }
                match owners.get(index.name.as_str()).copied() {
                    Some(LogicalOwner::Group {
                        group_id: existing_group,
                        base_id: existing_base,
                    }) => {
                        if existing_group != group_id || existing_base != index.base_id {
                            return Err(Error::invalid_input(format!(
                                "logical index '{}' mixes column-group ownership or bases: \
                                 group {existing_group} on {} and group {group_id} on {}; every \
                                 segment of a group-owned logical index must share one owner and \
                                 one base",
                                index.name,
                                describe_group_base(existing_base),
                                describe_group_base(index.base_id)
                            )));
                        }
                    }
                    Some(LogicalOwner::Global) => {
                        return Err(Error::invalid_input(format!(
                            "logical index '{}' mixes root/global segments with a segment owned by \
                             column group {group_id}",
                            index.name
                        )));
                    }
                    None => {
                        owners.insert(
                            index.name.as_str(),
                            LogicalOwner::Group {
                                group_id,
                                base_id: index.base_id,
                            },
                        );
                    }
                }
            }
            None => match owners.get(index.name.as_str()).copied() {
                Some(LogicalOwner::Group { group_id, .. }) => {
                    return Err(Error::invalid_input(format!(
                        "logical index '{}' mixes root/global segments with a segment owned by \
                         column group {group_id}",
                        index.name
                    )));
                }
                Some(LogicalOwner::Global) => {}
                None => {
                    owners.insert(index.name.as_str(), LogicalOwner::Global);
                }
            },
        }
    }
    Ok(())
}

/// Validate I5/I6 data placement on a B-layout manifest after the storage
/// split assigned every file either to a group object (`groups`) or to the
/// root manifest (`root`).
///
/// Group data may only live on its group's base, ungrouped data only at the
/// root (a restore onto a legacy snapshot may reinstate ungrouped data on a
/// registered false base), a false base may not hold a cross-group file, and
/// no data, overlay or non-inline deletion file may live on a
/// dataset-root-layout (`is_dataset_root=true`) base. Files with tombstoned or
/// hidden row-lineage slots are left at the root where they already live.
fn validate_group_data_placement(
    root: &Manifest,
    groups: &[ColumnManifest],
    allow_ungrouped_on_false_base: bool,
) -> Result<()> {
    let definitions = &root.column_groups;
    let fields_by_id: HashMap<i32, &lance_core::datatypes::Field> = root
        .schema
        .fields_pre_order()
        .map(|field| (field.id, field))
        .collect();
    let definitions_by_id: HashMap<u32, &ColumnGroupDefinition> = definitions
        .iter()
        .map(|definition| (definition.group_id, definition))
        .collect();
    let base_by_group: HashMap<u32, Option<u32>> = definitions
        .iter()
        .map(|definition| (definition.group_id, definition.base_id))
        .collect();
    for definition in definitions {
        let Some(base_id) = definition.base_id else {
            continue;
        };
        let Some(base) = root.base_paths.get(&base_id) else {
            return Err(Error::invalid_input(format!(
                "column group {} names base {base_id}, which is not registered in base_paths",
                definition.group_id
            )));
        };
        if base.is_dataset_root {
            return Err(Error::invalid_input(format!(
                "column group {} uses base {base_id} at '{}', a dataset-root-layout \
                 (is_dataset_root=true) base; the column-group layout only allows the dataset \
                 root or a registered is_dataset_root=false base as a group's data base",
                definition.group_id, base.path
            )));
        }
        for field_id in &definition.field_ids {
            let Some(field) = fields_by_id.get(field_id).copied() else {
                continue;
            };
            if field_contains_blob(field) {
                return Err(Error::invalid_input(format!(
                    "column group {} places blob field '{}' on {}; blob v2 sidecars and managed \
                     blobs stay at the dataset root, so a group with blob fields must use the \
                     root base",
                    definition.group_id,
                    field.name,
                    describe_group_base(definition.base_id)
                )));
            }
        }
    }
    let owners = top_level_owner_map(&root.schema.fields);
    let field_group: HashMap<i32, u32> = definitions
        .iter()
        .flat_map(|definition| {
            definition
                .field_ids
                .iter()
                .map(move |field_id| (*field_id, definition.group_id))
        })
        .collect();
    for group in groups {
        let Some(definition) = definitions_by_id.get(&group.group_id).copied() else {
            return Err(Error::invalid_input(format!(
                "column-group manifest {} has no definition in the root",
                group.group_id
            )));
        };
        for fragment in &group.fragments {
            for file in &fragment.files {
                if file.base_id != definition.base_id {
                    return Err(Error::invalid_input(format!(
                        "column-group manifest {} carries data file '{}' on {}, but its \
                         definition places the group on {}; group data files must live on their \
                         group's base",
                        group.group_id,
                        file.path,
                        describe_group_base(file.base_id),
                        describe_group_base(definition.base_id)
                    )));
                }
                if let Some(tops) = file_top_level_fields(file, &owners) {
                    for top in tops {
                        if field_group.get(&top) != Some(&group.group_id) {
                            return Err(Error::invalid_input(format!(
                                "column-group manifest {} carries data file '{}' covering field \
                                 {top}, which is outside the group's members",
                                group.group_id, file.path
                            )));
                        }
                    }
                }
            }
        }
    }
    for fragment in root.fragments.iter() {
        if let Some(deletion) = &fragment.deletion_file
            && deletion.inline.is_none()
            && let Some(base_id) = deletion.base_id
        {
            let Some(base) = root.base_paths.get(&base_id) else {
                return Err(Error::invalid_input(format!(
                    "fragment {} has a deletion file on base id {base_id}, which is not \
                     registered in base_paths",
                    fragment.id
                )));
            };
            return Err(Error::invalid_input(format!(
                "fragment {} stores its deletion file on base {base_id} at '{}'; the \
                 column-group layout keeps deletion files at the dataset root or inline (move \
                 the deletion file to the root first)",
                fragment.id, base.path
            )));
        }
        for overlay in &fragment.overlays {
            if let Some(base_id) = overlay.data_file.base_id {
                return Err(Error::invalid_input(format!(
                    "fragment {} stores overlay data file '{}' on base {base_id}; overlay data \
                     files must stay at the dataset root",
                    fragment.id, overlay.data_file.path
                )));
            }
        }
        for file in &fragment.files {
            let Some(base_id) = file.base_id else {
                // A root file may carry ungrouped fields and members of root
                // groups (base_id=None). A member of a group placed on a false
                // base must not stay at the root: its data belongs on the
                // group's base, and a root copy would be a misplaced group
                // file. Check every live schema field, including files that
                // still carry tombstoned or hidden row-lineage slots. Legacy
                // and imported layouts have no false-base group definitions, so
                // their root cross-group files are unaffected.
                for field in file.fields.iter() {
                    let Some(top) = owners.get(field) else {
                        continue;
                    };
                    let Some(group_id) = field_group.get(top) else {
                        continue;
                    };
                    if let Some(group_base) = base_by_group.get(group_id).copied().flatten() {
                        return Err(Error::invalid_input(format!(
                            "data file '{}' at the dataset root carries field {top} of column \
                             group {group_id}, whose data base is {}; a root file may carry only \
                             ungrouped fields and fields of root groups. Move the group's data to \
                             its base (for example with move_column_group or an explicit \
                             RegroupColumnGroupsRequest) before committing, or regroup the data \
                             into per-group files",
                            file.path,
                            describe_group_base(Some(group_base))
                        )));
                    }
                }
                continue;
            };
            let Some(base) = root.base_paths.get(&base_id) else {
                return Err(Error::invalid_input(format!(
                    "data file '{}' references base id {base_id}, which is not registered in \
                     base_paths",
                    file.path
                )));
            };
            if base.is_dataset_root {
                return Err(Error::invalid_input(format!(
                    "data file '{}' lives on base {base_id} at '{}', a dataset-root-layout \
                     (is_dataset_root=true) base; a column-group layout table keeps data at the \
                     dataset root or on a false base (move the data to the root/a false base, or \
                     keep the table on the legacy layout)",
                    file.path, base.path
                )));
            }
            let Some(tops) = file_top_level_fields(file, &owners) else {
                // Tombstoned or hidden row-lineage slots leave the file in the
                // root; a Q4 move may leave one on the group's old base.
                continue;
            };
            let mut file_groups: HashSet<u32> = HashSet::new();
            for top in tops {
                match field_group.get(&top) {
                    Some(group_id) => {
                        let group_base = base_by_group.get(group_id).copied().flatten();
                        if group_base != Some(base_id) {
                            return Err(Error::invalid_input(format!(
                                "data file '{}' is on {} but carries field {top} of column group \
                                 {group_id}, whose data base is {}; group data files must live on \
                                 their group's base",
                                file.path,
                                describe_group_base(Some(base_id)),
                                describe_group_base(group_base)
                            )));
                        }
                        file_groups.insert(*group_id);
                    }
                    None => {
                        if !allow_ungrouped_on_false_base {
                            return Err(Error::invalid_input(format!(
                                "data file '{}' on {} carries ungrouped field {top}; ungrouped \
                                 fields' data files must stay at the dataset root",
                                file.path,
                                describe_group_base(Some(base_id))
                            )));
                        }
                    }
                }
            }
            if file_groups.len() > 1 {
                return Err(Error::invalid_input(format!(
                    "data file '{}' on {} carries fields from {} column groups; a false base may \
                     not hold a cross-group file",
                    file.path,
                    describe_group_base(Some(base_id)),
                    file_groups.len()
                )));
            }
        }
    }
    Ok(())
}

/// Whether the content-addressed group object at `relative` already exists.
///
/// A pre-existing object may be referenced by retained/tagged versions or by a
/// concurrent publisher, so an attempt that finds it must not claim or reclaim
/// it. Any existence-check error is treated as "already exists": leaving an
/// orphan for per-base GC is safer than reclaiming a referenced object.
async fn group_object_existed(storage: &Storage, base: &Path, relative: &str) -> bool {
    let full_path = resolve_column_manifest_path(base, relative);
    match storage.exists(&full_path).await {
        Ok(exists) => exists,
        Err(error) => {
            log::warn!(
                "Failed to check column-group manifest object '{full_path}' before writing it; \
                 treating it as pre-existing so a failed attempt will not reclaim it: {error}"
            );
            true
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn publish_manifest(
    storage: &Storage,
    commit_handler: &dyn CommitHandler,
    base_path: &Path,
    manifest: &mut Manifest,
    mut indices: Option<Vec<IndexMetadata>>,
    live_index_uuids: Option<HashSet<Uuid>>,
    config: &ManifestBuildConfig,
    naming_scheme: ManifestNamingScheme,
    transaction: Option<lance_table::format::Transaction>,
    prev_manifest: Option<&Manifest>,
    table_storage_fn: impl FnOnce() -> crate::TableStorage,
    attempted: Option<(
        &Transaction,
        &mut bool,
        Option<&mut InitialManifestPublication>,
    )>,
    may_change_schema: bool,
    group_manifest_cache: Option<&DSMetadataCache>,
    hooks: CommitHooks<'_>,
    durability_barrier: Option<BoxFuture<'static, Result<()>>>,
    mut written_group_objects: Option<&mut Vec<BaseArtifactPath>>,
) -> std::result::Result<ManifestLocation, CommitError> {
    // Materialize the storage bindings once: group manifests on registered
    // bases must be read and written through the same authorized binding as
    // data files, not through a bare `from_uri` store.
    let table_storage = table_storage_fn();
    manifest.update_max_field_id();
    if let Some(previous) = prev_manifest {
        // The group-id high-water mark never decreases: a restore onto an
        // older grouped version (or a pre-group snapshot) keeps the mark, and
        // no rewrite may drop an id that this lineage already handed out.
        lance_table::format::column_group::validate_column_group_high_water_not_decreased(
            previous.max_column_group_id,
            manifest.max_column_group_id,
        )?;
    }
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
            table_storage.clone(),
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

    // Persist the logical manifest as a root manifest plus immutable group
    // manifests. The in-memory `manifest` stays complete, so every caller that
    // already holds it keeps seeing all data files; only the bytes written to
    // storage are split. A reader reassembles the groups on open.
    let pack_size = manifest
        .column_groups_pack_size()
        .map_err(CommitError::OtherError)?
        .or_else(|| {
            (!manifest.column_manifests.is_empty()).then_some(DEFAULT_COLUMN_GROUP_PACK_SIZE)
        });
    // The inline transaction copy is absent when the commit spilled it to a
    // transaction file; the attempted transaction always carries the full
    // (rebased) operation. Deriving removed UUIDs only from the optional inline
    // copy would drop them for large transactions.
    let removed_index_uuids = removed_index_uuids(
        attempted.as_ref().map(|(transaction, _, _)| *transaction),
        transaction.as_ref(),
    );

    // A restore replaces the snapshot a commit builds on: the group references
    // in the built manifest name the target version's objects, not the previous
    // version's. Every other path derives from the previous manifest, so its
    // definitions say which base a carried reference was written relative to.
    let is_restore = attempted.as_ref().is_some_and(|(transaction, _, _)| {
        matches!(
            &transaction.operation,
            lance_table::transaction::Operation::Restore { .. }
        )
    });
    // References an object may be reused from: the target's for a restore, the
    // previous version's otherwise (a direct write supplies its own).
    let previous_refs: Vec<ColumnManifestRef> = if is_restore {
        manifest.column_manifests.clone()
    } else if let Some(previous) = prev_manifest {
        previous.column_manifests.clone()
    } else {
        manifest.column_manifests.clone()
    };
    // The data base each previous reference was written relative to. A group
    // whose definition changes base must write a fresh object at the new base
    // even when its content address is unchanged.
    let previous_definition_bases: HashMap<u32, Option<u32>> = if is_restore {
        definition_bases(manifest)
    } else if let Some(previous) = prev_manifest {
        definition_bases(previous)
    } else {
        definition_bases(manifest)
    };
    let live_index_uuids: Option<HashSet<Uuid>> = live_index_uuids.or_else(|| {
        indices
            .as_ref()
            .map(|list| list.iter().map(|index| index.uuid).collect())
    });
    let is_b_layout = manifest.has_column_groups();
    let mut storage_manifest = None;
    let split = match pack_size {
        Some(pack_size) => manifest
            .split_for_storage(pack_size)
            .map_err(CommitError::OtherError)?,
        None => None,
    };
    if let Some(ColumnGroupSplit {
        mut root,
        mut groups,
    }) = split
    {
        let split_definitions = root
            .effective_column_groups()
            .map_err(CommitError::OtherError)?;
        let definitions_by_id: HashMap<u32, &ColumnGroupDefinition> = split_definitions
            .iter()
            .map(|definition| (definition.group_id, definition))
            .collect();
        // Ownership is explicit and is validated against the definitions and
        // registered bases before any index moves into a group object.
        if let Some(live) = indices.as_ref() {
            validate_index_ownership(
                live,
                &split_definitions,
                &root.base_paths,
                is_restore,
                &previous_definition_bases,
            )
            .map_err(CommitError::OtherError)?;
        }
        // Move each explicitly group-owned index into its group's object; the
        // root index section keeps only `column_group_id == None`. Nothing is
        // inferred from `base_id` or `fields`.
        if let Some(live) = indices.as_mut() {
            let mut owned: HashMap<u32, Vec<IndexMetadata>> = HashMap::new();
            let mut retained = Vec::with_capacity(live.len());
            for index in live.drain(..) {
                match index.column_group_id {
                    Some(group_id) => owned.entry(group_id).or_default().push(index),
                    None => retained.push(index),
                }
            }
            *live = retained;
            for group in groups.iter_mut() {
                if let Some(mut list) = owned.remove(&group.group_id) {
                    list.sort_by_key(|index| index.uuid);
                    group.indices.extend(list);
                }
            }
            if let Some((group_id, _)) = owned.into_iter().next() {
                return Err(CommitError::OtherError(Error::invalid_input(format!(
                    "column-group owned index for group {group_id} has no group object in the \
                     storage split"
                ))));
            }
        }
        // A direct write that supplies no index section inherits the previous
        // group-owned indices. Read them through the definitions that placed
        // them, so a group whose base changed is never looked up on its new
        // base, and never revive an index the live list removed.
        if indices.is_none()
            && !live_index_uuids.as_ref().is_some_and(HashSet::is_empty)
            && let Some(previous_state) =
                prev_manifest.or(if is_restore { Some(&*manifest) } else { None })
        {
            let previous_group_indices = read_group_indices_for_commit_with_storage(
                &table_storage,
                previous_state,
                group_manifest_cache,
            )
            .await
            .map_err(CommitError::OtherError)?;
            for group in groups.iter_mut() {
                let definition = definitions_by_id.get(&group.group_id).ok_or_else(|| {
                    CommitError::OtherError(Error::invalid_input(format!(
                        "column group {} has no definition in the split root",
                        group.group_id
                    )))
                })?;
                let group_fields: HashSet<i32> = definition.field_ids.iter().copied().collect();
                if let Some(previous) = previous_group_indices.get(&group.group_id) {
                    merge_carried_group_indices(
                        &mut group.indices,
                        previous,
                        live_index_uuids.as_ref(),
                        &removed_index_uuids,
                        &group_fields,
                    )
                    .map_err(CommitError::OtherError)?;
                }
                group.indices.sort_by_key(|index| index.uuid);
            }
        }
        // I5/I6 placement checks on the split result: group data on the group
        // base, ungrouped data at the root, no true-base data or overlay or
        // non-inline deletion files in the column-group layout.
        validate_group_data_placement(&root, &groups, is_restore && split_definitions.is_empty())
            .map_err(CommitError::OtherError)?;
        let previous_refs_by_group: HashMap<u32, &ColumnManifestRef> = previous_refs
            .iter()
            .map(|reference| (reference.group_id, reference))
            .collect();
        for (reference, group) in root.column_manifests.iter_mut().zip(groups.iter_mut()) {
            let definition = definitions_by_id.get(&group.group_id).ok_or_else(|| {
                CommitError::OtherError(Error::invalid_input(format!(
                    "column group {} has no definition in the split root",
                    group.group_id
                )))
            })?;
            let path = column_manifest_path(group).map_err(CommitError::OtherError)?;
            reference.has_indices = Some(!group.indices.is_empty());
            reference.manifest_path = path.to_string();
            let previous_ref = previous_refs_by_group.get(&group.group_id).copied();
            let previous_path = previous_ref
                .map(|previous| previous.manifest_path.as_str())
                .unwrap_or_default();
            let same_base =
                previous_definition_bases.get(&group.group_id).copied() == Some(definition.base_id);
            // A previous object is reusable only when it already lives at the
            // same base and the group's content address is unchanged.
            let unchanged =
                same_base && !previous_path.is_empty() && previous_path == path.as_ref();
            if unchanged {
                // A direct write supplies the reference itself: the object it
                // names must exist and pass the A8 content-address checks before
                // the root can point at it.
                if prev_manifest.is_none() && !is_restore {
                    let (group_store, group_base): (Arc<Storage>, Path) = match definition.base_id {
                        Some(base_id) => table_storage
                            .group_base_location(&root.base_paths, base_id)
                            .await
                            .map_err(CommitError::OtherError)?,
                        None => (Arc::new(storage.clone()), base_path.clone()),
                    };
                    let full_path = resolve_column_manifest_path(&group_base, path.as_ref());
                    read_column_manifest_checked(
                        group_store.as_ref(),
                        &full_path,
                        path.as_ref(),
                        previous_ref.and_then(|previous| previous.manifest_size),
                    )
                    .await
                    .map_err(|error| {
                        CommitError::OtherError(Error::invalid_input(format!(
                            "direct-write references column-group manifest {} at '{}' on {}, \
                             which is missing or fails content-address validation: {error}",
                            group.group_id,
                            path,
                            describe_group_base(definition.base_id)
                        )))
                    })?;
                }
                reference.manifest_size = previous_ref.and_then(|previous| previous.manifest_size);
            } else {
                // A direct write that names a non-empty reference must name the
                // content-addressed object; a stale or forged path is refused
                // rather than silently rewritten.
                if prev_manifest.is_none() && !is_restore && !previous_path.is_empty() {
                    return Err(CommitError::OtherError(Error::invalid_input(format!(
                        "direct-write supplies column-group manifest reference '{previous_path}' \
                         for group {}, but the object's content address is '{path}'; a direct \
                         write must either leave the reference path empty or name the \
                         content-addressed object",
                        group.group_id
                    ))));
                }
                // Record only objects this attempt created. A pre-existing
                // content-addressed object may be referenced by a retained
                // version, a tag, or a concurrent publisher, so a failed
                // attempt must leave it alone. An existence check that errors
                // is treated as pre-existing for the same reason.
                let (written, size, created) = match definition.base_id {
                    Some(base_id) => {
                        let (group_store, group_base) = table_storage
                            .group_base_location(&root.base_paths, base_id)
                            .await
                            .map_err(CommitError::OtherError)?;
                        let existed =
                            group_object_existed(group_store.as_ref(), &group_base, path.as_ref())
                                .await;
                        let (written, size) =
                            write_column_manifest(group_store.as_ref(), &group_base, group)
                                .await
                                .map_err(CommitError::OtherError)?;
                        let full_path = resolve_column_manifest_path(&group_base, written.as_ref());
                        (
                            written,
                            size,
                            (!existed).then(|| BaseArtifactPath::on_base(base_id, full_path)),
                        )
                    }
                    None => {
                        let existed = group_object_existed(storage, base_path, path.as_ref()).await;
                        let (written, size) = write_column_manifest(storage, base_path, group)
                            .await
                            .map_err(CommitError::OtherError)?;
                        let full_path = resolve_column_manifest_path(base_path, written.as_ref());
                        (
                            written,
                            size,
                            (!existed).then(|| BaseArtifactPath::root(full_path)),
                        )
                    }
                };
                if let Some(artifact) = created
                    && let Some(collector) = written_group_objects.as_deref_mut()
                {
                    collector.push(artifact);
                }
                if written != path {
                    return Err(CommitError::OtherError(Error::internal(format!(
                        "column-group manifest {} was written to '{written}', but its content \
                         address is '{path}'",
                        group.group_id
                    ))));
                }
                reference.manifest_size = Some(size);
            }
        }
        // The layout flag is paired and sticky: keep both words set even if the
        // set of groups is empty.
        if !groups.is_empty() || root.has_column_groups() {
            root.reader_feature_flags |= FLAG_COLUMN_GROUP_LAYOUT;
            root.writer_feature_flags |= FLAG_COLUMN_GROUP_LAYOUT;
        }
        ensure_can_read_manifest(&root).map_err(CommitError::OtherError)?;
        storage_manifest = Some(root);
    } else if is_b_layout {
        // An empty B layout (every group dropped, or a restore onto a pre-group
        // snapshot) stores no group objects; its root still has to satisfy the
        // ownership and placement rules.
        let definitions = manifest
            .effective_column_groups()
            .map_err(CommitError::OtherError)?;
        if let Some(live) = indices.as_ref() {
            validate_index_ownership(
                live,
                &definitions,
                &manifest.base_paths,
                is_restore,
                &previous_definition_bases,
            )
            .map_err(CommitError::OtherError)?;
        }
        validate_group_data_placement(manifest, &[], is_restore && definitions.is_empty())
            .map_err(CommitError::OtherError)?;
        ensure_can_read_manifest(manifest).map_err(CommitError::OtherError)?;
    }

    let write_target = storage_manifest.as_mut().unwrap_or(manifest);
    let location = match attempted {
        Some((attempted, submitted, Some(initial_publication))) => {
            if let Some(barrier) = durability_barrier {
                barrier.await.map_err(CommitError::OtherError)?;
            }
            *submitted = true;
            commit_handler
                .commit_new_history(
                    write_target,
                    indices,
                    base_path,
                    storage,
                    write_manifest_file_to_path,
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
            if let Some(barrier) = durability_barrier {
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
                        write_target,
                        indices,
                        base_path,
                        storage,
                        write_manifest_file_to_path,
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
                *submitted = true;
                commit_handler
                    .commit_with_transaction_id(
                        write_target,
                        indices,
                        base_path,
                        storage,
                        write_manifest_file_to_path,
                        naming_scheme,
                        transaction,
                        &attempted.uuid,
                        attempted.read_version,
                    )
                    .await
            }
        }
        None => {
            if let Some(barrier) = durability_barrier {
                barrier.await.map_err(CommitError::OtherError)?;
            }
            commit_handler
                .commit(
                    write_target,
                    indices,
                    base_path,
                    storage,
                    write_manifest_file_to_path,
                    naming_scheme,
                    transaction,
                )
                .await
        }
    }?;

    if let Some(root) = storage_manifest {
        // The written root is authoritative for column-group state. A split
        // that fell back to an all-spanning plain root clears the refs and the
        // schema directory while keeping the sticky layout flag; syncing only
        // `column_manifests` would leave a stale directory or layout bit on the
        // in-memory manifest, which is then cached as the committed version.
        manifest.column_groups = root.column_groups;
        manifest.max_column_group_id = root.max_column_group_id;
        manifest.column_manifests = root.column_manifests;
        manifest.schema_directory = root.schema_directory;
        // The storage root carries the offset of the index section that was
        // written with it. Without copying it here, the freshly committed
        // in-memory manifest would keep the previous (often `None`) offset and
        // raw readers using this handle could miss root/global indices until
        // the dataset is reopened.
        manifest.index_section = root.index_section;
        manifest.reader_feature_flags = (manifest.reader_feature_flags & !FLAG_COLUMN_GROUP_LAYOUT)
            | (root.reader_feature_flags & FLAG_COLUMN_GROUP_LAYOUT);
        manifest.writer_feature_flags = (manifest.writer_feature_flags & !FLAG_COLUMN_GROUP_LAYOUT)
            | (root.writer_feature_flags & FLAG_COLUMN_GROUP_LAYOUT);
        ensure_can_read_manifest(manifest).map_err(CommitError::OtherError)?;
    }
    Ok(location)
}

/// Whether a previously group-owned index may be carried forward into the
/// next group manifest.
///
/// The live index list is authoritative: an index removed from it by any
/// operation (`Project`/`Merge` retaining relevant indices after a field drop,
/// a composite `DropIndex`/`RemoveIndexSegment`, or an index replacement) must
/// not be revived from the previous group manifest. The index must also still
/// belong to the group's field set and not be explicitly removed by a
/// `CreateIndex` operation's `removed_indices`.
fn group_index_survives(
    index: &IndexMetadata,
    live_index_uuids: Option<&HashSet<Uuid>>,
    removed_index_uuids: &HashSet<Uuid>,
    group_fields: &HashSet<i32>,
) -> bool {
    let is_still_live = live_index_uuids.is_none_or(|live| live.contains(&index.uuid));
    is_still_live
        && !removed_index_uuids.contains(&index.uuid)
        && index
            .fields
            .iter()
            .all(|field| group_fields.contains(field))
}

/// Carry the group-owned index segments of the previous group object into the
/// group object a split publish writes.
///
/// The live index list is authoritative: [`group_index_survives`] drops every
/// segment the operation removed (a drop, replacement, or field removal) so a
/// published commit cannot revive it from the previous group object. The
/// surviving entries are merged through the shared column-group listing helper:
/// a UUID the group listing already carries collapses only when it is the same
/// segment identity `(uuid, name, owner, base)` (a root+group mirror of one
/// committed segment), and any other UUID reuse fails closed naming the UUID.
fn merge_carried_group_indices(
    group_indices: &mut Vec<IndexMetadata>,
    previous: &[IndexMetadata],
    live_index_uuids: Option<&HashSet<Uuid>>,
    removed_index_uuids: &HashSet<Uuid>,
    group_fields: &HashSet<i32>,
) -> Result<()> {
    let surviving: Vec<IndexMetadata> = previous
        .iter()
        .filter(|index| {
            group_index_survives(index, live_index_uuids, removed_index_uuids, group_fields)
        })
        .cloned()
        .collect();
    if surviving.is_empty() {
        return Ok(());
    }
    // The entries the split already carries from the live list are the
    // protected prefix: a carried entry that repeats one of them is a mirror
    // when the segment identity matches and a conflict otherwise.
    let existing_len = group_indices.len();
    merge_group_index_listing(group_indices, existing_len, &surviving)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index(uuid: Uuid, fields: Vec<i32>) -> IndexMetadata {
        IndexMetadata {
            uuid,
            name: "idx".to_string(),
            fields,
            covering_fields: vec![],
            dataset_version: 1,
            fragment_bitmap: None,
            index_details: None,
            index_version: 0,
            created_at: None,
            base_id: Some(2),
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
            column_group_id: None,
            content_digest: None,
        }
    }

    #[test]
    fn group_index_carry_forward_only_keeps_live_owned_indices() {
        let live_uuid = Uuid::new_v4();
        let dropped_uuid = Uuid::new_v4();
        let removed_uuid = Uuid::new_v4();
        let fields: HashSet<i32> = [0, 1].into_iter().collect();
        let live: HashSet<Uuid> = [live_uuid, removed_uuid].into_iter().collect();
        let removed: HashSet<Uuid> = [removed_uuid].into_iter().collect();

        // Still listed by the build and still owned by the group.
        assert!(group_index_survives(
            &index(live_uuid, vec![1]),
            Some(&live),
            &removed,
            &fields
        ));
        // Removed from the live list by Project/drop-column, DropIndex or
        // RemoveIndexSegment: must not be resurrected from the old group.
        assert!(!group_index_survives(
            &index(dropped_uuid, vec![1]),
            Some(&live),
            &removed,
            &fields
        ));
        // Explicitly removed by a CreateIndex operation.
        assert!(!group_index_survives(
            &index(removed_uuid, vec![1]),
            Some(&live),
            &removed,
            &fields
        ));
        // Live, but its field was dropped from this group (dropped non-minimal
        // field case): no dangling group-owned index.
        let dropped_field = Uuid::new_v4();
        let live_with_dropped: HashSet<Uuid> = [dropped_field].into_iter().collect();
        assert!(!group_index_survives(
            &index(dropped_field, vec![7]),
            Some(&live_with_dropped),
            &removed,
            &fields
        ));
        // Without a live list (legacy callers passing no index metadata), the
        // ownership check still rejects indices over fields outside the group.
        assert!(group_index_survives(
            &index(live_uuid, vec![0]),
            None,
            &removed,
            &fields
        ));
        assert!(!group_index_survives(
            &index(live_uuid, vec![7]),
            None,
            &removed,
            &fields
        ));
    }

    /// A spilled transaction has no inline pb copy, so removed index UUIDs
    /// must come from the full attempted transaction; the pb copy is only the
    /// legacy fallback.
    #[test]
    fn removed_index_uuids_uses_attempted_transaction_when_inline_copy_is_spilled() {
        let removed_uuid = Uuid::new_v4();
        let other_uuid = Uuid::new_v4();
        let attempted = Transaction::new(
            1,
            lance_table::transaction::Operation::CreateIndex {
                new_indices: Vec::new(),
                removed_indices: vec![owned_index(removed_uuid, "idx", vec![1], Some(0), Some(0))],
            },
            None,
        );
        assert_eq!(
            removed_index_uuids(Some(&attempted), None),
            HashSet::from([removed_uuid])
        );

        let inline = lance_table::format::Transaction::try_from(&attempted).unwrap();
        assert_eq!(
            removed_index_uuids(None, Some(&inline)),
            HashSet::from([removed_uuid])
        );

        // The full attempted transaction is authoritative over a stale inline
        // copy (for example after a rebase changed removed_indices).
        let stale = Transaction::new(
            1,
            lance_table::transaction::Operation::CreateIndex {
                new_indices: Vec::new(),
                removed_indices: vec![owned_index(other_uuid, "idx", vec![1], Some(0), Some(0))],
            },
            None,
        );
        let stale_inline = lance_table::format::Transaction::try_from(&stale).unwrap();
        assert_eq!(
            removed_index_uuids(Some(&attempted), Some(&stale_inline)),
            HashSet::from([removed_uuid])
        );
    }

    use lance_table::format::{
        ColumnFragmentData, ColumnManifest, DataFile, DataStorageFormat, DeletionFile,
        DeletionFileType, Fragment,
    };

    fn schema_with_fields(names: &[&str]) -> lance_core::datatypes::Schema {
        let arrow = arrow_schema::Schema::new(
            names
                .iter()
                .map(|name| arrow_schema::Field::new(*name, arrow_schema::DataType::Int32, true))
                .collect::<Vec<_>>(),
        );
        lance_core::datatypes::Schema::try_from(&arrow).unwrap()
    }

    fn base_path(id: u32, is_dataset_root: bool) -> BasePath {
        BasePath {
            id,
            name: None,
            is_dataset_root,
            path: format!("memory://base-{id}"),
        }
    }

    fn group_manifest(groups: Vec<ColumnGroupDefinition>) -> Manifest {
        let mut manifest = Manifest::new(
            schema_with_fields(&["a", "b", "c"]),
            Arc::new(vec![Fragment::new(0)]),
            DataStorageFormat::default(),
            HashMap::new(),
        );
        manifest.reader_feature_flags |= FLAG_COLUMN_GROUP_LAYOUT;
        manifest.writer_feature_flags |= FLAG_COLUMN_GROUP_LAYOUT;
        manifest.column_manifests = groups
            .iter()
            .map(|definition| ColumnManifestRef {
                group_id: definition.group_id,
                manifest_path: format!("_column_manifests/00/{:064}.manifest", definition.group_id),
                manifest_size: Some(1),
                has_indices: Some(false),
            })
            .collect();
        manifest.max_column_group_id = groups.iter().map(|group| group.group_id).max();
        manifest.column_groups = groups;
        manifest.base_paths = HashMap::from([(1, base_path(1, false)), (2, base_path(2, true))]);
        manifest
    }

    fn owned_index(
        uuid: Uuid,
        name: &str,
        fields: Vec<i32>,
        base_id: Option<u32>,
        group: Option<u32>,
    ) -> IndexMetadata {
        let mut index = index(uuid, fields);
        index.name = name.to_string();
        index.base_id = base_id;
        index.column_group_id = group;
        index
    }

    #[test]
    fn ownership_is_explicit_and_group_owned_bases_are_checked() {
        let groups = vec![ColumnGroupDefinition {
            base_id: Some(1),
            ..ColumnGroupDefinition::anonymous(0, vec![0])
        }];
        let mut base_paths = HashMap::from([(1, base_path(1, false)), (2, base_path(2, true))]);
        let previous_root_group = HashMap::from([(0, None)]);
        let previous_false_base = HashMap::from([(0, Some(1))]);

        // A root/global index on the group's data base stays root/global:
        // publishing never infers ownership from base + fields.
        let root_on_group_base = owned_index(Uuid::new_v4(), "root", vec![0], Some(1), None);
        validate_index_ownership(
            &[root_on_group_base],
            &groups,
            &base_paths,
            false,
            &HashMap::new(),
        )
        .unwrap();

        // Co-located group-owned index.
        let colocated = owned_index(Uuid::new_v4(), "idx", vec![0], Some(1), Some(0));
        validate_index_ownership(&[colocated], &groups, &base_paths, false, &HashMap::new())
            .unwrap();

        // A group-owned index may not live on a dataset-root-layout (true) base.
        let on_true_base = owned_index(Uuid::new_v4(), "idx", vec![0], Some(2), Some(0));
        let error = validate_index_ownership(
            &[on_true_base],
            &groups,
            &base_paths,
            false,
            &HashMap::new(),
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("is_dataset_root=true"),
            "{error}"
        );

        // A group-owned index at the root is only a root group's Q4 intermediate
        // version (or a restore of one).
        let root_intermediate = owned_index(Uuid::new_v4(), "idx", vec![0], None, Some(0));
        let error = validate_index_ownership(
            std::slice::from_ref(&root_intermediate),
            &groups,
            &base_paths,
            false,
            &HashMap::new(),
        )
        .unwrap_err();
        assert!(error.to_string().contains("Q4"), "{error}");
        validate_index_ownership(
            std::slice::from_ref(&root_intermediate),
            &groups,
            &base_paths,
            false,
            &previous_root_group,
        )
        .unwrap();
        validate_index_ownership(
            &[root_intermediate],
            &groups,
            &base_paths,
            true,
            &previous_false_base,
        )
        .unwrap();

        // An owner without a definition is refused.
        let unknown_owner = owned_index(Uuid::new_v4(), "idx", vec![0], Some(1), Some(9));
        let error = validate_index_ownership(
            &[unknown_owner],
            &groups,
            &base_paths,
            false,
            &HashMap::new(),
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("no column-group definition"),
            "{error}"
        );

        // A logical index may not mix root/global and group-owned segments...
        let mixed = [
            owned_index(Uuid::new_v4(), "idx", vec![0], Some(1), Some(0)),
            owned_index(Uuid::new_v4(), "idx", vec![0], Some(1), None),
        ];
        let error = validate_index_ownership(&mixed, &groups, &base_paths, false, &HashMap::new())
            .unwrap_err();
        assert!(error.to_string().contains("mixes"), "{error}");

        // ...nor two bases under one owner.
        let groups_two_bases = vec![ColumnGroupDefinition {
            base_id: Some(1),
            ..ColumnGroupDefinition::anonymous(0, vec![0])
        }];
        let mixed_bases = [
            owned_index(Uuid::new_v4(), "idx", vec![0], Some(1), Some(0)),
            owned_index(Uuid::new_v4(), "idx", vec![0], Some(3), Some(0)),
        ];
        base_paths.insert(3, base_path(3, false));
        let error = validate_index_ownership(
            &mixed_bases,
            &groups_two_bases,
            &base_paths,
            false,
            &HashMap::new(),
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("mixes column-group ownership"),
            "{error}"
        );

        // Two segments of one group-owned logical index on the same base pass.
        let segments = [
            owned_index(Uuid::new_v4(), "idx", vec![0], Some(1), Some(0)),
            owned_index(Uuid::new_v4(), "idx", vec![0], Some(1), Some(0)),
        ];
        validate_index_ownership(&segments, &groups, &base_paths, false, &HashMap::new()).unwrap();
    }

    fn file(path: &str, fields: Vec<i32>, base_id: Option<u32>) -> DataFile {
        let mut file = DataFile::new_legacy_from_fields(path, fields, None);
        file.base_id = base_id;
        file
    }

    fn group_object(group_id: u32, files: Vec<DataFile>) -> ColumnManifest {
        ColumnManifest {
            group_id,
            field_ids: vec![1],
            fragments: vec![ColumnFragmentData {
                fragment_id: 0,
                files,
            }],
            fields: Vec::new(),
            indices: Vec::new(),
        }
    }

    #[test]
    fn placement_rules_for_group_and_root_files() {
        let groups = vec![
            ColumnGroupDefinition {
                base_id: None,
                ..ColumnGroupDefinition::anonymous(0, vec![0])
            },
            ColumnGroupDefinition {
                base_id: Some(1),
                ..ColumnGroupDefinition::anonymous(1, vec![1])
            },
        ];
        // Group 1's file on its false base and group 0's file at the root pass.
        let mut root = group_manifest(groups);
        root.fragments = Arc::new(vec![Fragment {
            files: vec![file("a.lance", vec![0], None)],
            ..Fragment::new(0)
        }]);
        validate_group_data_placement(
            &root,
            &[group_object(1, vec![file("b.lance", vec![1], Some(1))])],
            false,
        )
        .unwrap();

        // A group file on the wrong base is refused.
        let error = validate_group_data_placement(
            &root,
            &[group_object(1, vec![file("b.lance", vec![1], None)])],
            false,
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("group data files must live on their group's base"),
            "{error}"
        );

        // A file carrying a root group's field on a false base is refused.
        root.fragments = Arc::new(vec![Fragment {
            files: vec![file("a.lance", vec![0], Some(1))],
            ..Fragment::new(0)
        }]);
        let error = validate_group_data_placement(&root, &[], false).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("group data files must live on their group's base"),
            "{error}"
        );

        // A root file carrying a false-base group's field is refused: a root
        // file may carry only ungrouped fields and members of root groups.
        root.fragments = Arc::new(vec![Fragment {
            files: vec![file("b.lance", vec![1], None)],
            ..Fragment::new(0)
        }]);
        let error = validate_group_data_placement(&root, &[], false).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("at the dataset root carries field 1"),
            "{error}"
        );
        assert!(error.to_string().contains("move_column_group"), "{error}");
        // The same holds when the root file still carries a tombstoned slot.
        root.fragments = Arc::new(vec![Fragment {
            files: vec![file("bmix.lance", vec![1, -1], None)],
            ..Fragment::new(0)
        }]);
        let error = validate_group_data_placement(&root, &[], false).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("at the dataset root carries field 1"),
            "{error}"
        );
        // A root file carrying only a root group's field (0) is allowed.
        root.fragments = Arc::new(vec![Fragment {
            files: vec![file("a.lance", vec![0], None)],
            ..Fragment::new(0)
        }]);
        validate_group_data_placement(&root, &[], false).unwrap();

        // An ungrouped field (c) on a false base is refused...
        root.fragments = Arc::new(vec![Fragment {
            files: vec![file("c.lance", vec![2], Some(1))],
            ..Fragment::new(0)
        }]);
        let error = validate_group_data_placement(&root, &[], false).unwrap_err();
        assert!(error.to_string().contains("ungrouped field"), "{error}");
        // ...unless the restore reinstates a pre-group snapshot on a false base.
        validate_group_data_placement(&root, &[], true).unwrap();

        // Data on a dataset-root-layout (true) base is refused.
        root.fragments = Arc::new(vec![Fragment {
            files: vec![file("b.lance", vec![1], Some(2))],
            ..Fragment::new(0)
        }]);
        let error = validate_group_data_placement(&root, &[], false).unwrap_err();
        assert!(
            error.to_string().contains("is_dataset_root=true"),
            "{error}"
        );

        // A non-inline deletion file on an extra base is refused.
        let mut deleted = Fragment::new(0);
        deleted.files = vec![file("a.lance", vec![0], None)];
        deleted.deletion_file = Some(DeletionFile {
            read_version: 1,
            id: 0,
            file_type: DeletionFileType::Array,
            num_deleted_rows: Some(1),
            base_id: Some(1),
            path: None,
            inline: None,
        });
        root.fragments = Arc::new(vec![deleted]);
        let error = validate_group_data_placement(&root, &[], false).unwrap_err();
        assert!(error.to_string().contains("deletion file"), "{error}");

        // A file whose slots are tombstoned/hidden (only lineage ids left) stays
        // in the root and is read-compatible on the group's old base.
        root.fragments = Arc::new(vec![Fragment {
            files: vec![file("lineage.lance", vec![-3], Some(1))],
            ..Fragment::new(0)
        }]);
        validate_group_data_placement(&root, &[], false).unwrap();
    }

    #[test]
    fn placement_refuses_blob_groups_on_a_false_base() {
        let mut blob_field = lance_core::datatypes::Field::new_arrow(
            "payload",
            arrow_schema::DataType::LargeBinary,
            true,
        )
        .unwrap();
        blob_field.id = 0;
        blob_field.metadata.insert(
            "ARROW:extension:name".to_string(),
            "lance.blob.v2".to_string(),
        );
        assert!(blob_field.is_blob_v2());
        let mut manifest = Manifest::new(
            lance_core::datatypes::Schema {
                fields: vec![blob_field],
                metadata: HashMap::new(),
            },
            Arc::new(vec![Fragment::new(0)]),
            DataStorageFormat::default(),
            HashMap::new(),
        );
        manifest.column_groups = vec![ColumnGroupDefinition {
            base_id: Some(1),
            ..ColumnGroupDefinition::anonymous(0, vec![0])
        }];
        manifest.base_paths = HashMap::from([(1, base_path(1, false))]);
        let error = validate_group_data_placement(&manifest, &[], false).unwrap_err();
        assert!(error.to_string().contains("blob"), "{error}");
    }

    #[test]
    fn carry_forward_collapses_a_segment_mirror_and_rejects_uuid_conflicts() {
        let uuid = Uuid::new_v4();
        let fields: HashSet<i32> = [0, 1].into_iter().collect();
        let live: HashSet<Uuid> = [uuid].into_iter().collect();
        let mirror = owned_index(uuid, "idx", vec![1], Some(1), Some(0));

        // The listing already carries the segment from the live index list; the
        // previous group object carries the same identity. One committed segment
        // mirrored in both places collapses to a single entry.
        let mut group_indices = vec![mirror.clone()];
        merge_carried_group_indices(
            &mut group_indices,
            std::slice::from_ref(&mirror),
            Some(&live),
            &HashSet::new(),
            &fields,
        )
        .unwrap();
        assert_eq!(group_indices.len(), 1);
        assert_eq!(group_indices[0].uuid, uuid);

        // The same UUID naming another logical index, owner or base is a
        // conflict, not a mirror: fail closed with the UUID and append nothing.
        for conflicting in [
            owned_index(uuid, "other_name", vec![1], Some(1), Some(0)),
            owned_index(uuid, "idx", vec![1], Some(1), None),
            owned_index(uuid, "idx", vec![1], Some(2), Some(0)),
        ] {
            let mut group_indices = vec![mirror.clone()];
            let error = merge_carried_group_indices(
                &mut group_indices,
                &[conflicting],
                Some(&live),
                &HashSet::new(),
                &fields,
            )
            .unwrap_err();
            let message = error.to_string();
            assert!(message.contains(&uuid.to_string()), "{message}");
            assert!(message.contains("must name one logical index"), "{message}");
            assert_eq!(group_indices.len(), 1, "a rejected carry must not append");
        }
    }

    #[test]
    fn carry_forward_does_not_revive_removed_or_foreign_indices() {
        let kept = Uuid::new_v4();
        let dropped_from_live = Uuid::new_v4();
        let removed_by_operation = Uuid::new_v4();
        let dropped_field = Uuid::new_v4();
        let fields: HashSet<i32> = [0, 1].into_iter().collect();
        let live: HashSet<Uuid> = [kept, removed_by_operation].into_iter().collect();
        let removed: HashSet<Uuid> = [removed_by_operation].into_iter().collect();
        let previous = vec![
            owned_index(kept, "kept", vec![1], Some(1), Some(0)),
            owned_index(dropped_from_live, "gone", vec![1], Some(1), Some(0)),
            owned_index(removed_by_operation, "removed", vec![1], Some(1), Some(0)),
            owned_index(dropped_field, "foreign", vec![7], Some(1), Some(0)),
        ];

        let mut group_indices = Vec::new();
        merge_carried_group_indices(
            &mut group_indices,
            &previous,
            Some(&live),
            &removed,
            &fields,
        )
        .unwrap();
        assert_eq!(
            group_indices
                .iter()
                .map(|index| index.uuid)
                .collect::<Vec<_>>(),
            vec![kept],
            "only the live, owned segment may be carried forward"
        );

        // A previous group object that repeats a segment UUID is corrupt: fail
        // closed instead of silently dropping one copy.
        let repeated = vec![
            owned_index(kept, "kept", vec![1], Some(1), Some(0)),
            owned_index(kept, "kept", vec![1], Some(1), Some(0)),
        ];
        let mut group_indices = Vec::new();
        let error = merge_carried_group_indices(
            &mut group_indices,
            &repeated,
            Some(&live),
            &HashSet::new(),
            &fields,
        )
        .unwrap_err();
        let message = error.to_string();
        assert!(message.contains(&kept.to_string()), "{message}");
        assert!(group_indices.is_empty(), "a rejected carry must not append");

        // A segment that was not in the live list is never revived even when no
        // operation-level removal names it.
        let mut group_indices = Vec::new();
        merge_carried_group_indices(
            &mut group_indices,
            &[owned_index(
                dropped_from_live,
                "gone",
                vec![1],
                Some(1),
                Some(0),
            )],
            Some(&live),
            &HashSet::new(),
            &fields,
        )
        .unwrap();
        assert!(group_indices.is_empty());
    }

    /// Write a group object carrying `indices` under `base` and point the
    /// manifest reference at the returned content address.
    async fn write_group_object(
        store: &Storage,
        base: &Path,
        manifest: &mut Manifest,
        group_id: u32,
        field_ids: Vec<i32>,
        indices: Vec<IndexMetadata>,
    ) {
        let group = ColumnManifest {
            group_id,
            field_ids: field_ids.clone(),
            fragments: Vec::new(),
            fields: Vec::new(),
            indices,
        };
        let (path, size) = write_column_manifest(store, base, &group).await.unwrap();
        let reference = manifest
            .column_manifests
            .iter_mut()
            .find(|reference| reference.group_id == group_id)
            .unwrap();
        reference.manifest_path = path.to_string();
        reference.manifest_size = Some(size);
        reference.has_indices = Some(!group.indices.is_empty());
    }

    #[tokio::test]
    async fn carry_forward_read_fails_closed_on_repeated_group_uuids() {
        let (store, base) = Storage::from_uri("memory://").await.unwrap();
        let base = base.join("carry-forward");
        let storage = TableStorage::simple(store.clone(), base.clone(), "memory://".to_string());

        // Two group objects carrying the same segment UUID are one namespace, so
        // the read fails closed naming the UUID instead of keeping the last
        // group object's copy.
        let duplicate = Uuid::new_v4();
        let groups = vec![
            ColumnGroupDefinition {
                base_id: None,
                ..ColumnGroupDefinition::anonymous(0, vec![0])
            },
            ColumnGroupDefinition {
                base_id: None,
                ..ColumnGroupDefinition::anonymous(1, vec![1])
            },
        ];
        let mut manifest = group_manifest(groups.clone());
        write_group_object(
            store.as_ref(),
            &base,
            &mut manifest,
            0,
            vec![0],
            vec![owned_index(duplicate, "idx", vec![0], None, Some(0))],
        )
        .await;
        write_group_object(
            store.as_ref(),
            &base,
            &mut manifest,
            1,
            vec![1],
            vec![owned_index(duplicate, "idx", vec![1], None, Some(1))],
        )
        .await;
        let error = read_group_indices_for_commit_with_storage(&storage, &manifest, None)
            .await
            .unwrap_err();
        let message = error.to_string();
        assert!(message.contains(&duplicate.to_string()), "{message}");
        assert!(message.contains("must name one logical index"), "{message}");

        // A group object that repeats a UUID inside itself is refused too.
        let within = Uuid::new_v4();
        let mut manifest = group_manifest(vec![ColumnGroupDefinition {
            base_id: None,
            ..ColumnGroupDefinition::anonymous(0, vec![0])
        }]);
        write_group_object(
            store.as_ref(),
            &base,
            &mut manifest,
            0,
            vec![0],
            vec![
                owned_index(within, "idx", vec![0], None, Some(0)),
                owned_index(within, "idx", vec![0], None, Some(0)),
            ],
        )
        .await;
        let error = read_group_indices_for_commit_with_storage(&storage, &manifest, None)
            .await
            .unwrap_err();
        let message = error.to_string();
        assert!(message.contains(&within.to_string()), "{message}");
        assert!(
            message.contains("duplicate index segment UUID"),
            "{message}"
        );

        // Distinct segments in separate group objects still read through.
        let first = Uuid::new_v4();
        let second = Uuid::new_v4();
        let mut manifest = group_manifest(groups);
        write_group_object(
            store.as_ref(),
            &base,
            &mut manifest,
            0,
            vec![0],
            vec![owned_index(first, "first", vec![0], None, Some(0))],
        )
        .await;
        write_group_object(
            store.as_ref(),
            &base,
            &mut manifest,
            1,
            vec![1],
            vec![owned_index(second, "second", vec![1], None, Some(1))],
        )
        .await;
        let previous = read_group_indices_for_commit_with_storage(&storage, &manifest, None)
            .await
            .unwrap();
        assert_eq!(previous.len(), 2);
        assert_eq!(previous[&0][0].uuid, first);
        assert_eq!(previous[&1][0].uuid, second);
    }
}
