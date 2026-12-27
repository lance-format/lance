// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use futures::StreamExt;
use lance_core::datatypes::Schema;
use lance_core::{Error, Result};
use lance_io::storage::Path;
use lance_io::storage::{Storage, StorageParams};
use lance_table::feature_flags::{
    CoveringContract, FLAG_STABLE_ROW_IDS, FLAG_TABLE_UUID, ensure_can_write_manifest,
};
use lance_table::format::{
    BasePath, IndexMetadata, Manifest, ManifestBuildConfig, operation_may_change_schema, pb,
};
use lance_table::io::commit::{
    CommitError, CommitHandler, InitialManifestPublication, ManifestLocation, ManifestNamingScheme,
    commit_handler_from_url_and_store,
};
use lance_table::system_index::mem_wal::{
    MEM_WAL_INDEX_NAME, generate_mem_wal_dir_id, load_mem_wal_index_details, mem_wal_dir_name,
    new_mem_wal_index_meta,
};
use lance_table::transaction::{Operation, Transaction, validate_operation};
use prost::Message;
use uuid::Uuid;

use crate::caches::{DSMetadataCache, ManifestTransactionKey};
use crate::{Table, TableSession};

use super::CommitHooks;
use super::ManifestPublication;
use super::artifacts::BaseArtifactPath;
use super::migration::fix_schema;
use super::publish::{
    CommitOutcome, cleanup_spilled_clone_files, cleanup_transaction_file, verify_commit_outcome,
    write_manifest_file_for_transaction, write_transaction_file,
};

struct CloneSource {
    store: Arc<Storage>,
    base_path: Path,
    commit_handler: Arc<dyn CommitHandler>,
    manifest: Manifest,
    manifest_location: ManifestLocation,
    new_base_id: u32,
    updated_indices: Vec<IndexMetadata>,
}

/// Mint a `dir_id` that differs from `exclude_dir_id` and whose directory
/// under `base_path` holds nothing yet.
async fn mint_mem_wal_dir_id(
    store: &Storage,
    base_path: &Path,
    uri: &str,
    exclude_dir_id: &str,
) -> Result<String> {
    loop {
        let dir_id = generate_mem_wal_dir_id(uri);
        if dir_id == exclude_dir_id {
            continue;
        }
        let prefix = base_path.clone().join(mem_wal_dir_name(&dir_id));
        let first = store
            .list(Some(&prefix))
            .next()
            .await
            .transpose()
            .map_err(|e| Error::io(format!("failed to list MemWAL directory {prefix}: {e}")))?;
        if first.is_none() {
            return Ok(dir_id);
        }
    }
}

/// Give a new table its field IDs. `inherited` IDs are an existing table's,
/// such as a MemWAL generation's, and may exceed the new-table limit.
pub fn assign_new_table_field_ids(schema: &mut Schema, inherited: bool) -> Result<()> {
    if inherited {
        schema.try_keep_field_ids()
    } else {
        schema.try_assign_new_table_field_ids()
    }
}

/// Build the manifest an action-set create applies its actions onto.
///
/// It represents the not-yet-existing dataset: version 0 (so the assembled
/// manifest is version 1), an empty schema and fragment list, and no bases.
/// The stable-row-id flag mirrors the commit's configuration, because the
/// builder refuses an action set that enables stable row ids on a manifest
/// without them; the assembled manifest carries the final flags.
fn create_seed_manifest(config: &ManifestBuildConfig) -> Manifest {
    let data_storage_format = config.storage_format().cloned().unwrap_or_default();
    let mut seed = Manifest::new(
        Schema::default(),
        Arc::new(Vec::new()),
        data_storage_format,
        HashMap::new(),
    );
    seed.version = 0;
    if config.use_stable_row_ids() {
        seed.reader_feature_flags |= FLAG_STABLE_ROW_IDS;
        seed.writer_feature_flags |= FLAG_STABLE_ROW_IDS;
    }
    seed
}

#[allow(clippy::too_many_arguments)]
pub async fn commit_new_dataset(
    storage: &Storage,
    source_store: Option<&Storage>,
    commit_handler: &Arc<dyn CommitHandler>,
    base_path: &Path,
    uri: &str,
    transaction: &Transaction,
    build_config: &ManifestBuildConfig,
    manifest_naming_scheme: ManifestNamingScheme,
    metadata_cache: &DSMetadataCache,
    session: Arc<TableSession>,
    inherited_field_ids: bool,
    hooks: CommitHooks<'_>,
) -> Result<(Manifest, ManifestLocation)> {
    commit_new_dataset_with_publication(
        storage,
        source_store,
        commit_handler,
        base_path,
        uri,
        transaction,
        build_config,
        manifest_naming_scheme,
        metadata_cache,
        session,
        inherited_field_ids,
        false,
        hooks,
        None,
        None,
        None,
        None,
        None,
    )
    .await
}

/// [`commit_new_dataset`], also reporting whether the new manifest reached the
/// store: a caller that wrote files before committing reclaims them only when
/// this attempt's manifest is conclusively absent.
#[allow(clippy::too_many_arguments)]
pub(super) async fn commit_new_dataset_with_publication(
    storage: &Storage,
    source_store: Option<&Storage>,
    commit_handler: &Arc<dyn CommitHandler>,
    base_path: &Path,
    uri: &str,
    transaction: &Transaction,
    build_config: &ManifestBuildConfig,
    manifest_naming_scheme: ManifestNamingScheme,
    metadata_cache: &DSMetadataCache,
    session: Arc<TableSession>,
    inherited_field_ids: bool,
    enable_table_uuid: bool,
    hooks: CommitHooks<'_>,
    mut publication: Option<&mut ManifestPublication>,
    source_snapshot: Option<&Table>,
    copied_indices: Option<&[IndexMetadata]>,
    store_params: Option<&StorageParams>,
    base_store_params: Option<&HashMap<String, StorageParams>>,
) -> Result<(Manifest, ManifestLocation)> {
    commit_handler.check_can_commit()?;
    super::transaction::ensure_prepared_on_published(transaction)?;
    let build_config = build_config
        .clone()
        .with_timestamp_nanos(hooks.timestamp_nanos());
    let mut transaction = transaction.clone();
    if let Operation::Overwrite { schema, .. } = &mut transaction.operation {
        assign_new_table_field_ids(schema, inherited_field_ids)?;
        schema.verify_primary_key()?;
    }
    // An action set carries its own schema and is validated action by action
    // while it is applied (on the empty seed manifest below); the legacy
    // fragment/schema checks only describe the Overwrite operation.
    let is_action_create = matches!(transaction.operation, Operation::CompositeOperation(_));
    let transaction = &transaction;
    if !is_action_create {
        validate_operation(None, &transaction.operation)?;
    }
    let pb_transaction = pb::Transaction::try_from(transaction)?;
    let inline_transaction = hooks.inlines_transaction(
        pb_transaction.encoded_len(),
        build_config.disable_transaction_file(),
    )?;
    // Classified from the operation itself. Reading it back off the inline
    // copy would tie the verdict to the payload size instead.
    let may_change_schema = operation_may_change_schema(&pb_transaction);

    // Files a shallow clone writes into the target before the manifest
    // commit; deleted again when the commit conclusively fails.
    let mut spilled_clone_files: Vec<Path> = Vec::new();
    let clone_source = if let Operation::Clone {
        is_shallow,
        ref_version,
        ref_path,
        ..
    } = &transaction.operation
    {
        let registry = session.store_registry();
        let (source_store, source_base_path, source_commit_handler) =
            if let Some(source) = source_snapshot {
                if source.state.uri != *ref_path || source.manifest.version != *ref_version {
                    return Err(Error::invalid_input(format!(
                        "clone references '{}' version {}, supplied source is '{}' version {}",
                        ref_path, ref_version, source.state.uri, source.manifest.version
                    )));
                }
                source.view().ensure_branch_exists().await?;
                (
                    source.state.storage.clone(),
                    source.state.base.clone(),
                    source.state.commit_handler.clone(),
                )
            } else if let Some(store) = source_store {
                (
                    Arc::new(store.clone()),
                    Storage::extract_path_from_uri(registry, ref_path)?,
                    commit_handler.clone(),
                )
            } else {
                // An implicit source uses its URI's provider and commit handler defaults.
                let (store, path) = Storage::from_uri_and_params_for_authorized_read(
                    registry,
                    ref_path,
                    &Default::default(),
                )
                .await?;
                // DynamoDB handler initialization can make the enclosing future large.
                let handler =
                    Box::pin(commit_handler_from_url_and_store(ref_path, &None, &store)).await?;
                (store, path, handler)
            };
        let source_manifest_location = source_commit_handler
            .resolve_version_location(&source_base_path, *ref_version, &source_store)
            .await?;
        // A deep clone may have spent hours copying files from this snapshot.
        // Never publish metadata from a different table under the same URI.
        // A cloned source may hold column groups on registered bases; resolve
        // them with the source table's bindings (or the target's grants).
        let (source_manifest, mut indices) = if let Some(source) = source_snapshot {
            ensure_can_write_manifest(source.manifest())?;
            super::transactions::load_checked_snapshot(source, source_manifest_location.clone())
                .await?
        } else {
            let source_storage = {
                let mut storage = crate::TableStorage::simple(
                    source_store.clone(),
                    source_base_path.clone(),
                    ref_path.to_string(),
                )
                .with_store_registry(session.store_registry());
                if let Some(params) = store_params {
                    storage = storage.with_store_params(params.clone());
                }
                if let Some(params) = base_store_params {
                    storage = storage.with_base_store_params(params.clone());
                }
                storage
            };
            let source_manifest = Table::load_manifest_with_storage(
                &source_storage,
                &source_manifest_location,
                &session,
            )
            .await?;

            ensure_can_write_manifest(&source_manifest)?;
            // Prepare the cloned index metadata now: an uncloneable tagged FRI
            // history must be rejected before anything is written to the target.
            let indices = if let Some(index_section_pos) = source_manifest.index_section {
                let reader = source_store.open(&source_manifest_location.path).await?;
                let section: pb::IndexSection =
                    lance_io::utils::read_message(reader.as_ref(), index_section_pos).await?;
                let contract = CoveringContract::of(&source_manifest);
                section
                    .indices
                    .into_iter()
                    .map(|proto| IndexMetadata::from_manifest_proto(proto, contract))
                    .collect::<Result<Vec<_>>>()?
            } else {
                vec![]
            };
            (source_manifest, indices)
        };
        // The manifest only records the offset of the index section. A changed
        // UUID at the same offset would point at files we never copied.
        if copied_indices.is_some_and(|copied| copied != indices) {
            return Err(Error::RefConflict {
                message: format!(
                    "Cannot deep clone version {ref_version} of {ref_path}: the source indices changed while copying"
                ),
            });
        }
        let new_base_id =
            lance_table::format::BasePath::unused_id(source_manifest.base_paths.keys().copied())?;
        // Resolve the new MemWAL identity before relocating any fragment
        // reuse entries, since relocation can spill files into the target.
        for index in &mut indices {
            if index.name == MEM_WAL_INDEX_NAME {
                let details = load_mem_wal_index_details(index.clone())?;
                let dir_id = mint_mem_wal_dir_id(storage, base_path, uri, &details.dir_id).await?;
                *index = new_mem_wal_index_meta(
                    source_manifest.version,
                    details.for_new_incarnation(dir_id),
                )?;
            }
        }
        let mut updated_indices = Vec::with_capacity(indices.len());
        for mut index in indices {
            if index.name == MEM_WAL_INDEX_NAME {
                updated_indices.push(index);
                continue;
            }
            if lance_table::system_index::frag_reuse::metadata::is_tagged(&index) {
                // Restamp the entry's row-map references through the clone's
                // base mapping and move the entry itself into the clone. A
                // shallow clone leaves the row-map files where they are; a
                // deep clone copies them into its own `_fri/` (the copy loop
                // in `deep_clone`), so every reference becomes local.
                let base_remap = if *is_shallow {
                    crate::frag_reuse::CloneBaseRemap::Shallow { new_base_id }
                } else {
                    crate::frag_reuse::CloneBaseRemap::Deep
                };
                let (relocated, spilled) = crate::frag_reuse::relocate_tagged_entry_for_clone(
                    &source_store,
                    &source_base_path,
                    &source_manifest,
                    session.store_registry(),
                    &index,
                    base_remap,
                    storage,
                    base_path,
                )
                .await?;
                index = relocated;
                spilled_clone_files.extend(spilled);
            } else if !*is_shallow {
                // Deep clone: keep metadata but normalize base to local.
                index.base_id = None;
            } else if index.base_id.is_none() {
                // Same rule as the data files in `Manifest::shallow_clone`:
                // only the source's own entries get the new base; entries
                // already stamped keep their ids, which carry over into
                // the clone's `base_paths` verbatim (a chained clone must
                // not restamp an origin-based index onto the middle hop).
                index.base_id = Some(new_base_id);
            }
            updated_indices.push(index);
        }
        Some(CloneSource {
            store: source_store,
            base_path: source_base_path,
            commit_handler: source_commit_handler,
            manifest: source_manifest,
            manifest_location: source_manifest_location,
            new_base_id,
            updated_indices,
        })
    } else {
        None
    };

    let transaction_file = if !build_config.disable_transaction_file() {
        match write_transaction_file(storage, base_path, &pb_transaction).await {
            Ok(transaction_file) => transaction_file,
            Err(err) => {
                cleanup_spilled_clone_files(storage, &spilled_clone_files).await;
                return Err(err);
            }
        }
    } else {
        String::new()
    };

    let staged = async {
        let (mut manifest, indices) = if let (
            Operation::Clone {
                is_shallow,
                ref_name,
                ref_path,
                branch_name,
                ..
            },
            Some(CloneSource {
                store: source_store,
                base_path: source_base_path,
                commit_handler: source_commit_handler,
                manifest: source_manifest,
                manifest_location: source_manifest_location,
                new_base_id,
                updated_indices,
            }),
        ) = (&transaction.operation, clone_source)
        {
            if *is_shallow {
                let new_manifest = source_manifest.shallow_clone(
                    ref_name.clone(),
                    ref_path.clone(),
                    new_base_id,
                    branch_name.clone(),
                    transaction_file.clone(),
                );
                (new_manifest, updated_indices)
            } else {
                // Deep clone: build a manifest that references local files (no external bases)
                let mut new_manifest = source_manifest.clone();
                if !source_manifest.has_managed_blobs() {
                    let has_blob_v2 = source_manifest
                        .schema
                        .fields_pre_order()
                        .any(|field| field.is_blob_v2());
                    // External Blob v2 descriptors keep their registered base IDs,
                    // while copied dataset files use the clone's root.
                    new_manifest
                        .base_paths
                        .retain(|_, base| has_blob_v2 && !base.is_dataset_root);
                }
                new_manifest.branch = None;
                new_manifest.tag = None;
                new_manifest.index_section = None; // will be rewritten below
                new_manifest.transaction_file =
                    (!transaction_file.is_empty()).then_some(transaction_file.clone());
                let mut new_frags = new_manifest.fragments.as_ref().clone();
                for f in &mut new_frags {
                    for df in f.referenced_lance_files_mut() {
                        df.base_id = None;
                    }
                    if let Some(d) = f.deletion_file.as_mut() {
                        d.base_id = None;
                    }
                }
                new_manifest.fragments = Arc::new(new_frags);

                if source_manifest.has_managed_blobs() {
                    let source = if let Some(source) = source_snapshot {
                        source.clone()
                    } else {
                        Table::checkout_manifest(
                            source_store,
                            source_base_path,
                            ref_path.clone(),
                            Arc::new(source_manifest),
                            source_manifest_location,
                            session.clone(),
                            source_commit_handler,
                            None,
                            None,
                            None,
                            false,
                        )
                        .await?
                    };
                    let lifecycle = hooks.lifecycle.ok_or_else(|| Error::not_supported(
                        "A deep clone with managed blobs requires copying their payloads and descriptors",
                    ))?;
                    lifecycle
                        .copy_managed_blobs(source, storage, base_path, uri, &mut new_manifest)
                        .await?;
                }

                (new_manifest, updated_indices)
            }
        } else if is_action_create {
            // A V2 composite is a delta, so the manifest builder applies it onto
            // a manifest. A new dataset has none yet: an empty seed at version 0
            // stands in, and the built manifest is the table's first version.
            // Ids come from the allocator's empty high-water marks, so field ids
            // start at 0 and base ids at 1, as a legacy create assigns them.
            let seed = create_seed_manifest(&build_config);
            let (manifest, indices) = transaction.build_manifest(
                Some(&seed),
                vec![],
                &transaction_file,
                &build_config,
            )?;
            (manifest, indices)
        } else {
            let (manifest, indices) =
                transaction.build_manifest(None, vec![], &transaction_file, &build_config)?;
            (manifest, indices)
        };

        // Branches keep the source UUID. Independent clones inherit only the opt-in.
        let assign_uuid = match transaction.operation {
            Operation::Clone { .. } => manifest.branch.is_none() && manifest.table_uuid.is_some(),
            _ => enable_table_uuid,
        };
        if assign_uuid {
            manifest.table_uuid = Some(Uuid::new_v4());
            manifest.writer_feature_flags |= FLAG_TABLE_UUID;
        }

        if !manifest.uses_non_reusable_field_ids() {
            fix_schema(&mut manifest)?;
        }
        Ok((manifest, indices))
    }
    .await;
    let (mut manifest, indices) = match staged {
        Ok(staged) => staged,
        Err(error) => {
            // No manifest write can have referenced these staged files yet.
            cleanup_transaction_file(storage, base_path, &transaction_file).await;
            cleanup_spilled_clone_files(storage, &spilled_clone_files).await;
            return Err(error);
        }
    };

    // Unknown until the attempt either returns its location or is read back
    // from the store: a custom handler may report failure after the manifest
    // landed, and a partial failure may stop anywhere.
    if let Some(publication) = publication.as_mut() {
        **publication = ManifestPublication::Unknown;
    }
    let mut submitted = false;
    let mut initial_publication = InitialManifestPublication::Unverified;
    // Content-addressed group objects this attempt created; reclaimed only when
    // publication is confirmed not to have landed.
    let mut written_group_objects: Vec<BaseArtifactPath> = Vec::new();
    let result = write_manifest_file_for_transaction(
        || {
            let mut storage =
                crate::TableStorage::simple(Arc::new(storage.clone()), base_path.clone(), uri)
                    .with_store_registry(session.store_registry());
            if let Some(params) = store_params {
                storage = storage.with_store_params(params.clone());
            }
            if let Some(params) = base_store_params {
                storage = storage.with_base_store_params(params.clone());
            }
            storage
        },
        storage,
        commit_handler.as_ref(),
        base_path,
        &mut manifest,
        None,
        if indices.is_empty() {
            None
        } else {
            Some(indices.clone())
        },
        Some(indices.iter().map(|index| index.uuid).collect()),
        &build_config,
        manifest_naming_scheme,
        inline_transaction.then(|| pb_transaction.into()),
        transaction,
        &mut submitted,
        Some(&mut initial_publication),
        may_change_schema,
        Some(metadata_cache),
        hooks,
        Some(&mut written_group_objects),
    )
    .await;

    // Verification reads a foreign or own manifest at the attempted version
    // through the same base bindings as the commit itself.
    let mut verify_storage =
        crate::TableStorage::simple(Arc::new(storage.clone()), base_path.clone(), uri)
            .with_store_registry(session.store_registry());
    if let Some(params) = store_params {
        verify_storage = verify_storage.with_store_params(params.clone());
    }
    if let Some(params) = base_store_params {
        verify_storage = verify_storage.with_base_store_params(params.clone());
    }

    // TODO: Allow Append or Overwrite mode to retry using `commit_transaction`
    // if there is a conflict.
    match result {
        Ok(manifest_location) => {
            if let Some(publication) = publication.as_mut() {
                **publication = ManifestPublication::Published(manifest.version);
            }
            record_new_dataset_commit(
                metadata_cache,
                session.as_ref(),
                uri,
                storage,
                transaction,
                &manifest,
                &manifest_location,
            )
            .await;
            Ok((manifest, manifest_location))
        }
        Err(error) if initial_publication == InitialManifestPublication::Published => {
            // A post-link durability failure cannot retract the visible manifest.
            if let Some(publication) = publication.as_mut() {
                **publication = ManifestPublication::Published(manifest.version);
            }
            Err(error.into())
        }
        Err(error) if !submitted => {
            if let Some(publication) = publication.as_mut() {
                **publication = ManifestPublication::NotPublished;
            }
            cleanup_transaction_file(storage, base_path, &transaction_file).await;
            cleanup_spilled_clone_files(storage, &spilled_clone_files).await;
            reclaim_group_objects_after_failed_publish(
                &verify_storage,
                storage,
                base_path,
                commit_handler.as_ref(),
                session.as_ref(),
                &manifest.base_paths,
                Some(manifest.version),
                manifest_naming_scheme,
                &written_group_objects,
            )
            .await;
            Err(error.into())
        }
        Err(CommitError::CommitConflict) => {
            // The dataset may "already exist" because this attempt's own
            // manifest write landed but returned an ambiguous error. Verify
            // before reporting a conflict (and before deleting the
            // transaction file a landed manifest would reference).
            let protected_loss = initial_publication == InitialManifestPublication::NotPublished;
            match verify_commit_outcome(
                storage,
                commit_handler.as_ref(),
                base_path,
                manifest.version,
                (!protected_loss).then_some(manifest_naming_scheme),
                transaction,
                None,
                &verify_storage,
            )
            .await
            {
                CommitOutcome::Ours {
                    manifest: committed_manifest,
                    location,
                } => {
                    if let Some(publication) = publication.as_mut() {
                        **publication = ManifestPublication::Published(committed_manifest.version);
                    }
                    let committed_manifest = *committed_manifest;
                    if protected_loss {
                        // Each submission has its own sidecar and relocated
                        // files, even when it submits the same transaction.
                        cleanup_transaction_file(storage, base_path, &transaction_file).await;
                        cleanup_spilled_clone_files(storage, &spilled_clone_files).await;
                    }
                    record_new_dataset_commit(
                        metadata_cache,
                        session.as_ref(),
                        uri,
                        storage,
                        transaction,
                        &committed_manifest,
                        &location,
                    )
                    .await;
                    return Ok((committed_manifest, location));
                }
                CommitOutcome::Foreign { .. } | CommitOutcome::Absent if protected_loss => {}
                CommitOutcome::Foreign { .. } if commit_handler.is_manifest_write_once() => {}
                // An outstanding manifest write can complete after this read.
                CommitOutcome::Absent | CommitOutcome::Foreign { .. } => {
                    return Err(Error::dataset_already_exists(base_path.to_string()));
                }
                CommitOutcome::Unknown => {
                    return Err(Error::commit_status_unknown_source(
                        manifest.version,
                        "dataset creation reported a conflict but the manifest could not \
                         be read back for verification"
                            .to_string()
                            .into(),
                    ));
                }
            }
            if let Some(publication) = publication.as_mut() {
                **publication = ManifestPublication::NotPublished;
            }
            cleanup_transaction_file(storage, base_path, &transaction_file).await;
            cleanup_spilled_clone_files(storage, &spilled_clone_files).await;
            reclaim_group_objects_after_failed_publish(
                &verify_storage,
                storage,
                base_path,
                commit_handler.as_ref(),
                session.as_ref(),
                &manifest.base_paths,
                Some(manifest.version),
                manifest_naming_scheme,
                &written_group_objects,
            )
            .await;
            Err(Error::dataset_already_exists(base_path.to_string()))
        }
        Err(CommitError::OtherError(err)) => {
            match verify_commit_outcome(
                storage,
                commit_handler.as_ref(),
                base_path,
                manifest.version,
                Some(manifest_naming_scheme),
                transaction,
                None,
                &verify_storage,
            )
            .await
            {
                CommitOutcome::Ours {
                    manifest: committed_manifest,
                    location,
                } => {
                    if let Some(publication) = publication.as_mut() {
                        **publication = ManifestPublication::Published(committed_manifest.version);
                    }
                    let committed_manifest = *committed_manifest;
                    record_new_dataset_commit(
                        metadata_cache,
                        session.as_ref(),
                        uri,
                        storage,
                        transaction,
                        &committed_manifest,
                        &location,
                    )
                    .await;
                    if commit_handler.propagate_commit_error_after_success() {
                        return Err(err);
                    }
                    return Ok((committed_manifest, location));
                }
                CommitOutcome::Foreign { .. } if commit_handler.is_manifest_write_once() => {
                    if let Some(publication) = publication.as_mut() {
                        **publication = ManifestPublication::NotPublished;
                    }
                }
                CommitOutcome::Absent | CommitOutcome::Foreign { .. } => return Err(err),
                CommitOutcome::Unknown => {
                    return Err(Error::commit_status_unknown_source(
                        manifest.version,
                        Box::new(err),
                    ));
                }
            }
            cleanup_transaction_file(storage, base_path, &transaction_file).await;
            cleanup_spilled_clone_files(storage, &spilled_clone_files).await;
            reclaim_group_objects_after_failed_publish(
                &verify_storage,
                storage,
                base_path,
                commit_handler.as_ref(),
                session.as_ref(),
                &manifest.base_paths,
                Some(manifest.version),
                manifest_naming_scheme,
                &written_group_objects,
            )
            .await;
            Err(err)
        }
    }
}

/// Cache bookkeeping for a successful new-dataset commit, shared by the
/// direct-success and verified-own-commit paths of [`commit_new_dataset`].
async fn record_new_dataset_commit(
    metadata_cache: &DSMetadataCache,
    session: &TableSession,
    uri: &str,
    storage: &Storage,
    transaction: &Transaction,
    manifest: &Manifest,
    location: &ManifestLocation,
) {
    if let Some(key) = ManifestTransactionKey::new(storage, location) {
        metadata_cache
            .insert_with_key(&key, Arc::new(transaction.clone()))
            .await;
    }

    let manifest_key = crate::caches::ManifestKey {
        version: location.version,
        e_tag: location.e_tag.as_deref(),
    };
    metadata_cache
        .insert_with_key(&manifest_key, Arc::new(manifest.clone()))
        .await;
    session.record_cached_manifest_version(uri, location.version);
}

/// Reclaim content-addressed column-group objects a failed publication created.
///
/// The destination's visible manifest is authoritative: a concurrent writer may
/// have won the race with a manifest that names the same content-addressed
/// object, so an object referenced there is kept. When the visible state cannot
/// be established, every candidate is kept for the per-base GC. Candidates are
/// deleted through the store of the base they were written to, never through the
/// root store for a base-local object.
///
/// A new-dataset create has no manifest when it fails before publication, so a
/// missing latest manifest is only conclusive after probing the attempted
/// version (`attempted_version`); an existing dataset (a detached commit) must
/// already have a visible manifest, so a missing one keeps every candidate.
#[allow(clippy::too_many_arguments)]
pub(super) async fn reclaim_group_objects_after_failed_publish(
    table_storage: &crate::TableStorage,
    storage: &Storage,
    base_path: &Path,
    commit_handler: &dyn CommitHandler,
    session: &TableSession,
    attempted_base_paths: &HashMap<u32, BasePath>,
    attempted_version: Option<u64>,
    naming_scheme: ManifestNamingScheme,
    candidates: &[BaseArtifactPath],
) {
    if candidates.is_empty() {
        return;
    }
    // Resolve the reference set from the manifest that is actually visible.
    let mut referenced: HashSet<(Option<u32>, String)> = HashSet::new();
    let mut visible_base_paths: Option<HashMap<u32, BasePath>> = None;
    let mut keep_all = false;
    match commit_handler
        .resolve_latest_location(base_path, storage)
        .await
    {
        Ok(location) => {
            match Table::load_manifest_with_storage(table_storage, &location, session).await {
                Ok(manifest) => {
                    for reference in &manifest.column_manifests {
                        let base_id = match manifest.group_base_id(reference.group_id) {
                            Ok(base_id) => base_id,
                            Err(error) => {
                                log::warn!(
                                    "Failed to resolve the base of retained column-group {} while \
                                     reclaiming failed-publish artifacts; keeping every candidate \
                                     for GC: {error}",
                                    reference.group_id
                                );
                                keep_all = true;
                                break;
                            }
                        };
                        match table_storage
                            .group_manifest_location_for_base(&manifest, reference, base_id)
                            .await
                        {
                            Ok((_, full_path)) => {
                                referenced.insert((base_id, full_path.to_string()));
                            }
                            Err(error) => {
                                log::warn!(
                                    "Failed to resolve retained column-group object for group {} \
                                     while reclaiming failed-publish artifacts; keeping every \
                                     candidate for GC: {error}",
                                    reference.group_id
                                );
                                keep_all = true;
                                break;
                            }
                        }
                    }
                    visible_base_paths = Some(manifest.base_paths.clone());
                }
                Err(error) => {
                    log::warn!(
                        "Failed to read the visible manifest while reclaiming failed-publish \
                         artifacts; keeping every candidate for GC: {error}"
                    );
                    keep_all = true;
                }
            }
        }
        Err(error) if error.is_not_found() => {
            // A new dataset has no manifest when creation fails before
            // publication. Probe the attempted version too, because a handler
            // may have written the version file without updating the latest
            // pointer; a visible manifest must keep its references.
            match attempted_version {
                Some(version) => {
                    match commit_handler
                        .version_exists(base_path, version, storage, naming_scheme)
                        .await
                    {
                        Ok(false) => {}
                        Ok(true) => {
                            log::warn!(
                                "A manifest exists at version {version} while reclaiming \
                                 failed-publish artifacts; keeping every candidate for GC"
                            );
                            keep_all = true;
                        }
                        Err(error) => {
                            log::warn!(
                                "Failed to probe version {version} while reclaiming failed-publish \
                                 artifacts; keeping every candidate for GC: {error}"
                            );
                            keep_all = true;
                        }
                    }
                }
                None => {
                    log::warn!(
                        "The latest manifest is missing while reclaiming failed-publish \
                         artifacts; keeping every candidate for GC"
                    );
                    keep_all = true;
                }
            }
        }
        Err(error) => {
            log::warn!(
                "Failed to resolve the latest manifest while reclaiming failed-publish \
                 artifacts; keeping every candidate for GC: {error}"
            );
            keep_all = true;
        }
    }
    if keep_all {
        return;
    }
    for artifact in candidates {
        if referenced.contains(&(artifact.base_id, artifact.path.to_string())) {
            continue;
        }
        let store = match artifact.base_id {
            None => Arc::new(storage.clone()),
            Some(base_id) => {
                let base_paths = visible_base_paths
                    .as_ref()
                    .filter(|paths| paths.contains_key(&base_id))
                    .unwrap_or(attempted_base_paths);
                match table_storage.group_base_location(base_paths, base_id).await {
                    Ok((store, _)) => store,
                    Err(error) => {
                        log::warn!(
                            "Leaving column-group object '{}' on base {base_id} for per-base GC: \
                             cannot resolve base store: {error}",
                            artifact.path
                        );
                        continue;
                    }
                }
            }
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
