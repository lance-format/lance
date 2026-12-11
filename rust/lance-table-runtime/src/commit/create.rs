// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use lance_core::datatypes::Schema;
use lance_core::{Error, Result};
use lance_io::object_store::ObjectStore;
use lance_table::feature_flags::{CoveringContract, ensure_can_write_manifest};
use lance_table::format::{
    BasePath, IndexMetadata, Manifest, ManifestBuildConfig, operation_may_change_schema, pb,
};
use lance_table::io::commit::{
    CommitError, CommitHandler, InitialManifestPublication, ManifestLocation, ManifestNamingScheme,
    commit_handler_from_url_and_store,
};
use lance_table::transaction::{Operation, Transaction, validate_operation};
use object_store::path::Path;
use prost::Message;

use crate::base::BaseReadConfig;
use crate::caches::{DSMetadataCache, ManifestTransactionKey};
use crate::refs::normalize_branch;
use crate::{Table, TableSession};

use super::CommitHooks;
use super::ManifestPublication;
use super::migration::fix_schema;
use super::publish::{
    CommitOutcome, cleanup_spilled_clone_files, cleanup_transaction_file, verify_commit_outcome,
    write_manifest_file_for_transaction, write_transaction_file,
};

/// Give a new table its field IDs. `inherited` IDs are an existing table's,
/// such as a MemWAL generation's, and may exceed the new-table limit.
pub fn assign_new_table_field_ids(schema: &mut Schema, inherited: bool) -> Result<()> {
    if inherited {
        schema.try_keep_field_ids()
    } else {
        schema.try_assign_new_table_field_ids()
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn commit_new_dataset(
    object_store: &ObjectStore,
    source_store: Option<&ObjectStore>,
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
        object_store,
        source_store,
        commit_handler,
        base_path,
        BaseReadConfig {
            uri,
            store_params: None,
            base_store_params: None,
            allow_external_blob_outside_bases: false,
            registry: session.store_registry(),
        },
        transaction,
        build_config,
        manifest_naming_scheme,
        metadata_cache,
        session,
        inherited_field_ids,
        hooks,
        None,
    )
    .await
}

/// [`commit_new_dataset`], also reporting whether the new manifest reached the
/// store: a caller that wrote files before committing reclaims them only when
/// this attempt's manifest is conclusively absent.
#[allow(clippy::too_many_arguments)]
pub async fn commit_new_dataset_with_publication(
    object_store: &ObjectStore,
    source_store: Option<&ObjectStore>,
    commit_handler: &Arc<dyn CommitHandler>,
    base_path: &Path,
    destination: BaseReadConfig<'_>,
    transaction: &Transaction,
    build_config: &ManifestBuildConfig,
    manifest_naming_scheme: ManifestNamingScheme,
    metadata_cache: &DSMetadataCache,
    session: Arc<TableSession>,
    inherited_field_ids: bool,
    hooks: CommitHooks<'_>,
    mut publication: Option<&mut ManifestPublication>,
) -> Result<(Manifest, ManifestLocation)> {
    let uri = destination.uri;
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
    let transaction = &transaction;
    validate_operation(None, &transaction.operation)?;
    let pb_transaction = pb::Transaction::try_from(transaction)?;
    let inline_transaction = hooks.inlines_transaction(
        pb_transaction.encoded_len(),
        build_config.disable_transaction_file(),
    )?;
    // Classified from the operation itself. Reading it back off the inline
    // copy would tie the verdict to the payload size instead.
    let may_change_schema = operation_may_change_schema(&pb_transaction);

    // Only spills reported by completed relocations belong to this attempt.
    let mut spilled_clone_files = Vec::new();
    let clone = if let Operation::Clone {
        is_shallow,
        ref_name,
        ref_version,
        ref_path,
        branch_name,
    } = &transaction.operation
    {
        let source = if let Some(source) = hooks.lifecycle.and_then(|hook| hook.clone_source()) {
            let branch = normalize_branch(ref_name.as_deref());
            if source.state.uri != *ref_path
                || source.manifest.version != *ref_version
                || normalize_branch(source.manifest.branch.as_deref()) != branch
            {
                return Err(Error::invalid_input(format!(
                    "Clone source does not match the requested URI, branch {branch}, and version {ref_version}"
                )));
            }
            source.state.validate_base_paths(&source.manifest)?;
            source.view().ensure_branch_exists().await?;
            let location = &source.state.manifest_location;
            let observed = source.state.object_store.stat(&location.path).await?;
            if location
                .e_tag
                .as_ref()
                .zip(observed.e_tag.as_ref())
                .is_some_and(|(expected, actual)| expected != actual)
            {
                return Err(Error::RefConflict {
                    message: format!(
                        "Clone source manifest changed for branch {branch}, version {ref_version}"
                    ),
                });
            }
            source.clone()
        } else {
            let registry = session.store_registry();
            let (store, path, handler) = if let Some(store) = source_store {
                (
                    Arc::new(store.clone()),
                    ObjectStore::extract_path_from_uri(registry, ref_path)?,
                    commit_handler.clone(),
                )
            } else {
                let (store, path) = ObjectStore::from_uri_and_params_for_authorized_read(
                    registry,
                    ref_path,
                    &Default::default(),
                )
                .await?;
                // DynamoDB handler initialization can make the enclosing commit future large.
                let handler =
                    Box::pin(commit_handler_from_url_and_store(ref_path, &None, &store)).await?;
                (store, path, handler)
            };
            let location = handler
                .resolve_version_location(&path, *ref_version, &store.inner)
                .await?;
            let manifest =
                Arc::new(Table::load_manifest(&store, &location, ref_path, &session).await?);
            if manifest.version != *ref_version
                || location.version != *ref_version
                || normalize_branch(manifest.branch.as_deref())
                    != normalize_branch(ref_name.as_deref())
            {
                return Err(Error::invalid_input(format!(
                    "Clone source manifest at '{ref_path}' does not match the requested branch and version {ref_version}"
                )));
            }
            Table::checkout_manifest(
                store,
                path,
                ref_path.clone(),
                manifest,
                location,
                session.clone(),
                handler,
                None,
                None,
                None,
                false,
            )
            .await?
        };
        let source_manifest = source.manifest.as_ref();
        ensure_can_write_manifest(source_manifest)?;
        let copy_managed_blobs = !is_shallow && source_manifest.has_managed_blobs();
        let new_base_id = BasePath::unused_id(source_manifest.base_paths.keys().copied())?;
        let mut manifest = if *is_shallow {
            source_manifest.shallow_clone(
                ref_name.clone(),
                ref_path.clone(),
                new_base_id,
                branch_name.clone(),
                String::new(),
            )
        } else {
            let mut manifest = source_manifest.clone();
            if !copy_managed_blobs {
                let has_blob_v2 = manifest
                    .schema
                    .fields_pre_order()
                    .any(|field| field.is_blob_v2());
                // External Blob v2 descriptors keep their registered base IDs.
                manifest
                    .base_paths
                    .retain(|_, base| has_blob_v2 && !base.is_dataset_root);
            }
            manifest.branch = None;
            manifest.tag = None;
            manifest.index_section = None;
            manifest.transaction_file = None;
            for fragment in Arc::make_mut(&mut manifest.fragments) {
                for file in fragment.referenced_lance_files_mut() {
                    file.base_id = None;
                }
                if let Some(deletion) = &mut fragment.deletion_file {
                    deletion.base_id = None;
                }
            }
            manifest
        };
        if !copy_managed_blobs {
            destination.validate_bases(&manifest)?;
        }

        let source_manifest_location = &source.state.manifest_location;
        // Prepare the cloned index metadata now: an uncloneable tagged FRI
        // history must be rejected before anything is written to the target.
        let indices = if let Some(index_section_pos) = source_manifest.index_section {
            let reader = source
                .state
                .object_store
                .open(&source_manifest_location.path)
                .await?;
            let section: pb::IndexSection =
                lance_io::utils::read_message(reader.as_ref(), index_section_pos).await?;
            let contract = CoveringContract::of(source_manifest);
            section
                .indices
                .into_iter()
                .map(|proto| IndexMetadata::from_manifest_proto(proto, contract))
                .collect::<Result<Vec<_>>>()?
        } else {
            vec![]
        };
        let mut updated_indices = Vec::with_capacity(indices.len());
        for mut index in indices {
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
                match crate::frag_reuse::relocate_tagged_entry_from_table(
                    &source,
                    &index,
                    base_remap,
                    object_store,
                    base_path,
                )
                .await
                {
                    Ok((relocated, spilled)) => {
                        index = relocated;
                        spilled_clone_files.extend(spilled);
                    }
                    Err(error) => {
                        cleanup_spilled_clone_files(object_store, &spilled_clone_files).await;
                        return Err(error);
                    }
                }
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
        if copy_managed_blobs {
            let prepared = async {
                let lifecycle = hooks.lifecycle.ok_or_else(|| Error::not_supported(
                    "A deep clone with managed blobs requires copying their payloads and descriptors",
                ))?;
                lifecycle
                    .copy_managed_blobs(source, object_store, base_path, uri, &mut manifest)
                    .await?;
                destination.validate_bases(&manifest)
            }
            .await;
            if let Err(error) = prepared {
                cleanup_spilled_clone_files(object_store, &spilled_clone_files).await;
                return Err(error);
            }
        }
        Some((manifest, updated_indices))
    } else {
        None
    };

    let transaction_file = if !build_config.disable_transaction_file() {
        match write_transaction_file(object_store, base_path, &pb_transaction).await {
            Ok(transaction_file) => transaction_file,
            Err(err) => {
                cleanup_spilled_clone_files(object_store, &spilled_clone_files).await;
                return Err(err);
            }
        }
    } else {
        String::new()
    };

    let (mut manifest, indices) = if let Some((mut manifest, indices)) = clone {
        manifest.transaction_file =
            (!transaction_file.is_empty()).then(|| transaction_file.clone());
        (manifest, indices)
    } else {
        transaction.build_manifest(None, vec![], &transaction_file, &build_config)?
    };

    if !manifest.uses_non_reusable_field_ids()
        && let Err(error) = fix_schema(&mut manifest)
    {
        cleanup_transaction_file(object_store, base_path, &transaction_file).await;
        cleanup_spilled_clone_files(object_store, &spilled_clone_files).await;
        return Err(error);
    }

    // Unknown until the attempt either returns its location or is read back
    // from the store: a custom handler may report failure after the manifest
    // landed, and a partial failure may stop anywhere.
    if let Some(publication) = publication.as_mut() {
        **publication = ManifestPublication::Unknown;
    }
    let mut submitted = false;
    let mut initial_publication = InitialManifestPublication::Unverified;
    let result = write_manifest_file_for_transaction(
        object_store,
        commit_handler.as_ref(),
        base_path,
        &mut manifest,
        if indices.is_empty() {
            None
        } else {
            Some(indices.clone())
        },
        &build_config,
        manifest_naming_scheme,
        inline_transaction.then(|| pb_transaction.into()),
        transaction,
        &mut submitted,
        Some(&mut initial_publication),
        may_change_schema,
        hooks,
    )
    .await;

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
                object_store,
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
            cleanup_transaction_file(object_store, base_path, &transaction_file).await;
            cleanup_spilled_clone_files(object_store, &spilled_clone_files).await;
            Err(error.into())
        }
        Err(CommitError::CommitConflict) => {
            // The dataset may "already exist" because this attempt's own
            // manifest write landed but returned an ambiguous error. Verify
            // before reporting a conflict (and before deleting the
            // transaction file a landed manifest would reference).
            let protected_loss = initial_publication == InitialManifestPublication::NotPublished;
            match verify_commit_outcome(
                object_store,
                commit_handler.as_ref(),
                base_path,
                manifest.version,
                (!protected_loss).then_some(manifest_naming_scheme),
                transaction,
                None,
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
                        cleanup_transaction_file(object_store, base_path, &transaction_file).await;
                        cleanup_spilled_clone_files(object_store, &spilled_clone_files).await;
                    }
                    record_new_dataset_commit(
                        metadata_cache,
                        session.as_ref(),
                        uri,
                        object_store,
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
            cleanup_transaction_file(object_store, base_path, &transaction_file).await;
            cleanup_spilled_clone_files(object_store, &spilled_clone_files).await;
            Err(Error::dataset_already_exists(base_path.to_string()))
        }
        Err(CommitError::OtherError(err)) => {
            match verify_commit_outcome(
                object_store,
                commit_handler.as_ref(),
                base_path,
                manifest.version,
                Some(manifest_naming_scheme),
                transaction,
                None,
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
                        object_store,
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
            cleanup_transaction_file(object_store, base_path, &transaction_file).await;
            cleanup_spilled_clone_files(object_store, &spilled_clone_files).await;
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
    object_store: &ObjectStore,
    transaction: &Transaction,
    manifest: &Manifest,
    location: &ManifestLocation,
) {
    if let Some(key) = ManifestTransactionKey::new(object_store, location) {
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
