// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Resource admission for BTree and Bitmap builds.
//!
//! A single build pool covers request configuration, training reads, sorting,
//! index writes, and publication. Decoded Arrow buffers retain their read and
//! decode reservations into sorting. Rechunking charges any copied storage and
//! restores the fixed row count for BTree pages, with a possible short final
//! page. External sort runs use the invocation's scratch quota, and their
//! merges share the build pool.
//!
//! Independent segments and uncommitted builds write a staged coverage receipt
//! when eligible. Unsplit optimize rebuilds selected fragments and publishes
//! all modified indices in one transaction.

use std::sync::Arc;

use lance_core::{
    Error, Result,
    cache::DeepSizeOf,
    utils::tokio::{MemoryOwned, cpu_task_with_resources},
};
use lance_encoding::EncodingsIo;
use lance_file::LanceEncodingsIo;
use lance_index::resources::{IndexBuildOptions, IndexBuildResources};
use lance_io::{
    scheduler::{ScanScheduler, SchedulerConfig},
    utils::CachedFileSize,
};
use lance_table::{
    feature_flags::CoveringContract,
    format::{IndexMetadata, Manifest, pb},
};
use prost::Message;

use crate::{Dataset, dataset::transaction::Transaction, session::Session};

mod metadata;
mod publication;

// Common small manifests/catalogs need only microseconds of CPU work. Avoid a
// pool roundtrip; larger payloads may contain substantial repeated-field work.
const INLINE_METADATA_BYTES: usize = 4096;

impl Dataset {
    /// Admit an invocation before allocating binding-owned copies of supplied models.
    ///
    /// Returns `None` when neither an operation limit nor a process policy is
    /// configured. Otherwise, wait for the complete grant, then pass it to
    /// [`crate::index::CreateIndexBuilder::with_index_build_resources`] with the
    /// same operation options. Do not acquire another context for that build.
    /// The session's scratch backend is preserved.
    ///
    /// ```
    /// # use lance::{Dataset, IndexBuildOptions};
    /// # async fn example(dataset: &Dataset) -> lance::Result<()> {
    /// let options = IndexBuildOptions { memory_limit_bytes: Some(64 * 1024 * 1024), ..Default::default() };
    /// let resources = dataset.acquire_index_build_resources(options).await?;
    /// assert!(resources.is_some());
    /// # Ok(())
    /// # }
    /// ```
    pub async fn acquire_index_build_resources(
        &self,
        options: lance_index::resources::IndexBuildOptions,
    ) -> Result<Option<Arc<IndexBuildResources>>> {
        let coordinator = lance_index::resources::admission::process_index_build_coordinator();
        let options = lance_index::resources::admission::resolve_index_build_options(
            options,
            coordinator.as_deref(),
        )?;
        if !options.is_bounded() {
            return Ok(None);
        }
        IndexBuildResources::acquire(options, self.session.shared_spill_store())
            .await
            .map(Some)
    }
}

pub(super) async fn read_indices(
    dataset: &Dataset,
    resources: &IndexBuildResources,
) -> Result<MemoryOwned<Vec<IndexMetadata>>> {
    check_cleanup(&dataset.manifest)?;
    let pool = resources.scratch_memory_pool();
    let _control = pool.reserve("index manifest read controller", 16384)?;
    let Some(offset) = dataset.manifest.index_section else {
        return MemoryOwned::try_new(pool.as_ref(), "empty index metadata", 4096, || {
            Ok(Vec::new())
        });
    };
    let offset = u64::try_from(offset)
        .map_err(|_| Error::invalid_input("index section offset exceeds u64"))?;
    let storage = dataset.table_state.storage.clone();
    let scan = ScanScheduler::new(storage.clone(), SchedulerConfig::max_bandwidth(&storage));
    let file = scan
        .open_file_with_payload_read_budget(
            &dataset.table_state.manifest_location.path,
            0,
            &CachedFileSize::unknown(),
            resources.payload_read_budget(),
        )
        .await?;
    let io = Arc::new(LanceEncodingsIo::new(file));
    let prefix_end = offset
        .checked_add(4)
        .ok_or_else(|| Error::invalid_input("index section prefix offset overflow"))?;
    let mut prefix = io.submit_request(vec![offset..prefix_end], 0).await?;
    let prefix = prefix
        .pop()
        .ok_or_else(|| Error::internal("missing manifest index prefix"))?;
    let prefix: [u8; 4] = prefix.as_ref().try_into().map_err(|_| {
        Error::corrupt_file_named("index_manifest", "truncated index section length")
    })?;
    let length = u32::from_le_bytes(prefix) as usize;
    let end = prefix_end
        .checked_add(length as u64)
        .ok_or_else(|| Error::invalid_input("index section payload offset overflow"))?;
    let mut input = io.submit_request(vec![prefix_end..end], 0).await?;
    let input = Arc::new(
        input
            .pop()
            .ok_or_else(|| Error::internal("missing manifest index payload"))?,
    );
    let workspace = preflight(
        resources,
        "index metadata preflight",
        metadata::Kind::IndexSection,
        input.clone(),
    )
    .await?;
    let decode = input.clone();
    let contract = CoveringContract::of(&dataset.manifest);
    let indices: MemoryOwned<Vec<IndexMetadata>> =
        cpu_task_with_resources(pool, "index metadata", workspace, input, move || {
            pb::IndexSection::decode(decode.as_ref().as_ref())?
                .indices
                .into_iter()
                .map(|proto| IndexMetadata::from_manifest_proto(proto, contract))
                .collect()
        })?
        .await?;
    for entry in indices
        .value()
        .iter()
        .filter(|index| index.name == lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME)
    {
        publication::validate_frag_reuse(dataset, entry, resources).await?;
    }
    Ok(indices)
}

/// Inspect charged raw input without constructing decoded metadata. Larger
/// inputs retain input/workspace on the CPU task even if the caller is cancelled.
async fn preflight(
    resources: &IndexBuildResources,
    stage: &'static str,
    kind: metadata::Kind,
    input: Arc<bytes::Bytes>,
) -> Result<usize> {
    if input.len() <= INLINE_METADATA_BYTES {
        let _workspace = resources.scratch_memory_pool().reserve(stage, 64 << 10)?;
        return metadata::estimate(kind, input.as_ref().as_ref());
    }
    let inspect = input.clone();
    // Fixed-depth wire traversal plus prost's bounded unknown-group stack and
    // contextual error construction; task-control allocations are separate.
    let sized = cpu_task_with_resources(
        resources.scratch_memory_pool(),
        stage,
        64 << 10,
        input,
        move || metadata::estimate(kind, inspect.as_ref().as_ref()),
    )?
    .await?;
    let (bytes, owner) = sized.into_parts();
    drop(owner);
    Ok(bytes)
}

pub(super) fn check_build_target(dataset: &Dataset) -> Result<()> {
    dataset.ensure_published()?;
    if !dataset.table_state.storage.has_direct_local_paths()
        || !dataset.table_state.commit_handler.is_manifest_write_once()
        || dataset.manifest.branch.is_some()
        || !dataset.manifest.base_paths.is_empty()
        || dataset.manifest.schema.has_dictionary_types()
    {
        return Err(Error::not_supported(
            "bounded scalar builds require a local main-branch table with a single storage base and a dictionary-free schema",
        ));
    }
    check_cleanup(&dataset.manifest)
}

fn check_cleanup(manifest: &Manifest) -> Result<()> {
    if lance_table::feature_flags::auto_cleanup_interval(manifest).is_some() {
        return Err(Error::not_supported(
            "bounded scalar builds require automatic version cleanup to be disabled",
        ));
    }
    Ok(())
}

pub(super) fn check_publication_target(dataset: &Dataset) -> Result<()> {
    if dataset
        .table_state
        .commit_handler
        .version_tag_resolver()
        .is_some()
    {
        return Err(Error::not_supported(
            "bounded index publication does not support managed history",
        ));
    }
    if !dataset
        .table_state
        .commit_handler
        .supports_bounded_local_manifest_publication()
    {
        return Err(Error::not_supported(
            "bounded index publication requires a commit handler that supports staged local manifest publication",
        ));
    }
    check_publication_manifest(&dataset.manifest)
}

fn check_publication_manifest(manifest: &Manifest) -> Result<()> {
    if !lance_table_runtime::commit::manifest_can_skip_migration(
        manifest,
        manifest.writer_version.is_none(),
    ) {
        return Err(Error::not_supported(
            "bounded index publication requires complete manifest fragment metadata to skip migration",
        ));
    }
    Ok(())
}

pub(super) fn should_train(dataset: &Dataset, train: bool) -> Result<bool> {
    if !train || dataset.manifest.fragments.is_empty() {
        return Ok(false);
    }
    if dataset.manifest.writer_version.is_none() {
        return Err(Error::not_supported(
            "bounded index training requires trusted manifest fragment row counts",
        ));
    }
    let mut has_rows = false;
    for fragment in dataset.manifest.fragments.iter() {
        let rows = fragment.num_rows().ok_or_else(|| {
            Error::not_supported(format!(
                "bounded index training requires trusted manifest row counts for fragment {}",
                fragment.id
            ))
        })?;
        has_rows |= rows > 0;
    }
    Ok(has_rows)
}

pub(super) async fn resolve_context(
    dataset: &Dataset,
    options: IndexBuildOptions,
    prepared: Option<&Arc<IndexBuildResources>>,
) -> Result<Option<Arc<IndexBuildResources>>> {
    if let Some(prepared) = prepared {
        let coordinator = lance_index::resources::admission::process_index_build_coordinator();
        let resolved = lance_index::resources::admission::resolve_index_build_options(
            options,
            coordinator.as_deref(),
        )?;
        if !resolved.is_bounded() || prepared.options() != &resolved {
            return Err(Error::invalid_input(
                "prepared index build resources do not match the resolved build options",
            ));
        }
        Ok(Some(prepared.clone()))
    } else {
        dataset.acquire_index_build_resources(options).await
    }
}

pub(super) fn reserve_publication(
    dataset: &Dataset,
    indices: &[IndexMetadata],
    resources: &IndexBuildResources,
) -> Result<Box<dyn Send + Sync>> {
    let pool = resources.scratch_memory_pool();
    let traversal = dataset
        .manifest
        .fragments
        .len()
        .checked_mul(4096)
        .and_then(|bytes| bytes.checked_add(64 << 10))
        .ok_or_else(|| Error::invalid_input("index publication sizing workspace overflow"))?;
    let _traversal = pool.reserve("index publication sizing", traversal)?;
    let bytes = indices
        .iter()
        .try_fold(dataset.manifest.deep_size_of(), |bytes, index| {
            bytes.checked_add(index.deep_size_of())
        })
        .and_then(|bytes| bytes.checked_mul(32))
        .and_then(|bytes| bytes.checked_add(1 << 20))
        .ok_or_else(|| Error::invalid_input("index publication metadata workspace overflow"))?;
    pool.reserve("index publication metadata", bytes)
}

pub(super) async fn commit(
    dataset: &mut Dataset,
    mut transaction: Transaction,
    indices: &[IndexMetadata],
    resources: &Arc<IndexBuildResources>,
    publication_owner: Box<dyn Send + Sync>,
) -> Result<()> {
    use lance_table::io::commit::CommitConfig;
    use lance_table_runtime::commit::{CommitHooks, CommitTransactionOptions};

    let bytes = transaction
        .deep_size_of()
        .checked_mul(32)
        .ok_or_else(|| Error::invalid_input("index transaction workspace overflow"))?;
    let pool = resources.scratch_memory_pool();
    let transaction_owner = pool.reserve("index transaction metadata", bytes)?;
    let storage = dataset.table_state.storage.clone();
    let handler = dataset.table_state.commit_handler.clone();
    let latest = handler
        .resolve_latest_location(&dataset.table_state.base, &storage)
        .await?;
    if latest.version < dataset.version_id() {
        return Err(Error::retryable_commit_conflict_source(
            dataset.version_id(),
            "index build snapshot is no longer the current table".into(),
        ));
    }
    let scanned = dataset.manifest_location();
    if latest.version == dataset.version_id() {
        if latest.path != scanned.path
            || latest.naming_scheme != scanned.naming_scheme
            || latest.e_tag != scanned.e_tag
            || latest.identity != scanned.identity
        {
            return Err(Error::retryable_commit_conflict_source(
                dataset.version_id(),
                "index build snapshot changed before publication".into(),
            ));
        }
    } else {
        let base = handler
            .resolve_version_location(&dataset.table_state.base, dataset.version_id(), &storage)
            .await?;
        let (registered, _) =
            publication::read_version(&storage, &dataset.table_state.base, &base, resources)
                .await?;
        if !lance_table_runtime::commit::same_read_snapshot(&dataset.manifest, registered.value()) {
            return Err(Error::retryable_commit_conflict_source(
                dataset.version_id(),
                "index build snapshot no longer matches the published table".into(),
            ));
        }
    }
    let private = Arc::new(Session::new(0, 0, dataset.session.store_registry()));
    let mut working = dataset.clone();
    working
        .table_state
        .set_session(private.table_session.clone());
    working.session = private;
    let advanced;
    let mut catch_up_owner = None;
    let indices = if latest.version > dataset.version_id() {
        // Only append and fragment ID reservation preserve all the index input
        // and catalog state. Other operations need a fresh coverage decision.
        let mut head = None;
        for version in dataset.version_id() + 1..=latest.version {
            let location = if version == latest.version {
                latest.clone()
            } else {
                handler
                    .resolve_version_location(&dataset.table_state.base, version, &storage)
                    .await?
            };
            let (manifest, committed) = publication::read_version(
                &storage,
                &dataset.table_state.base,
                &location,
                resources,
            )
            .await?;
            if version == latest.version {
                check_cleanup(manifest.value())?;
                check_publication_manifest(manifest.value())?;
            }
            let supported = committed.as_ref().is_some_and(|txn| {
                matches!(
                    txn.value().operation,
                    Some(
                        pb::transaction::Operation::Append(_)
                            | pb::transaction::Operation::ReserveFragments(_)
                    ),
                )
            });
            if !supported || manifest.value().table_uuid != dataset.manifest.table_uuid {
                return Err(Error::retryable_commit_conflict_source(
                    version,
                    "index publication requires a fresh build after a concurrent table change"
                        .into(),
                ));
            }
            if version == latest.version {
                head = Some((manifest, location));
            }
        }
        let (manifest, location) =
            head.ok_or_else(|| Error::internal("missing index publication head"))?;
        let (manifest, owner) = manifest.into_parts();
        working.set_manifest(Arc::new(manifest), location);
        check_build_target(&working)?;
        advanced = read_indices(&working, resources).await?;
        catch_up_owner = Some((
            owner,
            reserve_publication(&working, advanced.value(), resources)?,
        ));
        transaction.read_version = working.version_id();
        advanced.value().as_slice()
    } else {
        indices
    };
    working
        .table_state
        .set_admitted_index_metadata(Arc::new(indices.to_vec()));
    let table = working.table_view().to_table();
    let config = CommitConfig {
        skip_auto_cleanup: true,
        num_retries: 0,
    };
    let build_config = Default::default();
    let options = CommitTransactionOptions::new(
        &build_config,
        &config,
        working.table_state.manifest_location.naming_scheme,
    )
    .with_checked_manifest(transaction.read_version);
    let publication = publication::Publication::new(
        resources,
        Arc::new((publication_owner, transaction_owner, catch_up_owner)),
    );
    let (manifest, location) = lance_table_runtime::commit::commit_transaction(
        &table,
        &storage,
        handler.as_ref(),
        &transaction,
        options,
        CommitHooks {
            lifecycle: Some(&publication),
            index: Some(&publication),
        },
    )
    .await?;
    dataset.set_manifest(Arc::new(manifest), location);
    Ok(())
}
