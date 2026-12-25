// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Ownership and durability for bounded index publication.
//!
//! A resident catalog retains its decode allowance while callers inspect or
//! copy it. Publication reserves 32 times the deep size of the existing
//! manifest and catalog plus 1 MiB, and separately reserves 32 times the deep
//! size of the transaction. Catch-up and verification use the same wire
//! preflight as the catalog reader. A private session keeps temporary metadata
//! out of the caller's caches. Carried-over index entries with unknown file
//! lists stay unknown, since directory listing size is independent of the
//! admitted catalog size. New entries keep the writer's file descriptors.
//!
//! Serialization uses the publication and transaction allowances. The native
//! staged writer separately charges its copied buffers and retains the owners
//! through dispatched writes and cleanup. Bounded commits require a handler
//! that uses the staged writer and an accounted final handoff. Admission
//! refuses managed history because its ordinary listing and snapshot reads
//! would run outside the build grant.
//!
//! The final handoff transfers the temporary manifest cleanup token and the
//! grant to the create-only link worker. Before dispatch, dropping the attempt
//! reclaims the temporary manifest, index files, and owned transaction sidecar.
//! After dispatch, the registry preserves index outputs until the publication
//! outcome can be resolved. Cleanup retries retain the temporary file's token
//! and grant. An absent parent completes directory cleanup once the owned
//! temporary names are gone.
//!
//! With local durability enabled, the final link requires a successful
//! directory sync. Verification can confirm that a manifest landed and
//! preserve its files, while reporting a durability error if neither the
//! final link nor cleanup synced the directory.

use std::{
    fmt,
    sync::{Arc, Mutex},
};

use lance_core::{
    Error, Result,
    utils::tokio::{MemoryOwned, cpu_task_with_resources},
};
use lance_index::resources::IndexBuildResources;
use lance_io::{
    object_writer::StagedManifestWrite,
    scheduler::{FileScheduler, ScanScheduler, SchedulerConfig},
    spill::{PreparedSpillIo, SpillResources},
    storage::{Path, Storage},
    utils::{CachedFileSize, read_metadata_offset},
};
use lance_table::{
    format::{MAGIC, Manifest, pb},
    io::commit::{CommitHandler, ManifestLocation},
};
use lance_table_runtime::{
    Table,
    commit::{CommitLifecycleHook, CommitVerification},
};
use prost::Message;
use tokio::io::AsyncWriteExt;

use super::{metadata::Kind, preflight};

pub(super) struct Publication<'a> {
    pub(super) resources: &'a Arc<IndexBuildResources>,
    write_resources: Arc<PublicationWriteResources>,
    verified: Mutex<Option<Box<dyn Send + Sync>>>,
}

impl<'a> Publication<'a> {
    pub(super) fn new(
        resources: &'a Arc<IndexBuildResources>,
        owner: Arc<dyn Send + Sync>,
    ) -> Self {
        Self {
            resources,
            write_resources: Arc::new(PublicationWriteResources {
                inner: resources.writer_resources(),
                owner,
            }),
            verified: Mutex::new(None),
        }
    }
}

struct PublicationWriteResources {
    inner: Arc<dyn SpillResources>,
    owner: Arc<dyn Send + Sync>,
}

impl fmt::Debug for PublicationWriteResources {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PublicationWriteResources")
            .finish_non_exhaustive()
    }
}

impl SpillResources for PublicationWriteResources {
    fn check_open(&self, stage: &str) -> Result<()> {
        self.inner.check_open(stage)
    }

    fn reserve(&self, stage: &str, bytes: usize) -> Result<Box<dyn Send + Sync>> {
        // The worker retains the staged file and its own charged buffer.
        // Each owner also keeps the catalog and transaction workspace alive
        // through a cancelled await and any pending file cleanup.
        Ok(Box::new((
            self.inner.reserve(stage, bytes)?,
            self.owner.clone(),
        )))
    }

    fn prepare_io(&self, stage: &'static str) -> Result<Box<dyn PreparedSpillIo>> {
        self.inner.prepare_io(stage)
    }
}

async fn read_message<T>(
    file: &FileScheduler,
    offset: u64,
    limit: u64,
    kind: Kind,
    resources: &IndexBuildResources,
    decode: impl FnOnce(&[u8]) -> Result<T> + Send + 'static,
) -> Result<MemoryOwned<T>>
where
    T: Send + 'static,
{
    let corrupt = || {
        Error::corrupt_file(
            file.reader().path().clone(),
            "invalid publication message length",
        )
    };
    let start = offset
        .checked_add(4)
        .filter(|end| *end <= limit)
        .ok_or_else(corrupt)?;
    let prefix = file.submit_single(offset..start, 0).await?;
    let size = u32::from_le_bytes(prefix.as_ref().try_into().map_err(|_| corrupt())?);
    drop(prefix);
    let end = start
        .checked_add(u64::from(size))
        .filter(|end| *end <= limit)
        .ok_or_else(corrupt)?;
    let input = Arc::new(file.submit_single(start..end, 0).await?);
    let workspace = preflight(resources, "publication wire preflight", kind, input.clone()).await?;
    let pool = resources.scratch_memory_pool();
    if input.len() <= super::INLINE_METADATA_BYTES {
        return MemoryOwned::try_new(pool.as_ref(), "publication metadata", workspace, || {
            decode(input.as_ref())
        });
    }
    let bytes = input.clone();
    cpu_task_with_resources(pool, "publication metadata", workspace, input, move || {
        decode(bytes.as_ref())
    })?
    .await
}

pub(super) async fn read_version(
    storage: &Storage,
    base: &Path,
    location: &ManifestLocation,
    resources: &IndexBuildResources,
) -> Result<(MemoryOwned<Manifest>, Option<MemoryOwned<pb::Transaction>>)> {
    let store = Arc::new(storage.clone());
    let scan = ScanScheduler::new(store.clone(), SchedulerConfig::max_bandwidth(&store));
    let size = location
        .size
        .map(CachedFileSize::new)
        .unwrap_or_else(CachedFileSize::unknown);
    let file = scan
        .open_file_with_payload_read_budget(
            &location.path,
            0,
            &size,
            resources.payload_read_budget(),
        )
        .await?;
    let size = file.reader().size_u64().await?;
    let footer_start = size
        .checked_sub(16)
        .ok_or_else(|| Error::corrupt_file(location.path.clone(), "truncated manifest footer"))?;
    let footer = file.submit_single(footer_start..size, 0).await?;
    if footer.get(12..) != Some(MAGIC.as_slice()) {
        return Err(Error::corrupt_file(
            location.path.clone(),
            "invalid manifest footer",
        ));
    }
    let offset = read_metadata_offset(&footer)? as u64;
    let version = location.version;
    let manifest = read_message(
        &file,
        offset,
        footer_start,
        Kind::Manifest,
        resources,
        move |bytes| {
            let proto = pb::Manifest::decode(bytes)?;
            if proto.version != version || proto.fragment_tree.is_some() {
                return Err(Error::not_supported(
                    "bounded publication requires a matching manifest without a fragment tree",
                ));
            }
            let manifest = Manifest::try_from(proto)?;
            lance_table::feature_flags::ensure_can_read_manifest(&manifest)?;
            Ok(manifest)
        },
    )
    .await?;
    let decode_transaction = |bytes: &[u8]| Ok(pb::Transaction::decode(bytes)?);
    let transaction = if let Some(position) = manifest.value().transaction_section {
        Some(
            read_message(
                &file,
                position as u64,
                offset,
                Kind::Transaction,
                resources,
                decode_transaction,
            )
            .await?,
        )
    } else if let Some(name) = manifest.value().transaction_file.as_deref() {
        let name = Path::parse(name).map_err(|error| {
            Error::corrupt_file(
                location.path.clone(),
                format!("invalid transaction filename: {error}"),
            )
        })?;
        if name.is_root() || name.as_ref().contains('/') {
            return Err(Error::corrupt_file(
                location.path.clone(),
                "invalid transaction filename",
            ));
        }
        let path = base
            .clone()
            .join(lance_table_runtime::paths::TRANSACTIONS_DIR)
            .join(name.as_ref());
        let file = scan
            .open_file_with_payload_read_budget(
                &path,
                0,
                &CachedFileSize::unknown(),
                resources.payload_read_budget(),
            )
            .await?;
        let size = file.reader().size_u64().await?;
        // Sidecars contain only the protobuf body, without an inline length prefix.
        let input = Arc::new(file.submit_single(0..size, 0).await?);
        let workspace = preflight(
            resources,
            "transaction wire preflight",
            Kind::Transaction,
            input.clone(),
        )
        .await?;
        let bytes = input.clone();
        Some(
            cpu_task_with_resources(
                resources.scratch_memory_pool(),
                "publication transaction",
                workspace,
                input,
                move || decode_transaction(bytes.as_ref()),
            )?
            .await?,
        )
    } else {
        None
    };
    Ok((manifest, transaction))
}

pub(super) async fn validate_frag_reuse(
    dataset: &crate::Dataset,
    index: &lance_table::format::IndexMetadata,
    resources: &IndexBuildResources,
) -> Result<()> {
    use lance_table::system_index::frag_reuse::{ledger::FragReuseLedger, metadata::is_tagged};

    if !is_tagged(index) || index.base_id.is_some() {
        return Err(Error::not_supported(
            "bounded scalar builds require current local fragment-reuse metadata",
        ));
    }
    let details = index.index_details.as_ref().ok_or_else(|| {
        Error::corrupt_file_named("fragment reuse index", "missing index details")
    })?;
    let pool = resources.scratch_memory_pool();
    let _inline = pool.reserve(
        "inline fragment reuse metadata",
        super::metadata::legacy(details.value.len())?,
    )?;
    let external_owner = std::sync::OnceLock::new();
    let owner_slot = &external_owner;
    let pool = pool.as_ref();
    let ledger = FragReuseLedger::decode(index.index_version, details, |file| async move {
        let path = Path::parse(&file.path).map_err(|error| {
            Error::corrupt_file_named("fragment reuse index", error.to_string())
        })?;
        if path.is_root() || path.as_ref().contains('/') {
            return Err(Error::corrupt_file_named(
                "fragment reuse index",
                "invalid external details path",
            ));
        }
        let path = dataset
            .indices_dir()
            .join(index.uuid.to_string())
            .join(path.as_ref());
        let size = usize::try_from(file.size)
            .map_err(|_| Error::invalid_input("external fragment reuse content exceeds usize"))?;
        let owner = pool.reserve(
            "external fragment reuse metadata",
            super::metadata::legacy(size)?,
        )?;
        owner_slot
            .set(owner)
            .map_err(|_| Error::internal("repeated external fragment reuse read"))?;
        let storage = dataset.table_state.storage.clone();
        let scan = ScanScheduler::new(storage.clone(), SchedulerConfig::max_bandwidth(&storage));
        let reader = scan
            .open_file_with_payload_read_budget(
                &path,
                0,
                &CachedFileSize::unknown(),
                resources.payload_read_budget(),
            )
            .await?;
        let end = file.offset.checked_add(file.size).ok_or_else(|| {
            Error::corrupt_file_named("fragment reuse index", "external details range overflow")
        })?;
        reader.submit_single(file.offset..end, 0).await
    })
    .await?;
    if ledger.has_unsupported_transitions() {
        return Err(Error::not_supported(
            "bounded scalar builds require supported fragment-reuse transitions",
        ));
    }
    Ok(())
}

#[async_trait::async_trait]
impl CommitLifecycleHook for Publication<'_> {
    fn staged_manifest_write(&self) -> Option<StagedManifestWrite> {
        let resources = self.resources.clone();
        Some(StagedManifestWrite::new(
            self.write_resources.clone(),
            Arc::new(move || resources.mark_publication_started()),
        ))
    }

    async fn write_transaction_sidecar(
        &self,
        storage: &Storage,
        path: &Path,
        transaction: &pb::Transaction,
    ) -> Option<Result<()>> {
        Some(
            async {
                let native_path = lance_io::local::path_to_filesystem(path)?;
                let output = self.resources.output_lifecycle(&native_path)?;
                let (mut writer, stage) = storage
                    .create_staged_with_resources(path, self.write_resources.clone())
                    .await?;
                writer.write_all(&transaction.encode_to_vec()).await?;
                writer.shutdown().await?;
                drop(writer);
                stage.publish()?;
                if let Some(output) = output {
                    output.published();
                }
                Ok(())
            }
            .await,
        )
    }

    fn on_manifest_publication_conflict(&self) {
        self.resources.mark_publication_conflicted();
    }

    async fn read_commit_verification(
        &self,
        storage: &Storage,
        handler: &dyn CommitHandler,
        base: &Path,
        version: u64,
    ) -> Option<Result<Option<CommitVerification>>> {
        let result = async {
            let location = match handler
                .resolve_version_location(base, version, storage)
                .await
            {
                Ok(location) => location,
                Err(error) if error.is_not_found() => return Ok(None),
                Err(error) => return Err(error),
            };
            let (manifest, transaction) =
                read_version(storage, base, &location, self.resources).await?;
            let (manifest, manifest_owner) = manifest.into_parts();
            let (transaction, transaction_owner) = transaction.map(MemoryOwned::into_parts).unzip();
            // The runtime consumes the prepared value before this hook drops.
            *self
                .verified
                .lock()
                .map_err(|_| Error::internal("verification owner lock poisoned"))? =
                Some(Box::new((manifest_owner, transaction_owner)));
            Ok(Some(CommitVerification {
                manifest,
                location,
                transaction,
            }))
        }
        .await;
        Some(result)
    }

    async fn copy_managed_blobs(
        &self,
        _source: Table,
        _destination_store: &Storage,
        _destination_base: &Path,
        _destination_uri: &str,
        _manifest: &mut Manifest,
    ) -> Result<()> {
        Err(Error::not_supported(
            "bounded index publication cannot copy managed blobs",
        ))
    }

    async fn after_commit(&self, _table: &Table, _manifest: &Manifest) {}
}

#[async_trait::async_trait]
impl lance_table_runtime::commit::CommitIndexHook for Publication<'_> {
    fn usability_predicate(&self) -> fn(&lance_table::format::IndexMetadata) -> bool {
        crate::index::segment::index_is_usable
    }

    fn needs_legacy_details(
        &self,
        _table: &Table,
        _index: &lance_table::format::IndexMetadata,
    ) -> bool {
        false
    }

    async fn infer_legacy_details(
        &self,
        _table: &Table,
        _indices: &mut [lance_table::format::IndexMetadata],
    ) {
    }

    async fn recover_coverage(
        &self,
        _table: &Table,
        _index: &lance_table::format::IndexMetadata,
    ) -> Result<roaring::RoaringBitmap> {
        Err(Error::not_supported(
            "bounded publication requires explicit index coverage",
        ))
    }

    async fn validate_new_segments(
        &self,
        table: &Table,
        operation: &lance_table::transaction::Operation,
        _candidate: &Manifest,
        _indices: &[lance_table::format::IndexMetadata],
    ) -> Result<()> {
        let lance_table::transaction::Operation::CreateIndex { new_indices, .. } = operation else {
            return Err(Error::internal(
                "bounded publication expected an index transaction",
            ));
        };
        // New segments came directly from the admitted snapshot scan. Catch-up
        // has checked every intervening transaction before entering commit.
        for index in new_indices {
            if index
                .fragment_bitmap
                .as_ref()
                .is_none_or(|bitmap| !bitmap.is_subset(table.fragment_bitmap()))
            {
                return Err(Error::invalid_input(format!(
                    "bounded publication found missing fragments for index {}",
                    index.name
                )));
            }
        }
        Ok(())
    }

    fn validate_stable_row_id_indices(
        &self,
        manifest: &Manifest,
        indices: &[lance_table::format::IndexMetadata],
    ) -> Result<()> {
        crate::index::frag_reuse_with_stable_row_ids::validate_stable_row_id_user_indices(
            manifest, indices,
        )
    }

    async fn supports_batch_remapping(
        &self,
        _table: &Table,
        _index: &lance_table::format::IndexMetadata,
    ) -> Result<Option<bool>> {
        Ok(None)
    }
}
