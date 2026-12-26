// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Cow;
use std::sync::{Arc, Weak};

use futures::future::BoxFuture;
use futures::stream::BoxStream;
use futures::{FutureExt, StreamExt, TryStreamExt};
use lance_core::cache::{CacheKey, CacheKeySchema, KeyBuilder};
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_core::{Error, Result};
use lance_file::datatypes::Fields;
use lance_file::version::ConcreteFileVersion;
use lance_io::storage::{Storage, strong_etag};
use lance_io::traits::Reader;
use lance_io::utils::read_message;
use lance_table::feature_flags::ensure_can_read_manifest;
use lance_table::format::{Fragment, IndexMetadata, Manifest, ManifestBuildConfig, pb};
use lance_table::io::commit::{CommitHandler, ManifestLocation};
use lance_table::transaction::Transaction;

use crate::Table;
use crate::manifest::{ManifestSections, decode_index_metadata};
use crate::table::{CatchUpSnapshot, SnapshotTransaction};

struct NewTransactionResult<'a> {
    dataset: BoxFuture<'a, Result<(Table, Option<ManifestLocation>)>>,
    new_transactions: BoxStream<'a, Result<(u64, Arc<Transaction>)>>,
}

struct LatestSnapshot {
    manifest: Arc<Manifest>,
    location: ManifestLocation,
    binding: Arc<CatchUpSnapshot>,
}

#[derive(Clone, Copy)]
pub enum TransactionReadSource {
    /// Reuse transaction records bound to a listed manifest generation.
    SessionCache,
    /// Read the transaction from storage without consulting transaction caches.
    Storage,
}

struct CatchUpTransactionKey<'a> {
    location: &'a ManifestLocation,
    etag: &'a str,
    size: u64,
    store: lance_io::storage::BackendIdentity,
}

impl<'a> CatchUpTransactionKey<'a> {
    fn new(dataset: &Table, location: &'a ManifestLocation) -> Option<Self> {
        if dataset.state.metadata_cache.capacity_bytes() == Some(0) {
            return None;
        }
        let etag = location.e_tag.as_deref().filter(|etag| strong_etag(etag))?;
        Some(Self {
            location,
            etag,
            size: location.size?,
            store: dataset.state.storage.backend_identity(),
        })
    }

    fn store_address(&self) -> u64 {
        self.store.addr() as u64
    }
}

impl CacheKey for CatchUpTransactionKey<'_> {
    type ValueType = CatchUpTransaction;

    fn key(&self) -> Cow<'_, str> {
        Cow::Owned(format!(
            "catch_up/{}/{}/{}/{}/{}",
            self.store_address(),
            self.location.version,
            self.size,
            self.etag,
            self.location.path
        ))
    }

    fn type_name() -> &'static str {
        "CatchUpTransaction"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.dataset.catch-up-transaction", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.store_address());
        builder.write_u64(self.location.version);
        builder.write_u64(self.size);
        builder.write_str(self.etag);
        builder.write_str(self.location.path.as_ref());
    }
}

struct CatchUpTransaction {
    // Keep the allocation identity alive without retaining the object store.
    store: lance_io::storage::BackendIdentity,
    transaction: Arc<Transaction>,
    inline: bool,
    // The latest snapshot can be held by another catch-up reader or the
    // ordinary caches populated by a confirmed write.
    manifest: Option<Weak<Manifest>>,
    // Follow the verified allocation, even if the index cache key is replaced.
    indices: Option<Weak<Vec<IndexMetadata>>>,
}

impl DeepSizeOf for CatchUpTransaction {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        self.transaction.deep_size_of_children(context)
    }
}

/// The caller must have bound the transaction and any manifest and indices to
/// `location` through a final-path write or a generation-checked read.
pub(super) async fn cache_catch_up_transaction(
    dataset: &Table,
    location: &ManifestLocation,
    transaction: Arc<Transaction>,
    inline: bool,
    manifest: Option<&Arc<Manifest>>,
    indices: Option<&Arc<Vec<IndexMetadata>>>,
) {
    if let Some(key) = CatchUpTransactionKey::new(dataset, location) {
        dataset
            .state
            .metadata_cache
            .insert_with_key(
                &key,
                Arc::new(CatchUpTransaction {
                    store: key.store.clone(),
                    transaction,
                    inline,
                    manifest: manifest.map(Arc::downgrade),
                    indices: indices.map(Arc::downgrade),
                }),
            )
            .await;
    }
}

enum TransactionInput {
    Cached {
        transaction: Arc<Transaction>,
        manifest: Option<Arc<Manifest>>,
        indices: Option<Arc<Vec<IndexMetadata>>>,
    },
    Verified {
        sections: Box<ManifestSections>,
        reader: Box<dyn Reader>,
    },
    GenerationFallback,
}

async fn read_catch_up_manifest(
    dataset: &Table,
    location: &ManifestLocation,
    reader: &dyn Reader,
    prefetch_indices: bool,
) -> Result<ManifestSections> {
    let state = &dataset.state;
    let sections = Table::load_manifest_from_reader(
        &state.storage,
        location,
        &state.uri,
        &state.session,
        reader,
        prefetch_indices,
    )
    .await?;
    validate_manifest_location(dataset, location, &sections.manifest)?;
    Ok(sections)
}

pub(super) fn validate_manifest_location(
    dataset: &Table,
    location: &ManifestLocation,
    manifest: &Manifest,
) -> Result<()> {
    if manifest.version != location.version || manifest.branch != dataset.manifest.branch {
        return Err(Error::corrupt_file(
            location.path.clone(),
            format!(
                "expected {:?}@{}, found {:?}@{}",
                dataset.manifest.branch, location.version, manifest.branch, manifest.version
            ),
        ));
    }
    Ok(())
}

/// Read a historical parent from the active commit store, without using the
/// ordinary manifest cache, which can alias across independent stores.
pub async fn read_rebase_parent_manifest(
    dataset: &Table,
    version: u64,
) -> Result<(Manifest, ManifestLocation)> {
    let state = &dataset.state;
    let location = state
        .commit_handler
        .resolve_version_location(&state.base, version, &state.storage)
        .await?;
    if location.version != version {
        return Err(Error::corrupt_file(
            location.path,
            format!(
                "expected parent version {version}, found {}",
                location.version
            ),
        ));
    }
    if let TransactionInput::Verified { sections, .. } = load_transaction_input(
        dataset,
        &location,
        TransactionReadSource::Storage,
        TransactionRead::TransactionOnly,
    )
    .await?
    {
        return Ok((sections.manifest, location));
    }

    let (location, reader) =
        Table::open_catch_up_snapshot(&state.storage, &location, &state.session).await?;
    let sections = read_catch_up_manifest(dataset, &location, reader.as_ref(), false).await?;
    Ok((sections.manifest, location))
}

async fn load_transaction_input(
    dataset: &Table,
    location: &ManifestLocation,
    source: TransactionReadSource,
    mode: TransactionRead,
) -> Result<TransactionInput> {
    let is_latest = mode.binds_snapshot();
    let state = &dataset.state;
    if let TransactionReadSource::SessionCache = source
        && let Some(key) = CatchUpTransactionKey::new(dataset, location)
        && let Some(cached) = state.metadata_cache.get_with_key(&key).await
        && cached.store.ptr_eq(&key.store)
        // A matching manifest generation proves retention of its inline
        // bytes, but an external transaction can disappear independently.
        && (cached.inline || !matches!(mode, TransactionRead::Retained))
    {
        let manifest = if is_latest {
            cached.manifest.as_ref().and_then(Weak::upgrade)
        } else {
            None
        };
        let indices = manifest
            .as_ref()
            .and_then(|_| cached.indices.as_ref().and_then(Weak::upgrade));
        if !is_latest
            || manifest
                .as_ref()
                .is_some_and(|manifest| manifest.index_section.is_none() || indices.is_some())
        {
            if let Some(manifest) = &manifest {
                ensure_can_read_manifest(manifest)?;
            }
            return Ok(TransactionInput::Cached {
                transaction: cached.transaction.clone(),
                manifest,
                indices,
            });
        }
    }

    // A cache entry is optional, but the sections used by a commit still need
    // to come from the same publication when the cache is disabled.
    if let Some(size) = location.size
        && let Some(etag) = location.e_tag.as_deref().filter(|etag| strong_etag(etag))
    {
        let read = async {
            let reader = state
                .storage
                .open_with_expected_generation(&location.path, size, etag)
                .await?;
            let sections =
                read_catch_up_manifest(dataset, location, reader.as_ref(), is_latest).await?;
            Ok::<_, Error>((sections, reader))
        };
        if let Ok((sections, reader)) = read.await {
            return Ok(TransactionInput::Verified {
                sections: Box::new(sections),
                reader,
            });
        }
    }
    Ok(TransactionInput::GenerationFallback)
}

/// A bounded history reader for a caller holding the branch publication
/// intent. Resolve each version even on cache hits so gaps cannot be hidden
/// by a long-lived session. Keep catch-up's store and generation binding.
pub async fn retained_transaction(table: &Table, version: u64) -> Result<Option<Arc<Transaction>>> {
    let state = &table.state;
    let location = state
        .commit_handler
        .resolve_version_location(&state.base, version, &state.storage)
        .await?;
    if location.version != version {
        return Err(Error::corrupt_file(
            location.path,
            format!(
                "expected transaction version {version}, found {}",
                location.version
            ),
        ));
    }
    let source = TransactionReadSource::SessionCache;
    let mode = TransactionRead::Retained;
    let input = load_transaction_input(table, &location, source, mode).await?;
    let (_, transaction, _) = finish_transaction(table, &location, input, source, mode).await?;
    Ok(transaction)
}

fn missing_transaction(version: u64) -> Error {
    Error::internal(format!(
        "Dataset version {version} does not have a transaction file"
    ))
}

#[derive(Clone, Copy)]
enum TransactionRead {
    /// Only keep the read base's transaction if already decoded.
    ReadBase,
    /// Bind the newest successor together with its required transaction.
    LatestSuccessor,
    /// Read a required transaction without binding a new snapshot.
    TransactionOnly,
    /// Require the transaction to still exist for branch publication.
    Retained,
}

impl TransactionRead {
    fn binds_snapshot(self) -> bool {
        matches!(self, Self::ReadBase | Self::LatestSuccessor)
    }
}

async fn read_bound_transaction(
    dataset: &Table,
    location: &ManifestLocation,
    sections: &mut ManifestSections,
    reader: &dyn Reader,
    mode: TransactionRead,
) -> Result<Option<Arc<Transaction>>> {
    if matches!(mode, TransactionRead::ReadBase) || sections.transaction.is_some() {
        return Ok(sections.transaction.take());
    }
    let manifest = &sections.manifest;
    if let Some(position) = manifest.transaction_section {
        let transaction: pb::Transaction = read_message(reader, position).await?;
        return Transaction::try_from(transaction).map(Arc::new).map(Some);
    }
    dataset
        .state
        .read_transaction_from_storage(manifest, location)
        .await
        .map(|tx| tx.map(Arc::new))
}

async fn read_bound_indices(
    sections: &mut ManifestSections,
    reader: &dyn Reader,
    is_latest: bool,
) -> Result<Option<Arc<Vec<IndexMetadata>>>> {
    if !is_latest {
        return Ok(None);
    }
    if let Some(indices) = sections.indices.take() {
        return Ok(Some(indices));
    }
    let Some(position) = sections.manifest.index_section else {
        return Ok(None);
    };
    let section = read_message(reader, position).await?;
    Ok(Some(Arc::new(decode_index_metadata(
        section,
        &sections.manifest,
    )?)))
}

// The predecessor can move on retry. The version the caller chose to
// restore must still denote the same commit on every attempt.
pub(super) async fn restore_manifest(
    held: &Table,
    current: &Table,
    storage: &Storage,
    handler: &dyn CommitHandler,
    version: u64,
    config: &ManifestBuildConfig,
    tx_path: &str,
) -> Result<(Manifest, Vec<IndexMetadata>)> {
    let base = &current.state.base;
    if held.version_id() != version {
        // A standalone Restore can name a version the caller never opened.
        return Transaction::restore_old_manifest(
            storage,
            handler,
            base,
            version,
            config,
            tx_path,
            &current.manifest,
        )
        .await;
    }

    let location = handler
        .resolve_version_location(base, version, storage)
        .await?;
    // Use the publication store even when a writer overrides the read store.
    let mut source = held.clone();
    source.state.storage = Arc::new(storage.clone());
    let snapshot = load_checked_snapshot(&source, location).await?;
    Transaction::restore_loaded_manifest(
        storage,
        handler,
        base,
        snapshot,
        config,
        tx_path,
        &current.manifest,
    )
    .await
}

// A cache hit by version could return the very snapshot we are checking.
// Read the manifest and index section from one generation before publishing.
pub(super) async fn load_checked_snapshot(
    source: &Table,
    location: ManifestLocation,
) -> Result<(Manifest, Vec<IndexMetadata>)> {
    let version = source.version_id();
    if location.version != version {
        return Err(Error::corrupt_file(
            location.path,
            format!("expected version {version}, found {}", location.version),
        ));
    }
    let input = load_transaction_input(
        source,
        &location,
        TransactionReadSource::Storage,
        TransactionRead::ReadBase,
    )
    .await?;
    let (location, mut sections, reader) = match input {
        TransactionInput::Verified { sections, reader } => (location, *sections, reader),
        TransactionInput::GenerationFallback => {
            let (location, reader) = Table::open_catch_up_snapshot(
                &source.state.storage,
                &location,
                &source.state.session,
            )
            .await?;
            let sections = read_catch_up_manifest(source, &location, reader.as_ref(), true).await?;
            (location, sections, reader)
        }
        TransactionInput::Cached { .. } => {
            unreachable!("snapshot validation reads directly from storage")
        }
    };

    // A supplied manifest can retain the transaction filename and timestamp
    // while describing different fragments.
    let original = source.manifest_location();
    if (original.identity.is_some() && original.identity != location.identity)
        || !same_read_snapshot(source.manifest(), &sections.manifest)
    {
        return Err(Error::RefConflict {
            message: format!(
                "The checked-out snapshot of {} at version {version} has changed",
                source.uri()
            ),
        });
    }
    let indices = read_bound_indices(&mut sections, reader.as_ref(), true)
        .await?
        .map(Arc::unwrap_or_clone)
        .unwrap_or_default();
    source.view().ensure_branch_exists().await?;
    Ok((sections.manifest, indices))
}

async fn finish_transaction(
    dataset: &Table,
    location: &ManifestLocation,
    input: TransactionInput,
    source: TransactionReadSource,
    mode: TransactionRead,
) -> Result<(u64, Option<Arc<Transaction>>, Option<LatestSnapshot>)> {
    let is_latest = mode.binds_snapshot();
    let state = &dataset.state;
    let verified = match input {
        TransactionInput::Cached {
            transaction,
            manifest,
            indices,
        } => {
            let latest = manifest.map(|manifest| LatestSnapshot {
                manifest,
                location: location.clone(),
                binding: Arc::new(CatchUpSnapshot {
                    transaction: SnapshotTransaction::Loaded(transaction.clone()),
                    indices,
                }),
            });
            return Ok((location.version, Some(transaction), latest));
        }
        TransactionInput::Verified {
            mut sections,
            reader,
        } => {
            let read = async {
                let transaction =
                    read_bound_transaction(dataset, location, &mut sections, reader.as_ref(), mode)
                        .await?;
                let indices = read_bound_indices(&mut sections, reader.as_ref(), is_latest).await?;
                Ok::<_, Error>((sections, transaction, indices, reader))
            };
            read.await.ok()
        }
        TransactionInput::GenerationFallback => None,
    };
    let is_verified = verified.is_some();
    let (sections, transaction, location, indices, reader) = match verified {
        Some((sections, transaction, indices, reader)) => (
            sections,
            transaction,
            Cow::Borrowed(location),
            indices,
            reader,
        ),
        None => {
            // A later conditional range can fail even if the manifest tail
            // matched. Restart both reads from one coherent storage response.
            let (location, reader) =
                Table::open_catch_up_snapshot(&state.storage, location, &state.session).await?;
            let mut sections =
                read_catch_up_manifest(dataset, &location, reader.as_ref(), is_latest).await?;
            let transaction =
                read_bound_transaction(dataset, &location, &mut sections, reader.as_ref(), mode)
                    .await?;
            let indices = read_bound_indices(&mut sections, reader.as_ref(), is_latest).await?;
            (
                Box::new(sections),
                transaction,
                Cow::Owned(location),
                indices,
                reader,
            )
        }
    };
    let version = sections.manifest.version;
    if let Some(indices) = &indices {
        state
            .session
            .observe_index_metadata(&sections.manifest, indices);
    }
    let inline = sections.manifest.transaction_section.is_some();
    let manifest = is_latest.then(|| Arc::new(sections.manifest));
    if is_verified
        && matches!(source, TransactionReadSource::SessionCache)
        && let Some(transaction) = &transaction
    {
        // Ordinary cache keys can coincide across independent backing stores.
        // Keep read results under the key tied to this store allocation.
        cache_catch_up_transaction(
            dataset,
            &location,
            transaction.clone(),
            inline,
            manifest.as_ref(),
            indices.as_ref(),
        )
        .await;
    }
    let latest = manifest.map(|manifest| {
        // A callback may explicitly ask for the read version's transaction.
        // Keep the generation-bound reader only for an unread inline section.
        let transaction = match (&transaction, manifest.transaction_section) {
            (Some(tx), _) => SnapshotTransaction::Loaded(tx.clone()),
            (None, Some(position)) => SnapshotTransaction::Inline { reader, position },
            (None, None) => SnapshotTransaction::Sidecar(manifest.transaction_file.clone()),
        };
        LatestSnapshot {
            manifest,
            binding: Arc::new(CatchUpSnapshot {
                transaction,
                indices,
            }),
            location: location.into_owned(),
        }
    });
    Ok((version, transaction, latest))
}

// Schema equality omits schema metadata. File sizes, on the other hand,
// can be learned by a read without changing the published snapshot.
pub fn same_read_snapshot(held: &Manifest, registered: &Manifest) -> bool {
    if held.schema.metadata != registered.schema.metadata {
        return false;
    }
    if held == registered {
        return true;
    }

    // Compare one changed fragment at a time instead of copying both tables.
    fn without_sizes(fragment: &Fragment) -> Fragment {
        let mut copy = fragment.clone();
        let overlays = copy
            .overlays
            .iter_mut()
            .map(|overlay| &mut overlay.data_file);
        for file in copy.files.iter_mut().chain(overlays) {
            file.file_size_bytes = Default::default();
        }
        copy
    }
    let mut header = held.clone();
    // The V2 writer can still hold dictionary values inferred from its first
    // batch. Only the field descriptors are persisted in the manifest. V1
    // loads dictionary values separately and must compare their contents.
    if held.data_storage_format.version != ConcreteFileVersion::V1
        && held.schema != registered.schema
        && Fields::from(&held.schema).0 == Fields::from(&registered.schema).0
    {
        header.schema = registered.schema.clone();
    }
    header.fragments = registered.fragments.clone();
    header == *registered
        && held.fragments.len() == registered.fragments.len()
        && held
            .fragments
            .iter()
            .zip(registered.fragments.iter())
            .all(|(a, b)| a == b || without_sizes(a) == without_sizes(b))
}

// Freeze the registered window before any callback or index lookup. Ordinary
// manifest and index caches can collide across keys with the same version and
// ETag. Use the same generation-bound reader as the latest successor.
pub(super) async fn prepare_managed_history(
    dataset: &mut Table,
) -> Result<Option<Vec<ManifestLocation>>> {
    let state = &dataset.state;
    if state.commit_handler.version_tag_resolver().is_none() {
        return Ok(None);
    }
    dataset.view().ensure_branch_exists().await?;
    let version = dataset.manifest.version;
    let locations = state
        .commit_handler
        .list_manifest_locations_since(&state.base, &state.storage, version.saturating_sub(1))
        .try_collect::<Vec<_>>()
        .await?;
    let base = locations
        .last()
        .filter(|base| base.version == version)
        .ok_or_else(|| {
            Error::incompatible_transaction_source(
                format!(
                    "Missing registered version {version} of {}. Reload the table through the namespace and rebuild the transaction",
                    state.base
                )
                .into(),
            )
        })?;
    let source = TransactionReadSource::SessionCache;
    let input = load_transaction_input(dataset, base, source, TransactionRead::ReadBase).await?;
    let (_, _, snapshot) =
        finish_transaction(dataset, base, input, source, TransactionRead::ReadBase).await?;
    let snapshot = snapshot.ok_or_else(|| Error::internal("Missing managed base snapshot"))?;
    if !Arc::ptr_eq(&snapshot.manifest, &dataset.manifest)
        && !same_read_snapshot(&dataset.manifest, &snapshot.manifest)
    {
        return Err(Error::incompatible_transaction_source(
            format!(
                "Read manifest {} differs from registered version {version} at {}. Reload the table through the namespace and rebuild the transaction",
                state.manifest_location.path, base.path
            )
            .into(),
        ));
    }
    dataset.set_manifest(snapshot.manifest, snapshot.location);
    dataset.state.catch_up_snapshot = Some(snapshot.binding);
    Ok(Some(locations))
}

fn load_new_transactions(
    dataset: &Table,
    source: TransactionReadSource,
    registered: Option<Vec<ManifestLocation>>,
    since_version: u64,
) -> NewTransactionResult<'_> {
    let io_parallelism = dataset.state.storage.as_ref().io_parallelism();
    // Both stages must poll their input even when the store permits only one I/O.
    let stage_parallelism = (io_parallelism / 2).max(1);
    let (location_tx, location_rx) = tokio::sync::oneshot::channel();
    let mut location_tx = Some(location_tx);
    let locations = match registered {
        Some(locations) => futures::stream::iter(locations.into_iter().map(Ok)).boxed(),
        None => dataset.state.commit_handler.list_manifest_locations_since(
            &dataset.state.base,
            dataset.state.storage.as_ref(),
            since_version,
        ),
    }
    .inspect_ok(move |location| {
        if let Some(tx) = location_tx.take() {
            let _ = tx.send(location.clone());
        }
    })
    // Locations are newest first. Stop at the base without fetching another page.
    .try_take_while(|location| {
        futures::future::ready(Ok(location.version > dataset.manifest.version))
    });

    // Will send the latest manifest via a channel.
    let (latest_tx, latest_rx) = tokio::sync::oneshot::channel();
    let mut latest_tx = Some(latest_tx);

    let manifests = locations
        .map_ok(move |location| {
            let latest_tx = latest_tx.take();
            async move {
                let mode = if latest_tx.is_some() {
                    TransactionRead::LatestSuccessor
                } else {
                    TransactionRead::TransactionOnly
                };
                let input = load_transaction_input(dataset, &location, source, mode).await?;
                Ok((location, input, latest_tx, mode))
            }
        })
        .try_buffer_unordered(stage_parallelism);
    let transactions = manifests
        .map_ok(move |(location, input, latest_tx, mode)| async move {
            let (version, transaction, latest) =
                finish_transaction(dataset, &location, input, source, mode).await?;
            if let (Some(latest_tx), Some(latest)) = (latest_tx, latest) {
                let _ = latest_tx.send(latest);
            }
            // The read base can omit its transaction. Every successor needs one for rebase.
            Ok((
                version,
                transaction.ok_or_else(|| missing_transaction(version))?,
            ))
        })
        .try_buffer_unordered(stage_parallelism);

    let dataset = async move {
        let latest_location = location_rx.await.ok();
        let latest = if let Ok(snapshot) = latest_rx.await {
            // Advancing a retry must preserve the handle's branch incarnation.
            let mut latest = dataset.clone();
            latest.set_manifest(snapshot.manifest, snapshot.location);
            latest.state.catch_up_snapshot = Some(snapshot.binding);
            latest
        } else {
            // If we didn't get the latest manifest, we can still return the dataset
            // with the current manifest.
            dataset.clone()
        };
        Ok((latest, latest_location))
    }
    .boxed();

    let new_transactions = transactions.boxed();

    NewTransactionResult {
        dataset,
        new_transactions,
    }
}

pub async fn load_and_sort_new_transactions(
    dataset: &Table,
    source: TransactionReadSource,
) -> Result<(Table, Vec<(u64, Arc<Transaction>)>)> {
    let mut dataset = dataset.clone();
    let history = prepare_managed_history(&mut dataset).await?;
    let (dataset, transactions, _) = load_and_sort_new_transactions_with_location(
        &dataset,
        source,
        history,
        dataset.version_id(),
    )
    .await?;
    Ok((dataset, transactions))
}

/// Also return the first authoritative location observed by the listing.
/// For an unmanaged listing it is absent if no version exceeds the listing bound.
pub(super) async fn load_and_sort_new_transactions_with_location(
    dataset: &Table,
    source: TransactionReadSource,
    registered: Option<Vec<ManifestLocation>>,
    since_version: u64,
) -> Result<(
    Table,
    Vec<(u64, Arc<Transaction>)>,
    Option<ManifestLocation>,
)> {
    let NewTransactionResult {
        dataset: new_ds,
        new_transactions,
    } = load_new_transactions(dataset, source, registered, since_version);
    let new_transactions = new_transactions.try_collect::<Vec<_>>();
    let ((new_ds, location), mut txns) =
        futures::future::try_join(new_ds, new_transactions).await?;
    txns.sort_by_key(|(version, _)| *version);
    Ok((new_ds, txns, location))
}
