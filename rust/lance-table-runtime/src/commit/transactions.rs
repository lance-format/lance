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
use lance_io::object_store::strong_etag;
use lance_io::traits::Reader;
use lance_io::utils::read_message;
use lance_table::feature_flags::ensure_can_read_manifest;
use lance_table::format::{IndexMetadata, Manifest, pb};
use lance_table::io::commit::{ManifestLocation, ManifestNamingScheme};
use lance_table::transaction::Transaction;

use crate::Table;
use crate::manifest::{ManifestSections, decode_index_metadata};
use crate::table::CatchUpSnapshot;

struct ListedLocations {
    latest: Option<ManifestLocation>,
    base: Option<ManifestLocation>,
}

struct NewTransactionResult<'a> {
    dataset: BoxFuture<'a, Result<(Table, ListedLocations)>>,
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
    store: Weak<dyn object_store::ObjectStore>,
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
            store: Arc::downgrade(&dataset.state.object_store.inner),
        })
    }

    fn store_address(&self) -> u64 {
        self.store.as_ptr().cast::<()>() as usize as u64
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
    store: Weak<dyn object_store::ObjectStore>,
    transaction: Arc<Transaction>,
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
        &state.object_store,
        location,
        &state.uri,
        &state.session,
        reader,
        prefetch_indices,
    )
    .await?;
    if sections.manifest.version != location.version
        || sections.manifest.branch != dataset.manifest.branch
    {
        return Err(Error::corrupt_file(
            location.path.clone(),
            format!(
                "expected {:?}@{}, found {:?}@{}",
                dataset.manifest.branch,
                location.version,
                sections.manifest.branch,
                sections.manifest.version
            ),
        ));
    }
    Ok(sections)
}

/// Read a historical parent from the active commit store, without using the
/// ordinary manifest cache, which can alias across independent stores.
pub(super) async fn read_rebase_parent_manifest(dataset: &Table, version: u64) -> Result<Manifest> {
    let state = &dataset.state;
    let location = state
        .commit_handler
        .resolve_version_location(&state.base, version, &state.object_store.inner)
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
    if let TransactionInput::Verified { sections, .. } =
        load_transaction_input(dataset, &location, TransactionReadSource::Storage, false).await?
    {
        return Ok(sections.manifest);
    }

    let (location, reader) =
        Table::open_catch_up_snapshot(&state.object_store, &location, &state.session).await?;
    Ok(
        read_catch_up_manifest(dataset, &location, reader.as_ref(), false)
            .await?
            .manifest,
    )
}

async fn load_transaction_input(
    dataset: &Table,
    location: &ManifestLocation,
    source: TransactionReadSource,
    is_latest: bool,
) -> Result<TransactionInput> {
    let state = &dataset.state;
    if let TransactionReadSource::SessionCache = source
        && let Some(key) = CatchUpTransactionKey::new(dataset, location)
        && let Some(cached) = state.metadata_cache.get_with_key(&key).await
        && cached.store.ptr_eq(&key.store)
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
                .object_store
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

fn missing_transaction(version: u64) -> Error {
    Error::internal(format!(
        "Dataset version {version} does not have a transaction file"
    ))
}

async fn read_bound_transaction(
    dataset: &Table,
    location: &ManifestLocation,
    sections: &mut ManifestSections,
    reader: &dyn Reader,
) -> Result<Arc<Transaction>> {
    if let Some(transaction) = sections.transaction.take() {
        return Ok(transaction);
    }
    let manifest = &sections.manifest;
    if let Some(position) = manifest.transaction_section {
        let transaction: pb::Transaction = read_message(reader, position).await?;
        return Transaction::try_from(transaction).map(Arc::new);
    }
    dataset
        .state
        .read_transaction_from_storage(manifest, location)
        .await?
        .map(Arc::new)
        .ok_or_else(|| missing_transaction(manifest.version))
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

async fn finish_transaction(
    dataset: &Table,
    location: &ManifestLocation,
    input: TransactionInput,
    source: TransactionReadSource,
    is_latest: bool,
) -> Result<(u64, Arc<Transaction>, Option<LatestSnapshot>)> {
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
                    transaction: transaction.clone(),
                    indices,
                }),
            });
            return Ok((location.version, transaction, latest));
        }
        TransactionInput::Verified {
            mut sections,
            reader,
        } => {
            let read = async {
                let transaction =
                    read_bound_transaction(dataset, location, &mut sections, reader.as_ref())
                        .await?;
                let indices = read_bound_indices(&mut sections, reader.as_ref(), is_latest).await?;
                Ok::<_, Error>((sections, transaction, indices))
            };
            read.await.ok()
        }
        TransactionInput::GenerationFallback => None,
    };
    let is_verified = verified.is_some();
    let (sections, transaction, location, indices) = match verified {
        Some((sections, transaction, indices)) => {
            (sections, transaction, Cow::Borrowed(location), indices)
        }
        None => {
            // A later conditional range can fail even if the manifest tail
            // matched. Restart both reads from one coherent storage response.
            let (location, reader) =
                Table::open_catch_up_snapshot(&state.object_store, location, &state.session)
                    .await?;
            let mut sections =
                read_catch_up_manifest(dataset, &location, reader.as_ref(), is_latest).await?;
            let transaction =
                read_bound_transaction(dataset, &location, &mut sections, reader.as_ref()).await?;
            let indices = read_bound_indices(&mut sections, reader.as_ref(), is_latest).await?;
            (
                Box::new(sections),
                transaction,
                Cow::Owned(location),
                indices,
            )
        }
    };
    let version = sections.manifest.version;
    if let Some(indices) = &indices {
        state
            .session
            .observe_index_metadata(&sections.manifest, indices);
    }
    let manifest = is_latest.then(|| Arc::new(sections.manifest));
    if is_verified && matches!(source, TransactionReadSource::SessionCache) {
        // Ordinary cache keys can coincide across independent backing stores.
        // Keep read results under the key tied to this store allocation.
        cache_catch_up_transaction(
            dataset,
            &location,
            transaction.clone(),
            manifest.as_ref(),
            indices.as_ref(),
        )
        .await;
    }
    let latest = manifest.map(|manifest| LatestSnapshot {
        manifest,
        binding: Arc::new(CatchUpSnapshot {
            transaction: transaction.clone(),
            indices,
        }),
        location: location.into_owned(),
    });
    Ok((version, transaction, latest))
}

fn load_new_transactions(
    dataset: &Table,
    source: TransactionReadSource,
    include_current: bool,
    bypass_version_hint: bool,
) -> NewTransactionResult<'_> {
    // Include the current version when checking for V1->V2 migration or
    // verifying the base manifest's generation without an extra HEAD.
    // Only newer transactions are loaded.
    // On non-lexically-ordered stores the hint still avoids an O(n) listing.
    let io_parallelism = dataset.state.object_store.as_ref().io_parallelism();
    // Both stages must poll their input even when the store permits only one I/O.
    let stage_parallelism = (io_parallelism / 2).max(1);
    let base_version = dataset.manifest.version;
    let since_version = if include_current
        || dataset.state.manifest_location.naming_scheme == ManifestNamingScheme::V1
    {
        base_version.saturating_sub(1)
    } else {
        base_version
    };
    let (location_tx, location_rx) = tokio::sync::oneshot::channel();
    let mut location_tx = Some(location_tx);
    let (base_location_tx, base_location_rx) = tokio::sync::oneshot::channel();
    let mut base_location_tx = Some(base_location_tx);
    let listed = if bypass_version_hint {
        dataset
            .state
            .commit_handler
            .list_manifest_locations(
                &dataset.state.base,
                dataset.state.object_store.as_ref(),
                true,
            )
            .try_take_while(move |location| {
                futures::future::ready(Ok(location.version > since_version))
            })
            .boxed()
    } else {
        dataset.state.commit_handler.list_manifest_locations_since(
            &dataset.state.base,
            dataset.state.object_store.as_ref(),
            since_version,
        )
    };
    let locations = listed
        .inspect_ok(move |location| {
            if let Some(tx) = location_tx.take() {
                let _ = tx.send(location.clone());
            }
            if location.version == base_version
                && let Some(tx) = base_location_tx.take()
            {
                let _ = tx.send(location.clone());
            }
        })
        .try_filter(move |location| futures::future::ready(location.version > base_version));

    // Will send the latest manifest via a channel.
    let (latest_tx, latest_rx) = tokio::sync::oneshot::channel();
    let mut latest_tx = Some(latest_tx);

    let manifests = locations
        .map_ok(move |location| {
            let latest_tx = latest_tx.take();
            async move {
                let input =
                    load_transaction_input(dataset, &location, source, latest_tx.is_some()).await?;
                Ok((location, input, latest_tx))
            }
        })
        .try_buffer_unordered(stage_parallelism);
    let transactions = manifests
        .map_ok(move |(location, input, latest_tx)| async move {
            let (version, transaction, latest) =
                finish_transaction(dataset, &location, input, source, latest_tx.is_some()).await?;
            if let (Some(latest_tx), Some(latest)) = (latest_tx, latest) {
                let _ = latest_tx.send(latest);
            }
            Ok((version, transaction))
        })
        .try_buffer_unordered(stage_parallelism);

    let dataset = async move {
        let latest_location = location_rx.await.ok();
        let base_location = base_location_rx.await.ok();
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
        Ok((
            latest,
            ListedLocations {
                latest: latest_location,
                base: base_location,
            },
        ))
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
    let (dataset, transactions, _, _) =
        load_and_sort_new_transactions_with_location(dataset, source, false).await?;
    Ok((dataset, transactions))
}

/// Also return the first authoritative location observed by the listing, and
/// (when `include_current` or V1) the observed location for `dataset`'s current
/// version. Both are absent if no retained manifest satisfies the listing bound,
/// so a commit must use its resolver or fail its base-manifest check.
pub(super) async fn load_and_sort_new_transactions_with_location(
    dataset: &Table,
    source: TransactionReadSource,
    include_current: bool,
) -> Result<(
    Table,
    Vec<(u64, Arc<Transaction>)>,
    Option<ManifestLocation>,
    Option<ManifestLocation>,
)> {
    let NewTransactionResult {
        dataset: new_ds,
        new_transactions,
    } = load_new_transactions(dataset, source, include_current, false);
    let new_transactions = new_transactions.try_collect::<Vec<_>>();
    let ((new_ds, locations), mut txns) =
        futures::future::try_join(new_ds, new_transactions).await?;
    if include_current
        && locations.latest.is_none()
        && lance_table::io::commit::uses_version_hint(&dataset.state.object_store)
    {
        // A lagging version hint equal to `base_version - 1` can take the
        // empty-result shortcut if `base_version` was pruned while newer
        // versions remain. Confirm via an authoritative listing before
        // treating the dataset as deleted.
        let NewTransactionResult {
            dataset: new_ds,
            new_transactions,
        } = load_new_transactions(dataset, source, true, true);
        let new_transactions = new_transactions.try_collect::<Vec<_>>();
        let ((new_ds, locations), mut txns) =
            futures::future::try_join(new_ds, new_transactions).await?;
        txns.sort_by_key(|(version, _)| *version);
        return Ok((new_ds, txns, locations.latest, locations.base));
    }
    txns.sort_by_key(|(version, _)| *version);
    Ok((new_ds, txns, locations.latest, locations.base))
}
