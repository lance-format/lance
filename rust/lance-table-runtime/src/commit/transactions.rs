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
use lance_io::traits::Reader;
use lance_io::utils::read_message;
use lance_table::feature_flags::ensure_can_read_manifest;
use lance_table::format::{Manifest, pb};
use lance_table::io::commit::{ManifestLocation, ManifestNamingScheme};
use lance_table::transaction::Transaction;

use crate::Table;
use crate::caches::{ManifestKey, TransactionKey};

struct NewTransactionResult<'a> {
    dataset: BoxFuture<'a, Result<(Table, Option<ManifestLocation>)>>,
    new_transactions: BoxStream<'a, Result<(u64, Arc<Transaction>)>>,
}

#[derive(Clone, Copy)]
pub enum TransactionReadSource {
    /// Reuse transaction records bound to a listed manifest generation.
    SessionCache,
    /// Read the transaction from its manifest or the file it references.
    /// A version-only cache entry may belong to a previous table at the URI.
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
        let etag = location.e_tag.as_deref()?;
        if etag.is_empty() || etag == "*" || etag.starts_with("W/") {
            return None;
        }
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
    // The latest manifest can still be resident in the ordinary manifest cache.
    manifest: Option<Weak<Manifest>>,
}

impl DeepSizeOf for CatchUpTransaction {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        self.transaction.deep_size_of_children(context)
    }
}

/// The caller must have bound the transaction and any manifest to `location`
/// through a final-path write or a generation-checked read.
pub(super) async fn cache_catch_up_transaction(
    dataset: &Table,
    location: &ManifestLocation,
    transaction: Arc<Transaction>,
    manifest: Option<&Arc<Manifest>>,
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
                }),
            )
            .await;
    }
}

enum TransactionInput {
    Cached {
        transaction: Arc<Transaction>,
        manifest: Option<Arc<Manifest>>,
    },
    Verified {
        manifest: Arc<Manifest>,
        inline: Option<Arc<Transaction>>,
        reader: Box<dyn Reader>,
    },
    Storage(Arc<Manifest>),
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
    {
        if let Some(cached) = state.metadata_cache.get_with_key(&key).await
            && cached.store.ptr_eq(&key.store)
        {
            let manifest = if is_latest {
                cached.manifest.as_ref().and_then(Weak::upgrade)
            } else {
                None
            };
            if !is_latest || manifest.is_some() {
                if let Some(manifest) = &manifest {
                    ensure_can_read_manifest(manifest)?;
                }
                return Ok(TransactionInput::Cached {
                    transaction: cached.transaction.clone(),
                    manifest,
                });
            }
        }

        let read = async {
            let reader = state
                .object_store
                .open_with_expected_generation(&location.path, key.size, key.etag)
                .await?;
            let manifest = Table::load_manifest_from_reader(
                &state.object_store,
                location,
                &state.uri,
                is_latest.then_some(state.session.as_ref()),
                reader.as_ref(),
            )
            .await?;
            Ok::<_, Error>(manifest.map(|(manifest, inline)| (manifest, inline, reader)))
        };
        if let Ok(Some((manifest, inline, reader))) = read.await
            && manifest.version == location.version
            && manifest.branch == dataset.manifest.branch
        {
            return Ok(TransactionInput::Verified {
                manifest: Arc::new(manifest),
                inline: inline.map(Arc::new),
                reader,
            });
        }
    }
    let isolated;
    let session = if matches!(source, TransactionReadSource::SessionCache)
        && state.session.require_manifest_etag
        && location.e_tag.is_none()
    {
        // A branch can reuse a deleted version. Keep unkeyed prefetch results
        // out of the shared caches, just as the ordinary manifest loader does.
        isolated = state.session.with_cache_identity(None);
        &isolated
    } else {
        &state.session
    };
    Ok(TransactionInput::Storage(Arc::new(
        Table::load_manifest(&state.object_store, location, &state.uri, session).await?,
    )))
}

async fn read_verified_transaction(
    dataset: &Table,
    location: &ManifestLocation,
    manifest: &Manifest,
    inline: Option<Arc<Transaction>>,
    reader: &dyn Reader,
) -> Result<Option<Arc<Transaction>>> {
    if inline.is_some() {
        return Ok(inline);
    }
    if let Some(position) = manifest.transaction_section {
        let transaction: pb::Transaction = read_message(reader, position).await?;
        return Transaction::try_from(transaction).map(|transaction| Some(Arc::new(transaction)));
    }
    dataset
        .state
        .read_transaction_from_storage(manifest, location)
        .await
        .map(|transaction| transaction.map(Arc::new))
}

async fn warm_transaction_cache(
    dataset: &Table,
    location: &ManifestLocation,
    version: u64,
    transaction: &Arc<Transaction>,
) {
    let state = &dataset.state;
    if state.metadata_cache.capacity_bytes() == Some(0)
        || (state.session.require_manifest_etag && location.e_tag.is_none())
    {
        return;
    }
    // Preserve in-process metadata omitted from the persisted transaction
    // when the UUID matches. A recreated table can reuse the version number.
    if let Ok(cached) = state
        .metadata_cache
        .get_or_insert_with_key(TransactionKey { version }, || async {
            Ok((**transaction).clone())
        })
        .await
        && cached.uuid != transaction.uuid
    {
        state
            .metadata_cache
            .insert_with_key(&TransactionKey { version }, transaction.clone())
            .await;
    }
}

async fn finish_transaction(
    dataset: &Table,
    location: &ManifestLocation,
    input: TransactionInput,
    source: TransactionReadSource,
    is_latest: bool,
) -> Result<(u64, Arc<Transaction>, Option<Arc<Manifest>>)> {
    let state = &dataset.state;
    let manifest = match input {
        TransactionInput::Cached {
            transaction,
            manifest,
        } => return Ok((location.version, transaction, manifest)),
        TransactionInput::Verified {
            manifest,
            inline,
            reader,
        } => {
            if let Ok(Some(transaction)) =
                read_verified_transaction(dataset, location, &manifest, inline, reader.as_ref())
                    .await
            {
                warm_transaction_cache(dataset, location, location.version, &transaction).await;
                let manifest = is_latest.then_some(manifest);
                if let Some(manifest) = &manifest {
                    let key = ManifestKey {
                        version: location.version,
                        e_tag: location.e_tag.as_deref(),
                    };
                    state
                        .metadata_cache
                        .insert_with_key(&key, manifest.clone())
                        .await;
                }
                cache_catch_up_transaction(
                    dataset,
                    location,
                    transaction.clone(),
                    manifest.as_ref(),
                )
                .await;
                return Ok((location.version, transaction, manifest));
            }

            // A later range (the inline transaction) can lose the condition
            // after the manifest was read. Restart both reads through storage.
            Arc::new(
                Table::load_manifest(&state.object_store, location, &state.uri, &state.session)
                    .await?,
            )
        }
        TransactionInput::Storage(manifest) => manifest,
    };
    let version = manifest.version;
    let transaction = state
        .read_transaction_from_storage(&manifest, location)
        .await?
        .ok_or_else(|| {
            Error::internal(format!(
                "Dataset version {version} does not have a transaction file"
            ))
        })?;
    let transaction = Arc::new(transaction);
    if matches!(source, TransactionReadSource::SessionCache) {
        warm_transaction_cache(dataset, location, version, &transaction).await;
    }
    Ok((version, transaction, is_latest.then_some(manifest)))
}

fn load_new_transactions(
    dataset: &Table,
    source: TransactionReadSource,
) -> NewTransactionResult<'_> {
    // Include the current V1 version so even an up-to-date writer can observe
    // migration without a second listing. Only newer transactions are loaded.
    // On non-lexically-ordered stores the hint still avoids an O(n) listing.
    let io_parallelism = dataset.state.object_store.as_ref().io_parallelism();
    // Both stages must poll their input even when the store permits only one I/O.
    let stage_parallelism = (io_parallelism / 2).max(1);
    let since_version = if dataset.state.manifest_location.naming_scheme == ManifestNamingScheme::V1
    {
        dataset.manifest.version.saturating_sub(1)
    } else {
        dataset.manifest.version
    };
    let (location_tx, location_rx) = tokio::sync::oneshot::channel();
    let mut location_tx = Some(location_tx);
    let locations = dataset
        .state
        .commit_handler
        .list_manifest_locations_since(
            &dataset.state.base,
            dataset.state.object_store.as_ref(),
            since_version,
        )
        .inspect_ok(move |location| {
            if let Some(tx) = location_tx.take() {
                let _ = tx.send(location.clone());
            }
        })
        .try_filter(|location| futures::future::ready(location.version > dataset.manifest.version));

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
            let (version, transaction, manifest) =
                finish_transaction(dataset, &location, input, source, latest_tx.is_some()).await?;
            if let (Some(latest_tx), Some(manifest)) = (latest_tx, manifest) {
                let _ = latest_tx.send((manifest, location));
            }
            Ok((version, transaction))
        })
        .try_buffer_unordered(stage_parallelism);

    let dataset = async move {
        let latest_location = location_rx.await.ok();
        let latest = if let Ok((latest_manifest, location)) = latest_rx.await {
            // Advancing a retry must preserve the handle's branch incarnation.
            let mut latest = dataset.clone();
            latest.set_manifest(latest_manifest, location);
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
    let (dataset, transactions, _) =
        load_and_sort_new_transactions_with_location(dataset, source).await?;
    Ok((dataset, transactions))
}

/// Also return the first authoritative location observed by the listing.
/// It can be the current version after migration; it is absent if no retained
/// manifest satisfies the listing bound, so a commit must use its resolver.
pub(super) async fn load_and_sort_new_transactions_with_location(
    dataset: &Table,
    source: TransactionReadSource,
) -> Result<(
    Table,
    Vec<(u64, Arc<Transaction>)>,
    Option<ManifestLocation>,
)> {
    let NewTransactionResult {
        dataset: new_ds,
        new_transactions,
    } = load_new_transactions(dataset, source);
    let new_transactions = new_transactions.try_collect::<Vec<_>>();
    let ((new_ds, location), mut txns) =
        futures::future::try_join(new_ds, new_transactions).await?;
    txns.sort_by_key(|(version, _)| *version);
    Ok((new_ds, txns, location))
}
