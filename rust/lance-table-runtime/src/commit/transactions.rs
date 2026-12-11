// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Cow;
use std::collections::BTreeMap;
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
use lance_table::transaction::coverage_repair::FragmentTrace;

use crate::Table;
use crate::manifest::{ManifestSections, decode_index_metadata};
use crate::table::CatchUpSnapshot;

struct NewTransactionResult<'a> {
    dataset: BoxFuture<'a, Result<(Table, Option<ManifestLocation>)>>,
    new_transactions: BoxStream<'a, Result<FinishedTransaction>>,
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

async fn load_transaction_input(
    dataset: &Table,
    location: &ManifestLocation,
    source: TransactionReadSource,
    is_latest: bool,
    keeps_manifest: bool,
) -> Result<TransactionInput> {
    let state = &dataset.state;
    if let TransactionReadSource::SessionCache = source
        && let Some(key) = CatchUpTransactionKey::new(dataset, location)
        && let Some(cached) = state.metadata_cache.get_with_key(&key).await
        && cached.store.ptr_eq(&key.store)
    {
        let manifest = if keeps_manifest {
            cached.manifest.as_ref().and_then(Weak::upgrade)
        } else {
            None
        };
        let indices = manifest
            .as_ref()
            .filter(|_| is_latest)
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
    keeps_manifest: bool,
) -> Result<FinishedTransaction> {
    let state = &dataset.state;
    let verified = match input {
        TransactionInput::Cached {
            transaction,
            manifest,
            indices,
        } => {
            let latest = manifest
                .clone()
                .filter(|_| is_latest)
                .map(|manifest| LatestSnapshot {
                    manifest,
                    location: location.clone(),
                    binding: Arc::new(CatchUpSnapshot {
                        transaction: transaction.clone(),
                        indices,
                    }),
                });
            return Ok(FinishedTransaction {
                version: location.version,
                transaction,
                manifest,
                latest,
            });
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
    let manifest = keeps_manifest.then(|| Arc::new(sections.manifest));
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
    let latest = manifest
        .clone()
        .filter(|_| is_latest)
        .map(|manifest| LatestSnapshot {
            manifest,
            binding: Arc::new(CatchUpSnapshot {
                transaction: transaction.clone(),
                indices,
            }),
            location: location.into_owned(),
        });
    Ok(FinishedTransaction {
        version,
        transaction,
        manifest,
        latest,
    })
}

struct FinishedTransaction {
    version: u64,
    transaction: Arc<Transaction>,
    /// Kept for the latest version, and, when the caller traces the
    /// fragments the window created and removed, for every version read or
    /// still held by the session.
    manifest: Option<Arc<Manifest>>,
    latest: Option<LatestSnapshot>,
}

fn load_new_transactions(
    dataset: &Table,
    source: TransactionReadSource,
    keeps_manifests: bool,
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
                let is_latest = latest_tx.is_some();
                let input = load_transaction_input(
                    dataset,
                    &location,
                    source,
                    is_latest,
                    is_latest || keeps_manifests,
                )
                .await?;
                Ok((location, input, latest_tx))
            }
        })
        .try_buffer_unordered(stage_parallelism);
    let transactions = manifests
        .map_ok(move |(location, input, latest_tx)| async move {
            let is_latest = latest_tx.is_some();
            let mut finished = finish_transaction(
                dataset,
                &location,
                input,
                source,
                is_latest,
                is_latest || keeps_manifests,
            )
            .await?;
            if let (Some(latest_tx), Some(latest)) = (latest_tx, finished.latest.take()) {
                let _ = latest_tx.send(latest);
            }
            Ok(finished)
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
    let (dataset, transactions, _) =
        load_and_sort_new_transactions_with_location(dataset, source, None).await?;
    Ok((dataset, transactions))
}

/// The latest table, the transactions committed since in version order, and
/// the first authoritative location the listing observed.
type CaughtUp = (
    Table,
    Vec<(u64, Arc<Transaction>)>,
    Option<ManifestLocation>,
);

/// Also return the first authoritative location observed by the listing.
/// It can be the current version after migration; it is absent if no retained
/// manifest satisfies the listing bound, so a commit must use its resolver.
///
/// With `tracer`, also fold into it the manifests the catch-up reads anyway.
#[tracing::instrument(level = "debug", skip_all)]
pub(super) async fn load_and_sort_new_transactions_with_location(
    dataset: &Table,
    source: TransactionReadSource,
    mut tracer: Option<&mut Tracer>,
) -> Result<CaughtUp> {
    let NewTransactionResult {
        dataset: new_ds,
        mut new_transactions,
    } = load_new_transactions(dataset, source, tracer.is_some());
    // Owns the stream so its end drops the stage holding the latest
    // manifest's sender, which `new_ds` waits on when no version is new.
    let collect = async move {
        let mut txns = Vec::new();
        while let Some(finished) = new_transactions.try_next().await? {
            if let Some(tracer) = &mut tracer {
                match finished.manifest {
                    Some(manifest) => tracer.arrive(manifest),
                    None => tracer.unseen.push(finished.version),
                }
            }
            txns.push((finished.version, finished.transaction));
        }
        Ok::<_, Error>(txns)
    };
    let ((new_ds, location), mut txns) = futures::future::try_join(new_ds, collect).await?;
    txns.sort_by_key(|(version, _)| *version);
    Ok((new_ds, txns, location))
}

/// Folds manifests, arriving in any order, into a [`FragmentTrace`] one
/// adjacent pair at a time, dropping each once both its neighbours are folded.
pub(super) struct Tracer {
    trace: FragmentTrace,
    /// The manifests a neighbour of which is still to come, by version, with
    /// whether the pair below and the pair above them have been folded.
    pending: BTreeMap<u64, Pending>,
    /// The versions whose transaction the session held without the manifest,
    /// which the catch-up therefore did not read.
    pub(super) unseen: Vec<u64>,
}

struct Pending {
    manifest: Arc<Manifest>,
    has_below: bool,
    has_above: bool,
}

impl Tracer {
    pub(super) fn new(since: Arc<Manifest>) -> Self {
        let since = Pending {
            manifest: since,
            has_below: true,
            has_above: false,
        };
        let pending = BTreeMap::from([(since.manifest.version, since)]);
        Self {
            trace: FragmentTrace::default(),
            pending,
            unseen: Vec::new(),
        }
    }

    pub(super) fn arrive(&mut self, manifest: Arc<Manifest>) {
        let version = manifest.version;
        self.pending.insert(
            version,
            Pending {
                manifest,
                has_below: false,
                has_above: false,
            },
        );
        if let Some(below) = version.checked_sub(1) {
            self.fold(below, version);
        }
        self.fold(version, version + 1);
    }

    fn fold(&mut self, lower: u64, upper: u64) {
        let (Some(before), Some(after)) = (self.pending.get(&lower), self.pending.get(&upper))
        else {
            return;
        };
        self.trace.observe(&before.manifest, &after.manifest);
        if let Some(before) = self.pending.get_mut(&lower) {
            before.has_above = true;
        }
        if let Some(after) = self.pending.get_mut(&upper) {
            after.has_below = true;
        }
        for version in [lower, upper] {
            if self
                .pending
                .get(&version)
                .is_some_and(|pending| pending.has_below && pending.has_above)
            {
                self.pending.remove(&version);
            }
        }
    }

    /// Fold the pairs left across versions missing from the listing; a
    /// fragment created and removed inside such a gap goes unseen.
    pub(super) fn finish(mut self) -> FragmentTrace {
        let mut pending = self.pending.into_values();
        if let Some(mut before) = pending.next() {
            for after in pending {
                if !after.has_below {
                    self.trace.observe(&before.manifest, &after.manifest);
                }
                before = after;
            }
        }
        self.trace
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use arrow_schema::{DataType, Field, Schema as ArrowSchema};
    use lance_core::datatypes::Schema;
    use lance_file::version::ConcreteFileVersion;
    use lance_table::format::{DataStorageFormat, Fragment};

    use super::*;

    /// A manifest at `version` holding `(id, physical rows)` fragments.
    fn manifest(version: u64, fragments: &[(u64, usize)]) -> Arc<Manifest> {
        let schema = ArrowSchema::new(vec![Field::new("a", DataType::Int32, false)]);
        let fragments = fragments
            .iter()
            .map(|(id, rows)| {
                let mut fragment = Fragment::new(*id);
                fragment.physical_rows = Some(*rows);
                fragment
            })
            .collect();
        let mut manifest = Manifest::new(
            Schema::try_from(&schema).unwrap(),
            Arc::new(fragments),
            DataStorageFormat::new(ConcreteFileVersion::V2_0),
            HashMap::new(),
        );
        manifest.version = version;
        Arc::new(manifest)
    }

    /// Manifests arriving in any order fold into the trace an ordered walk
    /// gives, holding only those still missing a neighbour. Version 5 is
    /// missing, so whatever it alone carried goes unseen either way.
    #[test]
    fn test_tracer_folds_arrivals_in_any_order() {
        let since = manifest(1, &[(0, 1), (1, 1)]);
        let arrivals = [
            manifest(2, &[(0, 1), (1, 1), (2, 1)]),
            manifest(3, &[(0, 1), (1, 1), (2, 2)]),
            manifest(4, &[(0, 1), (2, 2)]),
            manifest(6, &[(0, 1), (2, 2), (4, 1)]),
        ];
        let mut walked = FragmentTrace::default();
        let mut before = &since;
        for after in &arrivals {
            walked.observe(before, after);
            before = after;
        }

        for order in [[0, 1, 2, 3], [3, 1, 0, 2], [2, 3, 1, 0]] {
            let mut tracer = Tracer::new(since.clone());
            for position in order {
                tracer.arrive(arrivals[position].clone());
            }
            assert_eq!(
                tracer.pending.keys().copied().collect::<Vec<_>>(),
                vec![4, 6],
                "arrival order {order:?}"
            );
            assert_eq!(tracer.finish(), walked, "arrival order {order:?}");
        }
    }
}
