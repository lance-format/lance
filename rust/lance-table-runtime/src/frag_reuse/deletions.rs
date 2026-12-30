// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;

use futures::StreamExt;
use futures::stream::FuturesOrdered;
use lance_core::utils::fragment_reuse::{MappingReader, OrderedCompactionMapping};
use lance_core::{Error, Result};
use lance_table::format::Fragment;
use lance_table::format::pb::fragment_reuse_index_details::{Transition, transition::Mapping};
use lance_table::system_index::frag_reuse::stable_partition::{
    MAPPING_FILE, StablePartitionMapping,
};
use lance_table::transaction::RewriteGroup;
use roaring::{RoaringBitmap, RoaringTreemap};

use crate::Table;
use crate::io::deletion::read_table_deletion_file;
use crate::paths::FRAG_REUSE_DIR;
use lance_core::utils::address::RowAddress;

fn deletion_io_concurrency(dataset: &Table) -> usize {
    dataset.state.storage.io_parallelism()
}

/// The source fragment's deleted row count as the manifest sees it right
/// now. Materialized metadata is free; a deletion file whose count was never
/// materialized is read once (rare -- the delete path materializes counts).
pub(super) async fn current_deleted_rows(
    dataset: &Table,
    frag: &Fragment,
) -> lance_core::Result<u64> {
    match &frag.deletion_file {
        None => Ok(0),
        Some(deletion) => match deletion.num_deleted_rows {
            Some(count) => Ok(count as u64),
            None => Ok(
                crate::io::deletion::read_table_deletion_file(dataset, frag.id, deletion)
                    .await?
                    .len() as u64,
            ),
        },
    }
}

async fn load_source_deletions<'a>(
    dataset: &'a Table,
    manifest_by_id: &'a HashMap<u64, &'a Fragment>,
    digest: &'a lance_table::format::pb::fragment_reuse_index_details::FragmentDigest,
) -> Result<(
    &'a lance_table::format::pb::fragment_reuse_index_details::FragmentDigest,
    &'a Fragment,
    Option<Arc<lance_core::utils::deletion::DeletionVector>>,
)> {
    // AUTHORITY: the current manifest fragment, not the group copy.
    let Some(frag) = manifest_by_id.get(&digest.id) else {
        return Err(Error::invalid_input(format!(
            "source fragment {} is no longer in the current dataset",
            digest.id
        )));
    };
    let deletions = match &frag.deletion_file {
        None => None,
        Some(deletion) => {
            Some(crate::io::deletion::read_table_deletion_file(dataset, frag.id, deletion).await?)
        }
    };
    Ok((digest, *frag, deletions))
}

async fn load_destination_deletions(dataset: &Table, frag: &Fragment) -> Result<RoaringBitmap> {
    let bitmap: RoaringBitmap = match &frag.deletion_file {
        None => RoaringBitmap::new(),
        Some(deletion) => {
            let bitmap: RoaringBitmap =
                crate::io::deletion::read_table_deletion_file(dataset, frag.id, deletion)
                    .await?
                    .iter()
                    .collect();
            // The metadata count is consumed downstream (e.g. row
            // counting) without re-reading the file, so a lying count
            // must be rejected here even though the positions themselves
            // are validated from the file below.
            if let Some(num_deleted_rows) = deletion.num_deleted_rows
                && num_deleted_rows as u64 != bitmap.len()
            {
                return Err(Error::invalid_input(format!(
                    "destination fragment {} records {num_deleted_rows} deleted rows \
                     in its deletion file metadata but the deletion file holds {} \
                     positions",
                    frag.id,
                    bitmap.len()
                )));
            }
            bitmap
        }
    };
    Ok(bitmap)
}

async fn load_fragment_deletions_for_live_addrs(
    dataset: &Table,
    fragment: &Fragment,
) -> Result<(
    u32,
    usize,
    Option<Arc<lance_core::utils::deletion::DeletionVector>>,
)> {
    let fragment_id = u32::try_from(fragment.id).map_err(|_| {
        Error::internal(format!(
            "Fragment id {} is outside the row-address range",
            fragment.id
        ))
    })?;
    let physical_rows = fragment.physical_rows.ok_or_else(|| {
        Error::internal(format!(
            "Fragment {} is missing physical_rows after migration",
            fragment.id
        ))
    })?;
    let deletions = match &fragment.deletion_file {
        None => None,
        Some(deletion_file) => {
            Some(read_table_deletion_file(dataset, fragment.id, deletion_file).await?)
        }
    };
    Ok((fragment_id, physical_rows, deletions))
}

async fn normalize_one_fragment(dataset: &Table, fragment: &Fragment) -> Result<Fragment> {
    let mut fragment = fragment.clone();
    if fragment.physical_rows.is_none() {
        fragment.physical_rows = Some(dataset.read_context().physical_rows(&fragment).await?);
    }
    if fragment
        .deletion_file
        .as_ref()
        .is_some_and(|deletion| deletion.num_deleted_rows.is_none())
    {
        let deletion_file = fragment.deletion_file.as_ref().unwrap();
        let count = read_table_deletion_file(dataset, fragment.id, deletion_file)
            .await?
            .len();
        fragment.deletion_file.as_mut().unwrap().num_deleted_rows = Some(count);
    }
    Ok(fragment)
}

/// Validate job-side deletion folding with exact accounting.
///
/// A concurrent delete landed on a source after the rewrite job snapshotted
/// it; instead of recomputing, the job translated each newly deleted source
/// row through the transition's own mapping and wrote destination deletion
/// vectors for exactly those positions. Three equations, all equalities:
///
/// 1. per source, the rows of its CURRENT deletion vector that were already
///    dead at rewrite time (a null row-map label for stable partition, an
///    address absent from the survivor bitmap for ordered compaction) must
///    number exactly the digest's rewrite-time deleted count -- this also
///    pins the arithmetic that a delta row can never predate the mapping,
///    and implies the remaining rows number exactly the delta;
/// 2. the destination deletion vectors must hold exactly the summed delta
///    rows -- no extras, no misses;
/// 3. per destination, the translated delta positions must equal the
///    supplied deletion vector as a SET -- a count match with a position
///    mismatch is one row wrongly dead plus one row resurrected.
///
/// AUTHORITY: source deletion state is read from the CURRENT MANIFEST
/// fragments, never from the job-supplied rewrite group, which establishes
/// group identity and ordering only. Trusting the group here would let a
/// crafted group deletion vector resurrect one row while wrongly deleting
/// another with all counts matching.
///
/// The translation is the reader stack's own [`MappingReader`]
/// (`OrderedCompactionMapping` over the transition's survivor bitmap, or
/// `StablePartitionMapping` over the row map file, opened exactly as the
/// reader opens it). Deleted offsets are translated in bounded batches, and
/// the expected destination positions accumulate as one `RoaringBitmap` per
/// destination, so memory stays bounded by the batch size plus the bitmaps
/// (plus up to `io_parallelism` in-flight `Arc<DeletionVector>` handles).
/// Mapping IO: none for ordered compaction (the bitmap is already in the
/// transition details); for stable partition, only the label blocks each
/// batch touches, plus the reader's one tail read for the counts matrix.
/// Deletion-file IO: source and destination deletion files are read with
/// bounded concurrency (`io_parallelism`).
pub(super) async fn validate_folded_deletions(
    dataset: &Table,
    group: &RewriteGroup,
    transition: &Transition,
    manifest_by_id: &HashMap<u64, &Fragment>,
    source_deltas: &[u64],
) -> lance_core::Result<()> {
    validate_folded_deletions_with_concurrency(
        dataset,
        group,
        transition,
        manifest_by_id,
        source_deltas,
        deletion_io_concurrency(dataset),
    )
    .await
}

/// Bound translation buffers and the number of stable-partition label blocks in flight.
pub const FOLDING_BATCH_ROWS: usize = 16 * 1024;

/// Open the same row mapping for producing and validating folded deletions.
pub async fn build_transition_mapping_reader(
    dataset: &Table,
    transition: &Transition,
) -> Result<Arc<dyn MappingReader>> {
    let mapping: Arc<dyn MappingReader> = match &transition.mapping {
        Some(Mapping::OrderedCompaction(ordered)) => {
            let mut cursor = std::io::Cursor::new(&ordered.changed_row_addrs);
            let bitmap = roaring::RoaringTreemap::deserialize_from(&mut cursor)
                .map_err(|e| Error::invalid_input(e.to_string()))?;
            let layout =
                |digests: &[lance_table::format::pb::fragment_reuse_index_details::FragmentDigest]| {
                    digests
                        .iter()
                        .map(|digest| (digest.id as u32, digest.physical_rows as u32))
                        .collect()
                };
            let remap = lance_core::utils::row_addr_remap::RowAddrRemap::compact_with_layout([
                lance_core::utils::row_addr_remap::GroupInputWithLayout {
                    rewritten_old_row_addrs: bitmap,
                    old_frags: layout(&transition.sources),
                    new_frags: layout(&transition.destinations),
                },
            ])
            .map_err(|e| Error::invalid_input(e.to_string()))?;
            Arc::new(OrderedCompactionMapping::new(Arc::new(remap)))
        }
        Some(Mapping::StablePartition(reference)) => {
            // Open the row map exactly as the reader does (base-aware).
            let base = match reference.base_id {
                None => dataset.state.base.clone(),
                Some(id) => dataset
                    .manifest
                    .base_paths
                    .get(&id)
                    .ok_or_else(|| {
                        Error::invalid_input(format!(
                            "mapping {} references missing base {id}",
                            reference.map_id
                        ))
                    })?
                    .extract_path(dataset.state.session.store_registry())?,
            };
            let directory = base.join(FRAG_REUSE_DIR).join(reference.map_id.as_str());
            let store = dataset.storage(reference.base_id).await?;
            let metadata_cache = dataset.state.metadata_cache.file_metadata_cache(&directory);
            Arc::new(StablePartitionMapping::try_from_file(
                store,
                directory.join(MAPPING_FILE),
                reference.map_size_bytes,
                metadata_cache,
                transition.sources.clone(),
                transition.destinations.clone(),
                None,
            )?)
        }
        None => {
            return Err(Error::invalid_input(
                "a transition carrying folded deletions has no mapping",
            ));
        }
    };
    Ok(mapping)
}

async fn validate_folded_deletions_with_concurrency(
    dataset: &Table,
    group: &RewriteGroup,
    transition: &Transition,
    manifest_by_id: &HashMap<u64, &Fragment>,
    source_deltas: &[u64],
    concurrency: usize,
) -> lance_core::Result<()> {
    let concurrency = concurrency.max(1);
    let mapping = build_transition_mapping_reader(dataset, transition).await?;

    // Expected destination deletions, one bitmap per destination.
    let destination_slot: HashMap<u64, usize> = transition
        .destinations
        .iter()
        .enumerate()
        .map(|(slot, digest)| (digest.id, slot))
        .collect();
    let mut expected: Vec<RoaringBitmap> =
        vec![RoaringBitmap::new(); transition.destinations.len()];
    let mut expected_total = 0u64;

    // `FuturesOrdered` bounded to `concurrency` overlaps deletion-file
    // object-store reads while yielding in `transition.sources` order so error
    // precedence and sequential mapping validation remain unchanged. (Avoids
    // `StreamExt::buffered` which triggers a rustc higher-ranked `Send` error
    // across `tokio::spawn` callers.)
    let mut source_iter = transition.sources.iter();
    let mut source_deletions = FuturesOrdered::new();
    for digest in source_iter.by_ref().take(concurrency) {
        source_deletions.push_back(load_source_deletions(dataset, manifest_by_id, digest));
    }

    let mut addresses = Vec::with_capacity(FOLDING_BATCH_ROWS);
    while let Some(item) = source_deletions.next().await {
        let (digest, frag, deletions) = item?;
        if let Some(next_digest) = source_iter.next() {
            source_deletions.push_back(load_source_deletions(dataset, manifest_by_id, next_digest));
        }
        let mut rewrite_time_deleted = 0u64;
        if let Some(deletions) = deletions {
            // Sorted for block locality in the stable-partition reads; expand
            // only one batch at a time after popping so queued deletion vectors
            // never amplify memory as `Vec<u32>`.
            let mut offsets = deletions.to_sorted_iter();
            loop {
                addresses.clear();
                for offset in offsets.by_ref().take(FOLDING_BATCH_ROWS) {
                    if u64::from(offset) >= digest.physical_rows {
                        return Err(Error::invalid_input(format!(
                            "source fragment {} has a deleted row offset {offset} beyond its \
                             {} physical rows",
                            frag.id, digest.physical_rows
                        )));
                    }
                    addresses.push((digest.id << 32) | u64::from(offset));
                }
                if addresses.is_empty() {
                    break;
                }
                for translation in mapping.remap_row_ids(&addresses).await? {
                    match translation {
                        None => rewrite_time_deleted += 1,
                        Some(address) => {
                            let slot = destination_slot.get(&(address >> 32)).ok_or_else(|| {
                                Error::invalid_input(format!(
                                    "the mapping translates to fragment {} which is not a \
                                     destination of this transition",
                                    address >> 32
                                ))
                            })?;
                            expected[*slot].insert(address as u32);
                            expected_total += 1;
                        }
                    }
                }
            }
        }
        // Equation 1: rows dead at rewrite time, exactly the digest's count.
        if rewrite_time_deleted != digest.num_deleted_rows {
            return Err(Error::invalid_input(format!(
                "scan-time deletion accounting failed for source fragment {}: \
                 {rewrite_time_deleted} deleted rows predate the rewrite mapping but the \
                 digest records {} rewrite-time deletions",
                digest.id, digest.num_deleted_rows
            )));
        }
    }

    // The supplied destination deletion vectors, per destination.
    let mut supplied: Vec<RoaringBitmap> = Vec::with_capacity(group.new_fragments.len());
    let mut supplied_total = 0u64;
    let mut dest_iter = group.new_fragments.iter();
    let mut destination_deletions = FuturesOrdered::new();
    for frag in dest_iter.by_ref().take(concurrency) {
        destination_deletions.push_back(load_destination_deletions(dataset, frag));
    }

    while let Some(bitmap) = destination_deletions.next().await {
        let bitmap = bitmap?;
        if let Some(next_frag) = dest_iter.next() {
            destination_deletions.push_back(load_destination_deletions(dataset, next_frag));
        }
        supplied_total += bitmap.len();
        supplied.push(bitmap);
    }
    // Equation 2: cardinality, exactly the summed deltas.
    let expected_delta: u64 = source_deltas.iter().sum();
    if supplied_total != expected_delta {
        return Err(Error::invalid_input(format!(
            "destination deletion vectors hold {supplied_total} rows but the sources \
             gained {expected_delta} deletions since the scan"
        )));
    }
    debug_assert_eq!(expected_total, expected_delta);
    // Equation 3: positions, per destination, as sets.
    for (slot, digest) in transition.destinations.iter().enumerate() {
        if expected[slot] != supplied[slot] {
            let missing = (&expected[slot] - &supplied[slot]).iter().next();
            let extra = (&supplied[slot] - &expected[slot]).iter().next();
            return Err(Error::invalid_input(format!(
                "folded deletions do not land on the translated positions for destination \
                 fragment {}: missing translated offset {missing:?}, unexpected deletion \
                 offset {extra:?}",
                digest.id
            )));
        }
    }
    Ok(())
}

/// Every live row address of `fragments`: their physical rows minus deletions,
/// read from fragment metadata and deletion files.
pub async fn live_source_row_addrs(
    dataset: &Table,
    fragments: &[Fragment],
) -> Result<RoaringTreemap> {
    live_source_row_addrs_with_concurrency(dataset, fragments, deletion_io_concurrency(dataset))
        .await
}

async fn live_source_row_addrs_with_concurrency(
    dataset: &Table,
    fragments: &[Fragment],
    concurrency: usize,
) -> Result<RoaringTreemap> {
    let concurrency = concurrency.max(1);
    let mut addrs = RoaringTreemap::new();
    let mut iter = fragments.iter();
    let mut loaded = FuturesOrdered::new();
    for fragment in iter.by_ref().take(concurrency) {
        loaded.push_back(load_fragment_deletions_for_live_addrs(dataset, fragment));
    }

    while let Some(item) = loaded.next().await {
        let (fragment_id, physical_rows, deletions) = item?;
        if let Some(next_fragment) = iter.next() {
            loaded.push_back(load_fragment_deletions_for_live_addrs(
                dataset,
                next_fragment,
            ));
        }
        let start = u64::from(RowAddress::first_row(fragment_id));
        addrs.insert_range(start..start + physical_rows as u64);
        if let Some(deletions) = deletions {
            for offset in deletions.to_sorted_iter() {
                addrs.remove(u64::from(RowAddress::new_from_parts(fragment_id, offset)));
            }
        }
    }
    Ok(addrs)
}

/// Materialize the counts the fragment reuse digests and conservation
/// validation depend on, without changing the fragment list. Unlike
/// `migrate_fragments`, fully-deleted fragments are KEPT: the rewrite
/// group must still remove them from the manifest and the recorded
/// transition must still consume them (they contribute zero live rows), so
/// a silently shortened list would desynchronize the digests, the group and
/// the manifest.
pub async fn normalize_source_fragments(
    dataset: &Table,
    fragments: &[Fragment],
) -> Result<Vec<Fragment>> {
    normalize_source_fragments_with_concurrency(
        dataset,
        fragments,
        deletion_io_concurrency(dataset),
    )
    .await
}

async fn normalize_source_fragments_with_concurrency(
    dataset: &Table,
    fragments: &[Fragment],
    concurrency: usize,
) -> Result<Vec<Fragment>> {
    let concurrency = concurrency.max(1);
    let mut iter = fragments.iter();
    let mut in_flight = FuturesOrdered::new();
    for fragment in iter.by_ref().take(concurrency) {
        in_flight.push_back(normalize_one_fragment(dataset, fragment));
    }

    let mut normalized = Vec::with_capacity(fragments.len());
    while let Some(fragment) = in_flight.next().await {
        normalized.push(fragment?);
        if let Some(next_fragment) = iter.next() {
            in_flight.push_back(normalize_one_fragment(dataset, next_fragment));
        }
    }
    Ok(normalized)
}

#[cfg(test)]
mod tests {
    use std::fmt;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use arrow_array::record_batch;
    use async_trait::async_trait;
    use futures::stream::BoxStream;
    use lance_core::cache::{CacheMetricsKind, LanceCache, QuickCacheBackend};
    use lance_core::datatypes::Schema;
    use lance_core::utils::deletion::DeletionVector;
    use lance_file::version::ConcreteFileVersion;
    use lance_io::storage::Storage;
    use lance_io::storage::{
        BackendWrapper, CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload,
        ObjectMeta, PaginatedListOptions, PaginatedListResult, Path, PutMultipartOptions,
        PutOptions, PutPayload, PutResult, RenameOptions, Result as OSResult, StorageBackend,
    };
    use lance_table::format::pb::fragment_reuse_index_details as pb_fri;
    use lance_table::format::{
        DataStorageFormat, DeletionFile, DeletionFileType, Fragment, Manifest,
    };
    use lance_table::io::deletion::write_deletion_file;

    use super::*;
    use crate::TableBuilder;
    use crate::session::TableSession;
    use crate::test_util::{publish_manifest, write_file};

    #[derive(Debug, Default)]
    struct PhaseCounter {
        in_flight: AtomicUsize,
        peak_in_flight: AtomicUsize,
    }

    impl PhaseCounter {
        fn reset(&self) {
            self.in_flight.store(0, Ordering::SeqCst);
            self.peak_in_flight.store(0, Ordering::SeqCst);
        }

        fn peak(&self) -> usize {
            self.peak_in_flight.load(Ordering::SeqCst)
        }

        fn enter(&self) -> InFlightGuard<'_> {
            let current = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.peak_in_flight.fetch_max(current, Ordering::SeqCst);
            InFlightGuard(self)
        }
    }

    #[derive(Debug, Default)]
    struct ConcurrencyTracker {
        all: PhaseCounter,
        low_frags: PhaseCounter,
        high_frags: PhaseCounter,
    }

    impl ConcurrencyTracker {
        fn reset(&self) {
            self.all.reset();
            self.low_frags.reset();
            self.high_frags.reset();
        }

        fn peak(&self) -> usize {
            self.all.peak()
        }

        fn enter(&self, location: &Path) -> (InFlightGuard<'_>, Option<InFlightGuard<'_>>) {
            let phase = location
                .as_ref()
                .rsplit('/')
                .next()
                .and_then(|name| name.split('-').next())
                .and_then(|prefix| prefix.parse::<u64>().ok())
                .map(|frag_id| {
                    if frag_id < 4 {
                        self.low_frags.enter()
                    } else {
                        self.high_frags.enter()
                    }
                });
            (self.all.enter(), phase)
        }
    }

    struct InFlightGuard<'a>(&'a PhaseCounter);

    impl Drop for InFlightGuard<'_> {
        fn drop(&mut self) {
            self.0.in_flight.fetch_sub(1, Ordering::SeqCst);
        }
    }

    #[derive(Debug)]
    struct DelayedStore {
        inner: Arc<dyn StorageBackend>,
        tracker: Arc<ConcurrencyTracker>,
        delay: Duration,
    }

    impl fmt::Display for DelayedStore {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "DelayedStore({})", self.inner)
        }
    }

    #[async_trait]
    impl StorageBackend for DelayedStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> OSResult<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: PutMultipartOptions,
        ) -> OSResult<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(&self, location: &Path, options: GetOptions) -> OSResult<GetResult> {
            let _guard = self.tracker.enter(location);
            tokio::time::sleep(self.delay).await;
            self.inner.get_opts(location, options).await
        }

        async fn get_ranges(
            &self,
            location: &Path,
            ranges: &[std::ops::Range<u64>],
        ) -> OSResult<Vec<bytes::Bytes>> {
            let _guard = self.tracker.enter(location);
            tokio::time::sleep(self.delay).await;
            self.inner.get_ranges(location, ranges).await
        }

        fn delete_stream(
            &self,
            locations: BoxStream<'static, OSResult<Path>>,
        ) -> BoxStream<'static, OSResult<Path>> {
            self.inner.delete_stream(locations)
        }

        fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, OSResult<ObjectMeta>> {
            self.inner.list(prefix)
        }

        fn list_with_offset(
            &self,
            prefix: Option<&Path>,
            offset: &Path,
        ) -> BoxStream<'static, OSResult<ObjectMeta>> {
            self.inner.list_with_offset(prefix, offset)
        }

        async fn list_paginated(
            &self,
            prefix: Option<&str>,
            options: PaginatedListOptions,
        ) -> OSResult<PaginatedListResult> {
            self.inner.list_paginated(prefix, options).await
        }

        async fn list_with_delimiter(&self, prefix: Option<&Path>) -> OSResult<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> OSResult<()> {
            self.inner.copy_opts(from, to, options).await
        }

        async fn rename_opts(
            &self,
            from: &Path,
            to: &Path,
            options: RenameOptions,
        ) -> OSResult<()> {
            self.inner.rename_opts(from, to, options).await
        }
    }

    #[derive(Debug)]
    struct DelayedWrapper {
        tracker: Arc<ConcurrencyTracker>,
        delay: Duration,
    }

    impl BackendWrapper for DelayedWrapper {
        fn wrap(
            &self,
            _store_prefix: &str,
            original: Arc<dyn StorageBackend>,
        ) -> Arc<dyn StorageBackend> {
            Arc::new(DelayedStore {
                inner: original,
                tracker: self.tracker.clone(),
                delay: self.delay,
            })
        }
    }

    fn uncached_session() -> Arc<TableSession> {
        Arc::new(
            TableSession::with_caches(
                LanceCache::with_backend_and_metrics_kind(
                    Arc::new(QuickCacheBackend::with_capacity(0)),
                    CacheMetricsKind::Index,
                ),
                LanceCache::with_backend_and_metrics_kind(
                    Arc::new(QuickCacheBackend::with_capacity(0)),
                    CacheMetricsKind::Metadata,
                ),
                Default::default(),
            )
            .with_private_metadata_cache(),
        )
    }

    async fn create_test_table(
        num_frags: usize,
        rows_per_frag: usize,
        deleted_offsets: &[Option<Vec<u32>>],
    ) -> (
        tempfile::TempDir,
        Table,
        Vec<Fragment>,
        Arc<ConcurrencyTracker>,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().to_str().unwrap();
        let base = Path::from_absolute_path(dir.path()).unwrap();
        let store = Storage::local();
        let version = ConcreteFileVersion::V2_1;

        let values: Vec<i32> = (0..rows_per_frag as i32).collect();
        let batch = record_batch!(("id", Int32, values)).unwrap();
        let schema = Schema::try_from(batch.schema_ref().as_ref()).unwrap();

        let mut fragments = Vec::with_capacity(num_frags);
        for frag_id in 0..num_frags {
            let file =
                write_file(&store, &base, &format!("{frag_id}.lance"), &batch, version).await;
            let deletion_file = match deleted_offsets.get(frag_id).and_then(Option::as_ref) {
                Some(offsets) => {
                    let dv = DeletionVector::from_iter(offsets.iter().copied());
                    write_deletion_file(&base, frag_id as u64, 1, &dv, &store, 0)
                        .await
                        .unwrap()
                }
                None => None,
            };
            fragments.push(Fragment {
                files: vec![file],
                physical_rows: Some(rows_per_frag),
                deletion_file,
                ..Fragment::new(frag_id as u64)
            });
        }

        let mut manifest = Manifest::new(
            schema,
            Arc::new(fragments.clone()),
            DataStorageFormat::new(version),
            HashMap::new(),
        );
        publish_manifest(&store, &base, &mut manifest).await;

        let tracker = Arc::new(ConcurrencyTracker::default());
        let table = TableBuilder::from_uri(uri)
            .with_session(uncached_session())
            .load()
            .await
            .unwrap()
            .with_backend_wrappers([Arc::new(DelayedWrapper {
                tracker: tracker.clone(),
                delay: Duration::from_millis(25),
            }) as Arc<dyn BackendWrapper>]);
        tracker.reset();
        (dir, table, fragments, tracker)
    }

    fn missing_deletion_file(id: u64, num_deleted_rows: Option<usize>) -> DeletionFile {
        DeletionFile {
            read_version: 1,
            id,
            file_type: DeletionFileType::Bitmap,
            num_deleted_rows,
            base_id: None,
            path: None,
            inline: None,
        }
    }

    fn build_ordered_transition(
        sources: &[Fragment],
        dests: &[Fragment],
        surviving: RoaringTreemap,
    ) -> pb_fri::Transition {
        let mut changed_row_addrs = Vec::new();
        surviving.serialize_into(&mut changed_row_addrs).unwrap();
        pb_fri::Transition {
            sources: sources
                .iter()
                .map(|f| pb_fri::FragmentDigest {
                    id: f.id,
                    physical_rows: f.physical_rows.unwrap() as u64,
                    num_deleted_rows: 0,
                })
                .collect(),
            destinations: dests
                .iter()
                .map(|f| pb_fri::FragmentDigest {
                    id: f.id,
                    physical_rows: f.physical_rows.unwrap() as u64,
                    num_deleted_rows: 0,
                })
                .collect(),
            mapping: Some(pb_fri::transition::Mapping::OrderedCompaction(
                pb_fri::OrderedCompaction { changed_row_addrs },
            )),
        }
    }

    #[tokio::test]
    async fn live_source_row_addrs_concurrency_and_equivalence() {
        let deleted = vec![
            Some(vec![0, 2]),
            None,
            Some(vec![1]),
            Some(vec![3]),
            Some(vec![0, 1]),
            Some(vec![2]),
        ];
        let (_dir, table, fragments, tracker) = create_test_table(6, 4, &deleted).await;

        let seq = live_source_row_addrs_with_concurrency(&table, &fragments, 1)
            .await
            .unwrap();
        assert_eq!(tracker.peak(), 1);

        tracker.reset();
        let par = live_source_row_addrs_with_concurrency(&table, &fragments, 4)
            .await
            .unwrap();
        assert!(
            tracker.peak() > 1 && tracker.peak() <= 4,
            "expected bounded concurrency in 2..=4, got {}",
            tracker.peak()
        );
        assert_eq!(seq, par);
    }

    #[tokio::test]
    async fn normalize_source_fragments_concurrency_and_equivalence() {
        let deleted = vec![
            Some(vec![0, 2]),
            None,
            Some(vec![1]),
            Some(vec![3]),
            Some(vec![0, 1]),
            Some(vec![2]),
        ];
        let (_dir, table, mut fragments, tracker) = create_test_table(6, 4, &deleted).await;
        for frag in &mut fragments {
            frag.physical_rows = None;
            if let Some(deletion) = frag.deletion_file.as_mut() {
                deletion.num_deleted_rows = None;
            }
        }

        let seq = normalize_source_fragments_with_concurrency(&table, &fragments, 1)
            .await
            .unwrap();
        assert_eq!(tracker.peak(), 1);

        tracker.reset();
        let par = normalize_source_fragments_with_concurrency(&table, &fragments, 4)
            .await
            .unwrap();
        assert!(
            tracker.peak() > 1 && tracker.peak() <= 4,
            "expected bounded concurrency in 2..=4, got {}",
            tracker.peak()
        );
        assert_eq!(seq, par);
        for (i, frag) in par.iter().enumerate() {
            assert_eq!(frag.physical_rows, Some(4));
            let expected_del = deleted[i].as_ref().map(Vec::len);
            assert_eq!(
                frag.deletion_file.as_ref().and_then(|d| d.num_deleted_rows),
                expected_del
            );
        }
    }

    #[tokio::test]
    async fn validate_folded_deletions_concurrency_and_equivalence() {
        // 4 source fragments (4 rows each, row 1 deleted concurrently after rewrite)
        // compacted into 4 destination fragments (4 rows each, row 1 deleted).
        let deleted = vec![
            Some(vec![1]),
            Some(vec![1]),
            Some(vec![1]),
            Some(vec![1]),
            Some(vec![1]),
            Some(vec![1]),
            Some(vec![1]),
            Some(vec![1]),
        ];
        let (_dir, table, all_frags, tracker) = create_test_table(8, 4, &deleted).await;
        let sources = &all_frags[..4];
        let dests = &all_frags[4..8];

        let mut surviving = RoaringTreemap::new();
        for frag in sources {
            let start = u64::from(RowAddress::first_row(frag.id as u32));
            surviving.insert_range(start..start + 4);
        }
        let transition = build_ordered_transition(sources, dests, surviving);
        let group = RewriteGroup {
            old_fragments: sources.to_vec(),
            new_fragments: dests.to_vec(),
        };
        let manifest_by_id: HashMap<u64, &Fragment> = sources.iter().map(|f| (f.id, f)).collect();
        let source_deltas = vec![1u64; 4];

        validate_folded_deletions_with_concurrency(
            &table,
            &group,
            &transition,
            &manifest_by_id,
            &source_deltas,
            1,
        )
        .await
        .unwrap();
        assert_eq!(tracker.peak(), 1);
        assert_eq!(tracker.low_frags.peak(), 1);
        assert_eq!(tracker.high_frags.peak(), 1);

        tracker.reset();
        validate_folded_deletions_with_concurrency(
            &table,
            &group,
            &transition,
            &manifest_by_id,
            &source_deltas,
            4,
        )
        .await
        .unwrap();
        assert!(
            tracker.low_frags.peak() > 1 && tracker.low_frags.peak() <= 4,
            "expected bounded source concurrency in 2..=4, got {}",
            tracker.low_frags.peak()
        );
        assert!(
            tracker.high_frags.peak() > 1 && tracker.high_frags.peak() <= 4,
            "expected bounded destination concurrency in 2..=4, got {}",
            tracker.high_frags.peak()
        );
    }

    #[tokio::test]
    async fn live_source_row_addrs_preserves_first_error_order() {
        let (_dir, table, mut fragments, _tracker) = create_test_table(2, 4, &[None, None]).await;
        // Fragment 0 fails reading a missing deletion file; fragment 1 fails missing physical_rows.
        fragments[0].deletion_file = Some(missing_deletion_file(999_001, Some(1)));
        fragments[1].physical_rows = None;

        let seq_err = live_source_row_addrs_with_concurrency(&table, &fragments, 1)
            .await
            .unwrap_err();
        let par_err = live_source_row_addrs_with_concurrency(&table, &fragments, 4)
            .await
            .unwrap_err();
        assert_eq!(seq_err.to_string(), par_err.to_string());
        assert!(
            par_err.to_string().contains("0-1-999001"),
            "expected fragment 0 missing deletion file error (0-1-999001) to win, got: {par_err}"
        );
    }

    #[tokio::test]
    async fn validate_folded_deletions_preserves_source_and_dest_error_order() {
        let deleted = vec![None, None, Some(vec![1]), Some(vec![1])];
        let (_dir, table, all_frags, _tracker) = create_test_table(4, 4, &deleted).await;

        // Case 1: source 0 has a deletion read error; source 1 is missing from manifest_by_id.
        let mut src0 = all_frags[0].clone();
        src0.deletion_file = Some(missing_deletion_file(999_002, Some(1)));
        let src1 = all_frags[1].clone();
        let mut surviving = RoaringTreemap::new();
        for f in [&src0, &src1] {
            let start = u64::from(RowAddress::first_row(f.id as u32));
            surviving.insert_range(start..start + 4);
        }
        let transition =
            build_ordered_transition(&[src0.clone(), src1.clone()], &all_frags[2..], surviving);
        let group = RewriteGroup {
            old_fragments: vec![src0.clone(), src1.clone()],
            new_fragments: all_frags[2..].to_vec(),
        };
        let mut manifest_by_id: HashMap<u64, &Fragment> = HashMap::new();
        manifest_by_id.insert(src0.id, &src0);

        let seq_err = validate_folded_deletions_with_concurrency(
            &table,
            &group,
            &transition,
            &manifest_by_id,
            &[1, 1],
            1,
        )
        .await
        .unwrap_err();
        let par_err = validate_folded_deletions_with_concurrency(
            &table,
            &group,
            &transition,
            &manifest_by_id,
            &[1, 1],
            4,
        )
        .await
        .unwrap_err();
        assert_eq!(seq_err.to_string(), par_err.to_string());
        assert!(
            par_err.to_string().contains("0-1-999002"),
            "expected source 0 missing deletion file error (0-1-999002) to win, got: {par_err}"
        );

        // Case 2: destination 0 has a deletion read error; destination 1 has lying num_deleted_rows.
        let mut dst0 = all_frags[2].clone();
        dst0.deletion_file = Some(missing_deletion_file(999_003, Some(1)));
        let mut dst1 = all_frags[3].clone();
        dst1.deletion_file.as_mut().unwrap().num_deleted_rows = Some(99);
        let group = RewriteGroup {
            old_fragments: all_frags[..2].to_vec(),
            new_fragments: vec![dst0, dst1],
        };
        let manifest_by_id: HashMap<u64, &Fragment> =
            all_frags[..2].iter().map(|f| (f.id, f)).collect();
        let mut surviving = RoaringTreemap::new();
        for f in &all_frags[..2] {
            let start = u64::from(RowAddress::first_row(f.id as u32));
            surviving.insert_range(start..start + 4);
        }
        let transition = build_ordered_transition(&all_frags[..2], &group.new_fragments, surviving);

        let seq_err = validate_folded_deletions_with_concurrency(
            &table,
            &group,
            &transition,
            &manifest_by_id,
            &[0, 0],
            1,
        )
        .await
        .unwrap_err();
        let par_err = validate_folded_deletions_with_concurrency(
            &table,
            &group,
            &transition,
            &manifest_by_id,
            &[0, 0],
            4,
        )
        .await
        .unwrap_err();
        assert_eq!(seq_err.to_string(), par_err.to_string());
        assert!(
            par_err.to_string().contains("2-1-999003"),
            "expected destination 0 missing deletion file error (2-1-999003) to win, got: {par_err}"
        );
    }

    #[tokio::test]
    async fn normalize_source_fragments_preserves_first_error_order() {
        let (_dir, table, mut fragments, _tracker) = create_test_table(2, 4, &[None, None]).await;
        fragments[0].deletion_file = Some(missing_deletion_file(999_004, None));
        fragments[1].deletion_file = Some(missing_deletion_file(999_005, None));

        let seq_err = normalize_source_fragments_with_concurrency(&table, &fragments, 1)
            .await
            .unwrap_err();
        let par_err = normalize_source_fragments_with_concurrency(&table, &fragments, 4)
            .await
            .unwrap_err();
        assert_eq!(seq_err.to_string(), par_err.to_string());
        assert!(
            par_err.to_string().contains("0-1-999004")
                && !par_err.to_string().contains("1-1-999005"),
            "expected fragment 0 error (0-1-999004) to win over fragment 1 error (1-1-999005), got: {par_err}"
        );
    }
}
