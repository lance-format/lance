// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::scalar::inverted::documents::{CachedRowAddressOrder, ResidentAddressProjection};

enum PostingDocIds<'a> {
    Compressed {
        list: &'a CompressedPostingList,
        next_block: usize,
        ids: Vec<u32>,
        offset: usize,
    },
    Singleton(std::option::IntoIter<u32>),
}

impl Iterator for PostingDocIds<'_> {
    type Item = u32;

    fn next(&mut self) -> Option<u32> {
        match self {
            Self::Compressed {
                list,
                next_block,
                ids,
                offset,
            } => {
                if *offset == ids.len() {
                    if *next_block == list.blocks.len() {
                        return None;
                    }
                    list.decode_doc_ids(*next_block, ids);
                    *offset = 0;
                    *next_block += 1;
                }
                let doc_id = ids[*offset];
                *offset += 1;
                Some(doc_id)
            }
            Self::Singleton(iter) => iter.next(),
        }
    }
}

// Union a small number of sorted lists in 512 bytes of scratch. Start at
// the next occupied window, including when its end would overflow u32.
// The caller bounds fan-in, so finding the next head cannot turn a large
// sparse disjunction into a quadratic scan.
async fn count_doc_union<I: Iterator<Item = u32>>(cursors: impl Iterator<Item = I>) -> u64 {
    const SHIFT: u32 = 12;
    let mut heads: Vec<_> = cursors.map(Iterator::peekable).collect();
    let mut count = 0;
    let mut advanced = 0usize;
    while let Some(first) = heads.iter_mut().filter_map(|h| h.peek().copied()).min() {
        let mut words = [0u64; 1 << (SHIFT - 6)];
        for head in &mut heads {
            while let Some(doc) = head.next_if(|d| *d >> SHIFT == first >> SHIFT) {
                words[(doc as usize >> 6) & (words.len() - 1)] |= 1u64 << (doc & 63);
                advanced += 1;
                if advanced.is_multiple_of(4096) {
                    tokio::task::yield_now().await;
                }
            }
        }
        count += words.iter().map(|w| u64::from(w.count_ones())).sum::<u64>();
    }
    count
}

// All but one entry in a partition batch are `Posting`, so boxing it would
// add a heap allocation per term just to shrink the single `Addresses` entry.
#[allow(clippy::large_enum_variant)]
enum PartitionRead {
    Posting(QueryPosting),
    Addresses(ResidentAddressProjection),
}

impl InvertedIndex {
    /// Probe already-resident posting lengths for a single-term witness. The
    /// caller supplies an upper bound on every snapshot exclusion between the
    /// two inclusive physical row addresses, or declines the proof.
    pub fn certifies_term_rows(
        &self,
        terms: &BTreeSet<String>,
        threshold: u64,
        exclusions: impl Fn(u64, u64) -> Option<u64>,
    ) -> bool {
        self.partitions.iter().any(|part| {
            let PartitionDocumentStore::Modern(docs) = &part.docs else {
                return false;
            };
            let Some(addresses) = docs.resident_address_projection() else {
                return false;
            };
            if addresses.cached_row_address_order() != CachedRowAddressOrder::Ordered
                || addresses.live_len() != docs.len()
                || docs.len() == 0
            {
                return false;
            }
            let first = addresses.address(DocId::new(0));
            let last = addresses.address(DocId::new((docs.len() - 1) as u32));
            let Some(excluded) = first.zip(last).and_then(|(lo, hi)| exclusions(lo, hi)) else {
                return false;
            };
            terms.iter().any(|term| {
                part.tokens
                    .get(term)
                    .and_then(|id| part.inverted_list.loaded_posting_len(id))
                    .is_some_and(|len| (len as u64).saturating_sub(excluded) >= threshold)
            })
        })
    }

    /// Count an OR over scalar text documents in one disjoint owned segment.
    /// The mask must describe current visible rows of that segment. The caller
    /// guarantees row granularity, and passes the *remaining* global budget.
    /// Returns None if the merged postings cannot be certified as distinct
    /// visible rows using bounded state. The caller can then read that segment's
    /// visible source rows.
    pub async fn try_count_term_rows(
        &self,
        terms: &BTreeSet<String>,
        mask: &RowAddrMask,
        budget: u64,
    ) -> Result<Option<u64>> {
        self.count_terms(terms, mask, budget, None, &NoOpMetricsCollector)
            .await
    }

    /// Count exact OR matches for one fully indexed, unfiltered row-level scan.
    /// The caller supplies the current fragment sizes and rules out stable IDs,
    /// deletions, overlays and finite query pools. Decline if the ordinary search needs admission
    /// or the matching addresses are not distinct and in scope.
    #[doc(hidden)]
    pub async fn try_count_unfiltered_term_rows(
        &self,
        terms: &BTreeSet<String>,
        physical_rows: &HashMap<u32, usize>,
        metrics: &dyn MetricsCollector,
    ) -> Result<Option<u64>> {
        if crate::scalar::lance_format::index_payload_budget(self.live_store()?.as_ref()).is_some()
            || !self.deleted_fragments.is_empty()
        {
            return Ok(None);
        }
        let all = RowAddrMask::all_rows();
        self.count_terms(
            terms,
            self.allowed_rows.as_deref().unwrap_or(&all),
            u64::MAX,
            Some(physical_rows),
            metrics,
        )
        .await
    }

    async fn count_terms(
        &self,
        terms: &BTreeSet<String>,
        mask: &RowAddrMask,
        budget: u64,
        physical_rows: Option<&HashMap<u32, usize>>,
        metrics: &dyn MetricsCollector,
    ) -> Result<Option<u64>> {
        let io_parallelism = self.live_store()?.io_parallelism().max(1);
        let mut count = 0u64;
        let mut previous_row = None;
        for part in self.partitions.iter() {
            let token_ids: Vec<u32> = terms
                .iter()
                .filter_map(|term| part.tokens.get(term))
                .collect();
            if token_ids.is_empty() {
                continue;
            }
            // Check document store kind before issuing posting I/O so legacy
            // partitions fall back immediately without reading unused postings.
            let PartitionDocumentStore::Modern(docs) = &part.docs else {
                return Ok(None);
            };
            // Avoid turning a cold sparse lookup into a full address-column
            // read. A dense posting by itself proves that the OR cannot be
            // sparse. With no resident length evidence keep normal search.
            let read_policy = if physical_rows.is_some() {
                if !docs.projection_resident()
                    && docs.large_cold_address_column().await
                    && !token_ids.iter().any(|id| {
                        part.inverted_list
                            .loaded_posting_len(*id)
                            .is_some_and(|len| !docs.prefer_sparse_document_read(len))
                    })
                {
                    return Ok(None);
                }
                PostingReadPolicy::CacheAwareExact
            } else {
                PostingReadPolicy::ReadAhead
            };
            // Use the same group demand heuristic as ranked search. A dense
            // request can share a group read while a lone rare term should
            // not pull in all its neighbours. Keep metadata's read-ahead.
            let (bounds, demand) = if physical_rows.is_some() && token_ids.len() > 1 {
                let bounds = part
                    .inverted_list
                    .ensure_grouping_boundaries_restored()
                    .await;
                let counts = partition::posting_group_demand_counts(
                    &part.inverted_list,
                    token_ids.iter().copied(),
                    bounds.as_deref(),
                );
                (bounds, counts)
            } else {
                (None, HashMap::new())
            };
            let read_count = token_ids.len() + 1;
            let reads = std::iter::once(None)
                .chain(token_ids.into_iter().map(Some))
                .map(|maybe_id| {
                    let read_policy = maybe_id.map_or(read_policy, |id| {
                        partition::effective_posting_read_policy(
                            &part.inverted_list,
                            read_policy,
                            &demand,
                            false,
                            id,
                            bounds.as_deref(),
                        )
                    });
                    async move {
                        match maybe_id {
                            None => docs
                                .address_projection_with_io_stats(
                                    metrics.io_stats().map(|s| s.recorder()),
                                )
                                .await
                                .map(PartitionRead::Addresses),
                            Some(id) => part
                                .inverted_list
                                .query_posting_with_policy(id, false, metrics, read_policy)
                                .await
                                .map(PartitionRead::Posting),
                        }
                    }
                });
            // Keep the partition's address projection and posting reads within
            // `io_parallelism` without spawning background tasks. Use
            // `buffer_unordered` so a slow address projection read neither
            // blocks later postings from starting nor delays returning a ready
            // posting error.
            let mut reads = stream::iter(reads).buffer_unordered(io_parallelism);
            let mut postings = Vec::with_capacity(read_count - 1);
            let mut addresses = None;
            while let Some(item) = reads.try_next().await? {
                match item {
                    PartitionRead::Posting(posting) => postings.push(posting),
                    PartitionRead::Addresses(proj) => addresses = Some(proj),
                }
            }
            let addresses = addresses.expect("address projection read is always scheduled");
            // Compressed posting keys are ordered local DocIds even when stable
            // row IDs or compaction make the projected row addresses unordered.
            let mut cursors = postings
                .iter()
                .map(|posting| -> Result<_> {
                    match posting {
                        QueryPosting::Compressed(list)
                            if list.length as usize > docs.len()
                                || list.blocks.len()
                                    != (list.length as usize).div_ceil(list.block_size) =>
                        {
                            Err(Error::index(
                                "posting length inconsistent with block or document count",
                            ))
                        }
                        QueryPosting::Compressed(compressed) => Ok(PostingDocIds::Compressed {
                            list: compressed,
                            next_block: 0,
                            ids: Vec::with_capacity(compressed.block_size),
                            offset: 0,
                        }),
                        QueryPosting::Singleton(singleton) => {
                            Ok(PostingDocIds::Singleton(Some(singleton.doc_id).into_iter()))
                        }
                        QueryPosting::Plain(_) => Err(Error::index(
                            "unexpected plain posting in partitioned index",
                        )),
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            // The reader checks the final DocId against the document count.
            // Like search, rely on the format's strictly increasing posting
            // keys. Only one partition with a one-to-one projection can skip
            // the per-hit address and cross-partition uniqueness checks.
            if let Some(rows) = physical_rows
                && self.partitions.len() == 1
                && mask.is_select_all()
                && addresses.covers_distinct_rows(rows)
            {
                if let [posting] = postings.as_slice() {
                    return Ok(Some(posting.len() as u64));
                }
                // Bound the per-window scan and amortize clearing 64 words
                // over at least one posting per word on average.
                let entries: usize = postings.iter().map(QueryPosting::len).sum();
                if postings.len() <= 16 && entries >= docs.len().div_ceil(64) {
                    return Ok(Some(count_doc_union(cursors.iter_mut()).await));
                }
            }
            // Keep decode buffers in place when the merge heap swaps heads,
            // and reuse the address span for adjacent DocIds.
            let mut hint = 0;
            let mut fragment = None;
            for (advanced, doc) in cursors.iter_mut().kmerge().dedup().enumerate() {
                if let Some(row) = addresses.address_with_hint(DocId::new(doc), &mut hint)
                    && mask.selected(row)
                {
                    if let Some(rows) = physical_rows {
                        let address = RowAddress::from(row);
                        let id = address.fragment_id();
                        if !matches!(fragment, Some((current, _)) if current == id) {
                            fragment = rows.get(&id).map(|&len| (id, len));
                        }
                        if fragment.is_none_or(|(_, len)| address.row_offset() as usize >= len) {
                            return Ok(None);
                        }
                    }
                    // A local DocId union alone cannot deduplicate across
                    // reordered, reused, or consolidated partitions.
                    if previous_row.is_some_and(|previous| previous >= row) {
                        return Ok(None);
                    }
                    previous_row = Some(row);
                    count += 1;
                    if count == budget {
                        return Ok(Some(count));
                    }
                }
                if advanced % 4096 == 4095 {
                    tokio::task::yield_now().await;
                }
            }
        }
        Ok(Some(count))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use arrow_array::RecordBatch;
    use lance_core::cache::LanceCache;
    use lance_core::utils::tempfile::TempObjDir;
    use lance_io::storage::Storage;

    use super::*;
    use crate::scalar::inverted::builder::{InnerBuilder, PositionRecorder};
    use crate::scalar::lance_format::LanceIndexStore;

    #[tokio::test]
    async fn doc_union_deduplicates_across_window_and_word_boundaries() {
        let lists = [
            vec![0, 63, 64, 4095, 4096, 4097, u32::MAX],
            vec![],
            vec![0, 64, 4095, 4096, u32::MAX - 1, u32::MAX],
        ];
        assert_eq!(
            count_doc_union(lists.iter().map(|l| l.iter().copied())).await,
            8
        );
        let dense = [(0..33000).step_by(2), (0..33000).step_by(3)];
        assert_eq!(count_doc_union(dense.into_iter()).await, 22000);
    }

    #[derive(Default, Debug)]
    struct TotalHitsProbeState {
        in_flight: AtomicUsize,
        peak_in_flight: AtomicUsize,
        posting_reads: AtomicUsize,
        address_reads: AtomicUsize,
        peak_distinct_files: AtomicUsize,
        active_postings: AtomicUsize,
        active_addresses: AtomicUsize,
        address_entered: tokio::sync::Notify,
    }

    impl TotalHitsProbeState {
        fn record_enter(&self, is_address: bool) {
            let in_flight = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.peak_in_flight.fetch_max(in_flight, Ordering::SeqCst);
            if is_address {
                self.address_reads.fetch_add(1, Ordering::SeqCst);
                self.active_addresses.fetch_add(1, Ordering::SeqCst);
                self.address_entered.notify_waiters();
            } else {
                self.posting_reads.fetch_add(1, Ordering::SeqCst);
                self.active_postings.fetch_add(1, Ordering::SeqCst);
            }
            let distinct = usize::from(self.active_postings.load(Ordering::SeqCst) > 0)
                + usize::from(self.active_addresses.load(Ordering::SeqCst) > 0);
            self.peak_distinct_files
                .fetch_max(distinct, Ordering::SeqCst);
        }

        fn record_exit(&self, is_address: bool) {
            if is_address {
                self.active_addresses.fetch_sub(1, Ordering::SeqCst);
            } else {
                self.active_postings.fetch_sub(1, Ordering::SeqCst);
            }
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
        }
    }

    struct TotalHitsProbeGuard<'a> {
        state: &'a TotalHitsProbeState,
        is_address: bool,
    }

    impl Drop for TotalHitsProbeGuard<'_> {
        fn drop(&mut self) {
            self.state.record_exit(self.is_address);
        }
    }

    struct TotalHitsProbeReader {
        inner: Arc<dyn IndexReader>,
        state: Arc<TotalHitsProbeState>,
        is_address: bool,
        delay: std::time::Duration,
        block_addresses: bool,
        fail_with: Option<String>,
    }

    impl TotalHitsProbeReader {
        async fn enter_and_delay(&self) -> Result<TotalHitsProbeGuard<'_>> {
            self.state.record_enter(self.is_address);
            let guard = TotalHitsProbeGuard {
                state: &self.state,
                is_address: self.is_address,
            };
            if self.is_address && self.block_addresses {
                std::future::pending::<()>().await;
            }
            if !self.is_address && self.block_addresses && self.fail_with.is_some() {
                let notified = self.state.address_entered.notified();
                if self.state.address_reads.load(Ordering::SeqCst) == 0 {
                    notified.await;
                }
            }
            if !self.delay.is_zero() {
                tokio::time::sleep(self.delay).await;
            }
            if let Some(msg) = &self.fail_with {
                return Err(Error::index(msg.clone()));
            }
            Ok(guard)
        }
    }

    #[async_trait]
    impl IndexReader for TotalHitsProbeReader {
        async fn read_record_batch(&self, n: u64, batch_size: u64) -> Result<RecordBatch> {
            let _guard = self.enter_and_delay().await?;
            self.inner.read_record_batch(n, batch_size).await
        }

        async fn read_global_buffer(&self, index: u32) -> Result<bytes::Bytes> {
            self.inner.read_global_buffer(index).await
        }

        async fn read_range(
            &self,
            range: std::ops::Range<usize>,
            projection: Option<&[&str]>,
        ) -> Result<RecordBatch> {
            let _guard = self.enter_and_delay().await?;
            self.inner.read_range(range, projection).await
        }

        async fn read_ranges(
            &self,
            ranges: &[std::ops::Range<usize>],
            projection: Option<&[&str]>,
        ) -> Result<RecordBatch> {
            let _guard = self.enter_and_delay().await?;
            self.inner.read_ranges(ranges, projection).await
        }

        async fn num_batches(&self, batch_size: u64) -> u32 {
            self.inner.num_batches(batch_size).await
        }

        fn num_rows(&self) -> usize {
            self.inner.num_rows()
        }

        fn schema(&self) -> &lance_core::datatypes::Schema {
            self.inner.schema()
        }
    }

    #[derive(Debug)]
    struct TotalHitsProbeStore {
        inner: Arc<dyn IndexStore>,
        state: Arc<TotalHitsProbeState>,
        io_parallelism: usize,
        delay: std::time::Duration,
        block_addresses: bool,
        fail_postings: Option<String>,
    }

    impl DeepSizeOf for TotalHitsProbeStore {
        fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
            self.inner.deep_size_of_children(context)
        }
    }

    #[async_trait]
    impl IndexStore for TotalHitsProbeStore {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn clone_arc(&self) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.clone(),
                state: self.state.clone(),
                io_parallelism: self.io_parallelism,
                delay: self.delay,
                block_addresses: self.block_addresses,
                fail_postings: self.fail_postings.clone(),
            })
        }

        fn io_parallelism(&self) -> usize {
            self.io_parallelism
        }

        fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.with_io_priority(io_priority),
                state: self.state.clone(),
                io_parallelism: self.io_parallelism,
                delay: self.delay,
                block_addresses: self.block_addresses,
                fail_postings: self.fail_postings.clone(),
            })
        }

        fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.with_io_buffer_size(bytes),
                state: self.state.clone(),
                io_parallelism: self.io_parallelism,
                delay: self.delay,
                block_addresses: self.block_addresses,
                fail_postings: self.fail_postings.clone(),
            })
        }

        async fn new_index_file(
            &self,
            name: &str,
            schema: Arc<arrow_schema::Schema>,
        ) -> Result<Box<dyn crate::scalar::IndexWriter>> {
            self.inner.new_index_file(name, schema).await
        }

        async fn open_index_file(&self, name: &str) -> Result<Arc<dyn IndexReader>> {
            let reader = self.inner.open_index_file(name).await?;
            let is_address = name.ends_with(DOCS_FILE);
            let is_posting = name.ends_with(INVERT_LIST_FILE);
            if is_address || is_posting {
                Ok(Arc::new(TotalHitsProbeReader {
                    inner: reader,
                    state: self.state.clone(),
                    is_address,
                    delay: self.delay,
                    block_addresses: self.block_addresses,
                    fail_with: if is_posting {
                        self.fail_postings.clone()
                    } else {
                        None
                    },
                }))
            } else {
                Ok(reader)
            }
        }

        async fn copy_index_file(
            &self,
            name: &str,
            dest_store: &dyn IndexStore,
        ) -> Result<crate::scalar::IndexFile> {
            self.inner.copy_index_file(name, dest_store).await
        }

        async fn copy_index_file_to(
            &self,
            name: &str,
            new_name: &str,
            dest_store: &dyn IndexStore,
        ) -> Result<crate::scalar::IndexFile> {
            self.inner
                .copy_index_file_to(name, new_name, dest_store)
                .await
        }

        async fn rename_index_file(
            &self,
            name: &str,
            new_name: &str,
        ) -> Result<crate::scalar::IndexFile> {
            self.inner.rename_index_file(name, new_name).await
        }

        async fn delete_index_file(&self, name: &str) -> Result<()> {
            self.inner.delete_index_file(name).await
        }

        async fn list_files_with_sizes(&self) -> Result<Vec<crate::scalar::IndexFile>> {
            self.inner.list_files_with_sizes().await
        }
    }

    async fn build_single_partition_many_tokens(
        store: &Arc<LanceIndexStore>,
        num_tokens: u32,
    ) -> Arc<InvertedIndex> {
        let mut builder = InnerBuilder::new_with_format_version(
            0,
            false,
            TokenSetFormat::default(),
            InvertedListFormatVersion::V1,
        );
        for t in 0..num_tokens {
            builder.tokens.get_or_add(&format!("term_{t}"));
            let mut posting =
                PostingListBuilder::new_with_posting_tail_codec(false, PostingTailCodec::Fixed32);
            // Use distinct non-overlapping doc ids per token so every token
            // contributes unique visible rows.
            for d in 0..2u32 {
                posting.add(t * 2 + d, PositionRecorder::Count(1));
                builder.docs.append((t * 2 + d) as u64, 4);
            }
            builder.posting_lists.push(posting);
        }
        builder.write(store.as_ref()).await.unwrap();

        let metadata = std::collections::HashMap::from_iter(vec![
            (
                "partitions".to_owned(),
                serde_json::to_string(&[0u64]).unwrap(),
            ),
            (
                "params".to_owned(),
                serde_json::to_string(&InvertedIndexParams::default()).unwrap(),
            ),
            (
                TOKEN_SET_FORMAT_KEY.to_owned(),
                TokenSetFormat::default().to_string(),
            ),
        ]);
        let mut writer = store
            .new_index_file(METADATA_FILE, Arc::new(arrow_schema::Schema::empty()))
            .await
            .unwrap();
        writer.finish_with_metadata(metadata).await.unwrap();

        InvertedIndex::load(store.clone(), None, &LanceCache::no_cache())
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn scanner_count_requires_visible_distinct_rows() -> Result<()> {
        let dir = TempObjDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            dir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        build_single_partition_many_tokens(&store, 2048).await;
        let cache = LanceCache::with_capacity(16 << 20);
        let mut index = InvertedIndex::load(store, None, &cache).await?;
        let terms = BTreeSet::from(["term_0".to_owned()]);
        let rows = HashMap::from([(0, 4096)]);
        assert_eq!(
            index
                .try_count_unfiltered_term_rows(&terms, &rows, &NoOpMetricsCollector)
                .await?,
            Some(2)
        );
        let PartitionDocumentStore::Modern(docs) = &index.partitions[0].docs else {
            panic!("expected a modern document store")
        };
        // The first cold count must not force an uncompressed projection.
        assert!(
            docs.resident_address_projection()
                .unwrap()
                .covers_distinct_rows(&rows)
        );
        let mask = Arc::new(RowAddrMask::from_allowed([1u64].into_iter().collect()));
        assert_eq!(
            index
                .with_allowed_rows_shared(mask)
                .try_count_unfiltered_term_rows(&terms, &rows, &NoOpMetricsCollector)
                .await?,
            Some(1)
        );
        assert_eq!(
            index
                .try_count_unfiltered_term_rows(
                    &terms,
                    &HashMap::from([(0, 1)]),
                    &NoOpMetricsCollector
                )
                .await?,
            None
        );

        // Model two postings partitions that resolve to the same physical rows.
        let first = index.partitions[0].clone();
        Arc::get_mut(&mut index).unwrap().partitions = Arc::new(vec![first.clone(), first]);
        assert_eq!(
            index
                .try_count_unfiltered_term_rows(&terms, &rows, &NoOpMetricsCollector)
                .await?,
            None
        );
        Ok(())
    }

    fn assert_send<T: Send>(_value: &T) {}

    #[tokio::test]
    async fn fts_total_hits_concurrent_postings_and_addresses_overlap() -> Result<()> {
        let dir = TempObjDir::default();
        let base_store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            dir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        let num_tokens = 8u32;
        let _built = build_single_partition_many_tokens(&base_store, num_tokens).await;
        let terms: BTreeSet<String> = (0..num_tokens).map(|t| format!("term_{t}")).collect();
        let mask = RowAddrMask::default();
        let delay = std::time::Duration::from_millis(25);

        let serial_state = Arc::new(TotalHitsProbeState::default());
        let serial_store: Arc<dyn IndexStore> = Arc::new(TotalHitsProbeStore {
            inner: base_store.clone(),
            state: serial_state.clone(),
            io_parallelism: 1,
            delay,
            block_addresses: false,
            fail_postings: None,
        });
        let serial_index = InvertedIndex::load(serial_store, None, &LanceCache::no_cache()).await?;
        let serial_count = serial_index.try_count_term_rows(&terms, &mask, 100).await?;

        let concurrent_state = Arc::new(TotalHitsProbeState::default());
        let concurrent_store: Arc<dyn IndexStore> = Arc::new(TotalHitsProbeStore {
            inner: base_store,
            state: concurrent_state.clone(),
            io_parallelism: 4,
            delay,
            block_addresses: false,
            fail_postings: None,
        });
        let concurrent_index =
            InvertedIndex::load(concurrent_store, None, &LanceCache::no_cache()).await?;
        let fut = concurrent_index.try_count_term_rows(&terms, &mask, 100);
        assert_send(&fut);
        let concurrent_count = fut.await?;

        assert_eq!(serial_count, Some((num_tokens * 2) as u64));
        assert_eq!(concurrent_count, serial_count);
        assert_eq!(serial_state.peak_in_flight.load(Ordering::SeqCst), 1);
        assert!(
            concurrent_state.posting_reads.load(Ordering::SeqCst) >= 1
                && concurrent_state.address_reads.load(Ordering::SeqCst) >= 1,
            "expected both posting and address reads, got postings={}, addresses={}",
            concurrent_state.posting_reads.load(Ordering::SeqCst),
            concurrent_state.address_reads.load(Ordering::SeqCst),
        );
        let peak = concurrent_state.peak_in_flight.load(Ordering::SeqCst);
        assert!(
            (2..=4).contains(&peak),
            "expected 2 <= peak_in_flight <= 4, got {peak}"
        );
        assert_eq!(
            concurrent_state.peak_distinct_files.load(Ordering::SeqCst),
            2,
            "expected posting list and address projection reads to overlap"
        );
        Ok(())
    }

    #[tokio::test]
    async fn fts_total_hits_caps_in_flight_at_io_parallelism() -> Result<()> {
        let dir = TempObjDir::default();
        let base_store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            dir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        let num_tokens = 8u32;
        let _built = build_single_partition_many_tokens(&base_store, num_tokens).await;
        let terms: BTreeSet<String> = (0..num_tokens).map(|t| format!("term_{t}")).collect();
        let mask = RowAddrMask::default();

        for cap in [1usize, 2, 3] {
            let state = Arc::new(TotalHitsProbeState::default());
            let store: Arc<dyn IndexStore> = Arc::new(TotalHitsProbeStore {
                inner: base_store.clone(),
                state: state.clone(),
                io_parallelism: cap,
                delay: std::time::Duration::from_millis(15),
                block_addresses: false,
                fail_postings: None,
            });
            let index = InvertedIndex::load(store, None, &LanceCache::no_cache()).await?;
            let count = index.try_count_term_rows(&terms, &mask, 100).await?;
            assert_eq!(count, Some((num_tokens * 2) as u64));
            let peak = state.peak_in_flight.load(Ordering::SeqCst);
            assert!(
                peak <= cap,
                "cap={cap}: peak_in_flight {peak} exceeded io_parallelism"
            );
            if cap >= 2 {
                assert!(
                    peak >= 2,
                    "cap={cap}: expected concurrent overlap, got peak_in_flight={peak}"
                );
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn fts_total_hits_skips_address_projection_on_miss() -> Result<()> {
        let dir = TempObjDir::default();
        let base_store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            dir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        let _built = build_single_partition_many_tokens(&base_store, 4).await;
        let state = Arc::new(TotalHitsProbeState::default());
        let store: Arc<dyn IndexStore> = Arc::new(TotalHitsProbeStore {
            inner: base_store,
            state: state.clone(),
            io_parallelism: 4,
            delay: std::time::Duration::ZERO,
            block_addresses: false,
            fail_postings: None,
        });
        let index = InvertedIndex::load(store, None, &LanceCache::no_cache()).await?;
        let terms = BTreeSet::from(["nonexistent_term".to_owned()]);
        assert_eq!(
            index
                .try_count_term_rows(&terms, &RowAddrMask::default(), 10)
                .await?,
            Some(0)
        );
        assert_eq!(state.posting_reads.load(Ordering::SeqCst), 0);
        assert_eq!(state.address_reads.load(Ordering::SeqCst), 0);
        Ok(())
    }

    #[tokio::test]
    async fn fts_total_hits_error_not_blocked_by_pending_address() -> Result<()> {
        let dir = TempObjDir::default();
        let base_store = Arc::new(LanceIndexStore::new(
            Storage::local().into(),
            dir.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        let _built = build_single_partition_many_tokens(&base_store, 2).await;
        let terms = BTreeSet::from(["term_0".to_owned(), "term_1".to_owned()]);

        // With io_parallelism = 2 and a permanently pending address projection
        // read at the head of the iterator, a ready posting error must still be
        // returned immediately rather than blocking behind the address read.
        let err_state = Arc::new(TotalHitsProbeState::default());
        let err_store: Arc<dyn IndexStore> = Arc::new(TotalHitsProbeStore {
            inner: base_store,
            state: err_state.clone(),
            io_parallelism: 2,
            delay: std::time::Duration::ZERO,
            block_addresses: true,
            fail_postings: Some("injected posting failure".to_owned()),
        });
        let err_index = InvertedIndex::load(err_store, None, &LanceCache::no_cache()).await?;
        let err = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            err_index.try_count_term_rows(&terms, &RowAddrMask::default(), 10),
        )
        .await
        .expect("posting error was blocked behind pending address read")
        .expect_err("expected posting read failure to propagate");
        assert!(
            err.to_string().contains("injected posting failure"),
            "unexpected error: {err}"
        );
        assert!(
            err_state.address_reads.load(Ordering::SeqCst) >= 1,
            "expected address read to be in flight"
        );
        Ok(())
    }
}
