// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};

use arrow::buffer::ScalarBuffer;
use arrow_array::{RecordBatch, UInt32Array, UInt64Array};
use arrow_schema::Schema;
use lance_core::cache::{
    CacheBackend, CacheCodec, CacheEntry, CacheLoader, InternalCacheKey, LanceCache, WeakLanceCache,
};
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::address::RowAddress;
use lance_core::utils::tempfile::TempObjDir;
use lance_core::{ROW_ID, Result};
use lance_derive::async_trait;
use lance_io::storage::Storage;
use lance_select::RowAddrTreeMap;
use roaring::RoaringBitmap;
use tokio::sync::OnceCell;
use uuid::Uuid;

use crate::scalar::inverted::index::{NUM_TOKEN_COL, dequantize_doc_length, quantize_doc_length};
use crate::scalar::inverted::search_memory::FtsSearchMemory;
use crate::scalar::lance_format::LanceIndexStore;
use crate::scalar::{IndexFile, IndexReader, IndexStore, IndexWriter, OldIndexDataFilter};

use super::compact::{ContiguousRun, ExactDocLengths, FragmentSpan, MAX_OVERLAPPING_LOOKUP_RUNS};
use super::lookup::AddressLookupRun;
use super::tests::{
    TestRemapper, counted_store, eviction_test_store, open_documents, test_owned_addresses,
    test_store, write_documents,
};
use super::*;

#[derive(Debug, Default)]
struct NoResidentProbeBackend {
    entries: tokio::sync::Mutex<HashMap<InternalCacheKey, (CacheEntry, usize)>>,
}

#[async_trait]
impl CacheBackend for NoResidentProbeBackend {
    async fn get(&self, key: &InternalCacheKey, _codec: Option<CacheCodec>) -> Option<CacheEntry> {
        self.entries
            .lock()
            .await
            .get(key)
            .map(|(entry, _)| entry.clone())
    }

    async fn insert(
        &self,
        key: &InternalCacheKey,
        entry: CacheEntry,
        size_bytes: usize,
        _codec: Option<CacheCodec>,
    ) {
        self.entries.lock().await.insert(*key, (entry, size_bytes));
    }

    async fn get_or_insert<'a>(
        &self,
        key: &InternalCacheKey,
        loader: CacheLoader<'a>,
        codec: Option<CacheCodec>,
    ) -> Result<(CacheEntry, bool)> {
        if let Some(entry) = self.get(key, codec).await {
            return Ok((entry, true));
        }
        let (entry, size_bytes) = loader.await?;
        self.insert(key, entry.clone(), size_bytes, codec).await;
        Ok((entry, false))
    }

    async fn invalidate(&self, key: &InternalCacheKey) {
        self.entries.lock().await.remove(key);
    }

    async fn clear(&self) {
        self.entries.lock().await.clear();
    }

    async fn num_entries(&self) -> usize {
        self.entries.lock().await.len()
    }

    async fn size_bytes(&self) -> usize {
        self.entries
            .lock()
            .await
            .values()
            .map(|(_, size_bytes)| *size_bytes)
            .sum()
    }
}

struct EvictOnLengthsReadReader {
    inner: Arc<dyn IndexReader>,
    cache: Arc<LanceCache>,
    armed: Arc<AtomicBool>,
    evictions: Arc<AtomicUsize>,
}

#[async_trait]
impl IndexReader for EvictOnLengthsReadReader {
    async fn read_record_batch(&self, n: u64, batch_size: u64) -> Result<RecordBatch> {
        self.inner.read_record_batch(n, batch_size).await
    }

    async fn read_global_buffer(&self, index: u32) -> Result<bytes::Bytes> {
        self.inner.read_global_buffer(index).await
    }

    async fn read_range(
        &self,
        range: Range<usize>,
        projection: Option<&[&str]>,
    ) -> Result<RecordBatch> {
        let batch = self.inner.read_range(range, projection).await?;
        if self.armed.load(Ordering::Acquire) && projection == Some(&[NUM_TOKEN_COL]) {
            self.cache
                .invalidate_with_key(&DocRowIdsKey { partition_id: 0 })
                .await;
            self.evictions.fetch_add(1, Ordering::Relaxed);
        }
        Ok(batch)
    }

    async fn read_ranges(
        &self,
        ranges: &[Range<usize>],
        projection: Option<&[&str]>,
    ) -> Result<RecordBatch> {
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

    fn file_size_bytes(&self) -> Option<u64> {
        self.inner.file_size_bytes()
    }
}

#[derive(Debug)]
struct EvictOnLengthsReadStore {
    inner: Arc<dyn IndexStore>,
    target: String,
    cache: Arc<LanceCache>,
    armed: Arc<AtomicBool>,
    evictions: Arc<AtomicUsize>,
}

impl DeepSizeOf for EvictOnLengthsReadStore {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.inner.deep_size_of_children(context)
    }
}

#[async_trait]
impl IndexStore for EvictOnLengthsReadStore {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn clone_arc(&self) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.clone(),
            target: self.target.clone(),
            cache: self.cache.clone(),
            armed: self.armed.clone(),
            evictions: self.evictions.clone(),
        })
    }

    fn io_parallelism(&self) -> usize {
        self.inner.io_parallelism()
    }

    async fn new_index_file(
        &self,
        name: &str,
        schema: Arc<Schema>,
    ) -> Result<Box<dyn IndexWriter>> {
        self.inner.new_index_file(name, schema).await
    }

    async fn open_index_file(&self, name: &str) -> Result<Arc<dyn IndexReader>> {
        let reader = self.inner.open_index_file(name).await?;
        if name == self.target {
            Ok(Arc::new(EvictOnLengthsReadReader {
                inner: reader,
                cache: self.cache.clone(),
                armed: self.armed.clone(),
                evictions: self.evictions.clone(),
            }))
        } else {
            Ok(reader)
        }
    }

    fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.with_io_buffer_size(bytes),
            target: self.target.clone(),
            cache: self.cache.clone(),
            armed: self.armed.clone(),
            evictions: self.evictions.clone(),
        })
    }

    fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.with_io_priority(io_priority),
            target: self.target.clone(),
            cache: self.cache.clone(),
            armed: self.armed.clone(),
            evictions: self.evictions.clone(),
        })
    }

    async fn copy_index_file(&self, name: &str, dest_store: &dyn IndexStore) -> Result<IndexFile> {
        self.inner.copy_index_file(name, dest_store).await
    }

    async fn copy_index_file_to(
        &self,
        name: &str,
        new_name: &str,
        dest_store: &dyn IndexStore,
    ) -> Result<IndexFile> {
        self.inner
            .copy_index_file_to(name, new_name, dest_store)
            .await
    }

    async fn rename_index_file(&self, name: &str, new_name: &str) -> Result<IndexFile> {
        self.inner.rename_index_file(name, new_name).await
    }

    async fn delete_index_file(&self, name: &str) -> Result<()> {
        self.inner.delete_index_file(name).await
    }

    async fn list_files_with_sizes(&self) -> Result<Vec<IndexFile>> {
        self.inner.list_files_with_sizes().await
    }
}

#[tokio::test]
async fn compact_row_addresses_variants_overflow_and_zero_reread_fallback() {
    // 1. Empty
    let empty =
        CompactRowAddresses::from_array_compact(Arc::new(UInt64Array::from(Vec::<u64>::new())));
    assert!(matches!(empty, CompactRowAddresses::Empty));
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.backing_bytes(), 0);

    // 2. SingleRun (0 B heap)
    let n = 8_192usize;
    let single_vals: Vec<u64> = (0..n as u64).map(|i| (3u64 << 32) | i).collect();
    let single =
        CompactRowAddresses::from_array_compact(Arc::new(UInt64Array::from(single_vals.clone())));
    assert!(matches!(single, CompactRowAddresses::SingleRun { .. }));
    assert_eq!(single.backing_bytes(), 0);
    for (i, &expected) in single_vals.iter().enumerate() {
        assert_eq!(single.value(i), expected);
    }
    assert_eq!(
        single.slice_u64_window(100, 32).values(),
        &single_vals[100..132]
    );

    // 3. ContiguousRuns (K = 6 parallel-built runs, <= 96 B heap)
    let mut run_vals = Vec::with_capacity(n);
    for run in 0..6u64 {
        let chunk = if run < 5 { n / 6 } else { n - 5 * (n / 6) };
        for i in 0..chunk as u64 {
            run_vals.push(((10 - run) << 32) | (i + 50));
        }
    }
    let runs =
        CompactRowAddresses::from_array_compact(Arc::new(UInt64Array::from(run_vals.clone())));
    assert!(matches!(runs, CompactRowAddresses::ContiguousRuns { .. }));
    assert_eq!(
        runs.backing_bytes(),
        6 * std::mem::size_of::<ContiguousRun>()
    );
    for (i, &expected) in run_vals.iter().enumerate() {
        assert_eq!(runs.value(i), expected);
    }
    assert_eq!(
        runs.slice_u64_window(1300, 200).values(),
        &run_vals[1300..1500]
    );

    // 4. FragmentOffsets (non-unit stride within 2 fragments -> ~4 B/doc)
    let frag_vals: Vec<u64> = (0..n as u64)
        .map(|i| {
            let frag = if i < (n / 2) as u64 { 1u64 } else { 7u64 };
            (frag << 32) | (i * 3)
        })
        .collect();
    let frags =
        CompactRowAddresses::from_array_compact(Arc::new(UInt64Array::from(frag_vals.clone())));
    assert!(matches!(frags, CompactRowAddresses::FragmentOffsets { .. }));
    assert_eq!(
        frags.backing_bytes(),
        2 * std::mem::size_of::<FragmentSpan>() + n * std::mem::size_of::<u32>()
    );
    for (i, &expected) in frag_vals.iter().enumerate() {
        assert_eq!(frags.value(i), expected);
    }

    // 5. >MAX_COMPACT_RUNS fragment spans: both builder in-memory fallback and
    //    from_array_compact zero-copy fallback produce exact Raw values.
    let many_n = 10_000usize;
    let many_vals: Vec<u64> = (0..many_n as u64)
        .map(|i| ((i % 5_000) << 32) | (i * 2))
        .collect();
    let arr = Arc::new(UInt64Array::from(many_vals.clone()));
    let from_arr = CompactRowAddresses::from_array_compact(arr.clone());
    match &from_arr {
        CompactRowAddresses::Raw(inner) => assert!(Arc::ptr_eq(inner, &arr)),
        other => panic!("expected zero-copy Raw fallback, got {other:?}"),
    }
    let mut builder = CompactRowAddressesBuilder::new(many_n);
    builder.push_slice(&many_vals);
    let from_builder = builder.finish();
    assert!(matches!(from_builder, CompactRowAddresses::Raw(_)));
    assert_eq!(
        from_builder.backing_bytes(),
        many_n * std::mem::size_of::<u64>()
    );
    for (i, &expected) in many_vals.iter().enumerate() {
        assert_eq!(from_builder.value(i), expected);
    }

    // 6. u32::MAX row-offset boundary & u64::MAX overflow guard
    let mut boundary_vals = vec![
        (1u64 << 32) | u64::from(u32::MAX - 1),
        (1u64 << 32) | u64::from(u32::MAX),
        2u64 << 32,
        u64::MAX - 1,
        u64::MAX,
        0,
    ];
    boundary_vals.extend(1..COMPACT_MIN_DOCS as u64);
    let mut b = CompactRowAddressesBuilder::new(boundary_vals.len());
    b.push_slice(&boundary_vals);
    let boundary = b.finish();
    for (i, &expected) in boundary_vals.iter().enumerate() {
        assert_eq!(boundary.value(i), expected, "mismatch at {i}");
    }

    // 7. can_copy_unchanged works through compact shared_addresses windows
    let (_dir, store, cache) = test_store();
    let path = "compact_copy.lance";
    write_documents(
        store.as_ref(),
        path,
        UInt64Array::from(single_vals),
        UInt32Array::from(vec![5u32; n]),
        Some(&(5 * n as u64).to_string()),
    )
    .await;
    let docs = open_documents(store, path, cache.as_ref(), None)
        .await
        .unwrap();
    docs.prewarm().await.unwrap();
    let upgraded = docs.address_buffer_handle().upgrade().unwrap();
    assert!(matches!(
        upgraded.as_ref(),
        CompactRowAddresses::SingleRun { .. }
    ));
    assert!(
        docs.can_copy_unchanged(Some(&OldIndexDataFilter::Fragments {
            to_keep: RoaringBitmap::from_iter([3]),
            to_remove: RoaringBitmap::from_iter([99]),
        }))
        .await
        .unwrap()
    );
    assert!(
        !docs
            .can_copy_unchanged(Some(&OldIndexDataFilter::Fragments {
                to_keep: RoaringBitmap::from_iter([99]),
                to_remove: RoaringBitmap::from_iter([3]),
            }))
            .await
            .unwrap()
    );
}

#[test]
fn doc_lengths_exact_parity_and_compact_ceilings_v3_and_v2() {
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};

    let n = 4_096usize;
    // Gate 1 R2 boundary lengths: 2303 has first residual == 255, 4096 has residual == 0.
    let boundary_lengths = [
        0u32,
        1,
        7,
        8,
        2_302,
        2_303,
        3_839,
        3_840,
        4_095,
        4_096,
        65_535,
        65_536,
        1_048_575,
        1_048_576,
        u32::MAX,
    ];
    assert_eq!(
        2_303 - dequantize_doc_length(quantize_doc_length(2_303)),
        255
    );
    assert_eq!(4_096 - dequantize_doc_length(quantize_doc_length(4_096)), 0);

    // 1. V3 ExactFromNorms (all <= 7 or exact bucket floor 4096 -> 1.0 B/doc)
    let exact_vals: Vec<u32> = (0..n)
        .map(|i| if i % 10 == 0 { 4_096 } else { (i % 8) as u32 })
        .collect();
    let exact_sum: u64 = exact_vals.iter().map(|&v| u64::from(v)).sum();
    let v3_exact =
        DocLengths::try_new_compact(&exact_vals, n, Some(exact_sum), true, "v3_exact").unwrap();
    assert!(matches!(v3_exact.values, ExactDocLengths::ExactFromNorms));
    assert!(v3_exact.scoring_ready());
    assert_eq!(
        v3_exact.deep_size_of() - std::mem::size_of::<DocLengths>(),
        n
    );
    for (i, &expected) in exact_vals.iter().enumerate() {
        assert_eq!(v3_exact.exact(DocId::new(i as u32)), expected);
        assert_eq!(
            v3_exact.scoring(DocId::new(i as u32)),
            dequantize_doc_length(quantize_doc_length(expected))
        );
    }

    // 2. V3 NormResidualU8 with boundary exceptions (2303, 4095, u32::MAX)
    let mut res8_vals: Vec<u32> = (0..n).map(|i| (i % 500) as u32).collect();
    for (i, &b) in boundary_lengths.iter().enumerate() {
        res8_vals[i] = b;
    }
    let res8_sum: u64 = res8_vals.iter().map(|&v| u64::from(v)).sum();
    let v3_res8 = Arc::new(
        DocLengths::try_new_compact(&res8_vals, n, Some(res8_sum), true, "v3_res8").unwrap(),
    );
    assert!(matches!(
        v3_res8.values,
        ExactDocLengths::NormResidualU8 { .. }
    ));
    assert!(v3_res8.scoring_ready());
    assert!(v3_res8.deep_size_of() < 3 * n);
    for (i, &expected) in res8_vals.iter().enumerate() {
        assert_eq!(
            v3_res8.exact(DocId::new(i as u32)),
            expected,
            "v3_res8 mismatch at doc {i}"
        );
        assert_eq!(
            v3_res8.scoring_norms().unwrap()[i],
            quantize_doc_length(expected)
        );
    }
    // pin_for_search registers compact backing bytes (< 5N)
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let mem = FtsSearchMemory::for_pool(&pool).unwrap();
    let pinned = v3_res8.pin_for_search(Some(&mem)).unwrap();
    assert!(pool.reserved() > 0 && pool.reserved() < 3 * n);
    drop(pinned);
    assert_eq!(pool.reserved(), 0);

    // 3. V3 NormResidualU16 (many residual >= 255 docs, all <= 1_048_575)
    let res16_vals: Vec<u32> = (0..n).map(|i| 10_000 + (i as u32 * 37) % 500_000).collect();
    let res16_sum: u64 = res16_vals.iter().map(|&v| u64::from(v)).sum();
    let v3_res16 =
        DocLengths::try_new_compact(&res16_vals, n, Some(res16_sum), true, "v3_res16").unwrap();
    assert!(matches!(
        v3_res16.values,
        ExactDocLengths::NormResidualU16(_)
    ));
    assert_eq!(
        v3_res16.deep_size_of() - std::mem::size_of::<DocLengths>(),
        3 * n
    );
    for (i, &expected) in res16_vals.iter().enumerate() {
        assert_eq!(v3_res16.exact(DocId::new(i as u32)), expected);
    }

    // 4. V3 U32 fallback (many docs with residual > u16::MAX)
    let res32_vals: Vec<u32> = (0..n).map(|i| 2_000_000 + (i as u32 * 13)).collect();
    let res32_sum: u64 = res32_vals.iter().map(|&v| u64::from(v)).sum();
    let v3_res32 =
        DocLengths::try_new_compact(&res32_vals, n, Some(res32_sum), true, "v3_res32").unwrap();
    assert!(matches!(v3_res32.values, ExactDocLengths::U32(_)));
    for (i, &expected) in res32_vals.iter().enumerate() {
        assert_eq!(v3_res32.exact(DocId::new(i as u32)), expected);
    }

    // 5. V2 U8, U16, U32
    let v2_u8_vals: Vec<u32> = (0..n).map(|i| (i % 256) as u32).collect();
    let v2_u8 = DocLengths::try_new_compact(&v2_u8_vals, n, None, false, "v2_u8").unwrap();
    assert!(matches!(v2_u8.values, ExactDocLengths::U8(_)));
    assert_eq!(v2_u8.deep_size_of() - std::mem::size_of::<DocLengths>(), n);
    assert_eq!(v2_u8.exact(DocId::new(255)), 255);

    let v2_u16_vals: Vec<u32> = (0..n).map(|i| (i * 15) as u32).collect();
    let v2_u16 = DocLengths::try_new_compact(&v2_u16_vals, n, None, false, "v2_u16").unwrap();
    assert!(matches!(v2_u16.values, ExactDocLengths::U16(_)));
    assert_eq!(
        v2_u16.deep_size_of() - std::mem::size_of::<DocLengths>(),
        2 * n
    );
    assert_eq!(v2_u16.exact(DocId::new(4000)), 60_000);

    let mut v2_u32_vals = v2_u16_vals;
    v2_u32_vals[10] = 100_000;
    let v2_u32 = DocLengths::try_new_compact(&v2_u32_vals, n, None, false, "v2_u32").unwrap();
    assert!(matches!(v2_u32.values, ExactDocLengths::U32(_)));
    assert_eq!(v2_u32.exact(DocId::new(10)), 100_000);
}

#[test]
fn address_doc_id_lookup_all_five_variants_parity() {
    let make_proj = |addrs: Vec<u64>, live: Option<RoaringBitmap>| {
        let proj = Arc::new(VersionAddressProjection {
            addresses: test_owned_addresses(addrs),
            live_docs: live.map(Arc::new),
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
            monotonic_runs: std::sync::OnceLock::new(),
            ordered_validation: Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
            materialized_candidate_cost: AtomicUsize::new(0),
            ordered_validation_visited_docs: AtomicUsize::new(0),
        });
        proj.resident(None).unwrap()
    };

    let verify_against_oracle =
        |proj: &ResidentAddressProjection, lookup: &AddressDocIdLookup, lens: &Arc<DocLengths>| {
            let mut oracle: HashMap<u64, Vec<u32>> = HashMap::new();
            for doc_id in 0..proj.len() as u32 {
                if let Some(addr) = proj.address(DocId::new(doc_id)) {
                    oracle.entry(addr).or_default().push(doc_id);
                }
            }
            let keyed = AddressKeyedDocuments(AddressKeyedSource::Modern {
                projection: proj.clone(),
                doc_ids_by_address: Arc::new(AddressDocIdLookup::build(proj)),
                lengths: lens.clone(),
                strictly_ascending: false,
            });
            let expected_bounds = if oracle.is_empty() {
                (1, 0)
            } else {
                (*oracle.keys().min().unwrap(), *oracle.keys().max().unwrap())
            };
            assert_eq!(lookup.address_bounds(proj), expected_bounds);
            assert_eq!(keyed.address_bounds(), Some(expected_bounds));
            assert_eq!(lookup.num_distinct_rows(proj), oracle.len());
            assert_eq!(keyed.num_distinct_rows(), oracle.len());

            for (&addr, expected_docs) in &oracle {
                let got_docs: Vec<u32> = lookup.doc_ids_at(proj, addr).collect();
                assert_eq!(&got_docs, expected_docs);
                let expected_len: u64 = expected_docs
                    .iter()
                    .map(|&d| u64::from(lens.exact(DocId::new(d))))
                    .sum();
                assert_eq!(keyed.doc_length_at(addr), expected_len);
            }
            // Non-existent address
            assert_eq!(keyed.doc_length_at(999_999_999), 0);
            assert_eq!(lookup.doc_ids_at(proj, 999_999_999).count(), 0);

            // Range query via matching_doc_ids
            let sample_addrs: Vec<u64> = oracle.keys().copied().step_by(7).collect();
            let tree: RowAddrTreeMap = sample_addrs.iter().copied().collect();
            let expected_bitmap: RoaringBitmap = sample_addrs
                .iter()
                .flat_map(|a| oracle[a].iter().copied())
                .collect();
            assert_eq!(lookup.matching_doc_ids(proj, &tree), expected_bitmap);

            // Duplicate detection via matching_sorted_addresses
            for (&addr, expected_docs) in &oracle {
                if expected_docs.len() > 1 {
                    let err = lookup.matching_sorted_addresses(proj, &[addr]).unwrap_err();
                    assert_eq!(
                        err,
                        RowAddressProjectionOrderError::Duplicate {
                            first_doc_id: DocId::new(expected_docs[0]),
                            duplicate_doc_id: DocId::new(expected_docs[1]),
                            address: RowAddress::new_from_u64(addr),
                        }
                    );
                } else {
                    let got = lookup.matching_sorted_addresses(proj, &[addr]).unwrap();
                    assert_eq!(got, RoaringBitmap::from_iter(expected_docs.iter().copied()));
                }
            }
        };

    let n = 512usize;
    let lens = Arc::new(
        DocLengths::try_new(
            ScalarBuffer::from((0..n as u32).map(|i| (i % 50) + 1).collect::<Vec<_>>()),
            n,
            None,
            false,
            "lookup_test",
        )
        .unwrap(),
    );

    // 1. Identity (dense non-decreasing with duplicate list elements)
    let mut id_addrs: Vec<u64> = (0..n as u64).map(|i| (1u64 << 32) | (i * 2)).collect();
    id_addrs[10] = id_addrs[9];
    let proj = make_proj(id_addrs, None);
    let lookup = AddressDocIdLookup::build(&proj);
    assert!(matches!(lookup, AddressDocIdLookup::Identity));
    assert_eq!(
        lookup.deep_size_of() - std::mem::size_of::<AddressDocIdLookup>(),
        0
    );
    verify_against_oracle(&proj, &lookup, &lens);

    // 2. MonotonicLive (sparse live_docs, both monotonic and non-monotonic dead-slot fills) & all-dead
    let live: RoaringBitmap = (0..n as u32).filter(|i| i % 5 != 0).collect();
    let proj = make_proj(
        (0..n as u64).map(|i| (2u64 << 32) | (i * 3)).collect(),
        Some(live),
    );
    let lookup = AddressDocIdLookup::build(&proj);
    assert!(matches!(
        lookup,
        AddressDocIdLookup::MonotonicLive(Some(run)) if run.all_slots_monotonic && !run.all_live
    ));
    assert_eq!(
        lookup.deep_size_of() - std::mem::size_of::<AddressDocIdLookup>(),
        0
    );
    verify_against_oracle(&proj, &lookup, &lens);

    // Non-monotonic dead slots (simulating dense FRI compaction with 2+ consecutive dead slots):
    // live slots stay ascending while dead slots have higher fill addresses.
    let mut non_mono_dead: Vec<u64> = (0..n as u64).map(|i| (2u64 << 32) | (i * 3)).collect();
    let live_dense_gap: RoaringBitmap = (0..n as u32)
        .filter(|i| !(i % 20 == 5 || i % 20 == 6))
        .collect();
    for (i, slot) in non_mono_dead.iter_mut().enumerate() {
        if !live_dense_gap.contains(i as u32) {
            *slot = (2u64 << 32) | ((i as u64) * 3 + 10_000);
        }
    }
    // Include a live duplicate across a dead gap to exercise duplicate scanning in Branch B.
    non_mono_dead[14] = non_mono_dead[12];
    let mut live_with_dup = live_dense_gap;
    live_with_dup.remove(13);
    let proj_non_mono = make_proj(non_mono_dead, Some(live_with_dup));
    let lookup_non_mono = AddressDocIdLookup::build(&proj_non_mono);
    assert!(matches!(
        lookup_non_mono,
        AddressDocIdLookup::MonotonicLive(Some(run)) if !run.all_slots_monotonic && !run.all_live
    ));
    verify_against_oracle(&proj_non_mono, &lookup_non_mono, &lens);

    let all_dead = make_proj(vec![10; n], Some(RoaringBitmap::new()));
    let dead_lookup = AddressDocIdLookup::build(&all_dead);
    assert!(matches!(
        dead_lookup,
        AddressDocIdLookup::MonotonicLive(None)
    ));
    verify_against_oracle(&all_dead, &dead_lookup, &lens);

    // 3. DisjointRuns (4 out-of-order disjoint runs)
    let mut disj = Vec::with_capacity(n);
    for &frag in &[4u64, 3, 2, 1] {
        for i in 0..(n / 4) as u64 {
            disj.push((frag << 32) | i);
        }
    }
    let proj = make_proj(disj, None);
    let lookup = AddressDocIdLookup::build(&proj);
    assert!(matches!(lookup, AddressDocIdLookup::DisjointRuns(ref r) if r.len() == 4));
    verify_against_oracle(&proj, &lookup, &lens);

    // 4. OverlappingRuns (K = 6 parallel-built interleaved runs with cross-run duplicate!)
    let mut ov = Vec::with_capacity(n);
    for run in 0..6u64 {
        let chunk = if run < 5 { n / 6 } else { n - 5 * (n / 6) };
        for i in 0..chunk as u64 {
            let offset = if i == 5 && (run == 1 || run == 4) {
                50 // monotonic cross-run duplicate (40+run < 50 < 60+run)
            } else {
                i * 10 + run
            };
            ov.push((1u64 << 32) | offset);
        }
    }
    let live_ov: RoaringBitmap = (0..n as u32).filter(|i| i % 11 != 0).collect();
    let proj = make_proj(ov, Some(live_ov));
    let lookup = AddressDocIdLookup::build(&proj);
    assert!(matches!(lookup, AddressDocIdLookup::OverlappingRuns(ref r) if r.len() == 6));
    assert!(
        lookup.deep_size_of() - std::mem::size_of::<AddressDocIdLookup>()
            <= MAX_OVERLAPPING_LOOKUP_RUNS * std::mem::size_of::<AddressLookupRun>()
    );
    verify_against_oracle(&proj, &lookup, &lens);

    // 5. Sorted fallback (descending -> >16 runs)
    let desc: Vec<u64> = (0..n as u64).rev().collect();
    let proj = make_proj(desc, None);
    let lookup = AddressDocIdLookup::build(&proj);
    assert!(matches!(lookup, AddressDocIdLookup::Sorted(_)));
    verify_against_oracle(&proj, &lookup, &lens);
}

#[tokio::test]
async fn fri_prewarm_recovery_and_demand_never_insert_doc_row_ids_and_preserve_unremapped() {
    let (_dir, store, cache) = eviction_test_store();
    let store: Arc<dyn IndexStore> = store;
    let path = "fri_docs.lance";
    let n = 4_096usize;
    let raw_addrs: Vec<u64> = (0..n as u64).map(|i| (1u64 << 32) | i).collect();
    let raw_lens: Vec<u32> = (0..n as u32).map(|i| (i % 300) + 1).collect();
    let total_tokens: u64 = raw_lens.iter().map(|&v| u64::from(v)).sum();
    write_documents(
        store.as_ref(),
        path,
        UInt64Array::from(raw_addrs),
        UInt32Array::from(raw_lens),
        Some(&total_tokens.to_string()),
    )
    .await;

    // 5% deleted uncompacted FRI (slot 0 live -> SingleRun 0 B; slot 0 dead -> 2-run ContiguousRuns 32 B)
    let deleted_mapping: HashMap<u64, Option<u64>> = (0..n as u64)
        .filter(|i| i % 20 == 1)
        .map(|i| ((1u64 << 32) | i, None))
        .collect();
    let remapper = Arc::new(TestRemapper {
        mapping: deleted_mapping,
    });
    let make_phys = |remapping: Option<DocumentRemapping>, store_arg: Arc<dyn IndexStore>| {
        PartitionDocuments::from_physical(
            store_arg,
            path.to_owned(),
            0,
            WeakLanceCache::from(cache.as_ref()),
            Uuid::new_v4(),
            n,
            0,
            Some(total_tokens),
            true,
            ROW_ID,
            remapping,
            None,
        )
    };

    // (a) Sync remapped prewarm: Owned SingleRun (0 B), MonotonicLive (0 B), DocRowIdsKey absent!
    let docs_sync = make_phys(
        Some(DocumentRemapping::Sync(remapper.clone())),
        store.clone(),
    );
    docs_sync.prewarm().await.unwrap();
    assert!(docs_sync.query_ready());
    assert!(
        cache
            .get_resident_with_key(&DocRowIdsKey { partition_id: 0 })
            .await
            .is_none(),
        "remapped prewarm must never insert DocRowIdsKey"
    );
    let proj = docs_sync.current_projection().unwrap();
    match &proj.addresses {
        AddressValues::Owned(addrs) => {
            assert!(matches!(
                addrs.as_ref(),
                CompactRowAddresses::SingleRun { .. }
            ));
            assert_eq!(addrs.backing_bytes(), 0);
            // Verify exact DeepSizeOf without double-counting CompactRowAddresses header.
            assert_eq!(
                proj.addresses.deep_size_of(),
                std::mem::size_of::<AddressValues>() + std::mem::size_of::<CompactRowAddresses>()
            );
        }
        other => panic!("expected Owned SingleRun, got {other:?}"),
    }
    // Drop strong handle BEFORE clearing cache so partial-residency recovery
    // below genuinely evicts and reconstructs the projection.
    drop(proj);

    // Also check slot-0-dead FRI stays tiny (ContiguousRuns <= 32 B) and omits DocRowIdsKey.
    let dead_zero_remapper = Arc::new(TestRemapper {
        mapping: HashMap::from([(1u64 << 32, None), ((1u64 << 32) | 20, None)]),
    });
    let docs_dead0 = make_phys(
        Some(DocumentRemapping::Sync(dead_zero_remapper)),
        store.clone(),
    );
    docs_dead0.prewarm().await.unwrap();
    match &docs_dead0.current_projection().unwrap().addresses {
        AddressValues::Owned(addrs) => {
            assert!(addrs.backing_bytes() <= 2 * std::mem::size_of::<ContiguousRun>());
        }
        other => panic!("expected Owned compact projection, got {other:?}"),
    }
    assert!(
        cache
            .get_resident_with_key(&DocRowIdsKey { partition_id: 0 })
            .await
            .is_none()
    );

    // (b) Partial-residency recovery: lengths resident, projection genuinely evicted
    //     -> prewarm reconstructs projection without inserting DocRowIdsKey!
    let saved_lengths = cache
        .get_resident_with_key(&DocLengthsKey { partition_id: 0 })
        .await
        .unwrap();
    cache.clear().await;
    assert!(
        docs_sync.current_projection().is_none(),
        "projection must be genuinely evicted before testing recovery"
    );
    cache
        .insert_with_key(&DocLengthsKey { partition_id: 0 }, saved_lengths)
        .await;
    docs_sync.prewarm().await.unwrap();
    assert!(docs_sync.query_ready());
    assert!(
        cache
            .get_resident_with_key(&DocRowIdsKey { partition_id: 0 })
            .await
            .is_none(),
        "partial-residency recovery must never insert DocRowIdsKey"
    );

    // (c) Batch remapped demand load: never inserts DocRowIdsKey!
    cache.clear().await;
    let docs_batch = make_phys(
        Some(DocumentRemapping::Batch(remapper.clone())),
        store.clone(),
    );
    let resident = docs_batch.address_projection().await.unwrap();
    assert_eq!(resident.address(DocId::new(0)), Some(1u64 << 32));
    assert_eq!(resident.address(DocId::new(1)), None);
    assert_eq!(resident.address(DocId::new(2)), Some((1u64 << 32) | 2));
    assert!(
        cache
            .get_resident_with_key(&DocRowIdsKey { partition_id: 0 })
            .await
            .is_none(),
        "demand remapping must never insert DocRowIdsKey"
    );

    // (d) Pre-existing DocRowIdsKey belonging to an unremapped mapping is reused with 0 I/O
    //     and preserved in cache (both physical-cache and direct-loader `use_physical_cache=false`).
    cache.clear().await;
    let verified_unremapped = make_phys(None, store.clone());
    verified_unremapped.prewarm().await.unwrap();
    let cached_verified = cache
        .get_resident_with_key(&DocRowIdsKey { partition_id: 0 })
        .await
        .unwrap();
    // Verify CachedDocRowIds exact Moka DeepSizeOf without double-counting CompactRowAddresses header.
    assert_eq!(
        cached_verified.as_ref().deep_size_of(),
        std::mem::size_of::<CachedDocRowIds>()
            + std::mem::size_of::<CompactRowAddresses>()
            + cached_verified.row_ids.backing_bytes()
            + cached_verified.metadata_heap_bytes()
    );
    assert_eq!(
        AddressValues::Shared { len: n }.deep_size_of(),
        std::mem::size_of::<AddressValues>()
    );

    cache.clear().await;
    let (counting, counts) = counted_store(store.clone(), path);
    let unremapped = make_phys(None, counting.clone());
    unremapped.prewarm().await.unwrap();
    let before_addr_rows = counts.address_rows.load(Ordering::Relaxed);
    let remapped_reuse = make_phys(
        Some(DocumentRemapping::Sync(remapper.clone())),
        counting.clone(),
    );
    remapped_reuse.prewarm().await.unwrap();
    assert_eq!(
        counts.address_rows.load(Ordering::Relaxed) - before_addr_rows,
        0,
        "physical-cache remapped prewarm should reuse already-resident DocRowIdsKey with 0 address reads"
    );
    assert!(
        cache
            .get_resident_with_key(&DocRowIdsKey { partition_id: 0 })
            .await
            .is_some(),
        "unremapped mapping's DocRowIdsKey must be preserved"
    );

    // (e) Direct-loader (`use_physical_cache=false`, as in `InvertedIndex::load`) FRI prewarm
    //     also reuses resident `DocRowIdsKey` with 0 address reads while reading lengths only.
    let before_direct_addr_rows = counts.address_rows.load(Ordering::Relaxed);
    let before_direct_len_rows = counts.length_rows.load(Ordering::Relaxed);
    let direct_remapped = open_documents(counting, path, cache.as_ref(), Some(remapper.clone()))
        .await
        .unwrap();
    direct_remapped.prewarm().await.unwrap();
    assert!(direct_remapped.query_ready());
    assert_eq!(
        counts.address_rows.load(Ordering::Relaxed) - before_direct_addr_rows,
        0,
        "direct-loader remapped prewarm must reuse resident DocRowIdsKey with 0 address reads"
    );
    assert_eq!(
        counts.length_rows.load(Ordering::Relaxed) - before_direct_len_rows,
        n,
        "direct-loader remapped prewarm should read only NUM_TOKEN_COL"
    );
    let direct_proj = direct_remapped.address_projection().await.unwrap();
    assert_eq!(direct_proj.address(DocId::new(0)), Some(1u64 << 32));
    assert_eq!(direct_proj.address(DocId::new(1)), None);
    assert_eq!(direct_proj.address(DocId::new(2)), Some((1u64 << 32) | 2));
    assert!(
        cache
            .get_resident_with_key(&DocRowIdsKey { partition_id: 0 })
            .await
            .is_some(),
        "direct-loader remapped prewarm must preserve resident DocRowIdsKey"
    );
}

#[tokio::test]
async fn remapped_prewarm_consumes_pinned_row_ids_under_eviction_and_no_resident_probe_backend() {
    let (_dir, store, cache) = eviction_test_store();
    let store: Arc<dyn IndexStore> = store;
    let path = "pinned_fri.lance";
    let n = 4_096usize;
    let raw_addrs: Vec<u64> = (0..n as u64).map(|i| (2u64 << 32) | i).collect();
    let raw_lens: Vec<u32> = (0..n as u32).map(|i| (i % 100) + 1).collect();
    let total_tokens: u64 = raw_lens.iter().map(|&v| u64::from(v)).sum();
    write_documents(
        store.as_ref(),
        path,
        UInt64Array::from(raw_addrs),
        UInt32Array::from(raw_lens),
        Some(&total_tokens.to_string()),
    )
    .await;

    let remapper = Arc::new(TestRemapper {
        mapping: HashMap::from([((2u64 << 32) | 1, None)]),
    });

    // (a) Eviction during lengths loading: `prewarm()` pins `DocRowIdsKey` before reading
    //     lengths and passes the pinned `Arc<CompactRowAddresses>` directly into projection
    //     construction, incurring 0 address reads even when cache is cleared mid-lengths-read.
    for is_physical in [false, true] {
        cache.clear().await;
        let (counting, counts) = counted_store(store.clone(), path);
        let armed = Arc::new(AtomicBool::new(false));
        let evictions = Arc::new(AtomicUsize::new(0));
        let evicting_store: Arc<dyn IndexStore> = Arc::new(EvictOnLengthsReadStore {
            inner: counting,
            target: path.to_owned(),
            cache: cache.clone(),
            armed: armed.clone(),
            evictions: evictions.clone(),
        });
        let warmer = open_documents(evicting_store.clone(), path, cache.as_ref(), None)
            .await
            .unwrap();
        warmer.prewarm().await.unwrap();
        assert!(
            cache
                .get_resident_with_key(&DocRowIdsKey { partition_id: 0 })
                .await
                .is_some()
        );

        let before_addr_rows = counts.address_rows.load(Ordering::Relaxed);
        let before_len_rows = counts.length_rows.load(Ordering::Relaxed);
        armed.store(true, Ordering::Release);
        let docs = if is_physical {
            PartitionDocuments::from_physical(
                evicting_store,
                path.to_owned(),
                0,
                WeakLanceCache::from(cache.as_ref()),
                Uuid::new_v4(),
                n,
                0,
                Some(total_tokens),
                true,
                ROW_ID,
                Some(DocumentRemapping::Sync(remapper.clone())),
                None,
            )
        } else {
            open_documents(evicting_store, path, cache.as_ref(), Some(remapper.clone()))
                .await
                .unwrap()
        };
        docs.prewarm().await.unwrap();
        assert_eq!(
            evictions.load(Ordering::Relaxed),
            1,
            "is_physical={is_physical}: cache eviction must trigger during lengths read"
        );
        assert_eq!(
            counts.address_rows.load(Ordering::Relaxed) - before_addr_rows,
            0,
            "is_physical={is_physical}: prewarm must consume pinned row IDs with 0 address reads after mid-lengths eviction"
        );
        assert_eq!(
            counts.length_rows.load(Ordering::Relaxed) - before_len_rows,
            n
        );
        assert!(
            cache
                .get_resident_with_key(&DocRowIdsKey { partition_id: 0 })
                .await
                .is_none(),
            "is_physical={is_physical}: remapped prewarm must not re-insert evicted DocRowIdsKey"
        );
        let proj = docs.address_projection().await.unwrap();
        assert_eq!(proj.address(DocId::new(0)), Some(2u64 << 32));
        assert_eq!(proj.address(DocId::new(1)), None);
        assert_eq!(proj.address(DocId::new(2)), Some((2u64 << 32) | 2));
    }

    // (b) Custom backend without `get_resident` / `peek_resident` support:
    //     `get_resident_with_key` always returns `None`, yet `fetch_active_warm_ram_entry`
    //     and demand `build_remapped_projection` both reuse cached row IDs with 0 address reads.
    let no_res_cache = Arc::new(LanceCache::with_backend(Arc::new(
        NoResidentProbeBackend::default(),
    )));
    let (counting, counts) = counted_store(store.clone(), path);
    let warmer = open_documents(counting.clone(), path, no_res_cache.as_ref(), None)
        .await
        .unwrap();
    warmer.prewarm().await.unwrap();
    assert!(
        no_res_cache
            .get_resident_with_key(&DocRowIdsKey { partition_id: 0 })
            .await
            .is_none(),
        "NoResidentProbeBackend must miss get_resident_with_key"
    );
    assert!(
        no_res_cache
            .get_with_key(&DocRowIdsKey { partition_id: 0 })
            .await
            .is_some(),
        "NoResidentProbeBackend must hold DocRowIdsKey via get_with_key"
    );

    // Prewarm (both direct-loader and physical-cache) -> 0 address reads.
    for is_physical in [false, true] {
        let before_addr_rows = counts.address_rows.load(Ordering::Relaxed);
        let docs = if is_physical {
            PartitionDocuments::from_physical(
                counting.clone(),
                path.to_owned(),
                0,
                WeakLanceCache::from(no_res_cache.as_ref()),
                Uuid::new_v4(),
                n,
                0,
                Some(total_tokens),
                true,
                ROW_ID,
                Some(DocumentRemapping::Sync(remapper.clone())),
                None,
            )
        } else {
            open_documents(
                counting.clone(),
                path,
                no_res_cache.as_ref(),
                Some(remapper.clone()),
            )
            .await
            .unwrap()
        };
        docs.prewarm().await.unwrap();
        assert_eq!(
            counts.address_rows.load(Ordering::Relaxed) - before_addr_rows,
            0,
            "is_physical={is_physical}: prewarm on non-resident-probe backend must incur 0 address reads"
        );
        let proj = docs.address_projection().await.unwrap();
        assert_eq!(proj.address(DocId::new(0)), Some(2u64 << 32));
        assert_eq!(proj.address(DocId::new(1)), None);
        assert_eq!(proj.address(DocId::new(2)), Some((2u64 << 32) | 2));
    }

    // Demand `address_projection()` (`pinned_raw == None`) on non-resident-probe backend -> 0 address reads.
    let before_demand_addr_rows = counts.address_rows.load(Ordering::Relaxed);
    let demand_docs = open_documents(
        counting,
        path,
        no_res_cache.as_ref(),
        Some(remapper.clone()),
    )
    .await
    .unwrap();
    let demand_proj = demand_docs.address_projection().await.unwrap();
    assert_eq!(
        counts.address_rows.load(Ordering::Relaxed) - before_demand_addr_rows,
        0,
        "demand remapping on non-resident-probe backend must reuse cached row IDs with 0 address reads"
    );
    assert_eq!(demand_proj.address(DocId::new(0)), Some(2u64 << 32));
    assert_eq!(demand_proj.address(DocId::new(1)), None);
    assert_eq!(demand_proj.address(DocId::new(2)), Some((2u64 << 32) | 2));
}

#[tokio::test]
async fn same_filename_distinct_directory_and_verified_cross_open_isolation() {
    let dir_a = TempObjDir::default();
    let dir_b = TempObjDir::default();
    let shared_cache = Arc::new(LanceCache::with_capacity(16 * 1024 * 1024));
    // Mirror `InvertedIndex::load`'s direct loader (`with_key_prefix("part-0")`),
    // where two distinct index directories share one cache prefix.
    let part_cache = shared_cache.with_key_prefix("part-0");

    let store_a = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        dir_a.clone(),
        shared_cache.clone(),
    ));
    let store_b = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        dir_b.clone(),
        shared_cache.clone(),
    ));

    let path = "part_0_docs.lance";
    let n = 8_192usize;
    let lens = UInt32Array::from(vec![10u32; n]);
    let total_tokens = (10 * n as u64).to_string();
    let addrs_a: Vec<u64> = (0..n as u64).map(|i| (4u64 << 32) | i).collect();
    let addrs_b: Vec<u64> = (0..n as u64).map(|i| (9u64 << 32) | i).collect();
    write_documents(
        store_a.as_ref(),
        path,
        UInt64Array::from(addrs_a),
        lens.clone(),
        Some(&total_tokens),
    )
    .await;
    write_documents(
        store_b.as_ref(),
        path,
        UInt64Array::from(addrs_b),
        lens,
        Some(&total_tokens),
    )
    .await;

    // 1. Prewarm directory A unremapped into the shared `part-0` cache.
    let docs_a = open_documents(store_a.clone(), path, &part_cache, None)
        .await
        .unwrap();
    docs_a.prewarm().await.unwrap();
    let cached_a = part_cache
        .get_resident_with_key(&DocRowIdsKey { partition_id: 0 })
        .await
        .expect("dir A prewarm populates DocRowIdsKey");
    let store_a_dyn: Arc<dyn IndexStore> = store_a.clone();
    let store_b_dyn: Arc<dyn IndexStore> = store_b.clone();
    assert!(cached_a.matches_source(&store_a_dyn, path, ROW_ID, n, Some(10 * n as u64)));
    assert!(!cached_a.matches_source(&store_b_dyn, path, ROW_ID, n, Some(10 * n as u64)));

    // 2. Same-filename, distinct-directory remapped `prewarm()` on directory B MUST reject
    //    directory A's cached addresses and project directory B's fragment-9 addresses.
    let identity_remapper = Arc::new(TestRemapper {
        mapping: HashMap::new(),
    });
    let docs_b_prewarm = open_documents(
        store_b.clone(),
        path,
        &part_cache,
        Some(identity_remapper.clone()),
    )
    .await
    .unwrap();
    docs_b_prewarm.prewarm().await.unwrap();
    let proj_b_prewarm = docs_b_prewarm.address_projection().await.unwrap();
    assert_eq!(proj_b_prewarm.address(DocId::new(0)), Some(9u64 << 32));
    assert_eq!(
        proj_b_prewarm.address(DocId::new(1)),
        Some((9u64 << 32) | 1)
    );
    assert_eq!(
        proj_b_prewarm.address(DocId::new((n - 1) as u32)),
        Some((9u64 << 32) | (n as u64 - 1))
    );

    // 3. Same-filename, distinct-directory remapped DEMAND `address_projection()` on B
    //    (with dir A's DocRowIdsKey still resident) MUST also project fragment-9 addresses.
    let docs_b_demand = open_documents(
        store_b.clone(),
        path,
        &part_cache,
        Some(identity_remapper.clone()),
    )
    .await
    .unwrap();
    let proj_b_demand = docs_b_demand.address_projection().await.unwrap();
    assert_eq!(proj_b_demand.address(DocId::new(0)), Some(9u64 << 32));
    assert_eq!(
        proj_b_demand.address(DocId::new((n - 1) as u32)),
        Some((9u64 << 32) | (n as u64 - 1))
    );

    // 4. Same-filename, distinct-directory unremapped DEMAND `address_projection()` on B
    //    MUST also return fragment-9 addresses rather than dir A's cached fragment-4 entry.
    let docs_b_unremapped = open_documents(store_b.clone(), path, &part_cache, None)
        .await
        .unwrap();
    let proj_b_unremapped = docs_b_unremapped.address_projection().await.unwrap();
    assert_eq!(proj_b_unremapped.address(DocId::new(0)), Some(9u64 << 32));
    assert_eq!(
        proj_b_unremapped.address(DocId::new((n - 1) as u32)),
        Some((9u64 << 32) | (n as u64 - 1))
    );

    // 5. Verified cross-open reuse: a SECOND independent `LanceIndexStore` pointing to
    //    directory A matches `cached_a` and reuses it on demand with 0 scheduler bytes read.
    let store_a2 = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        dir_a.clone(),
        shared_cache.clone(),
    ));
    let store_a2_dyn: Arc<dyn IndexStore> = store_a2.clone();
    assert!(cached_a.matches_source(&store_a2_dyn, path, ROW_ID, n, Some(10 * n as u64)));
    let docs_a2_demand = open_documents(
        store_a2.clone(),
        path,
        &part_cache,
        Some(identity_remapper.clone()),
    )
    .await
    .unwrap();
    let bytes_before = store_a2.scheduler_stats().bytes_read;
    let proj_a2_demand = docs_a2_demand.address_projection().await.unwrap();
    assert_eq!(
        store_a2.scheduler_stats().bytes_read,
        bytes_before,
        "verified second LanceIndexStore for dir A must reuse cached DocRowIdsKey with 0 address I/O"
    );
    assert_eq!(proj_a2_demand.address(DocId::new(0)), Some(4u64 << 32));
    assert_eq!(
        proj_a2_demand.address(DocId::new((n - 1) as u32)),
        Some((4u64 << 32) | (n as u64 - 1))
    );

    // 6. Unverified custom stores (e.g. two distinct CountingStore wrappers over dir A & dir B)
    //    fail closed across store instances on both prewarm and demand.
    part_cache.clear().await;
    let (custom_a, _) = counted_store(store_a.clone(), path);
    let (custom_b, counts_b) = counted_store(store_b.clone(), path);
    let custom_docs_a = open_documents(custom_a, path, &part_cache, None)
        .await
        .unwrap();
    custom_docs_a.prewarm().await.unwrap();

    let custom_docs_b_prewarm = open_documents(
        custom_b.clone(),
        path,
        &part_cache,
        Some(identity_remapper.clone()),
    )
    .await
    .unwrap();
    custom_docs_b_prewarm.prewarm().await.unwrap();
    assert_eq!(counts_b.address_rows.load(Ordering::Relaxed), n);
    assert_eq!(
        custom_docs_b_prewarm
            .address_projection()
            .await
            .unwrap()
            .address(DocId::new(0)),
        Some(9u64 << 32)
    );

    let custom_docs_b_demand = open_documents(custom_b, path, &part_cache, Some(identity_remapper))
        .await
        .unwrap();
    let proj_custom_b_demand = custom_docs_b_demand.address_projection().await.unwrap();
    assert_eq!(counts_b.address_rows.load(Ordering::Relaxed), 2 * n);
    assert_eq!(
        proj_custom_b_demand.address(DocId::new(0)),
        Some(9u64 << 32)
    );
}

#[tokio::test]
async fn unremapped_prewarm_recovers_after_shared_prefix_overwrite_live_and_expired_pin() {
    let dir_a = TempObjDir::default();
    let dir_b = TempObjDir::default();
    let shared_cache = Arc::new(LanceCache::with_capacity(16 * 1024 * 1024));
    // Mirror `InvertedIndex::load`'s direct loader (`with_key_prefix("part-0")`),
    // where two distinct index directories share one cache prefix.
    let part_cache = shared_cache.with_key_prefix("part-0");

    let store_a = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        dir_a.clone(),
        shared_cache.clone(),
    ));
    let store_b = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        dir_b.clone(),
        shared_cache.clone(),
    ));

    let path = "part_0_docs.lance";
    let n = 8_192usize;
    let lens = UInt32Array::from(vec![10u32; n]);
    let total_tokens = (10 * n as u64).to_string();
    let addrs_a: Vec<u64> = (0..n as u64).map(|i| (4u64 << 32) | i).collect();
    let addrs_b: Vec<u64> = (0..n as u64).map(|i| (9u64 << 32) | i).collect();
    write_documents(
        store_a.as_ref(),
        path,
        UInt64Array::from(addrs_a),
        lens.clone(),
        Some(&total_tokens),
    )
    .await;
    write_documents(
        store_b.as_ref(),
        path,
        UInt64Array::from(addrs_b),
        lens,
        Some(&total_tokens),
    )
    .await;

    let docs_a = open_documents(store_a.clone(), path, &part_cache, None)
        .await
        .unwrap();
    let docs_b = open_documents(store_b.clone(), path, &part_cache, None)
        .await
        .unwrap();

    // --- Case 1: A -> B -> A with a LIVE pin on A ---
    docs_a.prewarm().await.unwrap();
    let status_a = docs_a.prewarm_status_async(false).await;
    assert!(status_a.prewarm_complete);
    assert!(status_a.scoring_ready);
    assert!(status_a.reverse_lookup_ready);
    assert!(status_a.ascending_addresses_ready);
    assert!(status_a.projection_resident);

    // Pin A's addresses before B overwrites the shared `part-0` DocRowIdsKey.
    let live_pin_a = docs_a.address_projection().await.unwrap();
    docs_b.prewarm().await.unwrap();
    assert!(
        !docs_a.prewarm_status_async(false).await.projection_resident,
        "active status on A must reject B's mismatched DocRowIdsKey"
    );

    // Re-prewarming A must treat B's mismatched entry as a miss and republish A's
    // live pinned addresses with 0 I/O.
    let bytes_before_live_recover = store_a.scheduler_stats().bytes_read;
    docs_a.prewarm().await.unwrap();
    assert_eq!(
        store_a.scheduler_stats().bytes_read,
        bytes_before_live_recover,
        "live-pin A recovery should republish pinned addresses without re-reading docs.lance"
    );
    drop(live_pin_a);

    let status_a_after_live = docs_a.prewarm_status_async(false).await;
    assert!(status_a_after_live.prewarm_complete);
    assert!(status_a_after_live.scoring_ready);
    assert!(status_a_after_live.reverse_lookup_ready);
    assert!(status_a_after_live.ascending_addresses_ready);
    assert!(
        status_a_after_live.projection_resident,
        "A must remain actively resident after dropping the pin once recovered"
    );

    let bytes_before_query_live = store_a.scheduler_stats().bytes_read;
    let proj_a_live = docs_a.address_projection().await.unwrap();
    assert_eq!(
        store_a.scheduler_stats().bytes_read,
        bytes_before_query_live,
        "subsequent address resolution on A must perform 0 I/O after live-pin recovery"
    );
    assert_eq!(proj_a_live.address(DocId::new(0)), Some(4u64 << 32));
    assert_eq!(
        proj_a_live.address(DocId::new((n - 1) as u32)),
        Some((4u64 << 32) | (n as u64 - 1))
    );
    drop(proj_a_live);

    // --- Case 2: A -> B -> A with an EXPIRED pin on A ---
    docs_b.prewarm().await.unwrap();
    // Flush moka's pending write-log drops so A's overwritten Arc is released immediately.
    let _ = shared_cache.size_bytes().await;
    assert!(
        docs_a.address_buffer_handle().upgrade().is_none(),
        "B overwriting DocRowIdsKey with no live pin on A must expire A's Weak handle"
    );
    assert!(
        !docs_a.prewarm_status_async(false).await.projection_resident,
        "active status on A must reject B's entry when A's pin has expired"
    );

    let bytes_before_expired_recover = store_a.scheduler_stats().bytes_read;
    docs_a.prewarm().await.unwrap();
    assert!(
        store_a.scheduler_stats().bytes_read > bytes_before_expired_recover,
        "expired-pin A recovery must reload A's addresses from docs.lance"
    );
    let status_a_after_expired = docs_a.prewarm_status_async(false).await;
    assert!(status_a_after_expired.prewarm_complete);
    assert!(status_a_after_expired.scoring_ready);
    assert!(status_a_after_expired.reverse_lookup_ready);
    assert!(status_a_after_expired.ascending_addresses_ready);
    assert!(
        status_a_after_expired.projection_resident,
        "expired-pin A recovery must reload and republish A's addresses into part_cache"
    );
    assert!(docs_a.address_buffer_handle().upgrade().is_some());

    let bytes_before_query_expired = store_a.scheduler_stats().bytes_read;
    let proj_a_expired = docs_a.address_projection().await.unwrap();
    assert_eq!(
        store_a.scheduler_stats().bytes_read,
        bytes_before_query_expired,
        "subsequent address resolution on A must perform 0 I/O after expired-pin recovery"
    );
    assert_eq!(proj_a_expired.address(DocId::new(0)), Some(4u64 << 32));
    assert_eq!(
        proj_a_expired.address(DocId::new((n - 1) as u32)),
        Some((4u64 << 32) | (n as u64 - 1))
    );
    drop(proj_a_expired);

    // --- Case 3: First prewarm on A after demand lengths() while B occupies `part-0` ---
    docs_b.prewarm().await.unwrap();
    let docs_a_lengths_first = open_documents(store_a.clone(), path, &part_cache, None)
        .await
        .unwrap();
    let _ = docs_a_lengths_first.lengths().await.unwrap();
    docs_a_lengths_first.prewarm().await.unwrap();
    let status_a_first = docs_a_lengths_first.prewarm_status_async(false).await;
    assert!(status_a_first.prewarm_complete);
    assert!(status_a_first.scoring_ready);
    assert!(status_a_first.reverse_lookup_ready);
    assert!(status_a_first.ascending_addresses_ready);
    assert!(status_a_first.projection_resident);
    let bytes_before_query_first = store_a.scheduler_stats().bytes_read;
    let proj_a_first = docs_a_lengths_first.address_projection().await.unwrap();
    assert_eq!(
        store_a.scheduler_stats().bytes_read,
        bytes_before_query_first,
        "subsequent address resolution must perform 0 I/O after lengths-first prewarm"
    );
    assert_eq!(proj_a_first.address(DocId::new(0)), Some(4u64 << 32));
    assert_eq!(
        proj_a_first.address(DocId::new((n - 1) as u32)),
        Some((4u64 << 32) | (n as u64 - 1))
    );
}

#[tokio::test]
async fn multi_window_prewarm_falls_back_in_memory_without_rereading() {
    let (_dir, store, _small_cache) = eviction_test_store();
    let cache = Arc::new(LanceCache::with_capacity(64 * 1024 * 1024));
    let store: Arc<dyn IndexStore> = store;
    let path = "multi_window_fallback.lance";
    let n = DOC_READ_WINDOW_ROWS + 256;
    // First window fits in FragmentOffsets (single fragment, non-contiguous offsets);
    // second window triggers >MAX_COMPACT_RUNS fragment switches forcing FragmentOffsets -> Raw
    // in-memory fallback with zero second read!
    let mut addrs = Vec::with_capacity(n);
    for i in 0..DOC_READ_WINDOW_ROWS {
        addrs.push((1u64 << 32) | ((i as u64) * 2));
    }
    let switch_start = DOC_READ_WINDOW_ROWS - 4_000;
    for (k, slot) in addrs.iter_mut().enumerate().skip(switch_start) {
        let frag = if k % 2 == 0 { 2u64 } else { 3u64 };
        *slot = (frag << 32) | (k as u64);
    }
    for i in DOC_READ_WINDOW_ROWS..n {
        let frag = if i % 2 == 0 { 2u64 } else { 3u64 };
        addrs.push((frag << 32) | (i as u64));
    }
    let lens = vec![12u32; n];
    let total_tokens = 12 * n as u64;
    write_documents(
        store.as_ref(),
        path,
        UInt64Array::from(addrs.clone()),
        UInt32Array::from(lens),
        Some(&total_tokens.to_string()),
    )
    .await;

    let (counting, counts) = counted_store(store, path);
    let docs = PartitionDocuments::from_physical(
        counting,
        path.to_owned(),
        0,
        WeakLanceCache::from(cache.as_ref()),
        Uuid::new_v4(),
        n,
        0,
        Some(total_tokens),
        true,
        ROW_ID,
        None,
        None,
    );
    docs.prewarm().await.unwrap();
    assert_eq!(
        counts.range_calls.load(Ordering::Relaxed),
        2,
        "multi-window fallback reader should issue bounded per-window read_range calls"
    );
    assert_eq!(
        counts.address_rows.load(Ordering::Relaxed),
        n,
        "multi-window FragmentOffsets -> Raw fallback must read each row exactly once"
    );
    assert_eq!(counts.length_rows.load(Ordering::Relaxed), n);
    let resident = docs.address_projection().await.unwrap();
    assert!(matches!(
        docs.address_buffer_handle().upgrade().unwrap().as_ref(),
        CompactRowAddresses::Raw(_)
    ));
    for &idx in &[
        0usize,
        1,
        switch_start,
        DOC_READ_WINDOW_ROWS - 1,
        DOC_READ_WINDOW_ROWS,
        n - 1,
    ] {
        assert_eq!(resident.address(DocId::new(idx as u32)), Some(addrs[idx]));
    }
}

#[tokio::test]
async fn warm_compact_shared_vs_owned_and_cold_pooled_reservations() {
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};

    let (_dir, store, cache) = eviction_test_store();
    let store: Arc<dyn IndexStore> = store;
    let n = 8_192usize;

    // 1. Contiguous unremapped partition -> prewarmed SingleRun (0 B warm pin),
    //    cold pooled exact 8N budget succeeds without overrun.
    let single_addrs: Vec<u64> = (0..n as u64).map(|i| (4u64 << 32) | i).collect();
    let lens = UInt32Array::from(vec![10u32; n]);
    write_documents(
        store.as_ref(),
        "single.lance",
        UInt64Array::from(single_addrs),
        lens.clone(),
        Some(&(10 * n as u64).to_string()),
    )
    .await;
    let docs = open_documents(store.clone(), "single.lance", cache.as_ref(), None)
        .await
        .unwrap();
    let exact_8n_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(n * 8));
    {
        let (cold_proj, cold_res) = docs
            .address_projection_for_search(Some(&exact_8n_pool), None)
            .await
            .unwrap();
        assert!(cold_res.is_some());
        assert_eq!(exact_8n_pool.reserved(), n * 8);
        assert!(cold_proj.has_query_reservation());
        let upgraded = docs.address_buffer_handle().upgrade().unwrap();
        assert!(matches!(upgraded.as_ref(), CompactRowAddresses::Raw(_)));
    }
    assert_eq!(exact_8n_pool.reserved(), 0);

    // Clear cache and prewarm unpooled -> compacts to SingleRun (0 B backing_bytes).
    cache.clear().await;
    docs.prewarm().await.unwrap();
    let warm_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024));
    {
        let (warm_proj, warm_res) = docs
            .acquire_resident_address_projection(Some(&warm_pool))
            .unwrap()
            .unwrap();
        assert!(warm_res.is_some());
        assert!(warm_proj.has_query_reservation());
        assert_eq!(warm_pool.reserved(), 0);
    }

    // 2. FragmentOffsets unremapped partition -> warm pin charges exact backing_bytes (< 8N)
    //    and distinct pools charge independently.
    let frag_addrs: Vec<u64> = (0..n as u64).map(|i| (5u64 << 32) | (i * 3)).collect();
    write_documents(
        store.as_ref(),
        "frags.lance",
        UInt64Array::from(frag_addrs),
        lens,
        Some(&(10 * n as u64).to_string()),
    )
    .await;
    let frag_docs = open_documents(store.clone(), "frags.lance", cache.as_ref(), None)
        .await
        .unwrap();
    frag_docs.prewarm().await.unwrap();
    let expected_backing = frag_docs
        .address_buffer_handle()
        .upgrade()
        .unwrap()
        .backing_bytes();
    assert!(expected_backing > 0 && expected_backing < n * 5);
    let pool_a: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(n * 8));
    let pool_b: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(n * 8));
    {
        let (_pa, _ra) = frag_docs
            .acquire_resident_address_projection(Some(&pool_a))
            .unwrap()
            .unwrap();
        let (_pb, _rb) = frag_docs
            .acquire_resident_address_projection(Some(&pool_b))
            .unwrap()
            .unwrap();
        assert_eq!(pool_a.reserved(), expected_backing);
        assert_eq!(pool_b.reserved(), expected_backing);
    }
    assert_eq!(pool_a.reserved(), 0);
    assert_eq!(pool_b.reserved(), 0);

    // 3. Warm Owned remapped projection preserves 0-byte None reservation contract AND
    //    never reuses `frags.lance`'s cached addresses (fragment 5) for `single.lance`
    //    (fragment 4) despite identical partition_id (0), row count (8,192), and total_tokens.
    let remapper = Arc::new(TestRemapper {
        mapping: HashMap::new(),
    });
    let (single_counting, single_counts) = counted_store(store.clone(), "single.lance");
    let owned_docs = open_documents(
        single_counting,
        "single.lance",
        cache.as_ref(),
        Some(remapper.clone()),
    )
    .await
    .unwrap();
    owned_docs.prewarm().await.unwrap();
    assert_eq!(
        single_counts.address_rows.load(Ordering::Relaxed),
        n,
        "single.lance must reject frags.lance's DocRowIdsKey and read its own addresses"
    );
    let (owned_proj, owned_res) = owned_docs
        .acquire_resident_address_projection(Some(&pool_a))
        .unwrap()
        .unwrap();
    assert!(owned_res.is_none());
    assert!(owned_proj.has_query_reservation());
    assert_eq!(pool_a.reserved(), 0);
    assert_eq!(owned_proj.address(DocId::new(0)), Some(4u64 << 32));
    assert_eq!(owned_proj.address(DocId::new(1)), Some((4u64 << 32) | 1));
    assert_eq!(
        owned_proj.address(DocId::new((n - 1) as u32)),
        Some((4u64 << 32) | (n as u64 - 1))
    );

    // 4. Cold pooled batch remapping reusing cached `Raw` and cached `FragmentOffsets`
    //    `DocRowIdsKey` fits within `address_projection_decode_bytes()` with 0 address I/O.
    let raw_arr = Arc::new(UInt64Array::from(
        (0..n as u64)
            .map(|i| (5u64 << 32) | (i * 3))
            .collect::<Vec<_>>(),
    ));
    let compact_frag = CompactRowAddresses::from_array_compact(raw_arr.clone());
    assert!(matches!(
        compact_frag,
        CompactRowAddresses::FragmentOffsets { .. }
    ));
    let compact_chunk_cap = BATCH_REMAP_CHUNK_SIZE.min((n * 3 / 8).max(1));
    assert!(
        compact_frag.backing_bytes() + compact_chunk_cap * std::mem::size_of::<u64>()
            <= n * std::mem::size_of::<u64>(),
        "compact input + batch chunk scratch must fit inside the 8N raw allowance"
    );
    for (label, cached_addrs) in [
        ("raw", CompactRowAddresses::from_raw_array(raw_arr)),
        ("fragment_offsets", compact_frag),
    ] {
        cache.clear().await;
        let (counting, counts) = counted_store(store.clone(), "frags.lance");
        cache
            .insert_with_key(
                &DocRowIdsKey { partition_id: 0 },
                Arc::new(CachedDocRowIds::new(
                    Arc::new(cached_addrs),
                    &counting,
                    "frags.lance",
                    ROW_ID,
                    Some(10 * n as u64),
                )),
            )
            .await;
        let batch_docs = PartitionDocuments::from_physical(
            counting,
            "frags.lance".to_owned(),
            0,
            WeakLanceCache::from(cache.as_ref()),
            Uuid::new_v4(),
            n,
            0,
            Some(10 * n as u64),
            true,
            ROW_ID,
            Some(DocumentRemapping::Batch(remapper.clone())),
            None,
        );
        let exact_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(
            batch_docs.address_projection_decode_bytes(),
        ));
        let (proj, res) = batch_docs
            .address_projection_for_search(Some(&exact_pool), None)
            .await
            .unwrap();
        assert!(
            res.is_none(),
            "{label}: Owned projection releases reservation"
        );
        assert_eq!(exact_pool.reserved(), 0);
        assert_eq!(
            counts.address_rows.load(Ordering::Relaxed),
            0,
            "{label}: cold pooled batch remap should reuse resident DocRowIdsKey with 0 I/O"
        );
        assert_eq!(proj.address(DocId::new(0)), Some(5u64 << 32));
        assert_eq!(proj.address(DocId::new(1)), Some((5u64 << 32) | 3));
    }
}

#[test]
fn out_of_order_contiguous_runs_build_disjoint_lookup_with_unit_stride() {
    // Mimics parallel-built 32-vCPU FTS indices where worker chunks arrive out of
    // order (e.g. chunk 0, chunk 2, chunk 1, ...) so greedy `addr >= prev_addr`
    // merging would falsely create overlapping runs and fall back to `Sorted`.
    let num_chunks = 64u32;
    let chunk_len = 128u32;
    let n = (num_chunks * chunk_len) as usize;
    let mut raw = Vec::with_capacity(n);
    // Deterministic permutation mixing high and low chunks without any overlap.
    let order: Vec<u32> = (0..num_chunks).map(|i| (i * 19 + 7) % num_chunks).collect();
    for &chunk_id in &order {
        let frag = u64::from(chunk_id / 16);
        let base_off = u64::from((chunk_id % 16) * chunk_len);
        for off in 0..chunk_len {
            raw.push((frag << 32) | (base_off + u64::from(off)));
        }
    }

    let compact = CompactRowAddresses::from_array_compact(Arc::new(UInt64Array::from(raw.clone())));
    assert!(
        matches!(compact, CompactRowAddresses::ContiguousRuns { ref runs, .. } if runs.len() == num_chunks as usize),
        "expected 64 ContiguousRuns, got {compact:?}"
    );

    // Dense and sparse (5% tombstoned) projections must both stay DisjointRuns with unit_stride.
    for sparse in [false, true] {
        let live_docs = if sparse {
            let mut bm = RoaringBitmap::new();
            for d in 0..n as u32 {
                if d % 20 != 19 {
                    bm.insert(d);
                }
            }
            Some(Arc::new(bm))
        } else {
            None
        };
        let proj = ResidentAddressProjection {
            projection: Arc::new(VersionAddressProjection {
                addresses: AddressValues::Owned(Arc::new(CompactRowAddresses::from_array_compact(
                    Arc::new(UInt64Array::from(raw.clone())),
                ))),
                live_docs: live_docs.clone(),
                doc_ids_by_address: OnceCell::new(),
                live_address_hull: OnceCell::new(),
                monotonic_runs: std::sync::OnceLock::new(),
                ordered_validation: Arc::new(AtomicU8::new(0)),
                materialized_candidate_cost: AtomicUsize::new(0),
                ordered_validation_visited_docs: AtomicUsize::new(0),
            }),
            addresses: ResidentAddressValues::Owned(Arc::new(
                CompactRowAddresses::from_array_compact(Arc::new(UInt64Array::from(raw.clone()))),
            )),
            reverse_lookup_cache: None,
        };
        let lookup = AddressDocIdLookup::build(&proj);
        match &lookup {
            AddressDocIdLookup::DisjointRuns(runs) => {
                assert_eq!(runs.len(), num_chunks as usize);
                assert!(runs.iter().all(|r| r.unit_stride));
            }
            other => panic!("sparse={sparse}: expected DisjointRuns, got {other:?}"),
        }

        // Exact hull check
        let expected_hull = raw
            .iter()
            .enumerate()
            .filter(|(d, _)| live_docs.as_ref().is_none_or(|bm| bm.contains(*d as u32)))
            .fold(None, |acc: Option<(u64, u64)>, (_, &a)| {
                Some(match acc {
                    Some((lo, hi)) => (lo.min(a), hi.max(a)),
                    None => (a, a),
                })
            });
        assert_eq!(proj.live_address_hull(), expected_hull);

        // Point lookups for every doc + non-existent addresses
        for (doc_id, &addr) in raw.iter().enumerate() {
            let expected: Vec<u32> = if live_docs
                .as_ref()
                .is_none_or(|bm| bm.contains(doc_id as u32))
            {
                vec![doc_id as u32]
            } else {
                vec![]
            };
            let got: Vec<u32> = lookup.doc_ids_at(&proj, addr).collect();
            assert_eq!(got, expected, "sparse={sparse} doc={doc_id} addr={addr:#x}");
        }
        assert_eq!(lookup.doc_ids_at(&proj, 99u64 << 32).count(), 0);
        assert_eq!(
            lookup.num_distinct_rows(&proj),
            proj.live_len(),
            "sparse={sparse} distinct rows"
        );
    }
}

#[test]
fn out_of_order_fragment_offsets_fri_build_disjoint_lookup_and_match_oracle() {
    // Out-of-order parallel chunks remapped with 5% deletions + shifted offsets
    // exceed MAX_COMPACT_RUNS run breaks so they promote to `FragmentOffsets`
    // with 40 fragment spans. Pass 1 gap/fragment splitting must produce
    // `DisjointRuns` (not `Sorted`) and match linear oracle.
    let num_chunks = 40u32;
    let chunk_len = 2_500u32;
    let n = (num_chunks * chunk_len) as usize;
    let order: Vec<u32> = (0..num_chunks).map(|i| (i * 13 + 5) % num_chunks).collect();
    let mut raw = Vec::with_capacity(n);
    for &chunk_id in &order {
        let frag = u64::from(chunk_id / 10);
        let base_off = u64::from((chunk_id % 10) * chunk_len);
        for off in 0..chunk_len {
            raw.push((frag << 32) | (base_off + u64::from(off)));
        }
    }

    let mut builder = RemappedProjectionBuilder::new(n, true);
    for &addr in &raw {
        let frag = addr >> 32;
        let off = addr & 0xFFFF_FFFF;
        let mapped = if off % 20 == 19 {
            None
        } else {
            Some(((frag + 100) << 32) | (off - off / 20))
        };
        builder.push_mapped(mapped);
    }
    let version = Arc::new(builder.finish(Arc::new(AtomicU8::new(0))));
    let owned = match &version.addresses {
        AddressValues::Owned(a) => a.clone(),
        _ => unreachable!(),
    };
    assert!(
        matches!(owned.as_ref(), CompactRowAddresses::FragmentOffsets { .. }),
        "expected FragmentOffsets, got {owned:?}"
    );
    let proj = ResidentAddressProjection {
        projection: version,
        addresses: ResidentAddressValues::Owned(owned),
        reverse_lookup_cache: None,
    };

    let lookup = AddressDocIdLookup::build(&proj);
    assert!(
        matches!(lookup, AddressDocIdLookup::DisjointRuns(ref r) if r.len() == num_chunks as usize),
        "expected 40 DisjointRuns on FRI FragmentOffsets, got {lookup:?}"
    );

    // Verify point lookup + range matching against brute-force oracle
    let mut expected_by_addr: HashMap<u64, Vec<u32>> = HashMap::new();
    for d in 0..n as u32 {
        if let Some(a) = proj.address(DocId::new(d)) {
            expected_by_addr.entry(a).or_default().push(d);
        }
    }
    for (&addr, expected) in &expected_by_addr {
        let got: Vec<u32> = lookup.doc_ids_at(&proj, addr).collect();
        assert_eq!(&got, expected, "FRI point lookup mismatch at {addr:#x}");
    }
    let mut mask = RowAddrTreeMap::new();
    mask.insert_range((101u64 << 32)..=((102u64 << 32) | 500));
    let got_bm = lookup.matching_doc_ids(&proj, &mask);
    let expected_bm: RoaringBitmap = expected_by_addr
        .iter()
        .filter(|&(&a, _)| ((101u64 << 32)..=((102u64 << 32) | 500)).contains(&a))
        .flat_map(|(_, ds)| ds.iter().copied())
        .collect();
    assert_eq!(got_bm, expected_bm);
}

#[test]
fn pass2_overlapping_runs_recovered_when_gap_split_exceeds_overlap_cap() {
    // 4 overlapping monotonic workers (`K = 4 <= 16`), each jumping across 10
    // fragments (`40 > 16` gap-split pieces), must be captured as `OverlappingRuns(4)`
    // by Pass 2 rather than falling back to `Sorted`.
    let n = 8_000usize;
    let mut raw = Vec::with_capacity(n);
    for worker in 0..4u64 {
        for i in 0..(n / 4) as u64 {
            let frag = i / 200; // 10 fragments per worker, overlapping across workers
            let off = (i % 200) * 4 + worker;
            raw.push((frag << 32) | off);
        }
    }
    let compact = CompactRowAddresses::from_array_compact(Arc::new(UInt64Array::from(raw.clone())));
    assert!(matches!(
        compact,
        CompactRowAddresses::FragmentOffsets { .. }
    ));
    let compact = Arc::new(compact);
    let proj = ResidentAddressProjection {
        projection: Arc::new(VersionAddressProjection {
            addresses: AddressValues::Owned(compact.clone()),
            live_docs: None,
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
            monotonic_runs: std::sync::OnceLock::new(),
            ordered_validation: Arc::new(AtomicU8::new(0)),
            materialized_candidate_cost: AtomicUsize::new(0),
            ordered_validation_visited_docs: AtomicUsize::new(0),
        }),
        addresses: ResidentAddressValues::Owned(compact),
        reverse_lookup_cache: None,
    };
    let lookup = AddressDocIdLookup::build(&proj);
    assert!(
        matches!(lookup, AddressDocIdLookup::OverlappingRuns(ref runs) if runs.len() == 4),
        "expected OverlappingRuns(4), got {lookup:?}"
    );
    for (d, &addr) in raw.iter().enumerate() {
        let got: Vec<u32> = lookup.doc_ids_at(&proj, addr).collect();
        assert_eq!(got, vec![d as u32]);
    }
}

#[test]
fn sorted_fallback_on_overlapping_contiguous_runs_and_fragment_offsets_matches_oracle() {
    // Case A: 20 genuinely overlapping ContiguousRuns (duplicate row addresses) -> Sorted via in-place sort.
    let mut raw_dup = Vec::new();
    for run_i in 0..20u64 {
        for off in 0..256u64 {
            raw_dup.push((1u64 << 32) | (run_i * 10 + off));
        }
    }
    // Case B: 60 genuinely overlapping FragmentOffsets runs across 3 fragments
    // (20 overlapping monotonic runs > MAX_OVERLAPPING_LOOKUP_RUNS) -> Sorted via in-place sort.
    let mut raw_frag = Vec::new();
    for run_i in 0..60u64 {
        for off in 0..100u64 {
            let frag = run_i % 3;
            raw_frag.push((frag << 32) | (off * 60 + run_i));
        }
    }

    for (label, raw, expect_contig) in [
        ("overlapping_contiguous", raw_dup, true),
        ("overlapping_fragment_offsets", raw_frag, false),
    ] {
        let compact = Arc::new(CompactRowAddresses::from_array_compact(Arc::new(
            UInt64Array::from(raw.clone()),
        )));
        if expect_contig {
            assert!(matches!(
                compact.as_ref(),
                CompactRowAddresses::ContiguousRuns { .. }
            ));
        } else {
            assert!(matches!(
                compact.as_ref(),
                CompactRowAddresses::FragmentOffsets { .. }
            ));
        }
        let proj = ResidentAddressProjection {
            projection: Arc::new(VersionAddressProjection {
                addresses: AddressValues::Owned(compact.clone()),
                live_docs: None,
                doc_ids_by_address: OnceCell::new(),
                live_address_hull: OnceCell::new(),
                monotonic_runs: std::sync::OnceLock::new(),
                ordered_validation: Arc::new(AtomicU8::new(0)),
                materialized_candidate_cost: AtomicUsize::new(0),
                ordered_validation_visited_docs: AtomicUsize::new(0),
            }),
            addresses: ResidentAddressValues::Owned(compact),
            reverse_lookup_cache: None,
        };
        let lookup = AddressDocIdLookup::build(&proj);
        let mut expected: Vec<u32> = (0..raw.len() as u32).collect();
        expected.sort_unstable_by_key(|&d| (raw[d as usize], d));
        match lookup {
            AddressDocIdLookup::Sorted(ref got) => {
                assert_eq!(
                    got.as_ref(),
                    expected.as_slice(),
                    "{label}: Sorted order mismatch"
                );
            }
            other => panic!("{label}: expected Sorted, got {other:?}"),
        }
    }
}

struct DefaultFallbackGuardReader {
    inner: Arc<dyn IndexReader>,
    max_range_rows: Arc<AtomicUsize>,
    range_calls: Arc<AtomicUsize>,
    forward_batch_size_bytes: bool,
}

#[async_trait]
impl IndexReader for DefaultFallbackGuardReader {
    async fn read_record_batch(&self, n: u64, batch_size: u64) -> Result<RecordBatch> {
        self.inner.read_record_batch(n, batch_size).await
    }

    async fn read_range(
        &self,
        range: Range<usize>,
        projection: Option<&[&str]>,
    ) -> Result<RecordBatch> {
        self.range_calls.fetch_add(1, Ordering::Relaxed);
        self.max_range_rows
            .fetch_max(range.len(), Ordering::Relaxed);
        self.inner.read_range(range, projection).await
    }

    async fn read_range_stream(
        &self,
        _range: Range<usize>,
        _projection: Option<&[&str]>,
        _batch_size: u64,
        _batch_readahead: u32,
    ) -> Result<std::pin::Pin<Box<dyn lance_io::stream::RecordBatchStream>>> {
        panic!(
            "open_bounded_doc_stream must never invoke read_range_stream on unverified/wrapper stores"
        );
    }

    fn with_batch_size_bytes(&self, bytes: u64) -> Option<Arc<dyn IndexReader>> {
        if !self.forward_batch_size_bytes {
            return None;
        }
        let bounded = self.inner.with_batch_size_bytes(bytes)?;
        Some(Arc::new(Self {
            inner: bounded,
            max_range_rows: Arc::clone(&self.max_range_rows),
            range_calls: Arc::clone(&self.range_calls),
            forward_batch_size_bytes: true,
        }))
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
struct GuardStore {
    inner: Arc<dyn IndexStore>,
    max_range_rows: Arc<AtomicUsize>,
    range_calls: Arc<AtomicUsize>,
    forward_batch_size_bytes: bool,
    forward_as_any: bool,
}

impl DeepSizeOf for GuardStore {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.inner.deep_size_of_children(context)
    }
}

#[async_trait]
impl IndexStore for GuardStore {
    fn as_any(&self) -> &dyn std::any::Any {
        if self.forward_as_any {
            self.inner.as_any()
        } else {
            self
        }
    }

    fn clone_arc(&self) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.clone(),
            max_range_rows: Arc::clone(&self.max_range_rows),
            range_calls: Arc::clone(&self.range_calls),
            forward_batch_size_bytes: self.forward_batch_size_bytes,
            forward_as_any: self.forward_as_any,
        })
    }

    fn io_parallelism(&self) -> usize {
        self.inner.io_parallelism()
    }

    async fn new_index_file(
        &self,
        name: &str,
        schema: Arc<Schema>,
    ) -> Result<Box<dyn IndexWriter>> {
        self.inner.new_index_file(name, schema).await
    }

    async fn open_index_file(&self, name: &str) -> Result<Arc<dyn IndexReader>> {
        let inner = self.inner.open_index_file(name).await?;
        Ok(Arc::new(DefaultFallbackGuardReader {
            inner,
            max_range_rows: Arc::clone(&self.max_range_rows),
            range_calls: Arc::clone(&self.range_calls),
            forward_batch_size_bytes: self.forward_batch_size_bytes,
        }))
    }

    fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.with_io_buffer_size(bytes),
            max_range_rows: Arc::clone(&self.max_range_rows),
            range_calls: Arc::clone(&self.range_calls),
            forward_batch_size_bytes: self.forward_batch_size_bytes,
            forward_as_any: self.forward_as_any,
        })
    }

    fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.with_io_priority(io_priority),
            max_range_rows: Arc::clone(&self.max_range_rows),
            range_calls: Arc::clone(&self.range_calls),
            forward_batch_size_bytes: self.forward_batch_size_bytes,
            forward_as_any: self.forward_as_any,
        })
    }

    async fn copy_index_file(&self, name: &str, dest_store: &dyn IndexStore) -> Result<IndexFile> {
        self.inner.copy_index_file(name, dest_store).await
    }

    async fn copy_index_file_to(
        &self,
        name: &str,
        new_name: &str,
        dest_store: &dyn IndexStore,
    ) -> Result<IndexFile> {
        self.inner
            .copy_index_file_to(name, new_name, dest_store)
            .await
    }

    async fn rename_index_file(&self, name: &str, new_name: &str) -> Result<IndexFile> {
        self.inner.rename_index_file(name, new_name).await
    }

    async fn delete_index_file(&self, name: &str) -> Result<()> {
        self.inner.delete_index_file(name).await
    }

    async fn list_files_with_sizes(&self) -> Result<Vec<IndexFile>> {
        self.inner.list_files_with_sizes().await
    }
}

#[tokio::test]
async fn default_index_reader_never_calls_read_range_stream_and_bounds_windows() {
    let (_dir, raw_store, _small_cache) = eviction_test_store();
    let cache = Arc::new(LanceCache::with_capacity(64 * 1024 * 1024));
    let store: Arc<dyn IndexStore> = raw_store;
    let path = "bounded_fallback_guard.lance";
    let n = DOC_READ_WINDOW_ROWS + 128;
    let addrs: Vec<u64> = (0..n as u64).map(|i| (3u64 << 32) | i).collect();
    let lens = vec![9u32; n];
    let total_tokens = 9 * n as u64;
    write_documents(
        store.as_ref(),
        path,
        UInt64Array::from(addrs.clone()),
        UInt32Array::from(lens),
        Some(&total_tokens.to_string()),
    )
    .await;

    // 1. Default/unverified reader, wrapper forwarding `with_batch_size_bytes`,
    //    AND wrapper forwarding BOTH `as_any()` (to `LanceIndexStore`) AND
    //    `with_batch_size_bytes`: every variant must use strictly bounded
    //    `<= DOC_READ_WINDOW_ROWS` `read_range` calls and NEVER invoke
    //    `read_range_stream`.
    for (part_id, forward_batch_size_bytes, forward_as_any) in [
        (0u64, false, false),
        (2u64, true, false),
        (3u64, true, true),
    ] {
        let max_range_rows = Arc::new(AtomicUsize::new(0));
        let range_calls = Arc::new(AtomicUsize::new(0));
        let guard_store: Arc<dyn IndexStore> = Arc::new(GuardStore {
            inner: Arc::clone(&store),
            max_range_rows: Arc::clone(&max_range_rows),
            range_calls: Arc::clone(&range_calls),
            forward_batch_size_bytes,
            forward_as_any,
        });
        assert_eq!(
            guard_store
                .as_any()
                .is::<crate::scalar::lance_format::LanceIndexStore>(),
            forward_as_any
        );
        let wrapper_reader = guard_store.open_index_file(path).await.unwrap();
        assert_eq!(
            wrapper_reader
                .with_batch_size_bytes(8 * 1024 * 1024)
                .is_some(),
            forward_batch_size_bytes
        );
        let docs = PartitionDocuments::from_physical(
            guard_store,
            path.to_owned(),
            part_id,
            WeakLanceCache::from(cache.as_ref()),
            Uuid::new_v4(),
            n,
            0,
            Some(total_tokens),
            true,
            ROW_ID,
            None,
            None,
        );
        docs.prewarm().await.unwrap();
        assert_eq!(range_calls.load(Ordering::Relaxed), 2);
        assert_eq!(max_range_rows.load(Ordering::Relaxed), DOC_READ_WINDOW_ROWS);
        let resident = docs.address_projection().await.unwrap();
        assert_eq!(resident.address(DocId::new(0)), Some(addrs[0]));
        assert_eq!(
            resident.address(DocId::new((n - 1) as u32)),
            Some(addrs[n - 1])
        );
    }

    // 2. Native `LanceIndexStore` end-to-end pipelined windowed prewarm over
    //    `> DOC_READ_WINDOW_ROWS` documents.
    let v2_cache = Arc::new(LanceCache::with_capacity(64 * 1024 * 1024));
    let v2_docs = PartitionDocuments::from_physical(
        store,
        path.to_owned(),
        1,
        WeakLanceCache::from(v2_cache.as_ref()),
        Uuid::new_v4(),
        n,
        0,
        Some(total_tokens),
        true,
        ROW_ID,
        None,
        None,
    );
    v2_docs.prewarm().await.unwrap();
    let v2_res = v2_docs.address_projection().await.unwrap();
    assert_eq!(v2_res.address(DocId::new(0)), Some(addrs[0]));
    assert_eq!(
        v2_res.address(DocId::new((n - 1) as u32)),
        Some(addrs[n - 1])
    );
}

#[test]
fn multi_fragment_partial_filter_matches_oracle_across_all_lookup_variants() {
    use lance_select::{RowAddrMask, RowAddrTreeMap, RowSetOps};

    let build_projection = |addrs: Vec<u64>, live: Option<RoaringBitmap>, compact: bool| {
        let compact_addrs = if compact {
            CompactRowAddresses::from_array_compact(Arc::new(UInt64Array::from(addrs)))
        } else {
            CompactRowAddresses::from_raw_array(Arc::new(UInt64Array::from(addrs)))
        };
        let proj = Arc::new(VersionAddressProjection {
            addresses: AddressValues::Owned(Arc::new(compact_addrs)),
            live_docs: live.map(Arc::new),
            doc_ids_by_address: OnceCell::new(),
            live_address_hull: OnceCell::new(),
            monotonic_runs: std::sync::OnceLock::new(),
            ordered_validation: Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
            materialized_candidate_cost: AtomicUsize::new(0),
            ordered_validation_visited_docs: AtomicUsize::new(0),
        });
        proj.resident(None).unwrap()
    };

    // Construct 5 representative multi-fragment cases covering all 5 lookup variants:
    // 1. Identity over FragmentOffsets (20 fragments, gap every 5th offset -> FragmentOffsets)
    let mut id_addrs = Vec::with_capacity(8_000);
    for f in 0..20u64 {
        for j in 0..400u64 {
            id_addrs.push(((f + 100) << 32) | (j * 2));
        }
    }
    // 2. MonotonicLive over FragmentOffsets (20%-deleted FRI with dead-slot continuation)
    let mut fri_addrs = Vec::with_capacity(8_000);
    let mut fri_live = RoaringBitmap::new();
    let mut prev = 0u64;
    for f in 0..20u64 {
        for j in 0..400u64 {
            let doc_id = (f * 400 + j) as u32;
            if j % 5 == 4 {
                prev = prev.saturating_add(1);
                fri_addrs.push(prev);
            } else {
                let mapped = ((f + 100) << 32) | (j - j / 5);
                fri_addrs.push(mapped);
                fri_live.insert(doc_id);
                prev = mapped;
            }
        }
    }
    // 3. DisjointRuns over FragmentOffsets (reverse fragment order, gaps in offsets)
    let mut disj_addrs = Vec::with_capacity(8_000);
    for f in (0..20u64).rev() {
        for j in 0..400u64 {
            disj_addrs.push(((f + 100) << 32) | (j * 3));
        }
    }
    // 4. OverlappingRuns (K=6 interleaved workers, 20%-deleted FRI across 12 fragments)
    let mut ov_addrs = Vec::with_capacity(7_200);
    let mut ov_live = RoaringBitmap::new();
    let mut ov_prev = 0u64;
    for w in 0..6u64 {
        for f in 0..12u64 {
            for j in 0..100u64 {
                let doc_id = ov_addrs.len() as u32;
                let base_off = j * 6 + w;
                if base_off % 5 == 4 {
                    ov_prev = ov_prev.saturating_add(1);
                    ov_addrs.push(ov_prev);
                } else {
                    let mapped = ((f + 100) << 32) | (base_off - base_off / 5);
                    ov_addrs.push(mapped);
                    ov_live.insert(doc_id);
                    ov_prev = mapped;
                }
            }
        }
    }
    // 5. Sorted over FragmentOffsets (deterministic hash permutation inside 8 fragments)
    let mut rand_addrs = Vec::with_capacity(8_000);
    for f in 0..8u64 {
        for j in 0..1_000u64 {
            let perm = (j * 397 + 17) % 1_000;
            rand_addrs.push(((f + 100) << 32) | (perm * 2));
        }
    }

    // Build a selective multi-fragment RowAddrTreeMap with:
    // - Full fragment (102)
    // - Missing fragment (99, 150)
    // - Scattered Partial ranges + edge hits (offset 0, duplicates, gaps, beyond max)
    let mut mask_addrs = RowAddrTreeMap::new();
    mask_addrs.insert_fragment(102);
    for frag in [99u32, 100, 101, 103, 105, 107, 111, 119, 150] {
        for off in [
            0u32, 1, 2, 7, 8, 9, 45, 46, 120, 121, 122, 315, 319, 500, 999, 5000,
        ] {
            mask_addrs.insert((u64::from(frag) << 32) | u64::from(off));
        }
        // Dense odd-offset run to exercise galloping across many tiny partial ranges.
        for off in (150u32..250).step_by(3) {
            mask_addrs.insert((u64::from(frag) << 32) | u64::from(off));
        }
    }

    let cases: Vec<(&str, Vec<u64>, Option<RoaringBitmap>, bool)> = vec![
        ("identity_frag_offsets", id_addrs.clone(), None, true),
        ("identity_raw", id_addrs, None, false),
        (
            "monotonic_live_fri_20pct",
            fri_addrs.clone(),
            Some(fri_live.clone()),
            true,
        ),
        ("monotonic_live_raw", fri_addrs, Some(fri_live), false),
        ("disjoint_runs_frag_offsets", disj_addrs, None, true),
        (
            "overlapping_runs_k6_fri_20pct",
            ov_addrs,
            Some(ov_live),
            true,
        ),
        ("sorted_random_frag_offsets", rand_addrs.clone(), None, true),
        ("sorted_random_raw", rand_addrs, None, false),
    ];

    for (label, addrs, live, compact) in cases {
        let proj = build_projection(addrs.clone(), live.clone(), compact);
        let lookup = AddressDocIdLookup::build(&proj);
        if label == "monotonic_live_fri_20pct" {
            assert!(matches!(lookup, AddressDocIdLookup::MonotonicLive(Some(_))));
            assert!(matches!(
                proj.compact_addresses(),
                CompactRowAddresses::FragmentOffsets { .. }
            ));
        } else if label == "overlapping_runs_k6_fri_20pct" {
            assert!(matches!(lookup, AddressDocIdLookup::OverlappingRuns(_)));
            assert!(matches!(
                proj.compact_addresses(),
                CompactRowAddresses::FragmentOffsets { .. }
            ));
        } else if label == "sorted_random_frag_offsets" {
            assert!(matches!(lookup, AddressDocIdLookup::Sorted(_)));
            assert!(matches!(
                proj.compact_addresses(),
                CompactRowAddresses::FragmentOffsets { .. }
            ));
        }

        // Brute-force oracle for AllowList and BlockList
        let mut expected_allow = RoaringBitmap::new();
        let mut expected_block = RoaringBitmap::new();
        for (idx, &addr) in addrs.iter().enumerate() {
            let doc_id = idx as u32;
            let is_live = live.as_ref().is_none_or(|b| b.contains(doc_id));
            if !is_live {
                continue;
            }
            if mask_addrs.contains(addr) {
                expected_allow.insert(doc_id);
            } else {
                expected_block.insert(doc_id);
            }
        }

        let got_allow = lookup.matching_doc_ids(&proj, &mask_addrs);
        assert_eq!(got_allow, expected_allow, "{label}: AllowList mismatch");

        match lookup.visibility(&proj, &RowAddrMask::BlockList(mask_addrs.clone())) {
            DocVisibility::Selected(got_block) => {
                assert_eq!(*got_block, expected_block, "{label}: BlockList mismatch");
            }
            other => panic!("{label}: expected Selected, got {other:?}"),
        }

        // Also verify `DocVisibility::selected_with_hint` matches `selected` and oracle
        // in ascending `doc_id` order (the WAND/MaxScore filtered scoring hot path).
        let filtered_allow = DocVisibility::Filtered {
            projection: proj.clone(),
            mask: Arc::new(RowAddrMask::AllowList(mask_addrs.clone())),
        };
        let filtered_block = DocVisibility::Filtered {
            projection: proj.clone(),
            mask: Arc::new(RowAddrMask::BlockList(mask_addrs.clone())),
        };
        let mut allow_hint = 0usize;
        let mut block_hint = 0usize;
        for doc_id in 0..addrs.len() as u32 {
            let d = DocId::new(doc_id);
            let got_a = filtered_allow.selected_with_hint(d, &mut allow_hint);
            assert_eq!(
                got_a,
                filtered_allow.selected(d),
                "{label}: allow selected_with_hint mismatch at {doc_id}"
            );
            assert_eq!(
                got_a,
                expected_allow.contains(doc_id),
                "{label}: allow selected_with_hint oracle mismatch at {doc_id}"
            );
            let got_b = filtered_block.selected_with_hint(d, &mut block_hint);
            assert_eq!(
                got_b,
                filtered_block.selected(d),
                "{label}: block selected_with_hint mismatch at {doc_id}"
            );
            assert_eq!(
                got_b,
                expected_block.contains(doc_id),
                "{label}: block selected_with_hint oracle mismatch at {doc_id}"
            );
        }

        // Also verify cross-fragment single-address and range lookups on MonotonicLive
        let probe_addr = (103u64 << 32) | 45;
        let got_at: Vec<u32> = lookup.doc_ids_at(&proj, probe_addr).collect();
        let exp_at: Vec<u32> = addrs
            .iter()
            .enumerate()
            .filter_map(|(i, &a)| {
                let d = i as u32;
                let ok = live.as_ref().is_none_or(|b| b.contains(d));
                (ok && a == probe_addr).then_some(d)
            })
            .collect();
        assert_eq!(got_at, exp_at, "{label}: doc_ids_at mismatch");
    }
}

#[test]
fn disjoint_runs_many_shuffled_chunks_partial_filter_matches_oracle() {
    use lance_select::{RowAddrTreeMap, RowSetOps};

    // 1,024 shuffled contiguous chunks of 64 rows in a single fragment (`DisjointRuns`).
    let num_chunks = 1_024u32;
    let chunk_len = 64u32;
    let total = (num_chunks * chunk_len) as usize;
    let mut chunk_order: Vec<u32> = (0..num_chunks).collect();
    // Deterministic permutation (coprime stride) so all 1,024 runs are disjoint.
    chunk_order.sort_by_key(|&c| (c.wrapping_mul(397) ^ 0x555) % num_chunks);
    let mut addrs = Vec::with_capacity(total);
    for chunk in chunk_order {
        let base = (7u64 << 32) | u64::from(chunk * chunk_len);
        for off in 0..chunk_len {
            addrs.push(base + u64::from(off));
        }
    }

    let compact_addrs =
        CompactRowAddresses::from_array_compact(Arc::new(UInt64Array::from(addrs.clone())));
    let proj = Arc::new(VersionAddressProjection {
        addresses: AddressValues::Owned(Arc::new(compact_addrs)),
        live_docs: None,
        doc_ids_by_address: OnceCell::new(),
        live_address_hull: OnceCell::new(),
        monotonic_runs: std::sync::OnceLock::new(),
        ordered_validation: Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
        materialized_candidate_cost: AtomicUsize::new(0),
        ordered_validation_visited_docs: AtomicUsize::new(0),
    })
    .resident(None)
    .unwrap();
    let lookup = AddressDocIdLookup::build(&proj);
    assert!(
        matches!(lookup, AddressDocIdLookup::DisjointRuns(ref r) if r.len() == num_chunks as usize),
        "expected DisjointRuns with {num_chunks} runs, got {lookup:?}"
    );

    // Every 16th row plus a multi-chunk spanning range that crosses several run boundaries.
    let mut mask = RowAddrTreeMap::new();
    for off in (0..total as u64).step_by(16) {
        mask.insert((7u64 << 32) | off);
    }
    for off in 500..1_200u64 {
        mask.insert((7u64 << 32) | off);
    }

    let expected: RoaringBitmap = addrs
        .iter()
        .enumerate()
        .filter_map(|(i, &a)| mask.contains(a).then_some(i as u32))
        .collect();
    let got = lookup.matching_doc_ids(&proj, &mask);
    assert_eq!(got, expected);
}

#[tokio::test]
async fn prewarm_lengths_recovery_preserves_prewarm_u32_window() {
    let (_dir, raw_store, _small_cache) = eviction_test_store();
    let store: Arc<dyn IndexStore> = raw_store;
    let path = "prewarm_lengths_recovery_window.lance";
    let n = DOC_PREWARM_U32_WINDOW_ROWS + 128;
    let addrs: Vec<u64> = (0..n as u64).map(|i| (5u64 << 32) | i).collect();
    let lens = vec![7u32; n];
    let total_tokens = 7 * n as u64;
    write_documents(
        store.as_ref(),
        path,
        UInt64Array::from(addrs),
        UInt32Array::from(lens),
        Some(&total_tokens.to_string()),
    )
    .await;

    let cache = Arc::new(LanceCache::with_capacity(128 * 1024 * 1024));
    let max_range_rows = Arc::new(AtomicUsize::new(0));
    let range_calls = Arc::new(AtomicUsize::new(0));
    let guard_store: Arc<dyn IndexStore> = Arc::new(GuardStore {
        inner: Arc::clone(&store),
        max_range_rows: Arc::clone(&max_range_rows),
        range_calls: Arc::clone(&range_calls),
        forward_batch_size_bytes: false,
        forward_as_any: false,
    });
    let docs = PartitionDocuments::from_physical(
        guard_store,
        path.to_owned(),
        42,
        WeakLanceCache::from(cache.as_ref()),
        Uuid::new_v4(),
        n,
        0,
        Some(total_tokens),
        true,
        ROW_ID,
        None,
        None,
    );

    // Pre-populate row_ids + projection only, leaving lengths uncached, so
    // `prewarm()` takes the lengths-only recovery route.
    let _proj = docs.address_projection().await.unwrap();
    max_range_rows.store(0, Ordering::Relaxed);
    range_calls.store(0, Ordering::Relaxed);

    docs.prewarm().await.unwrap();
    assert_eq!(range_calls.load(Ordering::Relaxed), 2);
    assert_eq!(
        max_range_rows.load(Ordering::Relaxed),
        DOC_PREWARM_U32_WINDOW_ROWS
    );
    assert_eq!(docs.lengths().await.unwrap().exact(DocId::new(0)), 7);
    assert_eq!(
        docs.lengths()
            .await
            .unwrap()
            .exact(DocId::new((n - 1) as u32)),
        7
    );
}

#[test]
fn doc_lengths_builder_quantize_and_residual_and_hoisted_transitions() {
    use super::super::index::{dequantize_doc_length, quantize_doc_length};

    // Exhaustive verification for 0..=65_536 plus high-bit / power-of-2 boundaries.
    for v in 0..=65_536u32 {
        let (norm, residual) = DocLengthsBuilder::quantize_and_residual(v);
        let expected_norm = quantize_doc_length(v);
        let expected_base = dequantize_doc_length(expected_norm);
        assert_eq!(norm, expected_norm, "norm mismatch for {v}");
        assert_eq!(residual, v - expected_base, "residual mismatch for {v}");
    }
    for shift in 16..32u32 {
        let base = 1u32 << shift;
        for &v in &[base.saturating_sub(1), base, base.saturating_add(1)] {
            let (norm, residual) = DocLengthsBuilder::quantize_and_residual(v);
            let expected_norm = quantize_doc_length(v);
            assert_eq!(norm, expected_norm, "norm mismatch for {v}");
            assert_eq!(
                residual,
                v - dequantize_doc_length(expected_norm),
                "residual mismatch for {v}"
            );
        }
    }
    let (norm, residual) = DocLengthsBuilder::quantize_and_residual(u32::MAX);
    assert_eq!(norm, quantize_doc_length(u32::MAX));
    assert_eq!(
        residual,
        u32::MAX - dequantize_doc_length(quantize_doc_length(u32::MAX))
    );

    // Multi-slice V3 transitions: AllZero -> ResidualU8 -> ResidualU16 -> RawU32.
    let v3_values = [
        0u32,
        7,
        15,
        16,         // AllZero prefix
        17,         // triggers ResidualU8 (residual = 1)
        5_000,      // first exception (residual >= 255), stays in ResidualU8 (8*1 < 10)
        60_000,     // second exception -> 8*2 >= expected(10), promotes to ResidualU16
        10_000_000, // residual > u16::MAX -> promotes to RawU32
        u32::MAX,   // exercises RawU32 slice append
        42,
    ];
    let mut b_v3 = DocLengthsBuilder::new(v3_values.len(), true);
    for chunk in v3_values.chunks(3) {
        b_v3.push_slice(chunk, "v3_transitions").unwrap();
    }
    let expected_sum: u64 = v3_values.iter().map(|&v| u64::from(v)).sum();
    let lengths_v3 = b_v3.finish(Some(expected_sum), "v3_transitions").unwrap();
    for (i, &expected) in v3_values.iter().enumerate() {
        assert_eq!(lengths_v3.exact(DocId::new(i as u32)), expected);
    }

    // Multi-slice V2 transitions: U8 -> U16 -> U32.
    let v2_values = [0u32, 255, 256, 65_535, 65_536, 1_000_000, 12];
    let mut b_v2 = DocLengthsBuilder::new(v2_values.len(), false);
    for chunk in v2_values.chunks(2) {
        b_v2.push_slice(chunk, "v2_transitions").unwrap();
    }
    let expected_sum_v2: u64 = v2_values.iter().map(|&v| u64::from(v)).sum();
    let lengths_v2 = b_v2
        .finish(Some(expected_sum_v2), "v2_transitions")
        .unwrap();
    for (i, &expected) in v2_values.iter().enumerate() {
        assert_eq!(lengths_v2.exact(DocId::new(i as u32)), expected);
    }
}

#[test]
fn compact_row_addresses_builder_push_slice_matches_elementwise_across_transitions() {
    // 100_000 docs -> max_runs = 4_096. Start with contiguous runs, transition to
    // FragmentOffsets (same fragment with gaps), then exceed 4_096 fragment spans
    // to transition into Raw and exercise extend_from_slice over the tail.
    let n = 100_000usize;
    let mut addrs = Vec::with_capacity(n);
    // 1) Contiguous run of 1_000 docs in frag 0
    for i in 0..1_000u64 {
        addrs.push(i);
    }
    // 2) 5_000 gapped docs in frag 1 -> forces Runs -> FragmentOffsets
    for i in 0..5_000u64 {
        addrs.push((1u64 << 32) | (i * 3));
    }
    // 3) 4_200 alternating fragments -> forces FragmentOffsets -> Raw
    for i in 0..4_200u64 {
        addrs.push((((i % 2) + 2) << 32) | i);
    }
    // 4) Remaining tail exercises direct Raw::extend_from_slice
    for i in addrs.len() as u64..n as u64 {
        addrs.push((9u64 << 32) | i);
    }

    let mut by_slice = CompactRowAddressesBuilder::new(n);
    for chunk in addrs.chunks(1_024) {
        by_slice.push_slice(chunk);
    }
    let got_slice = by_slice.finish();

    let mut by_elem = CompactRowAddressesBuilder::new(n);
    for &a in &addrs {
        by_elem.push(a);
    }
    let got_elem = by_elem.finish();

    assert!(matches!(got_slice, CompactRowAddresses::Raw(_)));
    assert!(matches!(got_elem, CompactRowAddresses::Raw(_)));
    assert_eq!(got_slice.len(), n);
    for (i, &expected) in addrs.iter().enumerate() {
        assert_eq!(got_slice.value(i), expected);
        assert_eq!(got_elem.value(i), expected);
    }
}

#[tokio::test]
async fn live_address_hull_uses_resident_reverse_lookup_fast_path_for_remapped_fragment_offsets() {
    let n = 8_192usize;
    let mut addrs = Vec::with_capacity(n);
    let mut live = RoaringBitmap::new();
    for i in 0..n as u32 {
        // FragmentOffsets (gapped offsets across 4 fragments) with 25% dead slots
        let frag = (i / 2_048) + 10;
        let off = i * 5;
        let addr = (u64::from(frag) << 32) | u64::from(off);
        addrs.push(addr);
        if i % 4 != 0 {
            live.insert(i);
        }
    }
    let compact = Arc::new(CompactRowAddresses::from_array_compact(Arc::new(
        UInt64Array::from(addrs.clone()),
    )));
    assert!(matches!(
        compact.as_ref(),
        CompactRowAddresses::FragmentOffsets { .. }
    ));

    let expected_min = live.iter().map(|d| addrs[d as usize]).min().unwrap();
    let expected_max = live.iter().map(|d| addrs[d as usize]).max().unwrap();

    let projection = Arc::new(VersionAddressProjection {
        addresses: AddressValues::Owned(compact),
        live_docs: Some(Arc::new(live)),
        doc_ids_by_address: OnceCell::new(),
        live_address_hull: OnceCell::new(),
        monotonic_runs: std::sync::OnceLock::new(),
        ordered_validation: Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
        materialized_candidate_cost: AtomicUsize::new(0),
        ordered_validation_visited_docs: AtomicUsize::new(0),
    });
    let resident = projection.resident(None).unwrap();
    // Cold path (no reverse lookup yet) matches exact live min/max.
    assert_eq!(
        resident.live_address_hull(),
        Some((expected_min, expected_max))
    );

    // Populate reverse lookup on the projection and confirm fast path returns
    // the exact same live hull.
    let lookup = resident.doc_ids_by_address().await.unwrap();
    assert!(!matches!(lookup.as_ref(), AddressDocIdLookup::Identity));
    assert_eq!(
        resident.live_address_hull(),
        Some((expected_min, expected_max))
    );

    // Empty live set with resident reverse lookup returns None.
    let empty_proj = Arc::new(VersionAddressProjection {
        addresses: AddressValues::Owned(Arc::new(CompactRowAddresses::from_raw_array(Arc::new(
            UInt64Array::from(vec![100u64, 200u64]),
        )))),
        live_docs: Some(Arc::new(RoaringBitmap::new())),
        doc_ids_by_address: OnceCell::new(),
        live_address_hull: OnceCell::new(),
        monotonic_runs: std::sync::OnceLock::new(),
        ordered_validation: Arc::new(AtomicU8::new(CachedRowAddressOrder::Unknown as u8)),
        materialized_candidate_cost: AtomicUsize::new(0),
        ordered_validation_visited_docs: AtomicUsize::new(0),
    });
    let empty_res = empty_proj.resident(None).unwrap();
    let _ = empty_res.doc_ids_by_address().await.unwrap();
    assert_eq!(empty_res.live_address_hull(), None);
}
