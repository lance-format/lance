// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use lance_core::ROW_ADDR;
use lance_core::cache::{
    CacheBackend, CacheCodec, CacheEntry, InternalCacheKey, QuickCacheBackend,
};
use std::sync::atomic::{AtomicBool, AtomicUsize};

/// IO accounting for the IO-counting stats test below: tracks bytes
/// pulled from the posting file so we can assert that the stats path is
/// O(1) in num_unique_tokens.
#[derive(Debug, Default)]
pub(super) struct PostingMetadataCounter {
    docs_opened: AtomicUsize,
    rows_read: std::sync::atomic::AtomicUsize,
    metadata_rows_read: std::sync::atomic::AtomicUsize,
    posting_rows_read: std::sync::atomic::AtomicUsize,
    impact_rows_read: std::sync::atomic::AtomicUsize,
    read_range_calls: std::sync::atomic::AtomicUsize,
    reads_in_flight: std::sync::atomic::AtomicUsize,
    max_reads_in_flight: std::sync::atomic::AtomicUsize,
}

impl PostingMetadataCounter {
    fn rows_read(&self) -> usize {
        self.rows_read.load(std::sync::atomic::Ordering::Relaxed)
    }
    fn metadata_rows_read(&self) -> usize {
        self.metadata_rows_read
            .load(std::sync::atomic::Ordering::Relaxed)
    }
    pub(super) fn posting_rows_read(&self) -> usize {
        self.posting_rows_read
            .load(std::sync::atomic::Ordering::Relaxed)
    }
    fn impact_rows_read(&self) -> usize {
        self.impact_rows_read
            .load(std::sync::atomic::Ordering::Relaxed)
    }
    fn read_range_calls(&self) -> usize {
        self.read_range_calls
            .load(std::sync::atomic::Ordering::Relaxed)
    }
    fn max_reads_in_flight(&self) -> usize {
        self.max_reads_in_flight
            .load(std::sync::atomic::Ordering::Relaxed)
    }
}

struct CountingPostingReader {
    inner: Arc<dyn IndexReader>,
    counter: Arc<PostingMetadataCounter>,
}

#[async_trait]
impl IndexReader for CountingPostingReader {
    async fn read_record_batch(&self, n: u64, batch_size: u64) -> Result<RecordBatch> {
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
        let n = range.end - range.start;
        self.counter
            .read_range_calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.counter
            .rows_read
            .fetch_add(n, std::sync::atomic::Ordering::Relaxed);
        let touches_metadata = projection
            .map(|cols| cols.contains(&MAX_SCORE_COL) || cols.contains(&LENGTH_COL))
            .unwrap_or(false);
        if touches_metadata {
            self.counter
                .metadata_rows_read
                .fetch_add(n, std::sync::atomic::Ordering::Relaxed);
        }
        let touches_posting = projection
            .map(|columns| columns.contains(&POSTING_COL))
            .unwrap_or(false);
        if touches_posting {
            self.counter
                .posting_rows_read
                .fetch_add(n, std::sync::atomic::Ordering::Relaxed);
        }
        let touches_impacts = projection
            .map(|columns| columns.contains(&IMPACT_COL))
            .unwrap_or(false);
        if touches_impacts {
            self.counter
                .impact_rows_read
                .fetch_add(n, std::sync::atomic::Ordering::Relaxed);
        }
        let in_flight = self
            .counter
            .reads_in_flight
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            + 1;
        self.counter
            .max_reads_in_flight
            .fetch_max(in_flight, std::sync::atomic::Ordering::Relaxed);
        // Let other reads start before this one completes, so reads issued
        // together are observed together.
        tokio::task::yield_now().await;
        let result = self.inner.read_range(range, projection).await;
        self.counter
            .reads_in_flight
            .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        result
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
pub(super) struct CountingStore {
    pub(super) inner: Arc<dyn IndexStore>,
    pub(super) posting_file: String,
    pub(super) counter: Arc<PostingMetadataCounter>,
}

impl DeepSizeOf for CountingStore {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.inner.deep_size_of_children(context)
    }
}

#[async_trait]
impl IndexStore for CountingStore {
    fn as_any(&self) -> &dyn std::any::Any {
        // Dictionary size bounds are read from the underlying LanceIndexStore.
        self.inner.as_any()
    }
    fn clone_arc(&self) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.clone(),
            posting_file: self.posting_file.clone(),
            counter: self.counter.clone(),
        })
    }
    fn io_parallelism(&self) -> usize {
        self.inner.io_parallelism()
    }
    fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.with_io_priority(io_priority),
            posting_file: self.posting_file.clone(),
            counter: self.counter.clone(),
        })
    }

    fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.with_io_buffer_size(bytes),
            posting_file: self.posting_file.clone(),
            counter: self.counter.clone(),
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
        if name == doc_file_path(0) {
            self.counter.docs_opened.fetch_add(1, Ordering::Relaxed);
        }
        let reader = self.inner.open_index_file(name).await?;
        if name == self.posting_file {
            Ok(Arc::new(CountingPostingReader {
                inner: reader,
                counter: self.counter.clone(),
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

// Returns the `TempObjDir` guard so callers keep the backing store alive
// for the index's lifetime: the deferred DocSet re-opens the docs file on
// demand (it does not pin an open handle), so the files must still exist
// when the test exercises a scoring path.
async fn load_counted_v2_index(
    num_tokens: usize,
    cache: LanceCache,
) -> (Arc<InvertedIndex>, Arc<PostingMetadataCounter>, TempObjDir) {
    load_counted_v2_index_with_counter(num_tokens, cache, Arc::default()).await
}

/// [`load_counted_v2_index`] with a counter shared across several segments.
async fn load_counted_v2_index_with_counter(
    num_tokens: usize,
    cache: LanceCache,
    counter: Arc<PostingMetadataCounter>,
) -> (Arc<InvertedIndex>, Arc<PostingMetadataCounter>, TempObjDir) {
    let tmpdir = TempObjDir::default();
    let inner_store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    for i in 0..num_tokens {
        builder.tokens.get_or_add(&format!("t{}", i));
        let mut pl = PostingListBuilder::new(false);
        pl.add(i as u32, PositionRecorder::Count(1));
        builder.posting_lists.push(pl);
        builder.docs.append(i as u64, 1);
    }
    builder.write(inner_store.as_ref()).await.unwrap();

    let metadata = HashMap::from([
        (
            "partitions".to_owned(),
            serde_json::to_string(&vec![0u64]).unwrap(),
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
    let mut writer = inner_store
        .new_index_file(METADATA_FILE, Arc::new(arrow_schema::Schema::empty()))
        .await
        .unwrap();
    writer.finish_with_metadata(metadata).await.unwrap();

    let counting_store: Arc<dyn IndexStore> = Arc::new(CountingStore {
        inner: inner_store,
        posting_file: posting_file_path(0),
        counter: counter.clone(),
    });
    let index = InvertedIndex::load(counting_store, None, &cache)
        .await
        .unwrap();
    (index, counter, tmpdir)
}

/// The cold scorer path of `prepare_bm25_query` reads every segment's
/// statistics at once instead of one segment after another.
#[tokio::test]
async fn test_prepare_bm25_query_fetches_segment_stats_concurrently() {
    let counter = Arc::new(PostingMetadataCounter::default());
    let mut indices = Vec::new();
    let mut tmpdirs = Vec::new();
    for _ in 0..4 {
        let (index, _, tmpdir) =
            load_counted_v2_index_with_counter(1, LanceCache::no_cache(), counter.clone()).await;
        indices.push(index);
        tmpdirs.push(tmpdir);
    }

    let prepared = crate::scalar::inverted::prepare_bm25_query(
        &indices,
        Tokens::new(vec!["t0".to_owned()], DocType::Text),
        &FtsSearchParams::new(),
        None,
        None,
    )
    .await
    .unwrap();

    let window = indices
        .iter()
        .map(|index| index.live_store().unwrap().io_parallelism())
        .max()
        .unwrap_or(1)
        .min(indices.len());
    assert!(
        counter.max_reads_in_flight() >= window.min(2),
        "at most {} statistics reads were in flight at once",
        counter.max_reads_in_flight()
    );
    let scorer = prepared.scorer();
    assert_eq!(scorer.total_tokens, 4);
    assert_eq!(scorer.num_docs, 4);
    assert_eq!(scorer.token_docs["t0"], 4);
}

/// The distinct files with a read in flight, across every store sharing the
/// probe. A read yields once before it completes, so reads issued together are
/// seen together and a cap is checked without waiting on a timer.
#[derive(Debug, Default)]
struct FileReadProbe {
    in_flight: std::sync::Mutex<HashMap<String, usize>>,
    peak: AtomicUsize,
}

impl FileReadProbe {
    async fn observe<T>(&self, file: &str, read: impl std::future::Future<Output = T>) -> T {
        {
            let mut in_flight = self.in_flight.lock().unwrap();
            *in_flight.entry(file.to_owned()).or_default() += 1;
            self.peak.fetch_max(in_flight.len(), Ordering::SeqCst);
        }
        tokio::task::yield_now().await;
        let result = read.await;
        let mut in_flight = self.in_flight.lock().unwrap();
        let count = in_flight.get_mut(file).unwrap();
        *count -= 1;
        if *count == 0 {
            in_flight.remove(file);
        }
        result
    }

    fn take_peak(&self) -> usize {
        self.peak.swap(0, Ordering::SeqCst)
    }
}

struct FileReadProbeReader {
    inner: Arc<dyn IndexReader>,
    file: String,
    probe: Arc<FileReadProbe>,
}

#[async_trait]
impl IndexReader for FileReadProbeReader {
    async fn read_record_batch(&self, n: u64, batch_size: u64) -> Result<RecordBatch> {
        self.probe
            .observe(&self.file, self.inner.read_record_batch(n, batch_size))
            .await
    }
    async fn read_global_buffer(&self, index: u32) -> Result<bytes::Bytes> {
        self.probe
            .observe(&self.file, self.inner.read_global_buffer(index))
            .await
    }
    async fn read_range(
        &self,
        range: std::ops::Range<usize>,
        projection: Option<&[&str]>,
    ) -> Result<RecordBatch> {
        self.probe
            .observe(&self.file, self.inner.read_range(range, projection))
            .await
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

/// A store reporting `io_parallelism` whose reads are recorded in `probe`
/// under `name/<file>`.
#[derive(Debug, Clone)]
struct FileReadProbeStore {
    inner: Arc<dyn IndexStore>,
    name: String,
    io_parallelism: usize,
    probe: Arc<FileReadProbe>,
}

impl DeepSizeOf for FileReadProbeStore {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.inner.deep_size_of_children(context)
    }
}

#[async_trait]
impl IndexStore for FileReadProbeStore {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn clone_arc(&self) -> Arc<dyn IndexStore> {
        Arc::new(self.clone())
    }
    fn io_parallelism(&self) -> usize {
        self.io_parallelism
    }
    fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.with_io_priority(io_priority),
            ..self.clone()
        })
    }
    fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.with_io_buffer_size(bytes),
            ..self.clone()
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
        Ok(Arc::new(FileReadProbeReader {
            inner: self.inner.open_index_file(name).await?,
            file: format!("{}/{name}", self.name),
            probe: self.probe.clone(),
        }))
    }
    async fn copy_index_file(
        &self,
        name: &str,
        dest_store: &dyn IndexStore,
    ) -> Result<crate::scalar::IndexFile> {
        self.inner.copy_index_file(name, dest_store).await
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

/// An in-memory index named `name` of two partitions, opened through a
/// [`FileReadProbeStore`]. Row `r` of partition `p` has address `p << 32 | r`
/// and holds `common`, plus `alpha` when `r` is even and `beta` when `r` is a
/// multiple of three.
async fn probed_two_partition_index(
    name: &str,
    io_parallelism: usize,
    probe: &Arc<FileReadProbe>,
) -> Arc<InvertedIndex> {
    let params = InvertedIndexParams::default();
    let format_version = params.resolved_format_version();
    let block_size = params.posting_block_size();
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::memory()),
        name.into(),
        Arc::new(LanceCache::no_cache()),
    ));
    for partition_id in 0..2u64 {
        let mut builder = InnerBuilder::new_with_format_version_and_block_size(
            partition_id,
            false,
            TokenSetFormat::default(),
            format_version,
            block_size,
        );
        let mut postings = Vec::new();
        for token in ["common", "alpha", "beta"] {
            builder.tokens.get_or_add(token);
            postings.push(
                PostingListBuilder::new_with_posting_tail_codec_and_block_size(
                    false,
                    format_version.posting_tail_codec(),
                    block_size,
                ),
            );
        }
        for row in 0..8u64 {
            let tokens = [true, row % 2 == 0, row % 3 == 0];
            let num_tokens = tokens.iter().filter(|has| **has).count() as u32;
            let doc_id = builder.docs.append(partition_id << 32 | row, num_tokens);
            for (posting, _) in postings.iter_mut().zip(tokens).filter(|(_, has)| *has) {
                posting.add(doc_id, PositionRecorder::Count(1));
            }
        }
        builder.set_posting_lists(postings);
        builder.write(store.as_ref()).await.unwrap();
    }
    write_test_metadata(&store, vec![0, 1], params).await;
    let probed: Arc<dyn IndexStore> = Arc::new(FileReadProbeStore {
        inner: store,
        name: name.to_owned(),
        io_parallelism,
        probe: probe.clone(),
    });
    InvertedIndex::load(probed, None, &LanceCache::no_cache())
        .await
        .unwrap()
}

/// Columns of two segments each, segment stores reporting
/// `io_parallelism(column)`, with `stale_rows` made stale in every column.
async fn probed_combined_columns(
    num_columns: usize,
    io_parallelism: impl Fn(usize) -> usize,
    stale_rows: Option<Arc<RowAddrTreeMap>>,
    probe: &Arc<FileReadProbe>,
) -> Vec<crate::scalar::inverted::CombinedFieldColumn> {
    let mut columns = Vec::new();
    for column in 0..num_columns {
        let mut indices = Vec::new();
        for segment in 0..2 {
            indices.push(
                probed_two_partition_index(
                    &format!("col{column}/seg{segment}"),
                    io_parallelism(column),
                    probe,
                )
                .await,
            );
        }
        columns.push(crate::scalar::inverted::CombinedFieldColumn {
            column: format!("col{column}"),
            weight: 1.0,
            indices,
            stale_rows: stale_rows.clone(),
        });
    }
    columns
}

/// Build the combined scorer for `alpha beta` over `columns`, returning the
/// peak number of files read at once and the scorer's statistics.
async fn combined_scorer_read_peak(
    columns: &[crate::scalar::inverted::CombinedFieldColumn],
    probe: &FileReadProbe,
) -> (usize, (usize, u32, Vec<(String, usize)>)) {
    probe.take_peak();
    let scorer = crate::scalar::inverted::build_combined_bm25_scorer(
        columns,
        &Tokens::new(vec!["alpha".to_owned(), "beta".to_owned()], DocType::Text),
        crate::scalar::inverted::CombinedCorpusStats::IndexOnly,
        None,
    )
    .await
    .unwrap();
    let mut doc_freq = scorer
        .doc_freq()
        .iter()
        .map(|(term, freq)| (term.clone(), *freq))
        .collect::<Vec<_>>();
    doc_freq.sort();
    let stats = (
        scorer.doc_count(),
        scorer.avg_doc_length().to_bits(),
        doc_freq,
    );
    (probe.take_peak(), stats)
}

/// One semaphore sized by the tightest store bounds every partition's
/// statistics read across all columns and segments, so a column on a slow
/// store caps the whole fold, not only its own reads.
#[tokio::test]
async fn test_combined_scorer_stats_reads_share_the_tightest_store_cap() {
    let probe = Arc::new(FileReadProbe::default());
    let columns =
        probed_combined_columns(4, |column| if column == 3 { 2 } else { 8 }, None, &probe).await;
    let (peak, stats) = combined_scorer_read_peak(&columns, &probe).await;
    assert_eq!(
        peak, 2,
        "statistics reads must reach and keep to the cap of 2"
    );

    let serial = probed_combined_columns(4, |_| 1, None, &probe).await;
    let (serial_peak, serial_stats) = combined_scorer_read_peak(&serial, &probe).await;
    assert_eq!(serial_peak, 1);
    assert_eq!(stats, serial_stats);
}

/// The reads that subtract overlay-stale rows take their permits from the same
/// semaphore as the base statistics they run beside.
#[tokio::test]
async fn test_combined_scorer_stale_overlay_reads_honor_the_cap() {
    let probe = Arc::new(FileReadProbe::default());
    let stale_rows = Some(Arc::new(RowAddrTreeMap::from_iter([0u64, 1u64 << 32])));
    let columns = probed_combined_columns(2, |_| 2, stale_rows.clone(), &probe).await;
    let (peak, stats) = combined_scorer_read_peak(&columns, &probe).await;
    assert_eq!(
        peak, 2,
        "stale overlay reads must reach and keep to the cap of 2"
    );

    let serial = probed_combined_columns(2, |_| 1, stale_rows, &probe).await;
    let (serial_peak, serial_stats) = combined_scorer_read_peak(&serial, &probe).await;
    assert_eq!(serial_peak, 1);
    assert_eq!(stats, serial_stats);
    // Each column has 2 segments of 2 partitions of 8 rows, and row 0 of each
    // of the 4 partitions is stale.
    let (doc_count, _, _) = stats;
    assert_eq!(doc_count, 2 * 2 * 8 - 2 * 2);
}

fn set_test_posting_group_size(index: &mut Arc<InvertedIndex>, group_size: u32) {
    let index = Arc::get_mut(index).expect("test index should have one owner");
    let partitions =
        Arc::get_mut(&mut index.partitions).expect("test partitions should have one owner");
    let partition = Arc::get_mut(&mut partitions[0]).expect("test partition should have one owner");
    let inverted_list = Arc::get_mut(&mut partition.inverted_list)
        .expect("test posting reader should have one owner");
    inverted_list.grouping = PostingGrouping::SyntheticFixed { group_size };
}

async fn load_counted_v3_index(
    cache: LanceCache,
) -> (Arc<InvertedIndex>, Arc<PostingMetadataCounter>, TempObjDir) {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let batch = arrow_array::record_batch!(
        (
            "doc",
            Utf8,
            ["t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7"]
        ),
        (ROW_ADDR, UInt64, [0, 1, 2, 3, 4, 5, 6, 7])
    )
    .unwrap();
    let params = InvertedIndexParams::default()
        .with_position(true)
        .block_size(256)
        .unwrap()
        .num_workers(1);
    let mut builder = InvertedIndexBuilder::new(params);
    builder
        .update(
            Box::pin(RecordBatchStreamAdapter::new(
                batch.schema(),
                stream::once(async move { Ok(batch) }),
            )),
            store.as_ref(),
            None,
        )
        .await
        .unwrap();
    let metadata = store.open_index_file(METADATA_FILE).await.unwrap();
    let partitions: Vec<u64> =
        serde_json::from_str(metadata.schema().metadata.get("partitions").unwrap()).unwrap();
    assert_eq!(partitions.len(), 1);
    let counter = Arc::new(PostingMetadataCounter::default());
    let store: Arc<dyn IndexStore> = Arc::new(CountingStore {
        inner: store,
        posting_file: posting_file_path(partitions[0]),
        counter: counter.clone(),
    });
    let index = InvertedIndex::load(store, None, &cache).await.unwrap();
    assert_eq!(index.format_version(), InvertedListFormatVersion::V3);
    (index, counter, tmpdir)
}

#[rstest::rstest]
#[case::cold(false, 1)]
#[case::prewarmed(true, 0)]
#[tokio::test]
async fn test_modern_search_avoids_unrequested_postings(
    #[case] is_prewarmed: bool,
    #[case] expected_posting_rows: usize,
) {
    let cache = LanceCache::with_capacity(1024 * 1024);
    let (mut index, counter, _tmpdir) = load_counted_v3_index(cache.clone()).await;
    set_test_posting_group_size(&mut index, 4);
    if is_prewarmed {
        index
            .prewarm_with_options(&FtsPrewarmOptions::default())
            .await
            .unwrap();
        counter.posting_rows_read.store(0, Ordering::Relaxed);
        counter.impact_rows_read.store(0, Ordering::Relaxed);
    }
    let (rows, scores) = index
        .bm25_search(
            Arc::new(Tokens::new(vec!["t0".to_owned()], DocType::Text)),
            Arc::new(FtsSearchParams::new().with_limit(Some(1))),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();

    assert_eq!(rows, [0]);
    assert_eq!(scores.len(), 1);
    assert!(scores[0].is_finite() && scores[0] > 0.0);
    assert_eq!(counter.posting_rows_read(), expected_posting_rows);
    assert_eq!(counter.impact_rows_read(), expected_posting_rows);
}

/// IO regression test for the lazy posting-metadata refactor. Builds a
/// v2 InvertedIndex with `num_tokens` tokens in a single partition,
/// wraps the IndexStore so reads against the posting file are counted,
/// then asserts:
///
/// * `InvertedIndex::load` does not touch the posting file at all
///   (`InvertedPartition::load` only needs the token file and docs file).
/// * `bm25_stats_for_terms(["t0"])` reads exactly one metadata row from
///   the posting file for token 0 regardless of how many unique tokens the
///   partition has.
///
/// Before this refactor, `PostingListReader::try_new` did
/// `read_range(0..num_rows, [MAX_SCORE_COL, LENGTH_COL])`, so the
/// `metadata_rows_read` figure scaled linearly with `num_tokens` even
/// when nobody asked for those stats. The cases below exercise that
/// scaling explicitly.
#[rstest::rstest]
#[case::tokens_10(10)]
#[case::tokens_100(100)]
#[case::tokens_1000(1000)]
#[tokio::test]
async fn test_bm25_stats_for_terms_is_lazy(#[case] num_tokens: usize) {
    let (index, counter, _tmpdir) = load_counted_v2_index(num_tokens, LanceCache::no_cache()).await;
    assert!(
        !index.partitions[0].inverted_list.is_legacy_layout(),
        "this test only proves the lazy path for v2 indexes",
    );

    // Exercise strict dictionary admission even on hosts without a cgroup limit.
    InvertedIndex::load_with_dictionary_budget_for_test(
        index.live_store().unwrap().clone(),
        &LanceCache::no_cache(),
        64 << 20,
        true,
    )
    .await
    .expect("the posting counter must preserve dictionary size metadata");

    // Opening the partition must not pull anything from the posting file.
    // Pre-fix, `PostingListReader::try_new` issued one read_range here for
    // [MAX_SCORE_COL, LENGTH_COL] covering every unique token.
    assert_eq!(
        counter.read_range_calls(),
        0,
        "InvertedIndex::load must not read the posting file (was {} calls)",
        counter.read_range_calls(),
    );
    assert_eq!(counter.rows_read(), 0);

    let (total_tokens, num_docs, dfs) = index
        .bm25_stats_for_terms(&["t0".to_string()], None)
        .await
        .unwrap();
    assert_eq!(total_tokens, num_tokens as u64);
    assert_eq!(num_docs, num_tokens);
    assert_eq!(dfs, vec![1]);

    // Stats must pull a constant number of metadata rows from the posting
    // file regardless of how many tokens the partition has. One term, one
    // partition, one row.
    assert_eq!(
        counter.metadata_rows_read(),
        1,
        "stats path should read exactly 1 metadata row per (term, partition); \
             got {} (read_range_calls={}, rows_read={}, num_tokens={})",
        counter.metadata_rows_read(),
        counter.read_range_calls(),
        counter.rows_read(),
        num_tokens,
    );
}

#[tokio::test]
async fn test_bm25_stats_for_terms_reuses_posting_metadata_cache() {
    let cache = LanceCache::with_capacity(1024 * 1024);
    let (index, counter, _tmpdir) = load_counted_v2_index(100, cache.clone()).await;

    let terms = ["t0".to_string()];
    let first = index.bm25_stats_for_terms(&terms, None).await.unwrap();
    assert_eq!(first, (100, 100, vec![1]));
    assert_eq!(counter.metadata_rows_read(), 1);

    let second = index.bm25_stats_for_terms(&terms, None).await.unwrap();
    assert_eq!(second, first);
    assert_eq!(
        counter.metadata_rows_read(),
        1,
        "repeated stats for the same token should reuse cached posting metadata",
    );
}

/// Row-granularity statistics must not cost the posting file any extra IO
/// when a partition's documents already map one-to-one onto rows, which is
/// every V3 index and every V1/V2 index that is not a legacy list index. The
/// deduplicating branch reads posting lists, so it has to stay behind the
/// duplicate-row-id check rather than run for every legacy-format index.
#[tokio::test]
async fn test_bm25_row_stats_for_terms_keeps_the_lazy_posting_metadata_path() {
    let (index, counter, _tmpdir) = load_counted_v2_index(100, LanceCache::no_cache()).await;
    // A V3 index would take the delegating early return, which proves nothing
    // about the legacy branch this test exists for.
    assert!(
        matches!(
            index.format_version(),
            InvertedListFormatVersion::V1 | InvertedListFormatVersion::V2
        ),
        "expected a legacy format version, got {:?}",
        index.format_version(),
    );

    let terms = ["t0".to_string()];
    let documents = index.bm25_stats_for_terms(&terms, None).await.unwrap();
    assert_eq!(documents, (100, 100, vec![1]));
    let metadata_rows = counter.metadata_rows_read();
    let rows = counter.rows_read();
    assert_eq!(metadata_rows, 1);

    assert_eq!(
        index
            .bm25_row_stats_for_terms(&terms, None, None)
            .await
            .unwrap(),
        documents,
        "one document per row leaves the two granularities identical",
    );
    assert_eq!(
        counter.metadata_rows_read() - metadata_rows,
        1,
        "row statistics should read one metadata row per (term, partition)",
    );
    assert_eq!(
        counter.rows_read() - rows,
        1,
        "row statistics must not read the posting list itself (got {} extra rows)",
        counter.rows_read() - rows,
    );
}

#[tokio::test]
async fn test_bm25_stats_for_terms_records_metadata_cache_stats() {
    let cache = LanceCache::with_capacity(1024 * 1024);
    let (index, _counter, _tmpdir) = load_counted_v2_index(100, cache.clone()).await;
    assert!(
        !index.partitions[0].inverted_list.is_legacy_layout(),
        "this test only proves the v2 metadata boundary",
    );

    let terms = ["t0".to_string(), "t1".to_string(), "t2".to_string()];
    let cold = LocalMetricsCollector::default();
    let cold_stats = index
        .bm25_stats_for_terms(&terms, Some(&cold))
        .await
        .unwrap();
    assert_eq!(cold_stats.2, vec![1, 1, 1]);
    assert_eq!(cold.index_cache_misses(), terms.len());
    assert_eq!(cold.index_cache_hits(), 0);

    let warm = LocalMetricsCollector::default();
    let warm_stats = index
        .bm25_stats_for_terms(&terms, Some(&warm))
        .await
        .unwrap();
    assert_eq!(warm_stats, cold_stats);
    assert_eq!(warm.index_cache_misses(), 0);
    assert_eq!(warm.index_cache_hits(), terms.len());
}

/// Row-granularity statistics go through `InvertedPartition::row_stats_for_terms`
/// on a V1/V2 index, and its posting-metadata lookups must reach the caller's
/// collector too: the cross-field scorer build is the only consumer, and it
/// runs under an `ExecutionPlan` whose cache counters would otherwise miss
/// them entirely.
#[tokio::test]
async fn test_bm25_row_stats_for_terms_records_metadata_cache_stats() {
    let cache = LanceCache::with_capacity(1024 * 1024);
    let (index, _counter, _tmpdir) = load_counted_v2_index(100, cache.clone()).await;
    // A V3 index would delegate to the document-granularity path, which
    // already has its own coverage.
    assert!(
        matches!(
            index.format_version(),
            InvertedListFormatVersion::V1 | InvertedListFormatVersion::V2
        ),
        "expected a legacy format version, got {:?}",
        index.format_version(),
    );

    let terms = ["t0".to_string(), "t1".to_string(), "t2".to_string()];
    let cold = LocalMetricsCollector::default();
    let cold_stats = index
        .bm25_row_stats_for_terms(&terms, None, Some(&cold))
        .await
        .unwrap();
    assert_eq!(cold_stats, (100, 100, vec![1, 1, 1]));
    assert_eq!(cold.index_cache_misses(), terms.len());
    assert_eq!(cold.index_cache_hits(), 0);

    let warm = LocalMetricsCollector::default();
    assert_eq!(
        index
            .bm25_row_stats_for_terms(&terms, None, Some(&warm))
            .await
            .unwrap(),
        cold_stats,
    );
    assert_eq!(warm.index_cache_misses(), 0);
    assert_eq!(warm.index_cache_hits(), terms.len());
}

#[tokio::test]
async fn test_aggregate_corpus_stats_reuses_cached_value() {
    let (index, _counter, _tmpdir) = load_counted_v2_index(100, LanceCache::no_cache()).await;
    assert!(index.corpus_stats.get().is_none());

    let first = index.aggregate_corpus_stats().await.unwrap();
    assert_eq!(first, (100, 100));
    assert_eq!(index.corpus_stats.get().copied(), Some(first));

    let second = index.aggregate_corpus_stats().await.unwrap();
    assert_eq!(second, first);
}

#[tokio::test]
async fn test_loaded_bm25_stats_are_all_or_nothing_and_preserve_oov() {
    let (index, counter, _tmpdir) = load_counted_v2_index(10, LanceCache::no_cache()).await;
    let posting_reader = &index.partitions[0].inverted_list;
    let terms = ["t0".to_string(), "missing".to_string(), "t9".to_string()];

    assert!(!posting_reader.posting_lengths_loaded());
    assert_eq!(posting_reader.loaded_posting_len(0), None);
    assert_eq!(
        index.bm25_stats_for_terms_if_loaded(&terms).unwrap(),
        None,
        "absent corpus statistics must reject the synchronous path"
    );

    assert_eq!(index.aggregate_corpus_stats().await.unwrap(), (10, 10));
    assert_eq!(
        index.bm25_stats_for_terms_if_loaded(&terms).unwrap(),
        None,
        "an OOV term must not hide an unloaded modern length table"
    );
    assert_eq!(counter.metadata_rows_read(), 0);

    posting_reader.ensure_metadata_loaded().await.unwrap();
    assert!(posting_reader.posting_lengths_loaded());
    assert_eq!(posting_reader.loaded_posting_len(0), Some(1));
    assert_eq!(posting_reader.loaded_posting_len(9), Some(1));
    assert_eq!(posting_reader.loaded_posting_len(10), None);

    let loaded = index
        .bm25_stats_for_terms_if_loaded(&terms)
        .unwrap()
        .unwrap();
    let asynchronous = index.bm25_stats_for_terms(&terms, None).await.unwrap();
    assert_eq!(loaded.stats, (10, 10, vec![1, 0, 1]));
    assert_eq!(loaded.stats, asynchronous);
    let dictionary = &index.partitions[0].tokens;
    assert_eq!(
        loaded.token_ids.as_ref(),
        terms
            .iter()
            .map(|term| dictionary.get(term))
            .collect::<Vec<_>>(),
        "recorded ids must be the partition dictionary's ids, with None for OOV terms"
    );
}

#[tokio::test]
async fn test_loaded_bm25_stats_reports_invalid_loaded_token_id() {
    let (mut index, _counter, _tmpdir) = load_counted_v2_index(1, LanceCache::no_cache()).await;
    index.aggregate_corpus_stats().await.unwrap();
    index.partitions[0]
        .inverted_list
        .ensure_metadata_loaded()
        .await
        .unwrap();

    {
        let index = Arc::get_mut(&mut index).expect("test index should have one owner");
        let partitions =
            Arc::get_mut(&mut index.partitions).expect("test partitions should have one owner");
        let partition =
            Arc::get_mut(&mut partitions[0]).expect("test partition should have one owner");
        let posting_reader = Arc::get_mut(&mut partition.inverted_list)
            .expect("test posting reader should have one owner");
        let PostingMetadata::V2 { local, .. } = &mut posting_reader.metadata else {
            panic!("test requires modern posting metadata");
        };
        Arc::get_mut(
            Arc::get_mut(local)
                .expect("test metadata cell should have one owner")
                .get_mut()
                .expect("metadata was loaded above"),
        )
        .expect("test loaded metadata should have one owner")
        .lengths
        .clear();
    }

    let terms = ["t0".to_string()];
    assert!(
        crate::scalar::inverted::bm25_scorer_from_loaded_stats_with_enabled(
            std::slice::from_ref(&index),
            &terms,
            false,
        )
        .unwrap()
        .is_none(),
        "the kill switch must short-circuit before loaded-metadata validation"
    );

    let error = index.bm25_stats_for_terms_if_loaded(&terms).unwrap_err();
    assert!(matches!(error, Error::Index { .. }));
    assert!(
        error
            .to_string()
            .contains("token 't0' maps to invalid posting token id 0 in partition 0"),
        "unexpected error: {error}"
    );
}

#[tokio::test]
async fn test_persisted_stats_do_not_load_document_columns() {
    let (index, _counter, _tmpdir) = load_counted_v2_index(100, LanceCache::no_cache()).await;
    assert!(!index.is_legacy());
    let partition = index.partitions[0].clone();
    let documents = partition.docs.modern().unwrap();

    assert_eq!(index.aggregate_corpus_stats().await.unwrap(), (100, 100));
    assert_eq!(documents.cached_stats().unwrap().total_tokens, 100);
    assert!(!documents.lengths_loaded());
    assert!(!documents.projection_loaded());

    let views = futures::future::join_all((0..8).map(|_| documents.lengths()))
        .await
        .into_iter()
        .collect::<Result<Vec<_>>>()
        .unwrap();
    let first = &views[0];
    assert!(views.iter().all(|view| Arc::ptr_eq(first, view)));
    assert_eq!(first.total_tokens(), 100);

    let all_rows = RowAddrMask::all_rows();
    assert!(matches!(
        documents
            .visibility(Arc::new(all_rows), false)
            .await
            .unwrap(),
        DocVisibility::All
    ));
    assert!(!documents.projection_loaded());

    let filtered = RowAddrMask::allow_nothing();
    let visibility = documents
        .visibility(Arc::new(filtered), true)
        .await
        .unwrap();
    assert!(visibility.is_empty());
    assert!(!documents.projection_loaded());
    assert_eq!(
        documents
            .resolve_addresses(&[DocId::new(0), DocId::new(99)])
            .await
            .unwrap(),
        [0, 99]
    );
}

#[tokio::test]
async fn test_no_hit_partition_does_not_load_document_columns() {
    let (index, _counter, _tmpdir) = load_counted_v2_index(100, LanceCache::no_cache()).await;
    let documents = index.partitions[0].docs.modern().unwrap();
    assert!(!documents.lengths_loaded());
    assert!(!documents.projection_loaded());

    let tokens = Arc::new(Tokens::new(vec!["missing-token".to_owned()], DocType::Text));
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(10)));
    let (row_ids, scores) = index
        .bm25_search(
            tokens,
            params,
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();

    assert!(row_ids.is_empty());
    assert!(scores.is_empty());
    assert!(!documents.lengths_loaded());
    assert!(!documents.projection_loaded());

    let tokens = Arc::new(Tokens::new(
        vec!["t0".to_owned(), "missing-token".to_owned()],
        DocType::Text,
    ));
    let (row_ids, scores) = index
        .bm25_search(
            tokens,
            Arc::new(FtsSearchParams::new().with_limit(Some(10))),
            Operator::And,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();

    assert!(row_ids.is_empty());
    assert!(scores.is_empty());
    assert!(
        !documents.lengths_loaded(),
        "a missing required token must gate the full document-length read"
    );
    assert!(!documents.projection_loaded());
}

#[tokio::test]
async fn test_concurrent_stats_and_lengths_initialization() {
    let (index, _counter, _tmpdir) = load_counted_v2_index(100, LanceCache::no_cache()).await;
    let docs = index.partitions[0].docs.modern().unwrap().clone();

    let stats = futures::future::join_all((0..8).map(|_| docs.stats()));
    let views = futures::future::join_all((0..8).map(|_| docs.lengths()));
    let (stats, views) = tokio::join!(stats, views);

    let stats = stats.into_iter().collect::<Result<Vec<_>>>().unwrap();
    assert!(stats.iter().all(|stats| stats.total_tokens == 100));
    let views = views.into_iter().collect::<Result<Vec<_>>>().unwrap();
    let first = &views[0];
    assert!(views.iter().all(|view| Arc::ptr_eq(first, view)));
    assert_eq!(docs.cached_stats().unwrap().total_tokens, 100);
}

#[tokio::test]
async fn test_grouped_posting_lists_read_one_group_per_neighborhood() {
    // Cold-start scoring must not bulk-read the full `0..num_tokens`
    // metadata table. With small-posting grouping (issue #7040), scoring
    // K adjacent cold tokens shares a single group cache entry: one
    // read_range bounded by the group size, independent of the partition's
    // total token count.
    let runtime_group_size = TEST_GROUP_TOKENS.max(1);
    let queried_token_count = runtime_group_size.min(4);
    let queried_tokens = (0..queried_token_count as u32).collect::<Vec<_>>();
    let num_tokens = runtime_group_size
        .saturating_mul(2)
        .max(queried_token_count + 1)
        .min(1024);
    let (mut index, counter, _tmpdir) =
        load_counted_v2_index(num_tokens, LanceCache::no_cache()).await;
    set_test_posting_group_size(&mut index, runtime_group_size as u32);
    let inverted_list = index.partitions[0].inverted_list.clone();
    assert!(
        !inverted_list.is_legacy_layout(),
        "this test only proves the lazy path for v2 indexes",
    );
    assert!(
        matches!(
            &inverted_list.grouping,
            PostingGrouping::SyntheticFixed { .. }
        ),
        "freshly written v2 index should use runtime synthetic groups",
    );

    // This fixture uses a no-op cache, so each call re-reads; that isolates
    // the per-query read shape. Each posting_list call reads exactly its
    // own group — bounded by the group size, never the full token table.
    let metrics = Arc::new(NoOpMetricsCollector);
    for &token_id in &queried_tokens {
        inverted_list
            .posting_list(token_id, false, metrics.as_ref())
            .await
            .unwrap();
    }

    let (start, end) = inverted_list.group_range_for_token(0).unwrap();
    let group_len = (end - start) as usize;
    assert!(
        (queried_tokens.len()..=num_tokens).contains(&group_len),
        "group [{start}, {end}) should cover the queried neighborhood and \
             stay bounded by the {num_tokens}-token table",
    );
    assert_eq!(
        counter.read_range_calls(),
        queried_tokens.len(),
        "each cold token should read exactly its own group, no bulk read",
    );
    assert_eq!(
        counter.metadata_rows_read(),
        queried_tokens.len() * group_len,
        "each query reads one group's metadata rows ({group_len}), not the \
             full {num_tokens}-row table",
    );
}

#[tokio::test]
async fn test_cache_aware_exact_cold_read_uses_one_singleton_group() {
    let cache = LanceCache::with_capacity(1024 * 1024);
    let (mut index, counter, _tmpdir) = load_counted_v2_index(8, cache.clone()).await;
    set_test_posting_group_size(&mut index, 4);
    let inverted_list = index.partitions[0].inverted_list.clone();
    let metrics = LocalMetricsCollector::default();

    let posting = inverted_list
        .posting_list_with_policy(0, false, &metrics, PostingReadPolicy::CacheAwareExact)
        .await
        .unwrap();

    assert_eq!(posting.len(), 1);
    assert_eq!(counter.read_range_calls(), 1);
    assert_eq!(counter.rows_read(), 1);
    assert_eq!(counter.metadata_rows_read(), 1);
    assert_eq!(counter.posting_rows_read(), 1);
    assert_eq!(counter.impact_rows_read(), 1);
    assert_eq!(metrics.index_cache_hits(), 0);
    assert_eq!(metrics.index_cache_misses(), 1);
    assert_eq!(metrics.parts_loaded.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn test_cache_aware_exact_singleton_is_singleflight_and_cached() {
    let cache = LanceCache::with_capacity(1024 * 1024);
    let (mut index, counter, _tmpdir) = load_counted_v2_index(8, cache.clone()).await;
    set_test_posting_group_size(&mut index, 4);
    let inverted_list = index.partitions[0].inverted_list.clone();
    let metrics = Arc::new(LocalMetricsCollector::default());

    let postings = futures::future::join_all((0..8).map(|_| {
        let inverted_list = inverted_list.clone();
        let metrics = metrics.clone();
        async move {
            inverted_list
                .posting_list_with_policy(
                    0,
                    false,
                    metrics.as_ref(),
                    PostingReadPolicy::CacheAwareExact,
                )
                .await
        }
    }))
    .await
    .into_iter()
    .collect::<Result<Vec<_>>>()
    .unwrap();

    assert!(postings.iter().all(|posting| posting.len() == 1));
    assert_eq!(counter.read_range_calls(), 1);
    assert_eq!(counter.rows_read(), 1);
    assert_eq!(metrics.index_cache_misses(), 1);
    assert_eq!(metrics.index_cache_hits(), 7);
    assert_eq!(metrics.parts_loaded.load(Ordering::Relaxed), 1);

    let warm_metrics = LocalMetricsCollector::default();
    inverted_list
        .posting_list_with_policy(0, false, &warm_metrics, PostingReadPolicy::CacheAwareExact)
        .await
        .unwrap();
    assert_eq!(counter.read_range_calls(), 1);
    assert_eq!(warm_metrics.index_cache_hits(), 1);
    assert_eq!(warm_metrics.index_cache_misses(), 0);
    assert_eq!(warm_metrics.parts_loaded.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn test_cache_aware_exact_reuses_prewarmed_read_ahead_group() {
    let cache = LanceCache::with_capacity(1024 * 1024);
    let (mut index, counter, _tmpdir) = load_counted_v2_index(8, cache.clone()).await;
    set_test_posting_group_size(&mut index, 4);
    let inverted_list = index.partitions[0].inverted_list.clone();
    inverted_list.prewarm_posting_lists(false, 1).await.unwrap();
    let calls_after_prewarm = counter.read_range_calls();
    let rows_after_prewarm = counter.rows_read();
    let metrics = LocalMetricsCollector::default();

    let posting = inverted_list
        .posting_list_with_policy(0, false, &metrics, PostingReadPolicy::CacheAwareExact)
        .await
        .unwrap();

    assert_eq!(posting.len(), 1);
    assert_eq!(counter.read_range_calls(), calls_after_prewarm);
    assert_eq!(counter.rows_read(), rows_after_prewarm);
    assert_eq!(metrics.index_cache_hits(), 1);
    assert_eq!(metrics.index_cache_misses(), 0);
    assert_eq!(metrics.parts_loaded.load(Ordering::Relaxed), 0);
}

#[rstest::rstest]
#[case::v2(false, false)]
#[case::v3(true, false)]
#[case::v2_backpressure(false, true)]
#[case::v3_backpressure(true, true)]
#[tokio::test]
async fn test_cache_aware_exact_reuses_nonresident_group(
    #[case] v3: bool,
    #[case] backpressure: bool,
) {
    #[derive(Debug)]
    struct LayeredBackend {
        inner: QuickCacheBackend,
        resident: AtomicBool,
        lower_tier_reads: AtomicUsize,
        backpressure: bool,
        source_group: std::sync::Mutex<Option<std::sync::Weak<dyn std::any::Any + Send + Sync>>>,
        insert_ready: tokio::sync::Notify,
        resume_insert: tokio::sync::Notify,
    }

    #[async_trait]
    impl CacheBackend for LayeredBackend {
        async fn get_resident(&self, key: &InternalCacheKey) -> Option<CacheEntry> {
            if self.resident.load(Ordering::Relaxed) {
                self.inner.get_resident(key).await
            } else {
                None
            }
        }

        async fn get(
            &self,
            key: &InternalCacheKey,
            codec: Option<CacheCodec>,
        ) -> Option<CacheEntry> {
            let entry = self.inner.get(key, codec).await;
            if !self.resident.load(Ordering::Relaxed)
                && entry.as_ref().is_some_and(|entry| {
                    entry
                        .downcast_ref::<PostingListGroup>()
                        .is_some_and(|group| group.len() > 1)
                })
            {
                self.lower_tier_reads.fetch_add(1, Ordering::Relaxed);
                if self.backpressure {
                    *self.source_group.lock().unwrap() =
                        Some(Arc::downgrade(entry.as_ref().unwrap()));
                    // Model a lower-tier read whose promoted group has been
                    // evicted before the singleton can finish spilling.
                    self.inner.clear().await;
                }
            }
            entry
        }

        async fn insert(
            &self,
            key: &InternalCacheKey,
            entry: CacheEntry,
            size_bytes: usize,
            codec: Option<CacheCodec>,
        ) {
            let block = self.backpressure
                && entry
                    .downcast_ref::<PostingListGroup>()
                    .is_some_and(|group| group.len() == 1);
            self.inner.insert(key, entry, size_bytes, codec).await;
            if block {
                self.insert_ready.notify_one();
                self.resume_insert.notified().await;
            }
        }

        async fn get_or_insert<'a>(
            &self,
            key: &InternalCacheKey,
            loader: std::pin::Pin<
                Box<dyn futures::Future<Output = Result<(CacheEntry, usize)>> + Send + 'a>,
            >,
            codec: Option<CacheCodec>,
        ) -> Result<(CacheEntry, bool)> {
            self.inner.get_or_insert(key, loader, codec).await
        }

        async fn clear(&self) {
            self.inner.clear().await;
        }

        async fn num_entries(&self) -> usize {
            self.inner.num_entries().await
        }

        async fn size_bytes(&self) -> usize {
            self.inner.size_bytes().await
        }
    }

    let backend = Arc::new(LayeredBackend {
        inner: QuickCacheBackend::with_capacity(1024 * 1024),
        resident: AtomicBool::new(true),
        lower_tier_reads: AtomicUsize::new(0),
        backpressure,
        source_group: std::sync::Mutex::new(None),
        insert_ready: tokio::sync::Notify::new(),
        resume_insert: tokio::sync::Notify::new(),
    });
    let cache = LanceCache::with_backend(backend.clone());
    let (mut index, counter, _tmpdir) = if v3 {
        load_counted_v3_index(cache.clone()).await
    } else {
        load_counted_v2_index(8, cache.clone()).await
    };
    set_test_posting_group_size(&mut index, 4);
    let inverted_list = index.partitions[0].inverted_list.clone();
    inverted_list.prewarm_posting_lists(false, 1).await.unwrap();
    let calls_before = counter.read_range_calls();
    let rows_before = counter.rows_read();
    backend.resident.store(false, Ordering::Relaxed);

    let request = tokio::spawn({
        let inverted_list = inverted_list.clone();
        async move {
            inverted_list
                .posting_list_with_policy(
                    0,
                    false,
                    &NoOpMetricsCollector,
                    PostingReadPolicy::CacheAwareExact,
                )
                .await
        }
    });
    if backpressure {
        tokio::time::timeout(
            std::time::Duration::from_secs(1),
            backend.insert_ready.notified(),
        )
        .await
        .unwrap();
        assert!(
            backend
                .source_group
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .upgrade()
                .is_none(),
            "the large source group must be released before insertion waits"
        );
        backend.resume_insert.notify_one();
    }
    let posting = request.await.unwrap().unwrap();

    assert_eq!(posting.len(), 1);
    assert_eq!(backend.lower_tier_reads.load(Ordering::Relaxed), 1);
    assert_eq!(counter.read_range_calls(), calls_before);
    assert_eq!(counter.rows_read(), rows_before);

    // A second request must reuse the compact singleton rather than fetching
    // and decoding the larger persistent group again, even with cold RAM.
    let repeated = inverted_list
        .posting_list_with_policy(
            0,
            false,
            &NoOpMetricsCollector,
            PostingReadPolicy::CacheAwareExact,
        )
        .await
        .unwrap();
    assert_eq!(repeated.len(), posting.len());
    assert_eq!(backend.lower_tier_reads.load(Ordering::Relaxed), 1);
    assert_eq!(counter.read_range_calls(), calls_before);
    assert_eq!(counter.rows_read(), rows_before);

    let singleton = inverted_list
        .index_cache
        .get_with_key(&posting_list_group_cache_key(
            0,
            1,
            inverted_list.has_impacts,
        ))
        .await
        .unwrap();
    assert_eq!(singleton.len(), 1);
    assert!(
        singleton.is_packed(),
        "modern singleton cache must preserve packed/compact storage"
    );
    if backpressure {
        return;
    }
    let full = inverted_list
        .index_cache
        .get_with_key(&posting_list_group_cache_key(
            0,
            4,
            inverted_list.has_impacts,
        ))
        .await
        .unwrap();
    // Keeping a slice would pin all unrelated postings after group eviction.
    let blocks = |batch: &RecordBatch| {
        batch
            .column_by_name(POSTING_COL)
            .unwrap()
            .as_list::<i32>()
            .values()
            .as_binary::<i64>()
            .values()
            .data_ptr()
    };
    match (&singleton.storage, &full.storage) {
        (PostingListGroupStorage::Compact(s), PostingListGroupStorage::Compact(f)) => {
            assert_eq!(s.num_slots, 1);
            assert_ne!(s.data.as_ptr(), f.data.as_ptr());
        }
        (PostingListGroupStorage::Packed(s), PostingListGroupStorage::Packed(f)) => {
            assert_eq!(s.batch.num_rows(), 1);
            assert_ne!(blocks(&s.batch), blocks(&f.batch));
        }
        _ => panic!("expected matching packed/compact storage for singleton and full group"),
    }
}

#[tokio::test]
async fn test_cache_aware_exact_prefers_group_after_singleton_then_prewarm() {
    let cache = LanceCache::with_capacity(1024 * 1024);
    let (mut index, counter, _tmpdir) = load_counted_v2_index(8, cache.clone()).await;
    set_test_posting_group_size(&mut index, 4);
    let inverted_list = index.partitions[0].inverted_list.clone();

    inverted_list
        .posting_list_with_policy(
            0,
            false,
            &NoOpMetricsCollector,
            PostingReadPolicy::CacheAwareExact,
        )
        .await
        .unwrap();
    assert_eq!(counter.read_range_calls(), 1);
    assert_eq!(counter.rows_read(), 1);

    inverted_list.prewarm_posting_lists(false, 1).await.unwrap();
    let calls_after_prewarm = counter.read_range_calls();
    let rows_after_prewarm = counter.rows_read();
    assert!(calls_after_prewarm > 1);
    assert!(rows_after_prewarm > 1);

    let metrics = LocalMetricsCollector::default();
    inverted_list
        .posting_list_with_policy(0, false, &metrics, PostingReadPolicy::CacheAwareExact)
        .await
        .unwrap();
    assert_eq!(counter.read_range_calls(), calls_after_prewarm);
    assert_eq!(counter.rows_read(), rows_after_prewarm);
    assert_eq!(metrics.index_cache_hits(), 1);
    assert_eq!(metrics.index_cache_misses(), 0);
}

#[tokio::test]
async fn test_default_posting_read_keeps_read_ahead_group() {
    let cache = LanceCache::with_capacity(1024 * 1024);
    let (mut index, counter, _tmpdir) = load_counted_v2_index(8, cache.clone()).await;
    set_test_posting_group_size(&mut index, 4);
    let inverted_list = index.partitions[0].inverted_list.clone();

    let posting = inverted_list
        .posting_list(0, false, &NoOpMetricsCollector)
        .await
        .unwrap();

    assert_eq!(posting.len(), 1);
    assert_eq!(counter.read_range_calls(), 1);
    assert_eq!(counter.rows_read(), 4);
    assert_eq!(counter.metadata_rows_read(), 4);
    assert_eq!(counter.posting_rows_read(), 4);
    assert_eq!(counter.impact_rows_read(), 4);
}

#[rstest::rstest]
// OR scores same-position expansions as separate postings; AND still merges
// them into one. Both must keep the coalesced group read.
#[case::dense_alternatives_or(4, [0, 0], Operator::Or, 1, 4, 2)]
#[case::dense_alternatives_and(4, [0, 0], Operator::And, 1, 4, 1)]
#[case::sparse_alternatives_or(8, [0, 0], Operator::Or, 1, 8, 2)]
#[case::sparse_alternatives_and(8, [0, 0], Operator::And, 1, 8, 1)]
#[case::dense_terms(4, [0, 1], Operator::Or, 1, 4, 2)]
#[case::sparse_terms(8, [0, 1], Operator::Or, 2, 2, 2)]
#[tokio::test]
async fn test_cache_aware_same_group_expansions_bound_read_amplification(
    #[case] group_size: u32,
    #[case] positions: [u32; 2],
    #[case] operator: Operator,
    #[case] expected_reads: usize,
    #[case] expected_rows: usize,
    #[case] expected_postings: usize,
) {
    let cache = LanceCache::with_capacity(1024 * 1024);
    let (mut index, counter, _tmpdir) = load_counted_v2_index(8, cache.clone()).await;
    set_test_posting_group_size(&mut index, group_size);
    let partition = index.partitions[0].clone();
    let tokens = Tokens::with_positions(
        vec!["t0".to_owned(), "t1".to_owned()],
        positions.to_vec(),
        DocType::Text,
    );
    let scorer = MemBM25Scorer::new(
        8,
        8,
        HashMap::from([("t0".to_owned(), 1), ("t1".to_owned(), 1)]),
    );
    let metrics = LocalMetricsCollector::default();

    let loaded = partition
        .load_posting_lists_with_policy(
            &tokens,
            &FtsSearchParams::new(),
            operator,
            &scorer,
            &metrics,
            PostingLoadOptions::cache_aware_exact(),
        )
        .await
        .unwrap();

    assert_eq!(loaded.postings.len(), expected_postings);
    assert_eq!(counter.read_range_calls(), expected_reads);
    assert_eq!(counter.rows_read(), expected_rows);
    assert_eq!(counter.metadata_rows_read(), expected_rows);
    assert_eq!(counter.posting_rows_read(), expected_rows);
    assert_eq!(counter.impact_rows_read(), expected_rows);
    assert_eq!(metrics.index_cache_misses(), expected_reads);
    assert_eq!(metrics.index_cache_hits(), 2 - expected_reads);
    assert_eq!(metrics.parts_loaded.load(Ordering::Relaxed), expected_reads);
}

#[tokio::test]
async fn test_cache_aware_repeated_token_positions_share_one_singleton() {
    let cache = LanceCache::with_capacity(1024 * 1024);
    let (mut index, counter, _tmpdir) = load_counted_v2_index(8, cache.clone()).await;
    set_test_posting_group_size(&mut index, 4);
    let partition = index.partitions[0].clone();
    let tokens = Tokens::with_positions(
        vec!["t0".to_owned(), "t0".to_owned()],
        vec![0, 1],
        DocType::Text,
    );
    let scorer = MemBM25Scorer::new(8, 8, HashMap::from([("t0".to_owned(), 1)]));
    let metrics = LocalMetricsCollector::default();

    let loaded = partition
        .load_posting_lists_with_policy(
            &tokens,
            &FtsSearchParams::new(),
            Operator::And,
            &scorer,
            &metrics,
            PostingLoadOptions::cache_aware_exact(),
        )
        .await
        .unwrap();

    assert_eq!(loaded.postings.len(), 2);
    assert_eq!(counter.read_range_calls(), 1);
    assert_eq!(counter.rows_read(), 1);
    assert_eq!(metrics.index_cache_misses(), 1);
    assert_eq!(metrics.index_cache_hits(), 1);
    assert_eq!(metrics.parts_loaded.load(Ordering::Relaxed), 1);
}

/// Build a single-partition v2 index where every token's posting list spans
/// `docs_per_token` docs. Runtime grouping packs consecutive token rows
/// into shared cache groups.
async fn load_v2_index_with_grouped_postings(
    num_tokens: usize,
    docs_per_token: usize,
) -> (Arc<InvertedIndex>, Arc<LanceCache>) {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let num_docs = num_tokens * docs_per_token;
    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    for token_id in 0..num_tokens {
        builder.tokens.get_or_add(&format!("t{token_id}"));
        let mut pl = PostingListBuilder::new(false);
        for d in 0..docs_per_token {
            let doc_id = (token_id * docs_per_token + d) as u32;
            pl.add(doc_id, PositionRecorder::Count(1));
        }
        builder.posting_lists.push(pl);
    }
    for doc in 0..num_docs {
        builder.docs.append(doc as u64, 1);
    }
    builder.write(store.as_ref()).await.unwrap();

    let metadata = HashMap::from([
        (
            "partitions".to_owned(),
            serde_json::to_string(&vec![0u64]).unwrap(),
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

    // The inverted list keeps only a `WeakLanceCache`, so the caller must
    // hold this `Arc<LanceCache>` alive for the cache to stay usable.
    let cache = Arc::new(LanceCache::with_capacity(1 << 30));
    let index = InvertedIndex::load(store, None, cache.as_ref())
        .await
        .unwrap();
    (index, cache)
}

/// Packed groups charge their Arrow buffers and contiguous metadata once,
/// avoiding the per-member enum/array object graph of a materialized group.
#[tokio::test]
async fn test_packed_group_deep_size_is_smaller_than_materialized_graph() {
    // Use docs_per_token = 2 so the group exercises multi-doc `Packed` storage
    // (singletons use `Compact` storage, covered by dedicated compact tests).
    let (mut index, _cache) = load_v2_index_with_grouped_postings(512, 2).await;
    set_test_posting_group_size(&mut index, 128);
    let inverted_list = index.partitions[0].inverted_list.clone();
    assert!(!inverted_list.is_legacy_layout(), "expected v2 layout");
    assert!(
        matches!(
            &inverted_list.grouping,
            PostingGrouping::SyntheticFixed { .. }
        ),
        "expected grouped posting lists"
    );

    // Populate the group cache via the same path a query uses.
    inverted_list
        .posting_list(0, false, &NoOpMetricsCollector)
        .await
        .unwrap();
    let (start, end) = inverted_list.group_range_for_token(0).unwrap();
    let group = inverted_list
        .index_cache
        .get_with_key(&posting_list_group_cache_key(
            start,
            end,
            inverted_list.has_impacts,
        ))
        .await
        .unwrap();
    assert!(group.is_packed(), "cold v2 group should use packed storage");
    inverted_list.ensure_metadata_loaded().await.unwrap();

    let mut distinct_buffers = std::collections::HashSet::new();
    let mut materialized = Vec::with_capacity(group.len());
    for slot in 0..group.len() {
        let (max_score, length) = inverted_list.bulk_metadata_for_token(start + slot as u32);
        let posting = group
            .posting_list(slot, max_score, length)
            .unwrap()
            .unwrap();
        let PostingList::Compressed(compressed) = posting else {
            panic!("expected compressed posting lists");
        };
        distinct_buffers.insert(compressed.blocks.values().as_ptr());
        materialized.push(PostingList::Compressed(compressed));
    }
    let posting_count = materialized.len();

    assert!(
        posting_count > 1,
        "default grouping should pack multiple tiny postings into one group"
    );
    assert_eq!(
        distinct_buffers.len(),
        1,
        "read-path postings in a group should share one backing buffer"
    );
    let packed_size = group.deep_size_of();
    let materialized_size = PostingListGroup::new(materialized).deep_size_of();
    assert!(
        packed_size * 4 < materialized_size * 3,
        "packed group deep_size_of {packed_size}B should be at least 25% smaller than the \
             {materialized_size}B materialized graph for {posting_count} postings"
    );
    // Prewarm caches a group per 128 dictionary rows of every partition, and
    // each is resident and charged at its inline size on top of its buffers,
    // so a group keeps only the buffers every posting view reads, not an
    // Arrow array (100+ bytes) per column.
    let inline_size = std::mem::size_of_val(group.as_ref());
    assert!(
        inline_size <= 320,
        "packed group holds {inline_size}B inline"
    );
}

// ===========================================================================
// Regression tests for index-cache size accounting of cached posting lists.

#[tokio::test]
async fn test_packed_group_charges_retained_arrow_allocations() {
    // Use docs_per_token = 2 (still single-block, zero multi-block states) to
    // keep `PackedPostingListGroup` Arrow-allocation accounting covered.
    let (index, _cache) = load_v2_index_with_grouped_postings(16, 2).await;
    let reader = &index.partitions[0].inverted_list;
    reader.prewarm_posting_lists(false, 1).await.unwrap();
    let (start, end) = reader.group_range_for_token(0).unwrap();
    let group = reader
        .index_cache
        .get_with_key(&posting_list_group_cache_key(
            start,
            end,
            reader.has_impacts,
        ))
        .await
        .unwrap();
    let PostingListGroupStorage::Packed(packed) = &group.storage else {
        panic!("expected packed group")
    };
    let arrow_bytes: usize = packed
        .batch
        .columns()
        .iter()
        .map(|array| array.get_array_memory_size())
        .sum();
    // All 16 postings in this fixture are single-block (df=1), so the group
    // retains zero per-token multi-block slabs and only the bounded lazy
    // single-block impact cache capacity when impacts are present.
    assert!(packed.multi_block_states.is_none());
    assert_eq!(packed.first_docs_state_capacity_bytes, 0);
    let expected_single_block_impact_capacity = if reader.has_impacts {
        SingleBlockImpactCache::capacity_bytes(16)
    } else {
        0
    };
    assert_eq!(
        packed.impact_state_capacity_bytes,
        expected_single_block_impact_capacity
    );
    let expected = std::mem::size_of::<PostingListGroup>()
        + arrow_bytes
        + expected_single_block_impact_capacity;
    assert_eq!(group.as_ref().deep_size_of(), expected);
}

#[tokio::test]
async fn test_packed_group_multi_block_charges_warmed_keyed_bounds_independently() {
    use super::super::cache::PackedMultiBlockStates;
    use crate::scalar::inverted::impact::ImpactScoreCache;
    use std::mem::size_of;
    use std::sync::OnceLock;

    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    builder.tokens.get_or_add("multi");
    for i in 0..3 {
        builder.tokens.get_or_add(&format!("rare_{i}"));
    }
    for _ in 0..4 {
        builder.posting_lists.push(PostingListBuilder::new(false));
    }
    let multi_docs = LEGACY_BLOCK_SIZE as u32 + 10;
    for doc_id in 0..multi_docs {
        builder.posting_lists[0].add(doc_id, PositionRecorder::Count((doc_id % 4) + 1));
        builder.docs.append(2000 + doc_id as u64, (doc_id % 11) + 1);
    }
    for i in 0..3u32 {
        builder.posting_lists[i as usize + 1].add(i, PositionRecorder::Count(1));
        builder.posting_lists[i as usize + 1].add(i + 10, PositionRecorder::Count(1));
    }
    builder.write(store.as_ref()).await.unwrap();

    let reader = store.open_index_file(&posting_file_path(0)).await.unwrap();
    let cache = LanceCache::with_capacity(1 << 20);
    let mut posting_reader = PostingListReader::try_new(reader, &cache).await.unwrap();
    posting_reader.modern_num_docs = Some(multi_docs as usize);
    posting_reader
        .prewarm_posting_lists(false, 1)
        .await
        .unwrap();

    let (start, end) = posting_reader.group_range_for_token(0).unwrap();
    let group = posting_reader
        .index_cache
        .get_with_key(&posting_list_group_cache_key(
            start,
            end,
            posting_reader.has_impacts,
        ))
        .await
        .unwrap();
    let PostingListGroupStorage::Packed(packed) = &group.storage else {
        panic!("expected packed group");
    };
    let multi = packed
        .multi_block_states
        .as_ref()
        .expect("mixed group must allocate multi_block_states for the 2-block slot");
    assert_eq!(multi.slots.as_ref(), &[0]);
    assert!(multi.first_docs[0].get().is_none());
    assert!(multi.impacts.as_ref().unwrap()[0].get().is_none());

    // Warm both first_docs and keyed ImpactBounds on the multi-block slot.
    let (max_score, length) = posting_reader.bulk_metadata_for_token(0);
    let PostingList::Compressed(posting) =
        group.posting_list(0, max_score, length).unwrap().unwrap()
    else {
        panic!("expected compressed posting");
    };
    assert_eq!(posting.block_first_docs().len(), 2);
    let impacts = posting.impacts.as_ref().expect("modern group has impacts");
    let scorer = MemBM25Scorer::new(
        10_000,
        multi_docs as usize,
        HashMap::from([(String::from("multi"), multi_docs as usize)]),
    );
    let mut score_cache = ImpactScoreCache::default();
    let bound = impacts.global_max_doc_weight_cached(&scorer, &mut score_cache);
    assert!(bound.is_finite() && bound > 0.0);

    // Independently derive expected capacity charges (1 multi-block slot with
    // 2 posting blocks -> 3 impact entries; 3 single-block slots share one
    // bounded lazy SingleBlockImpactCache of capacity 3).
    let expected_first_docs_capacity = 2 * size_of::<usize>()
        + size_of::<PackedMultiBlockStates>()
        + size_of::<u32>()
        + 2 * size_of::<usize>()
        + size_of::<OnceLock<Box<[u32]>>>()
        + 2 * size_of::<u32>();
    let expected_impact_capacity = size_of::<OnceLock<ImpactSkipData>>()
        + ImpactSkipData::derived_cache_bytes_for_entries(3)
        + SingleBlockImpactCache::capacity_bytes(3);
    assert!(
        !packed
            .single_block_impact_cache
            .as_ref()
            .expect("mixed group with single-block slots has bounded cache")
            .is_initialized(),
        "prewarm must not eagerly allocate the single-block impact cache"
    );
    let arrow_bytes: usize = packed
        .batch
        .columns()
        .iter()
        .map(|array| array.get_array_memory_size())
        .sum();
    assert_eq!(
        packed.first_docs_state_capacity_bytes,
        expected_first_docs_capacity
    );
    assert_eq!(packed.impact_state_capacity_bytes, expected_impact_capacity);
    assert_eq!(
        group.as_ref().deep_size_of(),
        size_of::<PostingListGroup>()
            + arrow_bytes
            + expected_first_docs_capacity
            + expected_impact_capacity
    );

    // CacheCodec roundtrip must reconstruct identical compact multi-block accounting.
    let codec = lance_core::cache::CacheCodec::from_impl::<PostingListGroup>();
    let mut encoded = Vec::new();
    let any_group: Arc<dyn std::any::Any + Send + Sync> = group.clone();
    codec.serialize(&any_group, &mut encoded).unwrap();
    let restored = codec
        .deserialize(&bytes::Bytes::from(encoded))
        .hit()
        .unwrap()
        .downcast::<PostingListGroup>()
        .unwrap();
    let PostingListGroupStorage::Packed(restored_packed) = &restored.storage else {
        panic!("expected packed restored group");
    };
    assert_eq!(
        restored_packed
            .multi_block_states
            .as_ref()
            .unwrap()
            .slots
            .as_ref(),
        &[0]
    );
    assert_eq!(
        restored_packed.first_docs_state_capacity_bytes,
        expected_first_docs_capacity
    );
    assert_eq!(
        restored_packed.impact_state_capacity_bytes,
        expected_impact_capacity
    );
    let mut ctx = lance_core::deepsize::Context::new();
    let restored_arrow_bytes: usize = restored_packed
        .batch
        .columns()
        .iter()
        .map(|array| super::super::cache::retained_cache_bytes(array.as_ref(), &mut ctx))
        .sum();
    assert_eq!(
        restored.as_ref().deep_size_of(),
        size_of::<PostingListGroup>()
            + restored_arrow_bytes
            + expected_first_docs_capacity
            + expected_impact_capacity
    );
}

#[test]
fn test_packed_group_deduplicates_shared_buffer_capacity() {
    let mut builder = ListBuilder::new(LargeBinaryBuilder::new());
    for _ in 0..4 {
        builder.values().append_value([1u8; 256]);
        builder.append(true);
    }
    let full = builder.finish();
    let first = full.slice(0, 1);
    let second = full.slice(2, 1);
    let mut context = lance_core::deepsize::Context::new();
    let first_bytes = super::super::cache::retained_cache_bytes(&first, &mut context);
    let second_bytes = super::super::cache::retained_cache_bytes(&second, &mut context);
    assert_eq!(first_bytes, first.get_array_memory_size());
    assert_eq!(second_bytes, std::mem::size_of::<ListArray>());
}
//
// A cached posting list is a *slice* of a buffer read for a whole posting-list
// group, so its `DeepSizeOf` impl must charge only the bytes the slice
// references, not the full shared backing buffer. These lock that in: each
// builds an array that references a small slice of a much larger buffer and
// asserts `deep_size_of()` tracks the slice, not the buffer.
// ===========================================================================

/// Build a `List<Int32>` of `num_sublists` x `ints_per_sublist`, then return
/// the slice `[off, off + len)`. The returned array shares the full backing
/// buffers, so `values().get_buffer_memory_size()` still reports the whole
/// thing — the slicing-unaware over-count the fix targets.
fn sliced_int32_list(
    num_sublists: usize,
    ints_per_sublist: usize,
    off: usize,
    len: usize,
) -> ListArray {
    let mut builder = ListBuilder::new(Int32Builder::new());
    for s in 0..num_sublists {
        for i in 0..ints_per_sublist {
            builder
                .values()
                .append_value((s * ints_per_sublist + i) as i32);
        }
        builder.append(true);
    }
    builder.finish().slice(off, len)
}

#[test]
fn test_compressed_posting_deep_size_counts_only_referenced_blocks_slice() {
    const ELEM_BYTES: usize = 256;
    const TOTAL_ELEMS: usize = 64;
    const SLICE_OFF: usize = 10;
    const SLICE_LEN: usize = 2;

    let mut builder = LargeBinaryBuilder::new();
    for _ in 0..TOTAL_ELEMS {
        builder.append_value(vec![7u8; ELEM_BYTES]);
    }
    let full = builder.finish();
    let blocks = full.slice(SLICE_OFF, SLICE_LEN);

    let posting = CompressedPostingList::new(
        blocks,
        1.0,
        SLICE_LEN as u32,
        PostingTailCodec::Fixed32,
        LEGACY_BLOCK_SIZE,
        None,
        None,
    );

    let full_backing = full.get_buffer_memory_size();
    let slice_bytes = SLICE_LEN * ELEM_BYTES;
    let reported = posting.deep_size_of();

    assert!(
        reported < full_backing / 4,
        "deep_size_of {reported}B must not count the {full_backing}B shared buffer"
    );
    assert!(
        reported <= slice_bytes * 2,
        "deep_size_of {reported}B should track the ~{slice_bytes}B referenced slice"
    );
}

#[test]
fn test_plain_posting_deep_size_counts_only_referenced_positions_slice() {
    const SUBLISTS: usize = 64;
    const INTS: usize = 64;
    const SLICE_LEN: usize = 2;

    let positions = sliced_int32_list(SUBLISTS, INTS, 10, SLICE_LEN);
    let row_ids = ScalarBuffer::from(vec![0u64, 1]);
    let frequencies = ScalarBuffer::from(vec![1.0f32, 1.0]);
    let posting = PlainPostingList::new(row_ids, frequencies, Some(1.0), Some(positions.clone()));

    let full_backing = positions.values().get_buffer_memory_size();
    let slice_bytes = SLICE_LEN * INTS * std::mem::size_of::<i32>();
    let reported = posting.deep_size_of();

    assert!(
        reported < full_backing / 4,
        "deep_size_of {reported}B must not count the {full_backing}B shared positions buffer"
    );
    assert!(
        reported <= slice_bytes * 2 + 64,
        "deep_size_of {reported}B should track the ~{slice_bytes}B referenced slice"
    );
}

#[test]
fn test_legacy_per_doc_positions_deep_size_counts_only_referenced_slice() {
    const SUBLISTS: usize = 64;
    const INTS: usize = 64;
    const SLICE_LEN: usize = 2;

    let positions = sliced_int32_list(SUBLISTS, INTS, 10, SLICE_LEN);
    let full_backing = positions.values().get_buffer_memory_size();
    let slice_bytes = SLICE_LEN * INTS * std::mem::size_of::<i32>();

    let storage = CompressedPositionStorage::LegacyPerDoc(positions);
    let reported = storage.deep_size_of();
    assert!(
        reported < full_backing / 4,
        "CompressedPositionStorage deep_size_of {reported}B must not count the \
             {full_backing}B shared buffer"
    );
    assert!(
        reported <= slice_bytes * 2 + 64,
        "deep_size_of {reported}B should track the ~{slice_bytes}B referenced slice"
    );

    // The `Positions` cache wrapper must report the same slice-aware size.
    let wrapped = Positions::new(storage).deep_size_of();
    assert!(
        wrapped < full_backing / 4,
        "Positions deep_size_of {wrapped}B must not count the {full_backing}B shared buffer"
    );
}

#[rstest::rstest]
#[case::tokens_10(10)]
#[case::tokens_1000(1000)]
#[tokio::test]
async fn test_scan_term_statistics_read_only_target_lengths(#[case] num_tokens: usize) {
    let (index, counter, _tmpdir) = load_counted_v2_index(num_tokens, LanceCache::no_cache()).await;
    counter.docs_opened.store(0, Ordering::Relaxed);
    let frequencies = read_inverted_term_frequencies(
        index.live_store().unwrap().as_ref(),
        &["t0", "T0", "absent"],
    )
    .await
    .unwrap();
    assert_eq!(frequencies, [Some(1), Some(0), Some(0)]);
    assert_eq!(counter.read_range_calls(), 1);
    assert_eq!(counter.rows_read(), 1);
    assert_eq!(counter.metadata_rows_read(), 1);
    assert_eq!(counter.posting_rows_read(), 0);
    assert_eq!(counter.docs_opened.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn test_vocabulary_diagnostic_reads_lengths_not_documents_or_postings() {
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};
    let (index, counter, _tmpdir) = load_counted_v2_index(1000, LanceCache::no_cache()).await;
    counter.docs_opened.store(0, Ordering::Relaxed);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    let consume = async {
        let mut rows = 0;
        while let Some(batch) = rx.recv().await {
            let batch: DataFusionResult<RecordBatch> = batch;
            rows += batch.unwrap().num_rows();
        }
        rows
    };
    let produce = async {
        visit_inverted_term_frequencies(index.live_store().unwrap().as_ref(), &pool, &tx)
            .await
            .unwrap();
        drop(tx);
    };
    let ((), count) = tokio::join!(produce, consume);
    assert_eq!(count, 1000);
    assert_eq!(counter.metadata_rows_read(), 1000);
    assert_eq!(counter.posting_rows_read(), 0);
    assert_eq!(counter.docs_opened.load(Ordering::Relaxed), 0);
    assert!(counter.read_range_calls() < 10);
    assert_eq!(pool.reserved(), 0);
    // The compact length table alone needs 4 KiB. A caller with a smaller
    // budget must fail before reading it, not allocate outside the pool.
    let small_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(256));
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    assert!(
        visit_inverted_term_frequencies(index.live_store().unwrap().as_ref(), &small_pool, &tx)
            .await
            .is_err()
    );
    drop(tx);
    assert!(rx.recv().await.is_none());
    assert_eq!(counter.metadata_rows_read(), 1000);
    assert_eq!(small_pool.reserved(), 0);
}

#[rstest::rstest]
#[case::empty(true)]
#[case::multiple_partitions(false)]
#[tokio::test]
async fn test_scan_corpus_statistics_stream_partition_union(#[case] is_empty: bool) {
    let directory = TempObjDir::default();
    let store = LanceIndexStore::new(
        Storage::local().into(),
        directory.clone(),
        Arc::new(LanceCache::no_cache()),
    );
    let format = TokenSetFormat::default();
    let partitions = [
        (1, vec![2], vec!["shared"], vec![vec![(0, 2)]]),
        (
            2,
            vec![2, 1],
            vec!["other", "shared"],
            vec![vec![(0, 1), (1, 1)], vec![(0, 1)]],
        ),
    ];
    let partitions = partitions.into_iter().filter(|_| !is_empty);
    let mut ids = Vec::new();
    for (id, docs, tokens, postings) in partitions {
        ids.push(id);
        let mut builder = InnerBuilder::new(id, false, format);
        for (row, len) in docs.into_iter().enumerate() {
            builder.docs.append(row as u64, len);
        }
        for (token, docs) in tokens.into_iter().zip(postings) {
            builder.tokens.get_or_add(token);
            let mut list = PostingListBuilder::new(false);
            for (doc, count) in docs {
                list.add(doc, PositionRecorder::Count(count));
            }
            builder.posting_lists.push(list);
        }
        builder.write(&store).await.unwrap();
    }
    let mut writer = store
        .new_index_file(METADATA_FILE, Arc::new(Schema::empty()))
        .await
        .unwrap();
    writer
        .finish_with_metadata(HashMap::from([
            (
                "partitions".to_owned(),
                serde_json::to_string(&ids).unwrap(),
            ),
            (
                "params".to_owned(),
                serde_json::to_string(&InvertedIndexParams::default()).unwrap(),
            ),
            (TOKEN_SET_FORMAT_KEY.to_owned(), format.to_string()),
        ]))
        .await
        .unwrap();

    let corpus = read_inverted_scan_summary(&store).await.unwrap();
    if is_empty {
        assert_eq!(corpus.num_documents, 0);
        assert_eq!(corpus.vocab_size, Some(0));
        assert_eq!(corpus.total_postings, Some(0));
        assert_eq!(corpus.avg_document_length, None);
        let frequencies = read_inverted_term_frequencies(&store, &["missing"])
            .await
            .unwrap();
        assert_eq!(frequencies, [Some(0)]);
        use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1 << 20));
        let (tx, mut rx) = tokio::sync::mpsc::channel(1);
        visit_inverted_term_frequencies(&store, &pool, &tx)
            .await
            .unwrap();
        drop(tx);
        assert!(rx.recv().await.is_none());
        return;
    }
    assert_eq!(corpus.document_granularity, Some(DocumentGranularity::Row));
    assert_eq!(corpus.num_documents, 3);
    assert_eq!(corpus.vocab_size, Some(2));
    assert_eq!(corpus.total_postings, Some(4));
    assert_eq!(corpus.avg_document_length, Some(5.0 / 3.0));
    let frequencies = read_inverted_term_frequencies(&store, &["other", "shared", "missing"])
        .await
        .unwrap();
    assert_eq!(frequencies, [Some(2), Some(2), Some(0)]);
}

#[derive(Debug, Default)]
struct LifecycleRecorder {
    requests: std::sync::atomic::AtomicU64,
    iops: std::sync::atomic::AtomicU64,
    bytes_read: std::sync::atomic::AtomicU64,
    started: std::sync::atomic::AtomicU64,
    completed: std::sync::atomic::AtomicU64,
}

impl lance_core::utils::io_stats::IoStatsRecorder for LifecycleRecorder {
    fn record_request(&self, ranges: &[std::ops::Range<u64>]) {
        self.requests.fetch_add(1, Ordering::Relaxed);
        self.iops.fetch_add(ranges.len() as u64, Ordering::Relaxed);
        self.bytes_read.fetch_add(
            ranges.iter().map(|r| r.end - r.start).sum(),
            Ordering::Relaxed,
        );
    }

    fn records_read_lifecycle(&self) -> bool {
        true
    }

    fn record_read_started(&self, _queue_time: std::time::Duration) {
        self.started.fetch_add(1, Ordering::Relaxed);
    }

    fn record_read_completed(&self, _read_time: std::time::Duration) {
        self.completed.fetch_add(1, Ordering::Relaxed);
    }
}

struct IoMetricsCollector {
    io: lance_io::scheduler::IoStats,
    local: LocalMetricsCollector,
}

impl IoMetricsCollector {
    fn with_recorder(recorder: Arc<LifecycleRecorder>) -> Self {
        Self {
            io: lance_io::scheduler::IoStats::with_recorder(recorder),
            local: LocalMetricsCollector::default(),
        }
    }
}

impl MetricsCollector for IoMetricsCollector {
    fn record_parts_loaded(&self, num_parts: usize) {
        self.local.record_parts_loaded(num_parts);
    }
    fn record_index_loads(&self, num_indexes: usize) {
        self.local.record_index_loads(num_indexes);
    }
    fn record_comparisons(&self, num_comparisons: usize) {
        self.local.record_comparisons(num_comparisons);
    }
    fn record_index_cache_hits(&self, num_hits: usize) {
        self.local.record_index_cache_hits(num_hits);
    }
    fn record_index_cache_misses(&self, num_misses: usize) {
        self.local.record_index_cache_misses(num_misses);
    }
    fn io_stats(&self) -> Option<lance_io::scheduler::IoStats> {
        Some(self.io.clone())
    }
}

#[tokio::test]
async fn test_posting_list_reader_concurrent_queries_and_prewarm_isolate_io_stats() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    // Build a v2 inverted index with positions so posting, metadata, and
    // position reads all go through `CurrentIndexReader`.
    let mut builder = InnerBuilder::new(0, true, TokenSetFormat::default());
    for token_idx in 0..8usize {
        builder.tokens.get_or_add(&format!("tok_{token_idx}"));
        let mut pl = PostingListBuilder::new(true);
        // Vary posting counts so different tokens read different payload sizes.
        let doc_count = (token_idx + 1) * 4;
        for doc_id in 0..doc_count {
            pl.add(
                doc_id as u32,
                PositionRecorder::Position(smallvec::smallvec![doc_id as u32, (doc_id * 2) as u32]),
            );
        }
        builder.posting_lists.push(pl);
    }
    for doc_id in 0..32u64 {
        builder.docs.append(doc_id, 16);
    }
    builder.write(store.as_ref()).await.unwrap();

    let posting_reader_handle = store.open_index_file(&posting_file_path(0)).await.unwrap();
    // Use `LanceCache::no_cache()` so concurrent queries against the exact same
    // shared `PostingListReader` all hit storage and exercise per-query
    // `IoStatsRecorder` isolation without cache singleflight sharing.
    let no_cache = LanceCache::no_cache();
    let shared_reader = PostingListReader::try_new(posting_reader_handle.clone(), &no_cache)
        .await
        .unwrap();

    // Capture exact single-query baselines for A, B, and C against the exact same
    // uncached initial state so concurrent execution can assert zero bleed.
    let base_a = IoMetricsCollector::with_recorder(Arc::new(LifecycleRecorder::default()));
    assert_eq!(
        shared_reader
            .posting_list(0, true, &base_a)
            .await
            .unwrap()
            .len(),
        4
    );
    let expect_a = base_a.io.snapshot();

    let base_b = IoMetricsCollector::with_recorder(Arc::new(LifecycleRecorder::default()));
    assert_eq!(
        shared_reader
            .posting_lens_for_tokens(&[1, 2], Some(&base_b as &dyn MetricsCollector))
            .await
            .unwrap(),
        vec![8, 12]
    );
    let expect_b = base_b.io.snapshot();

    let base_c = IoMetricsCollector::with_recorder(Arc::new(LifecycleRecorder::default()));
    assert_eq!(
        shared_reader
            .posting_list(4, true, &base_c)
            .await
            .unwrap()
            .len(),
        20
    );
    let expect_c = base_c.io.snapshot();

    let rec_a = Arc::new(LifecycleRecorder::default());
    let rec_b = Arc::new(LifecycleRecorder::default());
    let metrics_a = IoMetricsCollector::with_recorder(rec_a.clone());
    let metrics_b = IoMetricsCollector::with_recorder(rec_b.clone());

    let (posting_a, lens_b, posting_untracked) = tokio::join!(
        shared_reader.posting_list(0, true, &metrics_a),
        shared_reader.posting_lens_for_tokens(&[1, 2], Some(&metrics_b as &dyn MetricsCollector)),
        shared_reader.posting_list(7, true, &NoOpMetricsCollector),
    );
    assert_eq!(posting_a.unwrap().len(), 4);
    assert_eq!(lens_b.unwrap(), vec![8, 12]);
    assert_eq!(posting_untracked.unwrap().len(), 32);

    let snap_a = metrics_a.io.snapshot();
    let snap_b = metrics_b.io.snapshot();
    assert_eq!(snap_a.requests, expect_a.requests);
    assert_eq!(snap_a.iops, expect_a.iops);
    assert_eq!(snap_a.bytes_read, expect_a.bytes_read);
    assert_eq!(rec_a.requests.load(Ordering::Relaxed), expect_a.requests);
    assert_eq!(rec_a.iops.load(Ordering::Relaxed), expect_a.iops);
    assert_eq!(
        rec_a.bytes_read.load(Ordering::Relaxed),
        expect_a.bytes_read
    );
    assert!(rec_a.started.load(Ordering::Relaxed) > 0);
    assert_eq!(
        rec_a.started.load(Ordering::Relaxed),
        rec_a.completed.load(Ordering::Relaxed)
    );

    assert_eq!(snap_b.requests, expect_b.requests);
    assert_eq!(snap_b.iops, expect_b.iops);
    assert_eq!(snap_b.bytes_read, expect_b.bytes_read);
    assert_eq!(rec_b.requests.load(Ordering::Relaxed), expect_b.requests);
    assert_eq!(rec_b.iops.load(Ordering::Relaxed), expect_b.iops);
    assert_eq!(
        rec_b.bytes_read.load(Ordering::Relaxed),
        expect_b.bytes_read
    );
    assert!(rec_b.started.load(Ordering::Relaxed) > 0);
    assert_eq!(
        rec_b.started.load(Ordering::Relaxed),
        rec_b.completed.load(Ordering::Relaxed)
    );
    assert_ne!(snap_a.bytes_read, snap_b.bytes_read);

    // Prewarm on a reader sharing the exact same underlying `CurrentIndexReader`
    // concurrently with a foreground query on `shared_reader`: prewarm I/O must
    // not leak into Query C (exact match against standalone baseline C).
    let warm_cache = LanceCache::with_capacity(4 * 1024 * 1024);
    let warm_reader = PostingListReader::try_new(posting_reader_handle, &warm_cache)
        .await
        .unwrap();
    let rec_c = Arc::new(LifecycleRecorder::default());
    let metrics_c = IoMetricsCollector::with_recorder(rec_c.clone());
    let (prewarm_res, query_c_res) = tokio::join!(
        warm_reader.prewarm_posting_lists(true, 2),
        shared_reader.posting_list(4, true, &metrics_c),
    );
    prewarm_res.unwrap();
    assert_eq!(query_c_res.unwrap().len(), 20);

    let snap_c = metrics_c.io.snapshot();
    assert_eq!(snap_c.requests, expect_c.requests);
    assert_eq!(snap_c.iops, expect_c.iops);
    assert_eq!(snap_c.bytes_read, expect_c.bytes_read);
    assert_eq!(rec_c.requests.load(Ordering::Relaxed), expect_c.requests);
    assert_eq!(rec_c.iops.load(Ordering::Relaxed), expect_c.iops);
    assert_eq!(
        rec_c.bytes_read.load(Ordering::Relaxed),
        expect_c.bytes_read
    );

    // Prewarm on `shared_reader` itself also must not mutate prior query recorders.
    shared_reader.prewarm_posting_lists(true, 2).await.unwrap();
    assert_eq!(metrics_a.io.snapshot().bytes_read, expect_a.bytes_read);
    assert_eq!(metrics_b.io.snapshot().bytes_read, expect_b.bytes_read);
    assert_eq!(metrics_c.io.snapshot().bytes_read, expect_c.bytes_read);

    // Deferred `PostingReader` with cold metadata cache: the FIRST query must include
    // the cold file-open metadata I/O, while a second identical query on the now-cached
    // unbound handle records only its own posting read (strictly fewer bytes) and does
    // not mutate Query D1's recorder.
    let deferred_reader = shared_reader
        .with_store_and_cache(store.clone(), posting_file_path(0), Some(&no_cache))
        .unwrap();
    let rec_d1 = Arc::new(LifecycleRecorder::default());
    let metrics_d1 = IoMetricsCollector::with_recorder(rec_d1.clone());
    assert_eq!(
        deferred_reader
            .posting_list(5, true, &metrics_d1)
            .await
            .unwrap()
            .len(),
        24
    );
    let snap_d1 = metrics_d1.io.snapshot();
    assert_eq!(
        rec_d1.bytes_read.load(Ordering::Relaxed),
        snap_d1.bytes_read
    );

    let rec_d2 = Arc::new(LifecycleRecorder::default());
    let metrics_d2 = IoMetricsCollector::with_recorder(rec_d2.clone());
    assert_eq!(
        deferred_reader
            .posting_list(5, true, &metrics_d2)
            .await
            .unwrap()
            .len(),
        24
    );
    let snap_d2 = metrics_d2.io.snapshot();
    assert_eq!(
        rec_d2.bytes_read.load(Ordering::Relaxed),
        snap_d2.bytes_read
    );
    assert!(
        snap_d1.bytes_read > snap_d2.bytes_read,
        "first deferred query should include cold metadata open I/O: first={}, second={}",
        snap_d1.bytes_read,
        snap_d2.bytes_read
    );
    assert_eq!(
        metrics_d1.io.snapshot().bytes_read,
        snap_d1.bytes_read,
        "second query must not leak I/O into the first query's open recorder"
    );

    let untracked = deferred_reader.reader.for_query(None).await.unwrap();
    let posting = untracked
        .read_range(6..7, Some(&[POSTING_COL]))
        .await
        .unwrap();
    assert_eq!(posting.num_rows(), 1);
    assert_eq!(metrics_d1.io.snapshot().iops, snap_d1.iops);
    assert_eq!(metrics_d2.io.snapshot().iops, snap_d2.iops);

    // A query served from `warm_reader`'s prewarmed cache records zero I/O.
    let rec_warm = Arc::new(LifecycleRecorder::default());
    let metrics_warm = IoMetricsCollector::with_recorder(rec_warm.clone());
    let cached = warm_reader
        .posting_list(0, true, &metrics_warm)
        .await
        .unwrap();
    assert_eq!(cached.len(), 4);
    assert_eq!(metrics_warm.io.snapshot().bytes_read, 0);
    assert_eq!(metrics_warm.io.snapshot().iops, 0);
    assert_eq!(rec_warm.bytes_read.load(Ordering::Relaxed), 0);
    assert_eq!(rec_warm.started.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn test_bm25_and_tokens_contains_attribute_cold_document_and_posting_io() {
    use crate::scalar::inverted::InvertedIndexParams;
    use crate::scalar::inverted::document_tokenizer::DocType;
    use crate::scalar::inverted::index::InvertedIndex;
    use crate::scalar::{ScalarIndex, TokenQuery};

    let tempdir = lance_core::utils::tempfile::TempDir::default();
    let (storage, base_path) = Storage::from_uri(&tempdir.path_str()).await.unwrap();
    let store = Arc::new(LanceIndexStore::new(
        storage.clone(),
        base_path,
        Arc::new(LanceCache::no_cache()),
    ));

    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    let tok_id = builder.tokens.get_or_add("alpha");
    assert_eq!(tok_id, 0);
    let mut pl = PostingListBuilder::new(false);
    for doc_id in 0..16u32 {
        pl.add(doc_id, PositionRecorder::Count(1));
    }
    builder.posting_lists.push(pl);
    for doc_id in 0..16u64 {
        builder.docs.append(doc_id, 8);
    }
    builder.write(store.as_ref()).await.unwrap();

    // Write minimal index metadata so `InvertedIndex::load` opens the partition.
    let metadata = HashMap::from([
        (
            "partitions".to_owned(),
            serde_json::to_string(&vec![0u64]).unwrap(),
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
    let mut meta_writer = store
        .new_index_file(METADATA_FILE, Arc::new(arrow_schema::Schema::empty()))
        .await
        .unwrap();
    meta_writer.finish_with_metadata(metadata).await.unwrap();

    // 1. Warm postings AND document lengths, leaving ONLY `_rowaddr` cold:
    //    an unfiltered BM25 query (`DocVisibility::All`) resolves row addresses
    //    in `resolve_deferred_modern_candidates` and must attribute 100% of
    //    those cold address-column bytes to the query recorder.
    let addr_cache = LanceCache::with_capacity(4 * 1024 * 1024);
    let addr_index = InvertedIndex::load(store.clone(), None, &addr_cache)
        .await
        .unwrap();
    addr_index.partitions[0]
        .inverted_list
        .prewarm_posting_lists(false, 2)
        .await
        .unwrap();
    let _ = addr_index.partitions[0]
        .docs
        .modern()
        .unwrap()
        .lengths()
        .await
        .unwrap();
    assert!(
        addr_index.partitions[0]
            .docs
            .modern()
            .unwrap()
            .cached_lengths()
            .is_some(),
        "lengths must already be resident before testing cold row-address resolution"
    );
    assert!(
        !addr_index.partitions[0]
            .docs
            .modern()
            .unwrap()
            .projection_resident(),
        "row addresses must remain cold before the foreground query"
    );

    let sched_before_addrs = store.scheduler_stats();
    let _ = storage.io_stats_incremental();
    let rec_cold_addrs = Arc::new(LifecycleRecorder::default());
    let metrics_cold_addrs = Arc::new(IoMetricsCollector::with_recorder(rec_cold_addrs.clone()));
    let (doc_ids, _) = addr_index
        .bm25_search(
            Arc::new(Tokens::new(vec!["alpha".to_string()], DocType::Text)),
            Arc::new(FtsSearchParams::new()),
            Operator::And,
            Arc::new(NoFilter),
            metrics_cold_addrs.clone(),
            None,
        )
        .await
        .unwrap();
    let sched_after_addrs = store.scheduler_stats();
    let sched_delta_addrs = sched_after_addrs.bytes_read - sched_before_addrs.bytes_read;
    let store_delta_addrs = storage.io_stats_incremental();
    assert_eq!(doc_ids.len(), 16);
    assert!(
        sched_delta_addrs > 0,
        "cold row-address resolution must issue scheduler reads (store_delta={:?})",
        store_delta_addrs
    );
    assert_eq!(
        rec_cold_addrs.bytes_read.load(Ordering::Relaxed),
        sched_delta_addrs,
        "cold row-address bytes must match scheduler delta (store_delta={:?}, rec={:?})",
        store_delta_addrs,
        rec_cold_addrs
    );
    assert_eq!(
        metrics_cold_addrs.io.snapshot().bytes_read,
        sched_delta_addrs
    );

    // 2. Warm postings ONLY while leaving `docs.lance` (lengths & row IDs) cold:
    //    a BM25 query must attribute all cold document-column reads to its recorder.
    let cache = LanceCache::with_capacity(4 * 1024 * 1024);
    let index = InvertedIndex::load(store.clone(), None, &cache)
        .await
        .unwrap();
    index.partitions[0]
        .inverted_list
        .prewarm_posting_lists(false, 2)
        .await
        .unwrap();
    assert!(
        index.partitions[0]
            .docs
            .modern()
            .unwrap()
            .cached_lengths()
            .is_none(),
        "lengths must remain cold before the foreground query"
    );

    let sched_before_docs = store.scheduler_stats();
    let rec_cold_docs = Arc::new(LifecycleRecorder::default());
    let metrics_cold_docs = Arc::new(IoMetricsCollector::with_recorder(rec_cold_docs.clone()));
    let (doc_ids, _) = index
        .bm25_search(
            Arc::new(Tokens::new(vec!["alpha".to_string()], DocType::Text)),
            Arc::new(FtsSearchParams::new()),
            Operator::And,
            Arc::new(NoFilter),
            metrics_cold_docs.clone(),
            None,
        )
        .await
        .unwrap();
    let sched_delta_docs = store.scheduler_stats().bytes_read - sched_before_docs.bytes_read;
    assert_eq!(doc_ids.len(), 16);
    assert!(sched_delta_docs > 0);
    assert_eq!(
        rec_cold_docs.bytes_read.load(Ordering::Relaxed),
        sched_delta_docs,
        "cold document lengths/row-id reads must match scheduler delta"
    );

    // 3. `ScalarIndex::search` (`TokenQuery::TokensContains`) must forward both
    //    IO stats and index metrics to the caller's collector instead of dropping them.
    let cold_cache = LanceCache::no_cache();
    let cold_index = InvertedIndex::load(store.clone(), None, &cold_cache)
        .await
        .unwrap();
    let sched_before_contains = store.scheduler_stats();
    let rec_contains = Arc::new(LifecycleRecorder::default());
    let metrics_contains = IoMetricsCollector::with_recorder(rec_contains.clone());
    let res = cold_index
        .search(
            &TokenQuery::TokensContains("alpha".to_string()),
            &metrics_contains,
        )
        .await
        .unwrap();
    let sched_delta_contains =
        store.scheduler_stats().bytes_read - sched_before_contains.bytes_read;
    assert_eq!(res.row_addrs().len(), Some(16));
    assert!(sched_delta_contains > 0);
    assert_eq!(
        rec_contains.bytes_read.load(Ordering::Relaxed),
        sched_delta_contains,
        "TokensContains must forward all per-query IO bytes"
    );
    assert!(
        metrics_contains.local.comparisons.load(Ordering::Relaxed) > 0,
        "TokensContains must forward index metrics via record_into"
    );

    // 4. Single-column `compound_search` with prewarmed postings and cold
    //    document columns must attribute both cold visibility/address and
    //    cold length reads 1:1 to the query recorder.
    let compound_cache = LanceCache::with_capacity(4 * 1024 * 1024);
    let compound_index = InvertedIndex::load(store.clone(), None, &compound_cache)
        .await
        .unwrap();
    compound_index.partitions[0]
        .inverted_list
        .prewarm_posting_lists(false, 2)
        .await
        .unwrap();
    let sched_before_compound = store.scheduler_stats();
    let rec_compound = Arc::new(LifecycleRecorder::default());
    let metrics_compound = Arc::new(IoMetricsCollector::with_recorder(rec_compound.clone()));
    let compound_query = FtsQuery::Boolean(BooleanQuery::new(vec![(
        Occur::Must,
        FtsQuery::Match(MatchQuery::new("alpha".to_string())),
    )]));
    let (compound_ids, _) = crate::scalar::inverted::compound::compound_search(
        &[compound_index],
        &compound_query,
        &FtsSearchParams::new().with_limit(Some(16)),
        Arc::new(NoFilter),
        metrics_compound.clone(),
    )
    .await
    .unwrap();
    let sched_delta_compound =
        store.scheduler_stats().bytes_read - sched_before_compound.bytes_read;
    assert_eq!(compound_ids.len(), 16);
    assert!(sched_delta_compound > 0);
    assert_eq!(
        rec_compound.bytes_read.load(Ordering::Relaxed),
        sched_delta_compound,
        "single-column compound_search must attribute cold document reads 1:1"
    );

    // 5. Cross-column `cross_column_compound_search` with prewarmed postings
    //    and cold document columns must attribute cold document reads 1:1.
    let cross_cache_a = LanceCache::with_capacity(4 * 1024 * 1024);
    let cross_cache_b = LanceCache::with_capacity(4 * 1024 * 1024);
    let cross_index_a = InvertedIndex::load(store.clone(), None, &cross_cache_a)
        .await
        .unwrap();
    let cross_index_b = InvertedIndex::load(store.clone(), None, &cross_cache_b)
        .await
        .unwrap();
    cross_index_a.partitions[0]
        .inverted_list
        .prewarm_posting_lists(false, 2)
        .await
        .unwrap();
    cross_index_b.partitions[0]
        .inverted_list
        .prewarm_posting_lists(false, 2)
        .await
        .unwrap();
    let sched_before_cross = store.scheduler_stats();
    let rec_cross = Arc::new(LifecycleRecorder::default());
    let metrics_cross = Arc::new(IoMetricsCollector::with_recorder(rec_cross.clone()));
    let cross_query = FtsQuery::Boolean(BooleanQuery::new(vec![
        (
            Occur::Should,
            FtsQuery::Match(
                MatchQuery::new("alpha".to_string()).with_column(Some("col_a".to_string())),
            ),
        ),
        (
            Occur::Should,
            FtsQuery::Match(
                MatchQuery::new("alpha".to_string()).with_column(Some("col_b".to_string())),
            ),
        ),
    ]));
    let (cross_ids, _) = crate::scalar::inverted::cross_column::cross_column_compound_search(
        &[
            ("col_a".to_string(), vec![cross_index_a]),
            ("col_b".to_string(), vec![cross_index_b]),
        ],
        &cross_query,
        &FtsSearchParams::new().with_limit(Some(16)),
        Arc::new(NoFilter),
        metrics_cross.clone(),
    )
    .await
    .unwrap();
    let sched_delta_cross = store.scheduler_stats().bytes_read - sched_before_cross.bytes_read;
    assert_eq!(cross_ids.len(), 16);
    assert!(sched_delta_cross > 0);
    assert_eq!(
        rec_cross.bytes_read.load(Ordering::Relaxed),
        sched_delta_cross,
        "cross_column_compound_search must attribute cold document reads 1:1"
    );

    // 6. `combined_fields_search` with prewarmed postings and cold document
    //    columns must attribute cold `address_keyed` reads 1:1 to the recorder.
    let combined_cache = LanceCache::with_capacity(4 * 1024 * 1024);
    let combined_index = InvertedIndex::load(store.clone(), None, &combined_cache)
        .await
        .unwrap();
    combined_index.partitions[0]
        .inverted_list
        .prewarm_posting_lists(false, 2)
        .await
        .unwrap();
    let sched_before_combined = store.scheduler_stats();
    let rec_combined = Arc::new(LifecycleRecorder::default());
    let metrics_combined = IoMetricsCollector::with_recorder(rec_combined.clone());
    let combined_cols = vec![crate::scalar::inverted::CombinedFieldColumn {
        column: "col_a".to_string(),
        indices: vec![combined_index.clone()],
        weight: 1.0,
        stale_rows: None,
    }];
    let combined_tokens = Tokens::new(vec!["alpha".to_string()], DocType::Text);
    let (total_tokens, num_rows, row_freqs) = combined_index
        .bm25_row_stats_for_terms(&["alpha".to_string()], None, Some(&metrics_combined))
        .await
        .unwrap();
    let combined_scorer = crate::scalar::inverted::CombinedFieldsBM25Scorer::new(
        num_rows,
        total_tokens as f32 / num_rows as f32,
        HashMap::from([("alpha".to_string(), row_freqs[0])]),
    );
    let (combined_ids, _) = crate::scalar::inverted::combined_fields_search(
        &combined_cols,
        &combined_tokens,
        &FtsSearchParams::new().with_limit(Some(16)),
        Operator::Or,
        &combined_scorer,
        Arc::new(NoFilter),
        &metrics_combined,
    )
    .await
    .unwrap();
    let sched_delta_combined =
        store.scheduler_stats().bytes_read - sched_before_combined.bytes_read;
    assert_eq!(combined_ids.len(), 16);
    assert!(sched_delta_combined > 0);
    assert_eq!(
        rec_combined.bytes_read.load(Ordering::Relaxed),
        sched_delta_combined,
        "combined_fields_search must attribute cold address_keyed reads 1:1"
    );
}

#[derive(Debug, Default)]
struct BatchReadRecorder {
    read_range_calls: AtomicUsize,
    read_ranges_calls: AtomicUsize,
    recorded_ranges: std::sync::Mutex<Vec<Vec<std::ops::Range<usize>>>>,
    recorded_projections: std::sync::Mutex<Vec<Option<Vec<String>>>>,
    truncate_rows: AtomicUsize,
    in_flight: AtomicUsize,
    max_in_flight: AtomicUsize,
}

struct BatchRecordingReader {
    inner: Arc<dyn IndexReader>,
    recorder: Arc<BatchReadRecorder>,
    num_rows_override: Option<usize>,
    drop_length_col: bool,
    delay: Option<std::time::Duration>,
    fail_with: Option<String>,
    schema_without_length: Option<lance_core::datatypes::Schema>,
}

#[async_trait]
impl IndexReader for BatchRecordingReader {
    async fn read_record_batch(&self, n: u64, batch_size: u64) -> Result<RecordBatch> {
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
        self.recorder
            .read_range_calls
            .fetch_add(1, Ordering::Relaxed);
        self.inner.read_range(range, projection).await
    }
    async fn read_ranges(
        &self,
        ranges: &[std::ops::Range<usize>],
        projection: Option<&[&str]>,
    ) -> Result<RecordBatch> {
        self.recorder
            .read_ranges_calls
            .fetch_add(1, Ordering::Relaxed);
        self.recorder
            .recorded_ranges
            .lock()
            .unwrap()
            .push(ranges.to_vec());
        self.recorder
            .recorded_projections
            .lock()
            .unwrap()
            .push(projection.map(|cols| cols.iter().map(|s| (*s).to_string()).collect()));
        let active = self.recorder.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.recorder
            .max_in_flight
            .fetch_max(active, Ordering::SeqCst);
        if let Some(delay) = self.delay {
            tokio::time::sleep(delay).await;
        }
        let result = if let Some(msg) = &self.fail_with {
            Err(Error::index(msg.clone()))
        } else {
            let batch = self.inner.read_ranges(ranges, projection).await?;
            let drop = self.recorder.truncate_rows.load(Ordering::Relaxed);
            if drop > 0 {
                Ok(batch.slice(0, batch.num_rows().saturating_sub(drop)))
            } else {
                Ok(batch)
            }
        };
        self.recorder.in_flight.fetch_sub(1, Ordering::SeqCst);
        result
    }
    async fn num_batches(&self, batch_size: u64) -> u32 {
        self.inner.num_batches(batch_size).await
    }
    fn num_rows(&self) -> usize {
        self.num_rows_override
            .unwrap_or_else(|| self.inner.num_rows())
    }
    fn schema(&self) -> &lance_core::datatypes::Schema {
        if self.drop_length_col {
            self.schema_without_length
                .as_ref()
                .expect("schema_without_length must be populated")
        } else {
            self.inner.schema()
        }
    }
}

#[derive(Debug)]
struct BatchRecordingStore {
    inner: Arc<dyn IndexStore>,
    posting_file: String,
    recorder: Arc<BatchReadRecorder>,
    io_parallelism: usize,
    num_rows_override: Option<usize>,
    drop_length_col: bool,
    delay: Option<std::time::Duration>,
    fail_with: Option<String>,
}

impl DeepSizeOf for BatchRecordingStore {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.inner.deep_size_of_children(context)
    }
}

#[async_trait]
impl IndexStore for BatchRecordingStore {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn clone_arc(&self) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.clone(),
            posting_file: self.posting_file.clone(),
            recorder: self.recorder.clone(),
            io_parallelism: self.io_parallelism,
            num_rows_override: self.num_rows_override,
            drop_length_col: self.drop_length_col,
            delay: self.delay,
            fail_with: self.fail_with.clone(),
        })
    }
    fn io_parallelism(&self) -> usize {
        self.io_parallelism
    }
    fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.with_io_priority(io_priority),
            posting_file: self.posting_file.clone(),
            recorder: self.recorder.clone(),
            io_parallelism: self.io_parallelism,
            num_rows_override: self.num_rows_override,
            drop_length_col: self.drop_length_col,
            delay: self.delay,
            fail_with: self.fail_with.clone(),
        })
    }
    fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.with_io_buffer_size(bytes),
            posting_file: self.posting_file.clone(),
            recorder: self.recorder.clone(),
            io_parallelism: self.io_parallelism,
            num_rows_override: self.num_rows_override,
            drop_length_col: self.drop_length_col,
            delay: self.delay,
            fail_with: self.fail_with.clone(),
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
        if name == self.posting_file || name.ends_with(INVERT_LIST_FILE) {
            let schema_without_length = if self.drop_length_col {
                let fields: Vec<arrow_schema::Field> = arrow_schema::Schema::from(reader.schema())
                    .fields()
                    .iter()
                    .filter(|f| f.name() != LENGTH_COL)
                    .map(|f| f.as_ref().clone())
                    .collect();
                Some(lance_core::datatypes::Schema::try_from(
                    &arrow_schema::Schema::new(fields),
                )?)
            } else {
                None
            };
            Ok(Arc::new(BatchRecordingReader {
                inner: reader,
                recorder: self.recorder.clone(),
                num_rows_override: self.num_rows_override,
                drop_length_col: self.drop_length_col,
                delay: self.delay,
                fail_with: self.fail_with.clone(),
                schema_without_length,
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

async fn build_recorded_segment(
    words_per_doc: &[&[&str]],
    recorder: Arc<BatchReadRecorder>,
    io_parallelism: usize,
    delay: Option<std::time::Duration>,
    fail_with: Option<String>,
) -> (Arc<InvertedIndex>, TempObjDir) {
    let tmpdir = TempObjDir::default();
    let inner_store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    let mut postings_by_token: HashMap<String, Vec<u32>> = HashMap::new();
    for (doc_id, words) in words_per_doc.iter().enumerate() {
        builder.docs.append(doc_id as u64, words.len() as u32);
        let mut seen = HashSet::new();
        for &word in *words {
            if seen.insert(word) {
                postings_by_token
                    .entry(word.to_string())
                    .or_default()
                    .push(doc_id as u32);
            }
        }
    }
    let mut sorted_terms: Vec<String> = postings_by_token.keys().cloned().collect();
    sorted_terms.sort();
    for term in sorted_terms {
        builder.tokens.get_or_add(&term);
        let mut pl = PostingListBuilder::new(false);
        for doc_id in postings_by_token.remove(&term).unwrap() {
            pl.add(doc_id, PositionRecorder::Count(1));
        }
        builder.posting_lists.push(pl);
    }
    builder.write(inner_store.as_ref()).await.unwrap();
    let metadata = HashMap::from([
        (
            "partitions".to_owned(),
            serde_json::to_string(&vec![0u64]).unwrap(),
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
    let mut writer = inner_store
        .new_index_file(METADATA_FILE, Arc::new(Schema::empty()))
        .await
        .unwrap();
    writer.finish_with_metadata(metadata).await.unwrap();

    let store: Arc<dyn IndexStore> = Arc::new(BatchRecordingStore {
        inner: inner_store,
        posting_file: posting_file_path(0),
        recorder,
        io_parallelism,
        num_rows_override: None,
        drop_length_col: false,
        delay,
        fail_with,
    });
    let index = InvertedIndex::load(store, None, &LanceCache::no_cache())
        .await
        .unwrap();
    (index, tmpdir)
}

async fn build_multi_partition_recorded_segment(
    partitions: &[&[&[&str]]],
    recorder: Arc<BatchReadRecorder>,
    io_parallelism: usize,
    delay: Option<std::time::Duration>,
) -> (Arc<InvertedIndex>, TempObjDir) {
    let tmpdir = TempObjDir::default();
    let inner_store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let mut partition_ids = Vec::with_capacity(partitions.len());
    let mut posting_files = HashSet::new();
    for (part_idx, words_per_doc) in partitions.iter().enumerate() {
        let part_id = part_idx as u64;
        partition_ids.push(part_id);
        posting_files.insert(posting_file_path(part_id));
        let mut builder = InnerBuilder::new(part_id, false, TokenSetFormat::default());
        let mut postings_by_token: HashMap<String, Vec<u32>> = HashMap::new();
        for (doc_id, words) in words_per_doc.iter().enumerate() {
            builder.docs.append(doc_id as u64, words.len() as u32);
            let mut seen = HashSet::new();
            for &word in *words {
                if seen.insert(word) {
                    postings_by_token
                        .entry(word.to_string())
                        .or_default()
                        .push(doc_id as u32);
                }
            }
        }
        let mut sorted_terms: Vec<String> = postings_by_token.keys().cloned().collect();
        sorted_terms.sort();
        for term in sorted_terms {
            builder.tokens.get_or_add(&term);
            let mut pl = PostingListBuilder::new(false);
            for doc_id in postings_by_token.remove(&term).unwrap() {
                pl.add(doc_id, PositionRecorder::Count(1));
            }
            builder.posting_lists.push(pl);
        }
        builder.write(inner_store.as_ref()).await.unwrap();
    }
    let metadata = HashMap::from([
        (
            "partitions".to_owned(),
            serde_json::to_string(&partition_ids).unwrap(),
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
    let mut writer = inner_store
        .new_index_file(METADATA_FILE, Arc::new(Schema::empty()))
        .await
        .unwrap();
    writer.finish_with_metadata(metadata).await.unwrap();

    let store: Arc<dyn IndexStore> = Arc::new(BatchRecordingStore {
        inner: inner_store,
        posting_file: posting_file_path(0),
        recorder,
        io_parallelism,
        num_rows_override: None,
        drop_length_col: false,
        delay,
        fail_with: None,
    });
    // Record every partition posting file (BatchRecordingStore matches `*_posting.lance`).
    let index = InvertedIndex::load(store, None, &LanceCache::no_cache())
        .await
        .unwrap();
    let _ = posting_files;
    (index, tmpdir)
}

#[tokio::test]
async fn test_read_inverted_term_frequencies_batches_ranges() {
    let recorder = Arc::new(BatchReadRecorder::default());
    let (index, _tmpdir) = build_recorded_segment(
        &[
            &["t0", "t1", "t2", "t5", "t8"],
            &["t0", "t2", "t5"],
            &["t5"],
            &["t3", "t4", "t6", "t7", "t9"],
        ],
        recorder.clone(),
        4,
        None,
        None,
    )
    .await;

    // Empty input issues zero reads.
    assert_eq!(
        read_inverted_term_frequencies(index.live_store().unwrap().as_ref(), &[])
            .await
            .unwrap(),
        Vec::<Option<u64>>::new()
    );
    assert_eq!(recorder.read_ranges_calls.load(Ordering::Relaxed), 0);
    assert_eq!(recorder.read_range_calls.load(Ordering::Relaxed), 0);

    // Absent-only input issues zero reads.
    assert_eq!(
        read_inverted_term_frequencies(index.live_store().unwrap().as_ref(), &["absent"])
            .await
            .unwrap(),
        vec![Some(0)]
    );
    assert_eq!(recorder.read_ranges_calls.load(Ordering::Relaxed), 0);

    // Out-of-order, duplicate, contiguous, non-contiguous, and absent terms
    // must coalesce into a single ordered read_ranges([0..3, 5..6, 8..9], [LENGTH_COL]).
    let freqs = read_inverted_term_frequencies(
        index.live_store().unwrap().as_ref(),
        &["t5", "t1", "absent", "t2", "t5", "t8", "t0"],
    )
    .await
    .unwrap();
    assert_eq!(
        freqs,
        vec![
            Some(3),
            Some(1),
            Some(0),
            Some(2),
            Some(3),
            Some(1),
            Some(2),
        ]
    );
    assert_eq!(recorder.read_range_calls.load(Ordering::Relaxed), 0);
    assert_eq!(recorder.read_ranges_calls.load(Ordering::Relaxed), 1);
    assert_eq!(
        *recorder.recorded_ranges.lock().unwrap(),
        vec![vec![0..3, 5..6, 8..9]]
    );
    assert_eq!(
        *recorder.recorded_projections.lock().unwrap(),
        vec![Some(vec![LENGTH_COL.to_string()])]
    );
}

#[tokio::test]
async fn test_read_inverted_term_frequencies_error_paths() {
    let base_rec = Arc::new(BatchReadRecorder::default());
    let (base_index, _tmpdir) =
        build_recorded_segment(&[&["alpha", "beta", "gamma"]], base_rec, 4, None, None).await;
    let inner_store = base_index
        .live_store()
        .unwrap()
        .as_any()
        .downcast_ref::<BatchRecordingStore>()
        .unwrap()
        .inner
        .clone();

    // 1. Out-of-bounds token ID fails before issuing read_ranges.
    let oob_rec = Arc::new(BatchReadRecorder::default());
    let oob_store = BatchRecordingStore {
        inner: inner_store.clone(),
        posting_file: posting_file_path(0),
        recorder: oob_rec.clone(),
        io_parallelism: 4,
        num_rows_override: Some(1),
        drop_length_col: false,
        delay: None,
        fail_with: None,
    };
    let err = read_inverted_term_frequencies(&oob_store, &["alpha", "gamma"])
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::Index { .. }),
        "unexpected error: {err}"
    );
    assert!(
        err.to_string().contains("exceeds the posting table"),
        "unexpected error: {err}"
    );
    assert_eq!(oob_rec.read_ranges_calls.load(Ordering::Relaxed), 0);

    // 2. Short batch row count fails cleanly.
    let short_rec = Arc::new(BatchReadRecorder::default());
    short_rec.truncate_rows.store(1, Ordering::Relaxed);
    let short_store = BatchRecordingStore {
        inner: inner_store.clone(),
        posting_file: posting_file_path(0),
        recorder: short_rec,
        io_parallelism: 4,
        num_rows_override: None,
        drop_length_col: false,
        delay: None,
        fail_with: None,
    };
    let err = read_inverted_term_frequencies(&short_store, &["alpha", "gamma"])
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::Index { .. }),
        "unexpected error: {err}"
    );
    assert!(
        err.to_string()
            .contains("expected 2 FTS metadata rows, got 1"),
        "unexpected error: {err}"
    );

    // 3. Missing LENGTH_COL returns None for present terms and Some(0) for absent terms.
    let legacy_rec = Arc::new(BatchReadRecorder::default());
    let legacy_store = BatchRecordingStore {
        inner: inner_store,
        posting_file: posting_file_path(0),
        recorder: legacy_rec.clone(),
        io_parallelism: 4,
        num_rows_override: None,
        drop_length_col: true,
        delay: None,
        fail_with: None,
    };
    let freqs = read_inverted_term_frequencies(&legacy_store, &["alpha", "missing", "gamma"])
        .await
        .unwrap();
    assert_eq!(freqs, vec![None, Some(0), None]);
    assert_eq!(legacy_rec.read_ranges_calls.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn test_flat_bm25_fuzzy_multi_segment_bounded_concurrency_and_exact_stats() {
    let recorder = Arc::new(BatchReadRecorder::default());
    let mut segments = Vec::new();
    let mut _guards = Vec::new();
    let corpuses: &[&[&[&[&str]]]] = &[
        &[&[&["alpa", "aapa"]], &[&["abpa", "zeta"]]],
        &[&[&["alpa", "abpa"]], &[&["acpa", "zeta"]]],
        &[&[&["adpa", "aapa"]], &[&["zeta"]]],
        &[&[&["aepa", "alpa"]], &[&["abpa"]]],
    ];
    for (idx, partitions) in corpuses.iter().enumerate() {
        // Segment 0 caps min io_parallelism at 2; others advertise 4.
        // Each segment has 2 partitions so 2 concurrent segments issue 4 partition reads
        // unless the shared semaphore bounds them to 2.
        let par = if idx == 0 { 2 } else { 4 };
        let (seg, guard) = build_multi_partition_recorded_segment(
            partitions,
            recorder.clone(),
            par,
            Some(std::time::Duration::from_millis(30)),
        )
        .await;
        segments.push(seg);
        _guards.push(guard);
    }

    let schema = Arc::new(Schema::new(vec![
        Field::new(ROW_ADDR, DataType::UInt64, false),
        Field::new("text", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt64Array::from(vec![100u64, 101])),
            Arc::new(StringArray::from(vec!["alpa aapa", "abpa zeta"])),
        ],
    )
    .unwrap();
    let input: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
        schema,
        stream::iter(vec![Ok(batch)]),
    ));
    let doc_tok = InvertedIndexParams::default().stem(false).build().unwrap();
    let query_tok = InvertedIndexParams::default().stem(false).build().unwrap();
    let (_stream, scorer, prepared) = flat_bm25_search_stream_with_fuzzy_and_scorer(
        input,
        "text".to_string(),
        "alpa".to_string(),
        doc_tok,
        query_tok,
        &segments,
        None,
        FlatBm25SearchOptions {
            target_batch_size: 100,
            elapsed_compute: None,
            document_granularity: DocumentGranularity::Row,
            operator: Operator::Or,
            boost: 1.0,
            phrase_slop: None,
        },
        FlatBm25FuzzyOptions {
            fuzziness: Some(1),
            max_expansions: 50,
            prefix_length: 0,
            last_as_prefix: false,
            prepared_query: None,
        },
    )
    .await
    .unwrap();

    let max_in_flight = recorder.max_in_flight.load(Ordering::SeqCst);
    assert!(
        max_in_flight >= 2,
        "expected concurrent bm25 stats across segments, got max_in_flight={max_in_flight}"
    );
    assert!(
        max_in_flight <= 2,
        "expected concurrency capped by min io_parallelism=2, got max_in_flight={max_in_flight}"
    );

    // Compare against serial per-segment bm25_stats_for_terms sum + flat batch (2 docs, 4 tokens).
    let expanded: Vec<String> = prepared
        .unwrap()
        .tokens()
        .as_ref()
        .into_iter()
        .cloned()
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    let mut expected_docs = 2usize;
    let mut expected_tokens = 4u64;
    let mut expected_df: HashMap<String, usize> = expanded.iter().map(|t| (t.clone(), 0)).collect();
    for (term, df) in [("aapa", 1), ("abpa", 1), ("alpa", 1)] {
        if let Some(entry) = expected_df.get_mut(term) {
            *entry += df;
        }
    }
    for seg in &segments {
        let (tok, docs, dfs) = seg.bm25_stats_for_terms(&expanded, None).await.unwrap();
        expected_tokens += tok;
        expected_docs += docs;
        for (term, df) in expanded.iter().zip(dfs) {
            *expected_df.entry(term.clone()).or_insert(0) += df;
        }
    }
    assert_eq!(scorer.num_docs, expected_docs);
    assert_eq!(scorer.total_tokens, expected_tokens);
    for (term, df) in expected_df {
        assert_eq!(
            scorer.num_docs_containing_token(&term),
            df,
            "doc freq mismatch for term {term}"
        );
    }
}

#[tokio::test]
async fn test_flat_bm25_fuzzy_multi_segment_preserves_first_error_order() {
    let recorder = Arc::new(BatchReadRecorder::default());
    let (seg0, _g0) = build_recorded_segment(
        &[&["alpa", "aapa"]],
        recorder.clone(),
        4,
        Some(std::time::Duration::from_millis(40)),
        Some("segment-0-error".to_string()),
    )
    .await;
    let (seg1, _g1) = build_recorded_segment(
        &[&["alpa", "abpa"]],
        recorder.clone(),
        4,
        None,
        Some("segment-1-error".to_string()),
    )
    .await;
    let (seg2, _g2) = build_recorded_segment(&[&["alpa", "acpa"]], recorder, 4, None, None).await;
    let segments = vec![seg0, seg1, seg2];

    let schema = Arc::new(Schema::new(vec![
        Field::new(ROW_ADDR, DataType::UInt64, false),
        Field::new("text", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(UInt64Array::from(vec![1u64])),
            Arc::new(StringArray::from(vec!["alpa"])),
        ],
    )
    .unwrap();
    let input: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
        schema,
        stream::iter(vec![Ok(batch)]),
    ));
    let doc_tok = InvertedIndexParams::default().stem(false).build().unwrap();
    let query_tok = InvertedIndexParams::default().stem(false).build().unwrap();
    let Err(err) = flat_bm25_search_stream_with_fuzzy_and_scorer(
        input,
        "text".to_string(),
        "alpa".to_string(),
        doc_tok,
        query_tok,
        &segments,
        None,
        FlatBm25SearchOptions {
            target_batch_size: 100,
            elapsed_compute: None,
            document_granularity: DocumentGranularity::Row,
            operator: Operator::Or,
            boost: 1.0,
            phrase_slop: None,
        },
        FlatBm25FuzzyOptions {
            fuzziness: Some(1),
            max_expansions: 50,
            prefix_length: 0,
            last_as_prefix: false,
            prepared_query: None,
        },
    )
    .await
    else {
        panic!("expected segment-0-error");
    };
    assert!(
        err.to_string().contains("segment-0-error"),
        "expected first segment error to win, got: {err}"
    );
}

// ===========================================================================
// Compact singleton posting-list group (`OSS-1408` / `LD-2517`) tests.

#[tokio::test]
async fn test_compact_group_all_singleton_deep_size_and_byte_parity() {
    let (mut index, _cache) = load_v2_index_with_grouped_postings(512, 1).await;
    set_test_posting_group_size(&mut index, 128);
    let reader = &index.partitions[0].inverted_list;
    reader.prewarm_posting_lists(false, 1).await.unwrap();

    let (start, end) = reader.group_range_for_token(0).unwrap();
    let group = reader
        .index_cache
        .get_with_key(&posting_list_group_cache_key(
            start,
            end,
            reader.has_impacts,
        ))
        .await
        .unwrap();
    assert!(group.is_compact(), "all-singleton group must use Compact");
    let PostingListGroupStorage::Compact(compact) = &group.storage else {
        panic!("expected Compact storage");
    };
    assert_eq!(compact.num_slots, 128);
    assert_eq!(compact.num_singletons, 128);
    assert_eq!(compact.num_wide_freqs, 0);
    assert!(compact.fallback.is_none());
    assert_eq!(
        group.as_ref().deep_size_of(),
        std::mem::size_of::<PostingListGroup>() + compact.data.len()
    );
    // Compact group must be >80% smaller than a materialized or Arrow-packed group.
    let mut materialized = Vec::with_capacity(group.len());
    for slot in 0..group.len() {
        let (max_score, length) = reader.bulk_metadata_for_token(start + slot as u32);
        let qp = group
            .query_posting(slot, max_score, length)
            .unwrap()
            .unwrap();
        let QueryPosting::Singleton(singleton) = qp else {
            panic!("expected Singleton query posting at slot {slot}");
        };
        let via_public = group
            .posting_list(slot, max_score, length)
            .unwrap()
            .unwrap();
        let via_singleton = PostingList::Compressed(singleton.into_compressed_posting_list());
        assert_eq!(via_public.len(), 1);
        assert_eq!(
            via_public
                .iter()
                .map(|(doc, freq, _)| (doc, freq))
                .collect::<Vec<_>>(),
            via_singleton
                .iter()
                .map(|(doc, freq, _)| (doc, freq))
                .collect::<Vec<_>>()
        );
        materialized.push(via_public);
    }
    let materialized_bytes = PostingListGroup::new(materialized).deep_size_of();
    assert!(
        group.as_ref().deep_size_of() * 5 < materialized_bytes,
        "compact group {}B must achieve >80% reduction vs materialized {}B",
        group.as_ref().deep_size_of(),
        materialized_bytes
    );
}

#[tokio::test]
async fn test_compact_mixed_group_accounting_wide_tf_and_fallback_detachment() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    builder.tokens.get_or_add("multi");
    builder.tokens.get_or_add("single_byte");
    builder.tokens.get_or_add("single_wide_256");
    builder.tokens.get_or_add("single_wide_max");
    for _ in 0..4 {
        builder.posting_lists.push(PostingListBuilder::new(false));
    }
    let multi_docs = LEGACY_BLOCK_SIZE as u32 + 10;
    for doc_id in 0..multi_docs {
        builder.posting_lists[0].add(doc_id, PositionRecorder::Count((doc_id % 4) + 1));
        builder.docs.append(2000 + doc_id as u64, (doc_id % 11) + 1);
    }
    builder.posting_lists[1].add(1, PositionRecorder::Count(5));
    builder.posting_lists[2].add(2, PositionRecorder::Count(256));
    builder.posting_lists[3].add(3, PositionRecorder::Count(u32::MAX));
    builder.write(store.as_ref()).await.unwrap();

    let reader = store.open_index_file(&posting_file_path(0)).await.unwrap();
    let cache = LanceCache::with_capacity(1 << 20);
    let mut posting_reader = PostingListReader::try_new(reader, &cache).await.unwrap();
    posting_reader.modern_num_docs = Some(multi_docs as usize);
    posting_reader
        .prewarm_posting_lists(false, 1)
        .await
        .unwrap();

    let (start, end) = posting_reader.group_range_for_token(0).unwrap();
    let group = posting_reader
        .index_cache
        .get_with_key(&posting_list_group_cache_key(
            start,
            end,
            posting_reader.has_impacts,
        ))
        .await
        .unwrap();
    let PostingListGroupStorage::Compact(compact) = &group.storage else {
        panic!("expected Compact storage for mixed group");
    };
    assert_eq!(compact.num_slots, 4);
    assert_eq!(compact.num_singletons, 3);
    assert_eq!(compact.num_wide_freqs, 2);
    let fallback = compact
        .fallback
        .as_ref()
        .expect("expected multi-doc fallback");
    assert_eq!(fallback.batch.num_rows(), 1);
    let fallback_group_size = PostingListGroup {
        storage: PostingListGroupStorage::Packed((**fallback).clone()),
    }
    .deep_size_of()
        - std::mem::size_of::<PostingListGroup>();
    assert_eq!(
        group.as_ref().deep_size_of(),
        std::mem::size_of::<PostingListGroup>()
            + compact.data.len()
            + std::mem::size_of::<PackedPostingListGroup>()
            + fallback_group_size
    );

    // Verify take_slot detachment for both a wide-TF compact slot and a fallback slot.
    let detached_wide = group.take_slot(2).unwrap().unwrap();
    let PostingListGroupStorage::Compact(detached_compact) = &detached_wide.storage else {
        panic!("detached singleton slot must stay Compact");
    };
    assert_eq!(detached_compact.num_slots, 1);
    assert_eq!(detached_compact.num_singletons, 1);
    assert_eq!(detached_compact.num_wide_freqs, 1);
    assert_ne!(detached_compact.data.as_ptr(), compact.data.as_ptr());
    let (wide_max_score, wide_length) = posting_reader.bulk_metadata_for_token(2);
    let QueryPosting::Singleton(s2) = detached_wide
        .query_posting(0, wide_max_score, wide_length)
        .unwrap()
        .unwrap()
    else {
        panic!("expected singleton from detached slot 2");
    };
    assert_eq!((s2.doc_id, s2.frequency), (2, 256));

    let detached_fb = group.take_slot(0).unwrap().unwrap();
    let PostingListGroupStorage::Packed(detached_packed) = &detached_fb.storage else {
        panic!("detached fallback slot must be Packed");
    };
    assert_eq!(detached_packed.batch.num_rows(), 1);
    assert_ne!(
        detached_packed
            .batch
            .column_by_name(POSTING_COL)
            .unwrap()
            .as_list::<i32>()
            .values()
            .as_binary::<i64>()
            .values()
            .data_ptr(),
        fallback
            .batch
            .column_by_name(POSTING_COL)
            .unwrap()
            .as_list::<i32>()
            .values()
            .as_binary::<i64>()
            .values()
            .data_ptr()
    );
}

#[test]
fn test_compact_non_canonical_fallbacks_overlong_and_5th_byte_overflow() {
    use crate::scalar::inverted::encoding::{
        MAX_POSTING_BLOCK_SIZE, decode_canonical_singleton_posting_block,
    };

    // 1. Overlong varint for doc_id=1 ([0x81, 0x00]) must be rejected as non-canonical.
    assert!(
        decode_canonical_singleton_posting_block(
            &[0x81, 0x00, 0x01],
            1.5,
            PostingTailCodec::VarintDelta,
            MAX_POSTING_BLOCK_SIZE
        )
        .is_none()
    );
    // 2. 5th-byte high-bit overflow varint ([0x80, 0x80, 0x80, 0x80, 0x11]) must be rejected.
    assert!(
        decode_canonical_singleton_posting_block(
            &[0x80, 0x80, 0x80, 0x80, 0x11, 0x01],
            1.5,
            PostingTailCodec::VarintDelta,
            MAX_POSTING_BLOCK_SIZE
        )
        .is_none()
    );
    // 3. doc_id == u32::MAX must be rejected.
    let mut max_doc = Vec::new();
    max_doc.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF, 0x0F, 0x01]);
    assert!(
        decode_canonical_singleton_posting_block(
            &max_doc,
            1.5,
            PostingTailCodec::VarintDelta,
            MAX_POSTING_BLOCK_SIZE
        )
        .is_none()
    );
    // 4. V2 max_score mismatch must be rejected.
    let mut v2_block = Vec::new();
    v2_block.extend_from_slice(&2.5f32.to_le_bytes());
    v2_block.push(7); // doc_id = 7
    v2_block.push(3); // freq = 3
    assert_eq!(
        decode_canonical_singleton_posting_block(
            &v2_block,
            2.5f32,
            PostingTailCodec::VarintDelta,
            LEGACY_BLOCK_SIZE
        ),
        Some((7, 3))
    );
    assert!(
        decode_canonical_singleton_posting_block(
            &v2_block,
            3.0f32,
            PostingTailCodec::VarintDelta,
            LEGACY_BLOCK_SIZE
        )
        .is_none()
    );

    // 5. Batch with empty (df=0), overlong varint, 5th-byte overflow, and 1 canonical singleton:
    //    only the canonical singleton enters compact lanes; all others stay intact in fallback.
    let mut postings =
        arrow_array::builder::ListBuilder::new(arrow_array::builder::LargeBinaryBuilder::new());
    // row 0: empty (df=0)
    postings.append(true);
    // row 1: overlong varint (df=1)
    postings.values().append_value([0x81u8, 0x00, 0x01]);
    postings.append(true);
    // row 2: 5th-byte overflow varint (df=1)
    postings
        .values()
        .append_value([0x80u8, 0x80, 0x80, 0x80, 0x11, 0x01]);
    postings.append(true);
    // row 3: canonical singleton (doc_id=9, freq=4)
    postings.values().append_value([9u8, 4]);
    postings.append(true);

    let schema = Arc::new(
        Schema::new(vec![
            Field::new(
                POSTING_COL,
                DataType::List(Arc::new(Field::new("item", DataType::LargeBinary, true))),
                false,
            ),
            Field::new(MAX_SCORE_COL, DataType::Float32, false),
            Field::new(LENGTH_COL, DataType::UInt32, false),
        ])
        .with_metadata(HashMap::from([(
            POSTING_BLOCK_SIZE_KEY.to_owned(),
            MAX_POSTING_BLOCK_SIZE.to_string(),
        )])),
    );
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(postings.finish()),
            Arc::new(Float32Array::from(vec![0.0, 1.0, 1.0, 1.5])),
            Arc::new(UInt32Array::from(vec![0, 1, 1, 1])),
        ],
    )
    .unwrap();
    let group = PostingListGroup::new_compact_or_packed(
        batch,
        PostingTailCodec::VarintDelta,
        MAX_POSTING_BLOCK_SIZE,
        true,
        None,
        None,
        None,
    )
    .unwrap();
    let PostingListGroupStorage::Compact(compact) = &group.storage else {
        panic!("expected Compact group with 1 canonical singleton + 3 fallbacks");
    };
    assert_eq!(compact.num_slots, 4);
    assert_eq!(compact.num_singletons, 1);
    assert_eq!(compact.fallback.as_ref().unwrap().batch.num_rows(), 3);
    let QueryPosting::Singleton(s3) = group.query_posting(3, None, None).unwrap().unwrap() else {
        panic!("slot 3 must be canonical singleton");
    };
    assert_eq!((s3.doc_id, s3.frequency), (9, 4));
    assert!(matches!(
        group.query_posting(0, None, None).unwrap().unwrap(),
        QueryPosting::Compressed(_)
    ));
}

#[tokio::test]
async fn test_reuse_cached_postings_rejects_inline_vs_external_fallback_length_mismatch() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    // Build a 2-token modern index: token 0 has df=2 (fallback), token 1 has df=1 (singleton).
    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    builder.tokens.get_or_add("multi");
    builder.tokens.get_or_add("single");
    builder.posting_lists.push(PostingListBuilder::new(false));
    builder.posting_lists.push(PostingListBuilder::new(false));
    builder.docs.append(100, 3);
    builder.docs.append(101, 4);
    builder.posting_lists[0].add(0, PositionRecorder::Count(1));
    builder.posting_lists[0].add(1, PositionRecorder::Count(2));
    builder.posting_lists[1].add(1, PositionRecorder::Count(1));
    builder.write(store.as_ref()).await.unwrap();

    let reader = store.open_index_file(&posting_file_path(0)).await.unwrap();
    let cache = LanceCache::with_capacity(1 << 20);
    let mut posting_reader = PostingListReader::try_new(reader, &cache).await.unwrap();
    posting_reader.modern_num_docs = Some(2);
    posting_reader
        .prewarm_posting_lists(false, 1)
        .await
        .unwrap();

    // Valid cached mixed compact group must pass reuse validation.
    let (start, end) = posting_reader.group_range_for_token(0).unwrap();
    let valid_group = posting_reader
        .index_cache
        .get_with_key(&posting_list_group_cache_key(
            start,
            end,
            posting_reader.has_impacts,
        ))
        .await
        .unwrap();
    assert!(valid_group.is_compact());
    let external_lengths = vec![2u32, 1u32];
    valid_group
        .validate_modern_doc_ids(start, Some(&external_lengths), 2)
        .unwrap();

    // Now read the full inline-metadata batch (including LENGTH_COL + MAX_SCORE_COL),
    // build a mixed Compact group, and corrupt its fallback inline LENGTH_COL from 2 -> 1
    // while keeping external metadata at length=2 and matching row counts!
    let full_batch = store
        .open_index_file(&posting_file_path(0))
        .await
        .unwrap()
        .read_range(0..2, None)
        .await
        .unwrap();
    let inline_group = PostingListGroup::new_compact_or_packed(
        full_batch,
        posting_reader.posting_tail_codec,
        posting_reader.block_size,
        true,
        None,
        None,
        Some((0, 2)),
    )
    .unwrap();
    let PostingListGroupStorage::Compact(inline_compact) = &inline_group.storage else {
        panic!("expected Compact storage with inline metadata");
    };
    let valid_fb = inline_compact.fallback.as_ref().unwrap();
    let mut cols: Vec<Arc<dyn arrow_array::Array>> = valid_fb.batch.columns().to_vec();
    let len_col_idx = valid_fb.batch.schema().index_of(LENGTH_COL).unwrap();
    cols[len_col_idx] = Arc::new(UInt32Array::from(vec![1u32]));
    let bad_fb_batch = RecordBatch::try_new(valid_fb.batch.schema(), cols).unwrap();
    let bad_compact = CompactPostingListGroup::from_serialized(
        inline_compact.num_slots,
        inline_compact.num_singletons,
        inline_compact.num_wide_freqs,
        inline_compact.block_size,
        inline_compact.posting_tail_codec,
        inline_compact.flags,
        inline_compact.data.clone(),
        Some(bad_fb_batch),
        None,
    )
    .unwrap();
    let bad_group = PostingListGroup {
        storage: PostingListGroupStorage::Compact(bad_compact),
    };
    let err = bad_group
        .validate_modern_doc_ids(start, Some(&external_lengths), 2)
        .expect_err("inline=1 vs external=2 fallback length mismatch must be rejected");
    assert!(
        err.to_string().contains("length"),
        "expected length mismatch error, got: {err}"
    );
}

#[tokio::test]
async fn test_overlapping_positional_singleton_readers_bounded_memory_pool() {
    use crate::scalar::inverted::search_memory::FtsSearchMemory;
    use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};

    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let mut builder = InnerBuilder::new(0, true, TokenSetFormat::default());
    builder.tokens.get_or_add("alpha");
    builder.tokens.get_or_add("beta");
    builder.posting_lists.push(PostingListBuilder::new(true));
    builder.posting_lists.push(PostingListBuilder::new(true));
    builder.docs.append(500, 6);
    builder.posting_lists[0].add(0, PositionRecorder::Position(vec![1, 4].into()));
    builder.posting_lists[1].add(0, PositionRecorder::Position(vec![2, 5].into()));
    builder.write(store.as_ref()).await.unwrap();

    let reader = store.open_index_file(&posting_file_path(0)).await.unwrap();
    let cache = LanceCache::with_capacity(1 << 20);
    let mut posting_reader = PostingListReader::try_new(reader, &cache).await.unwrap();
    posting_reader.modern_num_docs = Some(1);
    posting_reader.prewarm_posting_lists(true, 1).await.unwrap();

    // Two overlapping readers pin the same positional singleton under a bounded pool.
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(256 * 1024));
    let memory = FtsSearchMemory::for_pool(&pool).unwrap();
    let mut p1 = posting_reader
        .query_posting(0, true, &NoOpMetricsCollector)
        .await
        .unwrap();
    let mut p2 = posting_reader
        .query_posting(0, true, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(matches!(p1, QueryPosting::Singleton(_)));
    assert!(matches!(p2, QueryPosting::Singleton(_)));
    let pins = memory
        .pin_postings(&[p1.allocations(), p2.allocations()], false)
        .unwrap();
    let mut pins_iter = pins.into_iter();
    p1.pin_for_query(pins_iter.next().unwrap());
    p2.pin_for_query(pins_iter.next().unwrap());
    let reserved_both = pool.reserved();
    drop(p1);
    // Dropping the first reader must not underflow or panic; dropping the second releases all.
    assert!(pool.reserved() <= reserved_both);
    drop(p2);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn test_singleton_query_engine_parity_across_all_paths() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    // Build a positional modern index mixing singletons (including TF > 1 and
    // wide TF = 260) and multi-doc tokens so AND, OR, Phrase, Fuzzy/Group,
    // score_first_and (4 terms), MaxScore, total_hits, stale_row_stats, and
    // no_cache all execute against Compact singleton postings.
    let mut builder = InnerBuilder::new(0, true, TokenSetFormat::default());
    for tok in [
        "s1", "s2", "s3", "s4", "swide", "common", "fuzzya", "fuzzyb",
    ] {
        builder.tokens.get_or_add(tok);
        builder.posting_lists.push(PostingListBuilder::new(true));
    }
    for d in 0..300u32 {
        builder.docs.append(10_000 + d as u64, 16);
        builder.posting_lists[5].add(d, PositionRecorder::Position(vec![0, 5].into()));
        if d % 2 == 0 {
            builder.posting_lists[6].add(d, PositionRecorder::Position(vec![1].into()));
        }
    }
    // Doc 42 matches all singleton terms in consecutive positions for phrase & 4-term AND.
    builder.posting_lists[0].add(42, PositionRecorder::Position(vec![1, 6].into())); // s1 (TF=2)
    builder.posting_lists[1].add(42, PositionRecorder::Position(vec![2].into())); // s2 (TF=1)
    builder.posting_lists[2].add(42, PositionRecorder::Position(vec![3].into())); // s3 (TF=1)
    builder.posting_lists[3].add(42, PositionRecorder::Position(vec![4].into())); // s4 (TF=1)
    let wide_positions: Vec<u32> = (0..260u32).collect();
    builder.posting_lists[4].add(42, PositionRecorder::Position(wide_positions.into())); // swide (TF=260)
    builder.posting_lists[7].add(42, PositionRecorder::Position(vec![2].into())); // fuzzyb (singleton)
    builder.write(store.as_ref()).await.unwrap();

    let metadata = HashMap::from([
        (
            "partitions".to_owned(),
            serde_json::to_string(&vec![0u64]).unwrap(),
        ),
        (
            "params".to_owned(),
            serde_json::to_string(&InvertedIndexParams::default().with_position(true)).unwrap(),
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

    let warm_cache = Arc::new(LanceCache::with_capacity(1 << 24));
    let warm_index = InvertedIndex::load(store.clone(), None, warm_cache.as_ref())
        .await
        .unwrap();
    warm_index.partitions[0]
        .inverted_list
        .prewarm_posting_lists(true, 1)
        .await
        .unwrap();

    let uncached = Arc::new(LanceCache::no_cache());
    let uncached_index = InvertedIndex::load(store.clone(), None, uncached.as_ref())
        .await
        .unwrap();

    // Verify all queries produce bit-exact identical (row_id, score_bits) across
    // warm Compact-cached and uncached paths:
    // 1) 4-term AND (score_first_and), 2) Phrase slop=0, 3) Phrase slop=2,
    // 4) OR (MaxScore + classic WAND), 5) Wide TF singleton AND, 6) Duplicate term (PostingReuse),
    // 7) Fuzzy group AND (BulkGroup / GroupWindow).
    let cases: Vec<(&[&str], Operator, FtsSearchParams)> = vec![
        (
            &["s1", "s2", "s3", "s4"],
            Operator::And,
            FtsSearchParams::default().with_limit(Some(10)),
        ),
        (
            &["s1", "s2"],
            Operator::And,
            FtsSearchParams::default()
                .with_limit(Some(10))
                .with_phrase_slop(Some(0)),
        ),
        (
            &["s1", "s3"],
            Operator::And,
            FtsSearchParams::default()
                .with_limit(Some(10))
                .with_phrase_slop(Some(2)),
        ),
        (
            &["s1", "s2", "common"],
            Operator::Or,
            FtsSearchParams::default().with_limit(Some(10)),
        ),
        (
            &["swide", "common"],
            Operator::And,
            FtsSearchParams::default().with_limit(Some(10)),
        ),
        (
            &["s1", "s1", "common"],
            Operator::And,
            FtsSearchParams::default().with_limit(Some(10)),
        ),
        (
            &["fuzzya", "fuzzyb"],
            Operator::And,
            FtsSearchParams::default()
                .with_limit(Some(10))
                .with_fuzziness(Some(1)),
        ),
    ];
    for (terms, operator, params) in cases {
        let tokens = Arc::new(Tokens::new(
            terms.iter().map(|t| (*t).to_owned()).collect(),
            DocType::Text,
        ));
        let params = Arc::new(params);
        let (warm_ids, warm_scores) = warm_index
            .bm25_search(
                tokens.clone(),
                params.clone(),
                operator,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
            )
            .await
            .unwrap();
        let (uncached_ids, uncached_scores) = uncached_index
            .bm25_search(
                tokens,
                params,
                operator,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
            )
            .await
            .unwrap();
        let warm_pairs: Vec<(u64, u32)> = warm_ids
            .into_iter()
            .zip(warm_scores.into_iter().map(f32::to_bits))
            .collect();
        let uncached_pairs: Vec<(u64, u32)> = uncached_ids
            .into_iter()
            .zip(uncached_scores.into_iter().map(f32::to_bits))
            .collect();
        assert_eq!(warm_pairs, uncached_pairs, "parity mismatch for {terms:?}");
        assert!(
            warm_pairs.iter().any(|(id, _)| *id == 10_042),
            "expected doc 42 (row_id 10042) in results for {terms:?}: {warm_pairs:?}"
        );
    }

    // Verify stale_row_stats_for_terms on singleton + multi-doc terms.
    // Doc 42 has doc_length = 16 and appears in both "s1" (singleton) and "common" (multi-doc).
    let stale_rows = lance_select::RowAddrTreeMap::from_iter([10_042u64]);
    let (stale_tokens, stale_docs, row_freqs) = warm_index.partitions[0]
        .stale_row_stats_for_terms(
            &["s1".to_owned(), "common".to_owned()],
            &stale_rows,
            Some(&NoOpMetricsCollector),
        )
        .await
        .unwrap();
    assert_eq!(stale_tokens, 16);
    assert_eq!(stale_docs, 1);
    assert_eq!(row_freqs, vec![1, 1]);
}
