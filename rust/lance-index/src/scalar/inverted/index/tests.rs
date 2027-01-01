// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::scalar::inverted::document_tokenizer::DocType;
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use futures::stream;
use lance_core::ROW_ADDR;
use lance_core::cache::{LanceCache, QuickCacheBackend};
use lance_core::utils::tempfile::TempObjDir;
use lance_io::storage::Storage;

use crate::metrics::{LocalMetricsCollector, NoOpMetricsCollector};
use crate::prefilter::NoFilter;
use crate::scalar::ScalarIndex;
use crate::scalar::inverted::builder::{
    BLOCK_SIZE, InnerBuilder, InvertedIndexBuilder, PositionRecorder, doc_file_path,
    inverted_list_schema, inverted_list_schema_for_version_with_block_size,
    inverted_list_schema_for_version_with_block_size_and_impacts, posting_file_path,
    token_file_path,
};
use crate::scalar::inverted::encoding::{
    compress_positions, compress_posting_list_with_tail_codec,
    compress_posting_list_with_tail_codec_and_block_size, decompress_posting_list_with_tail_codec,
    encode_position_stream_block_into,
};
use crate::scalar::inverted::query::{FtsSearchParams, Operator};
use crate::scalar::lance_format::LanceIndexStore;
use arrow::array::{
    AsArray, GenericListBuilder, GenericStringBuilder, Int32Builder, LargeBinaryBuilder,
    ListBuilder, UInt32Builder,
};
use arrow::datatypes::{Float32Type, UInt32Type};
use arrow_array::{ArrayRef, Float32Array, RecordBatch, StringArray, UInt32Array, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::scalar::inverted::tokenizer::document_tokenizer::TextTokenizer;
use lance_tokenizer::{Language, SimpleTokenizer, StopWordFilter, TextAnalyzer};

use super::*;

const TEST_GROUP_TOKENS: usize = 128;

async fn write_single_partition_index(
    store: Arc<LanceIndexStore>,
    params: InvertedIndexParams,
    token_set_format: TokenSetFormat,
    token: &str,
    row_id: u64,
    results_are_row_addresses: bool,
) -> Result<Arc<InvertedIndex>> {
    let block_size = params.posting_block_size();
    let format_version = params.resolved_format_version();
    // The fixture is loaded below in the domain `results_are_row_addresses`
    // names, so its docs file has to carry that domain's column -- a segment
    // whose file and declared version disagree is rejected at load, which is
    // the point of writing it coherently here.
    let mut partition = InnerBuilder::new_with_format_version_and_block_size(
        0,
        false,
        token_set_format,
        format_version,
        block_size,
    )
    .with_identity_column(
        crate::scalar::inverted::InvertedIndexPlugin::identity_column_for_version(
            if results_are_row_addresses {
                crate::scalar::inverted::INVERTED_ROW_ADDR_DOMAIN_VERSION
            } else {
                0
            },
        ),
    );
    partition.tokens.get_or_add(token);
    let mut posting_list = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
        false,
        format_version.posting_tail_codec(),
        block_size,
    );
    posting_list.add(0, PositionRecorder::Count(1));
    partition.posting_lists.push(posting_list);
    partition.docs.append(row_id, 1);
    partition.write(store.as_ref()).await?;

    let metadata = HashMap::from([
        (
            "partitions".to_owned(),
            serde_json::to_string(&vec![0_u64]).unwrap(),
        ),
        ("params".to_owned(), serde_json::to_string(&params).unwrap()),
        (
            TOKEN_SET_FORMAT_KEY.to_owned(),
            token_set_format.to_string(),
        ),
        (
            POSTING_TAIL_CODEC_KEY.to_owned(),
            format_version.posting_tail_codec().as_str().to_owned(),
        ),
        (
            FTS_FORMAT_VERSION_KEY.to_owned(),
            format_version.index_version().to_string(),
        ),
        (POSTING_BLOCK_SIZE_KEY.to_owned(), block_size.to_string()),
    ]);
    let mut writer = store
        .new_index_file(METADATA_FILE, Arc::new(arrow_schema::Schema::empty()))
        .await?;
    writer.finish_with_metadata(metadata).await?;

    let cache = LanceCache::no_cache();
    let load = InvertedIndex::load(store, None, &cache);
    if results_are_row_addresses {
        load
    } else {
        load.in_legacy_row_id_domain()
    }
    .await
}

fn empty_doc_stream() -> SendableRecordBatchStream {
    let schema = Arc::new(Schema::new(vec![
        Field::new("doc", DataType::Utf8, true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    Box::pin(RecordBatchStreamAdapter::new(
        schema,
        stream::iter(Vec::<datafusion_common::Result<RecordBatch>>::new()),
    ))
}

async fn write_test_metadata(
    store: &Arc<LanceIndexStore>,
    partition_ids: Vec<u64>,
    params: InvertedIndexParams,
) {
    let format_version = params.resolved_format_version();
    let metadata = HashMap::from([
        (
            "partitions".to_owned(),
            serde_json::to_string(&partition_ids).unwrap(),
        ),
        ("params".to_owned(), serde_json::to_string(&params).unwrap()),
        (
            TOKEN_SET_FORMAT_KEY.to_owned(),
            TokenSetFormat::default().to_string(),
        ),
        (
            POSTING_TAIL_CODEC_KEY.to_owned(),
            format_version.posting_tail_codec().as_str().to_owned(),
        ),
        (
            FTS_FORMAT_VERSION_KEY.to_owned(),
            format_version.index_version().to_string(),
        ),
        (
            POSTING_BLOCK_SIZE_KEY.to_owned(),
            params.posting_block_size().to_string(),
        ),
    ]);
    let mut writer = store
        .new_index_file(METADATA_FILE, Arc::new(arrow_schema::Schema::empty()))
        .await
        .unwrap();
    writer.finish_with_metadata(metadata).await.unwrap();
}

/// The same index with every same-position group of compressed postings merged
/// into one posting up front, the form legacy lists still take, as the oracle
/// for the lazily iterated group.
fn with_eager_same_position_union(index: &InvertedIndex) -> Arc<InvertedIndex> {
    let mut eager = index.clone();
    eager.partitions = Arc::new(
        index
            .partitions
            .iter()
            .map(|partition| {
                Arc::new(InvertedPartition {
                    is_same_position_union_eager: true,
                    ..partition.as_ref().clone()
                })
            })
            .collect(),
    );
    Arc::new(eager)
}

/// Shared test memory pool wrapper that delegates every [`MemoryPool`] method
/// (including `memory_limit`, `register`, and `unregister`) to a finite
/// [`GreedyMemoryPool`] while recording peak reserved bytes.
#[derive(Debug)]
pub(in crate::scalar::inverted) struct PeakTrackingPool {
    inner: datafusion_execution::memory_pool::GreedyMemoryPool,
    peak: std::sync::atomic::AtomicUsize,
    grow_calls: std::sync::atomic::AtomicUsize,
    try_grow_calls: std::sync::atomic::AtomicUsize,
    shrink_calls: std::sync::atomic::AtomicUsize,
}

impl PeakTrackingPool {
    pub(in crate::scalar::inverted) fn new(limit: usize) -> Self {
        Self {
            inner: datafusion_execution::memory_pool::GreedyMemoryPool::new(limit),
            peak: std::sync::atomic::AtomicUsize::new(0),
            grow_calls: std::sync::atomic::AtomicUsize::new(0),
            try_grow_calls: std::sync::atomic::AtomicUsize::new(0),
            shrink_calls: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    fn record_peak(&self) {
        use datafusion_execution::memory_pool::MemoryPool as _;
        self.peak.fetch_max(self.inner.reserved(), Ordering::SeqCst);
    }

    pub(in crate::scalar::inverted) fn peak(&self) -> usize {
        self.peak.load(Ordering::SeqCst)
    }

    #[allow(dead_code)]
    pub(in crate::scalar::inverted) fn grow_calls(&self) -> usize {
        self.grow_calls.load(Ordering::SeqCst)
    }

    pub(in crate::scalar::inverted) fn try_grow_calls(&self) -> usize {
        self.try_grow_calls.load(Ordering::SeqCst)
    }

    pub(in crate::scalar::inverted) fn shrink_calls(&self) -> usize {
        self.shrink_calls.load(Ordering::SeqCst)
    }

    pub(in crate::scalar::inverted) fn reset_op_counts(&self) {
        self.grow_calls.store(0, Ordering::SeqCst);
        self.try_grow_calls.store(0, Ordering::SeqCst);
        self.shrink_calls.store(0, Ordering::SeqCst);
    }
}

impl std::fmt::Display for PeakTrackingPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.inner, f)
    }
}

impl datafusion_execution::memory_pool::MemoryPool for PeakTrackingPool {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn grow(
        &self,
        reservation: &datafusion_execution::memory_pool::MemoryReservation,
        additional: usize,
    ) {
        self.grow_calls.fetch_add(1, Ordering::SeqCst);
        self.inner.grow(reservation, additional);
        self.record_peak();
    }

    fn shrink(
        &self,
        reservation: &datafusion_execution::memory_pool::MemoryReservation,
        shrink: usize,
    ) {
        self.shrink_calls.fetch_add(1, Ordering::SeqCst);
        self.inner.shrink(reservation, shrink);
    }

    fn try_grow(
        &self,
        reservation: &datafusion_execution::memory_pool::MemoryReservation,
        additional: usize,
    ) -> datafusion_common::Result<()> {
        self.try_grow_calls.fetch_add(1, Ordering::SeqCst);
        let res = self.inner.try_grow(reservation, additional);
        if res.is_ok() {
            self.record_peak();
        }
        res
    }

    fn reserved(&self) -> usize {
        self.inner.reserved()
    }

    fn memory_limit(&self) -> datafusion_execution::memory_pool::MemoryLimit {
        self.inner.memory_limit()
    }

    fn register(&self, consumer: &datafusion_execution::memory_pool::MemoryConsumer) {
        self.inner.register(consumer);
    }

    fn unregister(&self, consumer: &datafusion_execution::memory_pool::MemoryConsumer) {
        self.inner.unregister(consumer);
    }
}

mod deferred_tie_tests;
mod flat_search;
mod format_and_builder;
mod grouping;
mod lifecycle;
mod physical_handle;
mod position_cache;
mod prewarm_cache;
mod prewarm_cache_size;
mod query;
mod same_position_union;
mod scoring;
mod stats;
