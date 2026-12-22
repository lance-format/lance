// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Regression test: `Scanner::fts_global_statistics` must bound peak heap
//! allocation to `O(W)` independent of total FTS segment count, rather than
//! retaining all `N` physical `InvertedIndex` handles concurrently.
//!
//! This file is a standalone integration binary so the counting global
//! allocator observes allocations without interference from sibling tests.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering};

use arrow_array::{RecordBatchIterator, record_batch};
use lance::Dataset;
use lance::dataset::builder::DatasetBuilder;
use lance::index::DatasetIndexExt;
use lance_core::utils::tempfile::TempStrDir;
use lance_index::IndexType;
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::FullTextSearchQuery;
use lance_index::scalar::inverted::InvertedIndexParams;
use lance_index::scalar::inverted::query::{FtsQuery, MatchQuery};
use lance_io::object_store::ObjectStoreParams;

struct CountingAllocator;

static LIVE_BYTES: AtomicIsize = AtomicIsize::new(0);
static PEAK_BYTES_SEEN: AtomicIsize = AtomicIsize::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let live = LIVE_BYTES.fetch_add(layout.size() as isize, Ordering::Relaxed)
            + layout.size() as isize;
        PEAK_BYTES_SEEN.fetch_max(live, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE_BYTES.fetch_sub(layout.size() as isize, Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

async fn measure_peak_extra_bytes<T>(fut: impl std::future::Future<Output = T>) -> (T, isize) {
    let live_before = LIVE_BYTES.load(Ordering::Relaxed);
    PEAK_BYTES_SEEN.store(live_before, Ordering::Relaxed);
    let result = fut.await;
    let peak = PEAK_BYTES_SEEN.load(Ordering::Relaxed) - live_before;
    (result, peak)
}

async fn build_multi_segment_dataset(uri: &str, num_segments: usize) {
    let params = InvertedIndexParams::default()
        .lower_case(true)
        .stem(false)
        .with_position(false);

    let make_segment = |seg: usize| {
        // Reverse lexical prefix tag so later segments displace earlier ones.
        let prefix_tag = format!("{:02}", 99 - seg);
        // 160 rows x 16 unique tokens/row = ~2,560 distinct tokens per segment
        // so each segment's FST + postings metadata is substantial.
        let ids: Vec<i32> = (0..160).map(|r| (seg * 160 + r) as i32).collect();
        let texts: Vec<String> = (0..160)
            .map(|r| {
                let mut doc = format!("sharedanchor pref{prefix_tag}{r:03}");
                for k in 0..16 {
                    doc.push_str(&format!(" seg{seg:02}r{r:03}tok{k:02}payloadvocab"));
                }
                doc
            })
            .collect();
        let batch = record_batch!(("id", Int32, ids), ("text", Utf8, texts)).unwrap();
        let schema = batch.schema();
        RecordBatchIterator::new(vec![Ok(batch)], schema)
    };

    let mut ds = Dataset::write(make_segment(0), uri, None).await.unwrap();
    ds.create_index(&["text"], IndexType::Inverted, None, &params, false)
        .await
        .unwrap();
    for seg in 1..num_segments {
        ds.append(make_segment(seg), None).await.unwrap();
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
    }
    assert_eq!(ds.load_indices().await.unwrap().len(), num_segments);
}

async fn open_uncached_serial(uri: &str) -> Dataset {
    DatasetBuilder::from_uri(uri)
        .with_index_cache_size_bytes(0)
        .with_metadata_cache_size_bytes(0)
        .with_store_params(ObjectStoreParams {
            io_parallelism: Some(1),
            ..Default::default()
        })
        .load()
        .await
        .unwrap()
}

#[tokio::test(flavor = "current_thread")]
async fn fts_global_statistics_peak_heap_is_bounded_across_segment_counts() {
    let dir4 = TempStrDir::default();
    let dir16 = TempStrDir::default();
    let dir32 = TempStrDir::default();

    build_multi_segment_dataset(dir4.as_str(), 4).await;
    build_multi_segment_dataset(dir16.as_str(), 16).await;
    build_multi_segment_dataset(dir32.as_str(), 32).await;

    let exact_query: FtsQuery = MatchQuery::new("sharedanchor".into())
        .with_column(Some("text".into()))
        .into();
    let fuzzy_prefix_query: FtsQuery = MatchQuery::new("pref".into())
        .with_column(Some("text".into()))
        .with_last_as_prefix(true)
        .with_max_expansions(50)
        .into();

    for (label, query) in [
        ("exact_match", exact_query),
        ("fuzzy_prefix_reverse_50", fuzzy_prefix_query),
    ] {
        let mut peaks = Vec::new();
        for (segments, dir) in [(4usize, &dir4), (16usize, &dir16), (32usize, &dir32)] {
            let ds = open_uncached_serial(dir.as_str()).await;
            let (encoded, peak_bytes) = measure_peak_extra_bytes(async {
                let mut scanner = ds.scan();
                scanner
                    .full_text_search(FullTextSearchQuery::new_query(query.clone()))
                    .unwrap();
                scanner.fts_global_statistics().await.unwrap()
            })
            .await;
            assert!(!encoded.is_empty());
            peaks.push((segments, peak_bytes));
        }

        let peak_4 = peaks[0].1;
        let peak_16 = peaks[1].1;
        let peak_32 = peaks[2].1;

        // With bounded O(W) retention (W=1 here), scaling from 4 -> 32 segments
        // (8x more segments) must stay flat rather than growing linearly with N.
        let allowed_32 = (peak_4 * 3).max(peak_4 + 1024 * 1024);
        assert!(
            peak_32 <= allowed_32,
            "{label}: peak extra heap grew linearly with segment count: \
             4-seg={peak_4} B, 16-seg={peak_16} B, 32-seg={peak_32} B (limit={allowed_32} B)"
        );
    }
}
