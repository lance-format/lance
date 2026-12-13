// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use arrow_array::{RecordBatch, StringArray, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use futures::{StreamExt, stream};
use lance_core::cache::LanceCache;
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::address::RowAddress;
use lance_core::utils::tempfile::TempDir;
use lance_core::utils::tokio::with_compute_concurrency;
use lance_core::{Error, ROW_ADDR, Result};
use lance_derive::async_trait;
use lance_io::object_store::ObjectStore;
use roaring::RoaringBitmap;

use super::*;
use crate::metrics::NoOpMetricsCollector;
use crate::progress::noop_progress;
use crate::scalar::inverted::DEFAULT_BLOCK_SIZE;
use crate::scalar::inverted::document_tokenizer::DocType;
use crate::scalar::inverted::index::{InvertedIndex, InvertedPartition};
use crate::scalar::inverted::query::{FtsSearchParams, Operator, Tokens};
use crate::scalar::lance_format::LanceIndexStore;
use crate::scalar::registry::VALUE_COLUMN_NAME;
use crate::scalar::{IndexFile, IndexReader, IndexStore, IndexWriter, OldIndexDataFilter};

#[derive(Default)]
pub(super) struct FinalizeTaskObserver {
    live_merges: AtomicUsize,
    peak_live_merges: AtomicUsize,
    live_copies: AtomicUsize,
    peak_live_copies: AtomicUsize,
    observed_copy_merge_overlap: AtomicBool,
}

pub(super) struct FinalizeTaskGuard {
    observer: Arc<FinalizeTaskObserver>,
    is_merge: bool,
}

impl Drop for FinalizeTaskGuard {
    fn drop(&mut self) {
        if self.is_merge {
            self.observer.live_merges.fetch_sub(1, Ordering::SeqCst);
        } else {
            self.observer.live_copies.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

impl FinalizeTaskObserver {
    pub(super) fn enter_merge(self: &Arc<Self>) -> FinalizeTaskGuard {
        let now = self.live_merges.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak_live_merges.fetch_max(now, Ordering::SeqCst);
        if self.live_copies.load(Ordering::SeqCst) > 0 {
            self.observed_copy_merge_overlap
                .store(true, Ordering::SeqCst);
        }
        FinalizeTaskGuard {
            observer: Arc::clone(self),
            is_merge: true,
        }
    }

    pub(super) fn enter_copy(self: &Arc<Self>) -> FinalizeTaskGuard {
        let now = self.live_copies.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak_live_copies.fetch_max(now, Ordering::SeqCst);
        if self.live_merges.load(Ordering::SeqCst) > 0 {
            self.observed_copy_merge_overlap
                .store(true, Ordering::SeqCst);
        }
        FinalizeTaskGuard {
            observer: Arc::clone(self),
            is_merge: false,
        }
    }
}

tokio::task_local! {
    pub(super) static FINALIZE_TASK_OBSERVER: Arc<FinalizeTaskObserver>;
}

fn make_text_batch(rows: &[(u64, String)]) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COLUMN_NAME, DataType::Utf8, false),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let texts = StringArray::from_iter_values(rows.iter().map(|(_, text)| text.as_str()));
    let addrs = UInt64Array::from_iter_values(rows.iter().map(|(addr, _)| *addr));
    RecordBatch::try_new(schema, vec![Arc::new(texts), Arc::new(addrs)]).unwrap()
}

fn batch_stream(batch: RecordBatch) -> SendableRecordBatchStream {
    let schema = batch.schema();
    Box::pin(RecordBatchStreamAdapter::new(
        schema,
        stream::iter([Ok(batch)]),
    ))
}

async fn run_fts_query(
    index: &InvertedIndex,
    tokens: &[&str],
    operator: Operator,
    phrase: bool,
) -> Vec<(u64, f32)> {
    let tokens = Arc::new(Tokens::new(
        tokens.iter().map(|t| t.to_string()).collect(),
        DocType::Text,
    ));
    let mut params = FtsSearchParams::new().with_limit(Some(100_000));
    if phrase {
        params = params.with_phrase_slop(Some(0));
    }
    let (row_ids, scores) = index
        .bm25_search(
            tokens,
            Arc::new(params),
            operator,
            Arc::new(crate::prefilter::NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    let mut hits: Vec<(u64, f32)> = row_ids.into_iter().zip(scores).collect();
    hits.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    hits
}

/// A soft constrained-cgroup target flushes previous state when a single valid
/// document exceeds the soft worker target, rather than failing, whereas an
/// explicit `memory_limit_mb` hard limit still rejects oversized documents.
#[tokio::test]
async fn test_soft_vs_hard_single_doc_memory_limit() -> Result<()> {
    let mut big_tokens = Vec::with_capacity(400);
    for i in 0..400 {
        big_tokens.push(format!("longtoken_{i:04}_payload"));
    }
    let big_doc = big_tokens.join(" ");
    let small_doc = "small alpha beta".to_string();

    // 1. Soft limit below big_doc size, hard single-doc cap well above it:
    //    accepts big_doc both as the first doc in an empty builder and after a
    //    preceding small doc (which flushes first).
    let mut soft_builder = InnerBuilder::new_with_format_version_and_block_size(
        0,
        true,
        TokenSetFormat::default(),
        InvertedListFormatVersion::V2,
        DEFAULT_BLOCK_SIZE,
    );
    let soft_limit = 4 * 1024u64;
    let hard_limit = 8 * 1024 * 1024u64;
    let mut tokenizer = InvertedIndexParams::default().with_position(true).build()?;

    let first_only = make_text_batch(&[(0, big_doc.clone())]);
    let mut flushed = 0usize;
    let mut docs_for_soft = vec![(0u64, big_doc.clone())];
    for (row_addr, text) in &docs_for_soft {
        let mut token_stream = tokenizer.token_stream_for_doc(text);
        let mut doc_tokens: Vec<String> = Vec::new();
        while token_stream.advance() {
            doc_tokens.push(token_stream.token().text.clone());
        }
        let doc_len = doc_tokens.len() as u32;
        assert!(doc_len > 0);
        // Simulate soft-limit admission: flush non-empty builder before a doc that
        // pushes above soft_limit, only erroring when > hard_limit.
        if soft_builder.memory_size() >= soft_limit && !soft_builder.docs.is_empty() {
            flushed += 1;
            soft_builder = InnerBuilder::new_with_format_version_and_block_size(
                flushed as u64,
                true,
                TokenSetFormat::default(),
                InvertedListFormatVersion::V2,
                DEFAULT_BLOCK_SIZE,
            );
        }
        soft_builder.docs.append(*row_addr, doc_len);
        for (pos, tok) in doc_tokens.into_iter().enumerate() {
            let tid = soft_builder.tokens.get_or_add(&tok);
            if tid as usize >= soft_builder.posting_lists.len() {
                soft_builder
                    .posting_lists
                    .resize_with(tid as usize + 1, || {
                        PostingListBuilder::new_with_posting_tail_codec_and_block_size(
                            true,
                            InvertedListFormatVersion::V2.posting_tail_codec(),
                            DEFAULT_BLOCK_SIZE,
                        )
                    });
            }
            soft_builder.posting_lists[tid as usize].add(
                soft_builder.docs.len() as u32 - 1,
                PositionRecorder::Position(vec![pos as u32].into()),
            );
        }
        assert!(soft_builder.memory_size() > soft_limit);
        assert!(soft_builder.memory_size() <= hard_limit);
    }
    drop(first_only);

    // Now test the real build pipeline: explicit memory_limit_mb is a hard
    // single-doc cap, while constrained policy separates soft flush target from
    // hard single-doc rejection (`single_doc_memory_limit_bytes == None`).
    let constrained = memory::resolve_build_memory_policy_for_limit(
        &InvertedIndexParams::default(),
        1,
        None,
        2048,
        None,
        4,
        Some(256 * 1024 * 1024),
    );
    assert_eq!(
        constrained.single_doc_memory_limit_bytes, None,
        "constrained cgroup policy must treat worker_memory_limit_bytes ({}) as soft flush target without hard single-doc rejection",
        constrained.worker_memory_limit_bytes,
    );
    assert!(constrained.worker_memory_limit_bytes <= 32 * 1024 * 1024);

    let explicit_params = InvertedIndexParams::default().memory_limit_mb(1);
    let explicit_policy = memory::resolve_build_memory_policy_for_limit(
        &explicit_params,
        1,
        None,
        2048,
        None,
        4,
        Some(256 * 1024 * 1024),
    );
    assert_eq!(
        explicit_policy.single_doc_memory_limit_bytes,
        Some(explicit_policy.worker_memory_limit_bytes),
        "explicit memory_limit_mb must preserve strict single-doc hard limit"
    );

    // End-to-end check: explicit tiny memory_limit_mb still rejects a huge single doc,
    // while a valid doc accepted after a small doc succeeds cleanly.
    let dir = TempDir::default();
    let store = LanceIndexStore::new(
        Arc::new(ObjectStore::local()),
        dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    );
    docs_for_soft.clear();
    docs_for_soft.push((0, small_doc));
    docs_for_soft.push((1, big_doc));
    let mut builder = InvertedIndexBuilder::new(
        InvertedIndexParams::default()
            .with_position(true)
            .num_workers(1)
            .memory_limit_mb(2),
    );
    builder
        .update(batch_stream(make_text_batch(&docs_for_soft)), &store, None)
        .await?;

    let huge_text = (0..30_000)
        .map(|i| format!("uniqueword_{i:06}_abcdefgh"))
        .collect::<Vec<_>>()
        .join(" ");
    let dir_err = TempDir::default();
    let store_err = LanceIndexStore::new(
        Arc::new(ObjectStore::local()),
        dir_err.obj_path(),
        Arc::new(LanceCache::no_cache()),
    );
    let mut hard_builder = InvertedIndexBuilder::new(
        InvertedIndexParams::default()
            .with_position(true)
            .num_workers(1)
            .memory_limit_mb(1),
    );
    let err = hard_builder
        .update(
            batch_stream(make_text_batch(&[(0, huge_text)])),
            &store_err,
            None,
        )
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("memory limit") || err.to_string().contains("single document"),
        "expected hard single-doc memory limit error, got: {err}"
    );
    Ok(())
}

/// V2 posting writes must flush intermediate RecordBatches when payload bytes
/// exceed `posting_batch_bytes`, even when token count is far below
/// `LANCE_FTS_POSTING_BATCH_ROWS`.
#[tokio::test]
async fn test_v2_posting_write_flushes_by_payload_bytes() -> Result<()> {
    let dir = TempDir::default();
    let raw_store = Arc::new(LanceIndexStore::new(
        Arc::new(ObjectStore::local()),
        dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    ));
    let store = Arc::new(SlowStore::new(
        raw_store.clone(),
        Duration::ZERO,
        Duration::ZERO,
    ));

    let mut inner = InnerBuilder::new_with_format_version_and_block_size(
        0,
        true,
        TokenSetFormat::default(),
        InvertedListFormatVersion::V2,
        DEFAULT_BLOCK_SIZE,
    );
    // 40 tokens, each appearing in 150 docs with multiple positions ->
    // well below LANCE_FTS_POSTING_BATCH_ROWS (10_000) but > 32 KiB payload.
    for doc_id in 0..150u32 {
        inner.docs.append(u64::from(doc_id), 80);
    }
    for tok in 0..40u32 {
        let tid = inner.tokens.get_or_add(&format!("term_{tok:03}"));
        let mut pb = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
            true,
            InvertedListFormatVersion::V2.posting_tail_codec(),
            DEFAULT_BLOCK_SIZE,
        );
        for doc_id in 0..150u32 {
            pb.add(
                doc_id,
                PositionRecorder::Position(vec![tok, tok + 40].into()),
            );
        }
        assert_eq!(tid as usize, inner.posting_lists.len());
        inner.posting_lists.push(pb);
    }

    let write_options = PartitionWriteOptions {
        posting_batch_bytes: 2 * 1024,
        write_queue_size: 1,
        sequential_writes: true,
    };
    let files = inner
        .write_to_with_options(store.as_ref(), PartitionWriteTarget::Final, write_options)
        .await?;
    assert_eq!(files.len(), 3);
    assert!(
        store.posting_batches_written.load(Ordering::SeqCst) > 1,
        "V2 posting write must flush multiple RecordBatches when payload exceeds posting_batch_bytes (got {})",
        store.posting_batches_written.load(Ordering::SeqCst),
    );

    // Reload as InvertedPartition and verify exact posting decode parity.
    let reader = raw_store.open_index_file(&posting_file_path(0)).await?;
    assert_eq!(reader.num_rows(), 40);
    let part = InvertedPartition::load(
        raw_store,
        0,
        None,
        &LanceCache::no_cache(),
        TokenSetFormat::default(),
    )
    .await?;
    assert_eq!(part.tokens.len(), 40);
    let posting = part
        .inverted_list
        .posting_list(0, true, &NoOpMetricsCollector)
        .await?;
    assert_eq!(posting.len(), 150);
    Ok(())
}

/// Streaming single-partition filtered rewrite (`stream_filter_rewrite_to`)
/// must match the in-memory `into_builder` + `filter_old_data` rewrite bit-for-bit
/// on a skewed positional partition with real deletions, and return `Ok(None)`
/// when all documents are filtered out.
#[tokio::test]
async fn test_stream_filter_rewrite_parity_skewed_positional_and_empty() -> Result<()> {
    let src_dir = TempDir::default();
    let src_store = Arc::new(LanceIndexStore::new(
        Arc::new(ObjectStore::local()),
        src_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    ));

    // Build a skewed positional V2 partition across 4 fragments (0..4), 60 docs/frag.
    // Hot terms ("common_a", "common_b") appear multiple times in nearly every doc,
    // while rare terms appear in only 1-3 docs.
    let mut rows = Vec::with_capacity(240);
    for frag in 0..4u32 {
        for off in 0..60u32 {
            let row_addr = u64::from(RowAddress::new_from_parts(frag, off));
            let text = format!(
                "commona commonb commona phraseleft phraseright rare{} frag{} commonb",
                (frag * 60 + off) % 45,
                frag
            );
            rows.push((row_addr, text));
        }
    }
    let params = InvertedIndexParams::default()
        .with_position(true)
        .num_workers(1)
        .format_version(InvertedListFormatVersion::V2);
    let mut builder = InvertedIndexBuilder::new(params.clone());
    builder
        .update(
            batch_stream(make_text_batch(&rows)),
            src_store.as_ref(),
            None,
        )
        .await?;

    let src_index = InvertedIndex::load(src_store.clone(), None, &LanceCache::no_cache()).await?;
    assert_eq!(src_index.partition_count(), 1);
    let part_id = src_index.partition_ids()[0];

    // Filter keeps fragments {0, 2, 3} (drops fragment 1) AND deletes every 3rd row in frag 0.
    let mut to_keep = RoaringBitmap::new();
    to_keep.extend([0u32, 2, 3]);
    let mut deleted_rows = lance_select::RowAddrTreeMap::new();
    for off in (0..60u32).step_by(3) {
        deleted_rows.insert(u64::from(RowAddress::new_from_parts(0, off)));
    }
    let filter = OldIndexDataFilter::RowAddresses {
        to_keep,
        deleted_rows,
        to_remove: RoaringBitmap::from_iter([1u32]),
    };

    // 1. Streaming filtered rewrite with tiny read chunk target (forces weighted
    //    chunk splits on skewed hot terms) and tiny posting batch bytes.
    let stream_dir = TempDir::default();
    let stream_store = Arc::new(LanceIndexStore::new(
        Arc::new(ObjectStore::local()),
        stream_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    ));
    let part_for_stream = InvertedPartition::load(
        src_store.clone(),
        part_id,
        None,
        &LanceCache::no_cache(),
        TokenSetFormat::default(),
    )
    .await?;
    let stream_files = part_for_stream
        .stream_filter_rewrite_to(
            stream_store.as_ref(),
            0,
            &posting_file_path(0),
            &token_file_path(0),
            &doc_file_path(0),
            InvertedListFormatVersion::V2,
            Some(&filter),
            1024,
            8,
            512,
        )
        .await?
        .expect("non-empty filtered partition must produce files");
    assert_eq!(stream_files.len(), 3);
    let meta_builder = InvertedIndexBuilder::from_existing_index(
        params.clone(),
        None,
        vec![0],
        TokenSetFormat::default(),
        None,
        RoaringBitmap::new(),
    )
    .with_format_version(InvertedListFormatVersion::V2);
    meta_builder
        .write_metadata(stream_store.as_ref(), &[0])
        .await?;

    // 2. Reference in-memory rewrite.
    let ref_dir = TempDir::default();
    let ref_store = Arc::new(LanceIndexStore::new(
        Arc::new(ObjectStore::local()),
        ref_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    ));
    let part_for_ref = InvertedPartition::load(
        src_store.clone(),
        part_id,
        None,
        &LanceCache::no_cache(),
        TokenSetFormat::default(),
    )
    .await?;
    let mut ref_inner = part_for_ref
        .into_builder_for_format(InvertedListFormatVersion::V2)
        .await?;
    ref_inner.id = 0;
    ref_inner.filter_old_data(&filter).await?;
    ref_inner.write(ref_store.as_ref()).await?;
    meta_builder
        .write_metadata(ref_store.as_ref(), &[0])
        .await?;

    let stream_idx =
        InvertedIndex::load(stream_store.clone(), None, &LanceCache::no_cache()).await?;
    let ref_idx = InvertedIndex::load(ref_store.clone(), None, &LanceCache::no_cache()).await?;

    for (terms, op, phrase, expect_non_empty) in [
        (&["commona"][..], Operator::Or, false, true),
        (&["commona", "rare7"][..], Operator::And, false, true),
        (&["frag1"][..], Operator::Or, false, false),
        (
            &["phraseleft", "phraseright"][..],
            Operator::And,
            true,
            true,
        ),
        (&["commona", "commonb"][..], Operator::And, true, true),
    ] {
        let got = run_fts_query(&stream_idx, terms, op, phrase).await;
        let expected = run_fts_query(&ref_idx, terms, op, phrase).await;
        assert_eq!(got.len(), expected.len());
        if expect_non_empty {
            assert!(!got.is_empty(), "expected hits for {terms:?}");
        } else {
            assert!(got.is_empty(), "expected zero hits for deleted {terms:?}");
        }
        for ((g_id, g_score), (e_id, e_score)) in got.iter().zip(expected.iter()) {
            assert_eq!(g_id, e_id);
            assert!((g_score - e_score).abs() < 1e-5, "{g_score} vs {e_score}");
            // Verify zero deleted-row leakage from fragment 1 or deleted frag-0 offsets.
            let addr = RowAddress::from(*g_id);
            assert_ne!(addr.fragment_id(), 1);
            if addr.fragment_id() == 0 {
                assert_ne!(addr.row_offset() % 3, 0);
            }
        }
    }

    // 3. Full-filter-to-empty must return Ok(None).
    let empty_dir = TempDir::default();
    let empty_store = Arc::new(LanceIndexStore::new(
        Arc::new(ObjectStore::local()),
        empty_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    ));
    let part_for_empty = InvertedPartition::load(
        src_store.clone(),
        part_id,
        None,
        &LanceCache::no_cache(),
        TokenSetFormat::default(),
    )
    .await?;
    let drop_all = OldIndexDataFilter::Fragments {
        to_keep: RoaringBitmap::new(),
        to_remove: RoaringBitmap::from_iter([0u32, 1, 2, 3]),
    };
    let empty_res = part_for_empty
        .stream_filter_rewrite_to(
            empty_store.as_ref(),
            0,
            &posting_file_path(0),
            &token_file_path(0),
            &doc_file_path(0),
            InvertedListFormatVersion::V2,
            Some(&drop_all),
            1024,
            8,
            512,
        )
        .await?;
    assert!(empty_res.is_none());
    Ok(())
}

/// Bind a known value and snapshot to each physical document ordinal.
#[derive(Debug)]
struct IdentityPayload {
    version: u64,
    largest_request: AtomicUsize,
}

#[async_trait]
impl crate::scalar::lance_format::FtsDocumentColumns for IdentityPayload {
    fn schema(&self, documents: &Schema) -> Arc<Schema> {
        let mut fields = documents.fields.to_vec();
        fields.push(Arc::new(Field::new("payload", DataType::UInt64, false)));
        fields.push(Arc::new(Field::new(
            "wide",
            DataType::FixedSizeBinary(1024),
            false,
        )));
        Arc::new(Schema::new_with_metadata(
            fields,
            HashMap::from([(
                super::super::COVERING_SOURCE.into(),
                self.version.to_string(),
            )]),
        ))
    }

    async fn append(&self, documents: RecordBatch, schema: Arc<Schema>) -> Result<RecordBatch> {
        let mut arrays = documents.columns().to_vec();
        let ids = documents[ROW_ADDR].as_primitive::<arrow_array::types::UInt64Type>();
        arrays.push(Arc::new(UInt64Array::from_iter_values(
            ids.values().iter().map(|id| id + self.version),
        )));
        self.largest_request
            .fetch_max(documents.num_rows(), Ordering::Relaxed);
        let mut wide = arrow_array::builder::FixedSizeBinaryBuilder::with_capacity(ids.len(), 1024);
        for &id in ids.values() {
            let mut value = [0; 1024];
            value[..8].copy_from_slice(&(id + self.version).to_le_bytes());
            wide.append_value(value)?;
        }
        arrays.push(Arc::new(wide.finish()));
        Ok(RecordBatch::try_new(schema, arrays)?)
    }
}

/// An unchanged oversized modern partition in `merge_existing_segments` must be
/// copied directly through a non-local streaming store without decoding its
/// posting lists.
#[rstest::rstest]
#[case::plain(false, false, 3)]
#[case::covering(true, false, 2)]
#[case::filtered_covering(true, true, 0)]
#[tokio::test]
async fn test_merge_existing_segments_copies_oversized_unchanged_partition_streaming_store(
    #[case] covering: bool,
    #[case] filter_source: bool,
    #[case] expected_copies: usize,
) -> Result<()> {
    let params = InvertedIndexParams::default()
        .with_position(true)
        .stem(false)
        .num_workers(1)
        .memory_limit_mb(1)
        .format_version(InvertedListFormatVersion::V2);

    // Build source 0 large enough that estimated_decoded_bytes >= 1 MiB.
    let src0_dir = TempDir::default();
    let src0_raw = LanceIndexStore::new(
        Arc::new(ObjectStore::local()),
        src0_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    );
    let src0_raw = Arc::new(if covering {
        src0_raw.with_fts_document_columns(Arc::new(IdentityPayload {
            version: 1,
            largest_request: AtomicUsize::new(0),
        }))
    } else {
        src0_raw
    });
    let mut rows0 = Vec::with_capacity(9_000);
    for i in 0..9_000u32 {
        let addr = u64::from(RowAddress::new_from_parts(0, i));
        let text = format!(
            "oversizedanchor alpha{} beta{} gamma{} delta{} epsilon{}",
            i % 900,
            (i * 7) % 900,
            (i * 13) % 900,
            (i * 19) % 900,
            i
        );
        rows0.push((addr, text));
    }
    let mut b0 = InvertedIndexBuilder::new(params.clone().memory_limit_mb(16));
    b0.update(
        batch_stream(make_text_batch(&rows0)),
        src0_raw.as_ref(),
        None,
    )
    .await?;

    // Build small source 1 so merge_source_stream has 2 sources and enters
    // merge_existing_segments rather than single-source passthrough.
    let src1_dir = TempDir::default();
    let src1_raw = Arc::new(LanceIndexStore::new(
        Arc::new(ObjectStore::local()),
        src1_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    ));
    let rows1 = vec![(
        u64::from(RowAddress::new_from_parts(1, 0)),
        "smalltailmarker oversizedanchor".to_string(),
    )];
    let mut b1 = InvertedIndexBuilder::new(params.clone());
    b1.update(
        batch_stream(make_text_batch(&rows1)),
        src1_raw.as_ref(),
        None,
    )
    .await?;

    // Wrap source 0 with SlowStore (disabling renames) to exercise non-local
    // streaming copy and count the files copied from the oversized partition.
    let src0_store = Arc::new(SlowStore::new(src0_raw, Duration::ZERO, Duration::ZERO));
    let idx0 = InvertedIndex::load(src0_store.clone(), None, &LanceCache::no_cache()).await?;
    assert_eq!(idx0.partition_count(), 1);
    let idx1 = InvertedIndex::load(src1_raw.clone(), None, &LanceCache::no_cache()).await?;

    let dest_dir = TempDir::default();
    let dest_raw = LanceIndexStore::new(
        Arc::new(ObjectStore::local()),
        dest_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    );
    let payload = Arc::new(IdentityPayload {
        version: 0,
        largest_request: AtomicUsize::new(0),
    });
    let dest_raw = Arc::new(if covering {
        dest_raw.with_fts_document_columns(payload.clone())
    } else {
        dest_raw
    });
    let dest_store: Arc<dyn IndexStore> = if covering {
        dest_raw.clone()
    } else {
        Arc::new(SlowStore::new(
            dest_raw.clone(),
            Duration::ZERO,
            Duration::ZERO,
        ))
    };
    let est = estimate_partition_decoded_bytes(&idx0.partitions[0]);
    assert!(
        est >= 1024 * 1024,
        "expected source 0 estimated decoded bytes >= 1 MiB, got {est}"
    );

    let mut merge_builder = InvertedIndexBuilder::new(params.clone())
        .with_format_version(InvertedListFormatVersion::V2);
    let deleted = u64::from(RowAddress::new_from_parts(0, 37));
    let filter = filter_source.then(|| {
        let mut deleted_rows = lance_select::RowAddrTreeMap::new();
        deleted_rows.insert(deleted);
        OldIndexDataFilter::RowAddresses {
            to_keep: RoaringBitmap::from_iter([0]),
            deleted_rows,
            to_remove: RoaringBitmap::new(),
        }
    });
    let sources = stream::iter([Ok((idx0, filter)), Ok((idx1, None))]).boxed();
    let empty_batch = make_text_batch(&[]);
    merge_builder
        .update_from_source_stream(
            batch_stream(empty_batch),
            dest_store.as_ref(),
            sources,
            None,
        )
        .await?;

    assert_eq!(
        src0_store.copy_count.load(Ordering::SeqCst),
        expected_copies,
        "unexpected number of files copied from the oversized source"
    );

    let merged = InvertedIndex::load(dest_raw.clone(), None, &LanceCache::no_cache()).await?;
    if covering {
        // A single gather must fit inside the entire configured 1 MiB worker budget.
        // Check the request handed to the provider, before the file writer can split it.
        let max_rows = payload.largest_request.load(Ordering::Relaxed);
        assert!(
            max_rows > 1 && max_rows * 1024 <= 1 << 20,
            "requested {max_rows} wide values"
        );
        let mut seen = Vec::new();
        for id in merged.partition_ids() {
            let docs = dest_raw.open_index_file(&doc_file_path(id)).await?;
            assert_eq!(
                docs.schema()
                    .metadata
                    .get(super::super::COVERING_SOURCE)
                    .map(String::as_str),
                Some("0")
            );
            let batch = docs
                .read_range(0..docs.num_rows(), Some(&[ROW_ADDR, "payload", "wide"]))
                .await?;
            assert_eq!(batch[ROW_ADDR].as_ref(), batch["payload"].as_ref());
            let wide = batch["wide"].as_fixed_size_binary();
            for (ordinal, &id) in batch[ROW_ADDR]
                .as_primitive::<arrow_array::types::UInt64Type>()
                .values()
                .iter()
                .enumerate()
            {
                assert_eq!(wide.value(ordinal)[..8], id.to_le_bytes());
            }
            seen.extend_from_slice(
                batch["payload"]
                    .as_primitive::<arrow_array::types::UInt64Type>()
                    .values(),
            );
        }
        seen.sort_unstable();
        assert_eq!(
            seen,
            rows0
                .iter()
                .chain(&rows1)
                .map(|row| row.0)
                .filter(|id| !filter_source || *id != deleted)
                .collect::<Vec<_>>()
        );
    }
    let hits_tail = run_fts_query(&merged, &["smalltailmarker"], Operator::Or, false).await;
    assert_eq!(
        hits_tail.len(),
        1,
        "merged partitions: {:?}, docs per part: {:?}, tokens per part: {:?}",
        merged.partition_ids(),
        merged
            .partitions
            .iter()
            .map(|p| p.docs.len())
            .collect::<Vec<_>>(),
        merged
            .partitions
            .iter()
            .map(|p| p.tokens.len())
            .collect::<Vec<_>>(),
    );
    let hits_anchor = run_fts_query(&merged, &["oversizedanchor"], Operator::Or, false).await;
    assert_eq!(
        hits_anchor.len(),
        rows0.len() + rows1.len() - usize::from(filter_source)
    );
    Ok(())
}

/// `consolidate_group` must flush before decoding when the incoming member would
/// exceed `memory_limit_bytes`, keep every emitted ID inside `group.reserved_ids`,
/// and handle an empty trailing member cleanly without emitting an empty file or
/// panicking.
#[tokio::test]
async fn test_consolidate_group_pre_decode_flush_and_empty_trailing_member() -> Result<()> {
    let dir = TempDir::default();
    let object_store = Arc::new(ObjectStore::local());
    let store = Arc::new(LanceIndexStore::new(
        object_store.clone(),
        dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    ));
    let store_dyn: Arc<dyn IndexStore> = store.clone();

    let params = InvertedIndexParams::default()
        .with_position(true)
        .num_workers(1)
        .format_version(InvertedListFormatVersion::V2);

    // Stage 2 non-empty partitions (ids 0, 1) and 1 empty trailing partition (id 2).
    let mut members = Vec::new();
    for (part_id, docs) in [
        (0u64, vec![(0u64, "alpha beta gamma".to_string())]),
        (1u64, vec![(1u64, "delta epsilon alpha".to_string())]),
        (2u64, Vec::new()),
    ] {
        let mut inner = InnerBuilder::new_with_format_version_and_block_size(
            part_id,
            true,
            TokenSetFormat::default(),
            InvertedListFormatVersion::V2,
            DEFAULT_BLOCK_SIZE,
        );
        for (row_addr, text) in docs {
            let tokens: Vec<&str> = text.split_whitespace().collect();
            let doc_id = inner.docs.len() as u32;
            inner.docs.append(row_addr, tokens.len() as u32);
            for (pos, tok) in tokens.into_iter().enumerate() {
                let tid = inner.tokens.get_or_add(tok);
                if tid as usize >= inner.posting_lists.len() {
                    inner.posting_lists.resize_with(tid as usize + 1, || {
                        PostingListBuilder::new_with_posting_tail_codec_and_block_size(
                            true,
                            InvertedListFormatVersion::V2.posting_tail_codec(),
                            DEFAULT_BLOCK_SIZE,
                        )
                    });
                }
                inner.posting_lists[tid as usize]
                    .add(doc_id, PositionRecorder::Position(vec![pos as u32].into()));
            }
        }
        let files = inner
            .write_to(store.as_ref(), PartitionWriteTarget::Staged)
            .await?;
        let stored_bytes: u64 = files.iter().map(|f| f.size_bytes).sum();
        let max_file_bytes = files.iter().map(|f| f.size_bytes).max().unwrap_or(0);
        members.push(StagedPartition {
            old_id: part_id,
            stored_bytes,
            max_file_bytes,
        });
    }

    let group = ConsolidationGroup {
        members,
        reserved_ids: 20..23,
    };
    let budget = FinalizeBudget::new(1 << 30, 1 << 20);
    let file_progress = FileProgress {
        completed: tokio::sync::Mutex::new(0),
        progress: noop_progress(),
    };
    // 1-byte limit forces pre-decode flush before member 1, and member 2 is empty.
    let (ids, _files) = consolidate_group(
        store_dyn.clone(),
        group.clone(),
        &budget,
        1,
        TokenSetFormat::default(),
        InvertedListFormatVersion::V2,
        PartitionWriteOptions::default(),
        &file_progress,
        ConsolidationSource::Stored(&store_dyn, PartitionWriteTarget::Staged),
    )
    .await?;

    assert!(
        !ids.is_empty() && ids.len() <= 2,
        "empty trailing member should not produce a 3rd partition: {ids:?}"
    );
    for id in &ids {
        assert!(
            group.reserved_ids.contains(id),
            "emitted id {id} outside reserved range {:?}",
            group.reserved_ids
        );
    }

    let meta_builder = InvertedIndexBuilder::from_existing_index(
        params,
        None,
        ids.clone(),
        TokenSetFormat::default(),
        None,
        RoaringBitmap::new(),
    )
    .with_format_version(InvertedListFormatVersion::V2);
    meta_builder.write_metadata(store.as_ref(), &ids).await?;
    let loaded = InvertedIndex::load(store, None, &LanceCache::no_cache()).await?;
    let hits = run_fts_query(&loaded, &["alpha"], Operator::Or, false).await;
    assert_eq!(hits.len(), 2);
    Ok(())
}

struct CountingWriter {
    inner: Box<dyn IndexWriter>,
    batch_counter: Option<Arc<AtomicUsize>>,
}

#[async_trait]
impl IndexWriter for CountingWriter {
    async fn write_record_batch(&mut self, batch: RecordBatch) -> Result<u64> {
        if let Some(counter) = &self.batch_counter {
            counter.fetch_add(1, Ordering::SeqCst);
        }
        self.inner.write_record_batch(batch).await
    }

    async fn finish(&mut self) -> Result<IndexFile> {
        self.inner.finish().await
    }

    async fn finish_with_metadata(
        &mut self,
        metadata: HashMap<String, String>,
    ) -> Result<IndexFile> {
        self.inner.finish_with_metadata(metadata).await
    }
}

#[derive(Debug, Clone)]
struct SlowStore {
    inner: Arc<dyn IndexStore>,
    open_delay: Duration,
    copy_delay: Duration,
    fail_on_path_contains: Option<String>,
    failed_once: Arc<AtomicBool>,
    copy_count: Arc<AtomicUsize>,
    posting_batches_written: Arc<AtomicUsize>,
    opened_paths: Arc<Mutex<Vec<String>>>,
}

impl SlowStore {
    fn new(inner: Arc<dyn IndexStore>, open_delay: Duration, copy_delay: Duration) -> Self {
        Self {
            inner,
            open_delay,
            copy_delay,
            fail_on_path_contains: None,
            failed_once: Arc::new(AtomicBool::new(false)),
            copy_count: Arc::new(AtomicUsize::new(0)),
            posting_batches_written: Arc::new(AtomicUsize::new(0)),
            opened_paths: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn fail_once_on(mut self, needle: &str) -> Self {
        self.fail_on_path_contains = Some(needle.to_string());
        self
    }

    fn unwrap_dest(dest: &dyn IndexStore) -> &dyn IndexStore {
        dest.as_any()
            .downcast_ref::<Self>()
            .map(|s| s.inner.as_ref())
            .unwrap_or(dest)
    }
}

impl DeepSizeOf for SlowStore {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.inner.deep_size_of_children(context)
    }
}

#[async_trait]
impl IndexStore for SlowStore {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn clone_arc(&self) -> Arc<dyn IndexStore> {
        Arc::new(self.clone())
    }

    fn io_parallelism(&self) -> usize {
        self.inner.io_parallelism()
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
        schema: Arc<Schema>,
    ) -> Result<Box<dyn IndexWriter>> {
        if let Some(needle) = &self.fail_on_path_contains
            && name.contains(needle)
            && !self.failed_once.swap(true, Ordering::SeqCst)
        {
            return Err(Error::io(format!("injected pre-root failure on {name}")));
        }
        let inner = self.inner.new_index_file(name, schema).await?;
        let batch_counter = name
            .ends_with(INVERT_LIST_FILE)
            .then(|| self.posting_batches_written.clone());
        Ok(Box::new(CountingWriter {
            inner,
            batch_counter,
        }))
    }

    async fn open_index_file(&self, name: &str) -> Result<Arc<dyn IndexReader>> {
        self.opened_paths.lock().unwrap().push(name.to_string());
        if !self.open_delay.is_zero() && name.starts_with(STAGED_PARTITION_DIR) {
            tokio::time::sleep(self.open_delay).await;
        }
        self.inner.open_index_file(name).await
    }

    async fn copy_index_file(&self, name: &str, dest_store: &dyn IndexStore) -> Result<IndexFile> {
        self.copy_count.fetch_add(1, Ordering::SeqCst);
        if !self.copy_delay.is_zero() {
            tokio::time::sleep(self.copy_delay).await;
        }
        self.inner
            .copy_index_file(name, Self::unwrap_dest(dest_store))
            .await
    }

    async fn copy_index_file_to(
        &self,
        name: &str,
        new_name: &str,
        dest_store: &dyn IndexStore,
    ) -> Result<IndexFile> {
        self.copy_count.fetch_add(1, Ordering::SeqCst);
        if !self.copy_delay.is_zero() {
            tokio::time::sleep(self.copy_delay).await;
        }
        self.inner
            .copy_index_file_to(name, new_name, Self::unwrap_dest(dest_store))
            .await
    }

    async fn rename_index_file(&self, name: &str, new_name: &str) -> Result<IndexFile> {
        Err(Error::internal(format!(
            "rename disabled in SlowStore for {name} -> {new_name}"
        )))
    }

    async fn delete_index_file(&self, name: &str) -> Result<()> {
        self.inner.delete_index_file(name).await
    }

    async fn list_files_with_sizes(&self) -> Result<Vec<IndexFile>> {
        self.inner.list_files_with_sizes().await
    }
}

/// Gate 2 Mandatory Item #1:
/// `finalize_staged_partitions` must cap spawned live merge tasks by
/// `get_num_compute_intensive_cpus()` independently of `plan.groups.len()`,
/// while overlapping copies with merges, and handle pre-root failure + retry
/// returning complete published files.
#[tokio::test]
async fn test_finalize_staged_partitions_caps_merge_tasks_and_overlaps_copies() -> Result<()> {
    let src_dir = TempDir::default();
    let dst_dir = TempDir::default();
    let object_store = Arc::new(ObjectStore::local());
    let src_raw = Arc::new(LanceIndexStore::new(
        object_store.clone(),
        src_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    ));
    let dst_raw = Arc::new(LanceIndexStore::new(
        object_store.clone(),
        dst_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    ));

    // memory_limit_mb(8) => total_budget = 8 MiB (8 units),
    // group_max_decoded = 2 MiB, candidate_max_stored = ~1.33 MiB.
    let params = InvertedIndexParams::default()
        .with_position(true)
        .num_workers(1)
        .memory_limit_mb(8)
        .format_version(InvertedListFormatVersion::V2);

    // Stage 10 medium partitions (~450 KiB stored each => 2 per group => 5 merge groups)
    // plus 2 large partitions (>= 1.4 MiB stored each => 2 copy tasks).
    let make_staged = |store: Arc<LanceIndexStore>,
                       frag: u32,
                       num_docs: u32,
                       words_per_doc: usize,
                       params: InvertedIndexParams| async move {
        let mut rows = Vec::with_capacity(num_docs as usize);
        for off in 0..num_docs {
            let addr = u64::from(RowAddress::new_from_parts(frag, off));
            let mut text = String::with_capacity(words_per_doc * 12);
            text.push_str("finalizeanchor");
            for w in 0..words_per_doc {
                text.push(' ');
                text.push_str(&format!("f{frag}w{}", (off as usize * 17 + w * 31) % 3000));
            }
            rows.push((addr, text));
        }
        let mask = u64::from(RowAddress::new_from_parts(frag, 0));
        let mut builder = InvertedIndexBuilder::new_with_fragment_mask(params, Some(mask));
        builder
            .update(batch_stream(make_text_batch(&rows)), store.as_ref(), None)
            .await
    };

    for frag in 0..10u32 {
        make_staged(src_raw.clone(), frag, 550, 28, params.clone()).await?;
    }
    for frag in 10..12u32 {
        make_staged(src_raw.clone(), frag, 4_500, 40, params.clone()).await?;
    }

    // Verify the staged layout actually plans > 2 merge groups AND >= 2 copies.
    let staged_files = src_raw.list_files_with_sizes().await?;
    let mut part_sizes: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
    for f in &staged_files {
        if let Some(rest) = f
            .path
            .strip_prefix(&format!("{STAGED_PARTITION_DIR}/part_"))
            && let Some((id_str, suffix)) = rest.split_once('_')
            && PARTITION_FILE_SUFFIXES.contains(&suffix)
            && let Ok(id) = id_str.parse::<u64>()
        {
            let entry = part_sizes.entry(id).or_default();
            entry.0 += f.size_bytes;
            entry.1 = entry.1.max(f.size_bytes);
        }
    }
    let staged_parts: Vec<StagedPartition> = part_sizes
        .into_iter()
        .map(|(old_id, (stored_bytes, max_file_bytes))| StagedPartition {
            old_id,
            stored_bytes,
            max_file_bytes,
        })
        .collect();
    let (cand_max, group_max) = consolidation_limits(8 * 1024 * 1024, 8 * 1024 * 1024);
    let plan = plan_finalize(staged_parts, cand_max, group_max);
    assert!(
        plan.groups.len() > 2,
        "expected > 2 merge groups to test CPU cap, got {} groups and {} copies",
        plan.groups.len(),
        plan.copies.len()
    );
    assert!(
        plan.copies.len() >= 2,
        "expected >= 2 copy tasks to test overlap, got {}",
        plan.copies.len()
    );

    let observer = Arc::new(FinalizeTaskObserver::default());
    let slow_src = Arc::new(SlowStore::new(
        src_raw.clone(),
        Duration::from_millis(25),
        Duration::from_millis(25),
    ));

    let (scoped_cpus, published) = with_compute_concurrency(
        NonZeroUsize::new(2).unwrap(),
        FINALIZE_TASK_OBSERVER.scope(observer.clone(), async {
            let scoped_cpus = get_num_compute_intensive_cpus().max(1);
            let files = finalize_staged_index_to(
                object_store.as_ref(),
                slow_src.clone(),
                dst_raw.clone(),
                FinalizeOptions::default(),
                noop_progress(),
            )
            .await?;
            Result::Ok((scoped_cpus, files))
        }),
    )
    .await?;

    let constrained = lance_core::memory::constrained_cgroup_limit_bytes(
        lance_core::memory::cgroup_memory_limit_bytes(),
    )
    .is_some();
    let expected_cap = if constrained { 1 } else { scoped_cpus };
    let peak_merges = observer.peak_live_merges.load(Ordering::SeqCst);
    assert!(
        peak_merges <= expected_cap,
        "live merge tasks ({peak_merges}) must never exceed cap {expected_cap} (plan had {} groups)",
        plan.groups.len()
    );
    assert_eq!(
        peak_merges, expected_cap,
        "expected merge tasks to utilize available compute slots ({expected_cap})"
    );
    if !constrained {
        assert!(
            observer.observed_copy_merge_overlap.load(Ordering::SeqCst),
            "copies must overlap with merge tasks on unconstrained hosts"
        );
    }
    assert!(published.iter().any(|f| f.path == METADATA_FILE));

    let loaded = InvertedIndex::load(dst_raw.clone(), None, &LanceCache::no_cache()).await?;
    let hits = run_fts_query(&loaded, &["finalizeanchor"], Operator::Or, false).await;
    assert_eq!(hits.len(), 10 * 550 + 2 * 4_500);

    // Pre-root failure + retry must succeed and return complete published files.
    let retry_dir = TempDir::default();
    let retry_raw = Arc::new(LanceIndexStore::new(
        object_store.clone(),
        retry_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    ));
    let flaky_dst = Arc::new(
        SlowStore::new(retry_raw.clone(), Duration::ZERO, Duration::ZERO)
            .fail_once_on(METADATA_FILE),
    );
    let first_err = finalize_staged_index_to(
        object_store.as_ref(),
        src_raw.clone(),
        flaky_dst.clone(),
        FinalizeOptions::default(),
        noop_progress(),
    )
    .await
    .unwrap_err();
    assert!(first_err.to_string().contains("injected pre-root failure"));
    let retried = finalize_staged_index_to(
        object_store.as_ref(),
        src_raw.clone(),
        flaky_dst,
        FinalizeOptions::default(),
        noop_progress(),
    )
    .await?;
    assert!(retried.iter().any(|f| f.path == METADATA_FILE));

    // In-place post-root retry via `merge_index_files_with_options` must detect
    // the already-published root metadata, clear any staging leftover, return
    // the exact published file set, and perform zero partition rewrites.
    let leftover = staged_partition_file_path(999, TOKENS_FILE);
    let mut leftover_writer = retry_raw
        .new_index_file(&leftover, Arc::new(Schema::empty()))
        .await?;
    leftover_writer.finish().await?;
    let post_root_store = Arc::new(SlowStore::new(
        retry_raw.clone(),
        Duration::ZERO,
        Duration::ZERO,
    ));
    let post_root = merge_index_files_with_options(
        object_store.as_ref(),
        &retry_dir.obj_path(),
        post_root_store.clone(),
        FinalizeOptions::default(),
        noop_progress(),
    )
    .await?;
    let retried_paths: BTreeSet<String> = retried.into_iter().map(|f| f.path).collect();
    let post_root_paths: BTreeSet<String> = post_root.into_iter().map(|f| f.path).collect();
    assert_eq!(retried_paths, post_root_paths);
    assert_eq!(
        post_root_store
            .posting_batches_written
            .load(Ordering::SeqCst),
        0,
        "post-root retry must not rewrite any partition files"
    );
    assert!(
        retry_raw.open_index_file(&leftover).await.is_err(),
        "post-root retry must clear staging leftovers"
    );
    drop(src_raw);
    Ok(())
}

/// `InvertedIndex::merge_source_stream` must not pin the first source segment
/// across subsequent sources once its lightweight compatibility metadata has
/// been extracted.
#[tokio::test]
async fn test_merge_source_stream_drops_first_before_following_sources() -> Result<()> {
    let params = InvertedIndexParams::default()
        .with_position(false)
        .num_workers(1)
        .format_version(InvertedListFormatVersion::V2);

    let mut stores = Vec::new();
    for frag in 0..3u32 {
        let dir = TempDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        let rows = vec![(
            u64::from(RowAddress::new_from_parts(frag, 0)),
            format!("stream_drop_token frag_{frag}"),
        )];
        let mut builder = InvertedIndexBuilder::new(params.clone());
        builder
            .update(batch_stream(make_text_batch(&rows)), store.as_ref(), None)
            .await?;
        stores.push((dir, store));
    }

    let first_weak = Arc::new(Mutex::new(None::<std::sync::Weak<InvertedIndex>>));
    let first_dropped_before_third = Arc::new(AtomicBool::new(false));
    let weak_ref = first_weak.clone();
    let dropped_flag = first_dropped_before_third.clone();

    let sources = stream::iter(0..3usize)
        .then(move |idx| {
            let store = stores[idx].1.clone();
            let weak_ref = weak_ref.clone();
            let dropped_flag = dropped_flag.clone();
            async move {
                if idx == 2 {
                    let dropped = weak_ref
                        .lock()
                        .unwrap()
                        .as_ref()
                        .expect("weak ref captured for source 0")
                        .upgrade()
                        .is_none();
                    dropped_flag.store(dropped, Ordering::SeqCst);
                }
                let loaded = InvertedIndex::load(store, None, &LanceCache::no_cache()).await?;
                if idx == 0 {
                    *weak_ref.lock().unwrap() = Some(Arc::downgrade(&loaded));
                }
                Ok((loaded, None))
            }
        })
        .boxed();

    let dest_dir = TempDir::default();
    let dest_store = LanceIndexStore::new(
        Arc::new(ObjectStore::local()),
        dest_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    );
    InvertedIndex::merge_source_stream(
        sources,
        None,
        batch_stream(make_text_batch(&[])),
        &dest_store,
        noop_progress(),
    )
    .await?;

    assert!(
        first_dropped_before_third.load(Ordering::SeqCst),
        "first source Arc<InvertedIndex> must be dropped before source 2 is opened"
    );
    Ok(())
}

/// `update_from_source_stream` must not reopen and re-decode partitions that
/// `merge_existing_segments` already packed to the decoded memory budget when
/// `new_data` adds a small incremental batch.
#[tokio::test]
async fn test_update_from_source_stream_skips_reconsolidating_packed_partitions() -> Result<()> {
    let params = InvertedIndexParams::default()
        .with_position(true)
        .stem(false)
        .num_workers(1)
        .memory_limit_mb(1)
        .format_version(InvertedListFormatVersion::V2);

    // Build two source segments whose combined decoded size exceeds 1 MiB so
    // `merge_existing_segments` flushes at least one already-packed partition
    // before writing its tail.
    let mut src_dirs = Vec::new();
    let mut src_stores = Vec::new();
    for seg in 0..2u32 {
        let dir = TempDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        let mut rows = Vec::with_capacity(6_000);
        for off in 0..6_000u32 {
            let row_addr = u64::from(RowAddress::new_from_parts(seg, off));
            let text = format!(
                "packedanchor seg{seg} tok{} tok{} tok{} tok{} tok{} tok{}",
                off % 400,
                (off * 7) % 400,
                (off * 13) % 400,
                (off * 19) % 400,
                (off * 23) % 400,
                (off * 29) % 400,
            );
            rows.push((row_addr, text));
        }
        let mut builder = InvertedIndexBuilder::new(params.clone());
        builder
            .update(batch_stream(make_text_batch(&rows)), store.as_ref(), None)
            .await?;
        src_dirs.push(dir);
        src_stores.push(store);
    }

    let dest_dir = TempDir::default();
    let dest_raw = Arc::new(LanceIndexStore::new(
        Arc::new(ObjectStore::local()),
        dest_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    ));
    let dest_counting = Arc::new(SlowStore::new(
        dest_raw.clone(),
        Duration::ZERO,
        Duration::ZERO,
    ));

    let mut sources_vec = Vec::new();
    for store in &src_stores {
        let idx = InvertedIndex::load(store.clone(), None, &LanceCache::no_cache()).await?;
        sources_vec.push(Ok((idx, None)));
    }
    let new_rows: Vec<(u64, String)> = (0..50u32)
        .map(|off| {
            (
                u64::from(RowAddress::new_from_parts(2, off)),
                format!("packedanchor freshonly row{off}"),
            )
        })
        .collect();

    let mut merge_builder = InvertedIndexBuilder::new(params.clone());
    merge_builder
        .update_from_source_stream(
            batch_stream(make_text_batch(&new_rows)),
            dest_counting.as_ref(),
            stream::iter(sources_vec).boxed(),
            None,
        )
        .await?;

    // Partition 0 was flushed as already-packed by `merge_existing_segments`;
    // `consolidate_updated_partitions` must not reopen its posting file.
    let opened = dest_counting.opened_paths.lock().unwrap().clone();
    assert!(
        !opened.iter().any(|p| p == &posting_file_path(0)),
        "already-packed merged partition 0 must not be reopened for re-consolidation; opened={opened:?}"
    );

    let merged = InvertedIndex::load(dest_raw.clone(), None, &LanceCache::no_cache()).await?;
    let all_hits = run_fts_query(&merged, &["packedanchor"], Operator::Or, false).await;
    assert_eq!(all_hits.len(), 12_050);
    let fresh_hits = run_fts_query(&merged, &["freshonly"], Operator::Or, false).await;
    assert_eq!(fresh_hits.len(), 50);
    drop(src_dirs);
    Ok(())
}

/// `consolidate_group` must adapt its decoded-to-stored projection after
/// decoding compressed members and flush before decoding the next member when
/// projected decoded bytes would exceed `memory_limit_bytes`.
#[tokio::test]
async fn test_consolidate_group_adapts_decoded_ratio_and_flushes_cleanly() -> Result<()> {
    let dir = TempDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(ObjectStore::local()),
        dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    ));
    let mut members = Vec::new();
    for part_id in 0..3u64 {
        let mut inner = InnerBuilder::new_with_format_version(
            part_id,
            true,
            TokenSetFormat::default(),
            InvertedListFormatVersion::V2,
        );
        let mut docs = DocSet::default();
        let mut tokens = TokenDictionary::default();
        let mut postings: Vec<PostingListBuilder> = Vec::new();
        for doc_idx in 0..1_200u32 {
            let row_addr = u64::from(RowAddress::new_from_parts(part_id as u32, doc_idx));
            let doc_id = docs.append(row_addr, 12);
            for slot in 0..12u32 {
                let tok = if slot == 0 {
                    "ratioanchor".to_string()
                } else {
                    format!("r{}k{}", part_id, (doc_idx * 17 + slot * 31) % 600)
                };
                let tid = tokens.get_or_add(&tok) as usize;
                if tid == postings.len() {
                    postings.push(
                        PostingListBuilder::new_with_posting_tail_codec_and_block_size(
                            true,
                            InvertedListFormatVersion::V2.posting_tail_codec(),
                            LEGACY_BLOCK_SIZE,
                        ),
                    );
                }
                postings[tid].add(doc_id, PositionRecorder::Position(vec![slot].into()));
            }
        }
        inner.tokens = tokens;
        inner.docs = docs;
        inner.posting_lists = postings;
        let files = inner
            .write_to_with_options(
                store.as_ref(),
                PartitionWriteTarget::Staged,
                PartitionWriteOptions::default(),
            )
            .await?;
        let stored_bytes: u64 = files.iter().map(|f| f.size_bytes).sum();
        let max_file_bytes = files.iter().map(|f| f.size_bytes).max().unwrap_or(0);
        members.push(StagedPartition {
            old_id: part_id,
            stored_bytes,
            max_file_bytes,
        });
    }

    let group = ConsolidationGroup {
        members,
        reserved_ids: 10..13,
    };
    let budget = FinalizeBudget::new(8 << 20, 0);
    let progress = FileProgress {
        completed: tokio::sync::Mutex::new(0),
        progress: noop_progress(),
    };
    let store_dyn: Arc<dyn IndexStore> = store.clone();
    // Choose a memory limit small enough that each decoded partition exceeds
    // half the budget even though its compressed on-disk size is much smaller.
    let (ids, _files) = consolidate_group(
        store_dyn.clone(),
        group,
        &budget,
        256 << 10,
        TokenSetFormat::default(),
        InvertedListFormatVersion::V2,
        PartitionWriteOptions {
            posting_batch_bytes: 64 << 10,
            write_queue_size: 1,
            sequential_writes: true,
        },
        &progress,
        ConsolidationSource::Stored(&store_dyn, PartitionWriteTarget::Staged),
    )
    .await?;

    assert_eq!(
        ids.len(),
        3,
        "adaptive ratio + tight budget must split compressed partitions cleanly"
    );
    let meta_builder = InvertedIndexBuilder::from_existing_index(
        InvertedIndexParams::default()
            .with_position(true)
            .format_version(InvertedListFormatVersion::V2),
        None,
        ids.clone(),
        TokenSetFormat::default(),
        None,
        RoaringBitmap::new(),
    )
    .with_format_version(InvertedListFormatVersion::V2);
    meta_builder.write_metadata(store.as_ref(), &ids).await?;
    let loaded = InvertedIndex::load(store, None, &LanceCache::no_cache()).await?;
    let hits = run_fts_query(&loaded, &["ratioanchor"], Operator::Or, false).await;
    assert_eq!(hits.len(), 3_600);
    Ok(())
}

/// Minimal `IndexStore` that implements only same-name `copy_index_file` (leaving
/// `copy_index_file_to` at the trait default, which returns `Error::NotSupported`
/// whenever `name != new_name`), or injects a transport I/O error on renamed copy.
#[derive(Debug, Clone)]
struct SameNameOnlyCopyStore {
    inner: Arc<dyn IndexStore>,
    fail_renamed_with_io_error: bool,
    not_supported_hits: Arc<AtomicUsize>,
}

impl DeepSizeOf for SameNameOnlyCopyStore {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.inner.deep_size_of_children(context)
    }
}

#[async_trait]
impl IndexStore for SameNameOnlyCopyStore {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn clone_arc(&self) -> Arc<dyn IndexStore> {
        Arc::new(self.clone())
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
        self.inner.open_index_file(name).await
    }

    fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.with_io_priority(io_priority),
            fail_renamed_with_io_error: self.fail_renamed_with_io_error,
            not_supported_hits: self.not_supported_hits.clone(),
        })
    }

    fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.with_io_buffer_size(bytes),
            fail_renamed_with_io_error: self.fail_renamed_with_io_error,
            not_supported_hits: self.not_supported_hits.clone(),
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
        if name == new_name {
            return self.copy_index_file(name, dest_store).await;
        }
        if self.fail_renamed_with_io_error {
            return Err(Error::io(format!(
                "injected copy transport failure {name} -> {new_name}"
            )));
        }
        self.not_supported_hits.fetch_add(1, Ordering::SeqCst);
        Err(Error::not_supported(format!(
            "copying index file {name} to {new_name} is not supported by this index store"
        )))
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

/// Merging two oversized source segments that both contain `part_0` through an
/// `IndexStore` without renamed-copy support must fall back to the bounded
/// streaming rewrite on `Error::NotSupported`, while still propagating real I/O
/// failures from renamed copy.
#[tokio::test]
async fn test_merge_existing_segments_falls_back_on_renamed_copy_not_supported_and_propagates_io_error()
-> Result<()> {
    let build_params = InvertedIndexParams::default()
        .with_position(true)
        .stem(false)
        .num_workers(1)
        .memory_limit_mb(64)
        .format_version(InvertedListFormatVersion::V2);

    let mut dirs = Vec::new();
    let mut raw_stores = Vec::new();
    for seg in 0..2u32 {
        let dir = TempDir::default();
        let store = Arc::new(LanceIndexStore::new(
            Arc::new(ObjectStore::local()),
            dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        let mut rows = Vec::with_capacity(18_000);
        for off in 0..18_000u32 {
            let row_addr = u64::from(RowAddress::new_from_parts(seg, off));
            let text = format!(
                "copynotsup seg{seg} t{} t{} t{} t{} t{} t{} t{} t{} t{} t{}",
                (off * 7) % 4000,
                (off * 13) % 4000,
                (off * 19) % 4000,
                (off * 23) % 4000,
                (off * 29) % 4000,
                (off * 31) % 4000,
                (off * 37) % 4000,
                (off * 41) % 4000,
                (off * 43) % 4000,
                (off * 47) % 4000,
            );
            rows.push((row_addr, text));
        }
        let mut builder = InvertedIndexBuilder::new(build_params.clone());
        builder
            .update(batch_stream(make_text_batch(&rows)), store.as_ref(), None)
            .await?;
        let check = InvertedIndex::load(store.clone(), None, &LanceCache::no_cache()).await?;
        assert_eq!(
            check.partition_ids(),
            vec![0],
            "each oversized source segment must have a single part_0"
        );
        assert!(
            estimate_partition_decoded_bytes(&check.partitions[0]) >= (1 << 20),
            "each source partition must exceed the 1 MiB merge threshold to hit the copy fast path"
        );
        dirs.push(dir);
        raw_stores.push(store);
    }

    let merge_params = InvertedIndexParams::default()
        .with_position(true)
        .stem(false)
        .num_workers(1)
        .memory_limit_mb(1)
        .format_version(InvertedListFormatVersion::V2);

    // 1. Minimal same-name-only copy store: source 0 copies `part_0 -> part_0`,
    //    source 1 gets `NotSupported` on `part_0 -> part_1` and falls back to
    //    the bounded streaming rewrite cleanly.
    let dest_dir = TempDir::default();
    let dest_store = Arc::new(LanceIndexStore::new(
        Arc::new(ObjectStore::local()),
        dest_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    ));
    let not_supported_hits = Arc::new(AtomicUsize::new(0));
    let mut not_sup_sources = Vec::new();
    for raw in &raw_stores {
        let wrapped = Arc::new(SameNameOnlyCopyStore {
            inner: raw.clone(),
            fail_renamed_with_io_error: false,
            not_supported_hits: not_supported_hits.clone(),
        });
        let idx = InvertedIndex::load(wrapped, None, &LanceCache::no_cache()).await?;
        not_sup_sources.push(Ok((idx, None)));
    }
    let mut merge_builder = InvertedIndexBuilder::new(merge_params.clone());
    merge_builder
        .update_from_source_stream(
            batch_stream(make_text_batch(&[])),
            dest_store.as_ref(),
            stream::iter(not_sup_sources).boxed(),
            Some(2),
        )
        .await?;
    assert!(
        not_supported_hits.load(Ordering::SeqCst) >= 1,
        "expected source 1 part_0 -> part_1 renamed copy to hit NotSupported and fall back"
    );
    let merged = InvertedIndex::load(dest_store, None, &LanceCache::no_cache()).await?;
    assert_eq!(merged.partition_count(), 2);
    assert_eq!(
        run_fts_query(&merged, &["copynotsup"], Operator::Or, false)
            .await
            .len(),
        36_000
    );
    assert_eq!(
        run_fts_query(&merged, &["seg0"], Operator::Or, false)
            .await
            .len(),
        18_000
    );
    assert_eq!(
        run_fts_query(&merged, &["seg1"], Operator::Or, false)
            .await
            .len(),
        18_000
    );

    // 2. Real I/O failure on renamed copy must still propagate rather than fall back.
    let err_dir = TempDir::default();
    let err_store = Arc::new(LanceIndexStore::new(
        Arc::new(ObjectStore::local()),
        err_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    ));
    let mut io_err_sources = Vec::new();
    for raw in &raw_stores {
        let wrapped = Arc::new(SameNameOnlyCopyStore {
            inner: raw.clone(),
            fail_renamed_with_io_error: true,
            not_supported_hits: Arc::new(AtomicUsize::new(0)),
        });
        let idx = InvertedIndex::load(wrapped, None, &LanceCache::no_cache()).await?;
        io_err_sources.push(Ok((idx, None)));
    }
    let mut err_builder = InvertedIndexBuilder::new(merge_params);
    let err = err_builder
        .update_from_source_stream(
            batch_stream(make_text_batch(&[])),
            err_store.as_ref(),
            stream::iter(io_err_sources).boxed(),
            Some(2),
        )
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("injected copy transport failure"),
        "expected I/O copy error to propagate, got: {err}"
    );
    drop(dirs);
    Ok(())
}
