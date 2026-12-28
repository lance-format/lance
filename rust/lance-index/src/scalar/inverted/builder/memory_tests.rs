// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::any::Any;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use arrow_array::{RecordBatch, StringArray, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use futures::{StreamExt, stream};
use lance_core::cache::LanceCache;
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::address::RowAddress;
use lance_core::utils::tempfile::TempDir;
use lance_core::{Error, FieldId, ROW_ADDR, Result};
use lance_derive::async_trait;
use lance_io::storage::Storage;
use roaring::RoaringBitmap;

use super::*;
use crate::metrics::NoOpMetricsCollector;
use crate::progress::noop_progress;
use crate::scalar::inverted::DEFAULT_BLOCK_SIZE;
use crate::scalar::inverted::document_tokenizer::DocType;
use crate::scalar::inverted::index::{InvertedIndex, InvertedPartition};
use crate::scalar::inverted::query::{FtsSearchParams, Operator, Tokens};
use crate::scalar::lance_format::{LanceIndexStore, is_upload_cap_backpressure};
use crate::scalar::registry::VALUE_COLUMN_NAME;
use crate::scalar::{IndexFile, IndexReader, IndexStore, IndexWriter, OldIndexDataFilter};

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
        Arc::new(Storage::local()),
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
        Arc::new(Storage::local()),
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
        Arc::new(Storage::local()),
        dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    ));
    let store = Arc::new(SlowStore::new(raw_store.clone()));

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
        .write_with_options(store.as_ref(), write_options)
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
        Arc::new(Storage::local()),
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
        Arc::new(Storage::local()),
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
        Arc::new(Storage::local()),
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
        Arc::new(Storage::local()),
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
#[case::plain(false, false, 3, 12)]
#[case::covering(true, false, 2, 12)]
#[case::filtered_covering(true, true, 0, 6)]
#[tokio::test]
async fn test_merge_existing_segments_copies_oversized_unchanged_partition_streaming_store(
    #[case] covering: bool,
    #[case] filter_source: bool,
    #[case] expected_copies: usize,
    #[case] budget_mb: u64,
) -> Result<()> {
    let params = InvertedIndexParams::default()
        .with_position(true)
        .stem(false)
        .num_workers(1)
        .memory_limit_mb(budget_mb)
        .format_version(InvertedListFormatVersion::V2);

    // Build source 0 large enough that estimated_decoded_bytes >= budget_mb MiB.
    let src0_dir = TempDir::default();
    let src0_raw = LanceIndexStore::new(
        Arc::new(Storage::local()),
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
    let rows0 = if filter_source {
        // Bounded vocabulary (~802 distinct tokens) with 48 distinct tokens per
        // document across 50,000 docs (~2.4M unique postings ->
        // `estimated_decoded_bytes >= 6 MiB`) while the rebuilt FST workspace
        // fits cleanly inside the 6 MiB strict budget (and rejects at 1 MiB).
        let mut rows = Vec::with_capacity(50_000);
        for i in 0..50_000u32 {
            let addr = u64::from(RowAddress::new_from_parts(0, i));
            let mut text = String::from("oversizedanchor");
            let base = (i * 17) % 800;
            for k in 0..48u32 {
                use std::fmt::Write;
                let _ = write!(text, " t{}", (base + k * 13) % 800);
            }
            if i == 37 {
                text.push_str(" deletedonlydoc37");
            }
            rows.push((addr, text));
        }
        rows
    } else {
        // Unchanged copy fixture sized for strict 12 MiB budget: 45,000 docs *
        // 36 distinct shared tokens + 45,000 unique tokens -> invert.lance
        // ~6-8 MiB (`estimated_decoded_bytes >= 12 MiB`) while streaming copy
        // (`read_peak + LocalWriter + resident tokens`) fits inside 12 MiB.
        let mut rows = Vec::with_capacity(45_000);
        for i in 0..45_000u32 {
            let addr = u64::from(RowAddress::new_from_parts(0, i));
            let mut text = format!("oversizedanchor u{i}");
            let base = (i * 19) % 2000;
            for k in 0..36u32 {
                use std::fmt::Write;
                let _ = write!(text, " s{}", (base + k * 29) % 2000);
            }
            rows.push((addr, text));
        }
        rows
    };
    let mut b0 = InvertedIndexBuilder::new(params.clone().memory_limit_mb(128));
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
        Arc::new(Storage::local()),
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
    let src0_store = Arc::new(SlowStore::new(src0_raw));
    let idx0 = InvertedIndex::load(src0_store.clone(), None, &LanceCache::no_cache()).await?;
    assert_eq!(idx0.partition_count(), 1);
    let idx1 = InvertedIndex::load(src1_raw.clone(), None, &LanceCache::no_cache()).await?;

    let dest_dir = TempDir::default();
    let dest_raw = LanceIndexStore::new(
        Arc::new(Storage::local()),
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
    let dest_store: Arc<dyn IndexStore> = dest_raw.clone();
    let est = estimate_partition_decoded_bytes(&idx0.partitions[0]);
    assert!(
        est >= budget_mb << 20,
        "expected source 0 estimated decoded bytes >= {budget_mb} MiB, got {est}"
    );

    let deleted = u64::from(RowAddress::new_from_parts(0, 37));
    let make_filter = || {
        filter_source.then(|| {
            let mut deleted_rows = lance_select::RowAddrTreeMap::new();
            deleted_rows.insert(deleted);
            OldIndexDataFilter::RowAddresses {
                to_keep: RoaringBitmap::from_iter([0]),
                deleted_rows,
                to_remove: RoaringBitmap::new(),
            }
        })
    };

    if filter_source {
        // Strict 1 MiB budget cannot accommodate FST rebuild workspace +
        // LocalWriter + covering gather buffers and must fail closed.
        let tight_dir = TempDir::default();
        let tight_store = Arc::new(
            LanceIndexStore::new(
                Arc::new(Storage::local()),
                tight_dir.obj_path(),
                Arc::new(LanceCache::no_cache()),
            )
            .with_fts_document_columns(Arc::new(IdentityPayload {
                version: 0,
                largest_request: AtomicUsize::new(0),
            })),
        );
        let mut tight_builder = InvertedIndexBuilder::new(params.clone().memory_limit_mb(1))
            .with_format_version(InvertedListFormatVersion::V2);
        let tight_sources =
            stream::iter([Ok((idx0.clone(), make_filter())), Ok((idx1.clone(), None))]).boxed();
        let err = tight_builder
            .update_from_source_stream(
                batch_stream(make_text_batch(&[])),
                tight_store.as_ref(),
                tight_sources,
                None,
            )
            .await
            .expect_err("1 MiB strict filtered FST covering rewrite must fail closed");
        assert!(matches!(err, Error::Backpressure { .. }), "got {err:?}");
    }

    let mut merge_builder = InvertedIndexBuilder::new(params.clone())
        .with_format_version(InvertedListFormatVersion::V2);
    let filter = make_filter();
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
        // A single gather must fit inside the configured worker budget.
        // Check the request handed to the provider, before the file writer can split it.
        let max_rows = payload.largest_request.load(Ordering::Relaxed);
        assert!(
            max_rows > 1 && (max_rows as u64) * 1024 <= (budget_mb << 20),
            "requested {max_rows} wide values under {budget_mb} MiB budget"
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
    let storage = Arc::new(Storage::local());
    let store = Arc::new(LanceIndexStore::new(
        storage.clone(),
        dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    ));
    let store_dyn: Arc<dyn IndexStore> = store.clone();

    let params = InvertedIndexParams::default()
        .with_position(true)
        .num_workers(1)
        .format_version(InvertedListFormatVersion::V2);

    // Write 2 non-empty partitions (ids 0, 1) and 1 empty trailing partition (id 2).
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
        let files = inner.write(store.as_ref()).await?;
        let stored_bytes: u64 = files.iter().map(|f| f.size_bytes).sum();
        members.push(StagedPartition {
            old_id: part_id,
            stored_bytes,
        });
    }

    let group = ConsolidationGroup {
        members,
        reserved_ids: 20..23,
    };
    let budget = FinalizeBudget::new(1 << 30);
    let mut file_progress = FileProgress {
        completed: 0,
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
        &mut file_progress,
        ConsolidationSource::Stored(&store_dyn),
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
    copy_count: Arc<AtomicUsize>,
    posting_batches_written: Arc<AtomicUsize>,
    opened_paths: Arc<Mutex<Vec<String>>>,
}

impl SlowStore {
    fn new(inner: Arc<dyn IndexStore>) -> Self {
        Self {
            inner,
            copy_count: Arc::new(AtomicUsize::new(0)),
            posting_batches_written: Arc::new(AtomicUsize::new(0)),
            opened_paths: Arc::new(Mutex::new(Vec::new())),
        }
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
        self.inner.as_any()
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
        self.inner.open_index_file(name).await
    }

    async fn copy_index_file(&self, name: &str, dest_store: &dyn IndexStore) -> Result<IndexFile> {
        self.copy_count.fetch_add(1, Ordering::SeqCst);
        self.inner.copy_index_file(name, dest_store).await
    }

    async fn copy_index_file_to(
        &self,
        name: &str,
        new_name: &str,
        dest_store: &dyn IndexStore,
    ) -> Result<IndexFile> {
        self.copy_count.fetch_add(1, Ordering::SeqCst);
        self.inner
            .copy_index_file_to(name, new_name, dest_store)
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
            Arc::new(Storage::local()),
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
        Arc::new(Storage::local()),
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
            Arc::new(Storage::local()),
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
        Arc::new(Storage::local()),
        dest_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    ));
    let dest_counting = Arc::new(SlowStore::new(dest_raw.clone()));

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
        Arc::new(Storage::local()),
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
            .write_with_options(store.as_ref(), PartitionWriteOptions::default())
            .await?;
        let stored_bytes: u64 = files.iter().map(|f| f.size_bytes).sum();
        members.push(StagedPartition {
            old_id: part_id,
            stored_bytes,
        });
    }

    let group = ConsolidationGroup {
        members,
        reserved_ids: 10..13,
    };
    let budget = FinalizeBudget::new(8 << 20);
    let mut progress = FileProgress {
        completed: 0,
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
        &mut progress,
        ConsolidationSource::Stored(&store_dyn),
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
        self.inner.as_any()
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
            Arc::new(Storage::local()),
            dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        ));
        let mut rows = Vec::with_capacity(45_000);
        for off in 0..45_000u32 {
            let row_addr = u64::from(RowAddress::new_from_parts(seg, off));
            let mut text = format!("copynotsup seg{seg} u{off}");
            let base = (off * 19) % 2000;
            for k in 0..36u32 {
                use std::fmt::Write;
                let _ = write!(text, " t{}", (base + k * 29) % 2000);
            }
            rows.push((row_addr, text));
        }
        let mut builder = InvertedIndexBuilder::new(build_params.clone().memory_limit_mb(64));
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
            estimate_partition_decoded_bytes(&check.partitions[0]) >= (12 << 20),
            "each source partition must exceed the 12 MiB merge threshold to hit the copy fast path"
        );
        dirs.push(dir);
        raw_stores.push(store);
    }

    let merge_params = InvertedIndexParams::default()
        .with_position(true)
        .stem(false)
        .num_workers(1)
        .memory_limit_mb(12)
        .format_version(InvertedListFormatVersion::V2);

    // 1. Minimal same-name-only copy store: source 0 copies `part_0 -> part_0`,
    //    source 1 gets `NotSupported` on `part_0 -> part_1` and falls back to
    //    the bounded streaming rewrite cleanly.
    let dest_dir = TempDir::default();
    let dest_store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::local()),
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
        90_000
    );
    assert_eq!(
        run_fts_query(&merged, &["seg0"], Operator::Or, false)
            .await
            .len(),
        45_000
    );
    assert_eq!(
        run_fts_query(&merged, &["seg1"], Operator::Or, false)
            .await
            .len(),
        45_000
    );

    // 2. Real I/O failure on renamed copy must still propagate rather than fall back.
    let err_dir = TempDir::default();
    let err_store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::local()),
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

#[test]
fn test_stream_remap_knob_plan_bounds_high_cardinality_tokens_and_shrinks_strict_budget() {
    // High-cardinality singleton-token partition (262,144 tokens, 2 MiB
    // compressed invert.lance, 8,192 docs) under a strict 20 MiB budget:
    // per-chunk structural allocations (RowPlan + sub_row_ests + Arrow offsets)
    // exceed 20 MiB if all 262,144 tokens are read in a single chunk, so the
    // planner MUST shrink `max_chunk_tokens` and `posting_batch_rows` until
    // `needed_bytes <= available_budget_bytes`.
    let high_card_budget = 19 * (1 << 20);
    let high_card_inputs = StreamRemapKnobInputs {
        can_stream: true,
        exclusive_mode: true,
        max_concurrency: 1,
        posting_rows: 262_144,
        known_posting_file_bytes: Some(2 << 20),
        stored_bytes: 3 << 20,
        doc_load_peak_bytes: 256 << 10,
        doc_resident_bytes: 8_192 * 12,
        removed_docs_bytes: 8_192 * 4,
        removed_tokens_bytes: 262_144 * 4,
        writer_retained_bytes: 2_560 << 10,
        post_stream_phase_bytes: 4 << 20,
        covering_bytes: 0,
        scratch_overhead_bytes: 1 << 20,
        base_chunk_bytes: REMAP_DEFAULT_READ_CHUNK_TARGET_BYTES,
        base_posting_batch_bytes: 8 << 20,
        base_write_queue_size: 2,
        base_posting_batch_rows: 65_536,
        available_budget_bytes: high_card_budget,
        partition_pool_bytes: high_card_budget,
    };
    let plan = plan_stream_remap_knobs(&high_card_inputs);
    assert!(
        plan.max_chunk_tokens < 262_144,
        "high-cardinality partition must shrink max_chunk_tokens below 262,144, got {:?}",
        plan
    );
    assert!(
        plan.posting_batch_rows < 65_536,
        "high-cardinality partition must shrink posting_batch_rows below 65,536, got {:?}",
        plan
    );
    assert!(
        plan.needed_bytes <= high_card_budget,
        "shrunk plan must fit within strict 19 MiB available budget, got {:?}",
        plan
    );
    assert!(
        plan.read_window_bytes
            >= plan
                .max_chunk_tokens
                .saturating_mul(posting_remap::STREAM_CHUNK_PER_TOKEN_OVERHEAD_BYTES),
        "read_window_bytes must cover per-chunk token structural allocations: {:?}",
        plan
    );

    // An irreducibly tiny strict budget (where fixed resident/removed/writer
    // state alone exceeds the budget) must report `needed_bytes > budget` so
    // pre-admission rejects with Backpressure instead of admitting.
    let impossible_inputs = StreamRemapKnobInputs {
        available_budget_bytes: 2 << 20,
        partition_pool_bytes: 2 << 20,
        ..high_card_inputs
    };
    let impossible_plan = plan_stream_remap_knobs(&impossible_inputs);
    assert_eq!(impossible_plan.max_chunk_tokens, 256);
    assert_eq!(impossible_plan.posting_batch_rows, 64);
    assert!(impossible_plan.needed_bytes > impossible_inputs.available_budget_bytes);

    // Normal multi-MiB partition (25,000 tokens, 4.2 MiB compressed invert.lance)
    // inside a 2.5 GiB pod (`partition_pool_bytes = 1,216 MiB`) must still stay
    // small enough (~35-38 MiB) for 30 partitions to run concurrently in 1 wave.
    let normal_inputs = StreamRemapKnobInputs {
        can_stream: true,
        exclusive_mode: false,
        max_concurrency: 30,
        posting_rows: 25_000,
        known_posting_file_bytes: Some(4_400_000),
        stored_bytes: 6_000_000,
        doc_load_peak_bytes: 2 << 20,
        doc_resident_bytes: 66_667 * 12,
        removed_docs_bytes: 66_667 * 4,
        removed_tokens_bytes: 25_000 * 4,
        writer_retained_bytes: 5_592_405,
        post_stream_phase_bytes: 8 << 20,
        covering_bytes: 0,
        scratch_overhead_bytes: 2 << 20,
        base_chunk_bytes: REMAP_DEFAULT_READ_CHUNK_TARGET_BYTES,
        base_posting_batch_bytes: 8 << 20,
        base_write_queue_size: 2,
        base_posting_batch_rows: 65_536,
        available_budget_bytes: 1_280 << 20,
        partition_pool_bytes: 1_216 << 20,
    };
    let normal_plan = plan_stream_remap_knobs(&normal_inputs);
    let total_permits =
        (normal_inputs.partition_pool_bytes >> 20).clamp(1, tokio::sync::Semaphore::MAX_PERMITS);
    let permits_per_part = normal_plan
        .needed_bytes
        .div_ceil(1 << 20)
        .clamp(1, total_permits);
    assert!(
        permits_per_part.saturating_mul(30) <= total_permits,
        "30 normal 4.2 MiB partitions should fit in 1 concurrent wave of whole-MiB semaphore permits at 2.5 GiB (permits_per_part={permits_per_part}, total_permits={total_permits}): {:?}",
        normal_plan
    );
    assert!(
        normal_plan.posting_batch_bytes >= (2 << 20),
        "fair-share shrinking must keep posting_batch_bytes >= 2 MiB (half_batch_bytes >= 1 MiB) so frequent terms do not serialize behind oversized_gate: {:?}",
        normal_plan
    );
    assert!(
        normal_plan.target_chunk_bytes >= (6 << 20),
        "30 normal 4.2 MiB partitions at 2.5 GiB should preserve coalesced >= 6 MiB read chunks: {:?}",
        normal_plan
    );

    // Stage 2 covering reads never overlap Stage 1 posting streaming, so an
    // 8 MiB covering budget whose Stage 2 total (`post_stream + covering`)
    // remains below Stage 1 must not shrink `target_chunk_bytes` or inflate
    // `needed_bytes`.
    let covering_plan = plan_stream_remap_knobs(&StreamRemapKnobInputs {
        covering_bytes: 8 << 20,
        ..normal_inputs
    });
    assert_eq!(
        covering_plan.target_chunk_bytes, normal_plan.target_chunk_bytes,
        "covering_bytes must only be charged to Stage 2, not Stage 1 read chunks: {:?}",
        covering_plan
    );
    assert_eq!(
        covering_plan.needed_bytes, normal_plan.needed_bytes,
        "non-overlapping Stage 2 covering_bytes below Stage 1 peak must not inflate needed_bytes: {:?}",
        covering_plan
    );

    // Cloud single-PUT upload bound (`5 MiB`) alongside `2.67 MiB` multi-part
    // write buffer must still fit 30 partitions in 1 concurrent wave at 2.5 GiB
    // while keeping `target_chunk_bytes >= 6 MiB`.
    let cloud_upload_plan = plan_stream_remap_knobs(&StreamRemapKnobInputs {
        writer_retained_bytes: (2_796_202usize).saturating_add(5 << 20),
        ..normal_inputs
    });
    let cloud_permits = cloud_upload_plan
        .needed_bytes
        .div_ceil(1 << 20)
        .clamp(1, total_permits);
    assert!(
        cloud_permits.saturating_mul(30) <= total_permits,
        "30 cloud 4.2 MiB partitions at 2.5 GiB should fit in 1 concurrent wave (permits={cloud_permits}, total={total_permits}): {:?}",
        cloud_upload_plan
    );
    assert!(
        cloud_upload_plan.target_chunk_bytes >= (6 << 20),
        "30 cloud 4.2 MiB partitions at 2.5 GiB should keep >= 6 MiB read chunks: {:?}",
        cloud_upload_plan
    );
}

#[derive(Clone)]
struct Stage1RangeTrackingReader {
    inner: Arc<dyn IndexReader>,
    track_stage1: bool,
    max_stage1_read_rows: Arc<AtomicUsize>,
    stage1_read_calls: Arc<AtomicUsize>,
}

#[async_trait]
impl IndexReader for Stage1RangeTrackingReader {
    async fn read_record_batch(&self, n: u64, batch_size: u64) -> Result<RecordBatch> {
        self.inner.read_record_batch(n, batch_size).await
    }

    async fn read_range(
        &self,
        range: std::ops::Range<usize>,
        projection: Option<&[&str]>,
    ) -> Result<RecordBatch> {
        if self.track_stage1
            && projection
                .is_some_and(|cols| cols.contains(&crate::scalar::inverted::index::POSTING_COL))
        {
            let span = range.end.saturating_sub(range.start);
            self.max_stage1_read_rows.fetch_max(span, Ordering::SeqCst);
            self.stage1_read_calls.fetch_add(1, Ordering::SeqCst);
        }
        self.inner.read_range(range, projection).await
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

    async fn try_prepare_binary_value(
        &self,
        column: &str,
        row: u64,
    ) -> Result<Option<Arc<dyn crate::scalar::IndexBinaryReader>>> {
        self.inner.try_prepare_binary_value(column, row).await
    }
}

#[derive(Debug, Clone)]
struct Stage1RangeTrackingStore {
    inner: Arc<dyn IndexStore>,
    max_stage1_read_rows: Arc<AtomicUsize>,
    stage1_read_calls: Arc<AtomicUsize>,
}

impl DeepSizeOf for Stage1RangeTrackingStore {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.inner.deep_size_of_children(context)
    }
}

#[async_trait]
impl IndexStore for Stage1RangeTrackingStore {
    fn as_any(&self) -> &dyn Any {
        self.inner.as_any()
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
        let reader = self.inner.open_index_file(name).await?;
        Ok(Arc::new(Stage1RangeTrackingReader {
            inner: reader,
            track_stage1: name.ends_with(crate::scalar::inverted::INVERT_LIST_FILE),
            max_stage1_read_rows: self.max_stage1_read_rows.clone(),
            stage1_read_calls: self.stage1_read_calls.clone(),
        }))
    }

    fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.with_io_priority(io_priority),
            max_stage1_read_rows: self.max_stage1_read_rows.clone(),
            stage1_read_calls: self.stage1_read_calls.clone(),
        })
    }

    fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            inner: self.inner.with_io_buffer_size(bytes),
            max_stage1_read_rows: self.max_stage1_read_rows.clone(),
            stage1_read_calls: self.stage1_read_calls.clone(),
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

/// Multi-partition, high-cardinality, low-DF (singleton-identifier) non-positional
/// V2 index remapped under a strict explicit memory budget must shrink
/// `max_chunk_tokens` so Stage 1 reads stay strictly bounded per chunk instead
/// of loading every token in a single unshrunk chunk.
#[tokio::test]
async fn test_remap_high_cardinality_low_df_multi_partition_strict_budget() -> Result<()> {
    let src_dir = TempDir::default();
    let dest_dir = TempDir::default();
    let raw_src_store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::local()),
        src_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    ));
    let dest_store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::local()),
        dest_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    ));

    let num_partitions = 2u64;
    let docs_per_partition = 8_192u32;
    let tokens_per_doc = 32usize;
    let tokens_per_partition = docs_per_partition as usize * tokens_per_doc; // 262,144 singleton tokens/part
    let build_params = InvertedIndexParams::default()
        .with_position(false)
        .stem(false)
        .format_version(InvertedListFormatVersion::V2);
    let format = build_params.resolved_format_version();
    let block_size = build_params.posting_block_size();

    let mut mapping = HashMap::new();
    for part_id in 0..num_partitions {
        let mut partition = InnerBuilder::new_with_format_version_and_block_size(
            part_id,
            false,
            TokenSetFormat::Fst,
            format,
            block_size,
        );
        for d in 0..docs_per_partition {
            let old_addr = u64::from(RowAddress::new_from_parts(part_id as u32, d));
            let doc_id = partition.docs.append(old_addr, tokens_per_doc as u32);
            if d % 4 == 0 {
                mapping.insert(old_addr, None);
            } else {
                let new_addr = u64::from(RowAddress::new_from_parts((part_id as u32) + 10, d));
                mapping.insert(old_addr, Some(new_addr));
            }
            for t in 0..tokens_per_doc {
                let tok = format!("p{part_id}d{d:04}t{t:02}");
                partition.tokens.get_or_add(&tok);
                let mut posting = PostingListBuilder::new_with_block_size(false, block_size);
                posting.add(doc_id, PositionRecorder::Count(1));
                partition.posting_lists.push(posting);
            }
        }
        partition.write(raw_src_store.as_ref()).await?;
    }
    InvertedIndexBuilder::new(build_params)
        .write_metadata(raw_src_store.as_ref(), &[0, 1])
        .await?;

    let max_stage1_read_rows = Arc::new(AtomicUsize::new(0));
    let stage1_read_calls = Arc::new(AtomicUsize::new(0));
    let tracked_src: Arc<dyn IndexStore> = Arc::new(Stage1RangeTrackingStore {
        inner: raw_src_store.clone(),
        max_stage1_read_rows: max_stage1_read_rows.clone(),
        stage1_read_calls: stage1_read_calls.clone(),
    });

    // Strict 32 MiB explicit budget: 262,144 singleton tokens need >38 MiB of
    // Stage 1 per-token structural allocations if unshrunk, so the planner must
    // split Stage 1 reads strictly below `tokens_per_partition` while keeping
    // headroom for the 20 MiB FST rebuild workspace.
    let remap_params = InvertedIndexParams::default()
        .with_position(false)
        .stem(false)
        .memory_limit_mb(32)
        .format_version(InvertedListFormatVersion::V2);
    let mut remapper = InvertedIndexBuilder::from_existing_index(
        remap_params,
        Some(tracked_src.clone()),
        vec![0, 1],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    remapper
        .remap(
            &lance_core::utils::row_addr_remap::RowAddrRemap::direct(mapping),
            tracked_src,
            dest_store.as_ref(),
        )
        .await?;

    let observed_max_rows = max_stage1_read_rows.load(Ordering::SeqCst);
    let observed_calls = stage1_read_calls.load(Ordering::SeqCst);
    assert!(
        observed_max_rows > 0 && observed_max_rows < tokens_per_partition,
        "strict 4 MiB budget must shrink Stage 1 chunk tokens below {tokens_per_partition}, \
         got max_stage1_read_rows={observed_max_rows} across {observed_calls} calls"
    );
    assert!(
        observed_calls >= 4,
        "expected multiple Stage 1 chunks across 2 high-cardinality partitions, got {observed_calls}"
    );

    let remapped = InvertedIndex::load(dest_store, None, &LanceCache::no_cache()).await?;
    assert_eq!(remapped.partition_count(), 2);
    for part_id in 0..num_partitions {
        // Deleted doc (d = 0, divisible by 4) -> singleton token must be pruned.
        let deleted_tok = format!("p{part_id}d0000t00");
        assert!(
            run_fts_query(&remapped, &[deleted_tok.as_str()], Operator::Or, false)
                .await
                .is_empty(),
            "deleted singleton token {deleted_tok} must be pruned"
        );
        // Surviving docs (d = 1, 2047) -> exact remapped row addresses.
        for &d in &[1u32, docs_per_partition - 1] {
            let expected_addr = u64::from(RowAddress::new_from_parts((part_id as u32) + 10, d));
            let tok = format!("p{part_id}d{d:04}t15");
            let hits = run_fts_query(&remapped, &[tok.as_str()], Operator::Or, false).await;
            assert_eq!(
                hits.iter().map(|(addr, _)| *addr).collect::<Vec<_>>(),
                vec![expected_addr],
                "surviving singleton token {tok} must map to remapped row address"
            );
        }
    }
    Ok(())
}

/// Lance V2.2 constant encoding can compress identical positional streams by
/// >10x on disk, whereas streaming remap materializes each surviving token's
/// position payload into Arrow `RecordBatch`es. Verify that the planner's
/// encoding-independent `output_pipeline_bytes` reservation strictly bounds
/// measured emitted Arrow batch memory across a saturated writer pipeline
/// (`max_batch_bytes * (write_queue_size + 2)`), even when total materialized
/// output far exceeds the compressed source `invert.lance` size.
#[tokio::test]
async fn test_remap_v2_2_constant_encoded_positions_reservation_bounds_emitted_arrow_memory()
-> Result<()> {
    let src_dir = TempDir::default();
    let stream_dest_dir = TempDir::default();
    let remap_dest_dir = TempDir::default();
    let src_store = Arc::new(LanceIndexStore::with_format_version(
        Arc::new(Storage::local()),
        src_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
        lance_file::version::ConcreteFileVersion::V2_2,
    ));
    let stream_dest_store = Arc::new(LanceIndexStore::with_format_version(
        Arc::new(Storage::local()),
        stream_dest_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
        lance_file::version::ConcreteFileVersion::V2_2,
    ));
    let remap_dest_store = Arc::new(LanceIndexStore::with_format_version(
        Arc::new(Storage::local()),
        remap_dest_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
        lance_file::version::ConcreteFileVersion::V2_2,
    ));

    let num_tokens = 1_100u32;
    let positions_per_token = 3_072u32;
    let build_params = InvertedIndexParams::default()
        .with_position(true)
        .stem(false)
        .format_version(InvertedListFormatVersion::V2);
    let format = build_params.resolved_format_version();
    let block_size = build_params.posting_block_size();

    let mut partition = InnerBuilder::new_with_format_version_and_block_size(
        0,
        true,
        TokenSetFormat::Fst,
        format,
        block_size,
    );
    let mut mapping = HashMap::new();
    // 1,101 singleton tokens (including doc 0, which is deleted) all carrying
    // the identical 3,072-position stride-2 PackedDelta payload (~792 bytes
    // materialized per token -> ~871 KiB total, collapsing into a tiny V2.2
    // constant-encoded page on disk).
    let stride_two_positions: Vec<u32> = (0..positions_per_token).map(|i| i * 2).collect();
    let deleted_addr = u64::from(RowAddress::new_from_parts(0, 0));
    let deleted_doc_id = partition.docs.append(deleted_addr, positions_per_token);
    mapping.insert(deleted_addr, None);
    partition.tokens.get_or_add("deleted_doc_only");
    let mut del_posting = PostingListBuilder::new_with_block_size(true, block_size);
    del_posting.add(
        deleted_doc_id,
        PositionRecorder::Position(stride_two_positions.clone().into()),
    );
    partition.posting_lists.push(del_posting);

    for i in 0..num_tokens {
        let old_addr = u64::from(RowAddress::new_from_parts(0, i + 1));
        let new_addr = u64::from(RowAddress::new_from_parts(5, i + 1));
        mapping.insert(old_addr, Some(new_addr));
        let doc_id = partition.docs.append(old_addr, positions_per_token);
        partition.tokens.get_or_add(&format!("constpos_{i:04}"));
        let mut posting = PostingListBuilder::new_with_block_size(true, block_size);
        posting.add(
            doc_id,
            PositionRecorder::Position(stride_two_positions.clone().into()),
        );
        partition.posting_lists.push(posting);
    }
    partition.write(src_store.as_ref()).await?;
    InvertedIndexBuilder::new(build_params)
        .write_metadata(src_store.as_ref(), &[0])
        .await?;

    let posting_path = posting_file_path(0);
    let doc_path = doc_file_path(0);
    let src_files = src_store.list_files_with_sizes().await?;
    let on_disk_posting_bytes = src_files
        .iter()
        .find(|f| f.path == posting_path)
        .map(|f| f.size_bytes as usize)
        .expect("part_0_invert.lance must exist");

    let doc_reader = src_store.open_index_file(&doc_path).await?;
    let posting_reader_raw = src_store.open_index_file(&posting_path).await?;
    let posting_rows = posting_reader_raw.num_rows();
    let doc_rows = doc_reader.num_rows();
    let posting_list_reader =
        PostingListReader::try_new(posting_reader_raw, &LanceCache::no_cache()).await?;
    let mut docs = DocSet::load_for_remap(doc_reader).await?;
    let orig_num_docs = docs.len() as u32;
    let remap_map = lance_core::utils::row_addr_remap::RowAddrRemap::direct(mapping.clone());
    let (removed, _) = docs
        .remap_streaming_with_changed((&remap_map).into())
        .await?;
    assert_eq!(removed.len(), 1);

    // Plan under a tight 4 MiB strict budget using the real compressed on-disk
    // `invert.lance` size, then execute `stream_remap_posting_file` with those
    // exact knobs and measure every emitted `RecordBatch`'s Arrow memory size.
    let strict_budget_bytes = 4 << 20;
    let plan = plan_stream_remap_knobs(&StreamRemapKnobInputs {
        can_stream: true,
        exclusive_mode: true,
        max_concurrency: 1,
        posting_rows,
        known_posting_file_bytes: Some(on_disk_posting_bytes),
        stored_bytes: on_disk_posting_bytes as u64,
        doc_load_peak_bytes: doc_rows * 24,
        doc_resident_bytes: doc_rows * 12,
        removed_docs_bytes: doc_rows * 4,
        removed_tokens_bytes: posting_rows * 4,
        writer_retained_bytes: 512 << 10,
        post_stream_phase_bytes: 512 << 10,
        covering_bytes: 0,
        scratch_overhead_bytes: 256 << 10,
        base_chunk_bytes: REMAP_DEFAULT_READ_CHUNK_TARGET_BYTES,
        base_posting_batch_bytes: 8 << 20,
        base_write_queue_size: 2,
        base_posting_batch_rows: 65_536,
        available_budget_bytes: strict_budget_bytes,
        partition_pool_bytes: strict_budget_bytes,
    });
    assert!(
        plan.needed_bytes <= strict_budget_bytes,
        "plan must fit within 4 MiB strict budget: {:?}",
        plan
    );

    let total_emitted_arrow_bytes = Arc::new(AtomicUsize::new(0));
    let max_emitted_batch_bytes = Arc::new(AtomicUsize::new(0));
    let batch_count = Arc::new(AtomicUsize::new(0));
    let total_cb = total_emitted_arrow_bytes.clone();
    let max_cb = max_emitted_batch_bytes.clone();
    let count_cb = batch_count.clone();

    let stream_cfg = posting_remap::StreamRemapConfig {
        format_version: format,
        posting_batch_bytes: plan.posting_batch_bytes,
        posting_batch_rows: plan.posting_batch_rows,
        write_queue_size: plan.write_queue_size,
        target_chunk_bytes: plan.target_chunk_bytes,
        max_chunk_tokens: plan.max_chunk_tokens,
        oversized_gate: Arc::new(tokio::sync::Mutex::new(())),
        oversized_headroom_bytes: 0,
        own_pipeline_bytes: plan.output_pipeline_bytes,
        available_budget_bytes: strict_budget_bytes.saturating_sub(plan.read_window_bytes),
        exclusive_mode: true,
        strict_memory_limit: true,
        on_oversized_entered: None,
        on_batch_emitted: Some(Arc::new(move |bytes| {
            total_cb.fetch_add(bytes, Ordering::SeqCst);
            max_cb.fetch_max(bytes, Ordering::SeqCst);
            count_cb.fetch_add(1, Ordering::SeqCst);
        })),
    };
    let outcome = posting_remap::stream_remap_posting_file(
        &posting_list_reader,
        stream_dest_store.as_ref(),
        &posting_path,
        Arc::new(docs),
        orig_num_docs,
        Arc::new(removed),
        stream_cfg,
    )
    .await?;
    assert!(matches!(
        outcome,
        posting_remap::StreamRemapOutcome::Completed(_)
    ));

    let measured_total = total_emitted_arrow_bytes.load(Ordering::SeqCst);
    let measured_max_batch = max_emitted_batch_bytes.load(Ordering::SeqCst);
    let measured_batches = batch_count.load(Ordering::SeqCst);
    assert!(
        measured_total > on_disk_posting_bytes.saturating_mul(4),
        "expected V2.2 constant-encoded positions to expand >4x when materialized: \
         on_disk_posting_bytes={on_disk_posting_bytes}, measured_total={measured_total}"
    );
    let saturated_pipeline_bytes =
        measured_max_batch.saturating_mul(plan.write_queue_size.saturating_add(2));
    assert!(
        saturated_pipeline_bytes <= plan.output_pipeline_bytes,
        "reserved output_pipeline_bytes ({}) must bound saturated emitted Arrow memory \
         ({measured_max_batch} * {} = {saturated_pipeline_bytes}, batches={measured_batches}, \
         on_disk={on_disk_posting_bytes}, total_emitted={measured_total})",
        plan.output_pipeline_bytes,
        plan.write_queue_size + 2
    );

    // End-to-end strict 4 MiB remap through `InvertedIndexBuilder` must succeed
    // and preserve exact remapped positional postings.
    let remap_params = InvertedIndexParams::default()
        .with_position(true)
        .stem(false)
        .memory_limit_mb(4)
        .format_version(InvertedListFormatVersion::V2);
    let mut remapper = InvertedIndexBuilder::from_existing_index(
        remap_params,
        Some(src_store.clone()),
        vec![0],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    remapper
        .remap(&remap_map, src_store, remap_dest_store.as_ref())
        .await?;

    let remapped = InvertedIndex::load(remap_dest_store, None, &LanceCache::no_cache()).await?;
    assert!(
        run_fts_query(&remapped, &["deleted_doc_only"], Operator::Or, false)
            .await
            .is_empty()
    );
    for &idx in &[0u32, num_tokens / 2, num_tokens - 1] {
        let tok = format!("constpos_{idx:04}");
        let expected_addr = u64::from(RowAddress::new_from_parts(5, idx + 1));
        let hits = run_fts_query(&remapped, &[tok.as_str()], Operator::Or, false).await;
        assert_eq!(
            hits.iter().map(|(addr, _)| *addr).collect::<Vec<_>>(),
            vec![expected_addr],
            "token {tok} must map to remapped row address"
        );
    }
    Ok(())
}

/// Increasing the strict memory budget (6 MiB -> 7 MiB) must never cause an
/// oversized V2.2 constant-encoded positional token (hitting `ArrowFallback`)
/// that passes at 6 MiB to fail with `Backpressure` at 7 MiB due to a larger
/// planned read window.
#[tokio::test]
async fn test_remap_v2_2_constant_encoded_oversized_positions_monotonic_across_6mib_and_7mib_budgets()
-> Result<()> {
    let src_dir = TempDir::default();
    let src_store = Arc::new(LanceIndexStore::with_format_version(
        Arc::new(Storage::local()),
        src_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
        lance_file::version::ConcreteFileVersion::V2_2,
    ));

    let num_docs = 120u32;
    let positions_per_doc = 1_440u32;
    let build_params = InvertedIndexParams::default()
        .with_position(true)
        .stem(false)
        .format_version(InvertedListFormatVersion::V2);
    let format = build_params.resolved_format_version();
    let block_size = build_params.posting_block_size();

    let mut partition = InnerBuilder::new_with_format_version_and_block_size(
        0,
        true,
        TokenSetFormat::Fst,
        format,
        block_size,
    );
    let mut mapping = HashMap::new();
    for d in 0..num_docs {
        let old_addr = u64::from(RowAddress::new_from_parts(0, d));
        partition.docs.append(old_addr, positions_per_doc);
        if d == 0 {
            mapping.insert(old_addr, None);
        } else {
            mapping.insert(old_addr, Some(u64::from(RowAddress::new_from_parts(3, d))));
        }
    }

    let doc_positions: Vec<u32> = (0..positions_per_doc).map(|p| p * 2).collect();
    for tok_name in ["oversized_const_a", "oversized_const_b"] {
        partition.tokens.get_or_add(tok_name);
        let mut posting = PostingListBuilder::new_with_block_size(true, block_size);
        for d in 0..num_docs {
            posting.add(d, PositionRecorder::Position(doc_positions.clone().into()));
        }
        partition.posting_lists.push(posting);
    }
    partition.write(src_store.as_ref()).await?;
    InvertedIndexBuilder::new(build_params)
        .write_metadata(src_store.as_ref(), &[0])
        .await?;

    let remap_map = lance_core::utils::row_addr_remap::RowAddrRemap::direct(mapping);
    for budget_mb in [6u64, 7u64] {
        let dest_dir = TempDir::default();
        let dest_store = Arc::new(LanceIndexStore::with_format_version(
            Arc::new(Storage::local()),
            dest_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
            lance_file::version::ConcreteFileVersion::V2_2,
        ));
        let remap_params = InvertedIndexParams::default()
            .with_position(true)
            .stem(false)
            .memory_limit_mb(budget_mb)
            .format_version(InvertedListFormatVersion::V2);
        let mut remapper = InvertedIndexBuilder::from_existing_index(
            remap_params,
            Some(src_store.clone()),
            vec![0],
            TokenSetFormat::Fst,
            None,
            RoaringBitmap::new(),
        );
        remapper
            .remap(&remap_map, src_store.clone(), dest_store.as_ref())
            .await
            .unwrap_or_else(|err| {
                panic!("remap must succeed at strict budget {budget_mb} MiB, got: {err}")
            });

        let remapped = InvertedIndex::load(dest_store, None, &LanceCache::no_cache()).await?;
        for tok_name in ["oversized_const_a", "oversized_const_b"] {
            let hits = run_fts_query(&remapped, &[tok_name], Operator::Or, false).await;
            assert_eq!(
                hits.len(),
                (num_docs - 1) as usize,
                "token {tok_name} at {budget_mb} MiB must preserve all {} surviving docs",
                num_docs - 1
            );
            assert!(
                hits.iter()
                    .all(|(addr, _)| RowAddress::from(*addr).fragment_id() == 3),
                "all surviving hits must map to fragment 3"
            );
        }
    }
    Ok(())
}

/// Regression test for single-partition high-cardinality copy-only and
/// all-deleted remaps under a strict 4 MiB budget: public `remap()` passes no
/// existing tokens and skips upfront `list_files_with_sizes()` for a single
/// partition, so charging the 64 B/term fallback dictionary estimate before
/// checking `removed.is_empty()` / `docs.is_empty()` would falsely return
/// `Error::Backpressure` (32,768 * 64 * 4 = 8 MiB > 4 MiB).
#[tokio::test]
async fn test_remap_single_partition_high_cardinality_copy_only_strict_budget() -> Result<()> {
    let src_dir = TempDir::default();
    let src_store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::local()),
        src_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    ));

    let docs_per_partition = 2_048u32;
    let tokens_per_doc = 16usize; // 32,768 singleton terms in 1 partition
    let build_params = InvertedIndexParams::default()
        .with_position(false)
        .stem(false)
        .format_version(InvertedListFormatVersion::V2);
    let format = build_params.resolved_format_version();
    let block_size = build_params.posting_block_size();

    let mut partition = InnerBuilder::new_with_format_version_and_block_size(
        0,
        false,
        TokenSetFormat::Fst,
        format,
        block_size,
    );
    let mut identity_mapping = HashMap::new();
    let mut delete_all_mapping = HashMap::new();
    for d in 0..docs_per_partition {
        let addr = u64::from(RowAddress::new_from_parts(0, d));
        let doc_id = partition.docs.append(addr, tokens_per_doc as u32);
        identity_mapping.insert(addr, Some(addr));
        delete_all_mapping.insert(addr, None);
        for t in 0..tokens_per_doc {
            let tok = format!("sp0d{d:04}t{t:02}");
            partition.tokens.get_or_add(&tok);
            let mut posting = PostingListBuilder::new_with_block_size(false, block_size);
            posting.add(doc_id, PositionRecorder::Count(1));
            partition.posting_lists.push(posting);
        }
    }
    partition.write(src_store.as_ref()).await?;
    InvertedIndexBuilder::new(build_params)
        .write_metadata(src_store.as_ref(), &[0])
        .await?;

    // Subcase A: identity mapping with distinct dest store must take Fast Path 1
    // (3-file copy) under strict 4 MiB budget without false Backpressure.
    let dest_copy_dir = TempDir::default();
    let dest_copy_store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::local()),
        dest_copy_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    ));
    let remap_params = InvertedIndexParams::default()
        .with_position(false)
        .stem(false)
        .memory_limit_mb(4)
        .format_version(InvertedListFormatVersion::V2);
    let mut copy_remapper = InvertedIndexBuilder::from_existing_index(
        remap_params.clone(),
        Some(src_store.clone()),
        vec![0],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    copy_remapper
        .remap(
            &lance_core::utils::row_addr_remap::RowAddrRemap::direct(identity_mapping),
            src_store.clone(),
            dest_copy_store.as_ref(),
        )
        .await?;
    let copied = InvertedIndex::load(dest_copy_store, None, &LanceCache::no_cache()).await?;
    let hits = run_fts_query(&copied, &["sp0d0007t03"], Operator::Or, false).await;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].0, u64::from(RowAddress::new_from_parts(0, 7)));

    // Subcase B: all-deleted partition must take Fast Path 2 (empty files)
    // under the same strict 4 MiB budget without false Backpressure.
    let dest_empty_dir = TempDir::default();
    let dest_empty_store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::local()),
        dest_empty_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    ));
    let mut empty_remapper = InvertedIndexBuilder::from_existing_index(
        remap_params,
        Some(src_store.clone()),
        vec![0],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    empty_remapper
        .remap(
            &lance_core::utils::row_addr_remap::RowAddrRemap::direct(delete_all_mapping),
            src_store,
            dest_empty_store.as_ref(),
        )
        .await?;
    let emptied = InvertedIndex::load(dest_empty_store, None, &LanceCache::no_cache()).await?;
    let empty_hits = run_fts_query(&emptied, &["sp0d0007t03"], Operator::Or, false).await;
    assert!(empty_hits.is_empty());
    Ok(())
}

#[tokio::test]
async fn test_index_file_copy_memory_bound_native_local_vs_remote() -> Result<()> {
    let local_src_dir = TempDir::default();
    let local_dest_dir = TempDir::default();
    let local_src = LanceIndexStore::new(
        Arc::new(Storage::local()),
        local_src_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    );
    let local_dest = LanceIndexStore::new(
        Arc::new(Storage::local()),
        local_dest_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    );
    assert!(index_file_copy_uses_native_local_copy(
        &local_src,
        &local_dest
    ));
    assert!(index_file_write_uses_local_writer(&local_dest));
    assert_eq!(
        index_file_copy_memory_bound_bytes(&local_src, &local_dest, Some(60 << 20)),
        0
    );
    assert_eq!(
        index_file_copy_memory_bound_bytes(&local_src, &local_dest, None),
        0
    );
    assert_eq!(
        index_file_write_upload_bound_bytes(&local_dest, Some(60 << 20)),
        (256 << 10) + (2 << 20)
    );

    // Durable local store (`local_fsync = true`): streaming copy uses
    // `LocalWriter` (256 KiB `BufWriter` + up to 2 MiB Tokio `fs::File` copy
    // buffer), NOT `ObjectWriter` multipart buffers.
    // - An 8 MiB copy charges 8 MiB + 2.25 MiB = 10.25 MiB (> 9 MiB budget).
    // - A 60 MiB copy charges 32 MiB + 2.25 MiB = 34.25 MiB (< 64 MiB budget).
    let fsync_dest_dir = TempDir::default();
    let fsync_params = lance_io::storage::StorageParams {
        storage_options_accessor: Some(Arc::new(
            lance_io::storage::StorageOptionsAccessor::with_static_options(HashMap::from([(
                "local_fsync".to_owned(),
                "true".to_owned(),
            )])),
        )),
        ..Default::default()
    };
    let (fsync_obj, fsync_path) = Storage::from_uri_and_params(
        Arc::new(lance_io::storage::StorageRegistry::default()),
        &fsync_dest_dir.path_str(),
        &fsync_params,
    )
    .await?;
    let fsync_dest = LanceIndexStore::new(fsync_obj, fsync_path, Arc::new(LanceCache::no_cache()));
    assert!(!index_file_copy_uses_native_local_copy(
        &local_src,
        &fsync_dest
    ));
    assert!(index_file_write_uses_local_writer(&fsync_dest));
    let local_max_iop = Storage::local().max_iop_size();
    let local_writer_max = (256u64 << 10) + (2u64 << 20);
    let expected_fsync_8m =
        ((8u64 << 20).min(local_max_iop.saturating_mul(2)) + local_writer_max) as usize;
    assert_eq!(
        index_file_copy_memory_bound_bytes(&local_src, &fsync_dest, Some(8 << 20)),
        expected_fsync_8m
    );
    if local_max_iop >= (8 << 20) {
        assert!(expected_fsync_8m > (9 << 20));
    }
    let expected_fsync_60m =
        ((60u64 << 20).min(local_max_iop.saturating_mul(2)) + local_writer_max) as usize;
    assert_eq!(
        index_file_copy_memory_bound_bytes(&local_src, &fsync_dest, Some(60 << 20)),
        expected_fsync_60m
    );
    if local_max_iop == (16 << 20) {
        assert_eq!(expected_fsync_60m, (32 << 20) + (2 << 20) + (256 << 10));
        assert!(expected_fsync_60m < (64 << 20));
    }
    assert_eq!(
        index_file_write_upload_bound_bytes(&fsync_dest, Some(60 << 20)),
        local_writer_max as usize
    );

    let mem_obj = Arc::new(Storage::memory());
    let mem_src = LanceIndexStore::new(
        mem_obj.clone(),
        lance_io::storage::Path::from("copy_bound_src"),
        Arc::new(LanceCache::no_cache()),
    );
    let mem_dest = LanceIndexStore::new(
        mem_obj.clone(),
        lance_io::storage::Path::from("copy_bound_dest"),
        Arc::new(LanceCache::no_cache()),
    );
    let (shared_mem_obj, shared_mem_path) = Storage::from_uri_and_params(
        Arc::new(lance_io::storage::StorageRegistry::default()),
        "shared-memory://copy-bound-test/dest",
        &lance_io::storage::StorageParams::default(),
    )
    .await?;
    let shared_mem_dest = LanceIndexStore::new(
        shared_mem_obj,
        shared_mem_path,
        Arc::new(LanceCache::no_cache()),
    );
    assert!(!index_file_copy_uses_native_local_copy(&mem_src, &mem_dest));
    assert!(!index_file_write_uses_local_writer(&mem_dest));
    assert!(!index_file_copy_uses_native_local_copy(
        &mem_src,
        &shared_mem_dest
    ));

    let max_iop = mem_obj.max_iop_size();
    let initial_part = lance_io::object_writer::initial_upload_size() as u64;
    let max_parallel = lance_io::object_writer::max_upload_parallelism() as u64;

    // Small single-PUT file (< initial_upload_size and <= max_iop_size):
    // 1 read chunk + 1 lazy staging buffer = 2 * file_size.
    let small = (1u64 << 20)
        .min(initial_part.saturating_sub(1))
        .min(max_iop);
    if small > 0 {
        assert_eq!(
            index_file_copy_memory_bound_bytes(&mem_src, &mem_dest, Some(small)),
            (small * 2) as usize
        );
        assert_eq!(
            index_file_write_upload_bound_bytes(&mem_dest, Some(small)),
            (small * 2).min(initial_part) as usize
        );
    }

    // Both `memory://` and `shared-memory://` use `InMemoryUpload`, which
    // retains all submitted part capacity (up to `file_size + part_size`) and
    // allocates a second contiguous `file_size` buffer in `complete()`.
    // For 61 MiB with 5 MiB parts, retained capacity (65 MiB) + assembly
    // (61 MiB) = 126 MiB, covered by `2 * file_size + part_size` (127 MiB).
    let large = initial_part
        .saturating_mul(max_parallel.saturating_add(2))
        .max(61 << 20);
    for dest in [&mem_dest, &shared_mem_dest] {
        let large_copy_bound = index_file_copy_memory_bound_bytes(&mem_src, dest, Some(large));
        assert!(
            large_copy_bound >= (large * 2 + initial_part) as usize,
            "in-memory multipart copy bound ({large_copy_bound}) must cover 2*file_size + part_size"
        );
        let large_write_bound = index_file_write_upload_bound_bytes(dest, Some(large));
        assert!(
            large_write_bound >= (large * 2 + initial_part) as usize,
            "in-memory multipart write bound ({large_write_bound}) must cover 2*file_size + part_size"
        );
        if max_iop == (16 << 20) && initial_part == (5 << 20) && max_parallel == 10 {
            assert_eq!(
                index_file_copy_memory_bound_bytes(&mem_src, dest, Some(60 << 20)),
                125 << 20
            );
            assert_eq!(
                index_file_copy_memory_bound_bytes(&mem_src, dest, Some(61 << 20)),
                127 << 20
            );
        }
    }

    // Unknown file size on a streaming store must fail closed.
    assert_eq!(
        index_file_copy_memory_bound_bytes(&mem_src, &mem_dest, None),
        usize::MAX
    );
    assert_eq!(
        index_file_write_upload_bound_bytes(&mem_dest, None),
        usize::MAX
    );
    Ok(())
}

/// Regression test for doc-rewrite upload-buffer accounting in Fast Path 1:
/// a zero-delete row-ID change with tiny postings/tokens and a large (> 5 MiB)
/// covering payload in `docs.lance` must:
/// - succeed under a strict 4 MiB budget on `Storage::local()` (`LocalWriter`
///   256 KiB buffer), and
/// - return `Error::Backpressure` before rewriting on `Storage::memory()`
///   where `ObjectWriter` multipart upload buffers exceed 4 MiB.
#[tokio::test]
async fn test_remap_doc_rewrite_large_covering_upload_strict_budget() -> Result<()> {
    #[derive(Debug)]
    struct WideIncompressibleCovering;

    #[async_trait]
    impl crate::scalar::lance_format::FtsDocumentColumns for WideIncompressibleCovering {
        fn schema(&self, documents: &Schema) -> Arc<Schema> {
            let mut fields = documents.fields.to_vec();
            fields.push(Arc::new(Field::new(
                "wide",
                DataType::FixedSizeBinary(4096),
                false,
            )));
            let mut metadata = documents.metadata.clone();
            metadata.insert("covering_field_ids".into(), "1".into());
            Arc::new(Schema::new_with_metadata(fields, metadata))
        }

        async fn append(&self, documents: RecordBatch, schema: Arc<Schema>) -> Result<RecordBatch> {
            let ids = documents[ROW_ADDR].as_primitive::<arrow_array::types::UInt64Type>();
            let mut wide =
                arrow_array::builder::FixedSizeBinaryBuilder::with_capacity(ids.len(), 4096);
            for &id in ids.values() {
                let mut buf = [0u8; 4096];
                let mut state = id.wrapping_add(0x9e37_79b9_7f4a_7c15);
                for chunk in buf.as_chunks_mut::<8>().0 {
                    state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                    let mut z = state;
                    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                    z ^= z >> 31;
                    *chunk = z.to_le_bytes();
                }
                wide.append_value(buf)?;
            }
            let mut arrays = documents.columns().to_vec();
            arrays.push(Arc::new(wide.finish()));
            Ok(RecordBatch::try_new(schema, arrays)?)
        }
    }

    let local_src_dir = TempDir::default();
    let local_src_store = Arc::new(
        LanceIndexStore::new(
            Arc::new(Storage::local()),
            local_src_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        )
        .with_fts_document_columns(Arc::new(WideIncompressibleCovering)),
    );

    let num_docs = 1_500u32;
    let mut rows = Vec::with_capacity(num_docs as usize);
    let mut moved_mapping = HashMap::with_capacity(num_docs as usize);
    for d in 0..num_docs {
        let old_addr = u64::from(RowAddress::new_from_parts(0, d));
        let new_addr = u64::from(RowAddress::new_from_parts(2, d));
        rows.push((old_addr, "coveranchor".to_owned()));
        moved_mapping.insert(old_addr, Some(new_addr));
    }
    let build_params = InvertedIndexParams::default()
        .with_position(false)
        .stem(false)
        .num_workers(1)
        .format_version(InvertedListFormatVersion::V2);
    let mut builder = InvertedIndexBuilder::new(build_params);
    builder
        .update(
            batch_stream(make_text_batch(&rows)),
            local_src_store.as_ref(),
            None,
        )
        .await?;

    let doc_path = doc_file_path(0);
    let src_files = local_src_store.list_files_with_sizes().await?;
    let on_disk_doc_bytes = src_files
        .iter()
        .find(|f| f.path == doc_path)
        .map(|f| f.size_bytes)
        .expect("part_0_docs.lance must exist");
    assert!(
        on_disk_doc_bytes >= (5 << 20),
        "covering fixture must produce >= 5 MiB docs.lance, got {on_disk_doc_bytes} bytes"
    );

    let remap_map = lance_core::utils::row_addr_remap::RowAddrRemap::direct(moved_mapping);

    // Local store (`LocalWriter` 256 KiB BufWriter + up to 2 MiB Tokio File
    // buffer) succeeds under strict 6 MiB budget even with 1 worker thread
    // (`LANCE_CPU_THREADS=1`, where `covering_read_bytes` is 1.5 MiB).
    let local_dest_dir = TempDir::default();
    let local_dest_store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::local()),
        local_dest_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    ));
    let mut local_remapper = InvertedIndexBuilder::from_existing_index(
        InvertedIndexParams::default()
            .with_position(false)
            .stem(false)
            .memory_limit_mb(6)
            .format_version(InvertedListFormatVersion::V2),
        Some(local_src_store.clone()),
        vec![0],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    local_remapper
        .remap_with(
            (&remap_map).into(),
            local_src_store.clone(),
            local_dest_store.as_ref(),
            &[FieldId::from(1)],
        )
        .await?;
    let remapped = InvertedIndex::load(local_dest_store, None, &LanceCache::no_cache()).await?;
    let hits = run_fts_query(&remapped, &["coveranchor"], Operator::Or, false).await;
    assert_eq!(hits.len(), num_docs as usize);
    assert!(
        hits.iter()
            .all(|(addr, _)| RowAddress::from(*addr).fragment_id() == 2)
    );

    // Stage the same files into `Storage::memory()` (`ObjectWriter`).
    let mem_obj = Arc::new(Storage::memory());
    let mem_src_store = Arc::new(LanceIndexStore::new(
        mem_obj.clone(),
        lance_io::storage::Path::from("covering_upload_mem_src"),
        Arc::new(LanceCache::no_cache()),
    ));
    for file in &src_files {
        local_src_store
            .copy_index_file(&file.path, mem_src_store.as_ref())
            .await?;
    }
    let mem_dest_store = Arc::new(LanceIndexStore::new(
        mem_obj.clone(),
        lance_io::storage::Path::from("covering_upload_mem_dest"),
        Arc::new(LanceCache::no_cache()),
    ));
    let mut remote_remapper = InvertedIndexBuilder::from_existing_index(
        InvertedIndexParams::default()
            .with_position(false)
            .stem(false)
            .memory_limit_mb(4)
            .format_version(InvertedListFormatVersion::V2),
        Some(mem_src_store.clone()),
        vec![0],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    let err = remote_remapper
        .remap_with(
            (&remap_map).into(),
            mem_src_store.clone(),
            mem_dest_store.as_ref(),
            &[FieldId::from(1)],
        )
        .await
        .expect_err("remote doc rewrite with >= 5 MiB covering payload must fail under 4 MiB");
    assert!(matches!(err, Error::Index { .. }), "got {err:?}");
    let dest_files = mem_dest_store.list_files_with_sizes().await?;
    assert!(
        !dest_files.iter().any(|f| f.path == doc_path),
        "rejected remote doc rewrite must not have written {doc_path}"
    );

    // Subcase 3: tiny non-covering source remapped via public `remap()` into a
    // destination store that attaches `WideIncompressibleCovering` (~6 MiB
    // appended) must also reject with `Error::Backpressure` under strict 4 MiB
    // budget before writing `docs.lance`.
    let plain_mem_obj = Arc::new(Storage::memory());
    let plain_src_store = Arc::new(LanceIndexStore::new(
        plain_mem_obj.clone(),
        lance_io::storage::Path::from("plain_src_for_dest_covering"),
        Arc::new(LanceCache::no_cache()),
    ));
    let mut plain_builder = InvertedIndexBuilder::new(
        InvertedIndexParams::default()
            .with_position(false)
            .stem(false)
            .num_workers(1)
            .format_version(InvertedListFormatVersion::V2),
    );
    plain_builder
        .update(
            batch_stream(make_text_batch(&rows)),
            plain_src_store.as_ref(),
            None,
        )
        .await?;
    let plain_src_doc_bytes = plain_src_store
        .list_files_with_sizes()
        .await?
        .into_iter()
        .find(|f| f.path == doc_path)
        .map(|f| f.size_bytes)
        .expect("plain part_0_docs.lance must exist");
    assert!(
        plain_src_doc_bytes < (512 << 10),
        "plain source docs.lance must be tiny (< 512 KiB), got {plain_src_doc_bytes} bytes"
    );

    let dest_with_covering = Arc::new(
        LanceIndexStore::new(
            plain_mem_obj.clone(),
            lance_io::storage::Path::from("dest_with_new_covering"),
            Arc::new(LanceCache::no_cache()),
        )
        .with_fts_document_columns(Arc::new(WideIncompressibleCovering)),
    );
    let mut dest_covering_remapper = InvertedIndexBuilder::from_existing_index(
        InvertedIndexParams::default()
            .with_position(false)
            .stem(false)
            .memory_limit_mb(4)
            .format_version(InvertedListFormatVersion::V2),
        Some(plain_src_store.clone()),
        vec![0],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    let err = dest_covering_remapper
        .remap(
            &remap_map,
            plain_src_store.clone(),
            dest_with_covering.as_ref(),
        )
        .await
        .expect_err(
            "public remap appending >= 5 MiB destination covering payload must fail under 4 MiB",
        );
    assert!(matches!(err, Error::Index { .. }), "got {err:?}");
    let dest_covering_files = dest_with_covering.list_files_with_sizes().await?;
    assert!(
        !dest_covering_files.iter().any(|f| f.path == doc_path),
        "rejected destination-covering remap must not have written {doc_path}"
    );

    // Subcase 4: partial deletion (deleting 1 of 1,500 docs) bypasses Fast Path 1
    // and enters the streaming rewrite path. Both carried covering columns and
    // destination-attached covering columns (~5.86 MiB surviving payload) must
    // still enforce the upload bound and reject with `Error::Backpressure` under
    // strict 4 MiB budget before writing any destination file.
    let mut partial_delete_mapping = HashMap::with_capacity(num_docs as usize);
    for d in 0..num_docs {
        let old_addr = u64::from(RowAddress::new_from_parts(0, d));
        if d == 0 {
            partial_delete_mapping.insert(old_addr, None);
        } else {
            partial_delete_mapping
                .insert(old_addr, Some(u64::from(RowAddress::new_from_parts(2, d))));
        }
    }
    let partial_delete_map =
        lance_core::utils::row_addr_remap::RowAddrRemap::direct(partial_delete_mapping);

    let mem_partial_dest = Arc::new(LanceIndexStore::new(
        mem_obj,
        lance_io::storage::Path::from("covering_upload_mem_partial_dest"),
        Arc::new(LanceCache::no_cache()),
    ));
    let mut partial_carried_remapper = InvertedIndexBuilder::from_existing_index(
        InvertedIndexParams::default()
            .with_position(false)
            .stem(false)
            .memory_limit_mb(4)
            .format_version(InvertedListFormatVersion::V2),
        Some(mem_src_store.clone()),
        vec![0],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    let err = partial_carried_remapper
        .remap_with(
            (&partial_delete_map).into(),
            mem_src_store,
            mem_partial_dest.as_ref(),
            &[FieldId::from(1)],
        )
        .await
        .expect_err(
            "partial-delete remote remap carrying >= 5 MiB covering payload must fail under 4 MiB",
        );
    assert!(matches!(err, Error::Index { .. }), "got {err:?}");
    assert!(
        mem_partial_dest.list_files_with_sizes().await?.is_empty(),
        "rejected partial-delete covering remap must not have written any destination file"
    );

    let dest_partial_with_covering = Arc::new(
        LanceIndexStore::new(
            plain_mem_obj.clone(),
            lance_io::storage::Path::from("dest_partial_with_new_covering"),
            Arc::new(LanceCache::no_cache()),
        )
        .with_fts_document_columns(Arc::new(WideIncompressibleCovering)),
    );
    let mut partial_dest_covering_remapper = InvertedIndexBuilder::from_existing_index(
        InvertedIndexParams::default()
            .with_position(false)
            .stem(false)
            .memory_limit_mb(4)
            .format_version(InvertedListFormatVersion::V2),
        Some(plain_src_store.clone()),
        vec![0],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    let err = partial_dest_covering_remapper
        .remap(
            &partial_delete_map,
            plain_src_store.clone(),
            dest_partial_with_covering.as_ref(),
        )
        .await
        .expect_err(
            "partial-delete public remap appending >= 5 MiB covering payload must fail under 4 MiB",
        );
    assert!(matches!(err, Error::Index { .. }), "got {err:?}");
    assert!(
        dest_partial_with_covering
            .list_files_with_sizes()
            .await?
            .is_empty(),
        "rejected partial-delete destination-covering remap must not have written any file"
    );

    // Subcase 5: skewed deletion (15,000 docs where 1,500 carry incompressible
    // 4 KiB Binary covering values and 13,500 carry empty values; delete all
    // 13,500 empty rows). Nearly the entire ~5.86 MiB covering payload survives
    // despite 90% doc deletion, so strict 4 MiB budget must still reject with
    // `Error::Backpressure` before writing any destination file.
    #[derive(Debug)]
    struct SkewedBinaryCovering {
        wide_count: u32,
    }
    #[async_trait::async_trait]
    impl FtsDocumentColumns for SkewedBinaryCovering {
        fn schema(&self, base: &Schema) -> Arc<Schema> {
            let mut fields = base.fields().iter().cloned().collect::<Vec<_>>();
            fields.push(Arc::new(Field::new("skewed_bin", DataType::Binary, false)));
            let mut metadata = base.metadata().clone();
            metadata.insert("covering_field_ids".into(), "1".into());
            Arc::new(Schema::new_with_metadata(fields, metadata))
        }

        async fn append(&self, documents: RecordBatch, schema: Arc<Schema>) -> Result<RecordBatch> {
            let ids = documents[ROW_ADDR].as_primitive::<arrow_array::types::UInt64Type>();
            let mut builder = arrow_array::builder::BinaryBuilder::new();
            for &id in ids.values() {
                let row_offset = RowAddress::from(id).row_offset();
                if row_offset < self.wide_count {
                    let mut buf = [0u8; 4096];
                    let mut state = id.wrapping_add(0x9e37_79b9_7f4a_7c15);
                    for chunk in buf.as_chunks_mut::<8>().0 {
                        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                        let mut z = state;
                        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                        z ^= z >> 31;
                        *chunk = z.to_le_bytes();
                    }
                    builder.append_value(buf);
                } else {
                    builder.append_value([]);
                }
            }
            let mut arrays = documents.columns().to_vec();
            arrays.push(Arc::new(builder.finish()));
            Ok(RecordBatch::try_new(schema, arrays)?)
        }
    }

    let skewed_mem_obj = Arc::new(Storage::memory());
    let skewed_src_store = Arc::new(
        LanceIndexStore::new(
            skewed_mem_obj.clone(),
            lance_io::storage::Path::from("skewed_covering_src"),
            Arc::new(LanceCache::no_cache()),
        )
        .with_fts_document_columns(Arc::new(SkewedBinaryCovering { wide_count: 1_500 })),
    );
    let skewed_total_docs = 15_000u32;
    let mut skewed_rows = Vec::with_capacity(skewed_total_docs as usize);
    let mut skewed_delete_mapping = HashMap::with_capacity(skewed_total_docs as usize);
    for d in 0..skewed_total_docs {
        let old_addr = u64::from(RowAddress::new_from_parts(0, d));
        skewed_rows.push((old_addr, "skewanchor".to_owned()));
        if d < 1_500 {
            skewed_delete_mapping
                .insert(old_addr, Some(u64::from(RowAddress::new_from_parts(2, d))));
        } else {
            skewed_delete_mapping.insert(old_addr, None);
        }
    }
    let mut skewed_builder = InvertedIndexBuilder::new(
        InvertedIndexParams::default()
            .with_position(false)
            .stem(false)
            .num_workers(1)
            .format_version(InvertedListFormatVersion::V2),
    );
    skewed_builder
        .update(
            batch_stream(make_text_batch(&skewed_rows)),
            skewed_src_store.as_ref(),
            None,
        )
        .await?;
    let skewed_dest_store = Arc::new(LanceIndexStore::new(
        skewed_mem_obj.clone(),
        lance_io::storage::Path::from("skewed_covering_dest"),
        Arc::new(LanceCache::no_cache()),
    ));
    let skewed_map = lance_core::utils::row_addr_remap::RowAddrRemap::direct(skewed_delete_mapping);
    let mut skewed_remapper = InvertedIndexBuilder::from_existing_index(
        InvertedIndexParams::default()
            .with_position(false)
            .stem(false)
            .memory_limit_mb(4)
            .format_version(InvertedListFormatVersion::V2),
        Some(skewed_src_store.clone()),
        vec![0],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    let err = skewed_remapper
        .remap_with(
            (&skewed_map).into(),
            skewed_src_store,
            skewed_dest_store.as_ref(),
            &[FieldId::from(1)],
        )
        .await
        .expect_err("skewed 90% deletion leaving >= 5 MiB covering payload must fail under 4 MiB");
    assert!(matches!(err, Error::Index { .. }), "got {err:?}");
    assert!(
        skewed_dest_store.list_files_with_sizes().await?.is_empty(),
        "rejected skewed-deletion covering remap must not have written any destination file"
    );

    // Subcase 6: filtered segment rewrite (`stream_filter_rewrite_to_with_budget`)
    // appending >= 5 MiB destination covering payload must also enforce upload
    // admission under strict 4 MiB budget before opening any destination writer.
    let filter_dest_store = Arc::new(
        LanceIndexStore::new(
            plain_mem_obj,
            lance_io::storage::Path::from("filtered_rewrite_dest_covering"),
            Arc::new(LanceCache::no_cache()),
        )
        .with_fts_document_columns(Arc::new(WideIncompressibleCovering)),
    );
    let filter_part = InvertedPartition::load(
        plain_src_store,
        0,
        None,
        &LanceCache::no_cache(),
        TokenSetFormat::Fst,
    )
    .await?;
    let mut deleted_rows = lance_select::RowAddrTreeMap::new();
    deleted_rows.insert(u64::from(RowAddress::new_from_parts(0, 0)));
    let mut to_keep = RoaringBitmap::new();
    to_keep.insert(0);
    let filter = OldIndexDataFilter::RowAddresses {
        to_keep,
        to_remove: RoaringBitmap::new(),
        deleted_rows,
    };
    let err = filter_part
        .stream_filter_rewrite_to_with_budget(
            filter_dest_store.as_ref(),
            0,
            &posting_file_path(0),
            &token_file_path(0),
            &doc_file_path(0),
            InvertedListFormatVersion::V2,
            Some(&filter),
            256 << 10,
            256,
            64 << 10,
            Some(4 << 20),
            Some(512 << 10),
            true,
        )
        .await
        .expect_err(
            "filtered rewrite appending >= 5 MiB destination covering must fail under 4 MiB",
        );
    assert!(matches!(err, Error::Backpressure { .. }), "got {err:?}");
    assert!(
        filter_dest_store.list_files_with_sizes().await?.is_empty(),
        "rejected filtered rewrite must not have written any destination file"
    );
    Ok(())
}

/// Regression test for backend-aware Fast Path 1 copy accounting:
/// - A large (> 5 MiB) posting file copied on native local storage
///   (`Storage::local()`, `std::fs::copy`) must succeed under a strict
///   4 MiB budget instead of being falsely rejected.
/// - The exact same > 5 MiB posting file copied on a remote/streaming store
///   (`Storage::memory()`, `ObjectWriter` multipart upload) must return
///   `Error::Index` before copying when the streaming copy bound
///   exceeds the strict memory budget.
#[tokio::test]
async fn test_remap_copy_only_large_file_native_local_succeeds_remote_rejects_strict_budget()
-> Result<()> {
    assert_large_copy_remap_budget(false).await
}

#[tokio::test]
async fn test_remap_copy_only_charges_custom_cloud_copy_fallback() -> Result<()> {
    const CHILD_ENV: &str = "LANCE_TEST_CUSTOM_REMAP_COPY_LIMIT";
    if std::env::var_os(CHILD_ENV).is_some() {
        return assert_large_copy_remap_budget(true).await;
    }
    let child = std::process::Command::new(std::env::current_exe()?)
        .args([
            "--exact",
            std::thread::current().name().unwrap(),
            "--nocapture",
        ])
        .env(CHILD_ENV, "1")
        .env("LANCE_IO_SERVER_SIDE_COPY_ENABLED", "true")
        .output()?;
    assert!(
        child.status.success() && String::from_utf8_lossy(&child.stdout).contains("1 passed"),
        "custom backend child failed: {}
{}",
        String::from_utf8_lossy(&child.stdout),
        String::from_utf8_lossy(&child.stderr)
    );
    Ok(())
}

async fn assert_large_copy_remap_budget(custom_copy_limit: bool) -> Result<()> {
    let local_src_dir = TempDir::default();
    let local_src_store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::local()),
        local_src_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    ));

    let num_docs = 4_096u32;
    let num_tokens = if custom_copy_limit { 2_048u32 } else { 200u32 };
    let build_params = InvertedIndexParams::default()
        .with_position(true)
        .stem(false)
        .format_version(InvertedListFormatVersion::V2);
    let format = build_params.resolved_format_version();
    let block_size = build_params.posting_block_size();

    let mut partition = InnerBuilder::new_with_format_version_and_block_size(
        0,
        true,
        TokenSetFormat::Fst,
        format,
        block_size,
    );
    let mut identity_mapping = HashMap::with_capacity(num_docs as usize);
    for d in 0..num_docs {
        let addr = u64::from(RowAddress::new_from_parts(0, d));
        partition.docs.append(addr, num_tokens * 5);
        identity_mapping.insert(addr, Some(addr));
    }
    let mut rng_state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_delta = || -> u32 {
        rng_state = rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        1 + ((z as u32) & 0x7fff)
    };
    for t in 0..num_tokens {
        partition.tokens.get_or_add(&format!("large_tok_{t:03}"));
        let mut posting = PostingListBuilder::new_with_block_size(true, block_size);
        for d in 0..num_docs {
            let p0 = next_delta();
            let p1 = p0 + next_delta();
            let p2 = p1 + next_delta();
            let p3 = p2 + next_delta();
            let p4 = p3 + next_delta();
            posting.add(
                d,
                PositionRecorder::Position(vec![p0, p1, p2, p3, p4].into()),
            );
        }
        partition.posting_lists.push(posting);
    }
    partition.write(local_src_store.as_ref()).await?;
    InvertedIndexBuilder::new(build_params)
        .write_metadata(local_src_store.as_ref(), &[0])
        .await?;

    let posting_path = posting_file_path(0);
    let src_files = local_src_store.list_files_with_sizes().await?;
    let on_disk_posting_bytes = src_files
        .iter()
        .find(|f| f.path == posting_path)
        .map(|f| f.size_bytes)
        .expect("part_0_invert.lance must exist");
    let minimum_posting_size = if custom_copy_limit { 60 << 20 } else { 5 << 20 };
    assert!(
        on_disk_posting_bytes >= minimum_posting_size,
        "test fixture needs {minimum_posting_size} posting bytes, got {on_disk_posting_bytes}"
    );

    let remap_map = lance_core::utils::row_addr_remap::RowAddrRemap::direct(identity_mapping);

    // Subcase A: native local-to-local copy (`std::fs::copy`) succeeds under
    // strict 4 MiB budget even though `part_0_invert.lance` is > 5 MiB.
    let local_dest_dir = TempDir::default();
    let local_dest_store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::local()),
        local_dest_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    ));
    let mut local_remapper = InvertedIndexBuilder::from_existing_index(
        InvertedIndexParams::default()
            .with_position(true)
            .stem(false)
            .memory_limit_mb(4)
            .format_version(InvertedListFormatVersion::V2),
        Some(local_src_store.clone()),
        vec![0],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    local_remapper
        .remap(
            &remap_map,
            local_src_store.clone(),
            local_dest_store.as_ref(),
        )
        .await?;
    let copied = InvertedIndex::load(local_dest_store, None, &LanceCache::no_cache()).await?;
    let hits = run_fts_query(&copied, &["large_tok_000"], Operator::Or, false).await;
    assert_eq!(hits.len(), num_docs as usize);

    // Stage the exact same index files into an in-memory (remote/streaming)
    // `Storage::memory()` store so copy uses `copy_via_stream_inner` +
    // `ObjectWriter`.
    let mem_obj = if custom_copy_limit {
        use lance_io::storage::providers::memory::MemoryStoreProvider;
        use lance_io::storage::{BackendConfig, StorageParams, StorageProvider, StorageRegistry};

        #[derive(Debug)]
        struct LimitedCloudProvider;

        #[async_trait]
        impl StorageProvider for LimitedCloudProvider {
            async fn new_backend(
                &self,
                base_path: url::Url,
                params: &StorageParams,
            ) -> Result<BackendConfig> {
                let mut backend = MemoryStoreProvider.new_backend(base_path, params).await?;
                backend.scheme = "s3".to_string();
                backend.is_local = false;
                backend.is_remote = true;
                backend.max_single_copy_size = Some(32 << 20);
                Ok(backend)
            }
        }

        let registry = Arc::new(StorageRegistry::default());
        registry.insert("s3", Arc::new(LimitedCloudProvider));
        Storage::from_uri_and_params(
            registry,
            "s3://fts-copy-custom-cap/",
            &StorageParams::default(),
        )
        .await?
        .0
    } else {
        Arc::new(Storage::memory())
    };
    let mem_src_store = Arc::new(LanceIndexStore::new(
        mem_obj.clone(),
        lance_io::storage::Path::from("large_copy_mem_src"),
        Arc::new(LanceCache::no_cache()),
    ));
    for file in &src_files {
        local_src_store
            .copy_index_file(&file.path, mem_src_store.as_ref())
            .await?;
    }

    // Subcase B & C: remote streaming copy exceeds strict 4 MiB and 10 MiB
    // budgets (posting file >= 5 MiB requires >= 15 MiB for read + 2x5 MiB
    // multipart upload buffers) and must fail before copying.
    for budget_mb in [4u64, 10u64] {
        let mem_dest_store = Arc::new(LanceIndexStore::new(
            mem_obj.clone(),
            lance_io::storage::Path::from(format!("large_copy_mem_dest_{budget_mb}")),
            Arc::new(LanceCache::no_cache()),
        ));
        let mut remote_remapper = InvertedIndexBuilder::from_existing_index(
            InvertedIndexParams::default()
                .with_position(true)
                .stem(false)
                .memory_limit_mb(budget_mb)
                .format_version(InvertedListFormatVersion::V2),
            Some(mem_src_store.clone()),
            vec![0],
            TokenSetFormat::Fst,
            None,
            RoaringBitmap::new(),
        );
        let err = remote_remapper
            .remap(&remap_map, mem_src_store.clone(), mem_dest_store.as_ref())
            .await
            .expect_err(&format!(
                "remote streaming copy of {on_disk_posting_bytes}-byte posting file must be \
                 rejected under strict {budget_mb} MiB budget"
            ));
        assert!(
            matches!(err, Error::Index { .. }),
            "expected terminal index error under {budget_mb} MiB budget, got {err:?}"
        );
        assert!(
            err.to_string().contains("streaming file copy"),
            "got {err:?}"
        );
        let dest_files = mem_dest_store.list_files_with_sizes().await?;
        assert!(
            !dest_files.iter().any(|f| f.path == posting_path),
            "rejected remote copy must not have copied {posting_path}"
        );
    }

    Ok(())
}

/// Regression test for constrained-cgroup upload parallelism and server-side
/// cloud copy accounting:
/// - In a 256 MiB cgroup with default settings, `ObjectWriter::new` caps
///   in-flight multipart uploads to 2 (15 MiB total with 5 MiB parts), so a
///   60 MiB cloud copy with 16 MiB read chunks charges 32 + 15 = 47 MiB
///   (<= 64 MiB strict budget) instead of 32 + 55 = 87 MiB.
/// - Same-client S3 with `LANCE_IO_SERVER_SIDE_COPY_ENABLED` charges 0 bytes
///   for files <= 5 GiB and falls back to streaming above 5 GiB; cross-client
///   cloud copies always charge the streaming bound.
#[tokio::test]
async fn test_index_file_copy_memory_bound_cloud_cgroup_and_server_side_copy() -> Result<()> {
    use crate::scalar::lance_format::index_file_copy_memory_bound_bytes_with_policy;
    use lance_io::storage::providers::BackendConfig;
    use lance_io::storage::providers::memory::MemoryStoreProvider;
    use lance_io::storage::{StorageParams, StorageProvider, StorageRegistry};

    #[derive(Debug)]
    struct CloudMemoryProvider;

    #[async_trait]
    impl StorageProvider for CloudMemoryProvider {
        async fn new_backend(
            &self,
            base_path: url::Url,
            params: &StorageParams,
        ) -> Result<BackendConfig> {
            let custom_copy_limit = base_path.host_str() == Some("fts-copy-bound-b");
            let mut config = MemoryStoreProvider.new_backend(base_path, params).await?;
            config.scheme = "s3".to_string();
            config.is_local = false;
            config.is_remote = true;
            config.max_single_copy_size = Some(if custom_copy_limit { 32 << 20 } else { 5 << 30 });
            config.io_parallelism = 64;
            Ok(config)
        }
    }

    let registry_a = Arc::new(StorageRegistry::default());
    registry_a.insert("s3", Arc::new(CloudMemoryProvider));
    let (cloud_a, _) = Storage::from_uri_and_params(
        registry_a,
        "s3://fts-copy-bound-a/",
        &StorageParams::default(),
    )
    .await?;
    let cloud_a = Arc::new(cloud_a.with_max_iop_size_for_test(16 << 20));

    let registry_b = Arc::new(StorageRegistry::default());
    registry_b.insert("s3", Arc::new(CloudMemoryProvider));
    let (cloud_b, _) = Storage::from_uri_and_params(
        registry_b,
        "s3://fts-copy-bound-b/",
        &StorageParams::default(),
    )
    .await?;
    let cloud_b = Arc::new(cloud_b.with_max_iop_size_for_test(16 << 20));

    let src_a = LanceIndexStore::new(
        cloud_a.clone(),
        lance_io::storage::Path::from("src"),
        Arc::new(LanceCache::no_cache()),
    );
    let dest_a = LanceIndexStore::new(
        cloud_a,
        lance_io::storage::Path::from("dest"),
        Arc::new(LanceCache::no_cache()),
    );
    let dest_b = LanceIndexStore::new(
        cloud_b,
        lance_io::storage::Path::from("dest"),
        Arc::new(LanceCache::no_cache()),
    );

    assert_eq!(
        index_file_copy_memory_bound_bytes_with_policy(&dest_b, &dest_b, Some(32 << 20), 2, true),
        0
    );
    assert!(
        index_file_copy_memory_bound_bytes_with_policy(
            &dest_b,
            &dest_b,
            Some((32 << 20) + 1),
            2,
            true
        ) > (4 << 20)
    );
    assert!(
        index_file_copy_memory_bound_bytes_with_policy(&dest_b, &dest_b, Some(60 << 20), 2, true)
            > (4 << 20)
    );

    let initial_part = lance_io::object_writer::initial_upload_size();
    let max_parallel = lance_io::object_writer::max_upload_parallelism();

    // 256 MiB cgroup shrinks default 10 in-flight parts down to 2 (15 MiB total);
    // explicit LANCE_UPLOAD_CONCURRENCY or >= 2 GiB / uncapped hosts keep full parallelism.
    if initial_part == (5 << 20) && max_parallel == 10 {
        // The writer-policy tests cover resolution of this two-part limit.
        let cgroup_256m_parallel = 2;

        // 60 MiB cloud copy in a 256 MiB cgroup: 32 MiB reads + 15 MiB upload = 47 MiB <= 64 MiB.
        let cgroup_60m_bound = index_file_copy_memory_bound_bytes_with_policy(
            &src_a,
            &dest_a,
            Some(60 << 20),
            cgroup_256m_parallel,
            false,
        );
        assert_eq!(cgroup_60m_bound, (32 << 20) + (15 << 20));
        assert!(cgroup_60m_bound <= (64 << 20));

        // Uncapped host (10 in-flight parts): 32 MiB reads + 55 MiB upload = 87 MiB.
        let uncapped_60m_bound = index_file_copy_memory_bound_bytes_with_policy(
            &src_a,
            &dest_a,
            Some(60 << 20),
            10,
            false,
        );
        assert_eq!(uncapped_60m_bound, (32 << 20) + (55 << 20));
    }

    // Same-client S3 with server-side copy enabled uses 0 streaming bytes <= 5 GiB,
    // and falls back to streaming above 5 GiB.
    assert_eq!(
        index_file_copy_memory_bound_bytes_with_policy(&src_a, &dest_a, Some(60 << 20), 2, true),
        0
    );
    assert_eq!(
        index_file_copy_memory_bound_bytes_with_policy(&src_a, &dest_a, Some(5 << 30), 2, true),
        0
    );
    assert!(
        index_file_copy_memory_bound_bytes_with_policy(
            &src_a,
            &dest_a,
            Some((5 << 30) + 1),
            2,
            true
        ) > 0
    );

    // Cross-client cloud copy cannot use server-side copy even when enabled.
    assert!(
        index_file_copy_memory_bound_bytes_with_policy(&src_a, &dest_b, Some(60 << 20), 2, true)
            > 0
    );

    Ok(())
}

/// Regression test for strict Fast Path 1 size lookup:
/// - Single modern partitions already have `file_size_bytes()` on the opened
///   posting, token, and doc readers, so strict 3-file copy and 2-file copy +
///   doc rewrite must succeed without calling `list_files_with_sizes()`.
/// - If a custom reader reports `file_size_bytes() == None` and the fallback
///   `list_files_with_sizes()` fails, the real storage error must propagate
///   instead of being turned into `Error::Backpressure`.
#[tokio::test]
async fn test_remap_strict_copy_uses_reader_sizes_and_propagates_list_error() -> Result<()> {
    use std::ops::Range;

    struct NoSizeReader {
        inner: Arc<dyn IndexReader>,
    }

    #[async_trait]
    impl IndexReader for NoSizeReader {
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
            self.inner.read_range(range, projection).await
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

    #[derive(Debug, Clone)]
    struct FailingListStore {
        inner: Arc<dyn IndexStore>,
        list_calls: Arc<AtomicUsize>,
        hide_reader_sizes: bool,
    }

    impl DeepSizeOf for FailingListStore {
        fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
            self.inner.deep_size_of_children(context)
        }
    }

    #[async_trait]
    impl IndexStore for FailingListStore {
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
                list_calls: self.list_calls.clone(),
                hide_reader_sizes: self.hide_reader_sizes,
            })
        }
        fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.with_io_buffer_size(bytes),
                list_calls: self.list_calls.clone(),
                hide_reader_sizes: self.hide_reader_sizes,
            })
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
            if self.hide_reader_sizes {
                Ok(Arc::new(NoSizeReader { inner: reader }))
            } else {
                Ok(reader)
            }
        }
        async fn copy_index_file(
            &self,
            name: &str,
            dest_store: &dyn IndexStore,
        ) -> Result<IndexFile> {
            self.inner.copy_index_file(name, dest_store).await
        }
        async fn copy_index_file_to(
            &self,
            src_name: &str,
            dest_name: &str,
            dest_store: &dyn IndexStore,
        ) -> Result<IndexFile> {
            self.inner
                .copy_index_file_to(src_name, dest_name, dest_store)
                .await
        }
        async fn rename_index_file(&self, name: &str, new_name: &str) -> Result<IndexFile> {
            self.inner.rename_index_file(name, new_name).await
        }
        async fn delete_index_file(&self, name: &str) -> Result<()> {
            self.inner.delete_index_file(name).await
        }
        async fn list_files_with_sizes(&self) -> Result<Vec<IndexFile>> {
            self.list_calls.fetch_add(1, Ordering::SeqCst);
            Err(Error::io("simulated LIST failure"))
        }
    }

    let mem_obj = Arc::new(Storage::memory());
    let src_store = Arc::new(LanceIndexStore::new(
        mem_obj.clone(),
        lance_io::storage::Path::from("strict_reader_size_src"),
        Arc::new(LanceCache::no_cache()),
    ));

    let rows: Vec<(u64, String)> = (0..64u32)
        .map(|d| {
            (
                u64::from(RowAddress::new_from_parts(0, d)),
                format!("tok{d}"),
            )
        })
        .collect();
    let mut build = InvertedIndexBuilder::new(
        InvertedIndexParams::default()
            .with_position(false)
            .stem(false)
            .num_workers(1)
            .format_version(InvertedListFormatVersion::V2),
    );
    build
        .update(
            batch_stream(make_text_batch(&rows)),
            src_store.as_ref(),
            None,
        )
        .await?;

    let identity_map = lance_core::utils::row_addr_remap::RowAddrRemap::direct(
        rows.iter().map(|(addr, _)| (*addr, Some(*addr))).collect(),
    );
    let moved_map = lance_core::utils::row_addr_remap::RowAddrRemap::direct(
        rows.iter()
            .enumerate()
            .map(|(idx, (addr, _))| {
                (
                    *addr,
                    Some(u64::from(RowAddress::new_from_parts(2, idx as u32))),
                )
            })
            .collect(),
    );

    // Subcase 1: 3-file copy succeeds without invoking list_files_with_sizes().
    let list_calls = Arc::new(AtomicUsize::new(0));
    let failing_src = Arc::new(FailingListStore {
        inner: src_store.clone(),
        list_calls: list_calls.clone(),
        hide_reader_sizes: false,
    });
    let dest_copy = Arc::new(LanceIndexStore::new(
        mem_obj.clone(),
        lance_io::storage::Path::from("strict_reader_size_dest_copy"),
        Arc::new(LanceCache::no_cache()),
    ));
    let mut remapper_copy = InvertedIndexBuilder::from_existing_index(
        InvertedIndexParams::default()
            .with_position(false)
            .stem(false)
            .memory_limit_mb(4)
            .format_version(InvertedListFormatVersion::V2),
        Some(failing_src.clone()),
        vec![0],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    remapper_copy
        .remap(&identity_map, failing_src.clone(), dest_copy.as_ref())
        .await?;
    assert_eq!(list_calls.load(Ordering::SeqCst), 0);

    // Subcase 2: 2-file copy + doc rewrite also succeeds without LIST.
    let dest_rewrite = Arc::new(LanceIndexStore::new(
        mem_obj.clone(),
        lance_io::storage::Path::from("strict_reader_size_dest_rewrite"),
        Arc::new(LanceCache::no_cache()),
    ));
    let mut remapper_rewrite = InvertedIndexBuilder::from_existing_index(
        InvertedIndexParams::default()
            .with_position(false)
            .stem(false)
            .memory_limit_mb(4)
            .format_version(InvertedListFormatVersion::V2),
        Some(failing_src.clone()),
        vec![0],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    remapper_rewrite
        .remap(&moved_map, failing_src, dest_rewrite.as_ref())
        .await?;
    assert_eq!(list_calls.load(Ordering::SeqCst), 0);

    // Subcase 3: custom readers without file_size_bytes() fall back to LIST and
    // propagate the storage error rather than masking it as Backpressure.
    let no_size_calls = Arc::new(AtomicUsize::new(0));
    let no_size_src = Arc::new(FailingListStore {
        inner: src_store,
        list_calls: no_size_calls.clone(),
        hide_reader_sizes: true,
    });
    let dest_err = Arc::new(LanceIndexStore::new(
        mem_obj,
        lance_io::storage::Path::from("strict_reader_size_dest_err"),
        Arc::new(LanceCache::no_cache()),
    ));
    let mut remapper_err = InvertedIndexBuilder::from_existing_index(
        InvertedIndexParams::default()
            .with_position(false)
            .stem(false)
            .memory_limit_mb(4)
            .format_version(InvertedListFormatVersion::V2),
        Some(no_size_src.clone()),
        vec![0],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    let err = remapper_err
        .remap(&identity_map, no_size_src, dest_err.as_ref())
        .await
        .expect_err("failed LIST must propagate when reader sizes are unavailable");
    assert_eq!(no_size_calls.load(Ordering::SeqCst), 1);
    assert!(
        matches!(err, Error::IO { .. }),
        "expected IO error from failed LIST, got {err:?}"
    );

    Ok(())
}

#[tokio::test]
async fn test_strict_budget_rejects_cross_file_version_positional_expansion_on_remote_dest()
-> Result<()> {
    let mem_obj = Arc::new(Storage::memory());
    let src_store = Arc::new(LanceIndexStore::with_format_version(
        mem_obj.clone(),
        lance_io::storage::Path::from("cross_ver_v22_src"),
        Arc::new(LanceCache::no_cache()),
        lance_file::version::ConcreteFileVersion::V2_2,
    ));

    // Build a V2.2 positional FTS partition with constant-encoded positions
    // (identical single-token docs) so the compressed V2.2 source file is tiny
    // while a V2.0 rewrite without constant encoding can expand substantially.
    let rows: Vec<(u64, String)> = (0..128u32)
        .map(|d| {
            (
                u64::from(RowAddress::new_from_parts(0, d)),
                "alpha".to_owned(),
            )
        })
        .collect();
    let mut build = InvertedIndexBuilder::new(
        InvertedIndexParams::default()
            .with_position(true)
            .stem(false)
            .num_workers(1)
            .format_version(InvertedListFormatVersion::V2),
    );
    build
        .update(
            batch_stream(make_text_batch(&rows)),
            src_store.as_ref(),
            None,
        )
        .await?;

    // Delete 1 doc so both remap and filtered rewrite must rewrite invert.lance.
    let mut mapping: HashMap<u64, Option<u64>> =
        rows.iter().map(|(addr, _)| (*addr, Some(*addr))).collect();
    mapping.insert(rows[0].0, None);
    let partial_map = lance_core::utils::row_addr_remap::RowAddrRemap::direct(mapping);

    // Cross-version V2.2 -> V2.0 remap into a non-local destination under a
    // strict 4 MiB budget must fail closed with Backpressure before writing.
    let dest_v20 = Arc::new(LanceIndexStore::with_format_version(
        mem_obj.clone(),
        lance_io::storage::Path::from("cross_ver_v20_dest"),
        Arc::new(LanceCache::no_cache()),
        lance_file::version::ConcreteFileVersion::V2_0,
    ));
    let mut remapper_v20 = InvertedIndexBuilder::from_existing_index(
        InvertedIndexParams::default()
            .with_position(true)
            .stem(false)
            .memory_limit_mb(4)
            .format_version(InvertedListFormatVersion::V2),
        Some(src_store.clone()),
        vec![0],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    let err = remapper_v20
        .remap(&partial_map, src_store.clone(), dest_v20.as_ref())
        .await
        .expect_err("V2.2 -> V2.0 non-local remap must fail closed under strict 4 MiB budget");
    assert!(matches!(err, Error::Index { .. }), "got {err:?}");
    assert!(
        dest_v20.list_files_with_sizes().await?.is_empty(),
        "rejected cross-version remap must not write any destination files"
    );

    // Cross-version V2.2 -> V2.0 filtered rewrite must also fail closed.
    let filter_part = InvertedPartition::load(
        src_store.clone(),
        0,
        None,
        &LanceCache::no_cache(),
        TokenSetFormat::Fst,
    )
    .await?;
    let mut deleted_rows = lance_select::RowAddrTreeMap::new();
    deleted_rows.insert(rows[0].0);
    let mut to_keep = RoaringBitmap::new();
    to_keep.insert(0);
    let filter = OldIndexDataFilter::RowAddresses {
        to_keep,
        to_remove: RoaringBitmap::new(),
        deleted_rows,
    };
    let filter_dest_v20 = Arc::new(LanceIndexStore::with_format_version(
        mem_obj.clone(),
        lance_io::storage::Path::from("cross_ver_v20_filter_dest"),
        Arc::new(LanceCache::no_cache()),
        lance_file::version::ConcreteFileVersion::V2_0,
    ));
    let err = filter_part
        .stream_filter_rewrite_to_with_budget(
            filter_dest_v20.as_ref(),
            0,
            &posting_file_path(0),
            &token_file_path(0),
            &doc_file_path(0),
            InvertedListFormatVersion::V2,
            Some(&filter),
            256 << 10,
            256,
            64 << 10,
            Some(4 << 20),
            Some(512 << 10),
            true,
        )
        .await
        .expect_err(
            "V2.2 -> V2.0 non-local filtered rewrite must fail closed under strict 4 MiB budget",
        );
    assert!(matches!(err, Error::Backpressure { .. }), "got {err:?}");
    assert!(
        filter_dest_v20.list_files_with_sizes().await?.is_empty(),
        "rejected cross-version filtered rewrite must not write any destination files"
    );

    // Same-version V2.2 -> V2.2 remap under the exact same strict 4 MiB budget
    // continues to succeed cleanly.
    let dest_v22 = Arc::new(LanceIndexStore::with_format_version(
        mem_obj,
        lance_io::storage::Path::from("cross_ver_v22_dest"),
        Arc::new(LanceCache::no_cache()),
        lance_file::version::ConcreteFileVersion::V2_2,
    ));
    let mut remapper_v22 = InvertedIndexBuilder::from_existing_index(
        InvertedIndexParams::default()
            .with_position(true)
            .stem(false)
            .memory_limit_mb(4)
            .format_version(InvertedListFormatVersion::V2),
        Some(src_store.clone()),
        vec![0],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    remapper_v22
        .remap(&partial_map, src_store, dest_v22.as_ref())
        .await?;
    assert!(!dest_v22.list_files_with_sizes().await?.is_empty());

    Ok(())
}

#[tokio::test]
async fn test_strict_budget_rejects_same_version_constant_covering_expansion_on_remote_dest()
-> Result<()> {
    #[derive(Debug)]
    struct ConstantWideBinaryCovering;

    #[async_trait]
    impl crate::scalar::lance_format::FtsDocumentColumns for ConstantWideBinaryCovering {
        fn schema(&self, documents: &Schema) -> Arc<Schema> {
            let mut fields = documents.fields.to_vec();
            fields.push(Arc::new(Field::new("payload", DataType::Binary, false)));
            let mut metadata = documents.metadata.clone();
            metadata.insert("covering_field_ids".into(), "1".into());
            Arc::new(Schema::new_with_metadata(fields, metadata))
        }

        async fn append(&self, documents: RecordBatch, schema: Arc<Schema>) -> Result<RecordBatch> {
            let n = documents.num_rows();
            let constant_val = vec![0xABu8; 192 * 1024];
            let mut builder = arrow_array::builder::BinaryBuilder::with_capacity(n, n * 192 * 1024);
            for _ in 0..n {
                builder.append_value(&constant_val);
            }
            let mut arrays = documents.columns().to_vec();
            arrays.push(Arc::new(builder.finish()));
            Ok(RecordBatch::try_new(schema, arrays)?)
        }
    }

    let mem_obj = Arc::new(Storage::memory());
    let src_store = Arc::new(
        LanceIndexStore::with_format_version(
            mem_obj.clone(),
            lance_io::storage::Path::from("same_ver_v22_const_covering_src"),
            Arc::new(LanceCache::no_cache()),
            lance_file::version::ConcreteFileVersion::V2_2,
        )
        .with_fts_document_columns(Arc::new(ConstantWideBinaryCovering)),
    );

    // Build with default (uncapped) writer buffer so 32 identical 192 KiB
    // covering values compress into a single V2.2 constant page (~192 KiB).
    let rows: Vec<(u64, String)> = (0..32u32)
        .map(|d| {
            (
                u64::from(RowAddress::new_from_parts(0, d)),
                format!("tok{d}"),
            )
        })
        .collect();
    let mut build = InvertedIndexBuilder::new(
        InvertedIndexParams::default()
            .with_position(false)
            .stem(false)
            .num_workers(1)
            .format_version(InvertedListFormatVersion::V2),
    );
    build
        .update(
            batch_stream(make_text_batch(&rows)),
            src_store.as_ref(),
            None,
        )
        .await?;

    // Remapping into a same-version V2.2 in-memory destination under a strict
    // 4 MiB budget (tighter writer buffer) could flush 32 separate pages (6 MiB),
    // so carried variable-width covering fields must use the unknown-width bound
    // and fail closed with Backpressure before writing any destination file.
    let mut mapping: HashMap<u64, Option<u64>> = rows
        .iter()
        .enumerate()
        .map(|(i, (addr, _))| {
            (
                *addr,
                Some(u64::from(RowAddress::new_from_parts(2, i as u32))),
            )
        })
        .collect();
    mapping.insert(rows[0].0, None);
    let partial_map = lance_core::utils::row_addr_remap::RowAddrRemap::direct(mapping);

    let dest_v22 = Arc::new(LanceIndexStore::with_format_version(
        mem_obj,
        lance_io::storage::Path::from("same_ver_v22_const_covering_dest"),
        Arc::new(LanceCache::no_cache()),
        lance_file::version::ConcreteFileVersion::V2_2,
    ));
    let mut remapper = InvertedIndexBuilder::from_existing_index(
        InvertedIndexParams::default()
            .with_position(false)
            .stem(false)
            .memory_limit_mb(4)
            .format_version(InvertedListFormatVersion::V2),
        Some(src_store.clone()),
        vec![0],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    let err = remapper
        .remap_with(
            (&partial_map).into(),
            src_store,
            dest_v22.as_ref(),
            &[FieldId::from(1)],
        )
        .await
        .expect_err(
            "same-version carried variable-width covering rewrite on memory dest must fail closed under strict 4 MiB budget",
        );
    assert!(matches!(err, Error::Index { .. }), "got {err:?}");
    assert!(
        dest_v22.list_files_with_sizes().await?.is_empty(),
        "rejected carried covering remap must not write any destination files"
    );

    Ok(())
}

#[tokio::test]
async fn test_strict_budget_rejects_same_version_constant_positional_expansion_on_remote_dest()
-> Result<()> {
    let mem_obj = Arc::new(Storage::memory());
    let src_store = Arc::new(LanceIndexStore::with_format_version(
        mem_obj.clone(),
        lance_io::storage::Path::from("same_ver_v22_const_pos_src"),
        Arc::new(LanceCache::no_cache()),
        lance_file::version::ConcreteFileVersion::V2_2,
    ));

    // Construct 48 distinct terms that all share identical large position lists
    // (~140 KiB per term -> >6 MiB total decoded) so V2.2 can collapse the
    // `positions` column into a single ConstantLayout page (~140 KiB on disk).
    let mut inner = InnerBuilder::new_with_format_version_and_block_size(
        0,
        true,
        TokenSetFormat::Fst,
        InvertedListFormatVersion::V2,
        128,
    );
    let num_docs = 512u32;
    for d in 0..num_docs {
        inner
            .docs
            .append(u64::from(RowAddress::new_from_parts(0, d)), 128);
    }
    // 128 positions with ~17-bit deltas (~272 B/doc * 512 docs ~= 139 KiB/term,
    // 48 identical terms ~= 6.7 MiB decoded, collapsing to one ConstantLayout
    // page in the default-buffer V2.2 source).
    let shared_positions: Vec<u32> = (0..128u32).map(|p| p * 80_000 + (p * 37) % 1_009).collect();
    for t in 0..48u32 {
        inner.tokens.get_or_add(&format!("term{t:03}"));
        let mut pb = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
            true,
            InvertedListFormatVersion::V2.posting_tail_codec(),
            128,
        );
        for d in 0..num_docs {
            pb.add(
                d,
                PositionRecorder::Position(shared_positions.clone().into()),
            );
        }
        inner.posting_lists.push(pb);
    }
    inner.write(src_store.as_ref()).await?;

    let src_posting_size = src_store
        .list_files_with_sizes()
        .await?
        .into_iter()
        .find(|f| f.path == posting_file_path(0))
        .expect("source posting file")
        .size_bytes;
    assert!(
        src_posting_size < (1 << 20),
        "V2.2 fixture should compress identical position lists via ConstantLayout below 1 MiB, got {src_posting_size}"
    );
    let dest_remap = Arc::new(LanceIndexStore::with_format_version(
        mem_obj.clone(),
        lance_io::storage::Path::from("same_ver_v22_const_pos_dest_remap"),
        Arc::new(LanceCache::no_cache()),
        lance_file::version::ConcreteFileVersion::V2_2,
    ));
    {
        let probe_reader = src_store.open_index_file(&posting_file_path(0)).await?;
        let bound = crate::scalar::lance_format::index_file_rewrite_upload_bound_bytes(
            src_store.as_ref(),
            &posting_file_path(0),
            Some(probe_reader.as_ref()),
            dest_remap.as_ref(),
            Some(src_posting_size),
            false,
        );
        assert!(
            bound > (4 << 20),
            "out-of-line ConstantLayout metadata bound must exceed 4 MiB, got {bound}"
        );
    }

    let mut mapping: HashMap<u64, Option<u64>> = (0..num_docs)
        .map(|d| {
            let addr = u64::from(RowAddress::new_from_parts(0, d));
            (addr, Some(addr))
        })
        .collect();
    mapping.insert(u64::from(RowAddress::new_from_parts(0, 0)), None);
    let partial_map = lance_core::utils::row_addr_remap::RowAddrRemap::direct(mapping);

    // Same-version V2.2 -> V2.2 remap on `memory://` under a strict 4 MiB
    // budget must detect the ConstantLayout expansion (> 6 MiB) and fail closed.
    let mut remapper = InvertedIndexBuilder::from_existing_index(
        InvertedIndexParams::default()
            .with_position(true)
            .stem(false)
            .memory_limit_mb(4)
            .format_version(InvertedListFormatVersion::V2),
        Some(src_store.clone()),
        vec![0],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    let err = remapper
        .remap(&partial_map, src_store.clone(), dest_remap.as_ref())
        .await
        .expect_err(
            "same-version constant-encoded positional expansion on memory dest must fail under 4 MiB",
        );
    assert!(matches!(err, Error::Index { .. }), "got {err:?}");
    assert!(dest_remap.list_files_with_sizes().await?.is_empty());

    // Filtered rewrite (`stream_filter_rewrite_to_with_budget`) must also reject.
    let filter_part = InvertedPartition::load(
        src_store,
        0,
        None,
        &LanceCache::no_cache(),
        TokenSetFormat::Fst,
    )
    .await?;
    let mut deleted_rows = lance_select::RowAddrTreeMap::new();
    deleted_rows.insert(u64::from(RowAddress::new_from_parts(0, 0)));
    let mut to_keep = RoaringBitmap::new();
    to_keep.insert(0);
    let filter = OldIndexDataFilter::RowAddresses {
        to_keep,
        to_remove: RoaringBitmap::new(),
        deleted_rows,
    };
    let dest_filter = Arc::new(LanceIndexStore::with_format_version(
        mem_obj,
        lance_io::storage::Path::from("same_ver_v22_const_pos_dest_filter"),
        Arc::new(LanceCache::no_cache()),
        lance_file::version::ConcreteFileVersion::V2_2,
    ));
    let err = filter_part
        .stream_filter_rewrite_to_with_budget(
            dest_filter.as_ref(),
            0,
            &posting_file_path(0),
            &token_file_path(0),
            &doc_file_path(0),
            InvertedListFormatVersion::V2,
            Some(&filter),
            256 << 10,
            256,
            64 << 10,
            Some(4 << 20),
            Some(512 << 10),
            true,
        )
        .await
        .expect_err(
            "same-version constant-encoded positional filtered rewrite on memory dest must fail under 4 MiB",
        );
    assert!(matches!(err, Error::Backpressure { .. }), "got {err:?}");
    assert!(dest_filter.list_files_with_sizes().await?.is_empty());

    Ok(())
}

#[tokio::test]
async fn test_inverted_index_load_enforces_dictionary_open_budget_before_decoding() -> Result<()> {
    let dir = TempDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::local()),
        dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    ));

    // Build a 4-partition FTS segment whose combined FST dictionaries are
    // comfortably larger than a strict open budget (~40+ KiB each).
    let mut part_ids = Vec::new();
    let mut total_token_file_bytes = 0u64;
    for part_id in 0..4u64 {
        let mut inner = InnerBuilder::new_with_format_version_and_block_size(
            part_id,
            false,
            TokenSetFormat::Fst,
            InvertedListFormatVersion::V2,
            128,
        );
        inner
            .docs
            .append(u64::from(RowAddress::new_from_parts(part_id as u32, 0)), 1);
        for t in 0..4_000u32 {
            // Deterministic high-entropy hex keys so FST prefix/suffix sharing
            // stays minimal and each partition's FST stays comfortably large.
            let mut z = ((part_id + 1) << 32) ^ (t as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            let h1 = z ^ (z >> 31);
            let h2 = h1.rotate_left(23).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            inner.tokens.get_or_add(&format!("t{h1:016x}{h2:016x}"));
            let mut pb = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
                false,
                InvertedListFormatVersion::V2.posting_tail_codec(),
                128,
            );
            pb.add(0, PositionRecorder::Count(1));
            inner.posting_lists.push(pb);
        }
        inner.write(store.as_ref()).await?;
        part_ids.push(part_id);
    }
    let params = InvertedIndexParams::default()
        .with_position(false)
        .stem(false)
        .format_version(InvertedListFormatVersion::V2);
    let metadata = HashMap::from([
        ("params".to_string(), serde_json::to_string(&params)?),
        ("partitions".to_string(), serde_json::to_string(&part_ids)?),
        (
            TOKEN_SET_FORMAT_KEY.to_string(),
            TokenSetFormat::Fst.to_string(),
        ),
        (
            POSTING_TAIL_CODEC_KEY.to_string(),
            InvertedListFormatVersion::V2
                .posting_tail_codec()
                .as_str()
                .to_string(),
        ),
        (
            FTS_FORMAT_VERSION_KEY.to_string(),
            InvertedListFormatVersion::V2.index_version().to_string(),
        ),
        (POSTING_BLOCK_SIZE_KEY.to_string(), "128".to_string()),
    ]);
    let schema = Arc::new(Schema::new_with_metadata(
        vec![Field::new(DELETED_FRAGMENTS_COL, DataType::Binary, false)],
        metadata,
    ));
    let mut writer = store.new_index_file(METADATA_FILE, schema).await?;
    writer.finish().await?;

    for f in store.list_files_with_sizes().await? {
        if f.path.ends_with(TOKENS_FILE) {
            total_token_file_bytes += f.size_bytes;
        }
    }
    assert!(
        total_token_file_bytes > (64 << 10),
        "expected >64 KiB total token files across 4 partitions, got {total_token_file_bytes}"
    );

    // Budget smaller than combined token files must reject via preflight before
    // decoding all partitions into RAM.
    let tight_budget = (total_token_file_bytes as usize) / 2;
    let err = InvertedIndex::load_with_dictionary_budget_for_test(
        store.clone(),
        &LanceCache::no_cache(),
        tight_budget,
        true,
    )
    .await
    .expect_err("multi-partition open exceeding strict dictionary budget must fail closed");
    assert!(matches!(err, Error::Backpressure { .. }), "got {err:?}");

    // Budget with comfortable headroom for resident + 2x transient decode must succeed.
    let ample_budget = (total_token_file_bytes as usize) * 8;
    let loaded = InvertedIndex::load_with_dictionary_budget_for_test(
        store,
        &LanceCache::no_cache(),
        ample_budget,
        true,
    )
    .await?;
    assert_eq!(loaded.partition_count(), 4);

    Ok(())
}

#[tokio::test]
async fn test_to_remapped_batch_with_budget_rejects_oversized_fst_expansion() -> Result<()> {
    use arrow_array::cast::AsArray;

    let mut dict = TokenDictionary::default();
    for i in 0..2_000u32 {
        let mut z = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let h = z ^ (z >> 31);
        dict.get_or_add(&format!("k{h:016x}"));
    }
    let token_set =
        TokenSet::decode_batch(dict.to_batch(TokenSetFormat::Fst)?, TokenSetFormat::Fst).await?;
    // Non-contiguous removals rebuild the FST with new dense token IDs.
    let removed: Vec<u32> = (0..2_000u32).step_by(3).collect();
    let full = token_set.to_remapped_batch_with_budget(&removed, TokenSetFormat::Fst, None)?;
    let full_fst_len = full
        .column_by_name(crate::scalar::inverted::index::TOKEN_FST_BYTES_COL)
        .expect("fst bytes column")
        .as_binary::<i64>()
        .value(0)
        .len();
    assert!(
        full_fst_len > 4096,
        "expected non-trivial serialized FST (>4 KiB), got {full_fst_len}"
    );

    let err = token_set
        .to_remapped_batch_with_budget(&removed, TokenSetFormat::Fst, Some(full_fst_len / 4))
        .expect_err("rebuilt FST exceeding strict output cap must abort with Backpressure");
    assert!(matches!(err, Error::Backpressure { .. }), "got {err:?}");

    Ok(())
}

#[tokio::test]
async fn test_open_dictionary_budget_fails_closed_when_dictionary_size_unknown() -> Result<()> {
    use async_trait::async_trait;
    use std::any::Any;
    use std::ops::Range;

    struct OpaqueReader {
        inner: Arc<dyn IndexReader>,
        read_range_calls: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl IndexReader for OpaqueReader {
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
            self.read_range_calls.fetch_add(1, Ordering::SeqCst);
            self.inner.read_range(range, projection).await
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

    #[derive(Debug, Clone)]
    struct OpaqueStore {
        inner: Arc<dyn IndexStore>,
        token_read_calls: Arc<AtomicUsize>,
    }

    impl DeepSizeOf for OpaqueStore {
        fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
            self.inner.deep_size_of_children(context)
        }
    }

    #[async_trait]
    impl IndexStore for OpaqueStore {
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
                token_read_calls: self.token_read_calls.clone(),
            })
        }
        fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.with_io_buffer_size(bytes),
                token_read_calls: self.token_read_calls.clone(),
            })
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
            if name.ends_with(TOKENS_FILE) {
                Ok(Arc::new(OpaqueReader {
                    inner: reader,
                    read_range_calls: self.token_read_calls.clone(),
                }))
            } else {
                Ok(reader)
            }
        }
        async fn copy_index_file(
            &self,
            name: &str,
            dest_store: &dyn IndexStore,
        ) -> Result<IndexFile> {
            self.inner.copy_index_file(name, dest_store).await
        }
        async fn copy_index_file_to(
            &self,
            src_name: &str,
            dest_name: &str,
            dest_store: &dyn IndexStore,
        ) -> Result<IndexFile> {
            self.inner
                .copy_index_file_to(src_name, dest_name, dest_store)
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

    let mem_obj = Arc::new(Storage::memory());
    let store = Arc::new(LanceIndexStore::new(
        mem_obj,
        lance_io::storage::Path::from("opaque_dict_budget_test"),
        Arc::new(LanceCache::no_cache()),
    ));
    let mut builder = InvertedIndexBuilder::new(
        InvertedIndexParams::default()
            .with_position(false)
            .stem(false)
            .num_workers(1)
            .format_version(InvertedListFormatVersion::V2),
    );
    let rows: Vec<(u64, String)> = (0..128u32)
        .map(|d| {
            (
                u64::from(RowAddress::new_from_parts(0, d)),
                format!("tok_{d:04}"),
            )
        })
        .collect();
    builder
        .update(batch_stream(make_text_batch(&rows)), store.as_ref(), None)
        .await?;

    let token_read_calls = Arc::new(AtomicUsize::new(0));
    let opaque = Arc::new(OpaqueStore {
        inner: store.clone(),
        token_read_calls: token_read_calls.clone(),
    });
    // Opaque wrapper and non-cloud in-memory stores must fail closed for
    // unknown-width covering uploads, while local direct-I/O `LocalWriter`
    // stays bounded at 256 KiB BufWriter + 2 MiB Tokio copy buffer.
    assert_eq!(
        index_file_write_unknown_size_upload_bound_bytes(opaque.as_ref()),
        usize::MAX
    );
    assert_eq!(
        index_file_write_unknown_size_upload_bound_bytes(store.as_ref()),
        usize::MAX
    );
    let local_dir = TempDir::default();
    let local_store = LanceIndexStore::new(
        Arc::new(Storage::local()),
        local_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    );
    assert_eq!(
        index_file_write_unknown_size_upload_bound_bytes(&local_store),
        (256 << 10) + (2 << 20)
    );

    let err = InvertedIndex::load_with_dictionary_budget_for_test(
        opaque,
        &LanceCache::no_cache(),
        64 << 20,
        true,
    )
    .await
    .expect_err("unknown dictionary size under strict budget must fail closed before reading");
    assert!(matches!(err, Error::Backpressure { .. }), "got {err:?}");
    assert_eq!(
        token_read_calls.load(Ordering::SeqCst),
        0,
        "must reject before calling read_range on unknown-size token reader"
    );

    Ok(())
}

#[tokio::test]
async fn test_remap_rejects_destination_attached_variable_width_covering_under_strict_budget()
-> Result<()> {
    #[derive(Debug)]
    struct TrackingVariableWidthCovering {
        append_calls: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl FtsDocumentColumns for TrackingVariableWidthCovering {
        fn schema(&self, documents: &Schema) -> Arc<Schema> {
            let mut fields = documents
                .fields()
                .iter()
                .map(|f| f.as_ref().clone())
                .collect::<Vec<_>>();
            fields.push(Field::new("blob", DataType::Binary, false));
            Arc::new(Schema::new(fields))
        }

        async fn append(&self, documents: RecordBatch, schema: Arc<Schema>) -> Result<RecordBatch> {
            self.append_calls.fetch_add(1, Ordering::SeqCst);
            let mut builder = arrow_array::builder::BinaryBuilder::new();
            let big = vec![0xABu8; 32 << 20];
            for _ in 0..documents.num_rows() {
                builder.append_value(&big);
            }
            let mut cols = documents.columns().to_vec();
            cols.push(Arc::new(builder.finish()));
            Ok(RecordBatch::try_new(schema, cols)?)
        }
    }

    let src_dir = TempDir::default();
    let src_store = Arc::new(LanceIndexStore::new(
        Arc::new(Storage::local()),
        src_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
    ));
    let rows = vec![
        (
            u64::from(RowAddress::new_from_parts(0, 0)),
            "alpha beta".to_owned(),
        ),
        (
            u64::from(RowAddress::new_from_parts(0, 1)),
            "beta gamma".to_owned(),
        ),
    ];
    let params = InvertedIndexParams::default()
        .with_position(false)
        .stem(false)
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

    let append_calls = Arc::new(AtomicUsize::new(0));
    let dest_dir = TempDir::default();
    let dest_store = Arc::new(
        LanceIndexStore::new(
            Arc::new(Storage::local()),
            dest_dir.obj_path(),
            Arc::new(LanceCache::no_cache()),
        )
        .with_fts_document_columns(Arc::new(TrackingVariableWidthCovering {
            append_calls: append_calls.clone(),
        })),
    );
    let mut mapping = HashMap::new();
    mapping.insert(
        u64::from(RowAddress::new_from_parts(0, 0)),
        Some(u64::from(RowAddress::new_from_parts(1, 0))),
    );
    mapping.insert(
        u64::from(RowAddress::new_from_parts(0, 1)),
        Some(u64::from(RowAddress::new_from_parts(1, 1))),
    );
    let remap_map = lance_core::utils::row_addr_remap::RowAddrRemap::direct(mapping);

    let mut remap_builder = InvertedIndexBuilder::from_existing_index(
        params.memory_limit_mb(12),
        Some(src_store.clone()),
        vec![0],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    let err = remap_builder
        .remap(&remap_map, src_store, dest_store.as_ref())
        .await
        .expect_err(
            "strict remap with destination-attached variable-width covering must fail closed",
        );
    assert!(matches!(err, Error::Index { .. }), "got {err:?}");
    assert_eq!(
        append_calls.load(Ordering::SeqCst),
        0,
        "must reject before calling FtsDocumentColumns::append"
    );

    Ok(())
}

/// Regression test for real-world V2.2 FTS files on cloud object stores (`s3://`)
/// and local expanding rewrites:
/// - `docs.lance` (`num_tokens`, variable-length documents so `ConstantLayout` is
///   impossible) compressed with `MiniBlockLayout` LZ4 dictionary over `Flat(32)`
///   yields an exact uncompressed bound (finite even on `memory://`).
/// - `invert.lance` (`compressed_positions`) compressed with `MiniBlockLayout` LZ4
///   dictionary over `Variable` binary blobs has no exact page metadata bound
///   (`opened_index_file_uncompressed_bound_bytes == Some(None)`):
///   - on `memory://`, same-version (`format_may_expand = false`) rewrite fails
///     closed with `usize::MAX`;
///   - on a default unbounded `s3://` store (`use_constant_size_upload_parts == false`,
///     where `ObjectWriter::next_part_buffer` grows part sizes every 100 parts),
///     unknown-size rewrite also fails closed with `usize::MAX`;
///   - wrapping the cloud store via `index_store_with_upload_memory_cap`
///     enforces a hard runtime `ObjectWriter` buffer ceiling via
///     `BoundedCloudUploadWriter` without forcing `use_constant_size_upload_parts`
///     (preserving native growing multipart parts up to 2.5 TB and
///     `same_backend == true`);
///   - on `LocalWriter`, an expanding rewrite of a tiny compressed file reserves
///     the full `256 KiB + 2 MiB` buffer rather than `256 KiB + compressed_size`;
///   - end-to-end partial-delete `remap` on a default unbounded `s3://` store
///     automatically enforces runtime-capped growing upload parts, succeeding
///     under 128 MiB and failing closed under 4 MiB;
///   - fixed-width covering estimates include Lance V2 framing overhead so
///     outputs just below `initial_upload_size()` reserve multipart startup;
///   - `BoundedCloudUploadWriter` returns `Error::Backpressure` at runtime
///     before `ObjectWriter` can exceed its cap.
#[tokio::test]
async fn test_v22_lz4_dictionary_cloud_rewrite_upload_bound() -> Result<()> {
    use crate::scalar::lance_format::{
        index_file_copy_memory_bound_bytes_with_policy, opened_index_file_metadata,
        opened_index_file_uncompressed_bound_bytes,
    };
    use lance_encoding::decoder::PageEncoding;
    use lance_encoding::format::metadata::compressive_encoding::Compression;
    use lance_encoding::format::metadata::page_layout::Layout;
    use lance_io::storage::providers::BackendConfig;
    use lance_io::storage::providers::memory::MemoryStoreProvider;
    use lance_io::storage::{StorageParams, StorageProvider, StorageRegistry};

    #[derive(Debug)]
    struct CloudMemoryProvider;

    #[async_trait]
    impl StorageProvider for CloudMemoryProvider {
        async fn new_backend(
            &self,
            base_path: url::Url,
            params: &StorageParams,
        ) -> Result<BackendConfig> {
            let mut config = MemoryStoreProvider.new_backend(base_path, params).await?;
            config.scheme = "s3".to_string();
            config.is_local = false;
            config.is_remote = true;
            config.io_parallelism = 64;
            Ok(config)
        }
    }

    let registry = Arc::new(StorageRegistry::default());
    registry.insert("s3", Arc::new(CloudMemoryProvider));
    let (cloud_storage, _) = Storage::from_uri_and_params(
        registry,
        "s3://fts-v22-lz4-dict-test/",
        &StorageParams::default(),
    )
    .await?;
    assert!(
        !cloud_storage.use_constant_size_upload_parts,
        "default s3:// store starts with growing multipart parts"
    );
    let mem_storage = Arc::new(Storage::memory());
    let local_dir = TempDir::default();
    let local_dest = LanceIndexStore::with_format_version(
        Arc::new(Storage::local()),
        local_dir.obj_path(),
        Arc::new(LanceCache::no_cache()),
        lance_file::version::ConcreteFileVersion::V2_2,
    );

    let src_store = Arc::new(LanceIndexStore::with_format_version(
        cloud_storage.clone(),
        lance_io::storage::Path::from("src_v22"),
        Arc::new(LanceCache::no_cache()),
        lance_file::version::ConcreteFileVersion::V2_2,
    ));
    let cloud_dest_unbounded = Arc::new(LanceIndexStore::with_format_version(
        cloud_storage.clone(),
        lance_io::storage::Path::from("dest_v22_unbounded"),
        Arc::new(LanceCache::no_cache()),
        lance_file::version::ConcreteFileVersion::V2_2,
    ));
    // Independently compute the tier-0 growing-part multipart ceiling:
    // `initial_upload_size() * (effective_parallelism + 1)`.
    let initial_part = lance_io::object_writer::initial_upload_size();
    let effective_parallelism = lance_io::object_writer::resolved_upload_parallelism() as u64;
    let independent_cloud_ceiling =
        usize::try_from((initial_part as u64).saturating_mul(effective_parallelism + 1))
            .expect("independent cloud ceiling fits usize");

    let cloud_dest_bounded = index_store_with_upload_memory_cap(
        cloud_dest_unbounded.as_ref(),
        independent_cloud_ceiling,
    );
    // Runtime upload-cap wrapper must preserve `same_backend` (same `Arc<Storage>`)
    // so same-client S3 server-side copy still charges 0 streaming bytes.
    assert_eq!(
        index_file_copy_memory_bound_bytes_with_policy(
            src_store.as_ref(),
            cloud_dest_bounded.as_ref(),
            Some(60 << 20),
            2,
            true,
        ),
        0
    );

    let mem_dest = Arc::new(LanceIndexStore::with_format_version(
        mem_storage,
        lance_io::storage::Path::from("mem_dest_v22"),
        Arc::new(LanceCache::no_cache()),
        lance_file::version::ConcreteFileVersion::V2_2,
    ));

    // Build a V2.2 positional FTS index with variable-length documents (2..=11
    // tokens per doc so `num_tokens` cannot use `ConstantLayout`) and repeated
    // shared/tail tokens so `num_tokens` and `compressed_positions` both use
    // MiniBlockLayout with LZ4 `Compression::General` dictionaries.
    let num_docs = 12_000u32;
    let params = InvertedIndexParams::default()
        .with_position(true)
        .stem(false)
        .format_version(InvertedListFormatVersion::V2);
    let mut builder = InvertedIndexBuilder::new(params.clone());
    let rows: Vec<(u64, String)> = (0..num_docs)
        .map(|d| {
            // Variable-length docs (4..=11 tokens) with a ~3K-token Zipfian-like
            // tail so `docs.lance` `num_tokens` uses General(Flat(32)) dictionary
            // and `invert.lance` `compressed_positions` uses General(Variable)
            // dictionary (thousands of repeated position blobs across posting rows).
            let mut text = format!("alpha shared_{} mid_{} tail_{}", d % 17, d % 311, d % 2_503);
            let extra = (d % 8) as usize;
            for k in 0..extra {
                text.push_str(&format!(" pad_{}", (d as usize * 7 + k) % 1_009));
            }
            (u64::from(RowAddress::new_from_parts(0, d)), text)
        })
        .collect();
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
    let sizes: HashMap<String, u64> = src_store
        .list_files_with_sizes()
        .await?
        .into_iter()
        .map(|f| (f.path, f.size_bytes))
        .collect();
    let doc_path = doc_file_path(part_id);
    let posting_path = posting_file_path(part_id);
    let doc_size = *sizes.get(&doc_path).expect("docs.lance size");
    let posting_size = *sizes.get(&posting_path).expect("invert.lance size");

    let doc_reader = src_store.open_index_file(&doc_path).await?;
    let posting_reader = src_store.open_index_file(&posting_path).await?;

    // Directly verify the actual V2.2 page encodings produced in both files:
    // 1. `docs.lance` `num_tokens` (col 1) uses MiniBlockLayout + General
    //    compression (NOT ConstantLayout) and resolves to a finite bound.
    let doc_meta = opened_index_file_metadata(src_store.as_ref(), &doc_path)
        .and_then(|w| w.upgrade())
        .expect("opened docs.lance metadata");
    let num_tokens_pages = &doc_meta.column_infos[1].page_infos;
    assert!(
        num_tokens_pages.iter().any(|p| match &p.encoding {
            PageEncoding::Structural(layout) => match layout.layout.as_ref() {
                Some(Layout::MiniBlockLayout(mb)) =>
                    matches!(
                        mb.dictionary.as_ref().and_then(|e| e.compression.as_ref()),
                        Some(Compression::General(_))
                    ) || matches!(
                        mb.value_compression
                            .as_ref()
                            .and_then(|e| e.compression.as_ref()),
                        Some(Compression::General(_))
                    ),
                _ => false,
            },
            _ => false,
        }),
        "expected V2.2 docs.lance num_tokens to use MiniBlockLayout with Compression::General, got {:?}",
        num_tokens_pages
            .iter()
            .map(|p| &p.encoding)
            .collect::<Vec<_>>()
    );
    assert!(
        matches!(
            opened_index_file_uncompressed_bound_bytes(src_store.as_ref(), &doc_path),
            Some(Some(b)) if b > 0 && b < (16 << 20)
        ),
        "V2.2 docs.lance with General fixed-width pages must resolve to a finite uncompressed bound"
    );

    // 2. `invert.lance` `compressed_positions` uses MiniBlockLayout with
    //    unbounded General/Variable compression so its metadata bound is `None`.
    let posting_meta = opened_index_file_metadata(src_store.as_ref(), &posting_path)
        .and_then(|w| w.upgrade())
        .expect("opened invert.lance metadata");
    assert!(
        posting_meta
            .column_infos
            .iter()
            .flat_map(|c| c.page_infos.iter())
            .any(|p| match &p.encoding {
                PageEncoding::Structural(layout) => match layout.layout.as_ref() {
                    Some(Layout::MiniBlockLayout(mb)) => matches!(
                        mb.dictionary.as_ref().and_then(|e| e.compression.as_ref()),
                        Some(Compression::General(g))
                            if matches!(
                                g.values.as_deref().and_then(|v| v.compression.as_ref()),
                                Some(Compression::Variable(_))
                            )
                    ),
                    _ => false,
                },
                _ => false,
            }),
        "expected V2.2 invert.lance compressed_positions to use MiniBlockLayout General(Variable) dictionary, got {:?}",
        posting_meta
            .column_infos
            .iter()
            .map(|c| c.page_infos.iter().map(|p| &p.encoding).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        opened_index_file_uncompressed_bound_bytes(src_store.as_ref(), &posting_path),
        Some(None),
        "V2.2 invert.lance with General(Variable) dictionary must report unbounded metadata (None)"
    );

    // `docs.lance` must produce a finite uncompressed bound even on `memory://`.
    let mem_doc_bound = index_file_rewrite_upload_bound_bytes(
        src_store.as_ref(),
        &doc_path,
        Some(doc_reader.as_ref()),
        mem_dest.as_ref(),
        Some(doc_size),
        false,
    );
    assert!(
        mem_doc_bound < (16 << 20),
        "V2.2 docs.lance with General fixed-width pages must have exact finite bound on memory://, got {mem_doc_bound}"
    );

    // Same-version (`format_may_expand = false`) unbounded `invert.lance`
    // rewrite MUST fail closed (`usize::MAX`) on BOTH `memory://` AND an
    // unbounded `s3://` store whose multipart parts grow every 100 parts.
    assert_eq!(
        index_file_rewrite_upload_bound_bytes(
            src_store.as_ref(),
            &posting_path,
            Some(posting_reader.as_ref()),
            mem_dest.as_ref(),
            Some(posting_size),
            false,
        ),
        usize::MAX,
        "same-version unbounded invert.lance rewrite on memory:// must fail closed"
    );
    assert_eq!(
        index_file_rewrite_upload_bound_bytes(
            src_store.as_ref(),
            &posting_path,
            Some(posting_reader.as_ref()),
            cloud_dest_unbounded.as_ref(),
            Some(posting_size),
            false,
        ),
        usize::MAX,
        "unbounded cloud store with growing multipart parts must fail closed"
    );

    assert_eq!(
        index_file_rewrite_upload_bound_bytes(
            src_store.as_ref(),
            &posting_path,
            Some(posting_reader.as_ref()),
            cloud_dest_bounded.as_ref(),
            Some(posting_size),
            false,
        ),
        independent_cloud_ceiling,
        "capped cloud store must report its exact enforced upload ceiling"
    );
    assert_eq!(
        index_file_rewrite_upload_bound_bytes(
            src_store.as_ref(),
            &posting_path,
            Some(posting_reader.as_ref()),
            cloud_dest_bounded.as_ref(),
            Some(posting_size),
            true,
        ),
        independent_cloud_ceiling
    );

    // Local expanding / unbounded rewrites of a tiny compressed file MUST
    // reserve the full `LocalWriter` ceiling (`256 KiB + 2 MiB`), never
    // `256 KiB + compressed_size`.
    let full_local_bound = (256 << 10) + (2 << 20);
    assert_eq!(
        index_file_rewrite_upload_bound_bytes(
            src_store.as_ref(),
            &posting_path,
            Some(posting_reader.as_ref()),
            &local_dest,
            Some(1024),
            false,
        ),
        full_local_bound,
        "local unbounded rewrite must reserve full 256 KiB + 2 MiB LocalWriter ceiling"
    );
    assert_eq!(
        index_file_rewrite_upload_bound_bytes(
            src_store.as_ref(),
            &doc_path,
            Some(doc_reader.as_ref()),
            &local_dest,
            Some(1024),
            true,
        ),
        full_local_bound,
        "local format-expanding rewrite must reserve full 256 KiB + 2 MiB LocalWriter ceiling"
    );

    // Doc-rewrite helper with `doc_format_may_expand = true`:
    // fail-closed on `memory://` and unbounded cloud, exact ceiling on bounded
    // cloud and local.
    assert_eq!(
        remap::estimate_doc_write_upload_bound_for_rows(
            mem_dest.as_ref(),
            ROW_ID,
            0,
            num_docs as usize,
            None,
            16,
            &[],
            Some(doc_size),
            true,
        ),
        usize::MAX
    );
    assert_eq!(
        remap::estimate_doc_write_upload_bound_for_rows(
            cloud_dest_unbounded.as_ref(),
            ROW_ID,
            0,
            num_docs as usize,
            None,
            16,
            &[],
            Some(doc_size),
            true,
        ),
        usize::MAX
    );
    assert_eq!(
        remap::estimate_doc_write_upload_bound_for_rows(
            cloud_dest_bounded.as_ref(),
            ROW_ID,
            0,
            num_docs as usize,
            None,
            16,
            &[],
            Some(doc_size),
            true,
        ),
        independent_cloud_ceiling
    );
    assert_eq!(
        remap::estimate_doc_write_upload_bound_for_rows(
            &local_dest,
            ROW_ID,
            0,
            num_docs as usize,
            None,
            16,
            &[],
            Some(1024),
            true,
        ),
        full_local_bound
    );

    drop(doc_reader);
    drop(posting_reader);

    // End-to-end partial-delete remap targeting the DEFAULT unbounded `s3://`
    // store wraps writers with runtime upload caps sized from the known source
    // file sizes, succeeding under 128 MiB and 4 MiB for this ~367 KiB V2.2
    // partition while still failing closed when strict budget < working set +
    // upload cap (1 MiB).
    let mapping: HashMap<u64, Option<u64>> = (0..num_docs)
        .map(|d| {
            let old = u64::from(RowAddress::new_from_parts(0, d));
            if d % 10 == 0 {
                (old, None)
            } else {
                (old, Some(u64::from(RowAddress::new_from_parts(1, d))))
            }
        })
        .collect();
    let partial_map = lance_core::utils::row_addr_remap::RowAddrRemap::direct(mapping);

    let mut strict_ok_remapper = InvertedIndexBuilder::from_existing_index(
        params.clone().memory_limit_mb(128),
        Some(src_store.clone()),
        vec![part_id],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    strict_ok_remapper
        .remap(
            &partial_map,
            src_store.clone(),
            cloud_dest_unbounded.as_ref(),
        )
        .await
        .expect("V2.2 cloud FTS partial-delete remap must succeed under 128 MiB strict budget");
    assert!(
        !cloud_dest_unbounded
            .list_files_with_sizes()
            .await?
            .is_empty(),
        "successful cloud remap must emit partition files"
    );

    let (cloud_4m_storage, _) = Storage::from_uri_and_params(
        {
            let reg = Arc::new(StorageRegistry::default());
            reg.insert("s3", Arc::new(CloudMemoryProvider));
            reg
        },
        "s3://fts-v22-lz4-dict-4m/",
        &StorageParams::default(),
    )
    .await?;
    let cloud_dest_4m = Arc::new(LanceIndexStore::with_format_version(
        cloud_4m_storage,
        lance_io::storage::Path::from("dest_4m"),
        Arc::new(LanceCache::no_cache()),
        lance_file::version::ConcreteFileVersion::V2_2,
    ));
    let mut strict_4m_remapper = InvertedIndexBuilder::from_existing_index(
        params.clone().memory_limit_mb(4),
        Some(src_store.clone()),
        vec![part_id],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    strict_4m_remapper
        .remap(&partial_map, src_store.clone(), cloud_dest_4m.as_ref())
        .await
        .expect("small (~367 KiB) V2.2 cloud partition must succeed under 4 MiB strict budget");

    let (cloud_tight_storage, _) = Storage::from_uri_and_params(
        {
            let reg = Arc::new(StorageRegistry::default());
            reg.insert("s3", Arc::new(CloudMemoryProvider));
            reg
        },
        "s3://fts-v22-lz4-dict-tight/",
        &StorageParams::default(),
    )
    .await?;
    let cloud_dest_tight = Arc::new(LanceIndexStore::with_format_version(
        cloud_tight_storage,
        lance_io::storage::Path::from("dest_tight"),
        Arc::new(LanceCache::no_cache()),
        lance_file::version::ConcreteFileVersion::V2_2,
    ));
    let mut strict_tight_remapper = InvertedIndexBuilder::from_existing_index(
        params.memory_limit_mb(1),
        Some(src_store.clone()),
        vec![part_id],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    let err = strict_tight_remapper
        .remap(&partial_map, src_store.clone(), cloud_dest_tight.as_ref())
        .await
        .expect_err(
            "cloud remap must still fail closed when strict budget < working set + upload cap",
        );
    assert!(matches!(err, Error::Index { .. }), "got {err:?}");

    // Growing-part + runtime upload-cap checks (supporting >50 GiB expansion
    // up to 2.5 TB without S3's 10,000-part constant-part limit, and accounting
    // for Lance V2 framing overhead):
    // 1. Known large fixed-width covering `docs.lance` (e.g. > 10,000 * initial_part,
    //    computed dynamically so this passes for any LANCE_INITIAL_UPLOAD_SIZE
    //    including 5 MiB and 8 MiB) keeps growing parts and charges the full
    //    growing-part bound including physical framing overhead.
    let wide_rows = ((initial_part as u64) * 10_500 / 65_536 + 1) as usize;
    let wide_covering_schema =
        lance_core::datatypes::Schema::try_from(&Schema::new_with_metadata(
            vec![
                Field::new(ROW_ID, DataType::UInt64, false),
                Field::new(NUM_TOKEN_COL, DataType::UInt32, false),
                Field::new("wide_bin", DataType::FixedSizeBinary(65_536), false),
            ],
            HashMap::from([("covering_field_ids".to_string(), "1".to_string())]),
        ))?;
    let (wide_doc_store, wide_doc_bound) = remap::select_doc_write_store_and_upload_bound_for_rows(
        cloud_dest_unbounded.as_ref(),
        ROW_ID,
        0,
        wide_rows,
        Some(&wide_covering_schema),
        16,
        &[FieldId::from(1)],
        Some(1024),
        false,
    );
    let wide_payload = (wide_rows as u64) * (16 + 65_536);
    let expected_wide_output =
        wide_payload + lance_file_framing_overhead_bytes(wide_payload, wide_rows as u64, 3);
    let expected_growing_bound = index_file_write_upload_bound_bytes(
        cloud_dest_unbounded.as_ref(),
        Some(expected_wide_output),
    );
    assert_eq!(wide_doc_bound, expected_growing_bound);
    assert_eq!(
        index_file_write_unknown_size_upload_bound_bytes(wide_doc_store.as_ref()),
        wide_doc_bound,
        "selected cloud store enforces runtime cap equal to its reserved growing-part bound"
    );
    assert!(
        wide_doc_bound > independent_cloud_ceiling,
        "large growing-part upload bound ({wide_doc_bound}) must exceed tier-0 ceiling ({independent_cloud_ceiling})"
    );

    // 2. Unknown/expanding variable-width covering rewrite (e.g. 18,000 x 3 MiB
    //    compressed 27 GiB -> 54 GiB output) keeps native growing parts (never
    //    enforcing constant parts) and reserves the growing-part bound for its
    //    known minimum size with a runtime `BoundedCloudUploadWriter` cap; on
    //    `memory://` it still fails closed (`usize::MAX`).
    let var_bin_schema = lance_core::datatypes::Schema::try_from(&Schema::new_with_metadata(
        vec![
            Field::new(ROW_ID, DataType::UInt64, false),
            Field::new(NUM_TOKEN_COL, DataType::UInt32, false),
            Field::new("var_bin", DataType::Binary, false),
        ],
        HashMap::from([("covering_field_ids".to_string(), "1".to_string())]),
    ))?;
    let src_27gib = 27_000u64 << 20;
    let (var_cloud_store, var_cloud_bound) =
        remap::select_doc_write_store_and_upload_bound_for_rows(
            cloud_dest_unbounded.as_ref(),
            ROW_ID,
            0,
            18_000,
            Some(&var_bin_schema),
            16,
            &[FieldId::from(1)],
            Some(src_27gib),
            false,
        );
    let expected_27gib_bound = index_file_write_upload_bound_bytes(
        cloud_dest_unbounded.as_ref(),
        Some(src_27gib.max((initial_part as u64) * 100)),
    );
    assert_eq!(var_cloud_bound, expected_27gib_bound);
    assert_eq!(
        index_file_write_unknown_size_upload_bound_bytes(var_cloud_store.as_ref()),
        expected_27gib_bound
    );
    // 2b. Small/medium known source sizes on growing cloud stores must size
    //     their initial runtime-capped upload bound from the known source size
    //     (plus bounded framing headroom) rather than jumping to the 100-part
    //     (500 MiB) multipart ceiling, preserving concurrent partition admission
    //     under tight cgroup budgets (e.g. 2560 MiB / 512 MiB).
    let (_, small_tok_bound) =
        select_unknown_size_upload_store_and_bound(cloud_dest_unbounded.as_ref(), 112_924);
    assert!(
        small_tok_bound <= (512 << 10),
        "112 KiB unknown-size cloud rewrite should stay sub-MiB, got {small_tok_bound}"
    );
    let (_, small_inv_bound) =
        select_unknown_size_upload_store_and_bound(cloud_dest_unbounded.as_ref(), 3_982_132);
    assert!(
        small_inv_bound <= initial_part,
        "3.8 MiB unknown-size cloud rewrite should stay single-PUT (<= {initial_part}), got {small_inv_bound}"
    );
    let (_, med_inv_bound) =
        select_unknown_size_upload_store_and_bound(cloud_dest_unbounded.as_ref(), 7_025_459);
    assert!(
        med_inv_bound <= initial_part.saturating_mul(2),
        "6.7 MiB unknown-size cloud rewrite should stay at <= 2 * initial_part, got {med_inv_bound}"
    );
    let (_, zero_hint_bound) =
        select_unknown_size_upload_store_and_bound(cloud_dest_unbounded.as_ref(), 0);
    assert_eq!(
        zero_hint_bound,
        index_file_write_upload_bound_bytes(
            cloud_dest_unbounded.as_ref(),
            Some((initial_part as u64).saturating_mul(100)),
        )
    );
    let (_, var_mem_bound) = remap::select_doc_write_store_and_upload_bound_for_rows(
        mem_dest.as_ref(),
        ROW_ID,
        0,
        18_000,
        Some(&var_bin_schema),
        16,
        &[FieldId::from(1)],
        Some(src_27gib),
        false,
    );
    assert_eq!(var_mem_bound, usize::MAX);

    // 3. Physical Lance V2 framing overhead check: two fixed-width covering
    //    rows whose raw payload is `initial_part - 2` bytes MUST account for
    //    alignment/footer metadata and reserve full multipart startup
    //    (`>= 2 * initial_part`), never single-PUT `initial_part`.
    let near_boundary_width = ((initial_part / 2) - 12 - 1) as i32;
    let near_boundary_schema =
        lance_core::datatypes::Schema::try_from(&Schema::new_with_metadata(
            vec![
                Field::new(ROW_ID, DataType::UInt64, false),
                Field::new(NUM_TOKEN_COL, DataType::UInt32, false),
                Field::new(
                    "near_bin",
                    DataType::FixedSizeBinary(near_boundary_width),
                    false,
                ),
            ],
            HashMap::from([("covering_field_ids".to_string(), "1".to_string())]),
        ))?;
    let (_, near_boundary_bound) = remap::select_doc_write_store_and_upload_bound_for_rows(
        cloud_dest_unbounded.as_ref(),
        ROW_ID,
        0,
        2,
        Some(&near_boundary_schema),
        12,
        &[FieldId::from(1)],
        Some((initial_part as u64) - 2),
        false,
    );
    assert!(
        near_boundary_bound >= initial_part.saturating_mul(2),
        "near-boundary fixed-width docs.lance ({near_boundary_bound}) must reserve at least 2 * initial_part ({}) for multipart startup",
        initial_part.saturating_mul(2)
    );

    // 3b. R45 regression test: ordinary 400,000-row fixed-width `docs.lance`
    //     (12 bytes/row = 4.8 MB logical payload, no covering columns) must use
    //     page-based framing overhead rather than per-row inflation so its
    //     estimated upload bound stays single-PUT (<= initial_part when
    //     initial_part >= 5 MiB) and fits comfortably under a 32 MiB budget.
    let (_, ordinary_400k_bound) = remap::select_doc_write_store_and_upload_bound_for_rows(
        cloud_dest_unbounded.as_ref(),
        ROW_ID,
        0,
        400_000,
        None,
        12,
        &[],
        Some(4_800_000),
        false,
    );
    let expected_400k_max = index_file_write_upload_bound_bytes(
        cloud_dest_unbounded.as_ref(),
        Some(4_800_000 + (512 << 10)),
    );
    assert!(
        ordinary_400k_bound <= expected_400k_max,
        "400k-row fixed-width docs.lance upload bound ({ordinary_400k_bound}) must not over-inflate per row (expected <= {expected_400k_max})"
    );
    if initial_part >= (5 << 20) {
        assert!(
            ordinary_400k_bound <= initial_part,
            "400k-row 4.8 MB fixed-width docs.lance upload bound ({ordinary_400k_bound}) must stay single-PUT (<= initial_part = {initial_part})"
        );
    }

    // 4. Live runtime enforcement of `BoundedCloudUploadWriter`: writing bytes
    //    that would push `ObjectWriter` peak past `upload_memory_cap_bytes`
    //    MUST abort with `Error::Backpressure` before allocating past the cap.
    let tight_cap = 256 << 10; // 256 KiB cap
    let capped_store = index_store_with_upload_memory_cap(cloud_dest_unbounded.as_ref(), tight_cap);
    let cap_schema = Arc::new(Schema::new(vec![Field::new(
        "payload",
        DataType::Binary,
        false,
    )]));
    let mut cap_writer = capped_store
        .new_index_file("cap_enforcement_probe.lance", cap_schema.clone())
        .await?;
    // Deterministic incompressible 512 KiB blob (exceeds 256 KiB single-PUT cap).
    let mut rng_blob = vec![0u8; 512 << 10];
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    for chunk in rng_blob.as_chunks_mut::<8>().0 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        chunk.copy_from_slice(&state.to_le_bytes());
    }
    let big_batch = RecordBatch::try_new(
        cap_schema,
        vec![Arc::new(BinaryArray::from_vec(vec![rng_blob.as_slice()]))],
    )?;
    let write_res = match cap_writer.write_record_batch(big_batch).await {
        Ok(_) => cap_writer.finish().await.map(|_| ()),
        Err(err) => Err(err),
    };
    let cap_err = write_res.expect_err("BoundedCloudUploadWriter must reject writes past cap");
    assert!(
        matches!(cap_err, Error::Backpressure { .. }),
        "expected Error::Backpressure from BoundedCloudUploadWriter, got {cap_err:?}"
    );
    assert!(
        is_upload_cap_backpressure(&cap_err),
        "BoundedCloudUploadWriter error must be recognized by is_upload_cap_backpressure: {cap_err:?}"
    );

    // 5. Growing-cloud upload tier stepping must advance strictly across
    //    multipart startup / 100-part boundaries and return `None` when
    //    `max_cap` cannot reach the next tier (avoiding wasted retries).
    let tier0_cap = index_file_write_upload_bound_bytes(
        cloud_dest_unbounded.as_ref(),
        Some((initial_part as u64).saturating_mul(100)),
    );
    let tier1_cap = index_file_write_upload_bound_bytes(
        cloud_dest_unbounded.as_ref(),
        Some((initial_part as u64).saturating_mul(100).saturating_add(1)),
    );
    assert!(tier1_cap > tier0_cap);
    assert_eq!(
        next_growing_cloud_upload_cap(
            cloud_dest_unbounded.as_ref(),
            tier0_cap,
            tier1_cap.saturating_sub(1),
        ),
        None,
        "must not return a sub-tier cap that cannot reach the next multipart tier"
    );
    assert_eq!(
        next_growing_cloud_upload_cap(
            cloud_dest_unbounded.as_ref(),
            tier0_cap,
            tier1_cap.saturating_add(8 << 20),
        ),
        Some(tier1_cap),
        "must step cleanly from tier 0 to tier 1 when headroom permits"
    );
    if initial_part >= (4 << 20) {
        let sub_single_put = initial_part.saturating_sub(1 << 20);
        assert_eq!(
            next_growing_cloud_upload_cap(
                cloud_dest_unbounded.as_ref(),
                sub_single_put,
                initial_part.saturating_add(1 << 20),
            ),
            Some(initial_part),
            "sub-single-PUT cap must step up to initial_part before jumping to 2 * initial_part"
        );
    }

    // 6. R44 Finding 3 regression test: in exclusive mode on a growing-part
    //    cloud store, a large carried Binary covering value that fits within
    //    `budget - (fixed + doc_upload_bound)` must NOT be rejected by a naive
    //    `headroom / 2` split. Validate actual covering demand first, then
    //    allocate only leftover disjoint headroom to the upload cap.
    let cov_doc_path = "r44_large_covering_docs.lance";
    let cov_doc_schema = Arc::new(Schema::new_with_metadata(
        vec![
            Field::new(ROW_ID, DataType::UInt64, false),
            Field::new(NUM_TOKEN_COL, DataType::UInt32, false),
            Field::new("1", DataType::Binary, false),
        ],
        HashMap::from([
            ("covering_field_ids".to_string(), "1".to_string()),
            (
                crate::scalar::inverted::documents::TOTAL_TOKENS_KEY.to_string(),
                "1".to_string(),
            ),
        ]),
    ));
    let mut cov_writer = cloud_dest_unbounded
        .new_index_file(cov_doc_path, cov_doc_schema.clone())
        .await?;
    let payload_28mib = vec![0xABu8; 28 << 20];
    let cov_batch = RecordBatch::try_new(
        cov_doc_schema,
        vec![
            Arc::new(arrow_array::UInt64Array::from(vec![1u64])),
            Arc::new(arrow_array::UInt32Array::from(vec![1u32])),
            Arc::new(BinaryArray::from_vec(vec![payload_28mib.as_slice()])),
        ],
    )?;
    cov_writer.write_record_batch(cov_batch).await?;
    cov_writer.finish().await?;

    let cov_reader = cloud_dest_unbounded.open_index_file(cov_doc_path).await?;
    let mut docs_single = DocSet::default();
    docs_single.append(1u64, 1u32);
    let writer_retained = 8 << 20;
    let fixed_bytes = docs_single.deep_size_of().saturating_add(writer_retained);
    // Budget leaves `33 MiB` above `fixed + tier0_cap`: `28 MiB` fits cleanly,
    // whereas a fixed `headroom / 2` split would leave only `16.5 MiB` and fail.
    let tight_budget = fixed_bytes
        .saturating_add(tier0_cap)
        .saturating_add(33 << 20);
    let covered = [FieldId::from(1)];
    let probe = remap::RemappedColumns::new_for_test(
        cov_reader,
        cloud_dest_unbounded.as_ref(),
        cov_doc_path,
        &covered,
        &[],
        Some(1 << 20),
    );
    let (planned_upload_cap, planned_covering_budget) =
        remap::plan_strict_doc_upload_and_covering_budget(
            cloud_dest_unbounded.as_ref(),
            &docs_single,
            ROW_ID,
            tight_budget,
            fixed_bytes,
            fixed_bytes,
            tier0_cap,
            true,
            true,
            Some(probe),
        )
        .await?;
    let covering_budget = planned_covering_budget.expect("strict covering budget must be set");
    assert!(
        covering_budget >= (28 << 20),
        "covering budget ({covering_budget}) must preserve actual 28 MiB covering read demand"
    );
    assert!(
        planned_upload_cap >= tier0_cap,
        "upload cap ({planned_upload_cap}) must be at least doc_upload_bound ({tier0_cap})"
    );
    assert!(
        fixed_bytes
            .saturating_add(planned_upload_cap)
            .saturating_add(covering_budget)
            <= tight_budget,
        "fixed + upload_cap + covering_budget must remain strictly disjoint within tight_budget"
    );

    Ok(())
}

/// R46 end-to-end regression test: 420,000 ordinary V2.2 documents with
/// identical token counts, contiguous row addresses, no covering columns, and a
/// zero-delete address remap under a strict 16 MiB budget on a non-local
/// `ObjectWriter` store (`Storage::memory()`).
///
/// Conservative physical Lance V2 framing adds ~278 KiB to the 5,040,000-byte
/// logical payload, pushing the up-front estimate above the 5 MiB single-PUT
/// threshold (`>= 10 MiB` upload reservation), whereas V2.2 constant encoding
/// keeps the actual physical `docs.lance` well below 5 MiB. Exclusive admission
/// must attempt the rewrite using the remaining upload headroom while retaining
/// hard `BoundedCloudUploadWriter` runtime enforcement.
#[tokio::test]
async fn test_remap_v22_420k_docs_exclusive_runtime_upload_cap_strict_16mib() -> Result<()> {
    use lance_file::version::ConcreteFileVersion;
    use lance_io::storage::providers::BackendConfig;
    use lance_io::storage::providers::memory::MemoryStoreProvider;
    use lance_io::storage::{StorageParams, StorageProvider, StorageRegistry};

    #[derive(Debug)]
    struct CloudMemoryProvider;

    #[async_trait]
    impl StorageProvider for CloudMemoryProvider {
        async fn new_backend(
            &self,
            base_path: url::Url,
            params: &StorageParams,
        ) -> Result<BackendConfig> {
            let mut config = MemoryStoreProvider.new_backend(base_path, params).await?;
            config.scheme = "s3".to_string();
            config.is_local = false;
            config.is_remote = true;
            config.io_parallelism = 64;
            Ok(config)
        }
    }

    let mem_obj = Arc::new(Storage::memory());
    let src_store = Arc::new(LanceIndexStore::with_format_version(
        mem_obj.clone(),
        lance_io::storage::Path::from("r46_420k_src"),
        Arc::new(LanceCache::no_cache()),
        ConcreteFileVersion::V2_2,
    ));
    let dest_store = Arc::new(LanceIndexStore::with_format_version(
        mem_obj.clone(),
        lance_io::storage::Path::from("r46_420k_dest"),
        Arc::new(LanceCache::no_cache()),
        ConcreteFileVersion::V2_2,
    ));

    let num_docs = 420_000u32;
    let initial_part = lance_io::object_writer::initial_upload_size();
    let (_, est_420k_bound) = remap::select_doc_write_store_and_upload_bound_for_rows(
        dest_store.as_ref(),
        ROW_ID,
        0,
        num_docs as usize,
        None,
        12,
        &[],
        Some((num_docs as u64) * 12),
        false,
    );
    if initial_part == (5 << 20) {
        assert!(
            est_420k_bound >= initial_part.saturating_mul(2),
            "420k-row framed estimate ({est_420k_bound}) must cross into multipart reservation (>= 10 MiB) to exercise exclusive runtime-capped admission"
        );
    }

    // Write a valid V2.2 partition with 420,000 contiguous documents, identical
    // token count (`1`), no covering columns, and a tiny posting/token set.
    let mut partition = InnerBuilder::new_with_format_version(
        0,
        false,
        TokenSetFormat::Fst,
        InvertedListFormatVersion::V2,
    );
    partition.tokens.get_or_add("anchor");
    let mut posting_builder = PostingListBuilder::new(false);
    posting_builder.add(0, PositionRecorder::Count(1));
    partition.posting_lists.push(posting_builder);
    let mut mapping = HashMap::with_capacity(num_docs as usize);
    for d in 0..num_docs {
        let old_addr = u64::from(RowAddress::new_from_parts(0, d));
        let new_addr = u64::from(RowAddress::new_from_parts(2, d));
        partition.docs.append(old_addr, 1);
        mapping.insert(old_addr, Some(new_addr));
    }
    partition.write(src_store.as_ref()).await?;
    let metadata_writer = InvertedIndexBuilder::from_existing_index(
        InvertedIndexParams::default()
            .with_position(false)
            .stem(false)
            .format_version(InvertedListFormatVersion::V2),
        Some(src_store.clone()),
        vec![0],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    metadata_writer
        .write_metadata(src_store.as_ref(), &[0])
        .await?;

    let src_files = src_store.list_files_with_sizes().await?;
    let src_doc_bytes = src_files
        .iter()
        .find(|f| f.path == doc_file_path(0))
        .map(|f| f.size_bytes)
        .expect("part_0_docs.lance must exist");
    assert!(
        src_doc_bytes < (initial_part as u64),
        "V2.2 constant-encoded 420k docs.lance ({src_doc_bytes} bytes) must fit below initial_part ({initial_part})"
    );

    let remap_map = lance_core::utils::row_addr_remap::RowAddrRemap::direct(mapping);
    let mut remapper = InvertedIndexBuilder::from_existing_index(
        InvertedIndexParams::default()
            .with_position(false)
            .stem(false)
            .memory_limit_mb(16)
            .format_version(InvertedListFormatVersion::V2),
        Some(src_store.clone()),
        vec![0],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    remapper
        .remap_with(
            (&remap_map).into(),
            src_store.clone(),
            dest_store.as_ref(),
            &[],
        )
        .await?;

    let remapped = InvertedIndex::load(dest_store.clone(), None, &LanceCache::no_cache()).await?;
    let hits = run_fts_query(&remapped, &["anchor"], Operator::Or, false).await;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].0, u64::from(RowAddress::new_from_parts(2, 0)));

    // Also verify live runtime enforcement under the exact same 16 MiB budget
    // when documents do NOT compress below `initial_part` (440k random
    // incompressible `row_id` and `num_tokens` -> physical output ~5.28 MB > 5 MiB):
    // exclusive admission permits the attempt with >= 5 MiB headroom, and
    // `BoundedCloudUploadWriter` must live-abort with `is_upload_cap_backpressure`
    // before allocating multipart buffers past the cap or committing `docs.lance`.
    let incomp_num_docs = 440_000u32;
    let incomp_src = Arc::new(LanceIndexStore::with_format_version(
        mem_obj.clone(),
        lance_io::storage::Path::from("r46_440k_incomp_src"),
        Arc::new(LanceCache::no_cache()),
        ConcreteFileVersion::V2_2,
    ));
    let incomp_dest = Arc::new(LanceIndexStore::with_format_version(
        mem_obj.clone(),
        lance_io::storage::Path::from("r46_440k_incomp_dest"),
        Arc::new(LanceCache::no_cache()),
        ConcreteFileVersion::V2_2,
    ));
    let mut incomp_part = InnerBuilder::new_with_format_version(
        0,
        false,
        TokenSetFormat::Fst,
        InvertedListFormatVersion::V2,
    );
    incomp_part.tokens.get_or_add("anchor");
    let mut incomp_pb = PostingListBuilder::new(false);
    incomp_pb.add(0, PositionRecorder::Count(1));
    incomp_part.posting_lists.push(incomp_pb);
    let mut incomp_mapping = HashMap::with_capacity(incomp_num_docs as usize);
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    for d in 0..incomp_num_docs {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        let old_addr = u64::from(RowAddress::new_from_parts(0, d));
        let new_addr = (rng | (1u64 << 63)) ^ u64::from(d);
        let rand_tokens = ((rng >> 32) as u32) | (1u32 << 31);
        incomp_part.docs.append(old_addr, rand_tokens);
        incomp_mapping.insert(old_addr, Some(new_addr));
    }
    incomp_part.write(incomp_src.as_ref()).await?;
    let incomp_meta_writer = InvertedIndexBuilder::from_existing_index(
        InvertedIndexParams::default()
            .with_position(false)
            .stem(false)
            .format_version(InvertedListFormatVersion::V2),
        Some(incomp_src.clone()),
        vec![0],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    incomp_meta_writer
        .write_metadata(incomp_src.as_ref(), &[0])
        .await?;
    let incomp_remap = lance_core::utils::row_addr_remap::RowAddrRemap::direct(incomp_mapping);
    let mut incomp_remapper = InvertedIndexBuilder::from_existing_index(
        InvertedIndexParams::default()
            .with_position(false)
            .stem(false)
            .memory_limit_mb(16)
            .format_version(InvertedListFormatVersion::V2),
        Some(incomp_src.clone()),
        vec![0],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    let incomp_err = incomp_remapper
        .remap_with(
            (&incomp_remap).into(),
            incomp_src,
            incomp_dest.as_ref(),
            &[],
        )
        .await
        .expect_err("incompressible 420k docs (> 5 MiB) must live-abort under strict 16 MiB cap");
    assert!(
        matches!(&incomp_err, Error::Index { message, .. }
            if message.starts_with("index file upload memory cap exceeded: ")),
        "expected a terminal remap error from the live upload cap, got {incomp_err:?}"
    );
    assert!(!incomp_err.is_backpressure());
    let incomp_dest_files = incomp_dest.list_files_with_sizes().await?;
    assert!(
        !incomp_dest_files.iter().any(|f| f.path == doc_file_path(0)),
        "live-aborted rewrite must not commit part_0_docs.lance"
    );

    // Under a budget too small for even a single-PUT upload floor (11 MiB),
    // admission must reject up front with `Error::Backpressure` and never
    // commit `part_0_docs.lance`.
    let tight_dest = Arc::new(LanceIndexStore::with_format_version(
        mem_obj,
        lance_io::storage::Path::from("r46_420k_tight_dest"),
        Arc::new(LanceCache::no_cache()),
        ConcreteFileVersion::V2_2,
    ));
    let mut tight_remapper = InvertedIndexBuilder::from_existing_index(
        InvertedIndexParams::default()
            .with_position(false)
            .stem(false)
            .memory_limit_mb(11)
            .format_version(InvertedListFormatVersion::V2),
        Some(src_store.clone()),
        vec![0],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    let tight_err = tight_remapper
        .remap_with(
            (&remap_map).into(),
            src_store,
            tight_dest.as_ref(),
            &[],
        )
        .await
        .expect_err("runtime upload cap must reject 420k docs when actual upload exceeds remaining headroom");
    assert!(
        matches!(tight_err, Error::Index { .. }),
        "expected Error::terminal index error from runtime enforcement, got {tight_err:?}"
    );
    let tight_files = tight_dest.list_files_with_sizes().await?;
    assert!(
        !tight_files.iter().any(|f| f.path == doc_file_path(0)),
        "rejected rewrite must not commit part_0_docs.lance"
    );

    // R47 regression test: small partition doing a cross-version (V2.0 -> V2.2)
    // partial-delete remap on a growing-part cloud store (`s3://`), where
    // unknown-size `tier0` upload estimates are 55 MiB per file, must succeed
    // end-to-end across both Stage 1 (postings) and Stage 2 (token load/rebuild
    // + doc write) under a strict 16 MiB budget when actual output stays < 5 MiB.
    let registry = Arc::new(StorageRegistry::default());
    registry.insert("s3", Arc::new(CloudMemoryProvider));
    let (cloud_storage, _) = Storage::from_uri_and_params(
        registry,
        "s3://r47-cross-version-small-remap/",
        &StorageParams::default(),
    )
    .await?;
    let cv_src = Arc::new(LanceIndexStore::with_format_version(
        cloud_storage.clone(),
        lance_io::storage::Path::from("src_v20"),
        Arc::new(LanceCache::no_cache()),
        ConcreteFileVersion::V2_0,
    ));
    let cv_dest = Arc::new(LanceIndexStore::with_format_version(
        cloud_storage,
        lance_io::storage::Path::from("dest_v22"),
        Arc::new(LanceCache::no_cache()),
        ConcreteFileVersion::V2_2,
    ));
    let mut cv_rows = Vec::with_capacity(200);
    let mut cv_mapping = HashMap::with_capacity(200);
    for d in 0..200u32 {
        let old_addr = u64::from(RowAddress::new_from_parts(0, d));
        cv_rows.push((old_addr, format!("alpha term_{d} shared")));
        if d < 50 {
            cv_mapping.insert(old_addr, None);
        } else {
            cv_mapping.insert(old_addr, Some(u64::from(RowAddress::new_from_parts(3, d))));
        }
    }
    let mut cv_builder = InvertedIndexBuilder::new(
        InvertedIndexParams::default()
            .with_position(true)
            .stem(false)
            .num_workers(1)
            .format_version(InvertedListFormatVersion::V2),
    );
    cv_builder
        .update(
            batch_stream(make_text_batch(&cv_rows)),
            cv_src.as_ref(),
            None,
        )
        .await?;
    let cv_remap = lance_core::utils::row_addr_remap::RowAddrRemap::direct(cv_mapping);
    let mut cv_remapper = InvertedIndexBuilder::from_existing_index(
        InvertedIndexParams::default()
            .with_position(true)
            .stem(false)
            .memory_limit_mb(16)
            .format_version(InvertedListFormatVersion::V2),
        Some(cv_src.clone()),
        vec![0],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    cv_remapper
        .remap_with((&cv_remap).into(), cv_src, cv_dest.as_ref(), &[])
        .await?;
    let cv_remapped = InvertedIndex::load(cv_dest, None, &LanceCache::no_cache()).await?;
    let cv_hits = run_fts_query(&cv_remapped, &["shared"], Operator::Or, false).await;
    assert_eq!(cv_hits.len(), 150);
    assert!(
        cv_hits
            .iter()
            .all(|(addr, _)| RowAddress::from(*addr).fragment_id() == 3)
    );

    Ok(())
}

/// R51 regression test 1: constant-part cloud stores (such as Cloudflare R2
/// with `use_constant_size_upload_parts = true`) cannot escalate past their
/// initial upload bound via `next_growing_cloud_upload_cap`. Rewriting a
/// compressed V2.2 covering page (32 x 192 KiB identical values stored in a
/// single ~192 KiB constant page, expanding to ~6 MiB across smaller pages)
/// must preserve the full constant-part bound and succeed end-to-end when
/// exclusive headroom suffices instead of trapping under a tightened ~304 KiB
/// cap.
#[tokio::test]
async fn test_constant_part_cloud_covering_expansion_remap_succeeds() -> Result<()> {
    use crate::scalar::lance_format::{
        index_file_write_unknown_size_upload_bound_bytes,
        index_file_write_uses_growing_cloud_parts, select_rewrite_upload_store_and_bound,
        select_unknown_size_upload_store_and_bound,
    };
    use lance_file::version::ConcreteFileVersion;
    use lance_io::storage::providers::BackendConfig;
    use lance_io::storage::providers::memory::MemoryStoreProvider;
    use lance_io::storage::{StorageParams, StorageProvider, StorageRegistry};

    #[derive(Debug)]
    struct ConstantWideBinaryCovering;

    #[async_trait]
    impl crate::scalar::lance_format::FtsDocumentColumns for ConstantWideBinaryCovering {
        fn schema(&self, documents: &Schema) -> Arc<Schema> {
            let mut fields = documents.fields.to_vec();
            fields.push(Arc::new(Field::new("payload", DataType::Binary, false)));
            let mut metadata = documents.metadata.clone();
            metadata.insert("covering_field_ids".into(), "1".into());
            Arc::new(Schema::new_with_metadata(fields, metadata))
        }

        async fn append(&self, documents: RecordBatch, schema: Arc<Schema>) -> Result<RecordBatch> {
            let n = documents.num_rows();
            let constant_val = vec![0xABu8; 192 * 1024];
            let mut builder = arrow_array::builder::BinaryBuilder::with_capacity(n, n * 192 * 1024);
            for _ in 0..n {
                builder.append_value(&constant_val);
            }
            let mut arrays = documents.columns().to_vec();
            arrays.push(Arc::new(builder.finish()));
            Ok(RecordBatch::try_new(schema, arrays)?)
        }
    }

    #[derive(Debug)]
    struct ConstantPartCloudMemoryProvider;

    #[async_trait]
    impl StorageProvider for ConstantPartCloudMemoryProvider {
        async fn new_backend(
            &self,
            base_path: url::Url,
            params: &StorageParams,
        ) -> Result<BackendConfig> {
            let mut config = MemoryStoreProvider.new_backend(base_path, params).await?;
            config.scheme = "s3".to_string();
            config.is_local = false;
            config.is_remote = true;
            config.io_parallelism = 64;
            config.use_constant_size_upload_parts = true;
            Ok(config)
        }
    }

    let registry = Arc::new(StorageRegistry::default());
    registry.insert("s3", Arc::new(ConstantPartCloudMemoryProvider));
    let (r2_storage, _) = Storage::from_uri_and_params(
        registry,
        "s3://r51-constant-part-cloud-test/",
        &StorageParams::default(),
    )
    .await?;
    assert!(r2_storage.is_cloud());
    assert!(r2_storage.use_constant_size_upload_parts);

    let src_store = Arc::new(
        LanceIndexStore::with_format_version(
            r2_storage.clone(),
            lance_io::storage::Path::from("r51_r2_const_covering_src"),
            Arc::new(LanceCache::no_cache()),
            ConcreteFileVersion::V2_2,
        )
        .with_fts_document_columns(Arc::new(ConstantWideBinaryCovering)),
    );
    let dest_store = Arc::new(LanceIndexStore::with_format_version(
        r2_storage,
        lance_io::storage::Path::from("r51_r2_const_covering_dest"),
        Arc::new(LanceCache::no_cache()),
        ConcreteFileVersion::V2_2,
    ));
    assert!(!index_file_write_uses_growing_cloud_parts(
        dest_store.as_ref()
    ));

    // Constant-part cloud store must preserve its full constant-part upload
    // bound rather than shrinking to ~304 KiB for a 192 KiB compressed input.
    let expected_const_bound =
        index_file_write_unknown_size_upload_bound_bytes(dest_store.as_ref());
    assert!(expected_const_bound >= (5 << 20));
    let (_, unknown_bound) =
        select_unknown_size_upload_store_and_bound(dest_store.as_ref(), 192 * 1024);
    assert_eq!(unknown_bound, expected_const_bound);

    let rows: Vec<(u64, String)> = (0..32u32)
        .map(|d| {
            (
                u64::from(RowAddress::new_from_parts(0, d)),
                format!("tok{d}"),
            )
        })
        .collect();
    let mut build = InvertedIndexBuilder::new(
        InvertedIndexParams::default()
            .with_position(false)
            .stem(false)
            .num_workers(1)
            .format_version(InvertedListFormatVersion::V2),
    );
    build
        .update(
            batch_stream(make_text_batch(&rows)),
            src_store.as_ref(),
            None,
        )
        .await?;

    // Open source doc file so metadata is populated, then confirm same-version
    // carried variable-width covering rewrite preserves the uncompressed
    // `framed_meta` multipart bound (>= 2 parts when expanded > 1 part, or at
    // least `initial_upload_size()` when a single part is >= 6.3 MiB) instead
    // of shrinking to the ~192 KiB compressed source size.
    let src_doc_reader = src_store.open_index_file(&doc_file_path(0)).await?;
    let src_doc_compressed = src_doc_reader.file_size_bytes().unwrap_or(0);
    assert!(src_doc_compressed < (1 << 20));
    let (_, doc_rewrite_bound) = select_rewrite_upload_store_and_bound(
        src_store.as_ref(),
        &doc_file_path(0),
        Some(src_doc_reader.as_ref()),
        dest_store.as_ref(),
        Some(src_doc_compressed),
        false,
    );
    let initial_part = lance_io::object_writer::initial_upload_size();
    let expanded_min_bytes = 32 * 192 * 1024;
    let min_expected_doc_bound = if expanded_min_bytes > initial_part {
        initial_part.saturating_mul(2)
    } else {
        expanded_min_bytes
    };
    assert!(
        doc_rewrite_bound >= min_expected_doc_bound,
        "constant-part cloud store must not tighten rewrite bound to compressed size ({src_doc_compressed}); expected >= {min_expected_doc_bound}, got {doc_rewrite_bound}"
    );
    drop(src_doc_reader);

    let mut mapping: HashMap<u64, Option<u64>> = rows
        .iter()
        .enumerate()
        .map(|(i, (addr, _))| {
            (
                *addr,
                Some(u64::from(RowAddress::new_from_parts(2, i as u32))),
            )
        })
        .collect();
    mapping.insert(rows[0].0, None);
    let partial_map = lance_core::utils::row_addr_remap::RowAddrRemap::direct(mapping);

    // Budget comfortably holds constant-part upload + expanded covering write.
    let budget_mb = (expected_const_bound / (1 << 20)) as u64 + 24;
    let mut remapper = InvertedIndexBuilder::from_existing_index(
        InvertedIndexParams::default()
            .with_position(false)
            .stem(false)
            .memory_limit_mb(budget_mb)
            .format_version(InvertedListFormatVersion::V2),
        Some(src_store.clone()),
        vec![0],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    remapper
        .remap_with(
            (&partial_map).into(),
            src_store,
            dest_store.as_ref(),
            &[FieldId::from(1)],
        )
        .await?;

    let post_doc_reader = dest_store.open_index_file(&doc_file_path(0)).await?;
    assert_eq!(post_doc_reader.num_rows(), 31);
    let post_batch = post_doc_reader
        .read_range(0..31, Some(&["payload"]))
        .await?;
    let payloads = post_batch
        .column(0)
        .as_any()
        .downcast_ref::<arrow_array::BinaryArray>()
        .expect("binary payload column");
    assert_eq!(payloads.len(), 31);
    assert!(
        (0..31).all(|i| payloads.value(i).len() == 192 * 1024 && payloads.value(i)[0] == 0xAB),
        "all 31 surviving covering payloads must remain intact after constant-part cloud rewrite"
    );

    Ok(())
}

/// R51 regression test 2: constrained cgroup local remaps (`serialize_token_and_doc_writes == false`
/// initially) must fall back to sequential Stage 2 admission (`max(token, doc)`) before rejecting
/// with `Error::Backpressure`, independently of runtime upload-cap support.
#[test]
fn test_constrained_cgroup_local_remap_serializes_stage2_before_backpressure() {
    use super::remap::{
        StreamRemapKnobInputs, plan_stream_remap_knobs,
        plan_stream_remap_knobs_with_stage2_fallback,
    };

    // Reproduce exact 512 MiB cgroup (~128 MiB budget) local-writer scenario:
    // 6M docs (~72 MiB resident), 100K posting rows, 512 KiB FST, 2.25 MiB local upload.
    // Parallel Stage 2 demand (~130.7 MiB) exceeds 128 MiB while sequential Stage 2
    // (~114.7 MiB, or < 127 MiB including local upload and scratch) fits cleanly.
    let budget = (128 << 20) - (64 << 10);
    let local_upload = (256 << 10) + (2 << 20);
    let doc_resident_bytes = 6_000_000 * 12; // 72 MiB
    let token_phase_with_upload = (20 << 20) + local_upload; // ~22.25 MiB
    let doc_phase_with_upload = (36 << 20) + local_upload; // ~38.25 MiB
    let scratch_overhead_bytes = 2 << 20;

    let base_inputs = StreamRemapKnobInputs {
        can_stream: true,
        exclusive_mode: true,
        max_concurrency: 1,
        posting_rows: 100_000,
        known_posting_file_bytes: Some(16 << 20),
        stored_bytes: 96 << 20,
        doc_load_peak_bytes: 72 << 20,
        doc_resident_bytes,
        removed_docs_bytes: 1 << 20,
        removed_tokens_bytes: 512 << 10,
        writer_retained_bytes: (8 << 20) + local_upload,
        post_stream_phase_bytes: token_phase_with_upload + doc_phase_with_upload,
        covering_bytes: 0,
        scratch_overhead_bytes,
        base_chunk_bytes: 16 << 20,
        base_posting_batch_bytes: 8 << 20,
        base_write_queue_size: 2,
        base_posting_batch_rows: 65_536,
        available_budget_bytes: budget,
        partition_pool_bytes: budget,
    };

    // Confirm parallel Stage 2 alone exceeds the 128 MiB budget (~132 MiB > 128 MiB).
    let parallel_only = plan_stream_remap_knobs(&base_inputs);
    assert!(
        parallel_only.needed_bytes > budget,
        "expected parallel Stage 2 ({}) to exceed 128 MiB budget ({budget})",
        parallel_only.needed_bytes
    );

    // Confirm Stage 2 serialization fallback admits the local remap under 128 MiB
    // and flips `serialized = true`.
    let (seq_plan, serialized) = plan_stream_remap_knobs_with_stage2_fallback(
        base_inputs,
        token_phase_with_upload,
        doc_phase_with_upload,
        false,
        budget,
    );
    assert!(serialized, "fallback must enable Stage 2 serialization");
    assert!(
        seq_plan.needed_bytes <= budget,
        "expected sequential Stage 2 ({}) to fit within 128 MiB budget ({budget})",
        seq_plan.needed_bytes
    );

    // When parallel Stage 2 already fits comfortably (e.g. 256 MiB budget),
    // fallback must preserve parallel Stage 2 (`serialized = false`) to keep
    // object-store PUT RTT overlap intact.
    let ample_budget = 256 << 20;
    let mut ample_inputs = base_inputs;
    ample_inputs.available_budget_bytes = ample_budget;
    ample_inputs.partition_pool_bytes = ample_budget;
    let (ample_plan, ample_serialized) = plan_stream_remap_knobs_with_stage2_fallback(
        ample_inputs,
        token_phase_with_upload,
        doc_phase_with_upload,
        false,
        ample_budget,
    );
    assert!(
        !ample_serialized,
        "parallel Stage 2 should stay enabled when budget has headroom"
    );
    assert!(ample_plan.needed_bytes <= ample_budget);
}

/// R52 regression test: growing-part cloud rewrites whose compressed V2.2
/// `ConstantLayout` posting file (~140 KiB) expands across multiple pages
/// (~1.86+ MiB single-PUT staging) under a tight 14 MiB explicit budget must
/// replan Stage 1 (shrinking `read_window_bytes` and `output_pipeline_bytes`)
/// to reclaim upload headroom and succeed instead of returning `Backpressure`.
#[tokio::test]
async fn test_growing_part_cloud_stage1_upload_escalation_replans_buffers_under_14mib() -> Result<()>
{
    use lance_file::version::ConcreteFileVersion;
    use lance_io::storage::providers::BackendConfig;
    use lance_io::storage::providers::memory::MemoryStoreProvider;
    use lance_io::storage::{StorageParams, StorageProvider, StorageRegistry};

    #[derive(Debug)]
    struct GrowingCloudMemoryProvider;

    #[async_trait]
    impl StorageProvider for GrowingCloudMemoryProvider {
        async fn new_backend(
            &self,
            base_path: url::Url,
            params: &StorageParams,
        ) -> Result<BackendConfig> {
            let mut config = MemoryStoreProvider.new_backend(base_path, params).await?;
            config.scheme = "s3".to_string();
            config.is_local = false;
            config.is_remote = true;
            config.io_parallelism = 64;
            config.use_constant_size_upload_parts = false;
            Ok(config)
        }
    }

    let registry = Arc::new(StorageRegistry::default());
    registry.insert("s3", Arc::new(GrowingCloudMemoryProvider));
    let (cloud_storage, _) = Storage::from_uri_and_params(
        registry,
        "s3://r52-stage1-upload-replan/",
        &StorageParams::default(),
    )
    .await?;
    assert!(cloud_storage.is_cloud());
    assert!(!cloud_storage.use_constant_size_upload_parts);

    let src_store = Arc::new(LanceIndexStore::with_format_version(
        cloud_storage.clone(),
        lance_io::storage::Path::from("r52_const_pos_src"),
        Arc::new(LanceCache::no_cache()),
        ConcreteFileVersion::V2_2,
    ));
    let dest_store = Arc::new(LanceIndexStore::with_format_version(
        cloud_storage.clone(),
        lance_io::storage::Path::from("r52_const_pos_dest"),
        Arc::new(LanceCache::no_cache()),
        ConcreteFileVersion::V2_2,
    ));

    // 20-term constant positional V2.2 fixture: every term starts with 512 docs
    // staggered over `t..t+512` sharing the exact same per-slot high-entropy
    // position lists (compressing to ~160 KiB via ConstantLayout). Deleting
    // docs `0..20` leaves 20 distinct per-term lengths (`492..511`) with
    // incompressible packed-delta position streams, genuinely expanding the
    // rewritten posting file to ~2.7 MiB (within the 5 MiB single-PUT tier)
    // even when streaming dictionary and per-value Zstd encoding are active.
    let mut inner = InnerBuilder::new_with_format_version_and_block_size(
        0,
        true,
        TokenSetFormat::Fst,
        InvertedListFormatVersion::V2,
        128,
    );
    let num_terms = 20u32;
    let docs_per_term = 512u32;
    let num_docs = docs_per_term + num_terms;
    for d in 0..num_docs {
        inner
            .docs
            .append(u64::from(RowAddress::new_from_parts(0, d)), 128);
    }
    let slot_positions: Vec<Vec<u32>> = (0..docs_per_term)
        .map(|slot| {
            let mut state = (u64::from(slot).wrapping_mul(128).wrapping_add(1))
                .wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut pos = 0u32;
            (0..128u32)
                .map(|_| {
                    state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                    let mut z = state;
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    z ^= z >> 31;
                    pos = pos.wrapping_add(1 + (z as u32 & 0x1_FFFF));
                    pos
                })
                .collect()
        })
        .collect();
    for t in 0..num_terms {
        inner.tokens.get_or_add(&format!("term{t:03}"));
        let mut pb = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
            true,
            InvertedListFormatVersion::V2.posting_tail_codec(),
            128,
        );
        for slot in 0..docs_per_term {
            pb.add(
                t + slot,
                PositionRecorder::Position(slot_positions[slot as usize].clone().into()),
            );
        }
        inner.posting_lists.push(pb);
    }
    inner.write(src_store.as_ref()).await?;

    let src_posting_size = src_store
        .list_files_with_sizes()
        .await?
        .into_iter()
        .find(|f| f.path == posting_file_path(0))
        .expect("source posting file")
        .size_bytes;
    assert!(
        src_posting_size < (1 << 20),
        "V2.2 fixture should compress via ConstantLayout below 1 MiB, got {src_posting_size}"
    );

    let mut mapping: HashMap<u64, Option<u64>> = (0..num_docs)
        .map(|d| {
            let old = u64::from(RowAddress::new_from_parts(0, d));
            let new = u64::from(RowAddress::new_from_parts(4, d));
            (old, Some(new))
        })
        .collect();
    for d in 0..num_terms {
        mapping.insert(u64::from(RowAddress::new_from_parts(0, d)), None);
    }
    let partial_map = lance_core::utils::row_addr_remap::RowAddrRemap::direct(mapping);

    let mut remapper = InvertedIndexBuilder::from_existing_index(
        InvertedIndexParams::default()
            .with_position(true)
            .stem(false)
            .memory_limit_mb(14)
            .format_version(InvertedListFormatVersion::V2),
        Some(src_store.clone()),
        vec![0],
        TokenSetFormat::Fst,
        None,
        RoaringBitmap::new(),
    );
    remapper
        .remap_with(
            (&partial_map).into(),
            src_store.clone(),
            dest_store.as_ref(),
            &[],
        )
        .await?;

    let dest_posting_size = dest_store
        .list_files_with_sizes()
        .await?
        .into_iter()
        .find(|f| f.path == posting_file_path(0))
        .expect("remapped posting file")
        .size_bytes;
    assert!(
        dest_posting_size > src_posting_size.saturating_mul(4),
        "remapped posting file ({dest_posting_size}) should expand past compressed ConstantLayout source ({src_posting_size})"
    );

    let remapped = InvertedIndex::load(dest_store, None, &LanceCache::no_cache()).await?;
    let hits = run_fts_query(&remapped, &["term000"], Operator::Or, false).await;
    assert_eq!(hits.len(), (docs_per_term - num_terms) as usize);
    assert!(
        hits.iter()
            .all(|(addr, _)| RowAddress::from(*addr).fragment_id() == 4)
    );

    // R53 regression subcase: `stream_filter_rewrite_to_with_budget` on the
    // same 20-term V2.2 ConstantLayout positional fixture with growing-part
    // cloud destination, 17 MiB strict budget, 2.125 MiB writer buffer, 2 MiB
    // posting batch / 4096 rows must also replan pipeline buffers when upload
    // cap escalates and succeed end-to-end.
    let filter_part = InvertedPartition::load(
        src_store,
        0,
        None,
        &LanceCache::no_cache(),
        TokenSetFormat::Fst,
    )
    .await?;
    let mut deleted_rows = lance_select::RowAddrTreeMap::new();
    for d in 0..num_terms {
        deleted_rows.insert(u64::from(RowAddress::new_from_parts(0, d)));
    }
    let mut to_keep = RoaringBitmap::new();
    to_keep.insert(0);
    let filter = OldIndexDataFilter::RowAddresses {
        to_keep,
        to_remove: RoaringBitmap::new(),
        deleted_rows,
    };
    let dest_filter = Arc::new(LanceIndexStore::with_format_version(
        cloud_storage,
        lance_io::storage::Path::from("r53_const_pos_dest_filter"),
        Arc::new(LanceCache::no_cache()),
        ConcreteFileVersion::V2_2,
    ));
    let dest_filter_bounded = dest_filter.with_write_buffer_size(512 << 10)?;
    let rewritten_files = filter_part
        .stream_filter_rewrite_to_with_budget(
            dest_filter_bounded.as_ref(),
            0,
            &posting_file_path(0),
            &token_file_path(0),
            &doc_file_path(0),
            InvertedListFormatVersion::V2,
            Some(&filter),
            2 << 20,
            4096,
            2 << 20,
            Some(17 << 20),
            Some(2_176 << 10),
            true,
        )
        .await?;
    assert!(rewritten_files.is_some());
    let filter_docs = dest_filter.open_index_file(&doc_file_path(0)).await?;
    assert_eq!(filter_docs.num_rows(), (num_docs - num_terms) as usize);
    let filter_posting_size = dest_filter
        .list_files_with_sizes()
        .await?
        .into_iter()
        .find(|f| f.path == posting_file_path(0))
        .expect("filtered posting file")
        .size_bytes;
    assert!(
        filter_posting_size > src_posting_size.saturating_mul(4),
        "filtered posting file ({filter_posting_size}) should expand past compressed ConstantLayout source ({src_posting_size})"
    );

    Ok(())
}

#[test]
fn test_remap_concurrency_and_admission_bounds_constrained_cgroups() {
    use super::remap::plan_remap_concurrency_and_admission;

    // Non-copyable (same-store) remaps always remain sequential.
    assert_eq!(
        plan_remap_concurrency_and_admission(false, false, None, 512 << 20, 0, 16, 32)
            .max_concurrency,
        1
    );
    assert_eq!(
        plan_remap_concurrency_and_admission(true, true, Some(512 << 20), 128 << 20, 0, 14, 32)
            .max_concurrency,
        4
    );
    assert_eq!(
        plan_remap_concurrency_and_admission(false, true, Some(512 << 20), 128 << 20, 0, 16, 32)
            .max_concurrency,
        1
    );

    // Constrained cgroup tiers scale bounded concurrency up to 4 (512M) / 2
    // (256M) when full quarter-limit budget is available, and degrade to 1
    // below 64 MiB (128M cgroup or 1 MiB fallback).
    assert_eq!(
        plan_remap_concurrency_and_admission(true, true, Some(256 << 20), 64 << 20, 0, 14, 32)
            .max_concurrency,
        2
    );
    assert_eq!(
        plan_remap_concurrency_and_admission(true, true, Some(128 << 20), 32 << 20, 0, 14, 32)
            .max_concurrency,
        1
    );
    assert_eq!(
        plan_remap_concurrency_and_admission(true, true, Some(512 << 20), 1 << 20, 0, 14, 32)
            .max_concurrency,
        1
    );

    // Regression: explicit override (`memory_limit_mb(512)` or
    // `LANCE_FTS_PARTITION_SIZE`) inside a 256 MiB cgroup must bound BOTH
    // `max_concurrency` AND the concurrent admission pool (`partition_pool_bytes`
    // / `budget_semaphore`) by `cgroup_limit / 4 - resident_open_bytes` (64 MiB),
    // never admitting two 144 MiB DocSets concurrently (288 MiB > 256 MiB cgroup).
    let override_plan =
        plan_remap_concurrency_and_admission(true, true, Some(256 << 20), 512 << 20, 0, 2, 2);
    assert_eq!(override_plan.max_concurrency, 2);
    assert!(override_plan.parallel_available_budget_bytes <= (64 << 20));
    assert!(override_plan.partition_pool_bytes <= (48 << 20));
    assert!(override_plan.total_permits <= 48);
    assert_eq!(
        override_plan.exclusive_available_budget_bytes,
        (512 << 20) - (64 << 10)
    );
    let doc_load_144mib = 144 << 20;
    assert!(
        doc_load_144mib > override_plan.partition_pool_bytes,
        "144 MiB partition must defer to exclusive retry instead of concurrent admission"
    );

    // Aggregate semaphore admission across concurrent partitions cannot exceed
    // the constrained pool: two 30 MiB partitions serialize while two 20 MiB
    // partitions (40 MiB <= 47 MiB pool <= 64 MiB cgroup share) fit concurrently.
    let sem = tokio::sync::Semaphore::new(override_plan.total_permits);
    let p1 = sem
        .try_acquire_many(30)
        .expect("first 30 MiB partition fits in constrained pool");
    assert!(
        sem.try_acquire_many(30).is_err(),
        "second 30 MiB partition must not admit concurrently past 64 MiB constrained share"
    );
    drop(p1);
    let q1 = sem
        .try_acquire_many(20)
        .expect("first 20 MiB partition fits");
    let q2 = sem
        .try_acquire_many(20)
        .expect("second 20 MiB partition fits within 47 MiB pool");
    drop((q1, q2));

    // Resident allocations deduct from the constrained cgroup share too:
    // 40 MiB resident inside a 256 MiB cgroup leaves 24 MiB (< 64 MiB) -> serializes.
    let resident_plan = plan_remap_concurrency_and_admission(
        true,
        true,
        Some(256 << 20),
        512 << 20,
        40 << 20,
        2,
        2,
    );
    assert_eq!(resident_plan.max_concurrency, 1);

    // Unconstrained cgroups preserve full partition/CPU concurrency and pool.
    let unconstrained =
        plan_remap_concurrency_and_admission(true, false, None, 1024 << 20, 0, 20, 32);
    assert_eq!(unconstrained.max_concurrency, 20);
    assert!(unconstrained.partition_pool_bytes > (900 << 20));
}
