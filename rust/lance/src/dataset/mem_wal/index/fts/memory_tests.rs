// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Memory-pool accounting and parity tests for [`FtsMemIndex`](super::FtsMemIndex).

use super::super::fts_memory::{MAX_ENGLISH_STEM_CACHE_BYTES, pre_admit_json_doc_scratch};
use super::memory_ops::drain_doc_tokens_with_memory;
use super::*;
use arrow_array::StringArray;
use arrow_schema::{DataType, Schema as ArrowSchema};
use lance_index::scalar::inverted::DocumentGranularity;

fn is_resources_exhausted(err: &Error) -> bool {
    matches!(
        err,
        Error::External { source }
            if source
                .downcast_ref::<datafusion::error::DataFusionError>()
                .is_some_and(|e| matches!(e, datafusion::error::DataFusionError::ResourcesExhausted(_)))
    ) || err.to_string().contains("Resources exhausted")
}

#[test]
fn test_tokenizer_scratch_simple_code_jieba_and_stem_cache() {
    use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};

    // 1. SimpleTokenizer + RemoveLong on 1 MiB single ASCII token:
    //    pre-admits 10x raw bytes BEFORE tokenization; tight pool rejects,
    //    ample pool succeeds and resets oversized tokenizer (>4 KiB).
    let simple_idx = FtsMemIndex::try_with_params(
        1,
        "text".to_string(),
        InvertedIndexParams::default()
            .base_tokenizer("simple".into())
            .max_token_length(Some(40)),
    )
    .unwrap();
    let big_token = "a".repeat(1024 * 1024);
    let batch = arrow_array::record_batch!(("text", Utf8, vec![Some(big_token.as_str())])).unwrap();
    let tight: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let tight_mem = FtsSearchMemory::for_pool(&tight).unwrap();
    let transient_res = tight_mem.reservation();
    let mut stem_charged = 0usize;
    let err = simple_idx
        .insert_batch_with_memory(
            &batch,
            0,
            Some(tight_mem.as_ref()),
            Some(&transient_res),
            &mut stem_charged,
        )
        .unwrap_err();
    assert!(is_resources_exhausted(&err), "expected OOM, got {err:?}");
    drop(transient_res);
    assert_eq!(tight.reserved(), 0);

    let ample: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(32 * 1024 * 1024));
    let ample_mem = FtsSearchMemory::for_pool(&ample).unwrap();
    let transient_res = ample_mem.reservation();
    simple_idx
        .insert_batch_with_memory(
            &batch,
            0,
            Some(ample_mem.as_ref()),
            Some(&transient_res),
            &mut stem_charged,
        )
        .unwrap();
    drop(transient_res);
    assert_eq!(ample.reserved(), 0);

    // 2. Code tokenizer with split_identifiers(true) on adversarial aAaA...
    let code_idx = FtsMemIndex::try_with_params(
        1,
        "text".to_string(),
        InvertedIndexParams::default()
            .base_tokenizer("code".into())
            .split_identifiers(true),
    )
    .unwrap();
    let camel = "aA".repeat(8192);
    let code_batch =
        arrow_array::record_batch!(("text", Utf8, vec![Some(camel.as_str())])).unwrap();
    let code_tight: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(512 * 1024));
    let code_tight_mem = FtsSearchMemory::for_pool(&code_tight).unwrap();
    let tres = code_tight_mem.reservation();
    let err = code_idx
        .insert_batch_with_memory(
            &code_batch,
            0,
            Some(code_tight_mem.as_ref()),
            Some(&tres),
            &mut stem_charged,
        )
        .unwrap_err();
    assert!(is_resources_exhausted(&err), "expected OOM, got {err:?}");
    drop(tres);
    assert_eq!(code_tight.reserved(), 0);

    let code_ample: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 * 1024 * 1024));
    let code_ample_mem = FtsSearchMemory::for_pool(&code_ample).unwrap();
    let tres = code_ample_mem.reservation();
    code_idx
        .insert_batch_with_memory(
            &code_batch,
            0,
            Some(code_ample_mem.as_ref()),
            Some(&tres),
            &mut stem_charged,
        )
        .unwrap();
    drop(tres);
    assert_eq!(code_ample.reserved(), 0);

    // 3. Jieba > MAX_INLINE_JIEBA_HAN_CHARS (2048) triggers scoped-thread
    //    HMM_CONTEXT isolation and charges exact 256 * max_c doubling.
    let jieba_params = InvertedIndexParams::default().base_tokenizer("jieba".into());
    let profile = TokenizerMemoryProfile::from_params(&jieba_params);
    let han_2500 = "中".repeat(2500);
    let (est, isolate) = profile.text_tokenizer_scratch_bytes(&han_2500).unwrap();
    assert!(
        isolate,
        "2500 Han chars must trigger scoped-thread isolation"
    );
    assert!(
        est >= 2500 * 256,
        "Jieba estimate must include 256*max_c: {est}"
    );

    let j_tight: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(256 * 1024));
    let j_tight_mem = FtsSearchMemory::for_pool(&j_tight).unwrap();
    let tres = j_tight_mem.reservation();
    let err = reserve_bytes(Some(&tres), est).unwrap_err();
    assert!(
        is_resources_exhausted(&err),
        "expected Jieba OOM, got {err:?}"
    );
    drop(tres);
    assert_eq!(j_tight.reserved(), 0);

    let j_ample: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(32 * 1024 * 1024));
    let j_ample_mem = FtsSearchMemory::for_pool(&j_ample).unwrap();
    let tres = j_ample_mem.reservation();
    reserve_bytes(Some(&tres), est).unwrap();
    let mut simple_tok = InvertedIndexParams::default().build().unwrap();
    let mut term_builders: FxHashMap<Arc<str>, BatchTermBuilder> = FxHashMap::default();
    let mut charged_map_bytes = 0usize;
    let mut tbudget = LocalMemoryBudget::new(&tres);
    let num_tokens = drain_doc_tokens_with_memory(
        "alpha beta",
        0,
        &mut simple_tok,
        true,
        &mut term_builders,
        &mut charged_map_bytes,
        &mut tbudget,
    )
    .unwrap();
    drop(tbudget);
    assert_eq!(num_tokens, 2);
    assert!(term_builders.contains_key("alpha"));
    assert!(term_builders.contains_key("beta"));
    drop(tres);
    assert_eq!(j_ample.reserved(), 0);

    // 4. English StemCache monotonic charge capped at MAX_ENGLISH_STEM_CACHE_BYTES.
    let stem_idx = FtsMemIndex::try_with_params(
        1,
        "text".to_string(),
        InvertedIndexParams::default()
            .stem(true)
            .language("English")
            .unwrap(),
    )
    .unwrap();
    let stem_batch = arrow_array::record_batch!((
        "text",
        Utf8,
        vec![Some("running jumping swimming flying walking talking")]
    ))
    .unwrap();
    let s_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 * 1024 * 1024));
    let s_mem = FtsSearchMemory::for_pool(&s_pool).unwrap();
    let tres = s_mem.reservation();
    let mut stem_charged = 0usize;
    stem_idx
        .insert_batch_with_memory(
            &stem_batch,
            0,
            Some(s_mem.as_ref()),
            Some(&tres),
            &mut stem_charged,
        )
        .unwrap();
    assert!(stem_charged > 0 && stem_charged <= MAX_ENGLISH_STEM_CACHE_BYTES);
    drop(tres);
    assert_eq!(s_pool.reserved(), 0);
}

#[test]
fn test_json_and_jsonb_stage_calibrated_accounting() {
    use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};

    let json_params = InvertedIndexParams::default().lance_tokenizer("json".into());
    let json_idx =
        FtsMemIndex::try_with_params(1, "text".to_string(), json_params.clone()).unwrap();
    let profile = TokenizerMemoryProfile::from_params(&json_params);
    let mut stem_charged = 0usize;

    // 1. Escaped string JSON document.
    let escaped_json = format!(r#"{{"body":"{}"}}"#, r#"a\"b\u0041"#.repeat(4096));
    let escaped_batch =
        arrow_array::record_batch!(("text", Utf8, vec![Some(escaped_json.as_str())])).unwrap();
    let tight: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024));
    let tight_mem = FtsSearchMemory::for_pool(&tight).unwrap();
    let tres = tight_mem.reservation();
    let err = json_idx
        .insert_batch_with_memory(
            &escaped_batch,
            0,
            Some(tight_mem.as_ref()),
            Some(&tres),
            &mut stem_charged,
        )
        .unwrap_err();
    assert!(
        is_resources_exhausted(&err),
        "expected escaped JSON OOM, got {err:?}"
    );
    drop(tres);
    assert_eq!(tight.reserved(), 0);

    // 2. 64-deep nested JSON with 8 KiB key and `{}` leaf: recursive path stack peak.
    let deep_key = "k".repeat(8192);
    let mut deep_json = String::new();
    for _ in 0..64 {
        deep_json.push('{');
        deep_json.push('"');
        deep_json.push_str(&deep_key);
        deep_json.push_str(r#"":"#);
    }
    deep_json.push_str("{}");
    for _ in 0..64 {
        deep_json.push('}');
    }
    let deep_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(256 * 1024));
    let deep_mem = FtsSearchMemory::for_pool(&deep_pool).unwrap();
    let deep_res = deep_mem.reservation();
    let err = pre_admit_json_doc_scratch(&deep_json, &profile, &deep_res).unwrap_err();
    assert!(
        is_resources_exhausted(&err),
        "expected 64-deep JSON stack OOM, got {err:?}"
    );
    drop(deep_res);
    assert_eq!(deep_pool.reserved(), 0);

    // 3. Wide JSON object (32 KiB key x 32 numeric leaves): 2x format! doubling.
    let wide_key = "w".repeat(32 * 1024);
    let mut wide_json = format!(r#"{{"{wide_key}":["#);
    for i in 0..32 {
        if i > 0 {
            wide_json.push(',');
        }
        wide_json.push_str(&i.to_string());
    }
    wide_json.push_str("]}");
    let wide_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(512 * 1024));
    let wide_mem = FtsSearchMemory::for_pool(&wide_pool).unwrap();
    let wide_res = wide_mem.reservation();
    let err = pre_admit_json_doc_scratch(&wide_json, &profile, &wide_res).unwrap_err();
    assert!(
        is_resources_exhausted(&err),
        "expected wide numeric leaf 2x format! OOM, got {err:?}"
    );
    drop(wide_res);
    assert_eq!(wide_pool.reserved(), 0);

    // 4. Truncated malformed JSON array: tight pool => OOM-first, ample pool => ZeroTokens!
    let mut bad_json = String::from("[");
    for i in 0..4000 {
        if i > 0 {
            bad_json.push(',');
        }
        bad_json.push_str(r#""tokenpayload1234567890""#);
    }
    // Intentionally truncated without closing `]`.
    let bad_batch =
        arrow_array::record_batch!(("text", Utf8, vec![Some(bad_json.as_str())])).unwrap();
    let bad_tight: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(32 * 1024));
    let bad_tight_mem = FtsSearchMemory::for_pool(&bad_tight).unwrap();
    let tres = bad_tight_mem.reservation();
    let err = json_idx
        .insert_batch_with_memory(
            &bad_batch,
            0,
            Some(bad_tight_mem.as_ref()),
            Some(&tres),
            &mut stem_charged,
        )
        .unwrap_err();
    assert!(
        is_resources_exhausted(&err),
        "truncated JSON must fail OOM-first under tight pool: {err:?}"
    );
    drop(tres);
    assert_eq!(bad_tight.reserved(), 0);

    let bad_ample: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(32 * 1024 * 1024));
    let bad_ample_mem = FtsSearchMemory::for_pool(&bad_ample).unwrap();
    let tres = bad_ample_mem.reservation();
    json_idx
        .insert_batch_with_memory(
            &bad_batch,
            0,
            Some(bad_ample_mem.as_ref()),
            Some(&tres),
            &mut stem_charged,
        )
        .unwrap();
    assert_eq!(
        json_idx.doc_count(),
        0,
        "malformed JSON must yield zero tokens under ample pool"
    );
    drop(tres);
    assert_eq!(bad_ample.reserved(), 0);

    // 5. JSON query flatten_triplet scratch pre-admission.
    let big_query = format!("path,str,{}", "q".repeat(128 * 1024));
    let q_tight: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024));
    let q_tight_mem = FtsSearchMemory::for_pool(&q_tight).unwrap();
    let q_res = q_tight_mem.reservation();
    let err = pre_admit_json_query_scratch(&big_query, &profile, &q_res).unwrap_err();
    assert!(
        is_resources_exhausted(&err),
        "expected JSON query OOM, got {err:?}"
    );
    drop(q_res);
    assert_eq!(q_tight.reserved(), 0);

    // 6. JSONB control-char 16x pre-admission + zero-copy move.
    let ctrl_str = "\u{0001}".repeat(8192);
    let jsonb_bytes = lance_arrow::json::encode_json(&format!(r#""{ctrl_str}""#)).unwrap();
    let json_arrow_field = lance_arrow::json::json_field("doc", true);
    let arrow_schema = Arc::new(ArrowSchema::new(vec![json_arrow_field]));
    let lance_schema = lance_core::datatypes::Schema::try_from(arrow_schema.as_ref()).unwrap();
    let resolved = crate::index::scalar::inverted::resolve_fts_field(
        &lance_schema,
        "doc",
        DocumentGranularity::Row,
    )
    .unwrap();
    let jsonb_batch = RecordBatch::try_new(
        arrow_schema,
        vec![Arc::new(arrow_array::LargeBinaryArray::from(vec![Some(
            jsonb_bytes.as_slice(),
        )]))],
    )
    .unwrap();
    let jb_tight: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(32 * 1024));
    let jb_tight_mem = FtsSearchMemory::for_pool(&jb_tight).unwrap();
    let err = resolved
        .documents_from_batch_with_memory(&jsonb_batch, Some(jb_tight_mem.as_ref()))
        .unwrap_err();
    assert!(
        is_resources_exhausted(&err),
        "expected JSONB 16x OOM, got {err:?}"
    );
    assert_eq!(jb_tight.reserved(), 0);

    let jb_ample: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 * 1024 * 1024));
    let jb_ample_mem = FtsSearchMemory::for_pool(&jb_ample).unwrap();
    let (docs, eres) = resolved
        .documents_from_batch_with_memory(&jsonb_batch, Some(jb_ample_mem.as_ref()))
        .unwrap();
    assert_eq!(docs.rows.len(), 1);
    drop(docs);
    drop(eres);
    assert_eq!(jb_ample.reserved(), 0);
}

#[test]
fn test_live_search_paths_memory_pool_and_batch_meta_parity() {
    use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};

    // Checked arithmetic overflow returns ResourcesExhausted (never wraps/panics).
    assert!(is_resources_exhausted(
        &checked_add_bytes(usize::MAX, 1, "overflow test").unwrap_err()
    ));
    assert!(is_resources_exhausted(
        &checked_mul_bytes(usize::MAX, 2, "overflow test").unwrap_err()
    ));

    // Build multi-partition + tail index with 2,000 docs.
    let schema = Arc::new(ArrowSchema::new(vec![
        arrow_schema::Field::new("id", DataType::Int32, false),
        arrow_schema::Field::new("description", DataType::Utf8, false),
    ]));
    let index = FtsMemIndex::try_with_params(
        1,
        "description".to_string(),
        lance_index::scalar::InvertedIndexParams::default().with_position(true),
    )
    .unwrap()
    .with_freeze_threshold_rows(500);
    for chunk in 0..4 {
        let ids: Vec<i32> = (0..500).map(|i| chunk * 500 + i).collect();
        let texts: Vec<String> = (0..500)
            .map(|i| format!("alpha beta gamma delta term{} common", i % 50))
            .collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(arrow_array::Int32Array::from(ids)),
                Arc::new(StringArray::from(texts)),
            ],
        )
        .unwrap();
        index.insert(&batch, (chunk * 500) as u64).unwrap();
    }
    // Leave an unfrozen tail too.
    let tail_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(arrow_array::Int32Array::from(vec![2000, 2001])),
            Arc::new(StringArray::from(vec![
                "alpha beta gamma taildoc",
                "alpha delta taildoc",
            ])),
        ],
    )
    .unwrap();
    index.insert(&tail_batch, 2000).unwrap();

    let queries = vec![
        // Unbounded OR -> Partition::scan_match OR
        (
            FtsQueryExpr::match_query("alpha beta"),
            SearchOptions::new(),
            "alpha beta",
        ),
        // AND -> Partition::scan_match AND
        (
            FtsQueryExpr::match_query_with_operator("alpha beta", Operator::And),
            SearchOptions::new(),
            "alpha beta",
        ),
        // Bounded OR -> WAND / MaxScore TopK (limit 500 so cursor + top-k
        // heap peak strictly exceeds `"alpha beta gamma delta"` tokenization).
        (
            FtsQueryExpr::match_query("alpha beta gamma delta"),
            SearchOptions::new().with_limit(500),
            "alpha beta gamma delta",
        ),
        // Phrase
        (
            FtsQueryExpr::phrase("alpha beta"),
            SearchOptions::new(),
            "alpha beta",
        ),
        // Fuzzy
        (
            FtsQueryExpr::fuzzy_with_options("alpho", Some(1), 0, 50),
            SearchOptions::new(),
            "alpho",
        ),
        // Compound Boolean + Boost + MultiMatch
        (
            FtsQueryExpr::boolean()
                .must(FtsQueryExpr::match_query("alpha"))
                .should(FtsQueryExpr::match_query("gamma"))
                .must_not(FtsQueryExpr::match_query("term0"))
                .build(),
            SearchOptions::new(),
            "alpha",
        ),
        (
            FtsQueryExpr::boosting_with_negative(
                FtsQueryExpr::match_query("alpha"),
                FtsQueryExpr::match_query("delta"),
                0.5,
            ),
            SearchOptions::new(),
            "alpha",
        ),
        (
            FtsQueryExpr::MultiMatch {
                children: vec![
                    FtsQueryExpr::match_query("alpha"),
                    FtsQueryExpr::match_query("gamma"),
                ],
            },
            SearchOptions::new(),
            "alpha",
        ),
    ];

    #[derive(Debug)]
    struct PeakTrackingPool {
        inner: GreedyMemoryPool,
        peak: std::sync::atomic::AtomicUsize,
    }
    impl std::fmt::Display for PeakTrackingPool {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "PeakTrackingPool({})", self.inner)
        }
    }
    impl MemoryPool for PeakTrackingPool {
        fn name(&self) -> &str {
            "PeakTrackingPool"
        }
        fn grow(&self, reservation: &MemoryReservation, additional: usize) {
            self.inner.grow(reservation, additional);
            self.peak
                .fetch_max(self.inner.reserved(), std::sync::atomic::Ordering::SeqCst);
        }
        fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
            self.inner.shrink(reservation, shrink);
        }
        fn try_grow(
            &self,
            reservation: &MemoryReservation,
            additional: usize,
        ) -> datafusion::error::Result<()> {
            self.inner.try_grow(reservation, additional)?;
            self.peak
                .fetch_max(self.inner.reserved(), std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }
        fn reserved(&self) -> usize {
            self.inner.reserved()
        }
        fn memory_limit(&self) -> datafusion::execution::memory_pool::MemoryLimit {
            self.inner.memory_limit()
        }
    }

    for (expr, opts, query_text) in &queries {
        let mem_q = FtsMemQuery {
            expr: expr.clone(),
            options: opts.clone(),
            granularity: index.document_granularity(),
        };
        // Ample pool must match unaccounted results with exact
        // `(row_position, doc_index, score.to_bits())` parity, track exact
        // high-water peak, and leak 0 bytes on drop.
        let mut expected: Vec<(u64, Option<Vec<u32>>, u32)> = index
            .search_with_memory(&mem_q, RowPosition::MAX, None)
            .unwrap()
            .entries
            .rows
            .into_iter()
            .map(|e| (e.row_position, e.doc_index, e.score.to_bits()))
            .collect();
        let tracker = Arc::new(PeakTrackingPool {
            inner: GreedyMemoryPool::new(32 * 1024 * 1024),
            peak: std::sync::atomic::AtomicUsize::new(0),
        });
        let ample: Arc<dyn MemoryPool> = tracker.clone();
        let ample_mem = FtsSearchMemory::for_pool(&ample).unwrap();
        let got = index
            .search_with_memory(&mem_q, RowPosition::MAX, Some(ample_mem.as_ref()))
            .unwrap();
        let mut got_tuples: Vec<(u64, Option<Vec<u32>>, u32)> = got
            .rows()
            .iter()
            .map(|e| (e.row_position, e.doc_index.clone(), e.score.to_bits()))
            .collect();
        assert!(
            got_tuples
                .windows(2)
                .all(|w| f32::from_bits(w[0].2) >= f32::from_bits(w[1].2)),
            "results must be sorted descending by score for {expr:?}"
        );
        // Canonicalize equal-score ties (HashMap iteration order varies per call).
        let canonical = |a: &(u64, Option<Vec<u32>>, u32), b: &(u64, Option<Vec<u32>>, u32)| {
            f32::from_bits(b.2)
                .total_cmp(&f32::from_bits(a.2))
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        };
        expected.sort_by(canonical);
        got_tuples.sort_by(canonical);
        assert_eq!(got_tuples, expected, "exact parity mismatch for {expr:?}");
        let peak_bytes = tracker.peak.load(std::sync::atomic::Ordering::SeqCst);
        drop(got);
        assert_eq!(ample.reserved(), 0);

        // Stage-calibrated pool (`peak_bytes - 1`): strictly ABOVE single-query
        // tokenization admission so tokenization passes, yet strictly BELOW the
        // scoring/combiner/result stage peak so that stage fails closed!
        let (tok_est, _) = index
            .memory_profile
            .query_tokenization_scratch_bytes(query_text)
            .unwrap();
        assert!(
            peak_bytes > tok_est + 512,
            "expected scoring-stage peak ({peak_bytes}) to exceed tokenization ({tok_est}) for {expr:?}"
        );
        let stage_cap = peak_bytes - 1;
        let tight: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(stage_cap));
        let tight_mem = FtsSearchMemory::for_pool(&tight).unwrap();
        let err = index
            .search_with_memory(&mem_q, RowPosition::MAX, Some(tight_mem.as_ref()))
            .unwrap_err();
        assert!(
            is_resources_exhausted(&err),
            "expected scoring-stage OOM under {stage_cap} B pool for {expr:?}, got {err:?}"
        );
        assert_eq!(tight.reserved(), 0);
    }

    // Cross-column search_cross_column_with_memory parity & OOM cleanup.
    let cc_expr = FtsQueryExpr::boolean()
        .must(FtsQueryExpr::match_query("alpha").with_column("description"))
        .must(FtsQueryExpr::match_query("beta").with_column("description"))
        .build();
    let tight: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(10 * 1024));
    let tight_mem = FtsSearchMemory::for_pool(&tight).unwrap();
    let err = search_cross_column_with_memory(&cc_expr, Some(tight_mem.as_ref()), |_, leaf| {
        let mem_q = FtsMemQuery {
            expr: leaf.clone(),
            options: SearchOptions::new(),
            granularity: index.document_granularity(),
        };
        index.search_with_memory(&mem_q, RowPosition::MAX, Some(tight_mem.as_ref()))
    })
    .unwrap_err();
    assert!(is_resources_exhausted(&err));
    assert_eq!(tight.reserved(), 0);

    // BatchMeta::resident_bytes() must account for `doc_index` heap vectors.
    let meta_without_coords = BatchMeta {
        batch_position: 0,
        document_position_start: 0,
        documents: vec![DocumentMetadata {
            key: DocumentKey {
                row_position: 0,
                doc_index: Vec::new(),
            },
            num_tokens: 3,
        }],
    };
    let meta_with_coords = BatchMeta {
        batch_position: 0,
        document_position_start: 0,
        documents: vec![DocumentMetadata {
            key: DocumentKey {
                row_position: 0,
                doc_index: vec![1, 2, 3, 4, 5, 6, 7, 8],
            },
            num_tokens: 3,
        }],
    };
    assert!(
        meta_with_coords.resident_bytes()
            >= meta_without_coords.resident_bytes() + 8 * std::mem::size_of::<u32>(),
        "BatchMeta::resident_bytes() must account for doc_index heap bytes"
    );
}

#[test]
fn test_hashbrown_power_of_two_sizing_ngram_query_and_frozen_phrase_positions() {
    use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};

    // 1. Hash-table sizing SSOT: 30,000 entries must round up to 65,536
    // SwissTable buckets (NOT linear 34,280) and match `exec::hashbrown_map_bytes`.
    let est_30k = hashmap_table_bytes::<u64, f32>(30_000).unwrap();
    let ssot_30k =
        crate::dataset::mem_wal::memtable::scanner::hashbrown_map_bytes::<u64, f32>(30_000);
    assert_eq!(est_30k, ssot_30k);
    assert!(
        est_30k >= 65_536 * (std::mem::size_of::<(u64, f32)>() + 1),
        "30k entries must charge 65,536 SwissTable buckets, got {est_30k}"
    );

    // Rehash overlap: growing a HashMap across capacity must observe old+new
    // simultaneously and reject a pool that only fits the new table alone.
    let mut map: HashMap<u64, f32> = HashMap::with_capacity(8);
    let init_bytes = hashmap_table_bytes::<u64, f32>(8).unwrap();
    let next_bytes = hashmap_table_bytes::<u64, f32>(map.capacity() + 1).unwrap();
    let overlap_pool: Arc<dyn MemoryPool> =
        Arc::new(GreedyMemoryPool::new(init_bytes + next_bytes - 1));
    let overlap_mem = FtsSearchMemory::for_pool(&overlap_pool).unwrap();
    let res = overlap_mem.reservation();
    reserve_bytes(Some(&res), init_bytes).unwrap();
    let mut charged = init_bytes;
    for i in 0..map.capacity() {
        map.insert(i as u64, 1.0);
    }
    let err = reserve_hashmap_insert(&mut map, true, 0, &mut charged, Some(&res)).unwrap_err();
    assert!(
        is_resources_exhausted(&err),
        "rehash must charge old+new simultaneously, got {err:?}"
    );
    drop(res);
    assert_eq!(overlap_pool.reserved(), 0);

    // 2. Ngram query pre-admission scales with input length * max_ngram_length.
    let ngram_params = InvertedIndexParams::default()
        .base_tokenizer("ngram".to_string())
        .ngram_min_length(2)
        .ngram_max_length(5);
    let ngram_profile = TokenizerMemoryProfile::from_params(&ngram_params);
    let short_q = "abcdefgh";
    let long_q = "a".repeat(2048);
    let (short_est, _) = ngram_profile
        .query_tokenization_scratch_bytes(short_q)
        .unwrap();
    let (long_est, _) = ngram_profile
        .query_tokenization_scratch_bytes(&long_q)
        .unwrap();
    assert!(
        long_est > short_est * 50,
        "ngram query pre-admission must scale with input length: short={short_est}, long={long_est}"
    );

    // 3. Frozen phrase search pre-admits high-frequency `positions()` BEFORE
    // decoding into `PostingCursor::pos_scratch` and `all_positions`.
    let schema = Arc::new(arrow_schema::Schema::new(vec![
        arrow_schema::Field::new("id", arrow_schema::DataType::Int32, false),
        arrow_schema::Field::new("description", arrow_schema::DataType::Utf8, false),
    ]));
    let index = FtsMemIndex::try_with_params(
        1,
        "description".to_string(),
        InvertedIndexParams::default().with_position(true),
    )
    .unwrap();
    // One document with 2,500 occurrences of "alpha beta" (freq >> POSTING_BLOCK=128).
    let repeated = "alpha beta ".repeat(2500);
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(arrow_array::Int32Array::from(vec![0])),
            Arc::new(StringArray::from(vec![repeated.as_str()])),
        ],
    )
    .unwrap();
    index.insert(&batch, 0).unwrap();
    index.flush();

    let phrase_q = FtsMemQuery {
        expr: FtsQueryExpr::phrase("alpha beta"),
        options: SearchOptions::new().with_include_tail(false),
        granularity: index.document_granularity(),
    };
    // Pool passes tokenization (~5 KiB) AND initial cursor setup (~6 KiB)
    // but is strictly below decoding 2,500 u32 positions (4096 * 4 * 2 * 2 = 64 KiB+).
    let pos_tight: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(24 * 1024));
    let pos_tight_mem = FtsSearchMemory::for_pool(&pos_tight).unwrap();
    let err = index
        .search_with_memory(&phrase_q, RowPosition::MAX, Some(pos_tight_mem.as_ref()))
        .unwrap_err();
    assert!(
        is_resources_exhausted(&err),
        "expected frozen phrase positions() OOM under 24 KiB pool, got {err:?}"
    );
    assert_eq!(pos_tight.reserved(), 0);

    let ample: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024));
    let ample_mem = FtsSearchMemory::for_pool(&ample).unwrap();
    let expected: Vec<(u64, Option<Vec<u32>>, u32)> = index
        .search_with_memory(&phrase_q, RowPosition::MAX, None)
        .unwrap()
        .entries
        .rows
        .into_iter()
        .map(|e| (e.row_position, e.doc_index, e.score.to_bits()))
        .collect();
    let got = index
        .search_with_memory(&phrase_q, RowPosition::MAX, Some(ample_mem.as_ref()))
        .unwrap();
    let got_tuples: Vec<(u64, Option<Vec<u32>>, u32)> = got
        .rows()
        .iter()
        .map(|e| (e.row_position, e.doc_index.clone(), e.score.to_bits()))
        .collect();
    assert_eq!(got_tuples, expected);
    assert_eq!(got_tuples.len(), 1);
    drop(got);
    assert_eq!(ample.reserved(), 0);
}
