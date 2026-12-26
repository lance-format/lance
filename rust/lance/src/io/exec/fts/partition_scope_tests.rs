// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use arrow_array::{
    Array, Int32Array, RecordBatch, RecordBatchIterator, StringArray, UInt64Array, record_batch,
};
use arrow_schema::{DataType, Field, Schema};
use datafusion::execution::TaskContext;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::physical_plan::{ExecutionPlan, collect, empty::EmptyExec};
use lance_core::utils::address::RowAddress;
use lance_core::utils::tempfile::TempStrDir;
use lance_core::{ROW_ADDR, ROW_ID};
use lance_index::IndexType;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::InvertedIndexParams as ScalarInvertedIndexParams;
use lance_index::scalar::inverted::query::{
    BooleanQuery, BoostQuery, CombinedFieldsQuery, FtsQuery, FtsSearchAfter, FtsSearchParams,
    MatchQuery, Occur, Operator, PhraseQuery, try_collect_query_tokens,
};
use lance_index::scalar::inverted::{
    DocumentGranularity, FTS_SCHEMA, INVERTED_ROW_ADDR_DOMAIN_VERSION, InvertedIndexParams,
    MemBM25Scorer, SCORE_COL, build_global_bm25_scorer, prepare_bm25_query_with_operator,
};
use lance_table::format::IndexMetadata;
use uuid::Uuid;

use crate::dataset::index::frag_reuse::cleanup_frag_reuse_index;
use crate::dataset::optimize::remapping::remap_column_index;
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::{
    Dataset, MergeInsertBuilder, UpdateBuilder, WhenMatched, WhenNotMatched, WriteMode, WriteParams,
};
use crate::index::DatasetIndexExt;
use crate::index::scalar::{load_segments, open_inverted_index_partitions};
use crate::io::exec::fts::tests::metric_value;
use crate::io::exec::{AddRowIdExec, PreFilterSource};

#[tokio::test]
async fn admitted_mixed_fts_blends_disjoint_field_sources_before_scoring() {
    use std::num::NonZeroU32;

    use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
    use lance_index::IndexType;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::scalar::inverted::{
        AdmittedCombinedFields, AdmittedFtsVocabulary, CombinedFieldColumn, FlatFieldStats,
        FtsSearchMemory, PreparedBm25Query, ResidualBm25Stats,
        combined_fields_score_window_admitted, combined_fields_score_window_admitted_with_residual,
        prepare_bm25_with_residual_admitted, prepare_combined_fields_admitted_with_residual,
    };
    use lance_select::{RowAddrMask, RowAddrTreeMap};

    use crate::dataset::builder::DatasetBuilder;
    use crate::index::scalar::AdmittedFtsSnapshot;

    let schema = Arc::new(Schema::new(vec![
        Field::new("title", DataType::Utf8, true),
        Field::new("body", DataType::Utf8, true),
    ]));
    let batch = |title: Vec<Option<&str>>, body: Vec<Option<&str>>| {
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(title)),
                Arc::new(StringArray::from(body)),
            ],
        )
        .unwrap()
    };
    let initial = batch(
        vec![Some("alpha"), Some("beta beta")],
        vec![Some("beta"), Some("alpha")],
    );
    let appended = batch(
        vec![Some("alpha beta alpha"), None, Some(""), Some("alpha")],
        vec![
            Some("beta"),
            Some("alpha"),
            Some("alpha beta"),
            Some("gamma"),
        ],
    );
    let uri = format!("shared-memory://{}/table", Uuid::new_v4());
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(initial)], schema.clone()),
        &uri,
        None,
    )
    .await
    .unwrap();
    let params = InvertedIndexParams::default().with_position(true);
    for (column, name) in [("title", "title_idx"), ("body", "body_idx")] {
        dataset
            .create_index(
                &[column],
                IndexType::Inverted,
                Some(name.into()),
                &params,
                false,
            )
            .await
            .unwrap();
    }
    dataset
        .append(
            RecordBatchIterator::new([Ok(appended)], schema.clone()),
            None,
        )
        .await
        .unwrap();
    let fragment = dataset.fragments()[1].id as u32;
    let segment = dataset
        .create_index_builder(&["body"], IndexType::Inverted, &params)
        .name("body_idx".into())
        .replace(true)
        .fragments(vec![fragment])
        .execute_uncommitted()
        .await
        .unwrap();
    dataset
        .commit_existing_index_segments("body_idx", "body", vec![segment])
        .await
        .unwrap();

    let pinned_version = dataset.version().version;
    let pinned_etag = dataset.manifest_location().e_tag.clone().unwrap();

    // Advance the dataset with a replacement append + full re-index after pinning `(pinned_version, pinned_etag)`
    // so continuation scoring proves snapshot-replacement isolation.
    let later = batch(vec![Some("alpha beta alpha")], vec![Some("alpha beta")]);
    dataset
        .append(RecordBatchIterator::new([Ok(later)], schema), None)
        .await
        .unwrap();
    dataset
        .create_index(
            &["title"],
            IndexType::Inverted,
            Some("title_idx".into()),
            &params,
            true,
        )
        .await
        .unwrap();

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(12 << 20));
    let memory = FtsSearchMemory::for_pool(&pool).unwrap();
    let cold = DatasetBuilder::from_uri(&uri)
        .with_session(dataset.session())
        .with_version(pinned_version)
        .load_admitted_fts_snapshot(&pinned_etag, memory.clone())
        .await
        .unwrap();
    let snapshot = AdmittedFtsSnapshot::open(cold.dataset(), memory.clone())
        .await
        .unwrap();
    assert!(!snapshot.has_mem_wal().unwrap());
    let mut indexed_cols = Vec::new();
    snapshot
        .visit_indexed_text_columns(|col| {
            indexed_cols.push(col.to_owned());
            Ok(())
        })
        .unwrap();
    assert_eq!(indexed_cols, ["title", "body"]);

    assert!(
        snapshot
            .select_column("title")
            .err()
            .unwrap()
            .is_backpressure()
    );
    assert!(
        snapshot
            .open_residual_text("body", fragment)
            .await
            .err()
            .unwrap()
            .is_backpressure()
    );
    let mut columns = Vec::new();
    for (column, weight, expected_residuals) in [
        ("title", 1.0_f32, vec![fragment]),
        ("body", 2.5_f32, Vec::<u32>::new()),
    ] {
        let selected = snapshot.select_column_with_residual(column).unwrap();
        let residuals = snapshot.residual_fragment_ids(&selected).unwrap();
        assert_eq!(residuals.rows, expected_residuals);
        let mut indices = Vec::new();
        for segment in selected.segments() {
            indices.push(snapshot.open_segment(column, segment).await.unwrap());
        }
        columns.push(CombinedFieldColumn {
            column: column.into(),
            weight,
            indices,
            stale_rows: None,
        });
    }
    let analyzer = &columns[0].indices[0];
    let (tokens, _tokens_memory) = analyzer
        .tokenize_exact_admitted("alpha beta alpha", &memory)
        .unwrap();
    let terms = vec!["alpha".to_owned(), "beta".to_owned()];
    let text = snapshot
        .open_residual_text("title", fragment)
        .await
        .unwrap();
    let batch_rows = NonZeroU32::new(2).unwrap();
    let mut totals = FlatFieldStats::zeros(2, 2);
    (totals.total_tokens[0], totals.doc_counts[0]) = text
        .accumulate_bm25_stats(
            analyzer,
            &terms,
            &mut totals.doc_freqs[0],
            batch_rows,
            4 << 20,
        )
        .await
        .unwrap();
    assert_eq!(totals.total_tokens, [4, 0]);
    assert_eq!(totals.doc_counts, [2, 0]);
    assert_eq!(totals.doc_freqs, [vec![2, 1], vec![0, 0]]);

    let vocabulary =
        AdmittedFtsVocabulary::try_new((&tokens).into_iter().map(String::as_str), &memory).unwrap();
    let unadmitted_phrase = PreparedBm25Query::from_parts(
        Arc::new(tokens.clone()),
        Arc::new(MemBM25Scorer::new(
            7,
            4,
            [("alpha".into(), 3), ("beta".into(), 2)]
                .into_iter()
                .collect(),
        )),
        true,
    );
    let hits = analyzer
        .count_residual_document_admitted("alpha beta alpha", &vocabulary, true, &memory)
        .unwrap();
    assert_eq!(hits.frequencies().collect::<Vec<_>>(), [2, 1, 2]);
    // Unadmitted `PreparedBm25Query` must be rejected by residual `score_bm25`.
    assert!(
        hits.score_bm25(&unadmitted_phrase, Operator::And, Some(0), 1.0, &memory)
            .is_err()
    );

    let admitted_phrase = Arc::new(
        prepare_bm25_with_residual_admitted(
            &columns[0].indices,
            tokens.clone(),
            ResidualBm25Stats {
                total_tokens: totals.total_tokens[0],
                doc_count: totals.doc_counts[0],
                doc_freqs: &totals.doc_freqs[0],
            },
            &memory,
            None,
        )
        .await
        .unwrap(),
    );
    assert_eq!(
        hits.score_bm25(&admitted_phrase, Operator::And, Some(0), -0.0, &memory)
            .unwrap()
            .unwrap()
            .to_bits(),
        0
    );
    let missing = analyzer
        .count_residual_document_admitted("alpha beta", &vocabulary, true, &memory)
        .unwrap();
    assert!(
        missing
            .score_bm25(&admitted_phrase, Operator::And, Some(0), 1.0, &memory)
            .unwrap()
            .is_none()
    );

    // Score the residual Phrase window end-to-end and verify exact row match (`start + 0` only).
    let start = u64::from(fragment) << 32;
    let phrase_window_text = snapshot
        .open_residual_text("title", fragment)
        .await
        .unwrap();
    let phrase_window_hits = phrase_window_text
        .score_bm25_window(
            0..4,
            analyzer,
            &admitted_phrase,
            Operator::And,
            Some(0),
            1.0,
            &Arc::new(RowAddrMask::all_rows()),
            batch_rows,
            4 << 20,
        )
        .await
        .unwrap();
    assert_eq!(phrase_window_hits.rows.len(), 1);
    assert_eq!(phrase_window_hits.rows[0].0, start);
    drop((phrase_window_hits, hits, missing, admitted_phrase));
    drop(vocabulary);

    let prepared = prepare_combined_fields_admitted_with_residual(
        &columns,
        &tokens,
        Some(&totals),
        &memory,
        None,
    )
    .await
    .unwrap();

    // Validate BM25F vocabulary/scorer pairing EVEN WITHIN THE SAME BUDGET:
    // prepare a second BM25F query (`"gamma"`) on the exact same `memory` and verify
    // mixing `prepared`'s terms with `other_prepared`'s scorer (or duplicate terms) is rejected.
    let (other_tokens, _other_tok_mem) =
        analyzer.tokenize_exact_admitted("gamma", &memory).unwrap();
    let other_prepared = prepare_combined_fields_admitted_with_residual(
        &columns,
        &other_tokens,
        None,
        &memory,
        None,
    )
    .await
    .unwrap();
    assert!(
        AdmittedCombinedFields::from_admitted_parts(
            &columns,
            prepared.terms().to_vec(),
            other_prepared.scorer().clone(),
            &memory,
        )
        .is_err()
    );
    assert!(
        AdmittedCombinedFields::from_admitted_parts(
            &columns,
            vec!["alpha".into(), "alpha".into()],
            prepared.scorer().clone(),
            &memory,
        )
        .is_err()
    );
    let query = CombinedFieldsQuery::try_new(
        "alpha beta alpha".into(),
        vec!["title".into(), "body".into()],
    )
    .unwrap();
    let mask = Arc::new(RowAddrMask::all_rows().also_block(RowAddrTreeMap::from_iter([start + 2])));
    assert!(
        combined_fields_score_window_admitted(
            &columns,
            prepared.terms(),
            other_prepared.scorer(),
            &query,
            start..start + 4,
            &mask,
            &NoOpMetricsCollector,
            &memory,
        )
        .await
        .is_err()
    );
    // Valid transport reconstruction succeeds under the same memory.
    let rebound = AdmittedCombinedFields::from_admitted_parts(
        &columns,
        prepared.terms().to_vec(),
        prepared.scorer().clone(),
        &memory,
    )
    .unwrap();

    let mut sources = [
        Some(text.into_stream(0..4, batch_rows, 4 << 20).unwrap()),
        None,
    ];
    let scores = combined_fields_score_window_admitted_with_residual(
        &columns,
        &rebound,
        &query,
        start..start + 4,
        &mask,
        &NoOpMetricsCollector,
        &memory,
        Some(&mut sources),
    )
    .await
    .unwrap();
    let average = ((7.0_f64 + 2.5 * 7.0) / 6.0) as f32;
    let idf = (1.0_f32 + 3.5 / 3.5).ln();
    let expected = [
        (start, 5.5_f32, [2.0, 3.5]),
        (start + 1, 2.5, [2.5, 0.0]),
        (start + 3, 3.5, [1.0, 0.0]),
    ]
    .into_iter()
    .map(|(address, length, terms)| {
        let norm = 1.2 * (0.25 + 0.75 * length / average);
        let score: f32 = terms
            .into_iter()
            .map(|tf| idf * (2.2 * tf / (tf + norm)))
            .sum();
        (address, score.to_bits())
    })
    .collect::<Vec<_>>();
    assert_eq!(
        scores
            .iter()
            .map(|(address, score)| (*address, score.to_bits()))
            .collect::<Vec<_>>(),
        expected
    );

    drop((
        scores,
        rebound,
        other_prepared,
        prepared,
        _other_tok_mem,
        _tokens_memory,
        columns,
        snapshot,
    ));
    drop((cold, memory));
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn admitted_mixed_fts_pe_reassignment_replay_slice_retention_and_prechecks() {
    use std::cmp::Ordering;
    use std::num::NonZeroU32;

    use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
    use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
    use futures::{StreamExt, stream};
    use lance_index::IndexType;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::prefilter::NoFilter;
    use lance_index::scalar::inverted::{
        CombinedFieldColumn, FlatFieldStats, FtsSearchMemory, ResidualBm25Stats,
        combined_fields_score_window_admitted_with_residual, prepare_bm25_with_residual_admitted,
        prepare_combined_fields_admitted_with_residual,
    };
    use lance_select::RowAddrMask;

    use crate::dataset::builder::DatasetBuilder;
    use crate::index::scalar::AdmittedFtsSnapshot;

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, true),
    ]));
    let mk_batch = |ids: std::ops::Range<i32>, prefix: &str| {
        let id_arr = Int32Array::from_iter_values(ids.clone());
        let txt_arr = StringArray::from_iter(ids.map(|i| {
            Some(format!(
                "signal delta {prefix}_{i} {}",
                "pad ".repeat((i as usize % 5) + 1)
            ))
        }));
        RecordBatch::try_new(schema.clone(), vec![Arc::new(id_arr), Arc::new(txt_arr)]).unwrap()
    };

    let uri = format!("shared-memory://{}/mixed_replay", Uuid::new_v4());
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(mk_batch(0..6, "f0"))], schema.clone()),
        &uri,
        None,
    )
    .await
    .unwrap();
    let params = InvertedIndexParams::default().with_position(true);
    ds.create_index(
        &["text"],
        IndexType::Inverted,
        Some("text_idx".into()),
        &params,
        false,
    )
    .await
    .unwrap();
    // Append fragment 1 and index it as a separate disjoint segment.
    ds.append(
        RecordBatchIterator::new([Ok(mk_batch(6..12, "f1"))], schema.clone()),
        None,
    )
    .await
    .unwrap();
    let frag1 = ds.fragments()[1].id as u32;
    let seg1 = ds
        .create_index_builder(&["text"], IndexType::Inverted, &params)
        .name("text_idx".into())
        .replace(true)
        .fragments(vec![frag1])
        .execute_uncommitted()
        .await
        .unwrap();
    ds.commit_existing_index_segments("text_idx", "text", vec![seg1])
        .await
        .unwrap();
    // Append fragment 2 and leave it unindexed (residual).
    ds.append(
        RecordBatchIterator::new([Ok(mk_batch(12..20, "f2"))], schema.clone()),
        None,
    )
    .await
    .unwrap();
    let frag0 = ds.fragments()[0].id as u32;
    let frag2 = ds.fragments()[2].id as u32;
    let v_mixed = ds.version().version;
    let etag_mixed = ds.manifest_location().e_tag.clone().unwrap();

    // Advance dataset cleanly to `v_next` (to test cross-snapshot `AdmittedFtsColumn` rejection)
    // and then with a deletion in `v_deleted` (to verify deletion manifests fail before payload work).
    let mut ds_next = ds.clone();
    ds_next
        .append(
            RecordBatchIterator::new([Ok(mk_batch(20..22, "f3"))], schema.clone()),
            None,
        )
        .await
        .unwrap();
    let v_next = ds_next.version().version;
    let etag_next = ds_next.manifest_location().e_tag.clone().unwrap();
    let mut ds_deleted = ds_next.clone();
    ds_deleted.delete("id = 13").await.unwrap();
    let v_deleted = ds_deleted.version().version;
    let etag_deleted = ds_deleted.manifest_location().e_tag.clone().unwrap();

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 << 20));
    let memory = FtsSearchMemory::for_pool(&pool).unwrap();
    let cold = DatasetBuilder::from_uri(&uri)
        .with_session(ds.session())
        .with_version(v_mixed)
        .load_admitted_fts_snapshot(&etag_mixed, memory.clone())
        .await
        .unwrap();
    let snap = AdmittedFtsSnapshot::open(cold.dataset(), memory.clone())
        .await
        .unwrap();

    // Deleted-manifest pre-check & cross-snapshot `AdmittedFtsColumn` rejection.
    assert!(
        DatasetBuilder::from_uri(&uri)
            .with_session(ds.session())
            .with_version(v_deleted)
            .load_admitted_fts_snapshot(&etag_deleted, memory.clone())
            .await
            .err()
            .unwrap()
            .is_backpressure()
    );
    let cold_next = DatasetBuilder::from_uri(&uri)
        .with_session(ds.session())
        .with_version(v_next)
        .load_admitted_fts_snapshot(&etag_next, memory.clone())
        .await
        .unwrap();
    let snap_next = AdmittedFtsSnapshot::open(cold_next.dataset(), memory.clone())
        .await
        .unwrap();
    let col_mixed = snap.select_column_with_residual("text").unwrap();
    assert!(snap_next.residual_fragment_ids(&col_mixed).is_err());
    drop(snap_next);
    drop(cold_next);

    // Arrow slice lease retention: a sliced `ArrayRef` from `AdmittedFtsText::read` keeps its
    // reservation alive even after the `RecordBatch` and `AdmittedFtsText` are dropped.
    let baseline_reserved = pool.reserved();
    let res_reader = snap.open_residual_text("text", frag2).await.unwrap();
    let res_batch = res_reader.read(0..4, 4 << 20).await.unwrap();
    let sliced = res_batch.column(0).slice(1, 2);
    drop((res_batch, res_reader));
    assert!(
        pool.reserved() > baseline_reserved,
        "downstream Arrow slice must retain page reservation after batch and reader drop"
    );
    drop(sliced);
    assert_eq!(pool.reserved(), baseline_reserved);

    // Duplicate vocabulary terms in `accumulate_bm25_stats` fail immediately.
    let mut opened_segments = Vec::new();
    for seg in col_mixed.segments() {
        opened_segments.push(snap.open_segment("text", seg).await.unwrap());
    }
    let analyzer = &opened_segments[0];
    let dup_reader = snap.open_residual_text("text", frag2).await.unwrap();
    let mut dup_freqs = [0_usize; 2];
    assert!(
        dup_reader
            .accumulate_bm25_stats(
                analyzer,
                &["signal".into(), "signal".into()],
                &mut dup_freqs,
                NonZeroU32::new(4).unwrap(),
                4 << 20,
            )
            .await
            .is_err()
    );

    // Compute whole-corpus stats (2 disjoint segments + 1 residual fragment).
    let terms = vec!["signal".to_owned(), "delta".to_owned()];
    let mut res_df = [0_usize; 2];
    let (res_tokens, res_docs) = dup_reader
        .accumulate_bm25_stats(
            analyzer,
            &terms,
            &mut res_df,
            NonZeroU32::new(3).unwrap(),
            4 << 20,
        )
        .await
        .unwrap();
    drop(dup_reader);
    let (q_tokens, _q_tok_mem) = analyzer
        .tokenize_exact_admitted("signal delta", &memory)
        .unwrap();
    let prepared = Arc::new(
        prepare_bm25_with_residual_admitted(
            &opened_segments,
            q_tokens.clone(),
            ResidualBm25Stats {
                total_tokens: res_tokens,
                doc_count: res_docs,
                doc_freqs: &res_df,
            },
            &memory,
            None,
        )
        .await
        .unwrap(),
    );

    // Unadmitted analyzer in `score_bm25_window` fails before payload read.
    let unadmitted_analyzer = open_inverted_index_partitions(
        cold.dataset(),
        "text",
        &col_mixed.segments()[0].uuid,
        None,
        &NoOpMetricsCollector,
    )
    .await
    .unwrap();
    let bad_window_reader = snap.open_residual_text("text", frag2).await.unwrap();
    assert!(
        bad_window_reader
            .score_bm25_window(
                0..4,
                &unadmitted_analyzer,
                &prepared,
                Operator::And,
                Some(0),
                1.0,
                &Arc::new(RowAddrMask::all_rows()),
                NonZeroU32::new(2).unwrap(),
                4 << 20,
            )
            .await
            .is_err()
    );
    drop(unadmitted_analyzer);

    // Independent mathematical BM25 score-bit & row-address oracle computed directly
    // from the raw fixture parameters (0 shared code with Lance FTS scorers):
    // - 20 live rows: frag0 (0..6), frag1 (6..12), frag2 (12..20, residual).
    // - Row `i` has tf("signal") = 1, tf("delta") = 1, and `SimpleTokenizer` splits
    //   `{prefix}_{i}` on `_` into 2 tokens plus `(i % 5) + 1` `"pad"` tokens -> `doc_len = 5 + (i % 5)`.
    // - Rows {0,5,10,15}, {1,6,11,16}, {2,7,12,17}, {3,8,13,18}, {4,9,14,19}
    //   form 5 multi-fragment equal-score tie classes straddling page_size = 3 cuts.
    let cmp_cursor_bits = |a: &(u64, u32), b: &(u64, u32)| -> Ordering {
        f32::from_bits(b.1)
            .total_cmp(&f32::from_bits(a.1))
            .then_with(|| a.0.cmp(&b.0))
    };
    let cmp_cursor = |a: &(u64, f32), b: &(u64, f32)| -> Ordering {
        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
    };
    let independent_oracle: Vec<(u64, u32)> = {
        let n_docs = 20.0_f32;
        let total_dl: u32 = (0..20).map(|i| 5 + (i % 5)).sum();
        let avgdl = total_dl as f32 / n_docs;
        let idf = ((n_docs - 20.0_f32 + 0.5) / (20.0_f32 + 0.5) + 1.0).ln();
        let mut expected = Vec::with_capacity(20);
        for i in 0..20_u32 {
            let (frag, local) = if i < 6 {
                (frag0, i)
            } else if i < 12 {
                (frag1, i - 6)
            } else {
                (frag2, i - 12)
            };
            let dl = (5 + (i % 5)) as f32;
            let norm = 1.2_f32 * (1.0 - 0.75 + 0.75 * dl / avgdl);
            let term_score = idf * ((1.2_f32 + 1.0) * 1.0 / (1.0 + norm));
            let score = term_score + term_score;
            expected.push(((u64::from(frag) << 32) | u64::from(local), score.to_bits()));
        }
        expected.sort_by(cmp_cursor_bits);
        expected
    };
    assert_eq!(independent_oracle.len(), 20);
    // Confirm the independent oracle has 4-way equal-score ties spanning all 3 fragments.
    assert_eq!(independent_oracle[0].1, independent_oracle[3].1);
    assert_ne!(independent_oracle[3].1, independent_oracle[4].1);

    // PE reassignment & actual multi-page `FtsSearchAfter` continuation cuts (page_size = 3,
    // cutting directly inside each 4-row multi-fragment tie class):
    // Topology A: PE0 scores `[seg0, frag2(0..8)]`, PE1 scores `[seg1]`.
    // Topology B: PE0 scores `[seg0]`, PE1 scores `[seg1]`, PE2 scores `frag2(0..3)`, PE3 scores `frag2(3..8)`.
    let mask = Arc::new(RowAddrMask::all_rows());
    let score_seg_page = |idx: Arc<lance_index::scalar::inverted::InvertedIndex>,
                          after: Option<FtsSearchAfter>,
                          limit: usize| {
        let prepared = prepared.clone();
        let pool = pool.clone();
        let memory = memory.clone();
        async move {
            let params = Arc::new(
                FtsSearchParams::default()
                    .with_limit(Some(limit))
                    .with_phrase_slop(Some(0)),
            );
            idx.bm25_search_prepared_after_with_memory(
                prepared,
                params,
                Operator::And,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                after,
                1.0,
                None,
                Some(pool),
                Some(memory),
            )
            .await
            .unwrap()
            .rows
        }
    };

    let page_size = 3_usize;
    for use_topo_b in [false, true] {
        let mut cursor: Option<FtsSearchAfter> = None;
        let mut collected = Vec::new();
        let mut page_idx = 0_usize;
        loop {
            let mut candidates = Vec::new();
            candidates.extend(score_seg_page(opened_segments[0].clone(), cursor, page_size).await);
            candidates.extend(score_seg_page(opened_segments[1].clone(), cursor, page_size).await);
            let res_ranges: &[std::ops::Range<u64>] =
                if use_topo_b { &[0..3, 3..8] } else { &[0..8] };
            let batch_sz = NonZeroU32::new(if use_topo_b { 2 } else { 4 }).unwrap();
            for sub in res_ranges {
                let rows = snap
                    .open_residual_text("text", frag2)
                    .await
                    .unwrap()
                    .score_bm25_window(
                        sub.clone(),
                        analyzer,
                        &prepared,
                        Operator::And,
                        Some(0),
                        1.0,
                        &mask,
                        batch_sz,
                        4 << 20,
                    )
                    .await
                    .unwrap()
                    .rows;
                candidates.extend(rows.into_iter().filter(|&(addr, score)| {
                    cursor.is_none_or(|after| after.accepts(score, addr))
                }));
            }
            candidates.sort_by(cmp_cursor);
            candidates.truncate(page_size);
            if candidates.is_empty() {
                break;
            }
            let page_bits: Vec<(u64, u32)> = candidates
                .iter()
                .map(|&(addr, score)| (addr, score.to_bits()))
                .collect();
            let oracle_slice =
                &independent_oracle[page_idx * page_size..(page_idx * page_size + page_bits.len())];
            assert_eq!(
                page_bits, oracle_slice,
                "page {page_idx} (topo_b={use_topo_b}) diverged from independent score-bit/address oracle"
            );
            let &(last_addr, last_score) = candidates.last().unwrap();
            cursor = Some(FtsSearchAfter::new(last_score, last_addr));
            collected.extend(page_bits);
            page_idx += 1;
        }
        assert_eq!(collected, independent_oracle);
        assert_eq!(page_idx, 7, "20 rows at page_size=3 must span 7 pages");
    }

    // Stream cancellation & sibling stream error cleanup in `combined_fields_score_window_admitted_with_residual`:
    let columns = vec![CombinedFieldColumn {
        column: "text".into(),
        weight: 1.0,
        indices: opened_segments.clone(),
        stale_rows: None,
    }];
    let mut fstats = FlatFieldStats::zeros(1, 2);
    fstats.total_tokens[0] = res_tokens;
    fstats.doc_counts[0] = res_docs;
    fstats.doc_freqs[0] = res_df.to_vec();
    let cf_prepared = prepare_combined_fields_admitted_with_residual(
        &columns,
        &q_tokens,
        Some(&fstats),
        &memory,
        None,
    )
    .await
    .unwrap();
    let cf_query =
        CombinedFieldsQuery::try_new("signal delta".into(), vec!["text".into()]).unwrap();
    let before_stream_check = pool.reserved();
    let frag2_base = u64::from(frag2) << 32;
    let first_batch = snap
        .open_residual_text("text", frag2)
        .await
        .unwrap()
        .read(0..3, 4 << 20)
        .await
        .unwrap();
    let arrow_text_schema = first_batch.schema();
    // 1) Pending second batch cancelled mid-window releases all window/batch leases.
    {
        let pending_stream = Box::pin(RecordBatchStreamAdapter::new(
            arrow_text_schema.clone(),
            stream::once(std::future::ready(Ok(first_batch.clone()))).chain(stream::pending()),
        ));
        let mut res_streams = [Some(pending_stream as _)];
        let mut fut = Box::pin(combined_fields_score_window_admitted_with_residual(
            &columns,
            &cf_prepared,
            &cf_query,
            frag2_base..frag2_base + 8,
            &mask,
            &NoOpMetricsCollector,
            &memory,
            Some(&mut res_streams),
        ));
        // Drive until `pending()` suspends after scoring `first_batch`.
        let cancelled = tokio::time::timeout(std::time::Duration::from_millis(30), &mut fut).await;
        assert!(
            cancelled.is_err(),
            "expected pending second batch to suspend"
        );
    }
    drop(first_batch);
    assert_eq!(pool.reserved(), before_stream_check);

    // 2) Failing residual stream mid-window releases all window/batch leases.
    let err_batch = snap
        .open_residual_text("text", frag2)
        .await
        .unwrap()
        .read(0..3, 4 << 20)
        .await
        .unwrap();
    {
        let failing_stream = Box::pin(RecordBatchStreamAdapter::new(
            arrow_text_schema,
            stream::iter(vec![
                Ok(err_batch),
                Err(datafusion::error::DataFusionError::Execution(
                    "injected residual failure".into(),
                )),
            ]),
        ));
        let mut res_streams = [Some(failing_stream as _)];
        let err = combined_fields_score_window_admitted_with_residual(
            &columns,
            &cf_prepared,
            &cf_query,
            frag2_base..frag2_base + 8,
            &mask,
            &NoOpMetricsCollector,
            &memory,
            Some(&mut res_streams),
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("injected residual failure"),
            "{err}"
        );
    }
    assert_eq!(pool.reserved(), before_stream_check);

    drop((
        cf_prepared,
        columns,
        prepared,
        _q_tok_mem,
        opened_segments,
        col_mixed,
        snap,
    ));
    drop((cold, memory));
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn admitted_mixed_fts_inflight_cpu_cancellation_and_dotted_columns() {
    use std::num::NonZeroU32;
    use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
    use std::sync::{Condvar, Mutex};

    use arrow_array::{Float32Array, Int32Array, RecordBatchIterator, StringArray, UInt64Array};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
    use futures::TryStreamExt;
    use lance_index::IndexType;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::scalar::FullTextSearchQuery;
    use lance_index::scalar::inverted::{
        CombinedFieldColumn, FlatFieldStats, FtsSearchMemory, ResidualBm25Stats,
        combined_fields_score_window_admitted_with_residual,
        combined_fields_score_windows_admitted_with_residual, prepare_bm25_with_residual_admitted,
        prepare_combined_fields_admitted_with_residual,
    };
    use lance_select::RowAddrMask;

    use crate::dataset::builder::DatasetBuilder;
    use crate::index::{DatasetIndexExt, scalar::AdmittedFtsSnapshot};

    struct InFlightCpuGate {
        armed: AtomicBool,
        state: Mutex<(bool, bool)>,
        cv: Condvar,
    }

    impl InFlightCpuGate {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                armed: AtomicBool::new(false),
                state: Mutex::new((false, false)),
                cv: Condvar::new(),
            })
        }

        fn arm(&self) {
            *self.state.lock().unwrap() = (false, false);
            self.armed.store(true, AtomicOrdering::SeqCst);
        }

        fn on_cpu_step(&self) {
            if self.armed.swap(false, AtomicOrdering::SeqCst) {
                let mut guard = self.state.lock().unwrap();
                guard.0 = true;
                self.cv.notify_all();
                while !guard.1 {
                    guard = self.cv.wait(guard).unwrap();
                }
            }
        }

        async fn wait_entered(self: &Arc<Self>) {
            let gate = self.clone();
            tokio::task::spawn_blocking(move || {
                let mut guard = gate.state.lock().unwrap();
                while !guard.0 {
                    guard = gate.cv.wait(guard).unwrap();
                }
            })
            .await
            .unwrap();
        }

        fn release(&self) {
            let mut guard = self.state.lock().unwrap();
            guard.1 = true;
            self.cv.notify_all();
        }
    }

    // Top-level column `doc-text` (requires backtick quoting in canonical SQL field paths).
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("doc-text", DataType::Utf8, true),
    ]));
    let mk_batch = |ids: std::ops::Range<i32>| {
        let id_arr = Int32Array::from_iter_values(ids.clone());
        let txt_arr = StringArray::from_iter(
            ids.map(|i| Some(format!("alpha beta row_{i} {}", "filler ".repeat(8)))),
        );
        RecordBatch::try_new(schema.clone(), vec![Arc::new(id_arr), Arc::new(txt_arr)]).unwrap()
    };

    let uri = format!("shared-memory://{}/mixed_dotted_cancel", Uuid::new_v4());
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(mk_batch(0..6))], schema.clone()),
        &uri,
        None,
    )
    .await
    .unwrap();
    ds.append(
        RecordBatchIterator::new([Ok(mk_batch(6..12))], schema.clone()),
        None,
    )
    .await
    .unwrap();
    let params = InvertedIndexParams::default().with_position(true);
    ds.create_index(
        &["`doc-text`"],
        IndexType::Inverted,
        Some("quoted_idx".into()),
        &params,
        false,
    )
    .await
    .unwrap();
    // Append fragment 2 as unindexed V2.2 residual text.
    ds.append(
        RecordBatchIterator::new([Ok(mk_batch(12..20))], schema.clone()),
        None,
    )
    .await
    .unwrap();

    let frag0 = ds.fragments()[0].id as u32;
    let frag1 = ds.fragments()[1].id as u32;
    let frag2 = ds.fragments()[2].id as u32;
    let version = ds.version().version;
    let etag = ds.manifest_location().e_tag.clone().unwrap();

    let gate = InFlightCpuGate::new();
    let hook_gate = gate.clone();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(32 << 20));
    let memory =
        FtsSearchMemory::for_pool_with_cpu_hook(&pool, Arc::new(move || hook_gate.on_cpu_step()))
            .unwrap();

    // Verify nested struct schemas are rejected with Backpressure before payload work,
    // releasing all temporary manifest reservations.
    {
        let sub_fields =
            arrow_schema::Fields::from(vec![Arc::new(Field::new("sub", DataType::Utf8, true))]);
        let nested_schema = Arc::new(Schema::new(vec![Field::new(
            "nested",
            DataType::Struct(sub_fields.clone()),
            true,
        )]));
        let nested_batch = RecordBatch::try_new(
            nested_schema.clone(),
            vec![Arc::new(arrow_array::StructArray::new(
                sub_fields,
                vec![Arc::new(StringArray::from(vec![Some("alpha")]))],
                None,
            ))],
        )
        .unwrap();
        let nested_uri = format!("shared-memory://{}/mixed_nested_reject", Uuid::new_v4());
        let nested_ds = Dataset::write(
            RecordBatchIterator::new([Ok(nested_batch)], nested_schema),
            &nested_uri,
            None,
        )
        .await
        .unwrap();
        let nested_etag = nested_ds.manifest_location().e_tag.clone().unwrap();
        assert!(
            DatasetBuilder::from_uri(&nested_uri)
                .with_session(nested_ds.session())
                .with_version(nested_ds.version().version)
                .load_admitted_fts_snapshot(&nested_etag, memory.clone())
                .await
                .err()
                .unwrap()
                .is_backpressure()
        );
        assert_eq!(pool.reserved(), 0);
    }

    let cold = DatasetBuilder::from_uri(&uri)
        .with_session(ds.session())
        .with_version(version)
        .load_admitted_fts_snapshot(&etag, memory.clone())
        .await
        .unwrap();
    let snap = AdmittedFtsSnapshot::open(cold.dataset(), memory.clone())
        .await
        .unwrap();

    // 1) Canonical resolution of top-level scalar column `doc-text` via quoted & case-insensitive paths.
    let mut discovered = Vec::new();
    snap.visit_indexed_text_columns(|col| {
        discovered.push(col.to_owned());
        Ok(())
    })
    .unwrap();
    assert_eq!(discovered, ["`doc-text`"]);

    let col_plain = snap.select_column_with_residual("doc-text").unwrap();
    let col_quoted = snap.select_column_with_residual("`doc-text`").unwrap();
    let col_upper = snap.select_column_with_residual("`DOC-TEXT`").unwrap();
    assert_eq!(col_plain.field_id(), col_quoted.field_id());
    assert_eq!(col_quoted.field_id(), col_upper.field_id());
    assert_eq!(col_quoted.canonical_path(), "`doc-text`");
    assert_eq!(col_upper.canonical_path(), "`doc-text`");
    assert_eq!(
        snap.residual_fragment_ids(&col_quoted).unwrap().rows,
        [frag2]
    );

    let seg = snap
        .open_segment("`DOC-TEXT`", &col_quoted.segments()[0])
        .await
        .unwrap();
    let res_by_quoted = snap.open_residual_text("`doc-text`", frag2).await.unwrap();
    let res_by_upper = snap.open_residual_text("DOC-TEXT", frag2).await.unwrap();
    let res_by_quoted_upper = snap.open_residual_text("`DOC-TEXT`", frag2).await.unwrap();
    let res_by_col = snap
        .open_residual_text_for_column(&col_quoted, frag2)
        .await
        .unwrap();
    assert_eq!(res_by_quoted.num_rows(), 8);
    assert_eq!(res_by_upper.num_rows(), 8);
    assert_eq!(res_by_quoted_upper.num_rows(), 8);
    assert_eq!(res_by_col.num_rows(), 8);
    drop((res_by_quoted, res_by_upper, res_by_quoted_upper, res_by_col));

    // 2) Deterministic in-flight CPU cancellation on `accumulate_bm25_stats`:
    // Verify `LeasedFrequencies`, decoded Arrow batch, vocabulary, and scanner scratch
    // remain charged while `spawn_cpu` is blocked in flight after future cancellation.
    let terms = vec![
        "alpha".to_owned(),
        "beta".to_owned(),
        "extra_a".to_owned(),
        "extra_b".to_owned(),
    ];
    let baseline_reserved = pool.reserved();
    {
        let stats_reader = snap
            .open_residual_text_for_column(&col_quoted, frag2)
            .await
            .unwrap();
        let reader_reserved = pool.reserved();
        gate.arm();
        let seg_clone = seg.clone();
        let terms_clone = terms.clone();
        let mut stats_task = tokio::spawn(async move {
            let mut freqs = vec![0_usize; 4];
            let _ = stats_reader
                .accumulate_bm25_stats(
                    &seg_clone,
                    &terms_clone,
                    &mut freqs,
                    NonZeroU32::new(8).unwrap(),
                    4 << 20,
                )
                .await;
        });
        gate.wait_entered().await;
        // Abort outer task while `spawn_cpu` is mid-flight inside `scan_document`.
        stats_task.abort();
        let _ = (&mut stats_task).await;
        let inflight_after_cancel = pool.reserved();
        assert!(
            inflight_after_cancel >= reader_reserved + terms.len() * size_of::<usize>() + 16 * 1024,
            "cancelling accumulate_bm25_stats released active CPU workspace early: {inflight_after_cancel} vs reader_reserved={reader_reserved}"
        );
        gate.release();
    }
    for _ in 0..500 {
        if pool.reserved() == baseline_reserved {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert_eq!(pool.reserved(), baseline_reserved);

    // Compute whole-corpus stats cleanly now that gate is disarmed.
    let mut res_df = [0_usize; 2];
    let clean_terms = vec!["alpha".to_owned(), "beta".to_owned()];
    let (res_tokens, res_docs) = snap
        .open_residual_text_for_column(&col_quoted, frag2)
        .await
        .unwrap()
        .accumulate_bm25_stats(
            &seg,
            &clean_terms,
            &mut res_df,
            NonZeroU32::new(8).unwrap(),
            4 << 20,
        )
        .await
        .unwrap();
    let (q_tokens, _q_tok_mem) = seg.tokenize_exact_admitted("alpha beta", &memory).unwrap();
    let prepared_match = Arc::new(
        prepare_bm25_with_residual_admitted(
            std::slice::from_ref(&seg),
            q_tokens.clone(),
            ResidualBm25Stats {
                total_tokens: res_tokens,
                doc_count: res_docs,
                doc_freqs: &res_df,
            },
            &memory,
            None,
        )
        .await
        .unwrap(),
    );

    // 3) Deterministic in-flight CPU cancellation on `score_bm25_window`:
    let mask = Arc::new(RowAddrMask::all_rows());
    let pre_window_reserved = pool.reserved();
    {
        let win_reader = snap
            .open_residual_text_for_column(&col_quoted, frag2)
            .await
            .unwrap();
        gate.arm();
        let seg_clone = seg.clone();
        let prep_clone = prepared_match.clone();
        let mask_clone = mask.clone();
        let mut win_task = tokio::spawn(async move {
            let _ = win_reader
                .score_bm25_window(
                    0..8,
                    &seg_clone,
                    &prep_clone,
                    Operator::And,
                    Some(0),
                    1.0,
                    &mask_clone,
                    NonZeroU32::new(8).unwrap(),
                    4 << 20,
                )
                .await;
        });
        gate.wait_entered().await;
        win_task.abort();
        let _ = (&mut win_task).await;
        assert!(
            pool.reserved() > pre_window_reserved + 16 * 1024,
            "cancelling score_bm25_window released active CPU workspace early"
        );
        gate.release();
    }
    for _ in 0..500 {
        if pool.reserved() == pre_window_reserved {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert_eq!(pool.reserved(), pre_window_reserved);

    // 4) Deterministic in-flight sibling failure on `combined_fields_score_window_admitted_with_residual`:
    let cf_columns = vec![CombinedFieldColumn {
        column: "`doc-text`".into(),
        weight: 1.5,
        indices: vec![seg.clone()],
        stale_rows: None,
    }];
    let mut fstats = FlatFieldStats::zeros(1, 2);
    fstats.total_tokens[0] = res_tokens;
    fstats.doc_counts[0] = res_docs;
    fstats.doc_freqs[0] = res_df.to_vec();
    let cf_prepared = prepare_combined_fields_admitted_with_residual(
        &cf_columns,
        &q_tokens,
        Some(&fstats),
        &memory,
        None,
    )
    .await
    .unwrap();
    let cf_query = CombinedFieldsQuery::try_new("alpha beta".into(), vec!["`doc-text`".into()])
        .unwrap()
        .try_with_boosts(vec![1.5])
        .unwrap()
        .with_operator(Operator::And);

    let pre_cf_reserved = pool.reserved();
    let frag2_base = u64::from(frag2) << 32;
    {
        let res_stream = snap
            .open_residual_text_for_column(&col_quoted, frag2)
            .await
            .unwrap()
            .into_stream(0..8, NonZeroU32::new(8).unwrap(), 4 << 20)
            .unwrap();
        gate.arm();
        let mut sources = [Some(res_stream)];
        let inflight_fut = combined_fields_score_window_admitted_with_residual(
            &cf_columns,
            &cf_prepared,
            &cf_query,
            frag2_base..frag2_base + 8,
            &mask,
            &NoOpMetricsCollector,
            &memory,
            Some(&mut sources),
        );
        let wait_gate = gate.clone();
        let failing_sibling = async move {
            wait_gate.wait_entered().await;
            Err::<(), lance_core::Error>(lance_core::Error::execution("sibling PE window failed"))
        };
        let join_err = tokio::try_join!(async { inflight_fut.await.map(|_| ()) }, failing_sibling)
            .unwrap_err();
        assert!(join_err.to_string().contains("sibling PE window failed"));
        // At this point `try_join!` has dropped `inflight_fut` while `spawn_cpu` is still held on `gate`!
        assert!(
            pool.reserved() > pre_cf_reserved + 16 * 1024,
            "sibling failure dropped WindowScores / scanner reservation while CPU task was still running"
        );
        gate.release();
    }
    for _ in 0..500 {
        if pool.reserved() == pre_cf_reserved {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert_eq!(pool.reserved(), pre_cf_reserved);

    // 5) Verify `tokio::spawn` `Send` bounds on `prepare_combined_fields_admitted_with_residual` +
    //    `combined_fields_score_windows_admitted_with_residual`, and verify multi-window + residual
    //    matches ordinary `Dataset::scan().full_text_search(CombinedFieldsQuery)` bit-for-bit.
    let w0 = (u64::from(frag0) << 32)..((u64::from(frag0) << 32) + 6);
    let w1 = (u64::from(frag1) << 32)..((u64::from(frag1) << 32) + 6);
    let multi_native = {
        let cf_columns_spawn = vec![CombinedFieldColumn {
            column: "`doc-text`".into(),
            weight: 1.5,
            indices: vec![seg.clone()],
            stale_rows: None,
        }];
        let q_tokens_spawn = q_tokens.clone();
        let mut fstats_spawn = FlatFieldStats::zeros(1, 2);
        fstats_spawn.total_tokens[0] = res_tokens;
        fstats_spawn.doc_counts[0] = res_docs;
        fstats_spawn.doc_freqs[0] = res_df.to_vec();
        let cf_query_spawn = cf_query.clone();
        let mask_spawn = mask.clone();
        let mem_spawn = memory.clone();
        let w0_spawn = w0.clone();
        let w1_spawn = w1.clone();
        tokio::spawn(async move {
            let prep = prepare_combined_fields_admitted_with_residual(
                &cf_columns_spawn,
                &q_tokens_spawn,
                Some(&fstats_spawn),
                &mem_spawn,
                None,
            )
            .await
            .unwrap();
            combined_fields_score_windows_admitted_with_residual(
                &cf_columns_spawn,
                &prep,
                &cf_query_spawn,
                &[w0_spawn, w1_spawn],
                &mask_spawn,
                &NoOpMetricsCollector,
                &mem_spawn,
                None,
            )
            .await
            .unwrap()
            .rows
        })
        .await
        .unwrap()
    };
    let single_0 = combined_fields_score_window_admitted_with_residual(
        &cf_columns,
        &cf_prepared,
        &cf_query,
        w0,
        &mask,
        &NoOpMetricsCollector,
        &memory,
        None,
    )
    .await
    .unwrap()
    .rows;
    let single_1 = combined_fields_score_window_admitted_with_residual(
        &cf_columns,
        &cf_prepared,
        &cf_query,
        w1,
        &mask,
        &NoOpMetricsCollector,
        &memory,
        None,
    )
    .await
    .unwrap()
    .rows;
    assert_eq!(
        multi_native
            .iter()
            .map(|&(a, s)| (a, s.to_bits()))
            .collect::<Vec<_>>(),
        single_0
            .into_iter()
            .chain(single_1)
            .map(|(a, s)| (a, s.to_bits()))
            .collect::<Vec<_>>(),
    );

    let mut res_stream = [Some(
        snap.open_residual_text("`DOC-TEXT`", frag2)
            .await
            .unwrap()
            .into_stream(0..8, NonZeroU32::new(8).unwrap(), 4 << 20)
            .unwrap(),
    )];
    let res_hits = combined_fields_score_window_admitted_with_residual(
        &cf_columns,
        &cf_prepared,
        &cf_query,
        frag2_base..frag2_base + 8,
        &mask,
        &NoOpMetricsCollector,
        &memory,
        Some(&mut res_stream),
    )
    .await
    .unwrap()
    .rows;
    let mut all_admitted: Vec<(u64, u32)> = multi_native
        .into_iter()
        .chain(res_hits)
        .map(|(a, s)| (a, s.to_bits()))
        .collect();
    all_admitted.sort_by(|a, b| {
        f32::from_bits(b.1)
            .total_cmp(&f32::from_bits(a.1))
            .then_with(|| a.0.cmp(&b.0))
    });

    let mut scanner = ds.scan();
    scanner
        .project::<&str>(&[])
        .unwrap()
        .with_row_address()
        .full_text_search(FullTextSearchQuery::new_query(cf_query.into()).limit(Some(32)))
        .unwrap();
    let mut ord_stream = scanner.try_into_stream().await.unwrap();
    let mut all_ordinary = Vec::new();
    while let Some(batch) = ord_stream.try_next().await.unwrap() {
        let addrs = batch
            .column_by_name(ROW_ADDR)
            .unwrap()
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        let scores = batch
            .column_by_name(SCORE_COL)
            .unwrap()
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap();
        all_ordinary.extend(
            addrs
                .values()
                .iter()
                .zip(scores.values())
                .map(|(&a, &s)| (a, s.to_bits())),
        );
    }
    assert_eq!(all_admitted.len(), 20);
    assert_eq!(all_admitted, all_ordinary);

    drop((
        cf_prepared,
        cf_columns,
        prepared_match,
        _q_tok_mem,
        seg,
        col_plain,
        col_upper,
        col_quoted,
        snap,
    ));
    drop((cold, memory));
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn admitted_mixed_fts_bounded_multiterm_posting_chunks_and_pre_io_budget() {
    use std::num::NonZeroU32;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    use arrow_array::{Float32Array, Int32Array, RecordBatchIterator, StringArray, UInt64Array};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation,
    };
    use futures::TryStreamExt;
    use lance_index::IndexType;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::scalar::FullTextSearchQuery;
    use lance_index::scalar::inverted::{
        CombinedFieldColumn, FlatFieldStats, FtsSearchMemory,
        combined_fields_score_window_admitted_with_residual,
        combined_fields_score_windows_admitted_with_residual, combined_fields_terms,
        prepare_combined_fields_admitted_with_residual,
    };
    use lance_select::RowAddrMask;

    use crate::dataset::builder::DatasetBuilder;
    use crate::index::{DatasetIndexExt, scalar::AdmittedFtsSnapshot};

    #[derive(Debug)]
    struct PeakTrackingPool {
        inner: GreedyMemoryPool,
        peak: AtomicUsize,
    }

    impl PeakTrackingPool {
        fn new(limit: usize) -> Arc<Self> {
            Arc::new(Self {
                inner: GreedyMemoryPool::new(limit),
                peak: AtomicUsize::new(0),
            })
        }

        fn reset_peak(&self) -> usize {
            let cur = self.inner.reserved();
            self.peak.store(cur, AtomicOrdering::SeqCst);
            cur
        }

        fn peak(&self) -> usize {
            self.peak.load(AtomicOrdering::SeqCst)
        }

        fn record_current(&self) {
            let cur = self.inner.reserved();
            self.peak.fetch_max(cur, AtomicOrdering::SeqCst);
        }
    }

    impl std::fmt::Display for PeakTrackingPool {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "PeakTrackingPool({})", self.inner)
        }
    }

    impl MemoryPool for PeakTrackingPool {
        fn name(&self) -> &str {
            self.inner.name()
        }

        fn grow(&self, reservation: &MemoryReservation, additional: usize) {
            self.inner.grow(reservation, additional);
            self.record_current();
        }

        fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
            self.inner.shrink(reservation, shrink);
        }

        fn try_grow(
            &self,
            reservation: &MemoryReservation,
            additional: usize,
        ) -> datafusion::common::Result<()> {
            self.inner.try_grow(reservation, additional)?;
            self.record_current();
            Ok(())
        }

        fn reserved(&self) -> usize {
            self.inner.reserved()
        }

        fn memory_limit(&self) -> MemoryLimit {
            self.inner.memory_limit()
        }
    }

    const TERM_COUNT: usize = 40;
    const INDEXED_ROWS: i32 = 64;
    const RESIDUAL_ROWS: i32 = 16;

    // Pure lowercase consonant-bounded tokens (`qbxbz`, `qbxcz`, ...) that never split on
    // punctuation/digits and are invariant under English stemming and stop-word filtering.
    let vocab: Vec<String> = (0..TERM_COUNT)
        .map(|k| {
            let hi = (b'b' + (k / 10) as u8) as char;
            let lo = (b'b' + (k % 10) as u8) as char;
            format!("q{hi}x{lo}z")
        })
        .collect();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("title", DataType::Utf8, true).with_metadata(std::collections::HashMap::from([
            (
                lance_encoding::constants::STRUCTURAL_ENCODING_META_KEY.into(),
                lance_encoding::constants::STRUCTURAL_ENCODING_FULLZIP.into(),
            ),
        ])),
        Field::new("body", DataType::Utf8, true),
    ]));
    let mk_batch = |ids: std::ops::Range<i32>| {
        let id_arr = Int32Array::from_iter_values(ids.clone());
        let title_arr = StringArray::from_iter(ids.clone().map(|i| {
            let mut words = Vec::with_capacity(TERM_COUNT + 8);
            for (k, term) in vocab.iter().enumerate() {
                if !(i as usize + k * 3).is_multiple_of(3) {
                    let reps = 1 + ((i as usize + k * 5) % (2 + (k % 5)));
                    words.extend(std::iter::repeat_n(term.as_str(), reps));
                }
            }
            words.extend(std::iter::repeat_n("qzxzz", i as usize % 7));
            Some(words.join(" "))
        }));
        let body_arr = StringArray::from_iter(ids.map(|i| {
            let mut words = Vec::with_capacity(TERM_COUNT + 8);
            for (k, term) in vocab.iter().enumerate() {
                if !(i as usize + k * 3 + 1).is_multiple_of(3) {
                    let reps = 1 + ((i as usize + k * 5 + 2) % (2 + (k % 5)));
                    words.extend(std::iter::repeat_n(term.as_str(), reps));
                }
            }
            words.extend(std::iter::repeat_n("qzxzz", (i as usize + 1) % 7));
            Some(words.join(" "))
        }));
        RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(id_arr), Arc::new(title_arr), Arc::new(body_arr)],
        )
        .unwrap()
    };

    let uri = format!("shared-memory://{}/mixed_multiterm_40", Uuid::new_v4());
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(mk_batch(0..INDEXED_ROWS))], schema.clone()),
        &uri,
        None,
    )
    .await
    .unwrap();
    let params = InvertedIndexParams::default().with_position(false);
    for (col, idx_name) in [("title", "title_idx"), ("body", "body_idx")] {
        ds.create_index(
            &[col],
            IndexType::Inverted,
            Some(idx_name.into()),
            &params,
            false,
        )
        .await
        .unwrap();
    }
    // Append unindexed V2.2 residual rows on both columns.
    ds.append(
        RecordBatchIterator::new(
            [Ok(mk_batch(INDEXED_ROWS..(INDEXED_ROWS + RESIDUAL_ROWS)))],
            schema,
        ),
        None,
    )
    .await
    .unwrap();

    let frag0 = ds.fragments()[0].id as u32;
    let frag1 = ds.fragments()[1].id as u32;
    let version = ds.version().version;
    let etag = ds.manifest_location().e_tag.clone().unwrap();

    let pool_limit = 32 << 20;
    let tracker = PeakTrackingPool::new(pool_limit);
    let pool: Arc<dyn MemoryPool> = tracker.clone();
    let memory = FtsSearchMemory::for_pool(&pool).unwrap();
    let cold = DatasetBuilder::from_uri(&uri)
        .with_session(ds.session())
        .with_version(version)
        .load_admitted_fts_snapshot(&etag, memory.clone())
        .await
        .unwrap();
    let snap = AdmittedFtsSnapshot::open(cold.dataset(), memory.clone())
        .await
        .unwrap();

    let col_title = snap.select_column_with_residual("title").unwrap();
    let col_body = snap.select_column_with_residual("body").unwrap();
    let seg_title = snap
        .open_segment("title", &col_title.segments()[0])
        .await
        .unwrap();
    let seg_body = snap
        .open_segment("body", &col_body.segments()[0])
        .await
        .unwrap();
    let columns = vec![
        CombinedFieldColumn {
            column: "title".into(),
            weight: 1.0,
            indices: vec![seg_title.clone()],
            stale_rows: None,
        },
        CombinedFieldColumn {
            column: "body".into(),
            weight: 2.0,
            indices: vec![seg_body],
            stale_rows: None,
        },
    ];

    let query_40_str = vocab.join(" ");
    let query_8_str = vocab[..8].join(" ");
    let (toks_40, _toks_40_mem) = seg_title
        .tokenize_exact_admitted(&query_40_str, &memory)
        .unwrap();
    let (toks_8, _toks_8_mem) = seg_title
        .tokenize_exact_admitted(&query_8_str, &memory)
        .unwrap();
    assert_eq!(combined_fields_terms(&toks_40), vocab);
    assert_eq!(combined_fields_terms(&toks_8), vocab[..8]);

    let mut res_stats_40 = FlatFieldStats::zeros(2, TERM_COUNT);
    for (slot, col_cov) in [&col_title, &col_body].into_iter().enumerate() {
        let (tok_sum, doc_cnt) = snap
            .open_residual_text_for_column(col_cov, frag1)
            .await
            .unwrap()
            .accumulate_bm25_stats(
                &columns[slot].indices[0],
                &vocab,
                &mut res_stats_40.doc_freqs[slot],
                NonZeroU32::new(16).unwrap(),
                4 << 20,
            )
            .await
            .unwrap();
        res_stats_40.total_tokens[slot] = tok_sum;
        res_stats_40.doc_counts[slot] = doc_cnt;
    }
    let mut res_stats_8 = FlatFieldStats::zeros(2, 8);
    res_stats_8.total_tokens = res_stats_40.total_tokens.clone();
    res_stats_8.doc_counts = res_stats_40.doc_counts.clone();
    res_stats_8.doc_freqs[0] = res_stats_40.doc_freqs[0][..8].to_vec();
    res_stats_8.doc_freqs[1] = res_stats_40.doc_freqs[1][..8].to_vec();

    let prep_40 = prepare_combined_fields_admitted_with_residual(
        &columns,
        &toks_40,
        Some(&res_stats_40),
        &memory,
        None,
    )
    .await
    .unwrap();
    let prep_8 = prepare_combined_fields_admitted_with_residual(
        &columns,
        &toks_8,
        Some(&res_stats_8),
        &memory,
        None,
    )
    .await
    .unwrap();

    let cf_40 = CombinedFieldsQuery::try_new(query_40_str, vec!["title".into(), "body".into()])
        .unwrap()
        .try_with_boosts(vec![1.0, 2.0])
        .unwrap()
        .with_operator(Operator::Or);
    let cf_8 = CombinedFieldsQuery::try_new(query_8_str, vec!["title".into(), "body".into()])
        .unwrap()
        .try_with_boosts(vec![1.0, 2.0])
        .unwrap()
        .with_operator(Operator::Or);

    let mask = Arc::new(RowAddrMask::all_rows());
    let win_native = (u64::from(frag0) << 32)..((u64::from(frag0) << 32) + INDEXED_ROWS as u64);
    let win_res = (u64::from(frag1) << 32)..((u64::from(frag1) << 32) + RESIDUAL_ROWS as u64);

    // 1) Warm partition `docs` (`address_projection` + `lengths`) on an 8-term pass, then
    //    measure the steady-state 8-term posting+window delta vs 40-term posting+window delta.
    let _warm_8 = combined_fields_score_windows_admitted_with_residual(
        &columns,
        &prep_8,
        &cf_8,
        std::slice::from_ref(&win_native),
        &mask,
        &NoOpMetricsCollector,
        &memory,
        None,
    )
    .await
    .unwrap();
    drop(_warm_8);

    let base_before_8 = tracker.reset_peak();
    let hits_8 = combined_fields_score_windows_admitted_with_residual(
        &columns,
        &prep_8,
        &cf_8,
        std::slice::from_ref(&win_native),
        &mask,
        &NoOpMetricsCollector,
        &memory,
        None,
    )
    .await
    .unwrap();
    let delta_8 = tracker.peak() - base_before_8;
    drop(hits_8);
    assert_eq!(pool.reserved(), base_before_8);

    // Measure 8 and 40 absent terms so we know the exact `WindowScores` + `result_lease` delta
    // without ANY posting chunk (`batch_len == 0`).
    let absent_vocab: Vec<String> = (0..TERM_COUNT)
        .map(|k| {
            let hi = (b'b' + (k / 10) as u8) as char;
            let lo = (b'b' + (k % 10) as u8) as char;
            format!("z{hi}v{lo}z")
        })
        .collect();
    let absent_8_str = absent_vocab[..8].join(" ");
    let (toks_absent_8, _toks_abs8_mem) = seg_title
        .tokenize_exact_admitted(&absent_8_str, &memory)
        .unwrap();
    assert_eq!(combined_fields_terms(&toks_absent_8), absent_vocab[..8]);
    let prep_absent_8 = prepare_combined_fields_admitted_with_residual(
        &columns,
        &toks_absent_8,
        None,
        &memory,
        None,
    )
    .await
    .unwrap();
    let cf_absent_8 =
        CombinedFieldsQuery::try_new(absent_8_str, vec!["title".into(), "body".into()])
            .unwrap()
            .with_operator(Operator::Or);
    let base_before_absent_8 = tracker.reset_peak();
    let hits_absent_8 = combined_fields_score_windows_admitted_with_residual(
        &columns,
        &prep_absent_8,
        &cf_absent_8,
        std::slice::from_ref(&win_native),
        &mask,
        &NoOpMetricsCollector,
        &memory,
        None,
    )
    .await
    .unwrap();
    assert!(hits_absent_8.rows.is_empty());
    let window_and_result_8_delta = tracker.peak() - base_before_absent_8;
    drop(hits_absent_8);
    assert_eq!(pool.reserved(), base_before_absent_8);

    let absent_query_str = absent_vocab.join(" ");
    let (toks_absent, _toks_abs_mem) = seg_title
        .tokenize_exact_admitted(&absent_query_str, &memory)
        .unwrap();
    assert_eq!(combined_fields_terms(&toks_absent), absent_vocab);
    let prep_absent =
        prepare_combined_fields_admitted_with_residual(&columns, &toks_absent, None, &memory, None)
            .await
            .unwrap();
    let cf_absent =
        CombinedFieldsQuery::try_new(absent_query_str, vec!["title".into(), "body".into()])
            .unwrap()
            .with_operator(Operator::Or);
    let _ = cold.dataset().io_stats_incremental();
    let base_before_absent = tracker.reset_peak();
    let hits_absent = combined_fields_score_windows_admitted_with_residual(
        &columns,
        &prep_absent,
        &cf_absent,
        std::slice::from_ref(&win_native),
        &mask,
        &NoOpMetricsCollector,
        &memory,
        None,
    )
    .await
    .unwrap();
    assert!(hits_absent.rows.is_empty());
    let docs_only_io = cold.dataset().io_stats_incremental();
    let window_and_proj_40_delta = tracker.peak() - base_before_absent;
    drop(hits_absent);
    assert_eq!(pool.reserved(), base_before_absent);

    // Measure actual 40-term posting+window delta.
    let base_before_40 = tracker.reset_peak();
    let native_40 = combined_fields_score_windows_admitted_with_residual(
        &columns,
        &prep_40,
        &cf_40,
        std::slice::from_ref(&win_native),
        &mask,
        &NoOpMetricsCollector,
        &memory,
        None,
    )
    .await
    .unwrap()
    .rows;
    let delta_40 = tracker.peak() - base_before_40;
    assert_eq!(pool.reserved(), base_before_40);

    // `window_and_proj_*_delta` records `WindowScores` + active `ResidentAddressProjection` (`> result_lease`
    // for 64 rows), so `delta_* - window_and_proj_*_delta` is the active 8-term posting-chunk peak.
    let posting_chunk_only_8 = delta_8.saturating_sub(window_and_result_8_delta);
    let posting_chunk_only_40 = delta_40.saturating_sub(window_and_proj_40_delta);
    assert!(
        posting_chunk_only_40 > 0 && posting_chunk_only_40 <= posting_chunk_only_8 + 4096,
        "40-term posting chunk peak ({posting_chunk_only_40} B) exceeded single 8-term chunk bound ({posting_chunk_only_8} B)"
    );

    // 2) Constrained-budget 40-term execution: clamp remaining pool headroom so `WindowScores(40)`
    //    + ONE 8-term chunk fits (`delta_40 + 4096`), which is strictly smaller than holding all 5
    //    chunks (`window_and_proj_40_delta + 3 * posting_chunk_only_40`) simultaneously!
    assert!(
        delta_40 + 4096 < window_and_proj_40_delta + 3 * posting_chunk_only_40,
        "fixture posting chunk ({posting_chunk_only_40} B) must make unchunked 40-term retention exceed clamped budget"
    );
    {
        let clamp = MemoryConsumer::new("multiterm_chunk_clamp").register(&pool);
        let available = pool_limit - pool.reserved();
        clamp
            .try_grow(available - (delta_40 + 4096))
            .expect("clamp must leave room for bounded 8-term chunk");
        let clamped_native_40 = combined_fields_score_windows_admitted_with_residual(
            &columns,
            &prep_40,
            &cf_40,
            std::slice::from_ref(&win_native),
            &mask,
            &NoOpMetricsCollector,
            &memory,
            None,
        )
        .await
        .expect("bounded 8-term chunking must succeed under constrained multi-term budget")
        .rows;
        assert_eq!(
            clamped_native_40
                .iter()
                .map(|&(a, s)| (a, s.to_bits()))
                .collect::<Vec<_>>(),
            native_40
                .iter()
                .map(|&(a, s)| (a, s.to_bits()))
                .collect::<Vec<_>>(),
        );
    }
    assert_eq!(pool.reserved(), base_before_absent);

    // 3) Pre-I/O refusal checks:
    //    (a) Tight `WindowScores` clamp (1024 B headroom) fails with ZERO store I/O (`(0, 0)`).
    //    (b) Pre-posting-chunk clamp (`window_and_proj_40_delta + 64` B headroom) lets `title`'s
    //        `docs.lance` load (`<= docs_only_io.read_iops / 2`) and fails at `chunk_lease` before
    //        any posting read!
    {
        let zero_io_clamp = MemoryConsumer::new("multiterm_zero_io_clamp").register(&pool);
        zero_io_clamp
            .try_grow((pool_limit - pool.reserved()) - 1024)
            .unwrap();
        let reserved_with_clamp = pool.reserved();
        let _ = cold.dataset().io_stats_incremental();
        let err = combined_fields_score_windows_admitted_with_residual(
            &columns,
            &prep_40,
            &cf_40,
            std::slice::from_ref(&win_native),
            &mask,
            &NoOpMetricsCollector,
            &memory,
            None,
        )
        .await
        .expect_err("must refuse WindowScores before any store I/O");
        let io_after = cold.dataset().io_stats_incremental();
        assert!(err.is_backpressure() || err.to_string().contains("FTS search"));
        assert_eq!((io_after.read_iops, io_after.read_bytes), (0, 0));
        assert_eq!(pool.reserved(), reserved_with_clamp);
    }
    {
        let pre_io_clamp = MemoryConsumer::new("multiterm_pre_io_clamp").register(&pool);
        let available = pool_limit - pool.reserved();
        pre_io_clamp
            .try_grow(available - (window_and_proj_40_delta + 64))
            .unwrap();
        let reserved_with_clamp = pool.reserved();
        let _ = cold.dataset().io_stats_incremental();
        let err = combined_fields_score_windows_admitted_with_residual(
            &columns,
            &prep_40,
            &cf_40,
            std::slice::from_ref(&win_native),
            &mask,
            &NoOpMetricsCollector,
            &memory,
            None,
        )
        .await
        .expect_err("must refuse 8-term posting chunk before issuing posting I/O");
        let io_after = cold.dataset().io_stats_incremental();
        assert!(
            err.is_backpressure() || err.to_string().contains("FTS search"),
            "unexpected error: {err:?}"
        );
        assert!(
            io_after.read_iops <= docs_only_io.read_iops / 2,
            "expected at most single-column docs.lance I/O ({}) with 0 posting reads, got {}",
            docs_only_io.read_iops / 2,
            io_after.read_iops
        );
        assert_eq!(pool.reserved(), reserved_with_clamp);
    }
    assert_eq!(pool.reserved(), base_before_absent);

    // Verify `AdmittedFtsText::read` halves indexed FullZip slices under `FtsSearchMemory`
    // (`ResourcesExhausted`) and refuses cleanly when 0 bytes remain.
    {
        let fz_reader = snap
            .open_residual_text_for_column(&col_title, frag1)
            .await
            .unwrap();
        let fz_base = tracker.reset_peak();
        let one = fz_reader.read(0..1, 64 << 10).await.unwrap();
        let peak_1 = tracker.peak() - fz_base;
        drop(one);
        let fz_base = tracker.reset_peak();
        let all = fz_reader
            .read(0..RESIDUAL_ROWS as u64, 64 << 10)
            .await
            .unwrap();
        let peak_all = tracker.peak() - fz_base;
        assert!(
            peak_all > peak_1,
            "expected FullZip whole-slice peak ({peak_all}) > 1-row peak ({peak_1})"
        );

        // Narrow `inspection_bytes` with ample pool capacity: `0..RESIDUAL_ROWS` exceeds
        // `inspection_bytes` in `bounded_page_decode_bytes`, so `AdmittedFtsText` narrows the
        // slice instead of failing immediately, and `into_stream` streams all rows cleanly.
        let narrow_inspect_budget = 8 << 10;
        let narrow_inspect = fz_reader
            .read(0..RESIDUAL_ROWS as u64, narrow_inspect_budget)
            .await
            .unwrap();
        assert!(
            narrow_inspect.num_rows() > 0 && narrow_inspect.num_rows() < RESIDUAL_ROWS as usize,
            "expected narrow-inspection slice halving with ample pool, got {} rows",
            narrow_inspect.num_rows()
        );
        assert_eq!(
            narrow_inspect.column(0),
            all.slice(0, narrow_inspect.num_rows()).column(0)
        );
        drop(narrow_inspect);
        let streamed_batches: Vec<RecordBatch> = snap
            .open_residual_text_for_column(&col_title, frag1)
            .await
            .unwrap()
            .into_stream(
                0..RESIDUAL_ROWS as u64,
                NonZeroU32::new(RESIDUAL_ROWS as u32).unwrap(),
                narrow_inspect_budget,
            )
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert!(
            streamed_batches.len() > 1,
            "expected multiple narrowed sub-batches under narrow inspection budget"
        );
        let streamed_concat =
            arrow_select::concat::concat_batches(&all.schema(), &streamed_batches).unwrap();
        assert_eq!(streamed_concat.column(0), all.column(0));
        drop((streamed_batches, streamed_concat));
        drop(all);
        assert_eq!(pool.reserved(), fz_base);
        let budget_between = peak_1 + (peak_all - peak_1) / 2;
        let fz_clamp = MemoryConsumer::new("fz_halve_clamp").register(&pool);
        let free = pool_limit - pool.reserved();
        fz_clamp.try_grow(free - budget_between).unwrap();
        let partial = fz_reader
            .read(0..RESIDUAL_ROWS as u64, 64 << 10)
            .await
            .unwrap();
        assert!(
            partial.num_rows() > 0 && partial.num_rows() < RESIDUAL_ROWS as usize,
            "expected FullZip slice halving under FtsSearchMemory, got {} rows",
            partial.num_rows()
        );
        drop(partial);
        fz_clamp.try_grow(budget_between).unwrap();
        let exhausted = fz_reader
            .read(0..RESIDUAL_ROWS as u64, 64 << 10)
            .await
            .unwrap_err();
        assert!(
            FtsSearchMemory::is_budget_error(&exhausted),
            "{exhausted:?}"
        );
        drop((fz_clamp, fz_reader));
        assert_eq!(pool.reserved(), base_before_absent);
    }

    // 4) Full native + residual 40-term oracle check against stock `Dataset::scan().full_text_search`.
    let mut res_streams = [
        Some(
            snap.open_residual_text_for_column(&col_title, frag1)
                .await
                .unwrap()
                .into_stream(
                    0..RESIDUAL_ROWS as u64,
                    NonZeroU32::new(8).unwrap(),
                    4 << 20,
                )
                .unwrap(),
        ),
        Some(
            snap.open_residual_text_for_column(&col_body, frag1)
                .await
                .unwrap()
                .into_stream(
                    0..RESIDUAL_ROWS as u64,
                    NonZeroU32::new(8).unwrap(),
                    4 << 20,
                )
                .unwrap(),
        ),
    ];
    let res_40 = combined_fields_score_window_admitted_with_residual(
        &columns,
        &prep_40,
        &cf_40,
        win_res,
        &mask,
        &NoOpMetricsCollector,
        &memory,
        Some(&mut res_streams),
    )
    .await
    .unwrap()
    .rows;
    let mut all_admitted: Vec<(u64, u32)> = native_40
        .into_iter()
        .chain(res_40)
        .map(|(a, s)| (a, s.to_bits()))
        .collect();
    all_admitted.sort_by(|a, b| {
        f32::from_bits(b.1)
            .total_cmp(&f32::from_bits(a.1))
            .then_with(|| a.0.cmp(&b.0))
    });

    let total_expected_rows = (INDEXED_ROWS + RESIDUAL_ROWS) as usize;
    let mut scanner = ds.scan();
    scanner
        .project::<&str>(&[])
        .unwrap()
        .with_row_address()
        .full_text_search(
            FullTextSearchQuery::new_query(cf_40.into()).limit(Some(total_expected_rows as i64)),
        )
        .unwrap();
    let mut ord_stream = scanner.try_into_stream().await.unwrap();
    let mut all_ordinary = Vec::new();
    while let Some(batch) = ord_stream.try_next().await.unwrap() {
        let addrs = batch
            .column_by_name(ROW_ADDR)
            .unwrap()
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        let scores = batch
            .column_by_name(SCORE_COL)
            .unwrap()
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap();
        all_ordinary.extend(
            addrs
                .values()
                .iter()
                .zip(scores.values())
                .map(|(&a, &s)| (a, s.to_bits())),
        );
    }
    assert_eq!(all_admitted.len(), total_expected_rows);
    assert_eq!(all_admitted, all_ordinary);

    drop((
        prep_absent_8,
        _toks_abs8_mem,
        prep_absent,
        _toks_abs_mem,
        prep_8,
        prep_40,
        _toks_8_mem,
        _toks_40_mem,
        columns,
        seg_title,
        col_title,
        col_body,
        snap,
    ));
    drop((cold, memory));
    assert_eq!(pool.reserved(), 0);
}

use super::search_after::{IndexedFtsLeaf, execute_indexed_fts_search_after};
use super::segments::FTS_TIE_RERANK_BUDGET;
use super::tests::candidate_input;
use super::{
    BooleanQueryExec, BoostQueryExec, CombinedFieldsQueryExec, CompoundQueryExec,
    CrossColumnCompoundQueryExec, HybridCompoundQueryExec, MatchQueryExec, PhraseQueryExec,
};

/// The `(identity, score)` pairs an FTS exec emits. These tests drive the exec
/// nodes directly rather than through the scanner, so the identity is the
/// `_rowaddr` every FTS node now ranks and emits on -- the scanner's
/// `AddRowIdExec` is what turns it back into a `_rowid` for a caller that
/// projected one.
fn extract_scored_rows(batches: &[RecordBatch]) -> Vec<(u64, f32)> {
    let mut rows = Vec::new();
    for batch in batches {
        let row_ids = batch
            .column_by_name(ROW_ADDR)
            .unwrap()
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        let scores = batch
            .column_by_name(SCORE_COL)
            .unwrap()
            .as_any()
            .downcast_ref::<arrow_array::Float32Array>()
            .unwrap();
        for idx in 0..batch.num_rows() {
            rows.push((row_ids.value(idx), scores.value(idx)));
        }
    }
    rows
}

async fn run_exec(plan: Arc<dyn ExecutionPlan>) -> datafusion::error::Result<Vec<(u64, f32)>> {
    let batches = collect(plan, Arc::new(TaskContext::default())).await?;
    Ok(extract_scored_rows(&batches))
}

async fn dataset_with_moved_stable_row(num_rows: i32) -> Dataset {
    let row_count = num_rows as usize;
    let batch = record_batch!(
        ("id", Int32, (0..num_rows).collect::<Vec<_>>()),
        ("text", Utf8, vec!["quick fox"; row_count]),
        ("other", Utf8, vec!["quick fox"; row_count])
    )
    .unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let updated = UpdateBuilder::new(Arc::new(dataset))
        .update_where("id = 0")
        .unwrap()
        .set("text", "'quick fox'")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    updated.new_dataset.as_ref().clone()
}

async fn legacy_output_ids(dataset: &Arc<Dataset>, plan: Arc<dyn ExecutionPlan>) -> Vec<u64> {
    assert_eq!(plan.schema(), FTS_SCHEMA.clone());
    let mapped = Arc::new(AddRowIdExec::try_new(plan, dataset.clone(), 2).unwrap());
    let batches = collect(mapped, Arc::new(TaskContext::default()))
        .await
        .unwrap();
    let mut ids = Vec::new();
    for batch in batches {
        let row_ids = batch[ROW_ID].as_primitive::<UInt64Type>();
        assert_eq!(row_ids.null_count(), 0);
        ids.extend_from_slice(row_ids.values());
    }
    ids
}

async fn index_text_per_fragment(dataset: &mut Dataset, params: &InvertedIndexParams) {
    let mut segments = Vec::new();
    for fragment in dataset.get_fragments() {
        let mut builder = dataset
            .create_index_builder(&["text"], IndexType::Inverted, params)
            .name("text_idx".into())
            .fragments(vec![fragment.id() as u32]);
        segments.push(builder.execute_uncommitted().await.unwrap());
    }
    assert_eq!(segments.len(), 2);
    dataset
        .commit_existing_index_segments("text_idx", "text", segments)
        .await
        .unwrap();
}

#[tokio::test]
async fn bounded_address_tie_retry_matches_exhaustive_after_remap() {
    let batch = record_batch!(
        ("id", Int32, (0..2_048).collect::<Vec<_>>()),
        (
            "text",
            Utf8,
            (0..2_048)
                .map(|i| {
                    if i < 1_800 {
                        "quick fox".to_owned()
                    } else {
                        format!("quick fox longer {i}")
                    }
                })
                .collect::<Vec<_>>()
        )
    )
    .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 512,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let extra = record_batch!(
        ("id", Int32, (2_048..2_560).collect::<Vec<_>>()),
        ("text", Utf8, vec!["quick fox"; 512])
    )
    .unwrap();
    dataset
        .append(
            RecordBatchIterator::new([Ok(extra.clone())], extra.schema()),
            None,
        )
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    dataset.delete("id < 100 OR id % 17 = 0").await.unwrap();
    let compaction = compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 10_000,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(compaction.fragments_removed > 0);
    assert!(
        !dataset
            .frag_reuse_index()
            .await
            .unwrap()
            .unwrap()
            .details
            .versions
            .is_empty()
    );
    let live = Arc::new(dataset.clone());
    remap_column_index(&mut dataset, &["text"], None)
        .await
        .unwrap();
    cleanup_frag_reuse_index(&mut dataset).await.unwrap();
    let after = Arc::new(dataset);

    for dataset in [live, after] {
        let segments = load_segments(&dataset, "text", DocumentGranularity::Row)
            .await
            .unwrap()
            .unwrap();
        assert!(segments.len() >= 2);
        for (terms, operator) in [
            ("quick", Operator::Or),
            ("quick fox", Operator::And),
            ("quick quick", Operator::Or),
        ] {
            let query = MatchQuery::new(terms.to_owned())
                .with_column(Some("text".into()))
                .with_operator(operator)
                .with_document_granularity(DocumentGranularity::Row);
            let plan = |limit| {
                Arc::new(
                    MatchQueryExec::new_with_segments(
                        dataset.clone(),
                        query.clone(),
                        FtsSearchParams::default().with_limit(limit),
                        PreFilterSource::None,
                        segments.clone(),
                    )
                    .unwrap(),
                )
            };
            let mut exhaustive = run_exec(plan(None)).await.unwrap();
            sort_final_order(&mut exhaustive);
            assert!(exhaustive.len() > 148);
            assert_eq!(exhaustive[19].1.to_bits(), exhaustive[147].1.to_bits());
            let bounded = plan(Some(20));
            let found = run_exec(bounded.clone()).await.unwrap();
            let by_bits = |docs: &[(u64, f32)]| {
                docs.iter()
                    .map(|&(addr, score)| (addr, score.to_bits()))
                    .collect::<Vec<_>>()
            };
            assert_eq!(by_bits(&found), by_bits(&exhaustive[..20]));
            assert_eq!(
                metric_value(bounded.as_ref(), "fts_bounded_address_retries"),
                1
            );
            assert_eq!(
                metric_value(bounded.as_ref(), "fts_bounded_address_retry_fallbacks"),
                0
            );
        }
    }
}

#[tokio::test]
async fn bounded_address_tie_retry_falls_back_under_memory_pressure() {
    const DOCUMENTS: usize = 65_536;
    let batch = record_batch!((
        "text",
        Utf8,
        (0..DOCUMENTS)
            .map(|i| if i % 300 == 0 {
                "quick fox"
            } else {
                "ordinary document"
            })
            .collect::<Vec<_>>()
    ))
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default()
                .num_workers(1)
                .memory_limit_mb(64),
            true,
        )
        .await
        .unwrap();
    let dataset = Arc::new(dataset);
    let search = |limit| {
        Arc::new(
            MatchQueryExec::new(
                dataset.clone(),
                MatchQuery::new("quick".to_owned())
                    .with_column(Some("text".into()))
                    .with_document_granularity(DocumentGranularity::Row),
                FtsSearchParams::default().with_limit(limit),
                PreFilterSource::None,
            )
            .unwrap(),
        )
    };
    let mut expected = run_exec(search(None)).await.unwrap();
    sort_final_order(&mut expected);
    assert_eq!(expected.len(), DOCUMENTS.div_ceil(300));
    assert_eq!(expected[19].1.to_bits(), expected[147].1.to_bits());
    dataset.index_cache.clear().await;

    // A cold projection of all addresses costs 512 KiB, even when just over
    // the tie budget matches. The sparse exhaustive path can succeed here.
    let pool = Arc::new(GreedyMemoryPool::new(480 << 10));
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(pool.clone())
        .build_arc()
        .unwrap();
    let plan = search(Some(20));
    let batches = collect(
        plan.clone(),
        Arc::new(TaskContext::default().with_runtime(runtime)),
    )
    .await
    .unwrap();
    let bits = |docs: &[(u64, f32)]| {
        docs.iter()
            .map(|&(address, score)| (address, score.to_bits()))
            .collect::<Vec<_>>()
    };
    assert_eq!(bits(&extract_scored_rows(&batches)), bits(&expected[..20]));
    assert_eq!(
        metric_value(plan.as_ref(), "fts_bounded_address_retries"),
        1
    );
    assert_eq!(
        metric_value(plan.as_ref(), "fts_bounded_address_retry_fallbacks"),
        1
    );
    drop(batches);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn posting_admission_preserves_multisegment_order_and_pages() {
    let mut dataset = dataset_with_moved_stable_row(8).await;
    index_text_per_fragment(
        &mut dataset,
        &InvertedIndexParams::default().with_position(true),
    )
    .await;
    let dataset = Arc::new(dataset);
    let segments = load_segments(&dataset, "text", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(segments.len(), 2);
    let query = MatchQuery::new("quick".into())
        .with_column(Some("text".into()))
        .with_fuzziness(Some(0));
    let plan = MatchQueryExec::new_with_segment_uuids_and_document_granularity(
        dataset.clone(),
        query.clone(),
        FtsSearchParams::new().with_limit(Some(4)),
        PreFilterSource::None,
        segments.iter().map(|segment| segment.uuid).collect(),
        DocumentGranularity::Row,
    );
    let pool = Arc::new(GreedyMemoryPool::new(256 << 10));
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(pool.clone())
        .build_arc()
        .unwrap();
    let context = Arc::new(TaskContext::default().with_runtime(runtime));
    for plan in [plan.clone(), plan.with_stable_row_id_tiebreak()] {
        let plan = Arc::new(plan);
        let expected = run_exec(plan.clone()).await.unwrap();
        assert_eq!(expected.len(), 4);
        let batches = collect(plan, context.clone()).await.unwrap();
        assert_eq!(extract_scored_rows(&batches), expected);
        drop(batches);
        assert_eq!(pool.reserved(), 0);
    }

    let page = async |limit, after, context| {
        execute_indexed_fts_search_after(
            dataset.clone(),
            "text",
            IndexedFtsLeaf::Match(&query),
            &segments,
            &PreFilterSource::None,
            limit,
            after,
            None,
            None,
            context,
        )
        .await
        .unwrap()
        .unwrap()
    };
    let expected = page(8, None, Arc::new(TaskContext::default())).await;
    assert_eq!(expected.len(), 8);
    let mut after = None;
    for rows in expected.chunks(3) {
        let hits = page(3, after, context.clone()).await;
        assert_eq!(hits.rows, rows);
        let &(address, score) = hits.last().unwrap();
        after = Some(FtsSearchAfter::new(score, address));
        drop(hits);
        assert_eq!(pool.reserved(), 0);
    }
}

#[rstest::rstest]
#[case::positional_phrase(true)]
#[case::quantized_match(false)]
#[tokio::test]
async fn admitted_pages_match_the_default_dataset_writer(
    #[case] positional: bool,
    #[values(false, true)] enable_stable_row_ids: bool,
) {
    use lance_file::version::ConcreteFileVersion;
    use lance_index::scalar::inverted::FtsSearchMemory;

    use crate::dataset::index::dataset_format_version;
    use crate::index::scalar::AdmittedFtsSnapshot;

    let (text, documents, second_offset, index_params) = if positional {
        (
            "alpha beta",
            ["alpha beta", "beta alpha", "alpha near beta", "alpha beta"]
                .map(str::to_owned)
                .to_vec(),
            3,
            InvertedIndexParams::default().with_position(true),
        )
    } else {
        (
            "alpha",
            vec![
                format!("alpha{}", " filler".repeat(40)),
                format!("alpha{}", " filler".repeat(39)),
            ],
            1,
            InvertedIndexParams::default().block_size(256).unwrap(),
        )
    };
    let batch = record_batch!(("text", Utf8, documents)).unwrap();
    let uri = format!("shared-memory://{}/table", Uuid::new_v4());
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        uri.as_str(),
        Some(WriteParams {
            enable_stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset_format_version(&dataset), ConcreteFileVersion::V2_2);
    dataset
        .create_index(&["text"], IndexType::Inverted, None, &index_params, false)
        .await
        .unwrap();
    let segments = load_segments(&dataset, "text", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    let [segment] = segments.as_slice() else {
        panic!("the index must have one committed segment");
    };
    assert_eq!(segment.results_are_row_addrs(), enable_stable_row_ids);
    let dataset = Arc::new(dataset);
    let phrase = PhraseQuery::new(text.to_owned()).with_column(Some("text".to_owned()));
    let matching = MatchQuery::new(text.to_owned())
        .with_column(Some("text".to_owned()))
        .with_fuzziness(Some(0));
    let leaf = if positional {
        IndexedFtsLeaf::Phrase(&phrase)
    } else {
        IndexedFtsLeaf::Match(&matching)
    };
    let expected = execute_indexed_fts_search_after(
        dataset.clone(),
        "text",
        leaf,
        &segments,
        &PreFilterSource::None,
        4,
        None,
        None,
        None,
        Arc::new(TaskContext::default()),
    )
    .await
    .unwrap()
    .unwrap();
    let first_address = dataset.fragments()[0].id << 32;
    assert_eq!(expected.len(), 2);
    assert_eq!(expected[0].0, first_address);
    assert_eq!(expected[1].0, first_address + second_offset);
    assert_eq!(expected[0].1.to_bits(), expected[1].1.to_bits());
    if !positional {
        // The longer document has the lower address. Both indexed lengths
        // quantize to 40. Ranking by the raw lengths would reverse the rows.
        assert_eq!(expected[0].1.to_bits(), 0x3e3b_a51e);
    }

    let params = FtsSearchParams::new().with_limit(Some(1));
    let (params, operator) = if positional {
        (params.with_phrase_slop(Some(0)), Operator::And)
    } else {
        (
            MatchQueryExec::effective_params(&matching, params),
            matching.operator,
        )
    };
    let params = Arc::new(params);
    let mut after = None;
    for (page_number, expected) in expected.iter().copied().map(Some).chain([None]).enumerate() {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 << 20));
        let memory = FtsSearchMemory::for_pool(&pool).unwrap();
        let builder = crate::dataset::builder::DatasetBuilder::from_uri(dataset.uri())
            .with_session(dataset.session())
            .with_version(dataset.version().version);
        let etag = dataset.manifest_location().e_tag.as_deref().unwrap();
        if page_number == 0 {
            let stale = builder
                .clone()
                .load_admitted_fts_snapshot("wrong-generation", memory.clone())
                .await
                .err()
                .expect("the loader must reject the stale manifest generation");
            assert!(
                matches!(stale, lance_core::Error::RefConflict { .. }),
                "{stale:?}"
            );
            assert_eq!(pool.reserved(), 0);
        }
        let cold = builder
            .load_admitted_fts_snapshot(etag, memory.clone())
            .await
            .unwrap();
        let snapshot = AdmittedFtsSnapshot::open(cold.dataset(), cold.memory().clone())
            .await
            .unwrap();
        let binding = snapshot.select_column("text").unwrap();
        let [selected] = binding.segments() else {
            panic!("the admitted listing must select one segment");
        };
        assert_eq!(selected.uuid, segment.uuid);
        if page_number == 0 {
            assert!(
                snapshot
                    .validate_complete_coverage(&[segment.clone(), segment.clone()])
                    .unwrap_err()
                    .is_backpressure()
            );
        }
        let index = snapshot.open_segment("text", selected).await.unwrap();
        drop(binding);
        drop(snapshot);
        let (tokens, query_memory) = index.tokenize_exact_admitted(text, &memory).unwrap();
        let prepared = Arc::new(
            prepare_bm25_query_with_operator(
                std::slice::from_ref(&index),
                tokens,
                &params,
                operator,
                None,
                None,
            )
            .await
            .unwrap()
            .with_input_reservation(query_memory),
        );
        if page_number == 0 {
            let (_, score) = expected.unwrap();
            let window = index
                .bm25_score_window_admitted(
                    &prepared,
                    &params.as_ref().clone().with_limit(None),
                    operator,
                    1.0,
                    first_address + 1..first_address + second_offset + 1,
                    &lance_select::RowAddrMask::all_rows(),
                    Arc::new(NoOpMetricsCollector),
                    pool.clone(),
                    memory.clone(),
                )
                .await
                .unwrap();
            let [(address, actual_score)] = window.rows.as_slice() else {
                panic!("the window must emit exactly one hit");
            };
            assert_eq!(*address, first_address + second_offset);
            assert_eq!(actual_score.to_bits(), score.to_bits());
            if !positional {
                let zero_boost = index
                    .bm25_score_window_admitted(
                        &prepared,
                        &params.as_ref().clone().with_limit(None),
                        operator,
                        0.0,
                        first_address..first_address + second_offset + 1,
                        &lance_select::RowAddrMask::all_rows(),
                        Arc::new(NoOpMetricsCollector),
                        pool.clone(),
                        memory.clone(),
                    )
                    .await
                    .unwrap();
                assert_eq!(zero_boost.rows.len(), 2);
                for (ordinal, &(address, score)) in zero_boost.rows.iter().enumerate() {
                    assert_eq!(address, first_address + ordinal as u64);
                    assert_eq!(score.to_bits(), 0);
                }
            }
        }
        let page = index
            .bm25_search_prepared_after_with_memory(
                prepared,
                params.clone(),
                operator,
                Arc::new(lance_index::prefilter::NoFilter),
                Arc::new(NoOpMetricsCollector),
                after,
                1.0,
                None,
                Some(pool.clone()),
                Some(memory),
            )
            .await
            .unwrap();
        match expected {
            Some((address, score)) => {
                let [(actual_address, actual_score)] = page.rows.as_slice() else {
                    panic!("each tied result occupies one page");
                };
                assert_eq!(
                    (*actual_address, actual_score.to_bits()),
                    (address, score.to_bits())
                );
                after = Some(FtsSearchAfter::new(*actual_score, *actual_address));
            }
            None => assert!(page.is_empty()),
        }
        let retained_snapshot = cold.dataset().clone();
        drop((page, index, cold));
        assert!(pool.reserved() > 0);
        drop(retained_snapshot);
        assert_eq!(pool.reserved(), 0);

        if page_number == 0 {
            let mut latest = dataset.as_ref().clone();
            latest
                .append(
                    RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
                    None,
                )
                .await
                .unwrap();
            latest
                .create_index(&["text"], IndexType::Inverted, None, &index_params, true)
                .await
                .unwrap();
            assert!(latest.version().version > dataset.version().version);
            assert!(
                latest
                    .load_indices()
                    .await
                    .unwrap()
                    .iter()
                    .all(|entry| entry.uuid != segment.uuid)
            );
        }
    }
}

#[tokio::test]
async fn admitted_pages_support_compressed_v22_layouts_and_reject_srid_legacy_segments() {
    use lance_index::scalar::inverted::FtsSearchMemory;

    use crate::index::scalar::AdmittedFtsSnapshot;

    // 4096 rows with low-cardinality token lengths and positions on a default
    // non-SRID dataset exercises V2.2 MiniBlock dictionary `_num_tokens`,
    // FullZip Zstd `_compressed_position`, and `_rowid` physical addresses.
    let documents: Vec<String> = (0..4096_usize)
        .map(|i| {
            let pad = " filler".repeat(8 + (i % 6));
            if i % 128 == 7 {
                format!("needle phrase{pad}")
            } else {
                format!("common background{pad}")
            }
        })
        .collect();
    let batch = record_batch!(("text", Utf8, documents)).unwrap();
    let uri = format!("shared-memory://{}/compressed-v22", Uuid::new_v4());
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        uri.as_str(),
        Some(WriteParams::default()),
    )
    .await
    .unwrap();
    assert!(!dataset.manifest().uses_stable_row_ids());
    let index_params = InvertedIndexParams::default().with_position(true);
    dataset
        .create_index(&["text"], IndexType::Inverted, None, &index_params, false)
        .await
        .unwrap();
    let segments = load_segments(&dataset, "text", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    assert!(!segments[0].results_are_row_addrs());
    let ds = Arc::new(dataset);
    let phrase = PhraseQuery::new("needle phrase".to_owned()).with_column(Some("text".to_owned()));
    let expected = execute_indexed_fts_search_after(
        ds.clone(),
        "text",
        IndexedFtsLeaf::Phrase(&phrase),
        &segments,
        &PreFilterSource::None,
        64,
        None,
        None,
        None,
        Arc::new(TaskContext::default()),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(expected.len(), 32);

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 << 20));
    let memory = FtsSearchMemory::for_pool(&pool).unwrap();
    let etag = ds.manifest_location().e_tag.as_deref().unwrap();
    let cold = crate::dataset::builder::DatasetBuilder::from_uri(ds.uri())
        .with_session(ds.session())
        .with_version(ds.version().version)
        .load_admitted_fts_snapshot(etag, memory.clone())
        .await
        .unwrap();
    let snapshot = AdmittedFtsSnapshot::open(cold.dataset(), cold.memory().clone())
        .await
        .unwrap();
    let binding = snapshot.select_column("text").unwrap();
    let index = snapshot
        .open_segment("text", &binding.segments()[0])
        .await
        .unwrap();
    drop((binding, snapshot));
    let params = Arc::new(
        FtsSearchParams::new()
            .with_limit(Some(64))
            .with_phrase_slop(Some(0)),
    );
    let (tokens, query_memory) = index
        .tokenize_exact_admitted("needle phrase", &memory)
        .unwrap();
    let prepared = Arc::new(
        prepare_bm25_query_with_operator(
            std::slice::from_ref(&index),
            tokens,
            &params,
            Operator::And,
            None,
            None,
        )
        .await
        .unwrap()
        .with_input_reservation(query_memory),
    );
    let page = index
        .bm25_search_prepared_after_with_memory(
            prepared,
            params,
            Operator::And,
            Arc::new(lance_index::prefilter::NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
            1.0,
            None,
            Some(pool.clone()),
            Some(memory),
        )
        .await
        .unwrap();
    let expected_bits: Vec<(u64, u32)> = expected.iter().map(|&(r, s)| (r, s.to_bits())).collect();
    let actual_bits: Vec<(u64, u32)> = page.rows.iter().map(|&(r, s)| (r, s.to_bits())).collect();
    assert_eq!(actual_bits, expected_bits);
    drop((page, index, cold));
    assert_eq!(pool.reserved(), 0);

    // A pre-v4 `_rowid` segment on a stable-row-id dataset must still be refused.
    let srid_uri = format!("shared-memory://{}/srid-legacy", Uuid::new_v4());
    let mut srid_ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        srid_uri.as_str(),
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    srid_ds
        .create_index(&["text"], IndexType::Inverted, None, &index_params, false)
        .await
        .unwrap();
    let seg = load_segments(&srid_ds, "text", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap()
        .pop()
        .unwrap();
    let legacy = crate::utils::test::as_legacy_row_id_fts_segment(&srid_ds, seg)
        .await
        .unwrap();
    srid_ds.drop_index("text_idx").await.unwrap();
    srid_ds
        .commit_existing_index_segments("text_idx", "text", vec![legacy])
        .await
        .unwrap();
    let srid_ds = Dataset::open(srid_uri.as_str()).await.unwrap();
    let srid_etag = srid_ds.manifest_location().e_tag.as_deref().unwrap();
    let srid_memory = FtsSearchMemory::for_pool(&pool).unwrap();
    let srid_cold = crate::dataset::builder::DatasetBuilder::from_uri(srid_ds.uri())
        .with_session(srid_ds.session())
        .with_version(srid_ds.version().version)
        .load_admitted_fts_snapshot(srid_etag, srid_memory)
        .await
        .unwrap();
    let srid_snapshot = AdmittedFtsSnapshot::open(srid_cold.dataset(), srid_cold.memory().clone())
        .await
        .unwrap();
    let err = srid_snapshot
        .select_column("text")
        .err()
        .expect("pre-v4 segment on stable-row-id dataset must be refused");
    assert!(err.is_backpressure(), "{err:?}");
}

#[rstest::rstest]
#[case::two_rows(2, false)]
#[case::tie_exceeding_widened_cutoff(FTS_TIE_RERANK_BUDGET as i32 + 4, true)]
#[tokio::test]
async fn test_stable_row_id_tiebreak_keeps_legacy_page_prefix(
    #[case] num_rows: i32,
    #[case] multiple_segments: bool,
) {
    let mut dataset = dataset_with_moved_stable_row(num_rows).await;
    let params = InvertedIndexParams::default().with_position(true);
    let prefilter = if multiple_segments {
        index_text_per_fragment(&mut dataset, &params).await;
        candidate_input(
            (0..num_rows as u64).filter(|&row_id| row_id != 1).collect(),
            false,
        )
    } else {
        dataset
            .create_index(&["text"], IndexType::Inverted, None, &params, false)
            .await
            .unwrap();
        PreFilterSource::None
    };
    let mut segments = load_segments(&dataset, "text", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    // Put the moved row's segment last so the widened merge can discard it.
    segments.sort_by_key(|segment| segment.fragment_bitmap.as_ref().and_then(|mask| mask.min()));
    let uuids: Vec<_> = segments.iter().map(|segment| segment.uuid).collect();
    let dataset = Arc::new(dataset);
    let query = MatchQuery::new("quick".into())
        .with_column(Some("text".into()))
        .with_fuzziness(Some(0));
    let exec = MatchQueryExec::new_with_segment_uuids_and_document_granularity(
        dataset.clone(),
        query,
        FtsSearchParams::default().with_limit(Some(1)),
        prefilter.clone(),
        uuids.clone(),
        DocumentGranularity::Row,
    );
    let second_row = if multiple_segments { 2 } else { 1 };
    assert_eq!(
        legacy_output_ids(&dataset, Arc::new(exec.clone())).await,
        [second_row]
    );
    if !multiple_segments {
        // This is the QN's tie sort followed by OFFSET 1 on its two candidates.
        let mut candidates = legacy_output_ids(&dataset, Arc::new(exec.with_limit(2))).await;
        candidates.sort_unstable();
        assert_eq!(candidates[1], second_row);
    }

    let exec = exec.with_stable_row_id_tiebreak();
    let phrase = PhraseQuery::new("quick fox".into()).with_column(Some("text".into()));
    let expected = [0, second_row];
    for limit in [1, 2] {
        let phrase = PhraseQueryExec::new_with_segment_uuids_and_document_granularity(
            dataset.clone(),
            phrase.clone(),
            FtsSearchParams::default().with_limit(Some(limit)),
            prefilter.clone(),
            uuids.clone(),
            DocumentGranularity::Row,
        )
        .with_stable_row_id_tiebreak();
        for plan in [
            Arc::new(exec.with_limit(limit)) as Arc<dyn ExecutionPlan>,
            Arc::new(phrase),
        ] {
            let ids = legacy_output_ids(&dataset, plan.clone()).await;
            assert_eq!(ids, expected[..limit], "{} limit {limit}", plan.name());
        }
    }
}

#[tokio::test]
async fn test_stable_row_id_tiebreak_at_compound_cutoffs() {
    let mut dataset = dataset_with_moved_stable_row(2).await;
    let index_params = InvertedIndexParams::default();
    for column in ["text", "other"] {
        dataset
            .create_index(&[column], IndexType::Inverted, None, &index_params, false)
            .await
            .unwrap();
    }
    let dataset = Arc::new(dataset);
    let text_segments = load_segments(&dataset, "text", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    let other_segments = load_segments(&dataset, "other", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    let match_query = |column: &str| {
        MatchQuery::new("quick".into())
            .with_column(Some(column.into()))
            .with_fuzziness(Some(0))
    };
    let text_query = FtsQuery::Match(match_query("text"));
    let boolean = BooleanQuery::new([(Occur::Should, text_query.clone())]);
    let cross_column = BooleanQuery::new([
        (Occur::Must, text_query.clone()),
        (Occur::Must, match_query("other").into()),
    ]);
    let combined =
        CombinedFieldsQuery::try_new("quick".into(), vec!["text".into(), "other".into()]).unwrap();
    let params = FtsSearchParams::default().with_limit(Some(1));
    let child = Arc::new(MatchQueryExec::new_with_document_granularity(
        dataset.clone(),
        match_query("text"),
        FtsSearchParams::default(),
        PreFilterSource::None,
        DocumentGranularity::Row,
    ));
    let empty = Arc::new(EmptyExec::new(FTS_SCHEMA.clone()));
    let empty_corpus = Arc::new(EmptyExec::new(Arc::new(Schema::new(vec![
        Field::new("text", DataType::Utf8, false),
        lance_core::ROW_ADDR_FIELD.clone(),
    ]))));
    let plans: Vec<Arc<dyn ExecutionPlan>> = vec![
        Arc::new(
            CompoundQueryExec::new_with_segments(
                dataset.clone(),
                boolean.clone().into(),
                params.clone(),
                PreFilterSource::None,
                text_segments.clone(),
            )
            .with_stable_row_id_tiebreak(),
        ),
        Arc::new(
            CrossColumnCompoundQueryExec::new_with_segments(
                dataset.clone(),
                cross_column.into(),
                params.clone(),
                PreFilterSource::None,
                vec![
                    ("text".into(), text_segments.clone()),
                    ("other".into(), other_segments),
                ],
            )
            .unwrap()
            .with_stable_row_id_tiebreak(),
        ),
        Arc::new(
            CombinedFieldsQueryExec::new(
                dataset.clone(),
                combined,
                params.clone(),
                PreFilterSource::None,
            )
            .with_stable_row_id_tiebreak(),
        ),
        Arc::new(
            HybridCompoundQueryExec::new(
                dataset.clone(),
                text_query.clone(),
                params.clone(),
                "text".into(),
                text_segments,
                empty_corpus,
            )
            .with_stable_row_id_tiebreak(),
        ),
        Arc::new(
            BooleanQueryExec::new(boolean, params.clone(), child.clone(), None, empty.clone())
                .with_stable_row_id_tiebreak(dataset.clone()),
        ),
        Arc::new(
            BoostQueryExec::new(
                BoostQuery::new(text_query, match_query("text").into(), None),
                params,
                child,
                empty,
            )
            .with_stable_row_id_tiebreak(dataset.clone()),
        ),
    ];
    for plan in plans {
        assert_eq!(
            legacy_output_ids(&dataset, plan.clone()).await,
            [0],
            "{}",
            plan.name()
        );
    }
}

fn sort_final_order(rows: &mut [(u64, f32)]) {
    rows.sort_by(|(l_id, l_score), (r_id, r_score)| {
        r_score
            .partial_cmp(l_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| l_id.cmp(r_id))
    });
}

#[tokio::test]
async fn test_cold_stable_compound_obeys_address_projection_budget() {
    use datafusion::error::DataFusionError;

    let mut dataset = dataset_with_moved_stable_row(2).await;
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let segments = load_segments(&dataset, "text", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    dataset.index_cache.clear().await;
    let dataset = Arc::new(dataset);
    let leaf = MatchQuery::new("quick".into())
        .with_column(Some("text".into()))
        .with_fuzziness(Some(0));
    let exec = Arc::new(
        CompoundQueryExec::new_with_segments(
            dataset.clone(),
            BooleanQuery::new([(Occur::Must, leaf.into())]).into(),
            FtsSearchParams::default().with_limit(Some(1)),
            PreFilterSource::None,
            segments,
        )
        .with_stable_row_id_tiebreak(),
    );
    let pool = Arc::new(GreedyMemoryPool::new(size_of::<u64>() - 1));
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(pool.clone())
        .build_arc()
        .unwrap();
    let context = Arc::new(TaskContext::default().with_runtime(runtime));
    let error = collect(exec.clone(), context).await.unwrap_err();
    assert!(
        matches!(&error, DataFusionError::ResourcesExhausted(message) if message.contains("FtsSearchAfterAddressProjection")),
        "expected exhaustion while reserving the cold address projection, got {error}"
    );
    assert_eq!(pool.reserved(), 0);
    assert_eq!(legacy_output_ids(&dataset, exec).await, [0]);
}

#[tokio::test]
async fn test_stable_list_element_lookups_follow_partition_scope() {
    use arrow_array::builder::{ListBuilder, StringBuilder};
    use lance_core::ROW_ID_FIELD_ID;
    use lance_index::scalar::inverted::{DOC_INDEX_COL, FtsIdentityDomain, fts_schema};
    use lance_select::{RowAddrMask, RowAddrTreeMap};
    use lance_table_runtime::caches::RowIdSequenceKey;

    let tmp = TempStrDir::default();
    let mut text = ListBuilder::new(StringBuilder::new());
    for _ in 0..2 {
        for element in ["quick fox", "lazy dog", "quick fox", "quick fox"] {
            text.values().append_value(element);
        }
        text.append(true);
    }
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from(vec![0, 1])) as arrow_array::ArrayRef,
        ),
        ("text", Arc::new(text.finish())),
    ])
    .unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        &tmp,
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let first_fragment = dataset.fragments()[0].id as u32;
    let updated = UpdateBuilder::new(Arc::new(dataset))
        .update_where("id = 0")
        .unwrap()
        .set("id", "0")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let mut dataset = updated.new_dataset.as_ref().clone();
    let fragment_ids: Vec<u32> = dataset.fragments().iter().map(|f| f.id as u32).collect();
    assert_eq!(fragment_ids.len(), 2);
    let moved_fragment = *fragment_ids
        .iter()
        .find(|&&id| id != first_fragment)
        .unwrap();
    let moved_address = u64::from(RowAddress::new_from_parts(moved_fragment, 0));
    let peer_address = u64::from(RowAddress::new_from_parts(first_fragment, 1));
    assert!(moved_address > peer_address);

    let granularity = DocumentGranularity::ListElement;
    let params = InvertedIndexParams::default()
        .document_granularity(granularity)
        .num_workers(1);
    let mut staged = Vec::new();
    for &fragment_id in &fragment_ids {
        staged.push(
            dataset
                .create_index_builder(&["text"], IndexType::Inverted, &params)
                .name("text_idx".into())
                .fragments(vec![fragment_id])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    let segment = crate::utils::test::two_partition_fts_segment(&dataset, &staged[0], &staged[1])
        .await
        .unwrap();
    let uuid = segment.uuid;
    dataset
        .commit_existing_index_segments("text_idx", "text", vec![segment])
        .await
        .unwrap();
    let dataset = Arc::new(dataset);
    let segments = load_segments(&dataset, "text", granularity)
        .await
        .unwrap()
        .unwrap();
    let index =
        open_inverted_index_partitions(&dataset, "text", &uuid, None, &NoOpMetricsCollector)
            .await
            .unwrap();
    let partitions = index.partition_ids();
    assert_eq!(partitions.len(), 2);
    let query = MatchQuery::new("quick".into())
        .with_column(Some("text".into()))
        .with_fuzziness(Some(0))
        .with_document_granularity(granularity);
    let make_plan = || {
        MatchQueryExec::new_with_segments(
            dataset.clone(),
            query.clone(),
            FtsSearchParams::default().with_limit(Some(2)),
            PreFilterSource::None,
            segments.clone(),
        )
        .unwrap()
        .with_stable_row_id_tiebreak()
    };
    let cached_fragments = || async {
        let mut cached = Vec::new();
        for fragment in dataset.fragments().iter() {
            let key = RowIdSequenceKey {
                fragment_id: fragment.id,
                row_id_meta: fragment.row_id_meta.as_ref().unwrap(),
                lineage_file: fragment.row_lineage_file(ROW_ID_FIELD_ID).unwrap(),
            };
            if dataset
                .table_state
                .metadata_cache
                .get_with_key(&key)
                .await
                .is_some()
            {
                cached.push(fragment.id as u32);
            }
        }
        cached
    };
    let mut searched = Vec::new();
    for partition in partitions {
        dataset.table_state.metadata_cache.clear().await;
        assert!(cached_fragments().await.is_empty());
        let exec = make_plan()
            .with_segment_partition_scopes(BTreeMap::from([(uuid, vec![partition])]))
            .unwrap();
        let hits = run_exec(Arc::new(exec)).await.unwrap();
        assert_eq!(hits.len(), 2);
        let fragment = RowAddress::from(hits[0].0).fragment_id();
        assert!(
            hits.iter()
                .all(|&(addr, _)| RowAddress::from(addr).fragment_id() == fragment)
        );
        assert_eq!(cached_fragments().await, [fragment]);
        searched.push(fragment);
    }
    searched.sort_unstable();
    assert_eq!(searched, [first_fragment, moved_fragment]);

    let mask = RowAddrMask::from_block(RowAddrTreeMap::from_iter([0u64]));
    let scoped = make_plan().with_external_mask(Some(Arc::new(mask)));
    let hits = run_exec(Arc::new(scoped)).await.unwrap();
    assert_eq!(
        hits.iter().map(|&(addr, _)| addr).collect::<Vec<_>>(),
        [peer_address; 2]
    );

    let plan = Arc::new(make_plan());
    let schema = fts_schema(granularity, FtsIdentityDomain::RowAddr);
    assert_eq!(plan.schema(), schema);
    let hits = collect(plan, Arc::new(TaskContext::default()))
        .await
        .unwrap();
    let batch = arrow_select::concat::concat_batches(&schema, &hits).unwrap();
    assert_eq!(
        batch[ROW_ADDR]
            .as_primitive::<UInt64Type>()
            .values()
            .as_ref(),
        &[moved_address; 2]
    );
    let coordinates = batch[DOC_INDEX_COL].as_list::<i32>();
    for (index, expected) in [0, 2].into_iter().enumerate() {
        let coordinate = coordinates.value(index);
        assert_eq!(
            coordinate
                .as_primitive::<arrow_array::types::UInt32Type>()
                .values()
                .as_ref(),
            &[expected]
        );
    }
}

fn merge_partition_results(
    per_scope: Vec<Vec<(u64, f32)>>,
    limit: Option<usize>,
) -> Vec<(u64, f32)> {
    let mut all: Vec<(u64, f32)> = per_scope.into_iter().flatten().collect();
    sort_final_order(&mut all);
    if let Some(limit) = limit {
        all.truncate(limit);
    }
    all
}

async fn build_multi_partition_dataset(
    uri: &str,
    num_rows: usize,
    enable_stable_row_ids: bool,
    texts: impl Fn(usize) -> String,
) -> (Arc<Dataset>, IndexMetadata, Vec<u64>) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, false),
    ]));
    let batch_size = 512;
    let mut batches = Vec::new();
    for start in (0..num_rows).step_by(batch_size) {
        let end = (start + batch_size).min(num_rows);
        let ids: Vec<i32> = (start..end).map(|i| i as i32).collect();
        let text_vals: Vec<String> = (start..end).map(&texts).collect();
        batches.push(Ok(RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(StringArray::from(text_vals)),
            ],
        )
        .unwrap()));
    }
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(batches, schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: 512,
            enable_stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let params = InvertedIndexParams::default()
        .with_position(true)
        .stem(false)
        .remove_stop_words(false)
        .num_workers(4)
        .memory_limit_mb(1);
    dataset
        .create_index(&["text"], IndexType::Inverted, None, &params, true)
        .await
        .unwrap();

    let segments = load_segments(&dataset, "text", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(segments.len(), 1);
    let segment = segments[0].clone();
    let full = open_inverted_index_partitions(
        &dataset,
        "text",
        &segment.uuid,
        None,
        &NoOpMetricsCollector,
    )
    .await
    .unwrap();
    let part_ids = full.partition_ids();
    assert!(
        part_ids.len() >= 2,
        "expected >=2 postings partitions, got {part_ids:?}"
    );
    (Arc::new(dataset), segment, part_ids)
}

#[tokio::test]
async fn test_partition_scope_validation_and_preservation() {
    let tmp = TempStrDir::default();
    let (dataset, segment, part_ids) = build_multi_partition_dataset(&tmp, 2_000, true, |i| {
        format!("quick brown fox doc_{i} padding_word_{}", i % 97)
    })
    .await;

    let match_q = MatchQuery::new("quick".to_string())
        .with_column(Some("text".to_string()))
        .with_fuzziness(Some(0))
        .with_document_granularity(DocumentGranularity::Row);
    let phrase_q = PhraseQuery::new("quick brown".to_string())
        .with_column(Some("text".to_string()))
        .with_document_granularity(DocumentGranularity::Row);
    let compound_q = FtsQuery::Match(match_q.clone());
    let params = FtsSearchParams::default().with_limit(Some(10));

    // AllCommitted rejects partition scopes.
    let all_match = MatchQueryExec::new(
        dataset.clone(),
        match_q.clone(),
        params.clone(),
        PreFilterSource::None,
    )
    .unwrap();
    let mut scope = BTreeMap::new();
    scope.insert(segment.uuid, vec![part_ids[0]]);
    assert!(
        all_match
            .with_segment_partition_scopes(scope.clone())
            .is_err()
    );

    // Unknown segment UUID is rejected.
    let mut unknown = BTreeMap::new();
    unknown.insert(Uuid::new_v4(), vec![part_ids[0]]);
    assert!(
        MatchQueryExec::new_with_segment_uuids(
            dataset.clone(),
            match_q.clone(),
            params.clone(),
            PreFilterSource::None,
            vec![segment.uuid],
        )
        .unwrap()
        .with_segment_partition_scopes(unknown)
        .is_err()
    );

    // Empty partition list is rejected.
    let mut empty_list = BTreeMap::new();
    empty_list.insert(segment.uuid, vec![]);
    assert!(
        PhraseQueryExec::new_with_segment_uuids(
            dataset.clone(),
            phrase_q.clone(),
            params.clone(),
            PreFilterSource::None,
            vec![segment.uuid],
        )
        .unwrap()
        .with_segment_partition_scopes(empty_list)
        .is_err()
    );

    // Deduplicates and sorts IDs, preserved across with_limit / with_new_children; empty clears.
    let mut dup_scope = BTreeMap::new();
    dup_scope.insert(segment.uuid, vec![part_ids[1], part_ids[0], part_ids[1]]);
    let scoped = MatchQueryExec::new_with_segment_uuids(
        dataset.clone(),
        match_q.clone(),
        params.clone(),
        PreFilterSource::None,
        vec![segment.uuid],
    )
    .unwrap()
    .with_segment_partition_scopes(dup_scope)
    .unwrap();
    let expected_ids = vec![part_ids[0], part_ids[1]];
    assert_eq!(
        scoped
            .segment_partition_scopes()
            .unwrap()
            .get(&segment.uuid),
        Some(&expected_ids)
    );
    let widened = scoped.with_limit(50);
    assert_eq!(
        widened
            .segment_partition_scopes()
            .unwrap()
            .get(&segment.uuid),
        Some(&expected_ids)
    );
    let cleared = widened
        .with_segment_partition_scopes(BTreeMap::new())
        .unwrap();
    assert!(cleared.segment_partition_scopes().is_none());

    // Compound and Phrase preserve partition_scopes across with_limit.
    let scoped_phrase = PhraseQueryExec::new_with_segments(
        dataset.clone(),
        phrase_q,
        params.clone(),
        PreFilterSource::None,
        vec![segment.clone()],
    )
    .unwrap()
    .with_segment_partition_scopes(scope.clone())
    .unwrap();
    assert_eq!(
        scoped_phrase.with_limit(20).segment_partition_scopes(),
        Some(&scope)
    );
    let scoped_compound = CompoundQueryExec::new_with_segments(
        dataset.clone(),
        compound_q,
        params,
        PreFilterSource::None,
        vec![segment.clone()],
    )
    .with_segment_partition_scopes(scope.clone())
    .unwrap();
    assert_eq!(
        scoped_compound.with_limit(20).segment_partition_scopes(),
        Some(&scope)
    );

    // Cache isolation: opening a partition subset must not poison whole-segment cache.
    let partial = open_inverted_index_partitions(
        &dataset,
        "text",
        &segment.uuid,
        Some(&[part_ids[0]]),
        &NoOpMetricsCollector,
    )
    .await
    .unwrap();
    assert_eq!(partial.partition_ids(), vec![part_ids[0]]);
    let whole = open_inverted_index_partitions(
        &dataset,
        "text",
        &segment.uuid,
        None,
        &NoOpMetricsCollector,
    )
    .await
    .unwrap();
    assert_eq!(whole.partition_ids(), part_ids);
}

#[tokio::test]
async fn test_partition_scope_rejects_replaced_index_exact_resolved() {
    let tmp = TempStrDir::default();
    let (dataset, old_segment, part_ids) = build_multi_partition_dataset(&tmp, 2_000, true, |i| {
        format!("alpha beta gamma doc_{i} word_{}", i % 53)
    })
    .await;

    // Replace the FTS index with a new UUID.
    let mut updated = (*dataset).clone();
    let params = ScalarInvertedIndexParams::default()
        .with_position(true)
        .num_workers(4)
        .memory_limit_mb(1);
    updated
        .create_index(&["text"], IndexType::Inverted, None, &params, true)
        .await
        .unwrap();
    let updated = Arc::new(updated);
    let new_segments = load_segments(&updated, "text", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    assert_ne!(new_segments[0].uuid, old_segment.uuid);

    // Direct partition opener rejects the replaced UUID.
    assert!(
        open_inverted_index_partitions(
            &updated,
            "text",
            &old_segment.uuid,
            Some(&[part_ids[0]]),
            &NoOpMetricsCollector,
        )
        .await
        .is_err()
    );

    // ExactResolved with stale metadata + partition_scopes is rejected by Match, Phrase, Compound.
    let mut stale_scope = BTreeMap::new();
    stale_scope.insert(old_segment.uuid, vec![part_ids[0]]);
    let search_params = FtsSearchParams::default().with_limit(Some(10));

    let stale_match = Arc::new(
        MatchQueryExec::new_with_segments(
            updated.clone(),
            MatchQuery::new("alpha".to_string())
                .with_column(Some("text".to_string()))
                .with_fuzziness(Some(0))
                .with_document_granularity(DocumentGranularity::Row),
            search_params.clone(),
            PreFilterSource::None,
            vec![old_segment.clone()],
        )
        .unwrap()
        .with_segment_partition_scopes(stale_scope.clone())
        .unwrap(),
    );
    assert!(run_exec(stale_match).await.is_err());

    let stale_phrase = Arc::new(
        PhraseQueryExec::new_with_segments(
            updated.clone(),
            PhraseQuery::new("alpha beta".to_string())
                .with_column(Some("text".to_string()))
                .with_document_granularity(DocumentGranularity::Row),
            search_params.clone(),
            PreFilterSource::None,
            vec![old_segment.clone()],
        )
        .unwrap()
        .with_segment_partition_scopes(stale_scope.clone())
        .unwrap(),
    );
    assert!(run_exec(stale_phrase).await.is_err());

    let stale_compound = Arc::new(
        CompoundQueryExec::new_with_segments(
            updated,
            FtsQuery::Match(
                MatchQuery::new("alpha".to_string())
                    .with_column(Some("text".to_string()))
                    .with_fuzziness(Some(0))
                    .with_document_granularity(DocumentGranularity::Row),
            ),
            search_params,
            PreFilterSource::None,
            vec![old_segment],
        )
        .with_segment_partition_scopes(stale_scope)
        .unwrap(),
    );
    assert!(run_exec(stale_compound).await.is_err());
}

/// Stable-row-ID v4 single multi-partition segment where `_rowaddr` and `_rowid` are reversed
/// across fragments (via updates that move low `_rowid` rows to high `_rowaddr` fragments) and
/// >128 documents tie at the cutoff score:
/// verifies exact parity against the unbounded `(final_score DESC, _rowid ASC)` oracle for
/// Match (boost=1.0, boost=0.0, unordered_results=true/false), Phrase, and Compound across
/// top-k and multi-page pagination.
#[tokio::test]
async fn test_partition_scope_stable_row_id_v4_tie_pagination_and_boost_zero() {
    let tmp = TempStrDir::default();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, false),
    ]));

    // Write 2400 rows so we have low _rowids (0..400) in fragment 0 and higher _rowids in later
    // fragments. Then update rows 0..350 via merge_insert so those lowest stable `_rowid`s move to
    // the HIGHEST physical `_rowaddr`s — strictly reversing `_rowaddr` vs `_rowid` order!
    let mut batches = Vec::new();
    for start in (0..2_400_usize).step_by(400) {
        let end = (start + 400).min(2_400);
        let ids: Vec<i32> = (start..end).map(|i| i as i32).collect();
        let texts: Vec<String> = (start..end)
            .map(|i| {
                // Give rows 0..600 identical equal-score text for "tiephrase alpha", and give
                // varying lengths for "varyterm" (so raw BM25 scores differ, while boost=0.0
                // collapses all final scores to 0.0!).
                if i < 600 {
                    let extra = " pad".repeat((i % 7) + 1);
                    format!("tiephrase alpha omega_common{extra}")
                } else {
                    format!("other_doc_{i} filler_{} noise_{}", i % 101, i % 59)
                }
            })
            .collect();
        batches.push(Ok(RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(StringArray::from(texts)),
            ],
        )
        .unwrap()));
    }
    let dataset = Dataset::write(
        RecordBatchIterator::new(batches, schema.clone()),
        &tmp,
        Some(WriteParams {
            max_rows_per_file: 400,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Update rows 350..600 FIRST so they move to an intermediate fragment with short "varyterm"
    // text (higher raw BM25) and higher stable `_rowid`.
    let update2_ids: Vec<i32> = (350..600).collect();
    let update2_texts: Vec<String> = (350..600)
        .map(|_| "tiephrase alpha varyterm".to_string())
        .collect();
    let update2_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(update2_ids)),
            Arc::new(StringArray::from(update2_texts)),
        ],
    )
    .unwrap();
    let mut merge2 =
        MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".to_string()]).unwrap();
    merge2
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll);
    let (new_ds, _) = merge2
        .try_build()
        .unwrap()
        .execute_reader(Box::new(RecordBatchIterator::new(
            vec![Ok(update2_batch)],
            schema.clone(),
        )))
        .await
        .unwrap();
    let dataset = (*new_ds).clone();

    // Update the first 350 rows (lowest stable `_rowid`s) SECOND so they relocate to the HIGHEST
    // fragment (highest physical `_rowaddr`s), strictly reversing `_rowaddr` vs `_rowid` order,
    // while giving them longer text for "varyterm" (so they have LOWER raw BM25 on "varyterm",
    // sitting past raw rank 129, yet MUST win when `boost == 0.0`!).
    let update_ids: Vec<i32> = (0..350).collect();
    let update_texts: Vec<String> = (0..350)
        .map(|i| {
            let vary_pad = " zpad".repeat(12 + (i % 5));
            format!("tiephrase alpha varyterm{vary_pad}")
        })
        .collect();
    let update_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(update_ids)),
            Arc::new(StringArray::from(update_texts)),
        ],
    )
    .unwrap();
    let mut merge = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".to_string()]).unwrap();
    merge
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll);
    let (new_ds, _) = merge
        .try_build()
        .unwrap()
        .execute_reader(Box::new(RecordBatchIterator::new(
            vec![Ok(update_batch)],
            schema,
        )))
        .await
        .unwrap();
    let mut dataset = (*new_ds).clone();

    // Verify `_rowaddr` and `_rowid` are reversed between id=0 and id=599.
    let check_batch = dataset
        .scan()
        .filter("id IN (0, 599)")
        .unwrap()
        .with_row_id()
        .with_row_address()
        .project(&["id"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let id_col = check_batch
        .column_by_name("id")
        .unwrap()
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap();
    let rid_col = check_batch
        .column_by_name(ROW_ID)
        .unwrap()
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap();
    let addr_col = check_batch
        .column_by_name(ROW_ADDR)
        .unwrap()
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap();
    let mut pairs = BTreeMap::new();
    for r in 0..check_batch.num_rows() {
        pairs.insert(id_col.value(r), (rid_col.value(r), addr_col.value(r)));
    }
    assert!(
        pairs[&0].0 < pairs[&599].0,
        "id=0 should have smaller _rowid"
    );
    assert!(
        pairs[&0].1 > pairs[&599].1,
        "id=0 should have strictly higher _rowaddr than id=599 (got {:?} vs {:?})",
        pairs[&0].1,
        pairs[&599].1
    );

    // Build a multi-partition v4 FTS index (single segment).
    let index_params = InvertedIndexParams::default()
        .with_position(true)
        .stem(false)
        .remove_stop_words(false)
        .num_workers(4)
        .memory_limit_mb(1);
    dataset
        .create_index(&["text"], IndexType::Inverted, None, &index_params, true)
        .await
        .unwrap();
    let dataset = Arc::new(dataset);
    let segments = load_segments(&dataset, "text", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(segments.len(), 1);
    let segment = segments[0].clone();
    assert!(
        segment.index_version >= INVERTED_ROW_ADDR_DOMAIN_VERSION as i32,
        "expected v4 address-domain segment, got {}",
        segment.index_version
    );

    let full_idx = open_inverted_index_partitions(
        &dataset,
        "text",
        &segment.uuid,
        None,
        &NoOpMetricsCollector,
    )
    .await
    .unwrap();
    let part_ids = full_idx.partition_ids();
    assert!(part_ids.len() >= 2);
    // Split partitions into 2 disjoint scopes (simulating 2 PEs).
    let mid = part_ids.len() / 2;
    let scope_groups = vec![part_ids[..mid].to_vec(), part_ids[mid..].to_vec()];

    // Helper: build global BM25 scorer from full index for given query terms.
    let global_scorer = |terms: &str| {
        let full_idx = full_idx.clone();
        let terms = terms.to_string();
        async move {
            let mut tok = full_idx.tokenizer();
            let tokens = try_collect_query_tokens(&terms, &mut tok).unwrap();
            Arc::new(
                build_global_bm25_scorer(&[full_idx], &tokens, &FtsSearchParams::default(), None)
                    .await
                    .unwrap(),
            )
        }
    };

    // 1. Match (boost=1.0 and boost=0.0, unordered_results=false and true) across pagination cutoffs.
    for (terms, boost) in [("tiephrase", 1.0_f32), ("varyterm", 0.0_f32)] {
        let scorer = global_scorer(terms).await;
        let query = MatchQuery::new(terms.to_string())
            .with_column(Some("text".to_string()))
            .with_boost(boost)
            .with_fuzziness(Some(0))
            .with_document_granularity(DocumentGranularity::Row);

        // Unbounded oracle sorted by (final_score DESC, _rowid ASC).
        let unbounded_exec = Arc::new(
            MatchQueryExec::new_with_segments(
                dataset.clone(),
                query.clone(),
                FtsSearchParams::default().with_limit(None),
                PreFilterSource::None,
                vec![segment.clone()],
            )
            .unwrap()
            .with_base_scorer(scorer.clone()),
        );
        let mut oracle = run_exec(unbounded_exec).await.unwrap();
        sort_final_order(&mut oracle);
        assert!(oracle.len() >= 350, "expected large tie set for {terms}");

        for unordered in [false, true] {
            for limit in [1_usize, 10, 50, 140, 260] {
                let mut per_scope = Vec::new();
                for group in &scope_groups {
                    let mut scopes = BTreeMap::new();
                    scopes.insert(segment.uuid, group.clone());
                    let exec = MatchQueryExec::new_with_segments(
                        dataset.clone(),
                        query.clone(),
                        FtsSearchParams::default().with_limit(Some(limit)),
                        PreFilterSource::None,
                        vec![segment.clone()],
                    )
                    .unwrap()
                    .with_segment_partition_scopes(scopes)
                    .unwrap()
                    .with_base_scorer(scorer.clone());
                    let exec = if unordered {
                        exec.with_unordered_results()
                    } else {
                        exec
                    };
                    per_scope.push(run_exec(Arc::new(exec)).await.unwrap());
                }
                let merged = merge_partition_results(per_scope, Some(limit));
                assert_eq!(
                    merged,
                    oracle[..limit].to_vec(),
                    "Match parity failed for terms={terms}, boost={boost}, unordered={unordered}, limit={limit}"
                );
            }
        }
    }

    // 2. Phrase (slop=0) across pagination cutoffs.
    {
        let scorer = global_scorer("tiephrase alpha").await;
        let query = PhraseQuery::new("tiephrase alpha".to_string())
            .with_column(Some("text".to_string()))
            .with_slop(0)
            .with_document_granularity(DocumentGranularity::Row);
        let unbounded = Arc::new(
            PhraseQueryExec::new_with_segments(
                dataset.clone(),
                query.clone(),
                FtsSearchParams::default().with_limit(None),
                PreFilterSource::None,
                vec![segment.clone()],
            )
            .unwrap()
            .with_base_scorer(scorer.clone()),
        );
        let mut oracle = run_exec(unbounded).await.unwrap();
        sort_final_order(&mut oracle);
        assert!(oracle.len() >= 350);

        for limit in [5_usize, 30, 145] {
            let mut per_scope = Vec::new();
            for group in &scope_groups {
                let mut scopes = BTreeMap::new();
                scopes.insert(segment.uuid, group.clone());
                let exec = PhraseQueryExec::new_with_segments(
                    dataset.clone(),
                    query.clone(),
                    FtsSearchParams::default().with_limit(Some(limit)),
                    PreFilterSource::None,
                    vec![segment.clone()],
                )
                .unwrap()
                .with_segment_partition_scopes(scopes)
                .unwrap()
                .with_base_scorer(scorer.clone());
                per_scope.push(run_exec(Arc::new(exec)).await.unwrap());
            }
            let merged = merge_partition_results(per_scope, Some(limit));
            assert_eq!(
                merged,
                oracle[..limit].to_vec(),
                "Phrase parity limit={limit}"
            );
        }
    }

    // 3. Compound (Boolean + Boost) across pagination cutoffs.
    {
        let scorer = global_scorer("tiephrase alpha varyterm").await;
        let query = FtsQuery::Boolean(BooleanQuery::new([
            (
                Occur::Must,
                FtsQuery::Match(
                    MatchQuery::new("tiephrase".to_string())
                        .with_column(Some("text".to_string()))
                        .with_fuzziness(Some(0))
                        .with_document_granularity(DocumentGranularity::Row),
                ),
            ),
            (
                Occur::Should,
                FtsQuery::Boost(BoostQuery::new(
                    FtsQuery::Match(
                        MatchQuery::new("alpha".to_string())
                            .with_column(Some("text".to_string()))
                            .with_fuzziness(Some(0))
                            .with_document_granularity(DocumentGranularity::Row),
                    ),
                    FtsQuery::Match(
                        MatchQuery::new("varyterm".to_string())
                            .with_column(Some("text".to_string()))
                            .with_fuzziness(Some(0))
                            .with_document_granularity(DocumentGranularity::Row),
                    ),
                    Some(0.5),
                )),
            ),
        ]));
        let unbounded = Arc::new(
            CompoundQueryExec::new_with_segments(
                dataset.clone(),
                query.clone(),
                FtsSearchParams::default().with_limit(None),
                PreFilterSource::None,
                vec![segment.clone()],
            )
            .with_base_scorer(scorer.clone()),
        );
        let mut oracle = run_exec(unbounded).await.unwrap();
        sort_final_order(&mut oracle);
        assert!(oracle.len() >= 350);

        for limit in [5_usize, 30, 145] {
            let mut per_scope = Vec::new();
            for group in &scope_groups {
                let mut scopes = BTreeMap::new();
                scopes.insert(segment.uuid, group.clone());
                let exec = CompoundQueryExec::new_with_segments(
                    dataset.clone(),
                    query.clone(),
                    FtsSearchParams::default().with_limit(Some(limit)),
                    PreFilterSource::None,
                    vec![segment.clone()],
                )
                .with_segment_partition_scopes(scopes)
                .unwrap()
                .with_base_scorer(scorer.clone());
                per_scope.push(run_exec(Arc::new(exec)).await.unwrap());
            }
            let merged = merge_partition_results(per_scope, Some(limit));
            assert_eq!(
                merged,
                oracle[..limit].to_vec(),
                "Compound parity limit={limit}"
            );
        }
    }
}

/// Verifies:
/// 1. Disjoint partition BM25 stats sum exactly to the whole segment's stored corpus totals.
/// 2. Deletions and cross-segment updates/rewrites never appear as stale hits — including when a
///    worker is assigned ONLY ONE segment from a multi-segment index (where
///    `SegmentCoverage::resolve` returns `None` and `DatasetPreFilter` enforces fragment coverage).
#[tokio::test]
async fn test_partition_scope_single_segment_coverage_deletions_and_additive_stats() {
    let tmp = TempStrDir::default();
    let (dataset, seg0, part_ids) = build_multi_partition_dataset(&tmp, 3_000, true, |i| {
        if i % 10 == 0 {
            format!("target_token unique_old_{i} doc_{i} filler_{}", i % 41)
        } else {
            format!("background_word_{i} doc_{i} filler_{}", i % 37)
        }
    })
    .await;

    // Verify additive stats across disjoint partition scopes equal the whole segment's totals.
    let terms = vec!["target_token".to_string(), "filler_1".to_string()];
    let full =
        open_inverted_index_partitions(&dataset, "text", &seg0.uuid, None, &NoOpMetricsCollector)
            .await
            .unwrap();
    let (full_tokens, full_docs, full_df) = full.bm25_stats_for_terms(&terms, None).await.unwrap();
    let mut sum_tokens = 0u64;
    let mut sum_docs = 0usize;
    let mut sum_df = vec![0usize; terms.len()];
    for &part_id in &part_ids {
        let part = open_inverted_index_partitions(
            &dataset,
            "text",
            &seg0.uuid,
            Some(&[part_id]),
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
        let (pt, pd, pdf) = part.bm25_stats_for_terms(&terms, None).await.unwrap();
        sum_tokens += pt;
        sum_docs += pd;
        for (a, b) in sum_df.iter_mut().zip(pdf) {
            *a += b;
        }
    }
    assert_eq!(
        (sum_tokens, sum_docs, sum_df),
        (full_tokens, full_docs, full_df)
    );

    // Delete some matching rows and append a second fragment + second FTS segment (creating a
    // 2-segment index), then update rows that originally lived in seg0 so they move into a new
    // fragment covered by seg1 while seg0's files still contain their old postings!
    let mut ds = (*dataset).clone();
    ds.delete("id IN (0, 10, 20, 30)").await.unwrap();

    // Update id=40, 50 to remove "target_token" (moving them to a new fragment).
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, false),
    ]));
    let upd_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![40, 50, 5000])),
            Arc::new(StringArray::from(vec![
                "rewritten_without_hit",
                "rewritten_without_hit",
                "target_token brand_new_row",
            ])),
        ],
    )
    .unwrap();
    let mut merge = MergeInsertBuilder::try_new(Arc::new(ds), vec!["id".to_string()]).unwrap();
    merge
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll);
    let (ds_arc, _) = merge
        .try_build()
        .unwrap()
        .execute_reader(Box::new(RecordBatchIterator::new(
            vec![Ok(upd_batch)],
            schema,
        )))
        .await
        .unwrap();
    let mut ds = (*ds_arc).clone();
    // Incremental optimize appends a second segment covering the new fragment without merging seg0.
    ds.optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    let ds = Arc::new(ds);
    let all_segments = load_segments(&ds, "text", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    assert!(
        all_segments.len() >= 2,
        "expected >=2 segments after incremental append, got {}",
        all_segments.len()
    );
    let committed_seg0 = all_segments
        .iter()
        .find(|s| s.uuid == seg0.uuid)
        .unwrap()
        .clone();

    // Build shared scorer over all segments.
    let mut all_opened = Vec::new();
    for s in &all_segments {
        all_opened.push(
            open_inverted_index_partitions(&ds, "text", &s.uuid, None, &NoOpMetricsCollector)
                .await
                .unwrap(),
        );
    }
    let mut tok = all_opened[0].tokenizer();
    let tokens = try_collect_query_tokens("target_token", &mut tok).unwrap();
    let scorer = Arc::new(
        build_global_bm25_scorer(&all_opened, &tokens, &FtsSearchParams::default(), None)
            .await
            .unwrap(),
    );

    let match_q = MatchQuery::new("target_token".to_string())
        .with_column(Some("text".to_string()))
        .with_fuzziness(Some(0))
        .with_document_granularity(DocumentGranularity::Row);

    // Whole-index oracle.
    let mut oracle = run_exec(Arc::new(
        MatchQueryExec::new_with_segments(
            ds.clone(),
            match_q.clone(),
            FtsSearchParams::default().with_limit(None),
            PreFilterSource::None,
            all_segments.clone(),
        )
        .unwrap()
        .with_base_scorer(scorer.clone()),
    ))
    .await
    .unwrap();
    sort_final_order(&mut oracle);

    // Execute seg0 partition-by-partition as SINGLE-segment assignments (exercising
    // DatasetPreFilter when SegmentCoverage::resolve returns None) plus remaining segments whole.
    let mut combined = Vec::new();
    for &part_id in &part_ids {
        let mut scopes = BTreeMap::new();
        scopes.insert(committed_seg0.uuid, vec![part_id]);
        let exec = MatchQueryExec::new_with_segments(
            ds.clone(),
            match_q.clone(),
            FtsSearchParams::default().with_limit(None),
            PreFilterSource::None,
            vec![committed_seg0.clone()],
        )
        .unwrap()
        .with_segment_partition_scopes(scopes)
        .unwrap()
        .with_base_scorer(scorer.clone());
        combined.push(run_exec(Arc::new(exec)).await.unwrap());
    }
    for other in all_segments
        .iter()
        .filter(|s| s.uuid != committed_seg0.uuid)
    {
        let exec = MatchQueryExec::new_with_segments(
            ds.clone(),
            match_q.clone(),
            FtsSearchParams::default().with_limit(None),
            PreFilterSource::None,
            vec![other.clone()],
        )
        .unwrap()
        .with_base_scorer(scorer.clone());
        combined.push(run_exec(Arc::new(exec)).await.unwrap());
    }
    let merged = merge_partition_results(combined, None);
    assert_eq!(merged, oracle);

    // Also verify multi-segment assignment `[seg0 (partition-scoped), seg1 (whole)]` where
    // `SegmentCoverage::resolve` applies `Restriction::Fragments` per segment.
    let mut multi_combined = Vec::new();
    for (idx, &part_id) in part_ids.iter().enumerate() {
        let mut scopes = BTreeMap::new();
        scopes.insert(committed_seg0.uuid, vec![part_id]);
        let mut segs = vec![committed_seg0.clone()];
        if idx == 0 {
            for other in all_segments
                .iter()
                .filter(|s| s.uuid != committed_seg0.uuid)
            {
                segs.push(other.clone());
            }
        }
        let exec = MatchQueryExec::new_with_segments(
            ds.clone(),
            match_q.clone(),
            FtsSearchParams::default().with_limit(None),
            PreFilterSource::None,
            segs,
        )
        .unwrap()
        .with_segment_partition_scopes(scopes)
        .unwrap()
        .with_base_scorer(scorer.clone());
        multi_combined.push(run_exec(Arc::new(exec)).await.unwrap());
    }
    assert_eq!(merge_partition_results(multi_combined, None), oracle);

    // Also verify deleted/updated rows (id 0, 10, 20, 30, 40, 50) never appear in live hits.
    // The execs emit `_rowaddr`, so the oracle scan projects the same.
    let live_ids_batch = ds
        .scan()
        .filter("text LIKE '%target_token%'")
        .unwrap()
        .with_row_address()
        .project(&["id"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut expected_rids: Vec<u64> = live_ids_batch
        .column_by_name(ROW_ADDR)
        .unwrap()
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap()
        .values()
        .to_vec();
    expected_rids.sort_unstable();
    let mut got_rids: Vec<u64> = merged.iter().map(|(rid, _)| *rid).collect();
    got_rids.sort_unstable();
    assert_eq!(got_rids, expected_rids);
}

/// Physical row-ID table with deferred-remap compaction (creating an unflagged V0 FRI!) +
/// fuzzy `with_prepared_query` / `with_prepared_match` over partition scopes (and rejection of
/// scorer-only fuzzy override when partition-scoped).
#[tokio::test]
async fn test_partition_scope_physical_fri_remap_and_prepared_fuzzy() {
    let tmp = TempStrDir::default();
    let (dataset, segment, part_ids) =
        build_multi_partition_dataset(&tmp, 2_000, false, |i| match i % 5 {
            0 => format!("zephyr quantum doc_{i} tail_{}", i % 43),
            1 => format!("zephir quantum doc_{i} tail_{}", i % 43),
            _ => format!("ordinary text doc_{i} tail_{}", i % 67),
        })
        .await;

    // Compact with defer_index_remap=true to create V0 FRI on physical row IDs!
    let mut ds = (*dataset).clone();
    ds.delete("id < 100").await.unwrap();
    let _metrics = compact_files(
        &mut ds,
        CompactionOptions {
            target_rows_per_fragment: 10_000,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let ds = Arc::new(ds);
    let segments = load_segments(&ds, "text", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    let seg = segments
        .iter()
        .find(|s| s.uuid == segment.uuid)
        .unwrap()
        .clone();

    let full = open_inverted_index_partitions(&ds, "text", &seg.uuid, None, &NoOpMetricsCollector)
        .await
        .unwrap();
    let mut tok = full.tokenizer();
    let tokens = try_collect_query_tokens("zephyr", &mut tok).unwrap();
    let exact_scorer = Arc::new(
        build_global_bm25_scorer(
            std::slice::from_ref(&full),
            &tokens,
            &FtsSearchParams::default(),
            None,
        )
        .await
        .unwrap(),
    );

    // 1. Exact Match parity under active V0 FRI remapping.
    let exact_q = MatchQuery::new("zephyr".to_string())
        .with_column(Some("text".to_string()))
        .with_fuzziness(Some(0))
        .with_document_granularity(DocumentGranularity::Row);
    let mut oracle = run_exec(Arc::new(
        MatchQueryExec::new_with_segments(
            ds.clone(),
            exact_q.clone(),
            FtsSearchParams::default().with_limit(None),
            PreFilterSource::None,
            vec![seg.clone()],
        )
        .unwrap()
        .with_base_scorer(exact_scorer.clone()),
    ))
    .await
    .unwrap();
    sort_final_order(&mut oracle);
    assert!(!oracle.is_empty());

    let mut per_part = Vec::new();
    for &part_id in &part_ids {
        let mut scopes = BTreeMap::new();
        scopes.insert(seg.uuid, vec![part_id]);
        let exec = MatchQueryExec::new_with_segments(
            ds.clone(),
            exact_q.clone(),
            FtsSearchParams::default().with_limit(None),
            PreFilterSource::None,
            vec![seg.clone()],
        )
        .unwrap()
        .with_segment_partition_scopes(scopes)
        .unwrap()
        .with_base_scorer(exact_scorer.clone());
        per_part.push(run_exec(Arc::new(exec)).await.unwrap());
    }
    let merged = merge_partition_results(per_part, None);
    assert_eq!(merged, oracle, "V0 FRI partition-scoped parity failed");

    // Verify all returned row addresses are valid post-compaction live rows.
    let scan_batch = ds
        .scan()
        .filter("text LIKE '%zephyr%'")
        .unwrap()
        .with_row_id()
        .project(&["id"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut live_rids: Vec<u64> = scan_batch
        .column_by_name(ROW_ID)
        .unwrap()
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap()
        .values()
        .to_vec();
    live_rids.sort_unstable();
    let mut got_rids: Vec<u64> = merged.iter().map(|(rid, _)| *rid).collect();
    got_rids.sort_unstable();
    assert_eq!(got_rids, live_rids);
    let _ = RowAddress::from(got_rids[0]);

    // 2. Fuzzy Match with prepared_query works over partition scopes; scorer-only fuzzy is rejected.
    let fuzzy_q = MatchQuery::new("zephyr".to_string())
        .with_column(Some("text".to_string()))
        .with_fuzziness(Some(1))
        .with_max_expansions(10)
        .with_operator(Operator::And)
        .with_document_granularity(DocumentGranularity::Row);
    let fuzzy_params = FtsSearchParams::default()
        .with_fuzziness(Some(1))
        .with_max_expansions(10)
        .with_limit(None);
    let prepared = Arc::new(
        prepare_bm25_query_with_operator(&[full], tokens, &fuzzy_params, Operator::And, None, None)
            .await
            .unwrap(),
    );

    // Scorer-only fuzzy override MUST be rejected when partition-scoped (covers_all_committed=false).
    let mut single_scope = BTreeMap::new();
    single_scope.insert(seg.uuid, vec![part_ids[0]]);
    let bad_fuzzy = Arc::new(
        MatchQueryExec::new_with_segments(
            ds.clone(),
            fuzzy_q.clone(),
            fuzzy_params.clone(),
            PreFilterSource::None,
            vec![seg.clone()],
        )
        .unwrap()
        .with_segment_partition_scopes(single_scope)
        .unwrap()
        .with_base_scorer(Arc::new(MemBM25Scorer::new(100, 10, Default::default()))),
    );
    assert!(
        run_exec(bad_fuzzy).await.is_err(),
        "fuzzy MatchQueryExec with partition_scopes + base_scorer only must be rejected"
    );

    // Prepared fuzzy query succeeds with exact parity across partitions.
    let mut fuzzy_oracle = run_exec(Arc::new(
        MatchQueryExec::new_with_segments(
            ds.clone(),
            fuzzy_q.clone(),
            fuzzy_params.clone(),
            PreFilterSource::None,
            vec![seg.clone()],
        )
        .unwrap()
        .with_prepared_query(prepared.clone()),
    ))
    .await
    .unwrap();
    sort_final_order(&mut fuzzy_oracle);
    assert!(!fuzzy_oracle.is_empty());

    let mut fuzzy_parts = Vec::new();
    for &part_id in &part_ids {
        let mut scopes = BTreeMap::new();
        scopes.insert(seg.uuid, vec![part_id]);
        let exec = MatchQueryExec::new_with_segments(
            ds.clone(),
            fuzzy_q.clone(),
            fuzzy_params.clone(),
            PreFilterSource::None,
            vec![seg.clone()],
        )
        .unwrap()
        .with_segment_partition_scopes(scopes)
        .unwrap()
        .with_prepared_query(prepared.clone());
        fuzzy_parts.push(run_exec(Arc::new(exec)).await.unwrap());
    }
    assert_eq!(merge_partition_results(fuzzy_parts, None), fuzzy_oracle);

    // Compound prepared_match also matches fuzzy oracle.
    let mut compound_fuzzy_parts = Vec::new();
    for &part_id in &part_ids {
        let mut scopes = BTreeMap::new();
        scopes.insert(seg.uuid, vec![part_id]);
        let exec = CompoundQueryExec::new_with_segments(
            ds.clone(),
            FtsQuery::Match(fuzzy_q.clone()),
            fuzzy_params.clone(),
            PreFilterSource::None,
            vec![seg.clone()],
        )
        .with_segment_partition_scopes(scopes)
        .unwrap()
        .with_prepared_match(prepared.clone());
        compound_fuzzy_parts.push(run_exec(Arc::new(exec)).await.unwrap());
    }
    assert_eq!(
        merge_partition_results(compound_fuzzy_parts, None),
        fuzzy_oracle
    );
}

/// Multi-segment legacy row-id-domain multi-partition FTS index on a stable-row-ID table
/// (explicitly exercising `SegmentCoverage` `Restriction::LiveRowIds` across two legacy segments
/// after deletes and cross-fragment updates) followed by `optimize_indices` migrating to v4
/// address-domain, verifying partition-scoped parity against both whole-index oracle and live scan.
#[tokio::test]
async fn test_partition_scope_legacy_row_id_segment_and_migration_to_v4() {
    use crate::index::segment_coverage::{SegmentCoverage, SegmentRowDomain};

    let tmp = TempStrDir::default();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, false),
    ]));
    // Build a 2-fragment table with stable row IDs, create 2 multi-partition FTS segments
    // (one per fragment), rewrite both segments' docs files to store translated stable `_rowid`s
    // under the pre-migration legacy row-id domain, and commit them as a 2-segment legacy index.
    let make_batch = |range: std::ops::Range<i32>| {
        let ids: Vec<i32> = range.clone().collect();
        let texts: Vec<String> = range
            .map(|i| {
                if i % 8 == 0 {
                    format!("legacy_hit common_term doc_{i} pad_{}", i % 53)
                } else {
                    format!("background_doc_{i} pad_{}", i % 71)
                }
            })
            .collect();
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(StringArray::from(texts)),
            ],
        )
        .unwrap()
    };
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(make_batch(0..2_000))], schema.clone()),
        &tmp,
        Some(WriteParams {
            max_rows_per_file: 2_000,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let params = InvertedIndexParams::default()
        .with_position(true)
        .stem(false)
        .remove_stop_words(false)
        .num_workers(4)
        .memory_limit_mb(1);
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_idx".into()),
            &params,
            true,
        )
        .await
        .unwrap();

    // Append fragment 1 and create a second segment via incremental append optimize.
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(make_batch(2_000..4_000))], schema.clone()),
        &tmp,
        Some(WriteParams {
            mode: WriteMode::Append,
            max_rows_per_file: 2_000,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    assert_eq!(dataset.fragments().len(), 2);

    // Rewrite both committed v4 segments into genuine legacy row-id-domain segments whose
    // docs files store true stable `_rowid`s (translated from `_rowaddr`).
    let v4_initial = load_segments(&dataset, "text", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(v4_initial.len(), 2);
    let addr_to_rowid = crate::dataset::rowids::live_row_addr_to_row_id_lookup(
        &dataset,
        dataset.fragments().iter().map(|f| f.id as u32),
    )
    .await
    .unwrap();
    let mut legacy_segs = Vec::with_capacity(2);
    for seg in v4_initial {
        use lance_core::cache::LanceCache;
        use lance_index::scalar::IndexStore;
        use lance_index::scalar::inverted::METADATA_FILE;
        use lance_index::scalar::inverted::builder::doc_file_path;
        use lance_index::scalar::lance_format::LanceIndexStore;

        let store = LanceIndexStore::new(
            dataset.table_state.storage.clone(),
            dataset.indices_dir().join(seg.uuid.to_string()),
            Arc::new(LanceCache::no_cache()),
        );
        let meta_reader = store.open_index_file(METADATA_FILE).await.unwrap();
        let parts: Vec<u64> =
            serde_json::from_str(meta_reader.schema().metadata.get("partitions").unwrap()).unwrap();
        for part in parts {
            let path = doc_file_path(part);
            let reader = store.open_index_file(&path).await.unwrap();
            let batch = reader.read_range(0..reader.num_rows(), None).await.unwrap();
            let mut fields = Vec::with_capacity(batch.num_columns());
            let mut cols: Vec<arrow_array::ArrayRef> = Vec::with_capacity(batch.num_columns());
            for (idx, field) in batch.schema().fields().iter().enumerate() {
                if field.name() == ROW_ADDR {
                    let addrs = batch
                        .column(idx)
                        .as_any()
                        .downcast_ref::<UInt64Array>()
                        .unwrap();
                    let rids: UInt64Array = addrs
                        .values()
                        .iter()
                        .map(|&addr| addr_to_rowid(addr).expect("live row addr"))
                        .collect();
                    fields.push(Arc::new(Field::new(
                        ROW_ID,
                        DataType::UInt64,
                        field.is_nullable(),
                    )));
                    cols.push(Arc::new(rids));
                } else {
                    fields.push(field.clone());
                    cols.push(batch.column(idx).clone());
                }
            }
            let new_schema = Arc::new(Schema::new(fields));
            let rewritten = RecordBatch::try_new(new_schema.clone(), cols).unwrap();
            let mut writer = store.new_index_file(&path, new_schema).await.unwrap();
            writer.write_record_batch(rewritten).await.unwrap();
            writer
                .finish_with_metadata(reader.schema().metadata.clone())
                .await
                .unwrap();
        }
        let legacy = crate::utils::test::as_legacy_row_id_fts_segment(&dataset, seg)
            .await
            .unwrap();
        legacy_segs.push(legacy);
    }
    dataset.drop_index("text_idx").await.unwrap();
    dataset
        .commit_existing_index_segments("text_idx", "text", legacy_segs)
        .await
        .unwrap();
    // Reopen with a clean session cache so no pre-rewrite v4 handles remain cached.
    let mut dataset = Dataset::open(&tmp).await.unwrap();
    assert!(dataset.manifest.uses_stable_row_ids());
    dataset
        .delete("id IN (0, 8, 16, 2000, 2008)")
        .await
        .unwrap();

    let upd_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![24, 32])),
            Arc::new(StringArray::from(vec![
                "rewritten_without_match",
                "rewritten_without_match",
            ])),
        ],
    )
    .unwrap();
    let mut merge = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".to_string()]).unwrap();
    merge
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::InsertAll);
    let (ds_legacy, _) = merge
        .try_build()
        .unwrap()
        .execute_reader(Box::new(RecordBatchIterator::new(
            vec![Ok(upd_batch)],
            schema.clone(),
        )))
        .await
        .unwrap();

    let legacy_segments = load_segments(&ds_legacy, "text", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(legacy_segments.len(), 2);
    assert!(
        legacy_segments
            .iter()
            .all(|seg| !seg.results_are_row_addrs())
    );
    // Explicitly verify multi-segment `SegmentCoverage::resolve` takes the `Restriction::LiveRowIds`
    // branch (returns `Some`) for these two legacy row-id-domain segments.
    let legacy_seg_refs: Vec<&IndexMetadata> = legacy_segments.iter().collect();
    assert!(
        SegmentCoverage::resolve(&ds_legacy, &legacy_seg_refs, SegmentRowDomain::RowId)
            .await
            .unwrap()
            .is_some(),
        "expected multi-segment legacy index on stable-row-ID table to activate LiveRowIds coverage"
    );

    let mut legacy_opened = Vec::new();
    for seg in &legacy_segments {
        legacy_opened.push(
            open_inverted_index_partitions(
                &ds_legacy,
                "text",
                &seg.uuid,
                None,
                &NoOpMetricsCollector,
            )
            .await
            .unwrap(),
        );
    }
    let seg0_parts = legacy_opened[0].partition_ids();
    assert!(seg0_parts.len() >= 2);
    let mut tok = legacy_opened[0].tokenizer();
    let tokens = try_collect_query_tokens("legacy_hit", &mut tok).unwrap();
    let legacy_scorer = Arc::new(
        build_global_bm25_scorer(&legacy_opened, &tokens, &FtsSearchParams::default(), None)
            .await
            .unwrap(),
    );

    let match_q = MatchQuery::new("legacy_hit".to_string())
        .with_column(Some("text".to_string()))
        .with_fuzziness(Some(0))
        .with_document_granularity(DocumentGranularity::Row);

    let mut legacy_oracle = run_exec(Arc::new(
        MatchQueryExec::new_with_segments(
            ds_legacy.clone(),
            match_q.clone(),
            FtsSearchParams::default().with_limit(None),
            PreFilterSource::None,
            legacy_segments.clone(),
        )
        .unwrap()
        .with_base_scorer(legacy_scorer.clone()),
    ))
    .await
    .unwrap();
    sort_final_order(&mut legacy_oracle);
    assert!(!legacy_oracle.is_empty());

    // Execute multi-segment partition-scoped queries (`[seg0 (scoped), seg1 (whole on shard 0)]`)
    // so `SegmentCoverage::resolve` runs with `Restriction::LiveRowIds` during scoped search!
    let mut legacy_per_part = Vec::new();
    for (idx, &part_id) in seg0_parts.iter().enumerate() {
        let mut scopes = BTreeMap::new();
        scopes.insert(legacy_segments[0].uuid, vec![part_id]);
        let segs = if idx == 0 {
            legacy_segments.clone()
        } else {
            vec![legacy_segments[0].clone()]
        };
        let exec = MatchQueryExec::new_with_segments(
            ds_legacy.clone(),
            match_q.clone(),
            FtsSearchParams::default().with_limit(None),
            PreFilterSource::None,
            segs,
        )
        .unwrap()
        .with_segment_partition_scopes(scopes)
        .unwrap()
        .with_base_scorer(legacy_scorer.clone());
        legacy_per_part.push(run_exec(Arc::new(exec)).await.unwrap());
    }
    let legacy_merged = merge_partition_results(legacy_per_part, None);
    assert_eq!(
        legacy_merged, legacy_oracle,
        "multi-segment legacy row-id-domain partition-scoped parity failed"
    );

    // Cross-check against the live table scan (proving deleted + updated rows are
    // excluded). A legacy segment stores row ids, but `translate_legacy_row_ids`
    // converts its hits before they leave the exec, so this compares addresses too.
    let live_legacy_batch = ds_legacy
        .scan()
        .filter("text LIKE '%legacy_hit%'")
        .unwrap()
        .with_row_address()
        .project(&["id"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut expected_legacy_rids: Vec<u64> = live_legacy_batch
        .column_by_name(ROW_ADDR)
        .unwrap()
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap()
        .values()
        .to_vec();
    expected_legacy_rids.sort_unstable();
    let mut got_legacy_rids: Vec<u64> = legacy_merged.iter().map(|(rid, _)| *rid).collect();
    got_legacy_rids.sort_unstable();
    assert_eq!(got_legacy_rids, expected_legacy_rids);

    // Append a new fragment and run optimize_indices -> migrates legacy segments to v4 address-domain!
    let extra_batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from((4_000..4_200).collect::<Vec<_>>())),
            Arc::new(StringArray::from(
                (4_000..4_200)
                    .map(|i| format!("legacy_hit migrated_doc_{i} pad_{}", i % 29))
                    .collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap();
    let mut ds_migrated = Dataset::write(
        RecordBatchIterator::new(vec![Ok(extra_batch)], schema),
        &tmp,
        Some(WriteParams {
            mode: WriteMode::Append,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds_migrated
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    let ds_migrated = Arc::new(ds_migrated);
    let v4_segments = load_segments(&ds_migrated, "text", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    assert!(
        v4_segments.iter().all(IndexMetadata::results_are_row_addrs),
        "optimize_indices should migrate legacy segments to v4 address-domain"
    );

    let mut v4_opened = Vec::new();
    for seg in &v4_segments {
        v4_opened.push(
            open_inverted_index_partitions(
                &ds_migrated,
                "text",
                &seg.uuid,
                None,
                &NoOpMetricsCollector,
            )
            .await
            .unwrap(),
        );
    }
    let v4_scorer = Arc::new(
        build_global_bm25_scorer(&v4_opened, &tokens, &FtsSearchParams::default(), None)
            .await
            .unwrap(),
    );
    let mut v4_oracle = run_exec(Arc::new(
        MatchQueryExec::new_with_segments(
            ds_migrated.clone(),
            match_q.clone(),
            FtsSearchParams::default().with_limit(None),
            PreFilterSource::None,
            v4_segments.clone(),
        )
        .unwrap()
        .with_base_scorer(v4_scorer.clone()),
    ))
    .await
    .unwrap();
    sort_final_order(&mut v4_oracle);
    assert_eq!(v4_oracle.len(), legacy_oracle.len() + 200);

    let mut v4_per_part = Vec::new();
    for (seg, opened) in v4_segments.iter().zip(&v4_opened) {
        let parts = opened.partition_ids();
        for &part_id in &parts {
            let mut scopes = BTreeMap::new();
            scopes.insert(seg.uuid, vec![part_id]);
            let exec = MatchQueryExec::new_with_segments(
                ds_migrated.clone(),
                match_q.clone(),
                FtsSearchParams::default().with_limit(None),
                PreFilterSource::None,
                vec![seg.clone()],
            )
            .unwrap()
            .with_segment_partition_scopes(scopes)
            .unwrap()
            .with_base_scorer(v4_scorer.clone());
            v4_per_part.push(run_exec(Arc::new(exec)).await.unwrap());
        }
    }
    assert_eq!(
        merge_partition_results(v4_per_part, None),
        v4_oracle,
        "post-migration v4 partition-scoped parity failed"
    );
}

#[tokio::test]
async fn test_open_inverted_index_partitions_rejects_wrong_column_for_none_and_some() {
    let tmp = TempStrDir::default();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("title", DataType::Utf8, false),
        Field::new("body", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from((0..2_000).collect::<Vec<_>>())),
            Arc::new(StringArray::from(
                (0..2_000)
                    .map(|i| format!("title_tok_{i} common_title"))
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                (0..2_000)
                    .map(|i| format!("body_tok_{i} common_body"))
                    .collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        &tmp,
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = InvertedIndexParams::default()
        .stem(false)
        .remove_stop_words(false)
        .num_workers(4)
        .memory_limit_mb(1);
    dataset
        .create_index(&["title"], IndexType::Inverted, None, &params, true)
        .await
        .unwrap();
    dataset
        .create_index(&["body"], IndexType::Inverted, None, &params, true)
        .await
        .unwrap();

    let title_seg = &load_segments(&dataset, "title", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap()[0];
    let body_seg = &load_segments(&dataset, "body", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap()[0];
    let body_full = open_inverted_index_partitions(
        &dataset,
        "body",
        &body_seg.uuid,
        None,
        &NoOpMetricsCollector,
    )
    .await
    .unwrap();
    let body_part = body_full.partition_ids()[0];

    // Passing body's segment UUID with column="title" MUST be rejected for BOTH None and Some.
    assert!(
        open_inverted_index_partitions(
            &dataset,
            "title",
            &body_seg.uuid,
            None,
            &NoOpMetricsCollector,
        )
        .await
        .is_err(),
        "whole-segment open (partition_ids=None) must reject mismatched column/UUID"
    );
    assert!(
        open_inverted_index_partitions(
            &dataset,
            "title",
            &body_seg.uuid,
            Some(&[body_part]),
            &NoOpMetricsCollector,
        )
        .await
        .is_err(),
        "partition-scoped open (partition_ids=Some) must reject mismatched column/UUID"
    );
    assert!(
        open_inverted_index_partitions(
            &dataset,
            "body",
            &title_seg.uuid,
            None,
            &NoOpMetricsCollector,
        )
        .await
        .is_err(),
        "whole-segment open (partition_ids=None) must reject mismatched column/UUID (reverse)"
    );
}

/// Physical row-ID table with tagged V1 FRI (`ResolvedRemapping::V1Translate`):
/// verifies partition-scoped open and search translate relocated addresses identically to the
/// whole-segment oracle and live table scan.
#[tokio::test]
async fn test_partition_scope_physical_v1_translate_fri() {
    use lance_table::feature_flags::FLAG_FRAGMENT_REUSE_INDEX;

    use crate::index::frag_reuse::{ResolvedRemapping, open_row_id_remapping};

    let tmp = TempStrDir::default();
    let (dataset, segment, part_ids) = build_multi_partition_dataset(&tmp, 2_000, false, |i| {
        if i % 5 == 0 {
            format!("v1_target quantum doc_{i} tail_{}", i % 47)
        } else {
            format!("ordinary_doc_{i} tail_{}", i % 67)
        }
    })
    .await;

    // Stamp FLAG_FRAGMENT_REUSE_INDEX so deferred-remap compaction writes a V1 tagged FRI.
    let mut ds = (*dataset).clone();
    let old_max_frag = ds.fragments().iter().map(|f| f.id).max().unwrap();
    let indices = crate::index::loading::load_all_indices(&ds)
        .await
        .unwrap()
        .as_ref()
        .clone();
    {
        let manifest = Arc::make_mut(&mut ds.manifest);
        manifest.reader_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
        manifest.writer_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
        manifest.version += 1;
        manifest.update_max_fragment_id();
        manifest.transaction_file = None;
        manifest.transaction_section = None;
        let location = crate::dataset::write_manifest_file(
            &ds.table_state.storage,
            ds.table_state.commit_handler.as_ref(),
            &ds.table_state.base,
            manifest,
            Some(indices),
            &lance_table::format::ManifestBuildConfig::default(),
            ds.table_state.manifest_location.naming_scheme,
            None,
            false,
        )
        .await
        .unwrap();
        ds = ds.checkout_version(location.version).await.unwrap();
    }

    ds.delete("id < 150").await.unwrap();
    let metrics = compact_files(
        &mut ds,
        CompactionOptions {
            target_rows_per_fragment: 10_000,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(metrics.fragments_removed > 0);
    assert_eq!(ds.fragments().len(), 1);
    assert!(
        ds.fragments()[0].id > old_max_frag,
        "compaction must relocate surviving rows to a new physical fragment"
    );

    let ds = Arc::new(ds);
    let segments = load_segments(&ds, "text", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    let seg = segments
        .iter()
        .find(|s| s.uuid == segment.uuid)
        .unwrap()
        .clone();
    let resolved = open_row_id_remapping(&ds, &seg, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(
        matches!(resolved, Some((_, ResolvedRemapping::V1Translate { .. }))),
        "expected V1Translate remapping on tagged physical-ID table, got {resolved:?}"
    );

    let full = open_inverted_index_partitions(&ds, "text", &seg.uuid, None, &NoOpMetricsCollector)
        .await
        .unwrap();
    let mut tok = full.tokenizer();
    let tokens = try_collect_query_tokens("v1_target", &mut tok).unwrap();
    let scorer = Arc::new(
        build_global_bm25_scorer(&[full], &tokens, &FtsSearchParams::default(), None)
            .await
            .unwrap(),
    );

    let query = MatchQuery::new("v1_target".to_string())
        .with_column(Some("text".to_string()))
        .with_fuzziness(Some(0))
        .with_document_granularity(DocumentGranularity::Row);
    let mut oracle = run_exec(Arc::new(
        MatchQueryExec::new_with_segments(
            ds.clone(),
            query.clone(),
            FtsSearchParams::default().with_limit(None),
            PreFilterSource::None,
            vec![seg.clone()],
        )
        .unwrap()
        .with_base_scorer(scorer.clone()),
    ))
    .await
    .unwrap();
    sort_final_order(&mut oracle);
    assert!(!oracle.is_empty());

    let mut per_part = Vec::new();
    for &part_id in &part_ids {
        let mut scopes = BTreeMap::new();
        scopes.insert(seg.uuid, vec![part_id]);
        let exec = MatchQueryExec::new_with_segments(
            ds.clone(),
            query.clone(),
            FtsSearchParams::default().with_limit(None),
            PreFilterSource::None,
            vec![seg.clone()],
        )
        .unwrap()
        .with_segment_partition_scopes(scopes)
        .unwrap()
        .with_base_scorer(scorer.clone());
        per_part.push(run_exec(Arc::new(exec)).await.unwrap());
    }
    let merged = merge_partition_results(per_part, None);
    assert_eq!(merged, oracle, "V1Translate partition-scoped parity failed");

    // Verify all returned row IDs match the live table scan after physical address relocation.
    let scan_batch = ds
        .scan()
        .filter("text LIKE '%v1_target%'")
        .unwrap()
        .with_row_id()
        .project(&["id"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut live_rids: Vec<u64> = scan_batch
        .column_by_name(ROW_ID)
        .unwrap()
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap()
        .values()
        .to_vec();
    live_rids.sort_unstable();
    let mut got_rids: Vec<u64> = merged.iter().map(|(rid, _)| *rid).collect();
    got_rids.sort_unstable();
    assert_eq!(got_rids, live_rids);
}

/// Stable-row-ID table with FRI: verifies partition-scoped v4 Match and Phrase search after
/// deferred-remap compaction relocates physical row addresses match both the whole-segment oracle
/// and live table scan.
#[tokio::test]
async fn test_partition_scope_stable_row_id_fri_remap() {
    use crate::index::frag_reuse::{ResolvedRemapping, open_row_id_remapping};

    let tmp = TempStrDir::default();
    let (dataset, segment, part_ids) = build_multi_partition_dataset(&tmp, 2_000, true, |i| {
        if i % 5 == 0 {
            format!("srid_fri alpha doc_{i} tail_{}", i % 43)
        } else {
            format!("background_doc_{i} tail_{}", i % 67)
        }
    })
    .await;

    let before_addr_batch = dataset
        .scan()
        .filter("id = 500")
        .unwrap()
        .with_row_address()
        .project(&["id"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let before_addr = before_addr_batch
        .column_by_name(ROW_ADDR)
        .unwrap()
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap()
        .value(0);

    let mut ds = (*dataset).clone();
    ds.delete("id < 150").await.unwrap();
    let metrics = compact_files(
        &mut ds,
        CompactionOptions {
            target_rows_per_fragment: 10_000,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(metrics.fragments_removed > 0);
    assert!(ds.manifest.uses_stable_row_ids());

    let after_addr_batch = ds
        .scan()
        .filter("id = 500")
        .unwrap()
        .with_row_address()
        .project(&["id"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let after_addr = after_addr_batch
        .column_by_name(ROW_ADDR)
        .unwrap()
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap()
        .value(0);
    assert_ne!(
        before_addr, after_addr,
        "compaction must relocate physical row addresses on stable-row-ID table"
    );

    let ds = Arc::new(ds);
    let segments = load_segments(&ds, "text", DocumentGranularity::Row)
        .await
        .unwrap()
        .unwrap();
    let seg = segments
        .iter()
        .find(|s| s.uuid == segment.uuid)
        .unwrap()
        .clone();
    let resolved = open_row_id_remapping(&ds, &seg, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(
        matches!(
            resolved,
            Some((
                _,
                ResolvedRemapping::V1Translate { .. } | ResolvedRemapping::V0 { .. }
            ))
        ),
        "expected active FRI remapping on compacted stable-row-ID table, got {resolved:?}"
    );

    let full = open_inverted_index_partitions(&ds, "text", &seg.uuid, None, &NoOpMetricsCollector)
        .await
        .unwrap();
    let mut tok = full.tokenizer();
    let tokens = try_collect_query_tokens("srid_fri alpha", &mut tok).unwrap();
    let scorer = Arc::new(
        build_global_bm25_scorer(&[full], &tokens, &FtsSearchParams::default(), None)
            .await
            .unwrap(),
    );

    // Match parity.
    let match_q = MatchQuery::new("srid_fri".to_string())
        .with_column(Some("text".to_string()))
        .with_fuzziness(Some(0))
        .with_document_granularity(DocumentGranularity::Row);
    let mut match_oracle = run_exec(Arc::new(
        MatchQueryExec::new_with_segments(
            ds.clone(),
            match_q.clone(),
            FtsSearchParams::default().with_limit(None),
            PreFilterSource::None,
            vec![seg.clone()],
        )
        .unwrap()
        .with_base_scorer(scorer.clone()),
    ))
    .await
    .unwrap();
    sort_final_order(&mut match_oracle);
    assert!(!match_oracle.is_empty());

    let mut match_parts = Vec::new();
    for &part_id in &part_ids {
        let mut scopes = BTreeMap::new();
        scopes.insert(seg.uuid, vec![part_id]);
        let exec = MatchQueryExec::new_with_segments(
            ds.clone(),
            match_q.clone(),
            FtsSearchParams::default().with_limit(None),
            PreFilterSource::None,
            vec![seg.clone()],
        )
        .unwrap()
        .with_segment_partition_scopes(scopes)
        .unwrap()
        .with_base_scorer(scorer.clone());
        match_parts.push(run_exec(Arc::new(exec)).await.unwrap());
    }
    let match_merged = merge_partition_results(match_parts, None);
    assert_eq!(match_merged, match_oracle);

    // Phrase parity.
    let phrase_q = PhraseQuery::new("srid_fri alpha".to_string())
        .with_column(Some("text".to_string()))
        .with_document_granularity(DocumentGranularity::Row);
    let mut phrase_oracle = run_exec(Arc::new(
        PhraseQueryExec::new_with_segments(
            ds.clone(),
            phrase_q.clone(),
            FtsSearchParams::default().with_limit(None),
            PreFilterSource::None,
            vec![seg.clone()],
        )
        .unwrap()
        .with_base_scorer(scorer.clone()),
    ))
    .await
    .unwrap();
    sort_final_order(&mut phrase_oracle);
    assert_eq!(phrase_oracle.len(), match_oracle.len());

    let mut phrase_parts = Vec::new();
    for &part_id in &part_ids {
        let mut scopes = BTreeMap::new();
        scopes.insert(seg.uuid, vec![part_id]);
        let exec = PhraseQueryExec::new_with_segments(
            ds.clone(),
            phrase_q.clone(),
            FtsSearchParams::default().with_limit(None),
            PreFilterSource::None,
            vec![seg.clone()],
        )
        .unwrap()
        .with_segment_partition_scopes(scopes)
        .unwrap()
        .with_base_scorer(scorer.clone());
        phrase_parts.push(run_exec(Arc::new(exec)).await.unwrap());
    }
    assert_eq!(merge_partition_results(phrase_parts, None), phrase_oracle);

    // Cross-check against the live table scan, in the `_rowaddr` domain the execs
    // emit (this table uses stable row ids, so the two genuinely differ).
    let scan_batch = ds
        .scan()
        .filter("text LIKE '%srid_fri%'")
        .unwrap()
        .with_row_address()
        .project(&["id"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut live_rids: Vec<u64> = scan_batch
        .column_by_name(ROW_ADDR)
        .unwrap()
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap()
        .values()
        .to_vec();
    live_rids.sort_unstable();
    let mut got_rids: Vec<u64> = match_merged.iter().map(|(rid, _)| *rid).collect();
    got_rids.sort_unstable();
    assert_eq!(got_rids, live_rids);
}

#[tokio::test]
async fn test_open_inverted_index_partitions_session_turnover_and_cache_rebind() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use lance_core::cache::{CacheBackend, QuickCacheBackend};
    use lance_index::metrics::MetricsCollector;
    use lance_io::storage::StorageRegistry;

    use crate::dataset::builder::DatasetBuilder;
    use crate::session::{CacheSpec, Session};

    struct CountingMetrics(AtomicUsize);
    impl MetricsCollector for CountingMetrics {
        fn record_parts_loaded(&self, _num_parts: usize) {}
        fn record_index_loads(&self, num_indexes: usize) {
            self.0.fetch_add(num_indexes, Ordering::Relaxed);
        }
        fn record_comparisons(&self, _num_comparisons: usize) {}
    }

    let tmp = TempStrDir::default();
    let (_ds_init, segment, part_ids) = build_multi_partition_dataset(&tmp, 2_000, true, |i| {
        format!("session_hit common_word doc_{i} tail_{}", i % 61)
    })
    .await;

    let shared_backend: Arc<dyn CacheBackend> =
        Arc::new(QuickCacheBackend::with_capacity(64 * 1024 * 1024));

    // Session A warms partition scope [part_ids[0]] and runs a scoped search.
    let session_a = Arc::new(Session::with_cache_backends(
        CacheSpec::Backend(shared_backend.clone()),
        CacheSpec::Default,
        Arc::new(StorageRegistry::default()),
    ));
    let ds_a = Arc::new(
        DatasetBuilder::from_uri(&tmp)
            .with_session(session_a.clone())
            .load()
            .await
            .unwrap(),
    );
    let metrics_a = CountingMetrics(AtomicUsize::new(0));
    let opened_a = open_inverted_index_partitions(
        &ds_a,
        "text",
        &segment.uuid,
        Some(&[part_ids[0]]),
        &metrics_a,
    )
    .await
    .unwrap();
    assert_eq!(metrics_a.0.load(Ordering::Relaxed), 1);
    assert_eq!(opened_a.partition_ids(), vec![part_ids[0]]);
    let stats_a = opened_a
        .bm25_stats_for_terms(&["session_hit".to_string()], None)
        .await
        .unwrap();
    drop(opened_a);
    drop(ds_a);
    drop(session_a);

    // Session B opens with the same shared CacheBackend after Session A is dropped.
    // Opening the same scope MUST hit the cached container (0 new index loads) and rebind
    // WeakLanceCache to Session B's live cache.
    let session_b = Arc::new(Session::with_cache_backends(
        CacheSpec::Backend(shared_backend),
        CacheSpec::Default,
        Arc::new(StorageRegistry::default()),
    ));
    let ds_b = Arc::new(
        DatasetBuilder::from_uri(&tmp)
            .with_session(session_b)
            .load()
            .await
            .unwrap(),
    );
    let metrics_b = CountingMetrics(AtomicUsize::new(0));
    let opened_b = open_inverted_index_partitions(
        &ds_b,
        "text",
        &segment.uuid,
        Some(&[part_ids[0]]),
        &metrics_b,
    )
    .await
    .unwrap();
    assert_eq!(
        metrics_b.0.load(Ordering::Relaxed),
        0,
        "expected cached partition-scoped container reuse across session turnover"
    );
    assert_eq!(opened_b.partition_ids(), vec![part_ids[0]]);
    let stats_b = opened_b
        .bm25_stats_for_terms(&["session_hit".to_string()], None)
        .await
        .unwrap();
    assert_eq!(stats_b, stats_a);

    // Whole-segment open in Session B must still load all partitions (isolated from scoped cache).
    let whole_b =
        open_inverted_index_partitions(&ds_b, "text", &segment.uuid, None, &NoOpMetricsCollector)
            .await
            .unwrap();
    assert_eq!(whole_b.partition_ids(), part_ids);
}
