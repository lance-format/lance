// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

mod compound;

use std::sync::Arc;
use std::sync::atomic::Ordering;

use arrow_array::builder::{ListBuilder, StringBuilder};
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Int32Type, UInt32Type, UInt64Type};
use arrow_array::{
    ArrayRef, FixedSizeListArray, Float32Array, Int32Array, RecordBatch, RecordBatchIterator,
    StringArray, StructArray, record_batch,
};
use arrow_schema::{DataType, Field};
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::physical_plan::{ChildrenPropertiesMode, ExecutionPlan, ReplaceChildrenOptions};
use futures::TryStreamExt;
use lance_core::utils::address::RowAddress;
use lance_core::utils::tempfile::TempStrDir;
use lance_core::{ROW_ADDR, ROW_ID};
use lance_datafusion::exec::execute_plan;
use lance_index::IndexType;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::inverted::document_tokenizer::DocType;
use lance_index::scalar::inverted::query::{
    BooleanQuery, BoostQuery, CombinedFieldsQuery, FtsQuery, FtsSearchParams, MatchQuery,
    MultiMatchQuery, Occur, Operator, PhraseQuery, Tokens,
};
use lance_index::scalar::inverted::{
    DOC_INDEX_COL, DocumentGranularity, InvertedIndex, InvertedIndexParams, MemBM25Scorer,
    PreparedBm25Query, prepare_bm25_query,
};
use lance_index::scalar::{BuiltinIndexType, FullTextSearchQuery, ScalarIndexParams};
use lance_linalg::distance::MetricType;
use lance_select::{RowAddrMask, RowAddrTreeMap};
use lance_table::format::IndexMetadata;
use lance_table::format::overlay::OverlayCoverage;
use lance_table::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use prost::Message;
use roaring::RoaringBitmap;
use rstest::rstest;

use super::dataset_overlay_index_masking::commit_overlay;
use crate::Dataset;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::cleanup::CleanupPolicyBuilder;
use crate::dataset::optimize::tests::undeferrable_withdrawal::open_with_budgeted_failing_reads;
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::scanner::{HitRelation, MetadataRequest, TotalHits, TrackTotalHits};
use crate::dataset::transaction::Operation;
use crate::dataset::{UpdateBuilder, WriteMode, WriteParams};
use crate::index::frag_reuse_reader::tests::persist_fixture;
use crate::index::loading::load_all_indices;
use crate::index::optimize::{commit_optimize_indices, plan_optimize_indices};
use crate::index::vector::VectorIndexParams;
use crate::index::{DatasetIndexExt, DatasetIndexInternalExt, IndexScanStatisticsOptions};
use crate::io::exec::PreFilterSource;
use crate::io::exec::fts::{
    CombinedFieldsQueryExec, CompoundQueryExec, FlatCombinedFieldsExec, FlatMatchQueryExec,
    MatchQueryExec, PhraseQueryExec, SharedFtsScorerExec,
};

#[derive(Debug, Clone, Copy)]
enum Kind {
    Match,
    Phrase,
}

#[derive(Debug, Clone, Copy)]
enum Selection {
    All,
    Resolved,
    Uuids,
}

fn restore_prepared(prepared: &PreparedBm25Query) -> Arc<PreparedBm25Query> {
    let tokens = prepared.tokens();
    let decoded = Tokens::try_from_parts(
        (0..tokens.len())
            .map(|i| tokens.get_token(i).to_owned())
            .collect(),
        (0..tokens.len()).map(|i| tokens.position(i)).collect(),
        (0..tokens.len()).map(|i| tokens.term_group(i)).collect(),
        tokens.token_type().clone(),
    )
    .unwrap();
    let scorer = prepared.scorer();
    Arc::new(PreparedBm25Query::from_parts(
        Arc::new(decoded),
        Arc::new(MemBM25Scorer::new(
            scorer.total_tokens,
            scorer.num_docs,
            scorer.token_docs.clone(),
        )),
        prepared.has_all_query_positions(),
    ))
}

// Both leaf types share this public constructor/mask contract. Prepared Match
// state is restored separately, after the scorer-only override.
macro_rules! restore_leaf {
    ($exec:expr, $ty:ty) => {{
        let exec = $exec;
        let mut rebuilt = if let Some(segments) = exec.preset_segments() {
            <$ty>::new_with_segments_and_document_granularity(
                exec.dataset().clone(),
                exec.query().clone(),
                exec.params().clone(),
                exec.prefilter_source().clone(),
                segments.to_vec(),
                exec.document_granularity(),
            )
        } else if let Some(uuids) = exec.explicit_segment_uuids() {
            <$ty>::new_with_segment_uuids_and_document_granularity(
                exec.dataset().clone(),
                exec.query().clone(),
                exec.params().clone(),
                exec.prefilter_source().clone(),
                uuids,
                exec.document_granularity(),
            )
        } else {
            <$ty>::new_with_document_granularity(
                exec.dataset().clone(),
                exec.query().clone(),
                exec.params().clone(),
                exec.prefilter_source().clone(),
                exec.document_granularity(),
            )
        }
        .with_external_mask(exec.external_mask().cloned());
        if let Some(index_name) = exec.index_name() {
            rebuilt = rebuilt.with_index_name(index_name).unwrap();
        }
        if let Some(mask) = exec.overlay_block() {
            rebuilt = rebuilt.with_overlay_block(mask.clone());
        }
        if let Some(scorer) = exec.base_scorer() {
            rebuilt = rebuilt.with_base_scorer(Arc::new(MemBM25Scorer::new(
                scorer.total_tokens,
                scorer.num_docs,
                scorer.token_docs.clone(),
            )));
        }
        rebuilt
    }};
}

fn restore_match(exec: &MatchQueryExec) -> MatchQueryExec {
    let mut rebuilt = restore_leaf!(exec, MatchQueryExec);
    if let Some(prepared) = exec.prepared_query() {
        rebuilt = rebuilt.with_prepared_query(restore_prepared(prepared));
    }
    rebuilt
}

fn restore_plan(plan: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
    plan.transform_down_up(
        |plan| {
            if let Some(owner) = plan.downcast_ref::<SharedFtsScorerExec>() {
                let binding = owner.binding().unwrap();
                let input = restore_plan(owner.children()[0].clone());
                return Ok(Transformed::new(
                    Arc::new(SharedFtsScorerExec::try_new(input, binding).unwrap())
                        as Arc<dyn ExecutionPlan>,
                    true,
                    TreeNodeRecursion::Jump,
                ));
            }
            Ok(Transformed::no(plan))
        },
        |plan| {
            if let Some(exec) = plan.downcast_ref::<MatchQueryExec>() {
                return Ok(Transformed::yes(
                    Arc::new(restore_match(exec)) as Arc<dyn ExecutionPlan>
                ));
            }
            if let Some(exec) = plan.downcast_ref::<PhraseQueryExec>() {
                return Ok(Transformed::yes(
                    Arc::new(restore_leaf!(exec, PhraseQueryExec)) as Arc<dyn ExecutionPlan>,
                ));
            }
            if let Some(exec) = plan.downcast_ref::<CompoundQueryExec>() {
                return Ok(Transformed::yes(
                    Arc::new(compound::restore(exec)) as Arc<dyn ExecutionPlan>
                ));
            }
            Ok(Transformed::no(plan))
        },
    )
    .unwrap()
    .data
}

async fn results(plan: Arc<dyn ExecutionPlan>) -> Vec<(u64, Vec<u32>, f32)> {
    let batches: Vec<RecordBatch> = execute_plan(plan, Default::default())
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let mut documents: Vec<_> = batches
        .iter()
        .flat_map(|batch| {
            // An FTS node identifies its hits by `_rowaddr`; a whole scanner
            // plan above one projects the `_rowid` the caller asked for.
            let ids = batch
                .column_by_name(ROW_ADDR)
                .unwrap_or_else(|| &batch[ROW_ID])
                .as_primitive::<UInt64Type>();
            let scores = batch["_score"].as_primitive::<Float32Type>();
            (0..batch.num_rows())
                .map(|row| {
                    let coordinates = batch
                        .column_by_name(DOC_INDEX_COL)
                        .map(|column| {
                            column
                                .as_list::<i32>()
                                .value(row)
                                .as_primitive::<UInt32Type>()
                                .values()
                                .to_vec()
                        })
                        .unwrap_or_default();
                    (ids.value(row), coordinates, scores.value(row))
                })
                .collect::<Vec<_>>()
        })
        .collect();
    // Leaf plans do not promise tie order. Keep duplicates and compare every
    // document's exact score rather than the completion order of segment reads.
    documents.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    documents
}

fn row_id(row: u32, is_stable: bool) -> u64 {
    if is_stable {
        u64::from(row)
    } else {
        row_addr(row)
    }
}

/// The fixture's physical address for `row`, which is what an FTS node emits
/// (two rows per fragment).
fn row_addr(row: u32) -> u64 {
    RowAddress::new_from_parts(row / 2, row % 2).into()
}

async fn write(batch: RecordBatch, is_stable: bool) -> Dataset {
    Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            enable_stable_row_ids: is_stable,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

async fn build_segments(
    dataset: &mut Dataset,
    granularity: DocumentGranularity,
) -> Vec<IndexMetadata> {
    let params = InvertedIndexParams::default()
        .with_position(true)
        .stem(false)
        .remove_stop_words(false)
        .document_granularity(granularity);
    let fragments = dataset
        .fragments()
        .iter()
        .map(|f| f.id as u32)
        .collect::<Vec<_>>();
    let mut segments = Vec::with_capacity(fragments.len());
    for fragment in fragments {
        segments.push(
            dataset
                .create_index_builder(&["text"], IndexType::Inverted, &params)
                .name("text_idx".to_string())
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments("text_idx", "text", segments.clone())
        .await
        .unwrap();
    segments
}

async fn named_fts_dataset(indexed_rows: usize) -> Dataset {
    let batch = record_batch!(
        ("id", Int32, vec![0, 1, 2, 3, 4, 5]),
        (
            "text",
            Utf8,
            vec![
                Some("hello world"),
                Some("hello"),
                None,
                Some("hello world"),
                Some("hello"),
                Some("other")
            ]
        ),
        ("other", Utf8, vec!["hello"; 6])
    )
    .unwrap();
    let mut dataset = write(batch.slice(0, indexed_rows), true).await;
    for (name, tokenizer) in [("simple_idx", "simple"), ("raw_idx", "raw")] {
        let params = InvertedIndexParams::default()
            .with_position(true)
            .stem(false)
            .remove_stop_words(false)
            .base_tokenizer(tokenizer.into());
        dataset
            .create_index(
                &["text"],
                IndexType::Inverted,
                Some(name.into()),
                &params,
                false,
            )
            .await
            .unwrap();
    }
    if indexed_rows < batch.num_rows() {
        let residual = batch.slice(indexed_rows, batch.num_rows() - indexed_rows);
        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(residual.clone())], residual.schema()),
                Some(WriteParams {
                    mode: WriteMode::Append,
                    max_rows_per_file: 2,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
    }
    dataset
}

#[rstest]
#[case::match_query(MatchQuery::new("hello".into()).into())]
#[case::fuzzy(MatchQuery::new("helo".into()).with_fuzziness(Some(1)).into())] // spellchecker:disable-line
#[case::phrase(PhraseQuery::new("hello".into()).into())]
#[case::boolean(BooleanQuery::new([(Occur::Must, MatchQuery::new("hello".into()).into())]).into())]
#[case::boost(BoostQuery::new(MatchQuery::new("hello".into()).into(), MatchQuery::new("other".into()).into(), Some(0.5)).into())]
#[case::multi_match(MultiMatchQuery::try_new("hello".into(), vec!["text".into()]).unwrap().into())]
#[case::combined_fields(CombinedFieldsQuery::try_new("hello".into(), vec!["text".into()]).unwrap().into())]
#[case::combined_fields_boost(CombinedFieldsQuery::try_new("hello".into(), vec!["text".into()]).unwrap().try_with_boost(2.5).unwrap().into())]
#[tokio::test]
async fn named_fts_scanner_query_and_reconstruction(
    #[case] query: FtsQuery,
    #[values(0, 2, 6)] indexed_rows: usize,
) {
    let dataset = named_fts_dataset(indexed_rows).await;
    assert_eq!(dataset.fragments().len(), 3);
    let mut scanner = dataset.scan();
    scanner.project(&["id"]).unwrap().with_row_id();
    scanner.with_fts_index_name("raw_idx").unwrap();
    scanner
        .full_text_search(FullTextSearchQuery::new_query(query.clone()))
        .unwrap();
    let plan = scanner.create_plan().await.unwrap();
    let expected = results(plan).await;
    assert_eq!(expected.iter().map(|row| row.0).collect::<Vec<_>>(), [1, 4]);
    // Removing the competing index gives an unnamed oracle with identical
    // indexed and residual coverage, including the existing scoring behavior.
    let mut control = dataset.clone();
    control.drop_index("simple_idx").await.unwrap();
    let mut unnamed = control.scan();
    unnamed.project(&["id"]).unwrap().with_row_id();
    unnamed
        .full_text_search(FullTextSearchQuery::new_query(query.clone()))
        .unwrap();
    assert_eq!(
        results(unnamed.create_plan().await.unwrap()).await,
        expected
    );
    // Residual scanner inputs are consumable; reconstruct a fresh plan before
    // executing it instead of replaying the already-drained input streams.
    assert_eq!(
        results(restore_plan(scanner.create_plan().await.unwrap())).await,
        expected
    );
    // Recursive query shapes retain local/approximate scoring when coverage is
    // partial, so their exact score oracle is the same-layout control above.
    if indexed_rows < 6
        && matches!(
            &query,
            FtsQuery::Match(_) | FtsQuery::Phrase(_) | FtsQuery::CombinedFields(_)
        )
    {
        let reference = named_fts_dataset(6).await;
        let mut fully_indexed = reference.scan();
        fully_indexed.project(&["id"]).unwrap().with_row_id();
        fully_indexed.with_fts_index_name("raw_idx").unwrap();
        fully_indexed
            .full_text_search(FullTextSearchQuery::new_query(query.clone()))
            .unwrap();
        assert_eq!(
            results(fully_indexed.create_plan().await.unwrap()).await,
            expected
        );
    }
    let rebuilt = scanner
        .create_plan()
        .await
        .unwrap()
        .transform_up(|plan| {
            let children = plan.children().into_iter().cloned().collect();
            Ok(Transformed::yes(plan.replace_children(
                children,
                ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
            )?))
        })
        .unwrap()
        .data;
    assert_eq!(results(rebuilt).await, expected);

    // Replacing a core query preserves its selected logical index.
    scanner
        .full_text_search(FullTextSearchQuery::new_query(query.clone()))
        .unwrap();
    assert_eq!(
        results(scanner.create_plan().await.unwrap()).await,
        expected
    );
    scanner.fast_search();
    assert_eq!(
        results(scanner.create_plan().await.unwrap())
            .await
            .iter()
            .map(|row| row.0)
            .collect::<Vec<_>>(),
        [1, 4]
            .into_iter()
            .filter(|row| *row < indexed_rows as u64)
            .collect::<Vec<_>>()
    );

    // Omission keeps the first compatible index in metadata order.
    let mut default_scanner = dataset.scan();
    default_scanner.project(&["id"]).unwrap().with_row_id();
    let query = match query {
        FtsQuery::Match(query) => query.with_column(Some("text".into())).into(),
        FtsQuery::Phrase(query) => query.with_column(Some("text".into())).into(),
        query => lance_index::scalar::inverted::query::fill_fts_query_column(
            &query,
            &["text".into()],
            false,
        )
        .unwrap(),
    };
    default_scanner
        .full_text_search(FullTextSearchQuery::new_query(query))
        .unwrap();
    assert_eq!(
        results(default_scanner.create_plan().await.unwrap())
            .await
            .iter()
            .map(|row| row.0)
            .collect::<Vec<_>>(),
        [0, 1, 3, 4]
    );
}

#[rstest]
#[case::simple("simple_idx", 4)]
#[case::raw("raw_idx", 2)]
#[tokio::test]
async fn named_fts_scanner_metadata(#[case] index_name: &str, #[case] count: u64) {
    let dataset = named_fts_dataset(6).await;
    let mut scanner = dataset.scan();
    scanner.with_fts_index_name(index_name).unwrap();
    scanner
        .full_text_search(FullTextSearchQuery::new("hello".into()))
        .unwrap();
    scanner.limit(Some(0), None).unwrap();
    let mut stream = scanner
        .try_into_stream_with_metadata(
            MetadataRequest::new().track_total_hits(TrackTotalHits::Exact),
        )
        .await
        .unwrap();
    while stream.try_next().await.unwrap().is_some() {}
    assert_eq!(
        stream.metadata().unwrap().total_hits,
        Some(TotalHits {
            value: count,
            relation: HitRelation::Exact
        })
    );

    let encoded = scanner.fts_global_statistics().await.unwrap();
    let statistics = crate::pb::FtsGlobalStatisticsProto::decode(encoded.as_slice()).unwrap();
    assert_eq!(statistics.corpora.len(), 1);
    let corpus = &statistics.corpora[0];
    assert_eq!(corpus.index_name, index_name);
    assert_eq!(corpus.column, "text");
    let segments = dataset.load_indices_by_name(index_name).await.unwrap();
    assert_eq!(
        corpus.segment_uuids,
        segments
            .iter()
            .map(|segment| segment.uuid.as_bytes().to_vec())
            .collect::<Vec<_>>()
    );
    assert_eq!(corpus.terms.len(), 1);
    assert_eq!(corpus.terms[0].document_frequency, Some(count));
    assert_eq!(statistics.terms, ["hello"]);
    assert_eq!(scanner.fts_global_statistics().await.unwrap(), encoded);
}

#[rstest]
#[tokio::test]
async fn named_fts_scanner_overlay_and_deletion(#[values(Kind::Match, Kind::Phrase)] kind: Kind) {
    let dataset = named_fts_dataset(6).await;
    let mut dataset = commit_overlay(
        dataset,
        "named_fts",
        0,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([0])),
        vec![Arc::new(StringArray::from(vec!["hello"]))],
    )
    .await;
    dataset.delete("id = 1").await.unwrap();
    let query = match kind {
        Kind::Match => MatchQuery::new("hello".into()).into(),
        Kind::Phrase => PhraseQuery::new("hello".into()).into(),
    };
    let mut scanner = dataset.scan();
    scanner
        .project(&["id"])
        .unwrap()
        .with_row_id()
        .with_fts_index_name("raw_idx")
        .unwrap();
    scanner
        .full_text_search(FullTextSearchQuery::new_query(query))
        .unwrap();
    let plan = scanner.create_plan().await.unwrap();
    let expected = results(plan).await;
    assert_eq!(expected.iter().map(|row| row.0).collect::<Vec<_>>(), [0, 4]);
    assert_eq!(
        results(restore_plan(scanner.create_plan().await.unwrap())).await,
        expected
    );
}

#[rstest]
#[case::empty_name("", "empty", None)]
#[case::missing("missing_idx", "missing_idx", None)]
#[case::wrong_field("raw_idx", "raw_idx", Some(MatchQuery::new("hello".into()).with_column(Some("other".into())).into()))]
#[case::wrong_granularity("raw_idx", "raw_idx", Some(MatchQuery::new("hello".into()).with_document_granularity(DocumentGranularity::ListElement).into()))]
#[case::multiple_fields("raw_idx", "raw_idx", Some(MultiMatchQuery::try_new("hello".into(), vec!["text".into(), "other".into()]).unwrap().into()))]
#[tokio::test]
async fn named_fts_scanner_rejects_invalid_selection(
    #[case] index_name: &str,
    #[case] message: &str,
    #[case] query: Option<FtsQuery>,
    #[values(false, true)] empty_fragments: bool,
) {
    let dataset = named_fts_dataset(6).await;
    let mut scanner = dataset.scan();
    scanner
        .full_text_search(FullTextSearchQuery::new_query(
            query.unwrap_or_else(|| MatchQuery::new("hello".into()).into()),
        ))
        .unwrap();
    scanner.limit(Some(0), None).unwrap();
    if empty_fragments {
        scanner.with_fragments(vec![]);
    }
    let error = match scanner.with_fts_index_name(index_name) {
        Err(error) => error,
        Ok(_) => scanner.create_plan().await.unwrap_err(),
    };
    assert!(
        matches!(error, lance_core::Error::InvalidInput { .. }),
        "{error}"
    );
    assert!(error.to_string().contains(message), "{error}");
}

#[tokio::test]
async fn named_fts_scanner_rejects_name_without_fts() {
    let dataset = named_fts_dataset(6).await;
    let mut scanner = dataset.scan();
    scanner.with_fts_index_name("raw_idx").unwrap();
    scanner.limit(Some(0), None).unwrap();
    let error = scanner.create_plan().await.unwrap_err();
    assert!(
        matches!(error, lance_core::Error::InvalidInput { .. }),
        "{error}"
    );
    assert!(error.to_string().contains("index_name"), "{error}");
}

#[rstest]
#[case::non_fts(false, "not an FTS index")]
#[case::no_positions(true, "positions")]
#[tokio::test]
async fn named_fts_scanner_rejects_incompatible_index(#[case] is_fts: bool, #[case] message: &str) {
    let mut dataset = named_fts_dataset(6).await;
    if is_fts {
        dataset
            .create_index(
                &["text"],
                IndexType::Inverted,
                Some("incompatible_idx".into()),
                &InvertedIndexParams::default().with_position(false),
                false,
            )
            .await
            .unwrap();
    } else {
        dataset
            .create_index(
                &["text"],
                IndexType::NGram,
                Some("incompatible_idx".into()),
                &lance_index::scalar::ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
    }
    let mut scanner = dataset.scan();
    scanner.with_fts_index_name("incompatible_idx").unwrap();
    scanner
        .full_text_search(FullTextSearchQuery::new_query(
            PhraseQuery::new("hello".into()).into(),
        ))
        .unwrap();
    scanner.limit(Some(0), None).unwrap();
    scanner.with_fragments(vec![]);
    let error = scanner.create_plan().await.unwrap_err();
    assert!(
        matches!(error, lance_core::Error::InvalidInput { .. }),
        "{error}"
    );
    assert!(error.to_string().contains("incompatible_idx"), "{error}");
    assert!(error.to_string().contains(message), "{error}");
}

#[tokio::test]
async fn named_fts_scanner_infers_list_document_granularity() {
    let mut text = ListBuilder::new(StringBuilder::new());
    for row in [
        Some(vec![Some("hello world"), Some("hello")]),
        None,
        Some(vec![]),
        Some(vec![None]),
        Some(vec![None, Some("hello")]),
    ] {
        if let Some(items) = row {
            for item in items {
                text.values().append_option(item);
            }
            text.append(true);
        } else {
            text.append(false);
        }
    }
    let mut dataset = write(
        RecordBatch::try_from_iter([("text", Arc::new(text.finish()) as ArrayRef)]).unwrap(),
        true,
    )
    .await;
    for (name, granularity) in [
        ("row_idx", DocumentGranularity::Row),
        ("element_idx", DocumentGranularity::ListElement),
    ] {
        let params = InvertedIndexParams::default()
            .base_tokenizer("raw".into())
            .document_granularity(granularity);
        dataset
            .create_index(
                &["text"],
                IndexType::Inverted,
                Some(name.into()),
                &params,
                false,
            )
            .await
            .unwrap();
    }
    let mut scanner = dataset.scan();
    scanner
        .with_row_id()
        .with_fts_index_name("element_idx")
        .unwrap();
    scanner
        .full_text_search(FullTextSearchQuery::new("hello".into()))
        .unwrap();
    let plan = scanner.create_plan().await.unwrap();
    let expected = results(plan).await;
    assert_eq!(
        expected
            .iter()
            .map(|(id, coordinates, _)| (*id, coordinates.clone()))
            .collect::<Vec<_>>(),
        [(0, vec![1]), (4, vec![1])]
    );
    assert_eq!(
        results(restore_plan(scanner.create_plan().await.unwrap())).await,
        expected
    );
}

#[rstest]
#[tokio::test]
async fn optimize_keeps_element_granularity_without_documents(
    #[values(true, false)] null_lists: bool,
) {
    let batch = |captions: &[&str]| {
        let mut text = ListBuilder::new(StringBuilder::new());
        for caption in captions {
            text.values().append_value(caption);
        }
        text.append(!captions.is_empty() || !null_lists);
        RecordBatch::try_from_iter_with_nullable([(
            "text",
            Arc::new(text.finish()) as ArrayRef,
            true,
        )])
        .unwrap()
    };
    let mut dataset = write(batch(&[]), true).await;
    let params = InvertedIndexParams::default()
        .base_tokenizer("raw".into())
        .document_granularity(DocumentGranularity::ListElement);
    dataset
        .create_index(&["text"], IndexType::Inverted, None, &params, false)
        .await
        .unwrap();

    // The first append leaves the index without any document, the second adds
    // the first text it has ever seen.
    for (captions, expected) in [
        (vec![], vec![]),
        (vec!["world", "hello"], vec![(2u64, vec![1u32])]),
    ] {
        let batch = batch(&captions);
        let schema = batch.schema();
        dataset
            .append(RecordBatchIterator::new(vec![Ok(batch)], schema), None)
            .await
            .unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        let query = MatchQuery::new("hello".into())
            .with_column(Some("text".into()))
            .with_document_granularity(DocumentGranularity::ListElement);
        let mut scanner = dataset.scan();
        scanner
            .with_row_id()
            .full_text_search(FullTextSearchQuery::new_query(query.into()))
            .unwrap();
        let hits = results(scanner.create_plan().await.unwrap()).await;
        assert_eq!(
            hits.into_iter()
                .map(|(id, coordinates, _)| (id, coordinates))
                .collect::<Vec<_>>(),
            expected
        );
    }
}

#[rstest]
#[case::canonical("Document.Text")]
#[case::case_alias("document.text")]
#[case::quoted("`Document`.`Text`")]
#[tokio::test]
async fn named_fts_combined_fields_canonicalizes_nested_column(#[case] column: &str) {
    let document = StructArray::from(vec![(
        Arc::new(Field::new("Text", DataType::Utf8, true)),
        Arc::new(StringArray::from(vec![
            Some("hello world"),
            Some("hello"),
            None,
            Some("hello"),
        ])) as ArrayRef,
    )]);
    let batch = RecordBatch::try_from_iter([("Document", Arc::new(document) as ArrayRef)]).unwrap();
    let mut dataset = write(batch.slice(0, 2), true).await;
    for (name, tokenizer) in [("simple_idx", "simple"), ("raw_idx", "raw")] {
        let params = InvertedIndexParams::default()
            .base_tokenizer(tokenizer.into())
            .stem(false)
            .remove_stop_words(false);
        dataset
            .create_index(
                &["Document.Text"],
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
            RecordBatchIterator::new(vec![Ok(batch.slice(2, 2))], batch.schema()),
            None,
        )
        .await
        .unwrap();
    let query = CombinedFieldsQuery::try_new("hello".into(), vec![column.into()])
        .unwrap()
        .try_with_boosts(vec![3.0])
        .unwrap()
        .try_with_boost(2.5)
        .unwrap()
        .with_operator(Operator::And);
    let mut scanner = dataset.scan();
    scanner
        .with_row_id()
        .with_fts_index_name("raw_idx")
        .unwrap();
    scanner
        .full_text_search(FullTextSearchQuery::new_query(query.into()))
        .unwrap();
    let plan = scanner.create_plan().await.unwrap();
    let mut leaves = 0;
    plan.apply(|node| {
        let query = if let Some(exec) = node.downcast_ref::<CombinedFieldsQueryExec>() {
            assert_eq!(exec.index_name(), Some("raw_idx"));
            Some(exec.query())
        } else if let Some(exec) = node.downcast_ref::<FlatCombinedFieldsExec>() {
            assert_eq!(exec.index_name(), Some("raw_idx"));
            Some(exec.query())
        } else {
            None
        };
        if let Some(query) = query {
            leaves += 1;
            assert_eq!(query.terms(), "hello");
            assert_eq!(query.operator(), Operator::And);
            assert_eq!(query.boost(), 2.5);
            assert_eq!(
                query.weighted_columns().collect::<Vec<_>>(),
                [("Document.Text", 3.0)]
            );
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    assert!(leaves > 0);
    let expected = results(plan).await;
    assert_eq!(expected.iter().map(|row| row.0).collect::<Vec<_>>(), [1, 3]);
    assert_eq!(
        results(restore_plan(scanner.create_plan().await.unwrap())).await,
        expected
    );
}

#[rstest]
#[tokio::test]
async fn list_fts_corpus_owner(
    #[values(Kind::Match, Kind::Phrase)] kind: Kind,
    #[values(false, true)] is_stable: bool,
    #[values(false, true)] filtered: bool,
) {
    let batch = |start| {
        let mut text = ListBuilder::new(StringBuilder::new());
        for row in [
            Some(vec![Some("alpha beta"), Some("alpha")]),
            Some(vec![None, Some("alpha beta")]),
            Some(vec![Some("alpha x beta"), Some("other")]),
            Some(vec![Some("alpha"), Some("beta")]),
            Some(vec![]),
            None,
        ] {
            if let Some(values) = row {
                for value in values {
                    text.values().append_option(value);
                }
                text.append(true);
            } else {
                text.append(false);
            }
        }
        RecordBatch::try_from_iter([
            (
                "id",
                Arc::new(Int32Array::from_iter_values(start..start + 6)) as ArrayRef,
            ),
            ("text", Arc::new(text.finish()) as ArrayRef),
        ])
        .unwrap()
    };
    let mut dataset = write(batch(0), is_stable).await;
    let granularity = DocumentGranularity::ListElement;
    build_segments(&mut dataset, granularity).await;
    let residual = batch(6);
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(residual.clone())], residual.schema()),
            Some(WriteParams {
                mode: WriteMode::Append,
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    let query = match kind {
        Kind::Match => FtsQuery::Match(
            MatchQuery::new("alpha beta".into())
                .with_column(Some("text".into()))
                .with_operator(Operator::And)
                .with_document_granularity(granularity),
        ),
        Kind::Phrase => FtsQuery::Phrase(
            PhraseQuery::new("alpha beta".into())
                .with_column(Some("text".into()))
                .with_document_granularity(granularity),
        ),
    };
    let mut scanner = dataset.scan();
    scanner
        .project(&["id"])
        .unwrap()
        .with_row_id()
        .full_text_search(FullTextSearchQuery::new_query(query))
        .unwrap();
    if filtered {
        scanner.filter("id % 3 != 1").unwrap().prefilter(true);
    }
    let plan = scanner.create_plan().await.unwrap();
    let mut owners = Vec::new();
    plan.apply(|node| {
        if node.is::<SharedFtsScorerExec>() {
            owners.push(node.clone());
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    assert_eq!(
        owners.len(),
        1,
        "mixed list plan needs an explicit corpus owner"
    );
    let owner = owners[0].downcast_ref::<SharedFtsScorerExec>().unwrap();
    let binding = owner.binding().unwrap();
    let at_path = |path: &[usize]| {
        let mut node = owner.children()[0].clone();
        for &child in path {
            node = node.children()[child].clone();
        }
        node
    };
    assert!(at_path(&binding.producer_path).is::<FlatMatchQueryExec>());
    let consumer = at_path(&binding.consumer_path);
    assert!(match kind {
        Kind::Match => consumer.is::<MatchQueryExec>(),
        Kind::Phrase => consumer.is::<PhraseQueryExec>(),
    });

    let expected: Vec<_> = (0..12)
        .filter(|row| !filtered || row % 3 != 1)
        .filter_map(|row| match row % 6 {
            0 => Some((row_id(row, is_stable), vec![0])),
            1 => Some((row_id(row, is_stable), vec![1])),
            2 if matches!(kind, Kind::Match) => Some((row_id(row, is_stable), vec![0])),
            _ => None,
        })
        .collect();
    let first = results(plan.clone()).await;
    assert_eq!(
        first
            .iter()
            .map(|(row, doc, _)| (*row, doc.clone()))
            .collect::<Vec<_>>(),
        expected
    );
    // Exercise scanner-created ownership and reconstructed ownership independently.
    // Reusing either plan must not retain a consumed producer or stale scorer state.
    let rebuilt = restore_plan(plan.clone());
    for replay in [plan, rebuilt.clone(), rebuilt] {
        assert_eq!(results(replay).await, first);
    }
}

#[rstest]
#[case::all(Selection::All, false)]
#[case::resolved(Selection::Resolved, true)]
#[case::uuids(Selection::Uuids, false)]
#[tokio::test]
async fn indexed_fts_state_list_granularity(
    #[values(Kind::Match, Kind::Phrase)] kind: Kind,
    #[case] selection: Selection,
    #[case] is_stable: bool,
) {
    let rows = [
        Some(vec![Some("alpha beta"), Some("alpha")]),
        Some(vec![None, Some("alpha beta")]),
        Some(vec![Some("alpha x beta"), Some("other")]),
        Some(vec![Some("alpha"), Some("beta")]),
        Some(vec![]),
        None,
    ];
    let mut text = ListBuilder::new(StringBuilder::new());
    for row in rows {
        if let Some(values) = row {
            for value in values {
                text.values().append_option(value);
            }
            text.append(true);
        } else {
            text.append(false);
        }
    }
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from_iter_values(0..6)) as ArrayRef,
        ),
        ("text", Arc::new(text.finish()) as ArrayRef),
    ])
    .unwrap();
    let mut dataset = write(batch, is_stable).await;
    let granularity = DocumentGranularity::ListElement;
    let segments = build_segments(&mut dataset, granularity).await;
    let dataset = Arc::new(dataset);
    macro_rules! make_leaf {
        ($ty:ty, $query:expr) => {{
            let query = $query;
            assert_eq!(query.document_granularity, None);
            match selection {
                Selection::All => <$ty>::new_with_document_granularity(
                    dataset.clone(),
                    query,
                    FtsSearchParams::default(),
                    PreFilterSource::None,
                    granularity,
                ),
                Selection::Resolved => <$ty>::new_with_segments_and_document_granularity(
                    dataset.clone(),
                    query,
                    FtsSearchParams::default(),
                    PreFilterSource::None,
                    vec![segments[1].clone()],
                    granularity,
                ),
                Selection::Uuids => <$ty>::new_with_segment_uuids_and_document_granularity(
                    dataset.clone(),
                    query,
                    FtsSearchParams::default(),
                    PreFilterSource::None,
                    vec![segments[0].uuid, segments[0].uuid],
                    granularity,
                ),
            }
        }};
    }
    let original: Arc<dyn ExecutionPlan> = match kind {
        Kind::Match => Arc::new(make_leaf!(
            MatchQueryExec,
            MatchQuery::new("alpha beta".into())
                .with_column(Some("text".into()))
                .with_operator(Operator::And)
        )),
        Kind::Phrase => Arc::new(make_leaf!(
            PhraseQueryExec,
            PhraseQuery::new("alpha beta".into())
                .with_column(Some("text".into()))
                .with_slop(1)
        )),
    };
    let rebuilt = restore_plan(original.clone());
    assert_eq!(rebuilt.schema(), original.schema());
    let original = results(original).await;
    let actual = results(rebuilt).await;
    assert_eq!(actual, original);
    let mut keys = actual
        .into_iter()
        .map(|(row, coords, _)| (row, coords))
        .collect::<Vec<_>>();
    keys.sort();
    let expected_rows = match selection {
        Selection::All => vec![(0, 0), (1, 1), (2, 0)],
        Selection::Resolved => vec![(2, 0)],
        Selection::Uuids => vec![(0, 0), (1, 1)],
    };
    assert_eq!(
        keys,
        expected_rows
            .into_iter()
            .map(|(row, doc)| (row_addr(row), vec![doc]))
            .collect::<Vec<_>>()
    );
}

#[rstest]
#[tokio::test]
async fn indexed_fts_state_overlay_and_masks(
    #[values(Kind::Match, Kind::Phrase)] kind: Kind,
    #[values(false, true)] is_stable: bool,
) {
    let mut dataset = write(
        record_batch!(
            ("id", Int32, vec![0, 1, 2, 3, 4, 5]),
            (
                "text",
                Utf8,
                vec![
                    "alpha beta",
                    "alpha beta",
                    "alpha beta",
                    "alpha beta",
                    "alpha beta",
                    "other"
                ]
            )
        )
        .unwrap(),
        is_stable,
    )
    .await;
    build_segments(&mut dataset, DocumentGranularity::Row).await;
    let dataset = commit_overlay(
        dataset,
        "indexed_state",
        1,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([0])),
        vec![Arc::new(StringArray::from(vec!["missing"]))],
    )
    .await;
    let query = match kind {
        Kind::Match => FtsQuery::Match(
            MatchQuery::new("alpha beta".into())
                .with_column(Some("text".into()))
                .with_operator(Operator::And),
        ),
        Kind::Phrase => {
            FtsQuery::Phrase(PhraseQuery::new("alpha beta".into()).with_column(Some("text".into())))
        }
    };
    let mut scanner = dataset.scan();
    scanner
        .project(&["id"])
        .unwrap()
        .with_row_id()
        .prefilter(true)
        .filter("id != 0")
        .unwrap()
        .with_row_id_prefilter(RowAddrMask::from_allowed(RowAddrTreeMap::from_iter(
            [0, 1, 2, 3, 5].map(|row| row_id(row, is_stable)),
        )))
        .full_text_search(FullTextSearchQuery::new_query(query))
        .unwrap();
    let exported = scanner.create_plan().await.unwrap();
    let stale_ids = RowAddrTreeMap::from_iter([row_id(2, is_stable)]);
    let mut checked = false;
    exported
        .apply(|node| {
            let state = if let Some(exec) = node.downcast_ref::<MatchQueryExec>() {
                Some((
                    exec.overlay_block().and_then(RowAddrMask::block_list),
                    exec.external_mask().is_some(),
                    matches!(exec.prefilter_source(), PreFilterSource::None),
                ))
            } else {
                node.downcast_ref::<PhraseQueryExec>().map(|exec| {
                    (
                        exec.overlay_block().and_then(RowAddrMask::block_list),
                        exec.external_mask().is_some(),
                        matches!(exec.prefilter_source(), PreFilterSource::None),
                    )
                })
            };
            if let Some(state) = state {
                assert_eq!(state, (Some(&stale_ids), true, false));
                checked = true;
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
    assert!(checked);
    let expected = results(exported).await;
    let actual = results(restore_plan(scanner.create_plan().await.unwrap())).await;
    assert_eq!(actual, expected);
    let mut ids = actual
        .into_iter()
        .map(|(row, _, _)| row)
        .collect::<Vec<_>>();
    ids.sort();
    assert_eq!(ids, vec![row_id(1, is_stable), row_id(3, is_stable)]);
}

#[rstest]
#[tokio::test]
async fn indexed_fts_state_prepared_canonical_vocabulary(
    #[values(false, true)] has_missing_group: bool,
) {
    let mut dataset = write(
        record_batch!((
            "text",
            Utf8,
            vec!["lance alpha", "lance beta", "lancd alpha", "lancd beta"]
        ))
        .unwrap(),
        false,
    )
    .await;
    let segments = build_segments(&mut dataset, DocumentGranularity::Row).await;
    let mut indices = Vec::new();
    for segment in &segments {
        let generic = dataset
            .open_scalar_index("text", &segment.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        indices.push(Arc::new(
            generic
                .as_any()
                .downcast_ref::<InvertedIndex>()
                .unwrap()
                .clone(),
        ));
    }
    let terms = if has_missing_group {
        vec!["lancx".into(), "zzzzzz".into()]
    } else {
        vec!["lancx".into()]
    };
    let query = MatchQuery::new(terms.join(" "))
        .with_column(Some("text".into()))
        .with_fuzziness(Some(1))
        .with_max_expansions(1)
        .with_operator(Operator::And);
    let params = FtsSearchParams::default()
        .with_fuzziness(Some(1))
        .with_max_expansions(1);
    let prepared = Arc::new(
        prepare_bm25_query(
            &indices,
            Tokens::new(terms, DocType::Text),
            &params,
            None,
            None,
        )
        .await
        .unwrap(),
    );
    assert_eq!(prepared.tokens().get_token(0), "lancd");
    assert_eq!(prepared.has_all_query_positions(), !has_missing_group);
    let dataset = Arc::new(dataset);
    let leaf = |selected: Vec<IndexMetadata>| {
        MatchQueryExec::new_with_segments_and_document_granularity(
            dataset.clone(),
            query.clone(),
            params.clone(),
            PreFilterSource::None,
            selected,
            DocumentGranularity::Row,
        )
    };
    let original = leaf(segments.clone()).with_prepared_query(prepared.clone());
    let decoded = restore_match(&original);
    assert!(!Arc::ptr_eq(
        original.prepared_query().unwrap(),
        decoded.prepared_query().unwrap()
    ));
    let expected = results(Arc::new(original)).await;
    let actual = results(Arc::new(decoded)).await;
    assert_eq!(actual, expected);
    if has_missing_group {
        assert!(actual.is_empty());
        let lost_completeness = PreparedBm25Query::from_parts(
            prepared.tokens().clone(),
            prepared.scorer().clone(),
            true,
        );
        assert_eq!(
            results(Arc::new(
                leaf(segments).with_prepared_query(Arc::new(lost_completeness))
            ))
            .await
            .len(),
            2
        );
    } else {
        assert_eq!(actual.len(), 2);
        let worker = leaf(vec![segments[0].clone()]).with_prepared_query(prepared.clone());
        assert!(results(Arc::new(restore_match(&worker))).await.is_empty());
        assert_eq!(
            results(Arc::new(leaf(vec![segments[0].clone()])))
                .await
                .len(),
            2,
            "worker-local expansion selects a different vocabulary"
        );
        let local = results(Arc::new(leaf(vec![segments[1].clone()]))).await;
        assert_eq!(
            local.iter().map(|r| r.0).collect::<Vec<_>>(),
            actual.iter().map(|r| r.0).collect::<Vec<_>>()
        );
        assert_ne!(local, actual, "worker-local BM25 statistics change scores");
    }
}

#[tokio::test]
async fn indexed_fts_state_preserves_match_groups() {
    let mut dataset = write(
        record_batch!(("text", Utf8, vec!["alpha", "beta", "alpha beta"])).unwrap(),
        false,
    )
    .await;
    build_segments(&mut dataset, DocumentGranularity::Row).await;
    let tokens = Tokens::try_from_parts(
        vec!["alpha".into(), "beta".into()],
        vec![0, 0],
        vec![0, 1],
        DocType::Text,
    )
    .unwrap();
    let scorer = Arc::new(MemBM25Scorer::new(
        4,
        3,
        std::collections::HashMap::from([("alpha".into(), 2), ("beta".into(), 2)]),
    ));
    let prepared = PreparedBm25Query::from_parts(Arc::new(tokens), scorer.clone(), true);
    let leaf = MatchQueryExec::new_with_document_granularity(
        Arc::new(dataset),
        MatchQuery::new("alpha beta".into())
            .with_column(Some("text".into()))
            .with_operator(Operator::And),
        FtsSearchParams::default(),
        PreFilterSource::None,
        DocumentGranularity::Row,
    )
    .with_prepared_query(Arc::new(prepared));
    let actual = results(Arc::new(restore_match(&leaf))).await;
    assert_eq!(actual.len(), 1);
    assert_eq!(actual[0].0, row_id(2, false));
    let original = Arc::new(leaf);
    assert_eq!(actual, results(original.clone()).await);
    let lost_groups = PreparedBm25Query::from_parts(
        Arc::new(Tokens::with_positions(
            vec!["alpha".into(), "beta".into()],
            vec![0, 0],
            DocType::Text,
        )),
        scorer,
        true,
    );
    assert_eq!(
        results(Arc::new(
            restore_match(&original).with_prepared_query(Arc::new(lost_groups))
        ))
        .await
        .len(),
        3
    );
}

#[rstest]
#[case::publication_retry(false, None, false)]
#[case::expired_publication(false, None, true)]
#[case::v0_reuse(true, None, false)]
#[case::eager_mixed_coverage(false, Some(2), false)]
#[case::eager_no_coverage(false, Some(16), false)]
#[tokio::test]
async fn fts_recovers_coverage_after_legacy_row_update(
    #[case] defer_before_update: bool,
    #[case] eager_target_rows: Option<usize>,
    #[case] clean_up_history: bool,
) {
    let dir = TempStrDir::default();
    let batch = record_batch!(
        (
            "text",
            Utf8,
            [Some("retained"), Some("needle"), None, Some("retained")]
        ),
        ("business_id", Int32, [0, 1, 2, 3]),
        ("other", Int32, [0, 1, 2, 3])
    )
    .unwrap();
    let check_retry = !defer_before_update && eager_target_rows.is_none() && !clean_up_history;
    let batch = if check_retry {
        let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            (0..4).map(|id| Some([Some(id as f32), Some(1.0)])),
            2,
        );
        RecordBatch::try_from_iter([
            ("text", batch["text"].clone()),
            ("business_id", batch["business_id"].clone()),
            ("other", batch["other"].clone()),
            ("vector", Arc::new(vectors) as ArrayRef),
        ])
        .unwrap()
    } else {
        batch
    };
    let appended = batch.slice(1, 1);
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: 1,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = if check_retry {
        InvertedIndexParams::default()
            .max_token_length(None)
            .stem(false)
    } else {
        InvertedIndexParams::default()
    };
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
    let publication_version = dataset.version_id();
    let publication_path = dataset.manifest_location().path.to_string();
    if defer_before_update {
        let metrics = compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 16,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(metrics.fragments_removed, 4);
    }
    let before = dataset.clone();
    let before_search = before
        .scan()
        .with_row_id()
        .full_text_search(FullTextSearchQuery::new("needle".into()))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(before_search.num_rows(), 1);
    assert_eq!(
        before_search[ROW_ID].as_primitive::<UInt64Type>().values(),
        &[1]
    );
    assert_eq!(
        before_search["other"].as_primitive::<Int32Type>().values(),
        &[1]
    );

    let mut updated = UpdateBuilder::new(Arc::new(dataset))
        .update_where("business_id = 1")
        .unwrap()
        .set("other", "8")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset
        .as_ref()
        .clone();
    let oracle = updated
        .scan()
        .filter("text = 'needle'")
        .unwrap()
        .with_row_id()
        .with_row_address()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(oracle.num_rows(), 1);
    assert_eq!(oracle[ROW_ID].as_primitive::<UInt64Type>().values(), &[1]);
    assert_eq!(oracle["other"].as_primitive::<Int32Type>().values(), &[8]);
    let moved_to =
        RowAddress::from(oracle[ROW_ADDR].as_primitive::<UInt64Type>().value(0)).fragment_id();
    assert!(!before.fragment_bitmap().contains(moved_to));

    // Reproduce the metadata left by 15.0.0 after the same Update. The
    // transaction neither rewrote the FTS files nor replaced the segment UUID.
    let mut stored = updated
        .table_view()
        .to_table()
        .load_index_metadata()
        .await
        .unwrap()
        .as_ref()
        .clone();
    assert_eq!(
        stored
            .iter()
            .find(|idx| idx.name == FRAG_REUSE_INDEX_NAME)
            .map(|idx| idx.index_version),
        defer_before_update.then_some(0)
    );
    let segment = stored
        .iter_mut()
        .find(|idx| idx.name == "text_idx")
        .unwrap();
    assert!(segment.results_are_row_addrs());
    let build_version = segment.dataset_version;
    let segment_uuid = segment.uuid;
    assert!(segment.fragment_bitmap.as_mut().unwrap().insert(moved_to));
    persist_fixture(&mut updated, stored).await;
    if let Some(target_rows_per_fragment) = eager_target_rows {
        let metrics = compact_files(
            &mut updated,
            CompactionOptions {
                target_rows_per_fragment,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(metrics.fragments_removed, 4);
    }
    if clean_up_history {
        assert_eq!(publication_version, build_version + 1);
        let publication = updated
            .read_transaction_by_version(publication_version)
            .await
            .unwrap()
            .expect("index publication must exist before cleanup");
        assert_eq!(publication.read_version, build_version);
        let Operation::CreateIndex { new_indices, .. } = publication.operation else {
            panic!("expected CreateIndex at version {publication_version}");
        };
        assert!(
            new_indices.iter().any(|index| {
                index.uuid == segment_uuid && index.dataset_version == build_version
            })
        );

        let policy = CleanupPolicyBuilder::default()
            .versions(vec![publication_version])
            .unwrap()
            .build();
        let removed = updated.cleanup_with_policy(policy).await.unwrap();
        assert_eq!(removed.old_versions, 1);
    }

    let query = FullTextSearchQuery::new_query(
        MatchQuery::new("retained needle".into())
            .with_column(Some("text".into()))
            .with_operator(Operator::Or)
            .with_fuzziness(Some(0))
            .into(),
    );
    let (reopened, failing) = if check_retry {
        updated
            .create_index(
                &["business_id"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
                false,
            )
            .await
            .unwrap();
        updated
            .create_index(
                &["vector"],
                IndexType::Vector,
                None,
                &VectorIndexParams::ivf_flat(1, MetricType::L2),
                false,
            )
            .await
            .unwrap();
        let (dataset, failing) =
            open_with_budgeted_failing_reads(dir.as_str(), publication_path, usize::MAX).await;
        let mut btree = dataset.scan();
        btree.filter("business_id = 1").unwrap().with_row_id();
        let plan = btree.explain_plan(false).await.unwrap();
        assert!(plan.contains("ScalarIndexQuery"), "{plan}");
        let filtered = btree.try_into_batch().await.unwrap();
        assert_eq!(filtered[ROW_ID].as_primitive::<UInt64Type>().values(), &[1]);
        assert_eq!(filtered["other"].as_primitive::<Int32Type>().values(), &[8]);
        let nearest = dataset
            .scan()
            .nearest("vector", &Float32Array::from(vec![3.0, 1.0]), 1)
            .unwrap()
            .fast_search()
            .with_row_id()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(nearest[ROW_ID].as_primitive::<UInt64Type>().values(), &[3]);
        assert_eq!(failing.load(Ordering::SeqCst), usize::MAX);
        let error = dataset
            .scan()
            .full_text_search(query.clone())
            .unwrap()
            .try_into_batch()
            .await
            .unwrap_err();
        assert!(
            matches!(error.find_root(), lance_core::Error::IO { .. }),
            "{error}"
        );
        assert!(
            error
                .to_string()
                .contains("injected transient read failure"),
            "{error}"
        );
        assert!(failing.load(Ordering::SeqCst) < usize::MAX);
        failing.store(0, Ordering::SeqCst);
        (dataset, Some(failing))
    } else {
        (
            DatasetBuilder::from_uri(dir.as_str()).load().await.unwrap(),
            None,
        )
    };
    if clean_up_history {
        let error = reopened
            .read_transaction_by_version(publication_version)
            .await
            .expect_err("expired index publication should be missing");
        assert!(
            matches!(
                error.find_root(),
                lance_core::Error::DatasetNotFound { .. }
                    | lance_core::Error::NotFound { .. }
                    | lance_core::Error::VersionNotFound { .. }
            ),
            "reading expired index publication at version {publication_version}: {error:?}"
        );
    }
    let full_scan = reopened
        .scan()
        .filter("text IN ('retained', 'needle')")
        .unwrap()
        .with_row_id()
        .with_row_address()
        .try_into_batch()
        .await
        .unwrap();
    let matches = |batch: &RecordBatch| {
        let mut rows: Vec<_> = batch[ROW_ID]
            .as_primitive::<UInt64Type>()
            .values()
            .iter()
            .copied()
            .zip(
                batch[ROW_ADDR]
                    .as_primitive::<UInt64Type>()
                    .values()
                    .iter()
                    .copied(),
            )
            .zip(
                batch["other"]
                    .as_primitive::<Int32Type>()
                    .values()
                    .iter()
                    .copied(),
            )
            .map(|((id, address), value)| (id, RowAddress::from(address), value))
            .collect();
        rows.sort_unstable_by_key(|row| row.0);
        rows
    };
    let expected = matches(&full_scan);
    assert_eq!(
        expected
            .iter()
            .map(|row| (row.0, row.2))
            .collect::<Vec<_>>(),
        [(0, 0), (1, 8), (3, 3)]
    );
    if check_retry {
        // Start cold so a committed query cannot seed the transaction's proof.
        let base = DatasetBuilder::from_uri(dir.as_str()).load().await.unwrap();
        let mut tx = base.begin_experimental_transaction().await.unwrap();
        for mut scanner in [tx.scan().unwrap(), base.scan()] {
            let hits = scanner
                .with_row_id()
                .with_row_address()
                .full_text_search(query.clone())
                .unwrap()
                .try_into_batch()
                .await
                .unwrap();
            assert_eq!(matches(&hits), expected);
        }
        let tokens = base
            .scan()
            .with_row_id()
            .filter("contains_tokens(text, 'needle')")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(tokens[ROW_ID].as_primitive::<UInt64Type>().values(), &[1]);
        tx.append(vec![appended]).await.unwrap();
        let hits = tx
            .scan()
            .unwrap()
            .with_row_id()
            .with_row_address()
            .full_text_search(query.clone())
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let rows = matches(&hits);
        assert_eq!(rows.len(), 4);
        assert_eq!(&rows[..3], expected.as_slice());
        assert_eq!((rows[3].0, rows[3].2), (base.manifest().next_row_id, 1));
    }
    let dirty = expected[1].1.fragment_id();
    if eager_target_rows.is_some() {
        assert_eq!(expected[2].1.fragment_id(), dirty);
    }
    if eager_target_rows == Some(2) {
        assert_ne!(expected[0].1.fragment_id(), dirty);
    }
    for dataset in [&reopened, &updated] {
        let mut scanner = dataset.scan();
        scanner.with_fts_index_name("text_idx").unwrap();
        scanner
            .with_row_id()
            .with_row_address()
            .full_text_search(query.clone())
            .unwrap();
        let actual = scanner.try_into_batch().await.unwrap();
        assert_eq!(matches(&actual), expected);

        scanner.fast_search();
        let fast = scanner.try_into_batch().await.unwrap();
        let indexed: Vec<_> = expected
            .iter()
            .copied()
            .filter(|row| row.1.fragment_id() != dirty)
            .collect();
        assert_eq!(matches(&fast), indexed);
    }
    if let Some(failing) = failing {
        // The successful proof remains pinned, even when a later query
        // cannot fetch the same historical transaction again.
        failing.store(usize::MAX, Ordering::SeqCst);
    }
    let stats = reopened
        .index_scan_statistics(
            "text_idx",
            IndexScanStatisticsOptions::default().with_segment_stats(true),
        )
        .await
        .unwrap();
    assert_eq!(
        stats.coverage.unwrap().uncovered_fragment_ids,
        [dirty].into_iter().collect()
    );

    if eager_target_rows == Some(2) {
        let mut reopened = reopened;
        let read_version = reopened.version_id();
        // Append must replace the segment's false claim before supplying the
        // missing postings. The same fragment already has an indexed donor.
        reopened
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        let optimized = DatasetBuilder::from_uri(dir.as_str()).load().await.unwrap();
        let segments = optimized.load_indices_by_name("text_idx").await.unwrap();
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].dataset_version, read_version);
        assert_eq!(
            segments[0].fragment_bitmap.as_ref(),
            Some(optimized.fragment_bitmap().as_ref())
        );
        let mut scanner = optimized.scan();
        scanner
            .with_row_id()
            .with_row_address()
            .full_text_search(query)
            .unwrap();
        assert_eq!(matches(&scanner.try_into_batch().await.unwrap()), expected);
        scanner.fast_search();
        assert_eq!(matches(&scanner.try_into_batch().await.unwrap()), expected);
    }
}

async fn fts_after_unrelated_update(
    path: &str,
    texts: &[Option<&str>],
    predicate: &str,
) -> (Dataset, u64) {
    let values: Vec<_> = (0..texts.len() as i32).collect();
    let batch = record_batch!(("text", Utf8, texts.to_vec()), ("other", Int32, values)).unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        path,
        Some(WriteParams {
            max_rows_per_file: 1,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let build_version = dataset.version_id();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_idx".into()),
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let updated = UpdateBuilder::new(Arc::new(dataset))
        .update_where(predicate)
        .unwrap()
        .set("other", "8")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset
        .as_ref()
        .clone();
    (updated, build_version)
}

async fn needle_matches(dataset: &Dataset, fast_search: bool) -> Vec<(u64, i32)> {
    let mut scanner = dataset.scan();
    scanner
        .with_row_id()
        .full_text_search(FullTextSearchQuery::new("needle".into()))
        .unwrap();
    if fast_search {
        scanner.fast_search();
    }
    let batch = scanner.try_into_batch().await.unwrap();
    let ids = batch[ROW_ID].as_primitive::<UInt64Type>().values();
    let values = batch["other"].as_primitive::<Int32Type>().values();
    let mut matches: Vec<_> = ids.iter().copied().zip(values.iter().copied()).collect();
    matches.sort_unstable();
    matches
}

#[tokio::test]
async fn fts_merge_rescans_unverified_legacy_coverage() {
    let dir = TempStrDir::default();
    let (mut dataset, _) =
        fts_after_unrelated_update(dir.as_str(), &[Some("other"), Some("needle")], "other = 1")
            .await;
    // PyLance 15.0.0 claimed the update destination without indexing the moved document.
    let mut stored = load_all_indices(&dataset).await.unwrap().as_ref().clone();
    let index = stored.iter_mut().find(|s| s.name == "text_idx").unwrap();
    assert!(
        index
            .fragment_bitmap
            .as_mut()
            .unwrap()
            .insert(dataset.fragment_bitmap().max().unwrap())
    );
    persist_fixture(&mut dataset, stored).await;

    // A refresh on the other fragment advances the merged segment's watermark.
    dataset = commit_overlay(
        dataset,
        "refresh",
        0,
        &[0],
        OverlayCoverage::dense([0].into_iter().collect()),
        vec![Arc::new(StringArray::from(vec!["fresh"]))],
    )
    .await;
    assert_eq!(needle_matches(&dataset, false).await, [(1, 8)]);
    assert!(needle_matches(&dataset, true).await.is_empty());

    let raw = dataset
        .load_indices()
        .await
        .unwrap()
        .iter()
        .find(|s| s.name == "text_idx")
        .unwrap()
        .clone();
    let merged = dataset
        .merge_existing_index_segments(vec![raw])
        .await
        .unwrap();
    assert_eq!(
        merged.fragment_bitmap.as_ref(),
        Some(dataset.fragment_bitmap().as_ref())
    );
    dataset
        .commit_existing_index_segments("text_idx", "text", vec![merged])
        .await
        .unwrap();
    assert_eq!(needle_matches(&dataset, false).await, [(1, 8)]);
    assert_eq!(needle_matches(&dataset, true).await, [(1, 8)]);
}

#[rstest]
#[case::default_optimize("other = 1", false, [(0, 0), (1, 8)])]
#[case::append_then_merge("other = 1", true, [(0, 0), (1, 8)])]
#[case::bulk_update("true", false, [(0, 8), (1, 8)])]
#[tokio::test]
async fn fts_optimize_keeps_verified_current_writer_rows(
    #[case] predicate: &str,
    #[case] append_first: bool,
    #[case] expected: [(u64, i32); 2],
) {
    let dir = TempStrDir::default();
    let (mut dataset, _) =
        fts_after_unrelated_update(dir.as_str(), &[Some("needle"); 2], predicate).await;
    let options = if append_first {
        let before = dataset.load_indices_by_name("text_idx").await.unwrap();
        assert_eq!(before.len(), 1);
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        let after = dataset.load_indices_by_name("text_idx").await.unwrap();
        assert_eq!(after.len(), 2);
        assert!(after.iter().any(|segment| segment.uuid == before[0].uuid));
        assert_eq!(needle_matches(&dataset, true).await, expected);
        OptimizeOptions::merge(2)
    } else {
        OptimizeOptions::default()
    };
    let read_version = dataset.version_id();
    dataset.optimize_indices(&options).await.unwrap();
    let reopened = DatasetBuilder::from_uri(dir.as_str()).load().await.unwrap();
    let segments = reopened.load_indices_by_name("text_idx").await.unwrap();
    assert_eq!(segments.len(), 1);
    assert_eq!(segments[0].dataset_version, read_version);
    assert_eq!(needle_matches(&reopened, false).await, expected);
    assert_eq!(needle_matches(&reopened, true).await, expected);
}

#[rstest]
#[case::complete(Some("needle"), vec![(0, 0), (1, 8), (2, 8)], vec![(0, 0), (1, 8), (2, 8)])]
#[case::missing_document(None, vec![(0, 0), (1, 8)], vec![(0, 0)])]
#[tokio::test]
async fn fts_reopens_merge_with_an_old_watermark(
    #[case] last_text: Option<&str>,
    #[case] expected: Vec<(u64, i32)>,
    #[case] indexed: Vec<(u64, i32)>,
) {
    let dir = TempStrDir::default();
    let (mut dataset, build_version) = fts_after_unrelated_update(
        dir.as_str(),
        &[Some("needle"), Some("needle"), last_text],
        "other > 0",
    )
    .await;
    let updated_fragment = dataset
        .fragments()
        .iter()
        .find(|fragment| fragment.physical_rows == Some(2))
        .expect("the two updated rows should share one fragment")
        .clone();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    let sources = dataset.load_indices_by_name("text_idx").await.unwrap();
    assert_eq!(sources.len(), 2);
    assert_eq!(needle_matches(&dataset, true).await, expected);
    let source_uuids: Vec<_> = sources.iter().map(|source| source.uuid).collect();
    let mut merged = dataset
        .merge_existing_index_segments(sources)
        .await
        .unwrap();
    assert!(!source_uuids.contains(&merged.uuid));
    assert_eq!(merged.dataset_version, dataset.version_id());
    // Reproduce a historical merge that recorded the oldest source version.
    merged.dataset_version = build_version;
    dataset
        .commit_existing_index_segments("text_idx", "text", vec![merged])
        .await
        .unwrap();

    let reopened = DatasetBuilder::from_uri(dir.as_str()).load().await.unwrap();
    let stored = load_all_indices(&reopened).await.unwrap();
    let segments: Vec<_> = stored
        .iter()
        .filter(|segment| segment.name == "text_idx")
        .collect();
    assert_eq!(segments.len(), 1);
    assert_eq!(segments[0].dataset_version, build_version);
    assert_eq!(
        reopened.find_fragment(updated_fragment.id),
        Some(&updated_fragment)
    );
    assert!(
        segments[0]
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .contains(updated_fragment.id as u32)
    );
    assert_eq!(needle_matches(&reopened, false).await, expected);
    assert_eq!(needle_matches(&reopened, true).await, indexed);
}

#[tokio::test]
async fn fts_optimize_rebase_leaves_later_row_move_uncovered() {
    let dir = TempStrDir::default();
    let (dataset, _) =
        fts_after_unrelated_update(dir.as_str(), &[Some("needle"); 2], "other = 1").await;
    let options = OptimizeOptions::default();
    let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
    let [task] = plan.tasks.as_slice() else {
        panic!("expected one stable-row-ID FTS task");
    };
    let [merge] = plan.merges.as_slice() else {
        panic!("expected one FTS merge");
    };
    let planned_fragments = dataset.fragment_bitmap().clone();
    let mut newer = UpdateBuilder::new(Arc::new(dataset))
        .update_where("other = 0")
        .unwrap()
        .set("other", "9")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap()
        .new_dataset
        .as_ref()
        .clone();
    let task_result = task.execute(&newer).await.unwrap().unwrap();
    assert_eq!(task_result.read_version, plan.read_version);
    assert_eq!(task_result.segment.dataset_version, plan.read_version);
    assert_eq!(
        task_result.segment.fragment_bitmap.as_ref(),
        Some(planned_fragments.as_ref())
    );
    let task_uuid = task_result.segment.uuid;
    let result = merge
        .execute(&newer, &[task_result])
        .await
        .unwrap()
        .unwrap();
    assert_eq!(result.segment.uuid, task_uuid);
    assert_eq!(result.read_version, plan.read_version);
    commit_optimize_indices(&mut newer, vec![result], &options)
        .await
        .unwrap();

    let reopened = DatasetBuilder::from_uri(dir.as_str()).load().await.unwrap();
    assert_eq!(needle_matches(&reopened, false).await, [(0, 9), (1, 8)]);
    assert_eq!(needle_matches(&reopened, true).await, [(1, 8)]);
}

#[rstest]
#[case::positions(vec![0, 1], vec![0])]
#[case::groups(vec![0], vec![])]
#[test]
fn indexed_fts_state_rejects_malformed_tokens(
    #[case] positions: Vec<u32>,
    #[case] groups: Vec<u32>,
) {
    let error = Tokens::try_from_parts(vec!["alpha".into()], positions, groups, DocType::Text)
        .err()
        .expect("invalid token shape");
    assert!(
        matches!(error, lance_core::Error::InvalidInput { .. }),
        "{error}"
    );
    assert!(error.to_string().contains("lengths must agree"), "{error}");
}
