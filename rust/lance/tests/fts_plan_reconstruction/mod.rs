// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use arrow_array::builder::{ListBuilder, StringBuilder};
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, UInt64Type};
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, Int32Array, LargeStringArray, RecordBatch,
    RecordBatchIterator, StringArray, UInt64Array, record_batch,
};
use arrow_schema::{ArrowError, DataType, Field, Schema};
use arrow_select::concat::concat_batches;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::datasource::memory::MemorySourceConfig;
use datafusion::execution::TaskContext;
use datafusion::physical_plan::empty::EmptyExec;
use datafusion::physical_plan::{ExecutionPlan, collect};
use futures::FutureExt;
use lance::dataset::WriteParams;
use lance::dataset::retrieval::{
    CheckedIndexedBm25, FtsCandidates, MaskDomain, RowIdMode, ScoreDomain, resolve_fts_target,
    search_prepared_fts_segments,
};
use lance::dataset::scanner::QueryFilter;
use lance::index::DatasetIndexExt;
use lance::io::exec::PreFilterSource;
use lance::io::exec::fts::{FlatCombinedFieldsExec, FlatStatsScope, MatchQueryExec};
use lance::pb::FtsGlobalStatisticsProto;
use lance::{Dataset, Error, Result};
use lance_arrow::json::{ARROW_JSON_EXT_NAME, JSON_EXT_NAME, JsonArray, JsonEncoding, json_field};
use lance_arrow::{ARROW_EXT_NAME_KEY, FixedSizeListArrayExt, RecordBatchExt};
use lance_core::utils::address::RowAddress;
use lance_core::{ROW_ADDR, ROW_ID};
use lance_index::IndexType;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::FullTextSearchQuery;
use lance_index::scalar::inverted::query::{
    BooleanQuery, BoostQuery, CombinedFieldsQuery, FtsQuery, FtsSearchParams, MatchQuery,
    MultiMatchQuery, Occur, Operator, try_collect_query_tokens,
};
use lance_index::scalar::inverted::{
    DocumentGranularity, Language, tokenizer::InvertedIndexParams,
};
use lance_select::{IndexExprResult, RowAddrMask, result::IndexExprResultWireFormat};
use prost::Message;
use roaring::RoaringBitmap;
use rstest::rstest;
use uuid::Uuid;

#[rstest]
#[case::direct("direct")]
#[case::boolean("boolean")]
#[case::negative("negative")]
#[case::boost("boost")]
#[case::multi_match("multi_match")]
#[case::filter("filter")]
#[case::postfilter("postfilter")]
#[case::named_index("named_index")]
#[tokio::test]
async fn test_json_path_rejects_text_column(#[case] wrapper: &str) {
    let vectors =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0; 8]), 2).unwrap();
    let batch = record_batch!((
        "text",
        Utf8,
        vec![
            Some("the json query prefix is not a real match target"),
            None,
            Some("another json row"),
            Some(",json,ordinary text"),
        ]
    ))
    .unwrap()
    .try_with_column(
        Field::new("vector", vectors.data_type().clone(), false),
        Arc::new(vectors),
    )
    .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_fts".to_owned()),
            &InvertedIndexParams::default().lower_case(false).stem(false),
            true,
        )
        .await
        .unwrap();

    if wrapper == "direct" {
        let literal = MatchQuery::new(",json,ordinary".to_owned())
            .with_column(Some("text".to_owned()))
            .with_operator(Operator::And);
        let result = dataset
            .scan()
            .full_text_search(FullTextSearchQuery::new_query(literal.into()))
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(result.num_rows(), 1);
        assert_eq!(
            result["text"].as_string::<i32>().value(0),
            ",json,ordinary text"
        );
    }

    let invalid = MatchQuery::new("json".to_owned())
        .with_column(Some("text".to_owned()))
        .with_json_path("code")
        .unwrap();
    let ordinary = MatchQuery::new("json".to_owned()).with_column(Some("text".to_owned()));
    let query = match wrapper {
        "boolean" => BooleanQuery::new(vec![(Occur::Must, invalid.into())]).into(),
        "negative" => BooleanQuery::new(vec![
            (Occur::Must, ordinary.into()),
            (Occur::MustNot, invalid.into()),
        ])
        .into(),
        "boost" => BoostQuery::new(ordinary.into(), invalid.into(), None).into(),
        "multi_match" => MultiMatchQuery {
            match_queries: vec![invalid],
        }
        .into(),
        _ => invalid.into(),
    };
    let query = FullTextSearchQuery::new_query(query);
    let mut scanner = dataset.scan();
    if matches!(wrapper, "filter" | "postfilter") {
        scanner
            .nearest("vector", &Float32Array::from(vec![0.0, 0.0]), 4)
            .unwrap()
            .prefilter(wrapper == "filter")
            .filter_query(QueryFilter::Fts(query))
            .unwrap();
    } else {
        scanner.full_text_search(query).unwrap();
    }
    if wrapper == "named_index" {
        scanner.with_fts_index_name("text_fts".to_owned()).unwrap();
    }
    let error = scanner.try_into_batch().await.unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(error.to_string().contains("json_path"), "{error}");
    assert!(error.to_string().contains("text"), "{error}");
}

#[rstest]
#[case::jsonb(DataType::LargeBinary)]
#[case::arrow_json(DataType::Utf8)]
#[case::large_arrow_json(DataType::LargeUtf8)]
#[tokio::test]
async fn bm25f_json_append_preserves_matches(#[case] storage: DataType) {
    let docs = [
        Some(r#"{"title":"alpha"}"#),
        Some(r#"{"title":"noise"}"#),
        Some(r#"{"title":"alpha"}"#),
        None,
    ];
    let other = [
        Some(r#"{"title":"alpha"}"#),
        None,
        Some(r#"{"title":"noise"}"#),
        Some("{}"),
    ];
    let values = |items: &[Option<&str>]| -> ArrayRef {
        match storage {
            DataType::LargeBinary => Arc::new(
                JsonArray::try_from_iter(items.iter().copied())
                    .unwrap()
                    .into_inner(),
            ),
            DataType::Utf8 => Arc::new(StringArray::from(items.to_vec())),
            DataType::LargeUtf8 => Arc::new(LargeStringArray::from(items.to_vec())),
            _ => unreachable!(),
        }
    };
    let field = |name| match storage {
        DataType::LargeBinary => json_field(name, true),
        _ => Field::new(name, storage.clone(), true).with_metadata(HashMap::from([(
            ARROW_EXT_NAME_KEY.to_owned(),
            ARROW_JSON_EXT_NAME.to_owned(),
        )])),
    };
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        field("doc"),
        field("other"),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2, 3])),
            values(&docs),
            values(&other),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.slice(0, 2))], schema.clone()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    let params = InvertedIndexParams::new("simple".into(), Language::English)
        .lower_case(true)
        .stem(false)
        .remove_stop_words(false)
        .ascii_folding(false)
        .max_token_length(None);
    for column in ["doc", "other"] {
        dataset
            .create_index(&[column], IndexType::Inverted, None, &params, true)
            .await
            .unwrap();
    }
    let search = |dataset: &Dataset| {
        let mut scanner = dataset.scan();
        scanner.project(&["id"]).unwrap();
        scanner
            .full_text_search(FullTextSearchQuery::new_query(FtsQuery::CombinedFields(
                CombinedFieldsQuery::try_new(
                    "title,str,alpha".into(),
                    vec!["doc".into(), "other".into()],
                )
                .unwrap(),
            )))
            .unwrap();
        scanner
    };
    let scores = |batch: &RecordBatch| -> BTreeMap<i32, f32> {
        let ids = batch["id"].as_any().downcast_ref::<Int32Array>().unwrap();
        let scores = batch["_score"]
            .as_any()
            .downcast_ref::<arrow_array::Float32Array>()
            .unwrap();
        ids.values()
            .iter()
            .copied()
            .zip(scores.values().iter().copied())
            .collect()
    };
    assert_eq!(
        scores(&search(&dataset).try_into_batch().await.unwrap())
            .keys()
            .copied()
            .collect::<Vec<_>>(),
        vec![0]
    );

    dataset
        .append(
            RecordBatchIterator::new([Ok(batch.slice(2, 2))], schema),
            None,
        )
        .await
        .unwrap();
    let plan = search(&dataset).create_plan().await.unwrap();
    let mut flat_nodes = 0;
    plan.apply(|node| {
        if let Some(flat) = node.downcast_ref::<FlatCombinedFieldsExec>() {
            flat_nodes += 1;
            let input = flat.children()[0].schema();
            for column in ["doc", "other"] {
                // Stored JSON reaches the flat converter with its JSONB metadata.
                assert_eq!(
                    JsonEncoding::of_field(input.field_with_name(column).unwrap()),
                    Some(JsonEncoding::Jsonb)
                );
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    assert_eq!(flat_nodes, 1);
    let mixed = scores(&search(&dataset).try_into_batch().await.unwrap());
    assert_eq!(mixed.keys().copied().collect::<Vec<_>>(), vec![0, 2]);

    for column in ["doc", "other"] {
        dataset
            .create_index(&[column], IndexType::Inverted, None, &params, true)
            .await
            .unwrap();
    }
    let indexed = scores(&search(&dataset).try_into_batch().await.unwrap());
    assert_eq!(
        mixed.keys().collect::<Vec<_>>(),
        indexed.keys().collect::<Vec<_>>()
    );
    for (id, score) in mixed {
        assert!(
            (score - indexed[&id]).abs() < 1e-6,
            "row {id}: {score} != {}",
            indexed[&id]
        );
    }
}

#[rstest]
#[case::plain_large_binary(DataType::LargeBinary, None)]
#[case::wrong_extension(DataType::LargeBinary, Some("other.binary"))]
#[case::wrong_storage(DataType::Binary, Some(JSON_EXT_NAME))]
#[tokio::test]
async fn bm25f_json_rejects_non_json_binary(
    #[case] storage: DataType,
    #[case] extension: Option<&str>,
) {
    let documents = Arc::new(
        JsonArray::try_from_iter([Some(r#"{"title":"alpha"}"#)])
            .unwrap()
            .into_inner(),
    );
    let schema = Arc::new(Schema::new(vec![json_field("doc", true)]));
    let batch = RecordBatch::try_new(schema.clone(), vec![documents]).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();
    let mut field = Field::new("doc", storage, true);
    if let Some(extension) = extension {
        field = field.with_metadata(HashMap::from([(
            ARROW_EXT_NAME_KEY.into(),
            extension.into(),
        )]));
    }
    let input = Arc::new(EmptyExec::new(Arc::new(Schema::new(vec![
        lance_core::ROW_ADDR_FIELD.clone(),
        field,
    ]))));
    let error = FlatCombinedFieldsExec::try_new(
        Arc::new(dataset),
        CombinedFieldsQuery::try_new("title,str,alpha".into(), vec!["doc".into()]).unwrap(),
        FtsSearchParams::default(),
        input,
        RoaringBitmap::from_iter([0]),
        FlatStatsScope::WholeCorpus,
        PreFilterSource::None,
    )
    .unwrap_err();
    assert!(
        matches!(error, lance_core::Error::InvalidInput { .. }),
        "{error}"
    );
    assert!(error.to_string().contains("incompatible type"), "{error}");
}

#[tokio::test]
async fn bm25f_quoted_root_reconstruction() {
    let mut builder = ListBuilder::new(StringBuilder::new());
    builder.values().append_value("alpha");
    builder.append(true);
    let documents = Arc::new(builder.finish());
    let root = Field::new("docs`raw", documents.data_type().clone(), true);
    let schema = Arc::new(Schema::new(vec![root.clone()]));
    let batch = RecordBatch::try_new(schema.clone(), vec![documents]).unwrap();
    let dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        None,
    )
    .await
    .unwrap();
    let input_schema = Arc::new(Schema::new(vec![root, lance_core::ROW_ADDR_FIELD.clone()]));

    // The query encodes a path, while the decoded input carries its literal root.
    FlatCombinedFieldsExec::try_new(
        Arc::new(dataset),
        CombinedFieldsQuery::try_new("alpha".into(), vec!["`docs``raw`".into()]).unwrap(),
        FtsSearchParams::default(),
        Arc::new(EmptyExec::new(input_schema)),
        RoaringBitmap::from_iter([0]),
        FlatStatsScope::WholeCorpus,
        PreFilterSource::None,
    )
    .unwrap();
}

fn batch_reader(
    batch: RecordBatch,
) -> RecordBatchIterator<std::vec::IntoIter<std::result::Result<RecordBatch, ArrowError>>> {
    let schema = batch.schema();
    RecordBatchIterator::new(vec![Ok(batch)].into_iter(), schema)
}

// ---------------------------------------------------------------------------
// Checked import of exported V1 global BM25 statistics (CheckedIndexedBm25).
// ---------------------------------------------------------------------------

/// Two-fragment fixture with deliberately different term frequencies between
/// segments: "apple" is common in fragment 0 and rare in fragment 1, so
/// recipient-local corpus statistics observably differ from the shared ones.
async fn checked_bm25_dataset(row_id_mode: RowIdMode) -> Arc<Dataset> {
    let batch1 = arrow_array::record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        (
            "text",
            Utf8,
            ["apple apple apple", "apple apple", "apple", "banana cherry"]
        )
    )
    .unwrap();
    let batch2 = arrow_array::record_batch!(
        ("id", Int32, [4, 5, 6, 7]),
        (
            "text",
            Utf8,
            [
                "apple banana",
                "banana banana cherry",
                "cherry cherry",
                "plain document"
            ]
        )
    )
    .unwrap();
    let mut ds = Dataset::write(
        batch_reader(batch1),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: row_id_mode == RowIdMode::StableRowId,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    ds.create_index(
        &["text"],
        IndexType::Inverted,
        None,
        &InvertedIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    ds.append(batch_reader(batch2), None).await.unwrap();
    ds.optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    Arc::new(ds)
}

fn checked_bm25_query(terms: &str, operator: Operator) -> FullTextSearchQuery {
    let query = MatchQuery::new(terms.to_string())
        .with_column(Some("text".to_string()))
        .with_operator(operator)
        .with_fuzziness(Some(0));
    FullTextSearchQuery::new_query(query.into())
}

#[rstest]
#[case::scalar_ids(true, MaskDomain::RowId)]
#[case::scalar_addresses(true, MaskDomain::RowAddress)]
#[case::filtered_ids(false, MaskDomain::RowId)]
#[case::filtered_addresses(false, MaskDomain::RowAddress)]
#[tokio::test]
async fn reconstructed_match_preserves_identity_domains(
    #[case] is_scalar: bool,
    #[case] domain: MaskDomain,
) {
    let ds = checked_bm25_dataset(RowIdMode::StableRowId).await;
    // IDs 4 and 5 live in the second fragment, at offsets 0 and 1.
    let addr = u64::from(RowAddress::first_row(1));
    let (column, identities) = match domain {
        MaskDomain::RowId => (ROW_ID, [0, 4, 5]),
        MaskDomain::RowAddress => (
            ROW_ADDR,
            [0, addr, u64::from(RowAddress::new_from_parts(1, 1))],
        ),
    };
    let batch = if is_scalar {
        IndexExprResult::exact(RowAddrMask::from_allowed(identities.into_iter().collect()))
            .with_domain(domain)
            .serialize(
                &RoaringBitmap::from_iter([0, 1]),
                IndexExprResultWireFormat::TwoMask,
            )
            .unwrap()
    } else {
        record_batch!((column, UInt64, identities.to_vec())).unwrap()
    };
    let schema = batch.schema();
    let child = MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None).unwrap();
    let source = if is_scalar {
        PreFilterSource::ScalarIndexQuery(child)
    } else {
        PreFilterSource::FilteredRowIds(child)
    };

    // Each input removes a distinct matching row. The source excludes 1, the
    // external mask excludes 0 and the overlay invalidates the posting for 5.
    let terms = "apple banana";
    let exec = MatchQueryExec::new_with_document_granularity(
        ds.clone(),
        MatchQuery::new(terms.into())
            .with_column(Some("text".into()))
            .with_operator(Operator::Or)
            .with_fuzziness(Some(0)),
        FtsSearchParams::default(),
        source,
        DocumentGranularity::Row,
    )
    .with_external_mask(Some(Arc::new(RowAddrMask::from_allowed(
        [1, 4, 5].into_iter().collect(),
    ))))
    .with_overlay_block(RowAddrMask::from_block([5].into_iter().collect()));

    let schema = exec.schema();
    let batches = collect(Arc::new(exec), Arc::new(TaskContext::default()))
        .await
        .unwrap();
    let raw = concat_batches(&schema, &batches).unwrap();
    assert!(raw.column_by_name(ROW_ID).is_none());
    assert_eq!(raw[ROW_ADDR].as_primitive::<UInt64Type>().values(), &[addr]);

    let mut scan = ds.scan();
    scan.full_text_search(checked_bm25_query(terms, Operator::Or))
        .unwrap()
        .with_row_id_prefilter(RowAddrMask::from_allowed([4].into_iter().collect()))
        .with_row_id()
        .with_row_address();
    let projected = scan.try_into_batch().await.unwrap();
    assert_eq!(
        projected[ROW_ID].as_primitive::<UInt64Type>().values(),
        &[4]
    );
    assert_eq!(projected[ROW_ADDR].as_ref(), raw[ROW_ADDR].as_ref());
    assert_eq!(projected["_score"].as_ref(), raw["_score"].as_ref());
}

async fn export_global_statistics(dataset: &Dataset, query: &FullTextSearchQuery) -> Vec<u8> {
    let mut scanner = dataset.scan();
    scanner.full_text_search(query.clone()).unwrap();
    scanner.fts_global_statistics().await.unwrap()
}

fn decode_statistics(encoded: &[u8]) -> FtsGlobalStatisticsProto {
    prost::Message::decode(encoded).unwrap()
}

fn score_map(candidates: &FtsCandidates) -> HashMap<u64, f32> {
    candidates
        .row_ids
        .iter()
        .copied()
        .zip(candidates.scores.iter().copied())
        .collect()
}

/// Independently prepared full-index reference: fresh vocabulary preparation
/// over the complete corpus through the existing retrieval primitives, never
/// through the consumer under test.
async fn full_index_reference(
    dataset: &Arc<Dataset>,
    query_text: &str,
    operator: Operator,
) -> FtsCandidates {
    let target = resolve_fts_target(
        dataset,
        "text",
        DocumentGranularity::Row,
        None,
        None,
        None,
        &NoOpMetricsCollector,
    )
    .await
    .unwrap();
    let mut tokenizer = target.segments[0].index.tokenizer();
    let tokens = try_collect_query_tokens(query_text, &mut tokenizer).unwrap();
    let params = FtsSearchParams::default();
    let prepared = target
        .prepare_query(tokens, &params, operator, None, &NoOpMetricsCollector)
        .await
        .unwrap();
    search_prepared_fts_segments(
        &target,
        Arc::new(prepared),
        params,
        operator,
        None,
        MaskDomain::RowId,
        Arc::new(NoOpMetricsCollector),
    )
    .await
    .unwrap()
}

async fn import_checked_bm25(
    dataset: &Arc<Dataset>,
    query: &FullTextSearchQuery,
    encoded: &[u8],
) -> Result<CheckedIndexedBm25> {
    CheckedIndexedBm25::try_from_bytes(dataset.clone(), "text_idx", query, encoded, 1024 * 1024)
        .await
}

#[tokio::test]
async fn bm25_import_debug_omits_query_terms_and_scorer() {
    let ds = checked_bm25_dataset(RowIdMode::StableRowId).await;
    let sentinel = "privacysentinelxyqz";
    let query = checked_bm25_query(sentinel, Operator::Or);
    let encoded = export_global_statistics(&ds, &query).await;
    assert!(
        decode_statistics(&encoded)
            .terms
            .iter()
            .any(|term| term == sentinel)
    );
    let checked = import_checked_bm25(&ds, &query, &encoded).await.unwrap();

    for output in [format!("{checked:?}"), format!("{checked:#?}")] {
        assert!(!output.contains(sentinel));
        assert!(!output.contains("token_docs"));
        assert!(!output.contains("MemBM25Scorer"));
        assert!(!output.contains("PreparedBm25Query"));
        assert!(output.contains("dataset_version"));
        assert!(output.contains("token_count"));
    }
}

#[tokio::test]
async fn bm25_import_rejects_json_path_on_text_column() {
    let ds = checked_bm25_dataset(RowIdMode::StableRowId).await;
    let query = checked_bm25_query("apple", Operator::Or);
    let encoded = export_global_statistics(&ds, &query).await;
    let FtsQuery::Match(leaf) = query.query else {
        unreachable!()
    };
    let query =
        FullTextSearchQuery::new_query(leaf.with_json_path("privatepathsentinel").unwrap().into());
    let err = import_checked_bm25(&ds, &query, &encoded)
        .await
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }));
    assert!(err.to_string().contains("json_path requires a JSON column"));
    assert!(!err.to_string().contains("privatepathsentinel"));
}

#[rstest]
#[case::vocabulary_order("vocabulary_order", "shared terms")]
#[case::index_name("index_name", "does not match the expected index")]
#[case::column("column", "does not match the expected column")]
#[case::foreign_segment("foreign_segment", "segment set does not match")]
#[case::duplicate_assignment("duplicate_assignment", "more than once")]
#[case::foreign_assignment("foreign_assignment", "not part of the validated corpus")]
#[tokio::test]
async fn bm25_import_errors_omit_sensitive_payload(#[case] invalid: &str, #[case] message: &str) {
    let ds = checked_bm25_dataset(RowIdMode::StableRowId).await;
    let sentinel = "privacysentinelxyqz";
    let query = checked_bm25_query(sentinel, Operator::Or);
    let encoded = export_global_statistics(&ds, &query).await;
    let mut statistics = decode_statistics(&encoded);
    let foreign = Uuid::nil();
    let err = match invalid {
        "duplicate_assignment" | "foreign_assignment" => {
            let checked = import_checked_bm25(&ds, &query, &encoded).await.unwrap();
            let segment = checked.corpus_segment_uuids()[0];
            let assignment = if invalid == "duplicate_assignment" {
                vec![segment, segment]
            } else {
                vec![foreign]
            };
            checked
                .search_indexed_segments(
                    &assignment,
                    None,
                    None,
                    MaskDomain::RowId,
                    Arc::new(NoOpMetricsCollector),
                )
                .await
                .unwrap_err()
        }
        _ => {
            match invalid {
                "vocabulary_order" => statistics.terms.push(sentinel.to_string()),
                "index_name" => statistics.corpora[0].index_name = sentinel.to_string(),
                "column" => statistics.corpora[0].column = sentinel.to_string(),
                "foreign_segment" => {
                    statistics.corpora[0].segment_uuids = vec![foreign.as_bytes().to_vec()];
                }
                _ => unreachable!(),
            }
            import_checked_bm25(&ds, &query, &statistics.encode_to_vec())
                .await
                .unwrap_err()
        }
    };
    assert!(matches!(err, Error::InvalidInput { .. }));
    assert!(err.to_string().contains(message), "{err}");
    for output in [err.to_string(), format!("{err:?}"), format!("{err:#?}")] {
        assert!(!output.contains(sentinel), "{output}");
        assert!(!output.contains(&foreign.to_string()), "{output}");
        for bytes in &statistics.corpora[0].segment_uuids {
            let segment = Uuid::from_slice(bytes).unwrap();
            assert!(!output.contains(&segment.to_string()), "{output}");
        }
    }
}

#[rstest]
#[case::or(Operator::Or, "apple banana")]
#[case::and(Operator::And, "apple banana")]
#[case::repeated_groups(Operator::And, "apple banana apple")]
#[case::empty_query(Operator::Or, "")]
#[tokio::test]
async fn bm25_import_shared_statistics_match_full_index_reference(
    #[case] operator: Operator,
    #[case] query_text: &str,
    #[values(RowIdMode::StableRowId, RowIdMode::PhysicalRowAddr)] row_id_mode: RowIdMode,
) {
    let ds = checked_bm25_dataset(row_id_mode).await;
    let query = checked_bm25_query(query_text, operator);
    let encoded = export_global_statistics(&ds, &query).await;
    let imported = import_checked_bm25(&ds, &query, &encoded).await.unwrap();

    // The complete corpus set the payload claims must match the resolved
    // index, and the context must expose it sorted.
    let segments = ds.load_indices_by_name("text_idx").await.unwrap();
    assert_eq!(segments.len(), 2);
    let mut expected_uuids = segments
        .iter()
        .map(|segment| segment.uuid)
        .collect::<Vec<_>>();
    expected_uuids.sort_unstable();
    assert_eq!(imported.corpus_segment_uuids(), expected_uuids.as_slice());
    assert_eq!(imported.index_name(), "text_idx");
    assert_eq!(imported.column(), "text");
    assert_eq!(imported.operator(), operator);

    let reference = full_index_reference(&ds, query_text, operator).await;

    // Searching the whole corpus through the imported context reproduces
    // the independently prepared full-index search exactly.
    let whole = imported
        .search_indexed_segments(
            imported.corpus_segment_uuids(),
            None,
            None,
            MaskDomain::RowId,
            Arc::new(NoOpMetricsCollector),
        )
        .await
        .unwrap();
    assert_eq!(whole.row_ids, reference.row_ids);
    assert_eq!(whole.scores, reference.scores);
    let mut scanner = ds.scan();
    scanner.full_text_search(query.clone()).unwrap();
    scanner.with_row_id();
    let batch = scanner.try_into_batch().await.unwrap();
    let ids = batch[ROW_ID]
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap();
    let scores = batch["_score"]
        .as_any()
        .downcast_ref::<Float32Array>()
        .unwrap();
    let scanner_scores: HashMap<u64, f32> = ids
        .values()
        .iter()
        .copied()
        .zip(scores.values().iter().copied())
        .collect();
    assert_eq!(score_map(&whole), scanner_scores);

    // Each recipient searches only its assigned segment subset with the
    // shared statistics; the disjoint subsets reassemble the reference.
    let seg0 = segments
        .iter()
        .find(|segment| {
            segment
                .fragment_bitmap
                .as_ref()
                .is_some_and(|bitmap| bitmap.contains(0))
        })
        .unwrap();
    let seg1 = segments
        .iter()
        .find(|segment| {
            segment
                .fragment_bitmap
                .as_ref()
                .is_some_and(|bitmap| bitmap.contains(1))
        })
        .unwrap();
    let hits0 = imported
        .search_indexed_segments(
            &[seg0.uuid],
            None,
            None,
            MaskDomain::RowId,
            Arc::new(NoOpMetricsCollector),
        )
        .await
        .unwrap();
    let hits1 = imported
        .search_indexed_segments(
            &[seg1.uuid],
            None,
            None,
            MaskDomain::RowId,
            Arc::new(NoOpMetricsCollector),
        )
        .await
        .unwrap();
    assert!(hits0.row_ids.iter().all(|row| *row < 4));
    assert!(hits1.row_ids.iter().all(|row| *row >= 4));
    let mut combined = score_map(&hits0);
    combined.extend(score_map(&hits1));
    assert_eq!(combined, score_map(&reference));
}

#[tokio::test]
async fn bm25_import_shared_statistics_differ_from_recipient_local_statistics() {
    let ds = checked_bm25_dataset(RowIdMode::StableRowId).await;
    let query = checked_bm25_query("apple", Operator::Or);
    let encoded = export_global_statistics(&ds, &query).await;
    let imported = import_checked_bm25(&ds, &query, &encoded).await.unwrap();
    let segments = ds.load_indices_by_name("text_idx").await.unwrap();
    let seg0 = segments
        .iter()
        .find(|segment| {
            segment
                .fragment_bitmap
                .as_ref()
                .is_some_and(|bitmap| bitmap.contains(0))
        })
        .unwrap()
        .uuid;

    let imported_hits = imported
        .search_indexed_segments(
            &[seg0],
            None,
            None,
            MaskDomain::RowId,
            Arc::new(NoOpMetricsCollector),
        )
        .await
        .unwrap();

    // Control: prepare the same query from the recipient's segment subset
    // only. Local N/T/df differ from the shared corpus on this fixture, so
    // the scores must differ — this is why the payload import matters.
    let local_target = resolve_fts_target(
        &ds,
        "text",
        DocumentGranularity::Row,
        None,
        Some(&[seg0]),
        None,
        &NoOpMetricsCollector,
    )
    .await
    .unwrap();
    let mut tokenizer = local_target.segments[0].index.tokenizer();
    let tokens = try_collect_query_tokens("apple", &mut tokenizer).unwrap();
    let params = FtsSearchParams::default();
    let prepared = local_target
        .prepare_query(tokens, &params, Operator::Or, None, &NoOpMetricsCollector)
        .await
        .unwrap();
    let local_hits = search_prepared_fts_segments(
        &local_target,
        Arc::new(prepared),
        params,
        Operator::Or,
        None,
        MaskDomain::RowId,
        Arc::new(NoOpMetricsCollector),
    )
    .await
    .unwrap();

    assert_eq!(imported_hits.row_ids, local_hits.row_ids);
    assert_eq!(imported_hits.row_ids, vec![0, 1, 2]);
    assert_ne!(
        score_map(&imported_hits),
        score_map(&local_hits),
        "shared and recipient-local corpus statistics must score differently on this fixture"
    );
}

#[rstest]
#[case::one(1)]
#[case::cutoff_tie(2)]
#[case::underfilled(100)]
#[tokio::test]
async fn bm25_import_applies_per_call_limit(#[case] limit: usize) {
    let ds = checked_bm25_dataset(RowIdMode::StableRowId).await;
    let query = checked_bm25_query("banana", Operator::Or).limit(Some(0));
    let encoded = export_global_statistics(&ds, &query).await;
    let checked = import_checked_bm25(&ds, &query, &encoded).await.unwrap();
    let reference = full_index_reference(&ds, "banana", Operator::Or).await;
    assert_eq!(reference.len(), 3);
    assert_eq!(reference.scores[1], reference.scores[2]);

    for local_limit in [Some(limit), None] {
        let hits = checked
            .search_indexed_segments(
                checked.corpus_segment_uuids(),
                local_limit,
                None,
                MaskDomain::RowId,
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .unwrap();
        let count = local_limit.unwrap_or(reference.len()).min(reference.len());
        assert_eq!(hits.row_ids, reference.row_ids[..count]);
        assert_eq!(hits.scores, reference.scores[..count]);
    }
}

#[tokio::test]
async fn bm25_import_absent_term_preserves_and_semantics() {
    let ds = checked_bm25_dataset(RowIdMode::StableRowId).await;
    // "absentterm" is not in the corpus at all; the producer exports it with
    // document frequency zero rather than dropping it.
    for operator in [Operator::Or, Operator::And] {
        let query = checked_bm25_query("apple absentterm", operator);
        let encoded = export_global_statistics(&ds, &query).await;
        let statistics = decode_statistics(&encoded);
        let absent_index = statistics
            .terms
            .iter()
            .position(|term| term == "absentterm")
            .expect("producer keeps the absent term in the shared vocabulary")
            as u32;
        assert!(
            statistics.corpora[0]
                .terms
                .iter()
                .any(|term| term.term_index == Some(absent_index)
                    && term.document_frequency == Some(0))
        );

        let imported = import_checked_bm25(&ds, &query, &encoded).await.unwrap();
        let hits = imported
            .search_indexed_segments(
                imported.corpus_segment_uuids(),
                None,
                None,
                MaskDomain::RowId,
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .unwrap();
        let reference = full_index_reference(&ds, "apple absentterm", operator).await;
        assert_eq!(hits.row_ids, reference.row_ids);
        if operator == Operator::Or {
            assert!(!hits.row_ids.is_empty());
        } else {
            assert!(
                hits.row_ids.is_empty(),
                "AND with an absent term must stay empty"
            );
        }
    }
}

#[tokio::test]
async fn bm25_import_empty_assignment_and_zero_limit_are_empty() {
    let ds = checked_bm25_dataset(RowIdMode::StableRowId).await;
    let query = checked_bm25_query("apple", Operator::Or);
    let encoded = export_global_statistics(&ds, &query).await;
    let imported = import_checked_bm25(&ds, &query, &encoded).await.unwrap();

    // An explicitly empty assignment is admitted and searches nothing; it
    // never widens into a full scan.
    let empty = imported
        .search_indexed_segments(
            &[],
            None,
            None,
            MaskDomain::RowId,
            Arc::new(NoOpMetricsCollector),
        )
        .await
        .unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.coordinate_domain, MaskDomain::RowId);
    assert_eq!(empty.score_domain, ScoreDomain::Score);

    let zero_limit = imported
        .search_indexed_segments(
            imported.corpus_segment_uuids(),
            Some(0),
            None,
            MaskDomain::RowId,
            Arc::new(NoOpMetricsCollector),
        )
        .await
        .unwrap();
    assert!(zero_limit.is_empty());

    let filter = futures::future::ready(Ok(Arc::new(RowAddrMask::from_allowed(
        std::iter::once(4u64).collect(),
    ))))
    .boxed();
    let filtered = imported
        .search_indexed_segments(
            imported.corpus_segment_uuids(),
            None,
            Some(filter),
            MaskDomain::RowId,
            Arc::new(NoOpMetricsCollector),
        )
        .await
        .unwrap();
    assert_eq!(filtered.row_ids, vec![4]);
    let reference = full_index_reference(&ds, "apple", Operator::Or).await;
    assert_eq!(filtered.scores[0], score_map(&reference)[&4]);
}

#[rstest]
#[case::and(Operator::And)]
#[case::or(Operator::Or)]
#[tokio::test]
async fn bm25_import_preserves_incomplete_groups(#[case] operator: Operator) {
    let ds = checked_bm25_dataset(RowIdMode::StableRowId).await;
    let query = checked_bm25_query("apple banana", operator);
    let encoded = export_global_statistics(&ds, &query).await;
    // The producer emits has_all_query_positions=true for exact Match leaves.
    // Flip the real exported leaf to false to exercise the wire-state
    // preservation contract of the consumer.
    let mut statistics = decode_statistics(&encoded);
    assert_eq!(
        statistics.query_leaves[0].has_all_query_positions,
        Some(true)
    );
    statistics.query_leaves[0].has_all_query_positions = Some(false);
    let encoded = statistics.encode_to_vec();

    let imported = import_checked_bm25(&ds, &query, &encoded).await.unwrap();
    let hits = imported
        .search_indexed_segments(
            imported.corpus_segment_uuids(),
            None,
            None,
            MaskDomain::RowId,
            Arc::new(NoOpMetricsCollector),
        )
        .await
        .unwrap();
    if operator == Operator::And {
        assert!(
            hits.is_empty(),
            "incomplete groups must keep AND leaves empty"
        );
    } else {
        let reference = full_index_reference(&ds, "apple banana", operator).await;
        assert_eq!(hits.row_ids, reference.row_ids);
        assert_eq!(hits.scores, reference.scores);
    }
}

/// Re-encode the real producer payload after `mutate` and return the import
/// error the consumer raises for it.
async fn import_mutated_payload(
    ds: &Arc<Dataset>,
    encoded: &[u8],
    mutate: impl FnOnce(&mut FtsGlobalStatisticsProto),
) -> Error {
    let query = checked_bm25_query("apple banana", Operator::Or);
    let mut statistics = decode_statistics(encoded);
    mutate(&mut statistics);
    let encoded = statistics.encode_to_vec();
    import_checked_bm25(ds, &query, &encoded).await.unwrap_err()
}

#[rstest]
#[case::unspecified_version(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.schema_version = 0;
    },
    "schema version",
)]
#[case::future_version(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.schema_version = 2;
    },
    "schema version",
)]
#[case::list_documents(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.corpora[0].document_granularity = lance::pb::FtsDocumentGranularity::ListElement as i32;
    },
    "document granularity",
)]
#[case::unspecified_count_unit(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.corpora[0].count_unit = 0;
    },
    "count unit",
)]
#[case::future_count_unit(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.corpora[0].count_unit = 2;
    },
    "count unit",
)]
#[case::phrase_leaf(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.query_leaves[0].kind = lance::pb::FtsQueryLeafKind::Phrase as i32;
    },
    "Match query leaves only",
)]
#[case::future_leaf_kind(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.query_leaves[0].kind = 999;
    },
    "unknown",
)]
#[case::multiple_leaves(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.query_leaves.push(statistics.query_leaves[0].clone());
    },
    "exactly one prepared query leaf",
)]
#[case::unspecified_granularity(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.corpora[0].document_granularity = 0;
    },
    "document granularity",
)]
#[case::future_granularity(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.corpora[0].document_granularity = 999;
    },
    "unknown",
)]
#[case::unspecified_leaf_kind(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.query_leaves[0].kind = 0;
    },
    "Match query leaves only",
)]
#[tokio::test]
async fn bm25_import_rejects_unsupported_payload(
    #[case] mutate: fn(&mut FtsGlobalStatisticsProto),
    #[case] message: &str,
) {
    let ds = checked_bm25_dataset(RowIdMode::StableRowId).await;
    let query = checked_bm25_query("apple banana", Operator::Or);
    let encoded = export_global_statistics(&ds, &query).await;
    let err = import_mutated_payload(&ds, &encoded, mutate).await;
    assert!(matches!(err, Error::NotSupported { .. }), "{err}");
    assert!(err.to_string().contains(message), "{err}");
}

#[tokio::test]
async fn bm25_import_rejects_unsupported_query_forms() {
    let ds = checked_bm25_dataset(RowIdMode::StableRowId).await;
    let query = checked_bm25_query("apple banana", Operator::Or);
    let encoded = export_global_statistics(&ds, &query).await;

    // A trusted request outside the admitted profile is rejected before the
    // payload is even decoded.
    let auto_fuzziness_query = FullTextSearchQuery::new_query(
        MatchQuery::new("apple banana".to_string())
            .with_column(Some("text".to_string()))
            .with_operator(Operator::Or)
            .with_fuzziness(None)
            .into(),
    );
    let err = import_checked_bm25(&ds, &auto_fuzziness_query, &encoded)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::NotSupported { .. }) && err.to_string().contains("fuzziness"),
        "unexpected error: {err}"
    );

    let fuzzy_match = {
        let FtsQuery::Match(mut match_query) =
            checked_bm25_query("apple banana", Operator::Or).query
        else {
            unreachable!()
        };
        match_query.fuzziness = Some(1);
        match_query
    };
    let fuzzy_query = FullTextSearchQuery::new_query(fuzzy_match.into());
    let err = import_checked_bm25(&ds, &fuzzy_query, &encoded)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::NotSupported { .. }) && err.to_string().contains("fuzziness"),
        "unexpected error: {err}"
    );

    let mut prefix_query = checked_bm25_query("apple ban", Operator::Or);
    let FtsQuery::Match(prefix_match) = &mut prefix_query.query else {
        unreachable!()
    };
    prefix_match.last_as_prefix = true;
    let err = import_checked_bm25(&ds, &prefix_query, &encoded)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::NotSupported { .. }) && err.to_string().contains("last_as_prefix"),
        "unexpected error: {err}"
    );

    let phrase_query = FullTextSearchQuery::new_query(
        lance_index::scalar::inverted::query::PhraseQuery::new("apple banana".to_string()).into(),
    );
    let err = import_checked_bm25(&ds, &phrase_query, &encoded)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::NotSupported { .. }) && err.to_string().contains("root Match leaf"),
        "unexpected error: {err}"
    );

    let mut wand_query = checked_bm25_query("apple banana", Operator::Or);
    wand_query.wand_factor = Some(2.0);
    let err = import_checked_bm25(&ds, &wand_query, &encoded)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::NotSupported { .. }) && err.to_string().contains("wand factor"),
        "unexpected error: {err}"
    );

    let mut boosted_query = checked_bm25_query("apple banana", Operator::Or);
    let FtsQuery::Match(boosted_match) = &mut boosted_query.query else {
        unreachable!()
    };
    boosted_match.boost = -1.0;
    let err = import_checked_bm25(&ds, &boosted_query, &encoded)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }) && err.to_string().contains("boost"),
        "unexpected error: {err}"
    );

    let no_column_query = FullTextSearchQuery::new_query(
        MatchQuery::new("apple banana".to_string())
            .with_operator(Operator::Or)
            .into(),
    );
    let err = import_checked_bm25(&ds, &no_column_query, &encoded)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }) && err.to_string().contains("column"),
        "unexpected error: {err}"
    );
}

#[tokio::test]
async fn bm25_import_rejects_truncated_protobuf() {
    let ds = checked_bm25_dataset(RowIdMode::StableRowId).await;
    let query = checked_bm25_query("apple banana", Operator::Or);
    let encoded = export_global_statistics(&ds, &query).await;

    // Truncated protobuf.
    let err = import_checked_bm25(&ds, &query, &encoded[..encoded.len() - 3])
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }) && err.to_string().contains("failed to decode"),
        "unexpected error: {err}"
    );
}

#[rstest]
#[case::dataset_version(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.dataset_version += 1;
    },
    "dataset version",
)]
#[case::vocabulary_order(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.terms.swap(0, 1);
    },
    "shared terms",
)]
#[case::duplicate_vocabulary(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.terms.push(statistics.terms[0].clone());
        statistics.terms.sort();
    },
    "shared terms",
)]
#[case::missing_num_docs(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.corpora[0].num_docs = None;
    },
    "num_docs",
)]
#[case::missing_total_tokens(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.corpora[0].total_tokens = None;
    },
    "total_tokens",
)]
#[case::zero_documents_with_tokens(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.corpora[0].num_docs = Some(0);
    },
    "zero documents",
)]
#[case::zero_tokens_with_frequency(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.corpora[0].total_tokens = Some(0);
    },
    "zero tokens",
)]
#[case::missing_corpus_term_index(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.corpora[0].terms[0].term_index = None;
    },
    "term_index",
)]
#[case::missing_document_frequency(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.corpora[0].terms[0].document_frequency = None;
    },
    "document_frequency",
)]
#[case::corpus_term_out_of_range(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.corpora[0].terms[0].term_index = Some(statistics.terms.len() as u32);
    },
    "shared vocabulary",
)]
#[case::frequency_exceeds_corpus(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.corpora[0].terms[0].document_frequency = Some(u64::MAX);
    },
    "exceeds the corpus document count",
)]
#[case::duplicate_corpus_term(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.corpora[0].terms[0].term_index = Some(1);
    },
    "strictly sorted by term_index",
)]
#[case::malformed_uuid(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.corpora[0].segment_uuids[0].pop();
    },
    "16-byte UUID",
)]
#[case::uuid_order(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.corpora[0].segment_uuids.swap(0, 1);
    },
    "strictly sorted",
)]
#[case::duplicate_uuid(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.corpora[0].segment_uuids[1] = statistics.corpora[0].segment_uuids[0].clone();
    },
    "strictly sorted",
)]
#[case::missing_leaf_ordinal(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.query_leaves[0].leaf_ordinal = None;
    },
    "leaf_ordinal",
)]
#[case::missing_corpus_reference(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.query_leaves[0].corpus_indices.clear();
    },
    "single corpus",
)]
#[case::missing_completeness(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.query_leaves[0].has_all_query_positions = None;
    },
    "has_all_query_positions",
)]
#[case::missing_leaf_term_index(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.query_leaves[0].tokens[0].term_index = None;
    },
    "term_index",
)]
#[case::missing_query_position(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.query_leaves[0].tokens[0].query_position = None;
    },
    "query_position",
)]
#[case::leaf_term_out_of_range(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.query_leaves[0].tokens[0].term_index = Some(99);
    },
    "shared vocabulary",
)]
#[case::duplicate_leaf_token(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.query_leaves[0].tokens[1] = statistics.query_leaves[0].tokens[0];
    },
    "(query_position, term_index)",
)]
#[case::missing_term_frequency(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.corpora[0].terms.retain(|term| term.term_index != Some(1));
    },
    "without corpus document frequencies",
)]
#[case::missing_corpus(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.corpora.clear();
    },
    "exactly one corpus",
)]
#[case::multiple_corpora(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.corpora.push(statistics.corpora[0].clone());
    },
    "exactly one corpus",
)]
#[case::missing_leaf(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.query_leaves.clear();
    },
    "no prepared query leaves",
)]
#[case::non_root_leaf(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.query_leaves[0].leaf_ordinal = Some(1);
    },
    "ordinal must be 0",
)]
#[case::foreign_corpus_reference(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.query_leaves[0].corpus_indices = vec![1];
    },
    "single corpus",
)]
#[case::leaf_token_order(
    |statistics: &mut FtsGlobalStatisticsProto| {
        statistics.query_leaves[0].tokens.swap(0, 1);
    },
    "(query_position, term_index)",
)]
#[tokio::test]
async fn bm25_import_rejects_malformed_payload_structure(
    #[case] mutate: fn(&mut FtsGlobalStatisticsProto),
    #[case] message: &str,
) {
    let ds = checked_bm25_dataset(RowIdMode::StableRowId).await;
    let query = checked_bm25_query("apple banana", Operator::Or);
    let encoded = export_global_statistics(&ds, &query).await;
    let err = import_mutated_payload(&ds, &encoded, mutate).await;
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(err.to_string().contains(message), "{err}");
}

#[tokio::test]
async fn bm25_import_rejects_metadata_and_assignment_mismatches() {
    let ds = checked_bm25_dataset(RowIdMode::StableRowId).await;
    let query = checked_bm25_query("apple banana", Operator::Or);
    let encoded = export_global_statistics(&ds, &query).await;
    let imported = import_checked_bm25(&ds, &query, &encoded).await.unwrap();

    let err = import_mutated_payload(&ds, &encoded, |statistics| {
        statistics.corpora[0].index_name = "other_idx".to_string();
    })
    .await;
    assert!(
        matches!(err, Error::InvalidInput { .. })
            && err
                .to_string()
                .contains("does not match the expected index"),
        "unexpected error: {err}"
    );

    let err = import_mutated_payload(&ds, &encoded, |statistics| {
        statistics.corpora[0].column = "other".to_string();
    })
    .await;
    assert!(
        matches!(err, Error::InvalidInput { .. })
            && err
                .to_string()
                .contains("does not match the expected column"),
        "unexpected error: {err}"
    );

    // The payload's complete corpus set must match the committed index: one
    // missing segment fails even though the rest of the payload is valid.
    let err = import_mutated_payload(&ds, &encoded, |statistics| {
        statistics.corpora[0].segment_uuids.pop();
    })
    .await;
    assert!(
        matches!(err, Error::InvalidInput { .. })
            && err.to_string().contains("segment set does not match"),
        "unexpected error: {err}"
    );

    // Assigned segments must belong to the validated corpus and be unique.
    let foreign = Uuid::new_v4();
    let err = imported
        .search_indexed_segments(
            &[foreign],
            None,
            None,
            MaskDomain::RowId,
            Arc::new(NoOpMetricsCollector),
        )
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. })
            && err.to_string().contains("not part of the validated corpus"),
        "unexpected error: {err}"
    );

    let segment = imported.corpus_segment_uuids()[0];
    let err = imported
        .search_indexed_segments(
            &[segment, segment],
            None,
            None,
            MaskDomain::RowId,
            Arc::new(NoOpMetricsCollector),
        )
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }) && err.to_string().contains("more than once"),
        "unexpected error: {err}"
    );
}

#[tokio::test]
async fn bm25_import_selects_named_index() {
    let ds = checked_bm25_dataset(RowIdMode::StableRowId).await;
    let mut ds = ds.as_ref().clone();
    ds.create_index(
        &["text"],
        IndexType::Inverted,
        Some("raw_idx".to_owned()),
        &InvertedIndexParams::default()
            .base_tokenizer("raw".to_owned())
            .lower_case(false)
            .stem(false),
        true,
    )
    .await
    .unwrap();
    let ds = Arc::new(ds);
    let query = checked_bm25_query("apple", Operator::Or);
    let mut scanner = ds.scan();
    scanner.full_text_search(query.clone()).unwrap();
    scanner.with_fts_index_name("raw_idx".to_owned()).unwrap();
    let encoded = scanner.fts_global_statistics().await.unwrap();
    let checked =
        CheckedIndexedBm25::try_from_bytes(ds.clone(), "raw_idx", &query, &encoded, 1024 * 1024)
            .await
            .unwrap();
    let hits = checked
        .search_indexed_segments(
            checked.corpus_segment_uuids(),
            None,
            None,
            MaskDomain::RowId,
            Arc::new(NoOpMetricsCollector),
        )
        .await
        .unwrap();
    scanner.with_row_id();
    let batch = scanner.try_into_batch().await.unwrap();
    assert_eq!(hits.row_ids, vec![2]);
    assert_eq!(
        hits.row_ids.as_slice(),
        batch[ROW_ID].as_primitive::<UInt64Type>().values().as_ref()
    );
    assert_eq!(
        hits.scores.as_slice(),
        batch["_score"]
            .as_primitive::<Float32Type>()
            .values()
            .as_ref()
    );

    let mut text_scanner = ds.scan();
    text_scanner.full_text_search(query.clone()).unwrap();
    text_scanner
        .with_fts_index_name("text_idx".to_owned())
        .unwrap();
    assert_eq!(text_scanner.try_into_batch().await.unwrap().num_rows(), 4);
    let err = import_checked_bm25(&ds, &query, &encoded)
        .await
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }));
    assert!(
        err.to_string()
            .contains("does not match the expected index")
    );
}

#[tokio::test]
async fn bm25_import_cannot_prove_source_query_identity() {
    // Documents the V1 trust boundary: a structurally valid payload produced
    // for one supported request imports cleanly while attached to a different
    // same-shape request. The consumer validates structure and metadata
    // association, not source-query provenance; the trusted planner must pair
    // the payload with the exact request that produced it.
    let ds = checked_bm25_dataset(RowIdMode::StableRowId).await;
    let producer_query = checked_bm25_query("apple", Operator::Or);
    let encoded = export_global_statistics(&ds, &producer_query).await;

    let foreign_query = checked_bm25_query("banana", Operator::Or);
    let imported = import_checked_bm25(&ds, &foreign_query, &encoded)
        .await
        .expect("V1 cannot represent the source query, so this import succeeds");
    let hits = imported
        .search_indexed_segments(
            imported.corpus_segment_uuids(),
            None,
            None,
            MaskDomain::RowId,
            Arc::new(NoOpMetricsCollector),
        )
        .await
        .unwrap();
    // The imported vocabulary is the producer's "apple" vocabulary even
    // though the caller attached a "banana" request.
    let apple_reference = full_index_reference(&ds, "apple", Operator::Or).await;
    assert_eq!(hits.row_ids, apple_reference.row_ids);
    assert_ne!(hits.row_ids, Vec::<u64>::new());
}

#[rstest]
#[case::all_null(vec![None, None])]
#[case::empty_strings(vec![Some(""), Some("")])]
#[tokio::test]
async fn bm25_import_zero_corpus(#[case] texts: Vec<Option<&str>>) {
    let batch = arrow_array::record_batch!(("text", Utf8, texts)).unwrap();
    let mut ds = Dataset::write(batch_reader(batch), "memory://", None)
        .await
        .unwrap();
    ds.create_index(
        &["text"],
        IndexType::Inverted,
        None,
        &InvertedIndexParams::default(),
        true,
    )
    .await
    .unwrap();
    let ds = Arc::new(ds);
    let query = checked_bm25_query("missing", Operator::And);
    let bytes = export_global_statistics(&ds, &query).await;
    let statistics = decode_statistics(&bytes);
    assert_eq!(statistics.corpora[0].num_docs, Some(0));
    assert_eq!(statistics.corpora[0].total_tokens, Some(0));
    let checked = import_checked_bm25(&ds, &query, &bytes).await.unwrap();
    let hits = checked
        .search_indexed_segments(
            checked.corpus_segment_uuids(),
            None,
            None,
            MaskDomain::RowId,
            Arc::new(NoOpMetricsCollector),
        )
        .await
        .unwrap();
    assert!(hits.is_empty());
    // Empty results must not bypass admission of required fields.
    let mut missing = statistics;
    missing.corpora[0].num_docs = None;
    let err = import_checked_bm25(&ds, &query, &missing.encode_to_vec())
        .await
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }) && err.to_string().contains("num_docs"));
}

#[rstest]
#[case::zero_boost(0.0, 0, None, None)]
#[case::positive_boost(2.0, 0, None, None)]
#[case::prefix(1.0, 1, None, None)]
#[case::list(1.0, 0, Some(DocumentGranularity::ListElement), None)]
#[case::negative_limit(1.0, 0, None, Some(-1))]
#[case::nan_boost(f32::NAN, 0, None, None)]
#[tokio::test]
async fn bm25_import_rejects_incompatible_settings(
    #[case] boost: f32,
    #[case] prefix: u32,
    #[case] granularity: Option<DocumentGranularity>,
    #[case] limit: Option<i64>,
) {
    let ds = checked_bm25_dataset(RowIdMode::StableRowId).await;
    let mut query = checked_bm25_query("apple", Operator::Or);
    let bytes = export_global_statistics(&ds, &query).await;
    if let lance_index::scalar::inverted::query::FtsQuery::Match(leaf) = &mut query.query {
        leaf.boost = boost;
        leaf.prefix_length = prefix;
        leaf.document_granularity = granularity;
    }
    query.limit = limit;
    let err = import_checked_bm25(&ds, &query, &bytes).await.unwrap_err();
    let field = if limit.is_some() {
        "limit"
    } else if granularity.is_some() {
        "row-level"
    } else {
        "boost"
    };
    let is_invalid = !boost.is_finite() || limit.is_some_and(|value| value < 0);
    assert!(
        if is_invalid {
            matches!(err, Error::InvalidInput { .. })
        } else {
            matches!(err, Error::NotSupported { .. })
        },
        "{err}"
    );
    assert!(err.to_string().contains(field), "{err}");
}

#[tokio::test]
async fn bm25_import_resource_budget_and_unknown_fields() {
    let ds = checked_bm25_dataset(RowIdMode::StableRowId).await;
    let query = checked_bm25_query("apple", Operator::Or);
    let bytes = export_global_statistics(&ds, &query).await;
    let err =
        CheckedIndexedBm25::try_from_bytes(ds.clone(), "text_idx", &query, &bytes, bytes.len() - 1)
            .await
            .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }) && err.to_string().contains("payload"));

    let mut expanded = decode_statistics(&bytes);
    expanded.terms[0] = "a".repeat(1024);
    let token = expanded.query_leaves[0].tokens[0];
    expanded.query_leaves[0].tokens = (0..64)
        .map(|position| {
            let mut token = token;
            token.query_position = Some(position);
            token
        })
        .collect();
    let expanded = expanded.encode_to_vec();
    let err = CheckedIndexedBm25::try_from_bytes(
        ds.clone(),
        "text_idx",
        &query,
        &expanded,
        expanded.len(),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. })
            && err.to_string().contains("reconstructed term text")
    );

    // An unknown scalar field (100, varint 1) is ordinary protobuf evolution.
    let mut extended = bytes.clone();
    extended.extend_from_slice(&[0xa0, 0x06, 0x01]);
    let checked = import_checked_bm25(&ds, &query, &extended).await.unwrap();
    let hits = checked
        .search_indexed_segments(
            checked.corpus_segment_uuids(),
            None,
            None,
            MaskDomain::RowId,
            Arc::new(NoOpMetricsCollector),
        )
        .await
        .unwrap();
    assert_eq!(
        score_map(&hits),
        score_map(&full_index_reference(&ds, "apple", Operator::Or).await)
    );
}

#[tokio::test]
async fn bm25_import_partial_coverage_and_pinned_snapshot() {
    let old = checked_bm25_dataset(RowIdMode::StableRowId).await;
    let query = checked_bm25_query("apple", Operator::Or);
    let old_bytes = export_global_statistics(&old, &query).await;
    let old_checked = import_checked_bm25(&old, &query, &old_bytes).await.unwrap();
    let reference = full_index_reference(&old, "apple", Operator::Or).await;
    let mut current = old.as_ref().clone();
    let tail = arrow_array::record_batch!(("id", Int32, [8]), ("text", Utf8, ["apple"])).unwrap();
    current.append(batch_reader(tail), None).await.unwrap();
    // Reopening latest during execution would now lose row 0 from the old
    // context, making snapshot binding observable rather than just metadata.
    current.delete("id = 0").await.unwrap();
    let current = Arc::new(current);
    assert_ne!(old.version_id(), current.version_id());
    let err = import_checked_bm25(&current, &query, &old_bytes)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::InvalidInput { .. }) && err.to_string().contains("dataset version")
    );
    let bytes = export_global_statistics(&current, &query).await;
    let checked = import_checked_bm25(&current, &query, &bytes).await.unwrap();
    let current_reference = full_index_reference(&current, "apple", Operator::Or).await;
    assert!(reference.row_ids.contains(&0));
    assert!(!current_reference.row_ids.contains(&0));
    for (context, expected) in [(&old_checked, &reference), (&checked, &current_reference)] {
        let hits = context
            .search_indexed_segments(
                context.corpus_segment_uuids(),
                None,
                None,
                MaskDomain::RowId,
                Arc::new(NoOpMetricsCollector),
            )
            .await
            .unwrap();
        assert_eq!(score_map(&hits), score_map(expected));
        assert!(
            !hits.row_ids.contains(&8),
            "unindexed appended rows are excluded"
        );
    }
}

#[tokio::test]
async fn bm25_import_preserves_sparse_groups_and_alternatives() {
    let ds = checked_bm25_dataset(RowIdMode::StableRowId).await;
    let query = checked_bm25_query("apple banana", Operator::And);
    let bytes = export_global_statistics(&ds, &query).await;
    let mut statistics = decode_statistics(&bytes);
    // Canonical alternatives in sparse group 7, with the first term repeated
    // in group 99: (apple OR banana) AND apple.
    let leaf = &mut statistics.query_leaves[0];
    let mut first = leaf.tokens[0];
    first.query_position = Some(7);
    let mut second = leaf.tokens[1];
    second.query_position = Some(7);
    let mut repeated = first;
    repeated.query_position = Some(99);
    leaf.tokens = vec![first, second, repeated];
    let checked = import_checked_bm25(&ds, &query, &statistics.encode_to_vec())
        .await
        .unwrap();
    let hits = checked
        .search_indexed_segments(
            checked.corpus_segment_uuids(),
            None,
            None,
            MaskDomain::RowId,
            Arc::new(NoOpMetricsCollector),
        )
        .await
        .unwrap();
    let expected = full_index_reference(&ds, "apple", Operator::And).await;
    let actual_ids: HashSet<_> = hits.row_ids.into_iter().collect();
    assert_eq!(
        actual_ids,
        expected.row_ids.into_iter().collect::<HashSet<_>>()
    );
}
