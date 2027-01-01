// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::context::{DynamicContextProvider, OperationInfo};
use lance_namespace::models::{
    AnalyzeTableQueryPlanRequest, Identity, QueryTableRequestFullTextQuery, StructuredFtsQuery,
};

/// The builder's three flags have supported combinations that must resolve to
/// the same discovery behavior they had before the internal mode existed.
/// Migration is intentionally ignored unless both sources are enabled.
#[rstest]
#[case::neither(false, false, false, TableDiscoveryMode::NoDiscovery)]
#[case::neither_ignores_migration(false, false, true, TableDiscoveryMode::NoDiscovery)]
#[case::directory(false, true, false, TableDiscoveryMode::DirectoryOnly)]
#[case::directory_ignores_migration(false, true, true, TableDiscoveryMode::DirectoryOnly)]
#[case::manifest(true, false, false, TableDiscoveryMode::ManifestOnly)]
#[case::manifest_ignores_migration(true, false, true, TableDiscoveryMode::ManifestOnly)]
#[case::directory_first(true, true, false, TableDiscoveryMode::DirectoryFirst)]
#[case::manifest_first(true, true, true, TableDiscoveryMode::ManifestFirst)]
fn test_table_discovery_mode_resolution(
    #[case] manifest_enabled: bool,
    #[case] dir_listing_enabled: bool,
    #[case] migration_enabled: bool,
    #[case] expected_mode: TableDiscoveryMode,
) {
    let mode =
        TableDiscoveryMode::from_flags(manifest_enabled, dir_listing_enabled, migration_enabled);
    assert_eq!(mode, expected_mode);

    let (has_manifest, has_directory_listing, uses_manifest_for_root, merges_manifest_listing) =
        match expected_mode {
            TableDiscoveryMode::NoDiscovery => (false, false, false, false),
            TableDiscoveryMode::DirectoryOnly => (false, true, false, false),
            TableDiscoveryMode::ManifestOnly => (true, false, true, false),
            TableDiscoveryMode::DirectoryFirst => (true, true, false, false),
            TableDiscoveryMode::ManifestFirst => (true, true, true, true),
        };
    assert_eq!(mode.has_manifest(), has_manifest);
    assert_eq!(mode.has_directory_listing(), has_directory_listing);
    assert_eq!(mode.uses_manifest_for_root(), uses_manifest_for_root);
    assert_eq!(mode.merges_manifest_listing(), merges_manifest_listing);
}

#[tokio::test]
async fn test_context_provider_retained_for_namespace_lifetime() {
    #[derive(Debug)]
    struct Provider;

    impl DynamicContextProvider for Provider {
        fn provide_context(
            &self,
            _info: &OperationInfo,
        ) -> std::collections::HashMap<String, String> {
            std::collections::HashMap::new()
        }
    }

    let temp_dir = TempStdDir::default();
    let provider = Arc::new(Provider);
    let provider_ref = Arc::downgrade(&provider);
    let namespace = DirectoryNamespaceBuilder::new(temp_dir.to_str().unwrap())
        .context_provider(provider.clone())
        .build()
        .await
        .unwrap();

    drop(provider);
    assert!(
        provider_ref.upgrade().is_some(),
        "the namespace must keep the context provider alive after build"
    );

    drop(namespace);
    assert!(
        provider_ref.upgrade().is_none(),
        "dropping the namespace must release the context provider"
    );
}

fn build_rq_num_bits(index_type: &str, num_bits: Option<i32>) -> Result<u8> {
    let mut request = CreateTableIndexRequest::new("vector".to_string(), index_type.to_string());
    request.num_bits = num_bits;

    let DirectoryIndexParams::Vector {
        index_type: built,
        params,
    } = DirectoryNamespace::build_index_params(&request)?
    else {
        panic!("expected {index_type} vector index params");
    };
    // The stage shape decides the index that gets built.
    assert_eq!(built.to_string(), index_type);
    assert_eq!(params.index_type(), built);
    match params.stages.last() {
        Some(StageParams::RQ(rq)) => Ok(rq.num_bits),
        stages => panic!("expected an RQ stage, got {stages:?}"),
    }
}

#[rstest]
#[case::omitted(None, 5)]
#[case::explicit_one(Some(1), 1)]
#[case::explicit_max(Some(9), 9)]
fn test_build_index_params_ivf_rq_num_bits(
    #[case] requested: Option<i32>,
    #[case] expected: u8,
    #[values("IVF_RQ", "IVF_HNSW_RQ")] index_type: &str,
) {
    assert_eq!(build_rq_num_bits(index_type, requested).unwrap(), expected);
}

#[rstest]
#[case::negative(-1)]
#[case::zero(0)]
#[case::above_max(10)]
#[case::conversion_overflow(i32::MAX)]
fn test_build_index_params_rejects_invalid_ivf_rq_num_bits(
    #[case] requested: i32,
    #[values("IVF_RQ", "IVF_HNSW_RQ")] index_type: &str,
) {
    let error = build_rq_num_bits(index_type, Some(requested))
        .expect_err("invalid RQ num_bits should fail");
    let message = error.to_string();

    assert_eq!(mutation_error_code(error), ErrorCode::InvalidInput);
    assert!(
        message.contains(&format!(
            "{index_type} num_bits must be in 1..=9, got {requested}"
        )),
        "unexpected error message: {message}"
    );
}

fn build_vector_params(request: &CreateTableIndexRequest) -> Result<VectorIndexParams> {
    let DirectoryIndexParams::Vector { index_type, params } =
        DirectoryNamespace::build_index_params(request)?
    else {
        panic!("expected {} vector index params", request.index_type);
    };
    assert_eq!(params.index_type(), index_type);
    Ok(params)
}

#[rstest]
fn test_build_index_params_vector_defaults_unchanged(
    #[values(
        "IVF_FLAT",
        "IVF_PQ",
        "VECTOR",
        "IVF_SQ",
        "IVF_RQ",
        "IVF_HNSW_FLAT",
        "IVF_HNSW_SQ",
        "IVF_HNSW_PQ",
        "IVF_HNSW_RQ"
    )]
    index_type: &str,
) {
    let request = CreateTableIndexRequest::new("vector".to_string(), index_type.to_string());
    let params = build_vector_params(&request).unwrap();

    for stage in &params.stages {
        match stage {
            StageParams::Ivf(ivf) => {
                assert_eq!(ivf.num_partitions, None);
                assert_eq!(ivf.target_partition_size, None);
                assert_eq!(ivf.sample_rate, 256);
                assert_eq!(ivf.max_iters, 50);
            }
            StageParams::PQ(pq) => {
                assert_eq!(pq.num_sub_vectors, 16);
                assert_eq!(pq.num_bits, 8);
                assert_eq!(pq.sample_rate, 256);
                assert_eq!(pq.max_iters, 50);
            }
            StageParams::SQ(sq) => {
                assert_eq!(sq.num_bits, 8);
                assert_eq!(sq.sample_rate, 256);
            }
            StageParams::RQ(rq) => {
                assert_eq!(rq.num_bits, 5);
            }
            StageParams::Hnsw(hnsw) => {
                assert_eq!(hnsw.m, 20);
                assert_eq!(hnsw.ef_construction, 150);
            }
        }
    }
}

#[rstest]
fn test_build_index_params_ivf_options(
    #[values(
        "IVF_FLAT",
        "IVF_PQ",
        "VECTOR",
        "IVF_SQ",
        "IVF_RQ",
        "IVF_HNSW_FLAT",
        "IVF_HNSW_SQ",
        "IVF_HNSW_PQ",
        "IVF_HNSW_RQ"
    )]
    index_type: &str,
) {
    let mut request = CreateTableIndexRequest::new("vector".to_string(), index_type.to_string());
    request.num_partitions = Some(4);
    request.target_partition_size = Some(64);
    request.sample_rate = Some(32);
    request.max_iterations = Some(12);

    let params = build_vector_params(&request).unwrap();
    let mut saw_ivf = false;
    for stage in &params.stages {
        match stage {
            StageParams::Ivf(ivf) => {
                saw_ivf = true;
                assert_eq!(ivf.num_partitions, Some(4));
                assert_eq!(ivf.target_partition_size, Some(64));
                assert_eq!(ivf.sample_rate, 32);
                assert_eq!(ivf.max_iters, 12);
            }
            StageParams::PQ(pq) => {
                assert_eq!(pq.sample_rate, 32);
                assert_eq!(pq.max_iters, 12);
            }
            StageParams::SQ(sq) => {
                assert_eq!(sq.sample_rate, 32);
            }
            StageParams::RQ(_) | StageParams::Hnsw(_) => {}
        }
    }
    assert!(saw_ivf, "expected an IVF stage for {index_type}");
}

#[rstest]
#[case::four_bit(Some(4), Some(4), 4, 4)]
#[case::eight_bit_odd_sub_vectors(Some(3), Some(8), 3, 8)]
#[case::four_bit_default_sub_vectors(None, Some(4), 16, 4)]
#[case::custom_sub_vectors_default_bits(Some(8), None, 8, 8)]
fn test_build_index_params_pq_options(
    #[case] num_sub_vectors: Option<i32>,
    #[case] num_bits: Option<i32>,
    #[case] expected_sub_vectors: usize,
    #[case] expected_bits: usize,
    #[values("IVF_PQ", "VECTOR", "IVF_HNSW_PQ")] index_type: &str,
) {
    let mut request = CreateTableIndexRequest::new("vector".to_string(), index_type.to_string());
    request.num_sub_vectors = num_sub_vectors;
    request.num_bits = num_bits;

    let params = build_vector_params(&request).unwrap();
    match params.stages.last() {
        Some(StageParams::PQ(pq)) => {
            assert_eq!(pq.num_sub_vectors, expected_sub_vectors);
            assert_eq!(pq.num_bits, expected_bits);
        }
        stages => panic!("expected a PQ stage, got {stages:?}"),
    }
}

#[rstest]
#[case::custom(Some(8), Some(50), 8, 50)]
#[case::min_boundary(Some(4), Some(4), 4, 4)]
#[case::only_m(Some(12), None, 12, 150)]
#[case::only_ef_construction(None, Some(80), 20, 80)]
fn test_build_index_params_hnsw_options(
    #[case] m: Option<i32>,
    #[case] ef_construction: Option<i32>,
    #[case] expected_m: usize,
    #[case] expected_ef_construction: usize,
    #[values("IVF_HNSW_FLAT", "IVF_HNSW_SQ", "IVF_HNSW_PQ", "IVF_HNSW_RQ")] index_type: &str,
) {
    let mut request = CreateTableIndexRequest::new("vector".to_string(), index_type.to_string());
    request.m = m;
    request.ef_construction = ef_construction;

    let params = build_vector_params(&request).unwrap();
    let hnsw = params
        .stages
        .iter()
        .find_map(|stage| match stage {
            StageParams::Hnsw(hnsw) => Some(hnsw),
            _ => None,
        })
        .expect("expected an HNSW stage");
    assert_eq!(hnsw.m, expected_m);
    assert_eq!(hnsw.ef_construction, expected_ef_construction);
}

#[rstest]
#[case::zero_num_partitions(Some(0), None, None, None, "num_partitions")]
#[case::negative_num_partitions(Some(-1), None, None, None, "num_partitions")]
#[case::zero_target_partition_size(None, Some(0), None, None, "target_partition_size")]
#[case::negative_target_partition_size(None, Some(-5), None, None, "target_partition_size")]
#[case::zero_target_with_valid_num_partitions(
    Some(4),
    Some(0),
    None,
    None,
    "target_partition_size"
)]
#[case::zero_sample_rate(None, None, Some(0), None, "sample_rate")]
#[case::negative_sample_rate(None, None, Some(-8), None, "sample_rate")]
#[case::zero_max_iterations(None, None, None, Some(0), "max_iterations")]
#[case::negative_max_iterations(None, None, None, Some(-3), "max_iterations")]
fn test_build_index_params_rejects_invalid_ivf_options(
    #[case] num_partitions: Option<i32>,
    #[case] target_partition_size: Option<i32>,
    #[case] sample_rate: Option<i32>,
    #[case] max_iterations: Option<i32>,
    #[case] expected_field: &str,
    #[values("IVF_FLAT", "IVF_PQ", "IVF_SQ", "IVF_RQ", "IVF_HNSW_FLAT")] index_type: &str,
) {
    let mut request = CreateTableIndexRequest::new("vector".to_string(), index_type.to_string());
    request.num_partitions = num_partitions;
    request.target_partition_size = target_partition_size;
    request.sample_rate = sample_rate;
    request.max_iterations = max_iterations;

    let error = build_vector_params(&request).expect_err("invalid IVF option should fail");
    let message = error.to_string();
    assert_eq!(mutation_error_code(error), ErrorCode::InvalidInput);
    assert!(
        message.contains(expected_field),
        "expected '{expected_field}' in error message: {message}"
    );
}

#[rstest]
#[case::zero_sub_vectors(Some(0), None, "num_sub_vectors")]
#[case::negative_sub_vectors(Some(-2), None, "num_sub_vectors")]
#[case::zero_bits(None, Some(0), "num_bits")]
#[case::negative_bits(None, Some(-4), "num_bits")]
#[case::unsupported_bits(None, Some(6), "num_bits")]
#[case::odd_sub_vectors_for_4bit(Some(3), Some(4), "even")]
fn test_build_index_params_rejects_invalid_pq_options(
    #[case] num_sub_vectors: Option<i32>,
    #[case] num_bits: Option<i32>,
    #[case] expected_fragment: &str,
    #[values("IVF_PQ", "IVF_HNSW_PQ")] index_type: &str,
) {
    let mut request = CreateTableIndexRequest::new("vector".to_string(), index_type.to_string());
    request.num_sub_vectors = num_sub_vectors;
    request.num_bits = num_bits;

    let error = build_vector_params(&request).expect_err("invalid PQ option should fail");
    let message = error.to_string();
    assert_eq!(mutation_error_code(error), ErrorCode::InvalidInput);
    assert!(
        message.contains(expected_fragment),
        "expected '{expected_fragment}' in error message: {message}"
    );
}

#[rstest]
#[case::negative_m(Some(-1), None, "m must be at least 4")]
#[case::zero_m(Some(0), None, "m must be at least 4")]
#[case::too_small_m(Some(3), None, "m must be at least 4")]
#[case::negative_ef(None, Some(-1), "ef_construction must be positive")]
#[case::zero_ef(None, Some(0), "ef_construction must be positive")]
#[case::ef_below_default_m(None, Some(10), "ef_construction must be at least m")]
#[case::default_ef_below_m(Some(200), None, "ef_construction must be at least m")]
#[case::ef_below_explicit_m(Some(16), Some(8), "ef_construction must be at least m")]
fn test_build_index_params_rejects_invalid_hnsw_options(
    #[case] m: Option<i32>,
    #[case] ef_construction: Option<i32>,
    #[case] expected_fragment: &str,
    #[values("IVF_HNSW_FLAT", "IVF_HNSW_SQ", "IVF_HNSW_PQ", "IVF_HNSW_RQ")] index_type: &str,
) {
    let mut request = CreateTableIndexRequest::new("vector".to_string(), index_type.to_string());
    request.m = m;
    request.ef_construction = ef_construction;

    let error = build_vector_params(&request).expect_err("invalid HNSW option should fail");
    let message = error.to_string();
    assert_eq!(mutation_error_code(error), ErrorCode::InvalidInput);
    assert!(
        message.contains(expected_fragment),
        "expected '{expected_fragment}' in error message: {message}"
    );
}

#[rstest]
#[case::scalar_btree("BTREE", Some(0), Some(0), Some(0), Some(0), Some(0))]
#[case::fts("FTS", Some(0), Some(0), Some(0), Some(0), Some(0))]
#[case::ivf_flat("IVF_FLAT", None, Some(0), Some(0), Some(0), Some(0))]
#[case::ivf_sq("IVF_SQ", None, Some(0), Some(4), Some(0), Some(0))]
#[case::ivf_rq("IVF_RQ", None, Some(0), None, Some(0), Some(0))]
#[case::ivf_hnsw_flat("IVF_HNSW_FLAT", None, Some(0), Some(0), None, None)]
#[case::ivf_hnsw_sq("IVF_HNSW_SQ", None, Some(0), Some(4), None, None)]
fn test_build_index_params_ignores_inapplicable_vector_options(
    #[case] index_type: &str,
    #[case] num_partitions: Option<i32>,
    #[case] num_sub_vectors: Option<i32>,
    #[case] num_bits: Option<i32>,
    #[case] m: Option<i32>,
    #[case] ef_construction: Option<i32>,
) {
    let mut request = CreateTableIndexRequest::new("col".to_string(), index_type.to_string());
    request.num_partitions = num_partitions;
    request.num_sub_vectors = num_sub_vectors;
    request.num_bits = num_bits;
    request.m = m;
    request.ef_construction = ef_construction;

    let built = DirectoryNamespace::build_index_params(&request)
        .expect("inapplicable vector options should remain ignored");
    if let DirectoryIndexParams::Vector { params, .. } = built {
        for stage in &params.stages {
            if let StageParams::SQ(sq) = stage {
                assert_eq!(sq.num_bits, 8);
            }
        }
    }
}

#[test]
fn test_query_request_for_analysis_preserves_options() {
    let expected = QueryTableRequest {
        id: Some(vec!["documents".to_string()]),
        branch: Some("review".to_string()),
        version: Some(3),
        identity: Some(Box::new(Identity {
            api_key: Some("test-key".to_string()),
            ..Default::default()
        })),
        context: Some([("request_id".to_string(), "review-test".to_string())].into()),
        full_text_query: Some(Box::new(QueryTableRequestFullTextQuery {
            structured_query: Some(Box::new(StructuredFtsQuery::new(ns_match_query(
                "lance", "body",
            )))),
            ..Default::default()
        })),
        k: 7,
        offset: Some(2),
        ..Default::default()
    };
    let request = AnalyzeTableQueryPlanRequest {
        id: expected.id.clone(),
        branch: expected.branch.clone(),
        version: expected.version,
        identity: expected.identity.clone(),
        context: expected.context.clone(),
        full_text_query: expected.full_text_query.clone(),
        k: expected.k,
        offset: expected.offset,
        ..Default::default()
    };

    assert_eq!(query_request_for_analysis(request), expected);
}

#[test]
fn test_build_engine_fts_query_match() {
    let mut ns_match = lance_namespace::models::MatchQuery::new("hello world".to_string());
    ns_match.column = Some("body".to_string());
    ns_match.operator = Some("AND".to_string());
    ns_match.fuzziness = Some(1);
    ns_match.max_expansions = Some(30);
    ns_match.boost = Some(2.0);
    ns_match.prefix_length = Some(2);

    let mut ns_query = lance_namespace::models::FtsQuery::new();
    ns_query.r#match = Some(Box::new(ns_match));

    match build_engine_fts_query(&ns_query).unwrap() {
        FtsQuery::Match(m) => {
            assert_eq!(m.terms, "hello world");
            assert_eq!(m.column, Some("body".to_string()));
            assert_eq!(m.operator, Operator::And);
            assert_eq!(m.fuzziness, Some(1));
            assert_eq!(m.max_expansions, 30);
            assert_eq!(m.boost, 2.0);
            assert_eq!(m.prefix_length, 2);
        }
        other => panic!("expected Match, got {:?}", other),
    }
}

#[rstest]
#[case::fuzziness("fuzziness")]
#[case::max_expansions("max_expansions")]
#[case::prefix_length("prefix_length")]
#[case::slop("slop")]
fn test_build_engine_fts_query_rejects_negative_options(#[case] field: &str) {
    let mut query = lance_namespace::models::FtsQuery::new();
    if field == "slop" {
        let mut phrase = lance_namespace::models::PhraseQuery::new("hello world".into());
        phrase.slop = Some(-1);
        query.phrase = Some(Box::new(phrase));
    } else {
        let mut m = lance_namespace::models::MatchQuery::new("hello world".into());
        match field {
            "fuzziness" => m.fuzziness = Some(-1),
            "max_expansions" => m.max_expansions = Some(-1),
            "prefix_length" => m.prefix_length = Some(-1),
            _ => unreachable!(),
        }
        query.r#match = Some(Box::new(m));
    }
    let err = build_engine_fts_query(&query).unwrap_err();
    assert!(matches!(err, NamespaceError::InvalidInput { .. }), "{err}");
    assert!(
        err.to_string()
            .contains(&format!("{field} must be non-negative, got -1")),
        "{err}"
    );
}

/// Wraps a namespace `MatchQuery` (with a column) as an `FtsQuery` for use as a clause in
/// compound queries (boolean / boost).
fn ns_match_query(terms: &str, column: &str) -> lance_namespace::models::FtsQuery {
    let mut m = lance_namespace::models::MatchQuery::new(terms.to_string());
    m.column = Some(column.to_string());
    let mut q = lance_namespace::models::FtsQuery::new();
    q.r#match = Some(Box::new(m));
    q
}

#[test]
fn test_build_engine_fts_query_phrase() {
    let mut ns_phrase = lance_namespace::models::PhraseQuery::new("hello world".to_string());
    ns_phrase.column = Some("body".to_string());
    ns_phrase.slop = Some(2);

    let mut ns_query = lance_namespace::models::FtsQuery::new();
    ns_query.phrase = Some(Box::new(ns_phrase));

    match build_engine_fts_query(&ns_query).unwrap() {
        FtsQuery::Phrase(p) => {
            assert_eq!(p.terms, "hello world");
            assert_eq!(p.column, Some("body".to_string()));
            assert_eq!(p.slop, 2);
        }
        other => panic!("expected Phrase, got {:?}", other),
    }
}

#[test]
fn test_build_engine_fts_query_multi_match() {
    let mut m1 = lance_namespace::models::MatchQuery::new("hello".to_string());
    m1.column = Some("title".to_string());
    let mut m2 = lance_namespace::models::MatchQuery::new("hello".to_string());
    m2.column = Some("body".to_string());
    m2.boost = Some(2.0);

    let ns_multi = lance_namespace::models::MultiMatchQuery::new(vec![m1, m2]);
    let mut ns_query = lance_namespace::models::FtsQuery::new();
    ns_query.multi_match = Some(Box::new(ns_multi));

    match build_engine_fts_query(&ns_query).unwrap() {
        FtsQuery::MultiMatch(mm) => {
            assert_eq!(mm.match_queries.len(), 2);
            assert_eq!(mm.match_queries[0].terms, "hello");
            assert_eq!(mm.match_queries[0].column, Some("title".to_string()));
            assert_eq!(mm.match_queries[1].column, Some("body".to_string()));
            assert_eq!(mm.match_queries[1].boost, 2.0);
        }
        other => panic!("expected MultiMatch, got {:?}", other),
    }
}

#[test]
fn test_build_engine_fts_query_boolean() {
    // BooleanQuery::new(must, must_not, should)
    let ns_boolean = lance_namespace::models::BooleanQuery::new(
        vec![ns_match_query("must-term", "body")],
        vec![ns_match_query("must-not-term", "body")],
        vec![ns_match_query("should-term", "body")],
    );
    let mut ns_query = lance_namespace::models::FtsQuery::new();
    ns_query.boolean = Some(Box::new(ns_boolean));

    match build_engine_fts_query(&ns_query).unwrap() {
        FtsQuery::Boolean(b) => {
            assert!(matches!(&b.must[..], [FtsQuery::Match(m)] if m.terms == "must-term"));
            assert!(matches!(&b.must_not[..], [FtsQuery::Match(m)] if m.terms == "must-not-term"));
            assert!(matches!(&b.should[..], [FtsQuery::Match(m)] if m.terms == "should-term"));
        }
        other => panic!("expected Boolean, got {:?}", other),
    }
}

#[test]
fn test_build_engine_fts_query_boost() {
    let mut ns_boost = lance_namespace::models::BoostQuery::new(
        ns_match_query("positive-term", "body"),
        ns_match_query("negative-term", "body"),
    );
    ns_boost.negative_boost = Some(0.25);

    let mut ns_query = lance_namespace::models::FtsQuery::new();
    ns_query.boost = Some(Box::new(ns_boost));

    match build_engine_fts_query(&ns_query).unwrap() {
        FtsQuery::Boost(b) => {
            assert!(
                matches!(b.positive.as_ref(), FtsQuery::Match(m) if m.terms == "positive-term")
            );
            assert!(
                matches!(b.negative.as_ref(), FtsQuery::Match(m) if m.terms == "negative-term")
            );
            assert_eq!(b.negative_boost, 0.25);
        }
        other => panic!("expected Boost, got {:?}", other),
    }
}

#[test]
fn test_build_engine_fts_query_requires_a_variant() {
    // An FtsQuery with no variant set is rejected rather than silently ignored.
    let empty = lance_namespace::models::FtsQuery::new();
    assert!(build_engine_fts_query(&empty).is_err());
}

/// `map_mutation_error` must classify commit-conflict variants the same way as
/// `convert_lance_commit_error` in `manifest.rs`: `CommitConflict` is a retries-exhausted
/// version collision that is safe to retry (`Throttling`), while the semantic-conflict variants
/// map to `ConcurrentModification`.
#[test]
fn test_map_mutation_error_commit_conflict_alignment() {
    let boxed = || -> Box<dyn std::error::Error + Send + Sync + 'static> {
        Box::<dyn std::error::Error + Send + Sync>::from("inner conflict")
    };

    let throttling_cases = vec![lance_core::Error::commit_conflict_source(1, boxed())];
    for err in throttling_cases {
        let code = mutation_error_code(DirectoryNamespace::map_mutation_error(
            err,
            "update",
            "memory://t",
        ));
        assert_eq!(code, ErrorCode::Throttling);
    }

    let concurrent_cases = vec![
        lance_core::Error::too_much_write_contention("contention"),
        lance_core::Error::retryable_commit_conflict_source(1, boxed()),
        lance_core::Error::incompatible_transaction_source(boxed()),
        lance_core::Error::version_conflict("conflict", 0, 3),
    ];
    for err in concurrent_cases {
        let code = mutation_error_code(DirectoryNamespace::map_mutation_error(
            err,
            "update",
            "memory://t",
        ));
        assert_eq!(code, ErrorCode::ConcurrentModification);
    }
}

#[test]
fn test_classify_storage_error_maps_variants_and_preserves_evidence() {
    let throttle: Error = StorageError::Generic {
        store: "test",
        source: "list request failed, after 3 retries, max_retries: 3 - 503 ServerBusy".into(),
    }
    .into();
    assert!(matches!(throttle, Error::IO { .. }));
    let classified = DirectoryNamespace::classify_storage_error(throttle);
    let msg = classified.to_string();
    assert_eq!(mutation_error_code(classified), ErrorCode::Throttling);
    assert!(
        msg.to_ascii_lowercase().contains("serverbusy"),
        "throttle evidence lost: {msg}"
    );

    let service: Error = StorageError::Generic {
        store: "test",
        source: "504 Gateway Timeout".into(),
    }
    .into();
    assert_eq!(
        mutation_error_code(DirectoryNamespace::classify_storage_error(service)),
        ErrorCode::ServiceUnavailable
    );

    let internal: Error = StorageError::Generic {
        store: "test",
        source: "disk caught fire".into(),
    }
    .into();
    assert_eq!(
        mutation_error_code(DirectoryNamespace::classify_storage_error(internal)),
        ErrorCode::Internal
    );

    // A pre-existing namespace error keeps its own code rather than being reclassified.
    let preexisting: Error = NamespaceError::TableAlreadyExists {
        message: "t".to_string(),
    }
    .into();
    assert_eq!(
        mutation_error_code(DirectoryNamespace::classify_storage_error(preexisting)),
        ErrorCode::TableAlreadyExists
    );
}

/// A storage error coalesced through a shared cache load arrives wrapped in
/// `Error::Shared` while other waiters still hold it, and must be classified
/// as the IO error it wraps.
#[test]
fn test_storage_error_classification_sees_through_shared() {
    let shared = |os_err: StorageError| Error::Shared {
        source: Arc::new(os_err.into()),
    };
    let throttle = || StorageError::Generic {
        store: "test",
        source: "after 3 retries, max_retries: 3 - 503 ServerBusy".into(),
    };
    assert_eq!(
        mutation_error_code(DirectoryNamespace::classify_storage_error(shared(
            throttle()
        ))),
        ErrorCode::Throttling
    );
    assert_eq!(
        mutation_error_code(DirectoryNamespace::map_open_error(
            shared(throttle()),
            NamespaceError::TableNotFound {
                message: "t".to_string(),
            }
        )),
        ErrorCode::Throttling
    );
    assert!(manifest::ManifestNamespace::is_not_found_load_error(
        &shared(StorageError::NotFound {
            path: "x".to_string(),
            source: "missing".into(),
        })
    ));
}

#[test]
fn test_is_manifest_table_absent_error() {
    let table_not_found: Error = NamespaceError::TableNotFound {
        message: "t".to_string(),
    }
    .into();
    assert!(DirectoryNamespace::is_manifest_table_absent_error(
        &table_not_found
    ));
    let raw_not_found: Error = StorageError::NotFound {
        path: "t".to_string(),
        source: "x".into(),
    }
    .into();
    assert!(DirectoryNamespace::is_manifest_table_absent_error(
        &raw_not_found
    ));

    let throttle: Error = StorageError::Generic {
        store: "test",
        source: "after 3 retries, max_retries: 3 ServerBusy".into(),
    }
    .into();
    assert!(!DirectoryNamespace::is_manifest_table_absent_error(
        &throttle
    ));
    let internal: Error = NamespaceError::Internal {
        message: "boom".to_string(),
    }
    .into();
    assert!(!DirectoryNamespace::is_manifest_table_absent_error(
        &internal
    ));
}

#[test]
fn test_map_open_error() {
    let not_found = || NamespaceError::TableNotFound {
        message: "table at 'x' not found: ...".to_string(),
    };

    let throttle: Error = StorageError::Generic {
        store: "test",
        source: "after 3 retries, max_retries: 3 - 503 ServerBusy".into(),
    }
    .into();
    assert_eq!(
        mutation_error_code(DirectoryNamespace::map_open_error(throttle, not_found())),
        ErrorCode::Throttling
    );

    let generic_io: Error = StorageError::Generic {
        store: "test",
        source: "connection reset".into(),
    }
    .into();
    assert_eq!(
        mutation_error_code(DirectoryNamespace::map_open_error(generic_io, not_found())),
        ErrorCode::Internal
    );

    // A damaged manifest must not read as a missing table: a caller could create it anew.
    let corrupt_file = Error::corrupt_file_named("_versions/1.manifest", "cut short");
    assert_eq!(
        mutation_error_code(DirectoryNamespace::map_open_error(
            corrupt_file,
            not_found()
        )),
        ErrorCode::Internal
    );

    let io_not_found: Error = StorageError::NotFound {
        path: "x".to_string(),
        source: "missing".into(),
    }
    .into();
    assert_eq!(
        mutation_error_code(DirectoryNamespace::map_open_error(
            io_not_found,
            not_found()
        )),
        ErrorCode::TableNotFound
    );

    let dataset_not_found = Error::dataset_not_found("x".to_string(), "missing".into());
    assert_eq!(
        mutation_error_code(DirectoryNamespace::map_open_error(
            dataset_not_found,
            not_found()
        )),
        ErrorCode::TableNotFound
    );

    // RefNotFound is not an IO error, so it is not reclassified as a storage error.
    let ref_not_found = Error::RefNotFound {
        message: "branch 'b' does not exist".to_string(),
    };
    assert_eq!(
        mutation_error_code(DirectoryNamespace::map_open_error(
            ref_not_found,
            not_found()
        )),
        ErrorCode::TableNotFound
    );

    // The caller's not-found variant is honored, but a throttle still propagates.
    let version_miss = Error::RefNotFound {
        message: "version 5 does not exist".to_string(),
    };
    assert_eq!(
        mutation_error_code(DirectoryNamespace::map_open_error(
            version_miss,
            NamespaceError::TableVersionNotFound {
                message: "version 5 not found".to_string(),
            },
        )),
        ErrorCode::TableVersionNotFound
    );
    let version_throttle: Error = StorageError::Generic {
        store: "test",
        source: "after 3 retries, max_retries: 3 - 503 ServerBusy".into(),
    }
    .into();
    assert_eq!(
        mutation_error_code(DirectoryNamespace::map_open_error(
            version_throttle,
            NamespaceError::TableVersionNotFound {
                message: "version 5 not found".to_string(),
            },
        )),
        ErrorCode::Throttling
    );
}

#[rstest]
#[case::v1("5.manifest", Some(5))]
#[case::v1_zero("0.manifest", Some(0))]
#[case::v2("18446744073709551610.manifest", Some(5))]
#[case::v2_zero("18446744073709551615.manifest", Some(0))]
#[case::data("data.lance", None)]
#[case::detached("d9223372036854775809.manifest", None)]
#[case::leading_zero("05.manifest", None)]
#[case::backup("5.backup.manifest", None)]
#[case::nested("staging/5.manifest", None)]
fn test_committed_manifest(#[case] entry: &str, #[case] expected: Option<u64>) {
    let table = Path::from("example.lance");
    let path = Path::parse(format!("{table}/{VERSIONS_DIR}/{entry}")).unwrap();
    assert_eq!(
        DirectoryNamespace::committed_manifest(&table, &path).map(|(_, version)| version),
        expected
    );
}
