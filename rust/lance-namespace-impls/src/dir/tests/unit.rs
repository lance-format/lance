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
    let throttle: Error = StorageError::Io {
        status: None,
        retryable: true,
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

    let service: Error = StorageError::Io {
        status: None,
        retryable: true,
        source: "504 Gateway Timeout".into(),
    }
    .into();
    assert_eq!(
        mutation_error_code(DirectoryNamespace::classify_storage_error(service)),
        ErrorCode::ServiceUnavailable
    );

    let internal: Error = StorageError::Io {
        status: None,
        retryable: true,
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
    let throttle = || StorageError::Io {
        status: None,
        retryable: true,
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

    let throttle: Error = StorageError::Io {
        status: None,
        retryable: true,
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

    let throttle: Error = StorageError::Io {
        status: None,
        retryable: true,
        source: "after 3 retries, max_retries: 3 - 503 ServerBusy".into(),
    }
    .into();
    assert_eq!(
        mutation_error_code(DirectoryNamespace::map_open_error(throttle, not_found())),
        ErrorCode::Throttling
    );

    let generic_io: Error = StorageError::Io {
        status: None,
        retryable: true,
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
    let version_throttle: Error = StorageError::Io {
        status: None,
        retryable: true,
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
