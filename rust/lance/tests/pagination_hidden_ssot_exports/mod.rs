// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! External-crate verification for minimal `#[doc(hidden)] pub` SSOT exports
//! used by downstream pagination and index-metadata callers.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use arrow_array::{ArrayRef, ListArray, StringArray};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType, Field};
use datafusion::common::ScalarValue;
use datafusion::logical_expr::{Case, Expr, col, lit};
use lance::dataset::scanner::pagination::{encode_expr_canonical, encode_fts_query_canonical};
use lance::index::vector::{is_vector_details_type, metric_type_from_index_metadata};
use lance::index::{
    index_details_have_reader, index_type_is_known, is_definition_only_segment,
    segment_has_vector_details, segment_may_be_vector,
};
use lance_core::FieldId;
use lance_index::INDEX_FILE_NAME;
use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use lance_index::pb::vector_index_details::{Compression, FlatCompression};
use lance_index::pb::{RTreeIndexDetails, VectorIndexDetails, VectorMetricType};
use lance_index::pbold::BTreeIndexDetails;
use lance_index::scalar::inverted::query::{
    CombinedFieldsQuery, FtsQuery, MatchQuery, Operator, PhraseQuery,
};
use lance_linalg::distance::{DistanceType, MetricType};
use lance_table::format::{IndexFile, IndexMetadata};
use roaring::RoaringBitmap;
use uuid::Uuid;

fn push_len_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(bytes);
}

fn sample_segment(
    name: &str,
    details: Option<prost_types::Any>,
    files: Option<Vec<IndexFile>>,
    fragments: Option<RoaringBitmap>,
) -> IndexMetadata {
    IndexMetadata {
        uuid: Uuid::new_v4(),
        name: name.to_string(),
        fields: vec![FieldId::from(0)],
        covering_fields: vec![],
        dataset_version: 1,
        fragment_bitmap: fragments,
        index_details: details.map(Arc::new),
        index_version: 0,
        created_at: None,
        base_id: None,
        files,
        clustering_id: None,
        metadata: HashMap::new(),
        local_fragment_aliases: BTreeMap::new(),
        minor_version: 0,
    }
}

#[test]
fn test_hidden_encode_expr_canonical_disambiguates_nested_literals_and_case() {
    let item_field = Arc::new(Field::new("item", DataType::Utf8, true));
    let expr_a = Expr::Literal(
        ScalarValue::List(Arc::new(
            ListArray::try_new(
                item_field.clone(),
                OffsetBuffer::from_lengths([1]),
                Arc::new(StringArray::from(vec!["a, b"])) as ArrayRef,
                None,
            )
            .unwrap(),
        )),
        None,
    );
    let expr_b = Expr::Literal(
        ScalarValue::List(Arc::new(
            ListArray::try_new(
                item_field,
                OffsetBuffer::from_lengths([2]),
                Arc::new(StringArray::from(vec!["a", "b"])) as ArrayRef,
                None,
            )
            .unwrap(),
        )),
        None,
    );

    let bytes_a = encode_expr_canonical(&expr_a);
    let bytes_b = encode_expr_canonical(&expr_b);
    assert!(!bytes_a.is_empty());
    assert_eq!(bytes_a, encode_expr_canonical(&expr_a));
    assert_ne!(bytes_a, bytes_b);

    let case_operand = Expr::Case(Case::new(
        Some(Box::new(col("x"))),
        vec![(Box::new(lit(1i32)), Box::new(lit(10i32)))],
        None,
    ));
    let case_searched = Expr::Case(Case::new(
        None,
        vec![(Box::new(col("x").eq(lit(1i32))), Box::new(lit(10i32)))],
        None,
    ));
    assert_ne!(
        encode_expr_canonical(&case_operand),
        encode_expr_canonical(&case_searched),
    );
}

#[test]
fn test_hidden_encode_fts_query_canonical_golden_bytes() {
    // 1. CombinedFields with unequal weights and Operator::Or pins:
    //    - Operator::Or == 2 (not 0)
    //    - raw 4-byte LE weight (not length-prefixed)
    let combined = CombinedFieldsQuery::try_new(
        "rust lance".to_string(),
        vec!["title".to_string(), "body".to_string()],
    )
    .unwrap()
    .try_with_boosts(vec![1.5, 3.0])
    .unwrap()
    .with_operator(Operator::Or)
    .try_with_boost(2.0)
    .unwrap();
    let mut actual_combined = Vec::new();
    encode_fts_query_canonical(&FtsQuery::CombinedFields(combined), &mut actual_combined);

    let mut expected_combined = Vec::new();
    push_len_bytes(&mut expected_combined, b"CombinedFields");
    push_len_bytes(&mut expected_combined, b"rust lance");
    expected_combined.push(2u8); // Operator::Or
    expected_combined.extend_from_slice(&2.0f32.to_bits().to_le_bytes());
    expected_combined.extend_from_slice(&2u64.to_le_bytes());
    push_len_bytes(&mut expected_combined, b"title");
    expected_combined.extend_from_slice(&1.5f32.to_bits().to_le_bytes());
    push_len_bytes(&mut expected_combined, b"body");
    expected_combined.extend_from_slice(&3.0f32.to_bits().to_le_bytes());
    assert_eq!(actual_combined, expected_combined);

    // 2. MatchQuery pins Operator::And == 1 and separate Match / MatchLastAsPrefix tags.
    let base_match = MatchQuery::new("lance".to_string())
        .with_column(Some("text".to_string()))
        .with_operator(Operator::And)
        .with_fuzziness(Some(0))
        .with_max_expansions(50)
        .with_prefix_length(0);
    let mut actual_match = Vec::new();
    encode_fts_query_canonical(&FtsQuery::Match(base_match.clone()), &mut actual_match);

    let mut expected_match = Vec::new();
    push_len_bytes(&mut expected_match, b"Match");
    expected_match.push(1u8); // Some("text")
    push_len_bytes(&mut expected_match, b"text");
    push_len_bytes(&mut expected_match, b"lance");
    expected_match.extend_from_slice(&1.0f32.to_bits().to_le_bytes());
    expected_match.push(1u8); // Some(0)
    expected_match.extend_from_slice(&0u32.to_le_bytes());
    expected_match.extend_from_slice(&50u64.to_le_bytes());
    expected_match.push(1u8); // Operator::And
    expected_match.extend_from_slice(&0u32.to_le_bytes());
    expected_match.push(0u8); // DocumentGranularity None
    assert_eq!(actual_match, expected_match);

    let mut actual_prefix = Vec::new();
    encode_fts_query_canonical(
        &FtsQuery::Match(base_match.with_last_as_prefix(true)),
        &mut actual_prefix,
    );
    let mut expected_prefix_tag = Vec::new();
    push_len_bytes(&mut expected_prefix_tag, b"MatchLastAsPrefix");
    assert!(actual_prefix.starts_with(&expected_prefix_tag));
    assert_ne!(actual_match, actual_prefix);

    // 3. PhraseQuery pins separate Phrase / PhraseAllowTextFallback tags.
    let base_phrase =
        PhraseQuery::new("lazy wal".to_string()).with_column(Some("text".to_string()));
    let mut actual_phrase = Vec::new();
    encode_fts_query_canonical(&FtsQuery::Phrase(base_phrase.clone()), &mut actual_phrase);
    let mut actual_fallback = Vec::new();
    encode_fts_query_canonical(
        &FtsQuery::Phrase(base_phrase.with_allow_text_fallback(true)),
        &mut actual_fallback,
    );
    let mut expected_phrase_tag = Vec::new();
    push_len_bytes(&mut expected_phrase_tag, b"Phrase");
    let mut expected_fallback_tag = Vec::new();
    push_len_bytes(&mut expected_fallback_tag, b"PhraseAllowTextFallback");
    assert!(actual_phrase.starts_with(&expected_phrase_tag));
    assert!(actual_fallback.starts_with(&expected_fallback_tag));
    assert_ne!(actual_phrase, actual_fallback);
}

#[test]
fn test_hidden_index_segment_and_vector_details_exports() {
    // Definition-only segment predicate.
    let def_only = sample_segment("vec_idx", None, None, Some(RoaringBitmap::new()));
    assert!(is_definition_only_segment(&def_only));

    let empty_files_def_only =
        sample_segment("vec_idx", None, Some(vec![]), Some(RoaringBitmap::new()));
    assert!(is_definition_only_segment(&empty_files_def_only));

    let populated = sample_segment(
        "vec_idx",
        None,
        None,
        Some(RoaringBitmap::from_iter([0u32])),
    );
    assert!(!is_definition_only_segment(&populated));

    let with_legacy_file = sample_segment(
        "vec_idx",
        None,
        Some(vec![IndexFile {
            path: INDEX_FILE_NAME.to_string(),
            size_bytes: 128,
            file_metadata_size_bytes: None,
        }]),
        Some(RoaringBitmap::new()),
    );
    assert!(!is_definition_only_segment(&with_legacy_file));
    assert!(segment_has_vector_details(&with_legacy_file));
    assert!(segment_may_be_vector(&with_legacy_file));

    let missing_bitmap = sample_segment("vec_idx", None, None, None);
    assert!(!is_definition_only_segment(&missing_bitmap));
    assert!(!segment_has_vector_details(&missing_bitmap));
    assert!(segment_may_be_vector(&missing_bitmap));

    // Vector details type URL recognition and metric extraction.
    assert!(is_vector_details_type(
        "type.googleapis.com/LANCE.INDEX.PB.VECTORINDEXDETAILS"
    ));
    assert!(is_vector_details_type(
        "type.googleapis.com/lance.index.VectorIndexDetails"
    ));
    assert!(is_vector_details_type(
        "type.googleapis.com/lance.table.VectorIndexDetails"
    ));
    assert!(!is_vector_details_type(
        "type.googleapis.com/example.VectorIndexDetails"
    ));

    // Non-default Compression::Flat ensures even L2 (enum value 0) serializes non-empty bytes.
    for (pb_metric, expected) in [
        (VectorMetricType::L2, DistanceType::L2),
        (VectorMetricType::Cosine, MetricType::Cosine),
        (VectorMetricType::Dot, DistanceType::Dot),
        (VectorMetricType::Hamming, DistanceType::Hamming),
    ] {
        let details = prost_types::Any::from_msg(&VectorIndexDetails {
            metric_type: pb_metric.into(),
            compression: Some(Compression::Flat(FlatCompression {})),
            ..Default::default()
        })
        .unwrap();
        let seg = sample_segment("vec_idx", Some(details), None, None);
        assert!(segment_has_vector_details(&seg));
        assert!(segment_may_be_vector(&seg));
        assert!(index_type_is_known(&seg));
        assert_eq!(metric_type_from_index_metadata(&seg), Some(expected));
    }

    // Legacy marker and empty VectorIndexDetails return None for metric.
    let legacy_marker = prost_types::Any {
        type_url: "type.googleapis.com/lance.table.VectorIndexDetails".to_string(),
        value: vec![],
    };
    let legacy_seg = sample_segment("vec_idx", Some(legacy_marker), None, None);
    assert!(segment_has_vector_details(&legacy_seg));
    assert_eq!(metric_type_from_index_metadata(&legacy_seg), None);

    let btree_details = prost_types::Any::from_msg(&BTreeIndexDetails::default()).unwrap();
    let btree_seg = sample_segment("btree_idx", Some(btree_details), None, None);
    assert!(!segment_has_vector_details(&btree_seg));
    assert!(!segment_may_be_vector(&btree_seg));
    assert!(index_type_is_known(&btree_seg));
    assert_eq!(metric_type_from_index_metadata(&btree_seg), None);

    let unknown_details = prost_types::Any {
        type_url: "type.googleapis.com/example.UnknownIndexDetails".to_string(),
        value: vec![],
    };
    assert!(!index_details_have_reader(&unknown_details.type_url));
    let unknown_seg = sample_segment("unknown_idx", Some(unknown_details.clone()), None, None);
    assert!(!index_type_is_known(&unknown_seg));

    // System indices stay known regardless of details type URL.
    let system_seg = sample_segment(FRAG_REUSE_INDEX_NAME, Some(unknown_details), None, None);
    assert!(index_type_is_known(&system_seg));

    // RTree reader availability tracks the `geo` Cargo feature.
    let rtree_details = prost_types::Any::from_msg(&RTreeIndexDetails::default()).unwrap();
    assert_eq!(
        index_details_have_reader(&rtree_details.type_url),
        cfg!(feature = "geo")
    );
}
