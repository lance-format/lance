// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The ASCII folding algorithm of FTS and NGram segments, which each segment's
//! format version selects: a new index is written at the version that selects
//! the preserving algorithm, and every segment derived from an existing index
//! (by an append, an optimize or a merge) keeps that index's format version
//! and so its algorithm.
//!
//! The algorithm is not a creation option. An index written before the
//! preserving algorithm existed is reproduced here by a build compatible with
//! such a segment's version
//! ([`lance::index::CreateIndexBuilder::compatible_index_version`]), which is
//! what an older writer built.

use std::sync::Arc;

use arrow_array::{RecordBatch, RecordBatchIterator, StringArray, cast::AsArray};
use arrow_schema::{DataType, Field, Schema};
use lance::{
    Dataset,
    dataset::{
        WriteParams,
        mem_wal::{DatasetMemWalExt, ShardManifestStore, ShardWriterConfig, util::sstable_uri},
    },
    index::DatasetIndexExt,
};
use lance_core::utils::tempfile::TempStrDir;
use lance_index::{
    IndexType,
    optimize::OptimizeOptions,
    pbold::NGramIndexDetails,
    scalar::{
        BuiltinIndexType, FullTextSearchQuery, InvertedIndexParams, ScalarIndexParams,
        inverted::{INVERTED_PRESERVING_FOLDING_VERSION, INVERTED_ROW_ADDR_DOMAIN_VERSION},
        ngram::{
            NGRAM_PRESERVING_FOLDING_VERSION, NGRAM_ROW_ADDR_DOMAIN_VERSION,
            NGRAM_ROW_ID_DOMAIN_VERSION,
        },
    },
};
use lance_io::object_store::ObjectStore;
use prost::Message;
use rstest::rstest;
use uuid::Uuid;

async fn write_text(dir: &TempStrDir, values: &[&str], stable_row_ids: bool) -> Dataset {
    let schema = Arc::new(Schema::new(vec![Field::new("text", DataType::Utf8, false)]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(StringArray::from_iter_values(
            values.iter().copied(),
        ))],
    )
    .unwrap();
    let params = WriteParams {
        enable_stable_row_ids: stable_row_ids,
        ..Default::default()
    };
    Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        dir.as_str(),
        Some(params),
    )
    .await
    .unwrap()
}

async fn append_text(dataset: &mut Dataset, values: &[&str]) {
    let schema = Arc::new(Schema::new(vec![Field::new("text", DataType::Utf8, false)]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(StringArray::from_iter_values(
            values.iter().copied(),
        ))],
    )
    .unwrap();
    dataset
        .append(RecordBatchIterator::new(vec![Ok(batch)], schema), None)
        .await
        .unwrap();
}

async fn fts_texts(dataset: &Dataset, query: &str) -> Vec<String> {
    let batch = dataset
        .scan()
        .project(&["text"])
        .unwrap()
        .full_text_search(FullTextSearchQuery::new(query.to_string()))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut texts = batch
        .column_by_name("text")
        .unwrap()
        .as_string::<i32>()
        .iter()
        .map(|text| text.unwrap().to_string())
        .collect::<Vec<_>>();
    texts.sort();
    texts
}

async fn contains_texts(dataset: &Dataset, needle: &str) -> Vec<String> {
    let batch = dataset
        .scan()
        .project(&["text"])
        .unwrap()
        .filter(&format!("contains(text, '{needle}')"))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut texts = batch
        .column_by_name("text")
        .unwrap()
        .as_string::<i32>()
        .iter()
        .map(|text| text.unwrap().to_string())
        .collect::<Vec<_>>();
    texts.sort();
    texts
}

/// Each segment's format version, which selects its folding algorithm.
async fn fts_segments(dataset: &Dataset) -> Vec<i32> {
    fts_segments_named(dataset, "text_idx").await
}

async fn fts_segments_named(dataset: &Dataset, name: &str) -> Vec<i32> {
    let segments = dataset.load_indices_by_name(name).await.unwrap();
    assert!(!segments.is_empty());
    segments
        .iter()
        .map(|segment| segment.index_version)
        .collect()
}

/// Each NGram segment's format version. Its details are always empty: the
/// version alone selects the folding algorithm.
async fn ngram_segments(dataset: &Dataset) -> Vec<i32> {
    let segments = dataset.load_indices_by_name("text_idx").await.unwrap();
    assert!(!segments.is_empty());
    segments
        .iter()
        .map(|segment| {
            let details = segment.index_details.as_ref().unwrap();
            assert_eq!(
                NGramIndexDetails::decode(details.value.as_slice()).unwrap(),
                NGramIndexDetails::default()
            );
            segment.index_version
        })
        .collect()
}

fn half() -> &'static str {
    "\u{bd}"
}

/// A new FTS index folds "½" to "1/2" and is written at the version that
/// selects that algorithm; segments added by appends and optimization keep the
/// version.
#[rstest]
#[tokio::test]
async fn test_new_fts_index_preserves_non_ascii(#[values(false, true)] stable_row_ids: bool) {
    let dir = TempStrDir::default();
    let mut dataset = write_text(&dir, &["\u{bd} cup", "12 cup"], stable_row_ids).await;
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
    let expected = vec![INVERTED_PRESERVING_FOLDING_VERSION as i32];
    assert_eq!(fts_segments(&dataset).await, expected);
    assert_eq!(fts_texts(&dataset, half()).await, ["\u{bd} cup"]);

    // Rows the index does not cover yet are tokenized like the index.
    append_text(&mut dataset, &["\u{bd} jar", "12 jar"]).await;
    assert_eq!(
        fts_texts(&dataset, half()).await,
        ["\u{bd} cup", "\u{bd} jar"]
    );
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    for segment in fts_segments(&dataset).await {
        assert_eq!(segment, expected[0]);
    }
    assert_eq!(
        fts_texts(&dataset, half()).await,
        ["\u{bd} cup", "\u{bd} jar"]
    );

    dataset
        .optimize_indices(&OptimizeOptions::merge(10))
        .await
        .unwrap();
    assert_eq!(fts_segments(&dataset).await, expected);
    assert_eq!(
        fts_texts(&dataset, half()).await,
        ["\u{bd} cup", "\u{bd} jar"]
    );
}

/// Build an FTS index named `text_idx` the way a writer that predates the
/// preserving algorithm did.
async fn create_historical_fts_index(dataset: &mut Dataset) {
    dataset
        .create_index_builder(
            &["text"],
            IndexType::Inverted,
            &InvertedIndexParams::default(),
        )
        .name("text_idx".into())
        .replace(true)
        .compatible_index_version(INVERTED_ROW_ADDR_DOMAIN_VERSION)
        .await
        .unwrap();
}

/// An FTS index with the historical algorithm -- what every older writer built
/// -- stays at the version it was written at, which older readers understand,
/// and keeps folding "½" to "12" through appends, optimization and merges.
#[rstest]
#[tokio::test]
async fn test_historical_fts_index_keeps_its_policy(#[values(false, true)] stable_row_ids: bool) {
    let dir = TempStrDir::default();
    let mut dataset = write_text(&dir, &["\u{bd} cup", "12 cup"], stable_row_ids).await;
    create_historical_fts_index(&mut dataset).await;
    let written = fts_segments(&dataset).await;
    assert_eq!(written.len(), 1);
    let written = written[0];
    if stable_row_ids {
        assert_eq!(written, INVERTED_ROW_ADDR_DOMAIN_VERSION as i32);
    } else {
        // Without stable row ids the pre-migration version, as before.
        assert!(
            written < INVERTED_ROW_ADDR_DOMAIN_VERSION as i32,
            "{written}"
        );
    }
    let check = |segments: Vec<i32>| {
        for version in segments {
            assert_eq!(version, written);
        }
    };
    assert_eq!(fts_texts(&dataset, half()).await, ["12 cup", "\u{bd} cup"]);

    // Rows the index does not cover yet are tokenized like the index.
    append_text(&mut dataset, &["\u{bd} jar", "12 jar"]).await;
    assert_eq!(
        fts_texts(&dataset, half()).await,
        ["12 cup", "12 jar", "\u{bd} cup", "\u{bd} jar"]
    );
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    check(fts_segments(&dataset).await);
    assert_eq!(
        fts_texts(&dataset, half()).await,
        ["12 cup", "12 jar", "\u{bd} cup", "\u{bd} jar"]
    );

    dataset
        .optimize_indices(&OptimizeOptions::merge(10))
        .await
        .unwrap();
    check(fts_segments(&dataset).await);
    assert_eq!(
        fts_texts(&dataset, half()).await,
        ["12 cup", "12 jar", "\u{bd} cup", "\u{bd} jar"]
    );
}

/// The values of `column` whose FTS index on `column` matches "½".
async fn fts_column_texts(dataset: &Dataset, column: &str) -> Vec<String> {
    let batch = dataset
        .scan()
        .project(&[column])
        .unwrap()
        .full_text_search(
            FullTextSearchQuery::new(half().to_string())
                .with_column(column.to_string())
                .unwrap(),
        )
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut texts = batch
        .column_by_name(column)
        .unwrap()
        .as_string::<i32>()
        .iter()
        .map(|text| text.unwrap().to_string())
        .collect::<Vec<_>>();
    texts.sort();
    texts
}

/// An old-version FTS index and a new one on the same table each fold query
/// text the way they folded their own rows, through appends and optimization;
/// rebuilding the old one with `replace` makes it a new index.
#[rstest]
#[tokio::test]
async fn test_old_and_new_fts_indexes_side_by_side(#[values(false, true)] stable_row_ids: bool) {
    let dir = TempStrDir::default();
    let schema = Arc::new(Schema::new(vec![
        Field::new("text", DataType::Utf8, false),
        Field::new("other", DataType::Utf8, false),
    ]));
    let batch = |values: &[&str]| {
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from_iter_values(values.iter().copied())),
                Arc::new(StringArray::from_iter_values(values.iter().copied())),
            ],
        )
        .unwrap()
    };
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch(&["\u{bd} cup", "12 cup"]))], schema.clone()),
        dir.as_str(),
        Some(WriteParams {
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    create_historical_fts_index(&mut dataset).await;
    dataset
        .create_index(
            &["other"],
            IndexType::Inverted,
            Some("other_idx".into()),
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let old_version = fts_segments(&dataset).await[0];
    assert!(old_version <= INVERTED_ROW_ADDR_DOMAIN_VERSION as i32);
    let new_version = [INVERTED_PRESERVING_FOLDING_VERSION as i32];
    assert_eq!(fts_segments_named(&dataset, "other_idx").await, new_version);

    assert_eq!(
        fts_column_texts(&dataset, "text").await,
        ["12 cup", "\u{bd} cup"]
    );
    assert_eq!(fts_column_texts(&dataset, "other").await, ["\u{bd} cup"]);

    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(batch(&["\u{bd} jar", "12 jar"]))], schema.clone()),
            None,
        )
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    for version in fts_segments(&dataset).await {
        assert_eq!(version, old_version);
    }
    for version in fts_segments_named(&dataset, "other_idx").await {
        assert_eq!(version, new_version[0]);
    }
    assert_eq!(
        fts_column_texts(&dataset, "text").await,
        ["12 cup", "12 jar", "\u{bd} cup", "\u{bd} jar"]
    );
    assert_eq!(
        fts_column_texts(&dataset, "other").await,
        ["\u{bd} cup", "\u{bd} jar"]
    );

    // Rebuilding the old index makes it a new one.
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
    assert_eq!(fts_segments(&dataset).await, new_version);
    assert_eq!(
        fts_column_texts(&dataset, "text").await,
        ["\u{bd} cup", "\u{bd} jar"]
    );
}

/// A new NGram index is written at the version that selects the preserving
/// algorithm, even without stable row ids, where the other new segments keep
/// the row-id-domain version; appends and optimization keep it.
#[rstest]
#[tokio::test]
async fn test_new_ngram_index_preserves_non_ascii(#[values(false, true)] stable_row_ids: bool) {
    let dir = TempStrDir::default();
    let mut dataset = write_text(&dir, &["xa\u{bd}by", "xa12by"], stable_row_ids).await;
    dataset
        .create_index(
            &["text"],
            IndexType::NGram,
            Some("text_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::NGram),
            true,
        )
        .await
        .unwrap();
    let expected = NGRAM_PRESERVING_FOLDING_VERSION as i32;
    assert_eq!(ngram_segments(&dataset).await, [expected]);
    assert_eq!(contains_texts(&dataset, "a\u{bd}b").await, ["xa\u{bd}by"]);
    assert_eq!(contains_texts(&dataset, "a12b").await, ["xa12by"]);

    append_text(&mut dataset, &["ya\u{bd}bz", "ya12bz"]).await;
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    for segment in ngram_segments(&dataset).await {
        assert_eq!(segment, expected);
    }
    dataset
        .optimize_indices(&OptimizeOptions::merge(10))
        .await
        .unwrap();
    assert_eq!(ngram_segments(&dataset).await, [expected]);
    assert_eq!(
        contains_texts(&dataset, "a\u{bd}b").await,
        ["xa\u{bd}by", "ya\u{bd}bz"]
    );
    assert_eq!(contains_texts(&dataset, "a12b").await, ["xa12by", "ya12bz"]);
}

/// An NGram index with the historical algorithm, built the way a writer that
/// predates the preserving algorithm did, keeps the format version every older
/// writer used through appends and optimization, and its candidates follow
/// the historical folding ("½" holds the trigrams of "12").
#[rstest]
#[tokio::test]
async fn test_historical_ngram_index_keeps_its_policy(#[values(false, true)] stable_row_ids: bool) {
    let dir = TempStrDir::default();
    let mut dataset = write_text(&dir, &["xa\u{bd}by", "xa12by"], stable_row_ids).await;
    dataset
        .create_index_builder(
            &["text"],
            IndexType::NGram,
            &ScalarIndexParams::for_builtin(BuiltinIndexType::NGram),
        )
        .name("text_idx".into())
        .replace(true)
        .compatible_index_version(NGRAM_ROW_ADDR_DOMAIN_VERSION)
        .await
        .unwrap();
    let expected_version = if stable_row_ids {
        NGRAM_ROW_ADDR_DOMAIN_VERSION
    } else {
        NGRAM_ROW_ID_DOMAIN_VERSION
    } as i32;
    assert_eq!(ngram_segments(&dataset).await, [expected_version]);
    assert_eq!(contains_texts(&dataset, "a\u{bd}b").await, ["xa\u{bd}by"]);

    append_text(&mut dataset, &["ya\u{bd}bz", "ya12bz"]).await;
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    for version in ngram_segments(&dataset).await {
        assert_eq!(version, expected_version);
    }
    dataset
        .optimize_indices(&OptimizeOptions::merge(10))
        .await
        .unwrap();
    assert_eq!(ngram_segments(&dataset).await, [expected_version]);
    assert_eq!(
        contains_texts(&dataset, "a\u{bd}b").await,
        ["xa\u{bd}by", "ya\u{bd}bz"]
    );
    assert_eq!(contains_texts(&dataset, "a12b").await, ["xa12by", "ya12bz"]);
}

/// The folding algorithm is not a creation option: parameters naming one
/// build a new index.
#[tokio::test]
async fn test_ascii_folding_policy_is_not_a_creation_option() {
    let dir = TempStrDir::default();
    let mut dataset = write_text(&dir, &["xa\u{bd}by", "xa12by"], true).await;
    dataset
        .create_index(
            &["text"],
            IndexType::NGram,
            Some("text_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::NGram)
                .with_params(&serde_json::json!({ "ascii_folding_policy": "historical" })),
            true,
        )
        .await
        .unwrap();
    assert_eq!(
        ngram_segments(&dataset).await,
        [NGRAM_PRESERVING_FOLDING_VERSION as i32]
    );
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("fts_idx".into()),
            &ScalarIndexParams::new("inverted".into())
                .with_params(&serde_json::json!({ "ascii_folding_policy": "historical" })),
            true,
        )
        .await
        .unwrap();
    assert_eq!(
        fts_segments_named(&dataset, "fts_idx").await,
        [INVERTED_PRESERVING_FOLDING_VERSION as i32]
    );
}

/// A MemWAL that maintains a new FTS index flushes segments at the index's
/// version, so they fold with the index's algorithm.
#[tokio::test]
async fn test_mem_wal_flush_keeps_new_fts_policy() {
    let dir = TempStrDir::default();
    let uri = format!("file://{}", dir.as_str());
    let mut id_metadata = std::collections::HashMap::new();
    id_metadata.insert(
        "lance-schema:unenforced-primary-key".to_string(),
        "true".to_string(),
    );
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false).with_metadata(id_metadata),
        Field::new("text", DataType::Utf8, true),
    ]));
    let batch = |ids: [i64; 2], texts: [&str; 2]| {
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(arrow_array::Int64Array::from_iter_values(ids)),
                Arc::new(StringArray::from_iter_values(texts)),
            ],
        )
        .unwrap()
    };
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch([0, 1], ["base", "base"]))], schema.clone()),
        &uri,
        None,
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_fts".to_string()),
            &InvertedIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    dataset
        .initialize_mem_wal()
        .maintained_indexes(["text_fts"])
        .execute()
        .await
        .unwrap();

    let shard_id = Uuid::new_v4();
    let writer = dataset
        .mem_wal_writer(
            shard_id,
            ShardWriterConfig::new(shard_id).with_durable_write(true),
        )
        .await
        .unwrap();
    writer
        .put(vec![batch([10, 11], ["\u{bd} cup", "12 cup"])])
        .await
        .unwrap();
    writer.close().await.unwrap();

    let (store, base_path) = ObjectStore::from_uri(&uri).await.unwrap();
    let dir_id = dataset
        .mem_wal_index_details()
        .await
        .unwrap()
        .unwrap()
        .dir_id;
    let manifest = ShardManifestStore::new(store, &base_path, &dir_id, shard_id, 2)
        .latest()
        .await
        .unwrap()
        .unwrap();
    assert_eq!(manifest.sstables.len(), 1);
    let sstable = Dataset::open(&sstable_uri(
        &uri,
        &dir_id,
        &shard_id,
        &manifest.sstables[0].path,
    ))
    .await
    .unwrap();
    assert_eq!(
        fts_segments_named(&sstable, "text_fts").await,
        [INVERTED_PRESERVING_FOLDING_VERSION as i32]
    );
    assert_eq!(fts_texts(&sstable, half()).await, ["\u{bd} cup"]);
}
