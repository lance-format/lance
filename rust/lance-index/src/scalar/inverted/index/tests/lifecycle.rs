// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::metrics::NoOpMetricsCollector;
use crate::progress::NoopIndexBuildProgress;
use crate::scalar::RowIdRemapper;
use crate::scalar::inverted::InvertedIndexPlugin;
use crate::scalar::inverted::index::posting_reader::remap_plain_posting_list;
use arrow::array::{Int32Builder, ListBuilder};
use lance_core::ROW_ADDR;
use lance_core::utils::address::RowAddress;
use lance_select::RowAddrTreeMap;
use roaring::RoaringTreemap;
use std::collections::HashMap;

use crate::{Index, pbold::InvertedIndexDetails};

/// `calculate_included_frags` reports that coverage cannot be rebuilt from the
/// index files rather than panicking (it was `unimplemented!()`): the posting
/// lists store row ids, which do not identify a fragment once stable row ids
/// are enabled. `migrate_indices` relies on this error to keep the
/// authoritative fragment bitmap recorded in the index metadata.
#[tokio::test]
async fn test_calculate_included_frags_is_unsupported() -> Result<()> {
    let dir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        ObjectStore::local().into(),
        dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let index = write_single_partition_index(
        store,
        InvertedIndexParams::default(),
        TokenSetFormat::default(),
        "hello",
        100,
        true,
    )
    .await?;

    let err = index.calculate_included_frags().await.unwrap_err();
    assert!(
        err.to_string()
            .contains("do not recalculate fragment coverage from their files"),
        "inverted coverage recovery must be not_supported, got: {err}"
    );
    Ok(())
}

/// Build a multi-partition inverted index in `store` with `num_partitions`
/// partitions, each carrying a handful of tokens/docs.
async fn build_multi_partition_index(
    store: &Arc<LanceIndexStore>,
    num_partitions: u64,
) -> (Arc<InvertedIndex>, Arc<LanceCache>) {
    for id in 0..num_partitions {
        let mut builder = InnerBuilder::new_with_format_version(
            id,
            false,
            TokenSetFormat::default(),
            InvertedListFormatVersion::V1,
        );
        // A few distinct tokens per partition so each posting file has real
        // content to read and materialize during prewarm.
        for t in 0..4u32 {
            builder.tokens.get_or_add(&format!("tok_{id}_{t}"));
            let mut posting =
                PostingListBuilder::new_with_posting_tail_codec(false, PostingTailCodec::Fixed32);
            let base = id * 1000 + t as u64 * 10;
            for d in 0..5u32 {
                posting.add(d, PositionRecorder::Count(1));
                builder.docs.append(base + d as u64, 4);
            }
            builder.posting_lists.push(posting);
        }
        builder.write(store.as_ref()).await.unwrap();
    }

    let partition_ids: Vec<u64> = (0..num_partitions).collect();
    let metadata = std::collections::HashMap::from_iter(vec![
        (
            "partitions".to_owned(),
            serde_json::to_string(&partition_ids).unwrap(),
        ),
        (
            "params".to_owned(),
            serde_json::to_string(&InvertedIndexParams::default()).unwrap(),
        ),
        (
            TOKEN_SET_FORMAT_KEY.to_owned(),
            TokenSetFormat::default().to_string(),
        ),
    ]);
    let mut writer = store
        .new_index_file(METADATA_FILE, Arc::new(arrow_schema::Schema::empty()))
        .await
        .unwrap();
    writer.finish_with_metadata(metadata).await.unwrap();

    // Keep the cache alive and return it: the partition readers hold only a
    // WeakLanceCache, so the prewarmed entries vanish if this Arc is dropped.
    let cache = Arc::new(LanceCache::with_capacity(1 << 20));
    let index = InvertedIndex::load(store.clone(), None, cache.as_ref())
        .await
        .unwrap();
    (index, cache)
}

/// The prewarm cost estimate must come from cheap object metadata (the
/// posting file length) without reading the posting data, and must be
/// monotonic in the partition's content.
#[tokio::test]
async fn test_posting_data_size_bytes_uses_file_length() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        ObjectStore::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let (index, _cache) = build_multi_partition_index(&store, 3).await;
    for part in &index.partitions {
        // File length is reported by object metadata at open time; it must be
        // non-trivial for a partition that actually holds postings.
        let est = part.inverted_list.posting_data_size_bytes();
        assert!(
            est > 0,
            "expected a non-zero posting-data size estimate, got {est}"
        );
    }
}

/// Each partition must read through the shared scheduler at a distinct base
/// priority. Tied priorities (every partition at 0) break the scheduler's
/// backpressure deadlock-break — which admits the lowest-priority in-flight
/// request — because there is no unique lowest request to advance, so a
/// concurrent multi-partition read (e.g. prewarm) can wedge. Distinct
/// per-partition priorities keep the in-flight set totally ordered.
#[tokio::test]
async fn test_partitions_load_with_distinct_priorities() {
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        ObjectStore::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let (index, _cache) = build_multi_partition_index(&store, 5).await;

    let mut priorities: Vec<u64> = index
        .partitions
        .iter()
        .map(|part| {
            part.store
                .as_any()
                .downcast_ref::<LanceIndexStore>()
                .expect("partition store should be a LanceIndexStore")
                .io_priority()
        })
        .collect();

    // Distinct and dense (0..N): every partition reads at its own priority,
    // so the shared scheduler sees a total order across all partitions. The
    // partitions may finish loading in any order, so sort before comparing —
    // what matters is that the priorities form a contiguous, collision-free
    // set, not which partition ended up at which slot.
    priorities.sort_unstable();
    assert_eq!(
        priorities,
        (0..index.partitions.len() as u64).collect::<Vec<_>>()
    );
}

#[tokio::test]
async fn test_update_preserves_v2_format_version() -> Result<()> {
    let src_dir = TempObjDir::default();
    let dest_dir = TempObjDir::default();
    let src_store = Arc::new(LanceIndexStore::new(
        ObjectStore::local().into(),
        src_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let dest_store = Arc::new(LanceIndexStore::new(
        ObjectStore::local().into(),
        dest_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let format_version = InvertedListFormatVersion::V2;
    let posting_tail_codec = format_version.posting_tail_codec();
    // A genuine pre-migration segment: it is loaded below as a legacy V2
    // index, so its docs file has to carry the legacy identity column too.
    let mut partition =
        InnerBuilder::new_with_format_version(0, false, TokenSetFormat::default(), format_version)
            .with_identity_column(lance_core::ROW_ID);
    partition.tokens.get_or_add("hello");
    let mut posting_list =
        PostingListBuilder::new_with_posting_tail_codec(false, posting_tail_codec);
    posting_list.add(0, PositionRecorder::Count(1));
    partition.posting_lists.push(posting_list);
    partition.docs.append(100, 1);
    partition.write(src_store.as_ref()).await?;

    let metadata = HashMap::from([
        (
            "partitions".to_owned(),
            serde_json::to_string(&vec![0_u64]).unwrap(),
        ),
        (
            "params".to_owned(),
            serde_json::to_string(&InvertedIndexParams::default()).unwrap(),
        ),
        (
            TOKEN_SET_FORMAT_KEY.to_owned(),
            TokenSetFormat::default().to_string(),
        ),
        (
            POSTING_TAIL_CODEC_KEY.to_owned(),
            posting_tail_codec.as_str().to_owned(),
        ),
    ]);
    let mut writer = src_store
        .new_index_file(METADATA_FILE, Arc::new(arrow_schema::Schema::empty()))
        .await
        .unwrap();
    writer.finish_with_metadata(metadata).await.unwrap();

    let index = InvertedIndex::load(src_store, None, &LanceCache::no_cache())
        .in_legacy_row_id_domain()
        .await?;
    assert_eq!(index.format_version(), format_version);
    assert_eq!(index.index_version(), INVERTED_INDEX_VERSION_V2);

    let schema = Arc::new(Schema::new(vec![
        Field::new("doc", DataType::Utf8, true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let docs = Arc::new(StringArray::from(vec![Some("hello again")]));
    let row_ids = Arc::new(UInt64Array::from(vec![101u64]));
    let batch = RecordBatch::try_new(schema.clone(), vec![docs, row_ids])?;
    let stream = RecordBatchStreamAdapter::new(schema, stream::iter(vec![Ok(batch)]));
    let created = index
        .update(Box::pin(stream), dest_store.as_ref(), None)
        .await?;

    assert_eq!(created.index_version, INVERTED_INDEX_VERSION_V2);

    let updated = InvertedIndex::load(dest_store, None, &LanceCache::no_cache())
        .in_legacy_row_id_domain()
        .await?;
    assert_eq!(updated.format_version(), format_version);
    assert_eq!(updated.index_version(), INVERTED_INDEX_VERSION_V2);
    // Consolidating the two tiny partitions must preserve their V2 format.
    assert_eq!(updated.partitions.len(), 1);
    for partition in &updated.partitions {
        assert_eq!(
            partition.inverted_list.posting_tail_codec(),
            posting_tail_codec
        );
    }

    Ok(())
}

#[tokio::test]
async fn test_block_size_256_writes_v3_metadata_and_index_version() -> Result<()> {
    let src_dir = TempObjDir::default();
    let dest_dir = TempObjDir::default();
    let src_store = Arc::new(LanceIndexStore::new(
        ObjectStore::local().into(),
        src_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let dest_store = Arc::new(LanceIndexStore::new(
        ObjectStore::local().into(),
        dest_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let params = InvertedIndexParams::default().block_size(256)?;
    let format_version = params.resolved_format_version();
    assert_eq!(format_version, InvertedListFormatVersion::V3);

    // Loaded below as a legacy V3 segment, so the file carries that domain's
    // identity column.
    let mut partition = InnerBuilder::new_with_format_version_and_block_size(
        0,
        false,
        TokenSetFormat::default(),
        format_version,
        params.posting_block_size(),
    )
    .with_identity_column(lance_core::ROW_ID);
    partition.tokens.get_or_add("hello");
    let mut posting_list = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
        false,
        format_version.posting_tail_codec(),
        params.posting_block_size(),
    );
    posting_list.add(0, PositionRecorder::Count(1));
    partition.posting_lists.push(posting_list);
    partition.docs.append(100, 1);
    partition.write(src_store.as_ref()).await?;

    write_test_metadata(&src_store, vec![0], params).await;

    let index = InvertedIndex::load(src_store, None, &LanceCache::no_cache())
        .in_legacy_row_id_domain()
        .await?;
    assert_eq!(index.format_version(), InvertedListFormatVersion::V3);
    assert_eq!(index.index_version(), INVERTED_INDEX_VERSION_V3);

    let created = index
        .update(empty_doc_stream(), dest_store.as_ref(), None)
        .await?;
    assert_eq!(created.index_version, INVERTED_INDEX_VERSION_V3);

    let updated = InvertedIndex::load(dest_store, None, &LanceCache::no_cache())
        .in_legacy_row_id_domain()
        .await?;
    assert_eq!(updated.format_version(), InvertedListFormatVersion::V3);
    assert_eq!(updated.index_version(), INVERTED_INDEX_VERSION_V3);

    Ok(())
}

#[tokio::test]
async fn test_merge_segments_preserves_arrow_token_set_format() -> Result<()> {
    let src_dir = TempObjDir::default();
    let dest_dir = TempObjDir::default();
    let src_store = Arc::new(LanceIndexStore::new(
        ObjectStore::local().into(),
        src_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let dest_store = Arc::new(LanceIndexStore::new(
        ObjectStore::local().into(),
        dest_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let index = write_single_partition_index(
        src_store,
        InvertedIndexParams::default().format_version(InvertedListFormatVersion::V2),
        TokenSetFormat::Arrow,
        "hello",
        100,
        false,
    )
    .await?;
    assert_eq!(index.index_version(), 0);
    let created = InvertedIndex::merge_segments(
        &[index],
        empty_doc_stream(),
        dest_store.as_ref(),
        &[None],
        crate::progress::noop_progress(),
    )
    .await?;

    assert_eq!(created.index_version, 0);
    assert_eq!(
        created
            .index_details
            .to_msg::<InvertedIndexDetails>()?
            .posting_format_version,
        Some(INVERTED_INDEX_VERSION_V2),
    );
    let merged = InvertedIndex::load(dest_store, None, &LanceCache::no_cache())
        .in_legacy_row_id_domain()
        .await?;
    assert_eq!(merged.index_version(), 0);
    assert_eq!(merged.token_set_format, TokenSetFormat::Arrow);

    let tokens = Arc::new(Tokens::new(vec!["hello".to_string()], DocType::Text));
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(10)));
    let prefilter = Arc::new(NoFilter);
    let metrics = Arc::new(NoOpMetricsCollector);
    let (row_ids, _) = merged
        .bm25_search(tokens, params, Operator::Or, prefilter, metrics, None)
        .await?;
    assert_eq!(row_ids, vec![100]);

    Ok(())
}

enum Maintenance {
    Merge,
    Update,
    Remap {
        source: InvertedListFormatVersion,
        expected: InvertedListFormatVersion,
    },
}

#[rstest::rstest]
#[case::merge_v1(Maintenance::Merge, InvertedListFormatVersion::V1, LEGACY_BLOCK_SIZE)]
#[case::merge_v2(Maintenance::Merge, InvertedListFormatVersion::V2, LEGACY_BLOCK_SIZE)]
#[case::merge_v3_128(Maintenance::Merge, InvertedListFormatVersion::V3, LEGACY_BLOCK_SIZE)]
#[case::merge_v3_256(Maintenance::Merge, InvertedListFormatVersion::V3, 256)]
#[case::update_v1(Maintenance::Update, InvertedListFormatVersion::V1, LEGACY_BLOCK_SIZE)]
#[case::remap_v3_128(
    Maintenance::Remap { source: InvertedListFormatVersion::V3, expected: InvertedListFormatVersion::V3 },
    InvertedListFormatVersion::V3,
    LEGACY_BLOCK_SIZE
)]
#[case::remap_v3_with_v2_postings(
    Maintenance::Remap { source: InvertedListFormatVersion::V2, expected: InvertedListFormatVersion::V3 },
    InvertedListFormatVersion::V3,
    LEGACY_BLOCK_SIZE
)]
#[case::remap_v2_with_v1_postings(
    Maintenance::Remap { source: InvertedListFormatVersion::V1, expected: InvertedListFormatVersion::V1 },
    InvertedListFormatVersion::V2,
    LEGACY_BLOCK_SIZE
)]
#[tokio::test]
async fn test_maintenance_preserves_format_version(
    #[case] operation: Maintenance,
    #[case] format_version: InvertedListFormatVersion,
    #[case] block_size: usize,
) -> Result<()> {
    let src_dir = TempObjDir::default();
    let dest_dir = TempObjDir::default();
    let src_store = Arc::new(LanceIndexStore::new(
        ObjectStore::local().into(),
        src_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let dest_store = Arc::new(LanceIndexStore::new(
        ObjectStore::local().into(),
        dest_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let params = InvertedIndexParams::default()
        .block_size(block_size)?
        .format_version(format_version);

    let (posting_format, expected_posting_format) = match operation {
        Maintenance::Remap { source, expected } => (source, expected),
        _ => (format_version, format_version),
    };
    let mut index = write_single_partition_index(
        src_store.clone(),
        params.clone().format_version(posting_format),
        TokenSetFormat::Fst,
        "hello",
        100,
        false,
    )
    .await?;
    if posting_format != format_version {
        // Older writers could publish a partition whose marker differs from the segment root.
        write_test_metadata(&src_store, vec![0], params).await;
        index = InvertedIndex::load(src_store, None, &LanceCache::no_cache())
            .in_legacy_row_id_domain()
            .await?;
    }
    assert_eq!(index.format_version(), format_version);

    let created = match operation {
        Maintenance::Merge => {
            InvertedIndex::merge_segments(
                &[index],
                empty_doc_stream(),
                dest_store.as_ref(),
                &[None],
                crate::progress::noop_progress(),
            )
            .await?
        }
        Maintenance::Update => {
            index
                .update(empty_doc_stream(), dest_store.as_ref(), None)
                .await?
        }
        Maintenance::Remap { .. } => {
            index
                .remap(
                    &RowAddrRemap::direct([(100, Some(101))].into()),
                    dest_store.as_ref(),
                )
                .await?
        }
    };
    assert_eq!(created.index_version, format_version.index_version());

    let reopened = InvertedIndex::load(dest_store.clone(), None, &LanceCache::no_cache())
        .in_legacy_row_id_domain()
        .await?;
    assert_eq!(reopened.format_version(), format_version);
    assert_eq!(reopened.index_version(), format_version.index_version());

    let details = created.index_details.to_msg::<InvertedIndexDetails>()?;
    assert_eq!(
        details.posting_format_version,
        Some(reopened.format_version().index_version())
    );

    for partition in &reopened.partitions {
        let reader = dest_store
            .open_index_file(&posting_file_path(partition.id()))
            .await?;
        assert_eq!(
            reader.schema().metadata.get(FTS_FORMAT_VERSION_KEY),
            Some(&expected_posting_format.index_version().to_string())
        );
    }
    let (row_ids, _) = reopened
        .bm25_search(
            Arc::new(Tokens::new(vec!["hello".to_owned()], DocType::Text)),
            Arc::new(FtsSearchParams::new().with_limit(Some(10))),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await?;
    assert_eq!(
        row_ids,
        vec![if matches!(operation, Maintenance::Remap { .. }) {
            101
        } else {
            100
        }]
    );
    Ok(())
}

#[rstest::rstest]
#[case::empty_first(true)]
#[case::empty_last(false)]
#[tokio::test]
async fn test_merge_v1_segments_with_empty_segment(#[case] is_empty_first: bool) -> Result<()> {
    let empty_dir = TempObjDir::default();
    let populated_dir = TempObjDir::default();
    let dest_dir = TempObjDir::default();
    let empty_store = Arc::new(LanceIndexStore::new(
        ObjectStore::local().into(),
        empty_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let populated_store = Arc::new(LanceIndexStore::new(
        ObjectStore::local().into(),
        populated_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let dest_store = Arc::new(LanceIndexStore::new(
        ObjectStore::local().into(),
        dest_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let params = InvertedIndexParams::default().format_version(InvertedListFormatVersion::V1);

    write_test_metadata(&empty_store, Vec::new(), params.clone()).await;
    let empty = InvertedIndex::load(empty_store, None, &LanceCache::no_cache())
        .in_legacy_row_id_domain()
        .await?;
    assert_eq!(empty.partition_count(), 0);
    assert_eq!(empty.format_version(), InvertedListFormatVersion::V1);

    let populated = write_single_partition_index(
        populated_store,
        params,
        TokenSetFormat::default(),
        "hello",
        100,
        false,
    )
    .await?;
    let segments = if is_empty_first {
        vec![empty, populated]
    } else {
        vec![populated, empty]
    };

    let created = InvertedIndex::merge_segments(
        &segments,
        empty_doc_stream(),
        dest_store.as_ref(),
        &vec![None; segments.len()],
        crate::progress::noop_progress(),
    )
    .await?;
    assert_eq!(created.index_version, INVERTED_INDEX_VERSION_V1);
    assert_eq!(
        created
            .index_details
            .to_msg::<InvertedIndexDetails>()?
            .posting_format_version,
        Some(INVERTED_INDEX_VERSION_V1),
    );

    let merged = InvertedIndex::load(dest_store, None, &LanceCache::no_cache())
        .in_legacy_row_id_domain()
        .await?;
    assert_eq!(merged.format_version(), InvertedListFormatVersion::V1);
    assert_eq!(merged.index_version(), INVERTED_INDEX_VERSION_V1);

    let tokens = Arc::new(Tokens::new(vec!["hello".to_string()], DocType::Text));
    let params = Arc::new(FtsSearchParams::new().with_limit(Some(10)));
    let prefilter = Arc::new(NoFilter);
    let metrics = Arc::new(NoOpMetricsCollector);
    let (row_ids, _) = merged
        .bm25_search(tokens, params, Operator::Or, prefilter, metrics, None)
        .await?;
    assert_eq!(row_ids, vec![100]);

    Ok(())
}

#[tokio::test]
async fn test_merge_segments_uses_memory_limit_for_old_partitions() -> Result<()> {
    let src_dir_1 = TempObjDir::default();
    let src_dir_2 = TempObjDir::default();
    let dest_dir = TempObjDir::default();
    let src_store_1 = Arc::new(LanceIndexStore::new(
        ObjectStore::local().into(),
        src_dir_1.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let src_store_2 = Arc::new(LanceIndexStore::new(
        ObjectStore::local().into(),
        src_dir_2.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let dest_store = Arc::new(LanceIndexStore::new(
        ObjectStore::local().into(),
        dest_dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let params = InvertedIndexParams::default().memory_limit_mb(0);
    let first = write_single_partition_index(
        src_store_1,
        params.clone(),
        TokenSetFormat::default(),
        "alpha",
        100,
        true,
    )
    .await?;
    let second = write_single_partition_index(
        src_store_2,
        params,
        TokenSetFormat::default(),
        "beta",
        200,
        true,
    )
    .await?;

    let mut builder = InvertedIndexBuilder::new(InvertedIndexParams::default().memory_limit_mb(0))
        .with_token_set_format(TokenSetFormat::default());
    builder
        .update_from_segments(
            empty_doc_stream(),
            dest_store.as_ref(),
            &[first, second],
            &[None, None],
        )
        .await?;

    let merged = InvertedIndex::load(dest_store, None, &LanceCache::no_cache()).await?;
    assert_eq!(merged.partitions.len(), 2);
    let mut partition_ids = merged
        .partitions
        .iter()
        .map(|partition| partition.id())
        .collect::<Vec<_>>();
    partition_ids.sort_unstable();
    assert_eq!(partition_ids, vec![0, 1]);

    Ok(())
}

#[tokio::test]
async fn test_modern_index_without_deleted_col_has_empty_bitmap() {
    // An index created before the deleted_fragments feature was added
    // will have a metadata file with num_rows=0 (no record batch data).
    // The load path should gracefully handle this with an empty bitmap.
    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        ObjectStore::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));

    let mut builder = InnerBuilder::new(0, false, TokenSetFormat::default());
    builder.tokens.get_or_add("test");
    builder.posting_lists.push(PostingListBuilder::new(false));
    builder.posting_lists[0].add(0, PositionRecorder::Count(1));
    builder.docs.append(100, 1);
    builder.write(store.as_ref()).await.unwrap();

    // Write a metadata file WITHOUT the deleted_fragments column
    // (simulates an older index version)
    let metadata = std::collections::HashMap::from_iter(vec![
        (
            "partitions".to_owned(),
            serde_json::to_string(&vec![0u64]).unwrap(),
        ),
        (
            "params".to_owned(),
            serde_json::to_string(&InvertedIndexParams::default()).unwrap(),
        ),
        (
            TOKEN_SET_FORMAT_KEY.to_owned(),
            TokenSetFormat::default().to_string(),
        ),
    ]);
    let mut writer = store
        .new_index_file(METADATA_FILE, Arc::new(arrow_schema::Schema::empty()))
        .await
        .unwrap();
    writer.finish_with_metadata(metadata).await.unwrap();

    let index = InvertedIndex::load(store, None, &LanceCache::no_cache())
        .await
        .unwrap();
    assert!(
        index.deleted_fragments().is_empty(),
        "index without deleted_fragments column should have empty bitmap"
    );
}

#[tokio::test]
async fn fts_total_hits_resident_evidence_and_overlapping_partitions() -> Result<()> {
    let dir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        ObjectStore::local().into(),
        dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let (index, _cache) = build_multi_partition_index(&store, 1).await;
    let terms = BTreeSet::from(["tok_0_0".to_owned(), "tok_0_1".to_owned()]);
    let part = &index.partitions[0];
    assert!(!index.certifies_term_rows(&terms, 4, |_, _| Some(1)));

    // Warming by itself does not certify injectivity. Hold the address
    // buffer during the test to make cache residency deterministic.
    part.inverted_list.ensure_metadata_loaded().await?;
    let addresses = part.docs.modern().unwrap().address_projection().await?;
    addresses.try_ordered_row_addresses().unwrap();
    assert!(index.certifies_term_rows(&terms, 4, |_, _| Some(1)));
    assert!(!index.certifies_term_rows(&terms, 5, |_, _| Some(1)));
    assert!(!index.certifies_term_rows(&terms, 1, |_, _| None));

    // Both tokens describe the same five DocIds. A reused partition repeated
    // in one segment cannot supply a second set of five visible rows.
    assert_eq!(
        index
            .try_count_term_rows(&terms, &RowAddrMask::default(), 6)
            .await?,
        Some(5)
    );
    let mut overlapping = index.as_ref().clone();
    overlapping.partitions.push(part.clone());
    assert_eq!(
        overlapping
            .try_count_term_rows(&terms, &RowAddrMask::default(), 6)
            .await?,
        None
    );
    assert_eq!(
        overlapping
            .try_count_term_rows(&terms, &RowAddrMask::default(), 4)
            .await?,
        Some(4)
    );
    Ok(())
}

/// A segment's document identity column is derived from the `index_version` it
/// is trained at, never chosen beside it, so the public training entry points
/// cannot produce a row-address-domain segment that names its column `_rowid`
/// (the shape of the batch-remap bug, and a layout the format does not allow).
#[rstest::rstest]
#[case::row_address_domain(false)]
#[case::legacy(true)]
#[tokio::test]
async fn train_names_the_identity_column_for_its_version(#[case] legacy: bool) -> Result<()> {
    let dir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        ObjectStore::local().into(),
        dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let params = InvertedIndexParams::default();
    let (expected_version, expected_column) = if legacy {
        (
            InvertedIndexPlugin::legacy_index_version(&params),
            lance_core::ROW_ID,
        )
    } else {
        (INVERTED_ROW_ADDR_DOMAIN_VERSION, ROW_ADDR)
    };
    let at_version = legacy.then_some(expected_version);
    let created = match at_version {
        None => {
            InvertedIndexPlugin::train_inverted_index(
                identity_training_stream(),
                store.as_ref(),
                params,
                None,
                Arc::new(NoopIndexBuildProgress),
            )
            .await?
        }
        Some(version) => {
            InvertedIndexPlugin::train_inverted_index_at_version(
                identity_training_stream(),
                store.as_ref(),
                params,
                None,
                Arc::new(NoopIndexBuildProgress),
                version,
            )
            .await?
        }
    };
    assert_eq!(created.index_version, expected_version);

    let cache = LanceCache::no_cache();
    let load = InvertedIndex::load(store.clone(), None, &cache);
    let index = if expected_column == ROW_ADDR {
        load.await?
    } else {
        load.in_legacy_row_id_domain().await?
    };
    assert_eq!(index.index_version(), expected_version);
    // Read the column off the file rather than the loaded index, whose own
    // name is derived from the declared version and so would agree either way.
    for partition in &index.partitions {
        let reader = store
            .open_index_file(&crate::scalar::inverted::builder::doc_file_path(
                partition.id(),
            ))
            .await?;
        assert_eq!(
            crate::scalar::inverted::documents::docs_identity_column_of(reader.as_ref())?,
            expected_column,
            "a segment at version {expected_version} must store identities under \
             {expected_column}"
        );
    }
    Ok(())
}

/// Training refuses a version this build does not write, rather than labelling
/// a segment something its contents do not match.
#[tokio::test]
async fn train_rejects_a_version_it_does_not_write() {
    let dir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        ObjectStore::local().into(),
        dir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let result = InvertedIndexPlugin::train_inverted_index_at_version(
        identity_training_stream(),
        store.as_ref(),
        InvertedIndexParams::default(),
        None,
        Arc::new(NoopIndexBuildProgress),
        INVERTED_ROW_ADDR_DOMAIN_VERSION + 1,
    )
    .await;
    let Err(error) = result else {
        panic!("a version this build does not write must be refused");
    };
    assert!(
        error.to_string().contains("cannot train an FTS segment"),
        "unexpected error: {error}"
    );
}

fn identity_training_stream() -> SendableRecordBatchStream {
    let schema = Arc::new(Schema::new(vec![
        Field::new("doc", DataType::Utf8, true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec![Some("hello world"), Some("hello")])),
            Arc::new(UInt64Array::from(vec![
                u64::from(lance_core::utils::address::RowAddress::new_from_parts(1, 0)),
                u64::from(lance_core::utils::address::RowAddress::new_from_parts(1, 1)),
            ])),
        ],
    )
    .unwrap();
    Box::pin(RecordBatchStreamAdapter::new(
        schema,
        stream::iter(vec![Ok(batch)]),
    ))
}

#[derive(Debug)]
struct LegacyTestRemapper {
    mapping: HashMap<u64, Option<u64>>,
}

impl RowIdRemapper for LegacyTestRemapper {
    fn remap_row_id(&self, row_id: u64) -> Option<u64> {
        self.mapping.get(&row_id).copied().unwrap_or(Some(row_id))
    }

    fn remap_row_addrs_tree_map(&self, _: &RowAddrTreeMap) -> RowAddrTreeMap {
        unreachable!("not used by legacy FTS remap tests")
    }

    fn remap_row_ids_roaring_tree_map(&self, _: &RoaringTreemap) -> RoaringTreemap {
        unreachable!("not used by legacy FTS remap tests")
    }

    fn remap_row_ids_record_batch(&self, _: RecordBatch, _: usize) -> Result<RecordBatch> {
        unreachable!("not used by legacy FTS remap tests")
    }
}

#[test]
fn test_legacy_docset_keeps_deleted_rows_as_tombstones_with_aligned_lengths() {
    let row_ids = UInt64Array::from(vec![10_u64, 20, 30]);
    let num_tokens = UInt32Array::from(vec![4_u32, 7, 11]);
    let remapper: Arc<dyn RowIdRemapper> = Arc::new(LegacyTestRemapper {
        mapping: HashMap::from([(10, None), (20, Some(100)), (30, Some(50))]),
    });

    let docs = DocSet::from_columns(&row_ids, &num_tokens, true, Some(remapper)).unwrap();
    assert_eq!(docs.len(), 3);
    assert_eq!(docs.total_tokens_num(), 22);
    assert_eq!(docs.row_ids(), &[50, 100, RowAddress::TOMBSTONE_ROW]);
    assert_eq!(docs.num_tokens_by_row_id(50), 11);
    assert_eq!(docs.num_tokens_by_row_id(100), 7);
}

#[test]
fn test_remap_plain_posting_list_reorders_frequencies_and_positions_and_drops_deleted() {
    let mut pos_builder = ListBuilder::new(Int32Builder::new());
    pos_builder.values().append_slice(&[0]);
    pos_builder.append(true);
    pos_builder.values().append_slice(&[1, 4]);
    pos_builder.append(true);
    pos_builder.values().append_slice(&[2, 5, 9]);
    pos_builder.append(true);
    let positions = pos_builder.finish();

    let plain = PlainPostingList::new(
        ScalarBuffer::from(vec![10_u64, 20, 30]),
        ScalarBuffer::from(vec![1.0_f32, 2.0, 3.0]),
        Some(2.5),
        Some(positions),
    );

    // Row 10 deleted, row 30 moved before row 20.
    let remapped = remap_plain_posting_list(&plain, &[(20, 100), (30, 50)]).unwrap();
    assert_eq!(remapped.row_ids.as_ref(), &[50_u64, 100]);
    assert_eq!(remapped.frequencies.as_ref(), &[3.0_f32, 2.0]);
    assert_eq!(remapped.max_score, Some(2.5));
    let remapped_positions: Vec<Vec<u32>> = remapped
        .iter()
        .map(|(_, _, pos)| pos.unwrap().collect())
        .collect();
    assert_eq!(remapped_positions, vec![vec![2, 5, 9], vec![1, 4]]);

    // All rows deleted yields an empty posting list and empty positions array.
    let emptied = remap_plain_posting_list(&plain, &[]).unwrap();
    assert!(emptied.is_empty());
    assert!(emptied.frequencies.is_empty());
    assert_eq!(emptied.positions.as_ref().unwrap().len(), 0);
}

#[tokio::test]
async fn test_legacy_fts_cache_stays_untranslated_across_remaps() {
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../test_data/0.27.0/legacy_fts_index/_indices/14e07e1c-324a-4bae-bc3a-753ed66d41fc",
    );
    let store = Arc::new(LanceIndexStore::new(
        ObjectStore::local().into(),
        object_store::path::Path::from_filesystem_path(&fixture).unwrap(),
        Arc::new(LanceCache::no_cache()),
    ));
    let cache = LanceCache::with_capacity(16 * 1024 * 1024);

    // Load 1: untranslated, warming the shared posting cache.
    let unremapped = InvertedIndex::load(store.clone(), None, &cache)
        .await
        .unwrap();
    assert!(unremapped.is_legacy());
    let token_id = unremapped.partitions[0]
        .tokens
        .get("puppy")
        .expect("fixture must contain token 'puppy'");
    let before = unremapped.partitions[0]
        .inverted_list
        .posting_list(token_id, false, &NoOpMetricsCollector)
        .await
        .unwrap();
    let PostingList::Plain(before_plain) = &before else {
        panic!("expected legacy plain posting list");
    };
    let original_ids: Vec<u64> = before_plain.row_ids.iter().copied().collect();
    assert_eq!(original_ids.len(), 3);

    // Load 2: translated over the same cache (delete doc 0, reorder doc 2 before doc 1).
    let remapper: Arc<dyn RowIdRemapper> = Arc::new(LegacyTestRemapper {
        mapping: HashMap::from([
            (original_ids[0], None),
            (original_ids[1], Some(500)),
            (original_ids[2], Some(300)),
        ]),
    });
    let remapped = InvertedIndex::load(store.clone(), Some(remapper), &cache)
        .await
        .unwrap();
    let translated = remapped.partitions[0]
        .inverted_list
        .posting_list(token_id, false, &NoOpMetricsCollector)
        .await
        .unwrap();
    let PostingList::Plain(translated_plain) = &translated else {
        panic!("expected legacy plain posting list");
    };
    assert_eq!(translated_plain.row_ids.as_ref(), &[300_u64, 500]);

    // Load 3: untranslated again over the same cache must still see original IDs.
    let unremapped_again = InvertedIndex::load(store, None, &cache).await.unwrap();
    let after = unremapped_again.partitions[0]
        .inverted_list
        .posting_list(token_id, false, &NoOpMetricsCollector)
        .await
        .unwrap();
    let PostingList::Plain(after_plain) = &after else {
        panic!("expected legacy plain posting list");
    };
    assert_eq!(after_plain.row_ids.as_ref(), original_ids.as_slice());
}
