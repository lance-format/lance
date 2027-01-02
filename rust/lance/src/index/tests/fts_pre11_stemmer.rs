// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::{RecordBatch, RecordBatchIterator, StringArray, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use lance_core::ROW_ADDR;
use lance_core::utils::row_addr_remap::RowAddrRemap;
use lance_core::utils::tempfile::TempStrDir;
use lance_index::IndexType;
use lance_index::mem_wal::CompactedSsTable;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::optimize::OptimizeOptions;
use lance_index::pbold::InvertedIndexDetails;
use lance_index::scalar::inverted::builder::InvertedIndexBuilder;
use lance_index::scalar::inverted::query::{FtsQuery, MultiMatchQuery};
use lance_index::scalar::inverted::{
    FtsSearchMemory, INVERTED_ROW_ADDR_DOMAIN_VERSION, InvertedListFormatVersion, METADATA_FILE,
    TOKEN_SET_FORMAT_KEY, TOKENS_FILE, TokenSetFormat,
};
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::scalar::registry::VALUE_COLUMN_NAME;
use lance_index::scalar::{
    FullTextSearchQuery, IndexStore, InvertedIndexParams, RowAddrTranslator,
};
use lance_table::format::IndexMetadata;
use prost::Message;
use uuid::Uuid;

use crate::Dataset;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::index::{IndexReadSchedulers, LanceIndexStoreExt};
use crate::dataset::mem_wal::DatasetMemWalExt;
use crate::dataset::mem_wal::index::FtsMemIndexPlugin;
use crate::dataset::optimize::remapping::RemapResult;
use crate::dataset::transaction::{Operation, Transaction};
use crate::dataset::{WriteMode, WriteParams};
use crate::index::DatasetIndexExt;
use crate::index::frag_reuse::OpenPurpose;
use crate::index::optimize::{IndexSegmentResult, commit_optimize_indices, plan_optimize_indices};
use crate::index::remap::remap_index;
use crate::index::scalar::inverted::{
    index_has_legacy_pre_frostem_stemmed_segments, inferred_legacy_posting_format_version,
    is_legacy_pre_frostem_stemmed_segment, legacy_pre_frostem_query_warned_for_test,
    maybe_preserve_legacy_posting_format_provenance,
    raw_inverted_details_missing_posting_format_version, read_partitioned_token_set_format,
};
use crate::index::scalar::{
    AdmittedFtsSnapshot, open_inverted_index_partitions, open_scalar_index,
    open_scalar_index_with_plan,
};
use crate::index::segment::test_minor_version;
use crate::io::exec::fts::segments::open_fts_segment_without_coverage_shared;

fn text_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, false),
    ]))
}

fn text_batch(ids: &[i32], texts: &[&str]) -> RecordBatch {
    RecordBatch::try_new(
        text_schema(),
        vec![
            Arc::new(arrow_array::Int32Array::from(ids.to_vec())),
            Arc::new(StringArray::from(texts.to_vec())),
        ],
    )
    .unwrap()
}

async fn write_text_dataset(
    uri: &str,
    ids: &[i32],
    texts: &[&str],
    enable_stable_row_ids: bool,
) -> Dataset {
    let schema = text_schema();
    let reader = RecordBatchIterator::new(vec![Ok(text_batch(ids, texts))], schema);
    Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            enable_stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

async fn append_text_rows(dataset: &mut Dataset, ids: &[i32], texts: &[&str]) {
    let schema = text_schema();
    let reader = RecordBatchIterator::new(vec![Ok(text_batch(ids, texts))], schema);
    let uri = dataset.uri().to_string();
    *dataset = Dataset::write(
        reader,
        &uri,
        Some(WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
}

/// Strip `posting_format_version` from all segments of `index_name` in the
/// manifest so they represent untouched pre-Lance-11 (`rust-stemmers`) segments.
async fn strip_posting_format_version(
    dataset: &mut Dataset,
    index_name: &str,
    override_index_version: Option<i32>,
) -> Vec<IndexMetadata> {
    let originals: Vec<IndexMetadata> = dataset
        .load_indices()
        .await
        .unwrap()
        .iter()
        .filter(|idx| idx.name == index_name)
        .cloned()
        .collect();
    assert!(!originals.is_empty(), "index '{index_name}' not found");
    let mut mutated = Vec::with_capacity(originals.len());
    for orig in &originals {
        let mut next = orig.clone();
        if let Some(version) = override_index_version {
            next.index_version = version;
        }
        let raw_any = next.index_details.as_ref().expect("index details present");
        let mut details = InvertedIndexDetails::decode(raw_any.value.as_slice()).unwrap();
        details.posting_format_version = None;
        next.index_details = Some(Arc::new(prost_types::Any::from_msg(&details).unwrap()));
        mutated.push(next);
    }
    let tx = Transaction::new(
        dataset.manifest.version,
        Operation::CreateIndex {
            new_indices: mutated.clone(),
            removed_indices: originals,
        },
        None,
    );
    dataset
        .apply_commit(tx, &Default::default(), &Default::default())
        .await
        .unwrap();
    mutated
}

fn decode_raw_inverted_details(meta: &IndexMetadata) -> InvertedIndexDetails {
    let any = meta
        .index_details
        .as_ref()
        .expect("index_details should exist");
    InvertedIndexDetails::decode(any.value.as_slice()).unwrap()
}

async fn count_fts_hits(dataset: &Dataset, term: &str, fast_search: bool) -> usize {
    let mut scanner = dataset.scan();
    if fast_search {
        scanner.fast_search();
    }
    scanner
        .full_text_search(FullTextSearchQuery::new(term.to_string()))
        .unwrap();
    scanner.try_into_batch().await.unwrap().num_rows()
}

#[tokio::test]
async fn test_legacy_pre_frostem_classifier_and_query_warning_paths() {
    let dir = TempStrDir::default();
    let mut dataset = write_text_dataset(
        dir.as_str(),
        &[1, 2, 3, 4],
        &["university", "international", "organic", "school"],
        false,
    )
    .await;

    // 1. Modern stemmed index -> never classified as legacy, never warns.
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("modern_idx".to_string()),
            &InvertedIndexParams::default().stem(true),
            true,
        )
        .await
        .unwrap();
    let modern = dataset
        .load_indices()
        .await
        .unwrap()
        .iter()
        .find(|i| i.name == "modern_idx")
        .unwrap()
        .clone();
    assert!(
        !is_legacy_pre_frostem_stemmed_segment(&dataset, "text", &modern)
            .await
            .unwrap()
    );
    let _ = open_scalar_index(&dataset, "text", &modern, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(!legacy_pre_frostem_query_warned_for_test(&modern.uuid));

    // 2. Pre-11 unstemmed indexes (`simple`, `code`, `ngram`) -> never legacy.
    for (idx_name, params) in [
        (
            "legacy_unstemmed_simple",
            InvertedIndexParams::default().stem(false),
        ),
        (
            "legacy_unstemmed_code",
            InvertedIndexParams::default()
                .base_tokenizer("code".to_string())
                .stem(false),
        ),
        (
            "legacy_unstemmed_ngram",
            InvertedIndexParams::default()
                .base_tokenizer("ngram".to_string())
                .stem(false),
        ),
    ] {
        dataset
            .create_index(
                &["text"],
                IndexType::Inverted,
                Some(idx_name.to_string()),
                &params,
                true,
            )
            .await
            .unwrap();
        let segs = strip_posting_format_version(&mut dataset, idx_name, Some(2)).await;
        assert!(
            !is_legacy_pre_frostem_stemmed_segment(&dataset, "text", &segs[0])
                .await
                .unwrap(),
            "{idx_name} has stem=false and must not be classified as legacy stemmed"
        );
        let _ = open_scalar_index(&dataset, "text", &segs[0], &NoOpMetricsCollector)
            .await
            .unwrap();
        assert!(!legacy_pre_frostem_query_warned_for_test(&segs[0].uuid));
    }

    // 3. Pre-11 stemmed indexes across ALL tokenizers (including `code` & `ngram`)
    // MUST be classified as legacy stemmed (no tokenizer exclusions).
    for (idx_name, base_tok) in [
        ("legacy_stemmed_simple", "simple"),
        ("legacy_stemmed_code", "code"),
        ("legacy_stemmed_ngram", "ngram"),
    ] {
        dataset
            .create_index(
                &["text"],
                IndexType::Inverted,
                Some(idx_name.to_string()),
                &InvertedIndexParams::default()
                    .base_tokenizer(base_tok.to_string())
                    .stem(true),
                true,
            )
            .await
            .unwrap();
        let segs = strip_posting_format_version(&mut dataset, idx_name, Some(2)).await;
        assert!(
            is_legacy_pre_frostem_stemmed_segment(&dataset, "text", &segs[0])
                .await
                .unwrap(),
            "{idx_name} has stem=true and missing posting_format_version"
        );
    }

    // 4. Separate MemWAL writer resolution & OpenPurpose::Maintenance from query dedup,
    // then verify every shared query opener triggers the query warning on its own UUID.
    async fn make_fresh_legacy_segment(base_uri: &str, name: &str) -> (Dataset, IndexMetadata) {
        let mut ds = write_text_dataset(
            base_uri,
            &[1, 2, 3, 4],
            &["university", "international", "organic", "school"],
            false,
        )
        .await;
        ds.create_index(
            &["text"],
            IndexType::Inverted,
            Some(name.to_string()),
            &InvertedIndexParams::default().stem(true),
            true,
        )
        .await
        .unwrap();
        let seg = strip_posting_format_version(&mut ds, name, Some(2))
            .await
            .pop()
            .unwrap();
        (ds, seg)
    }

    // 4a. MemWAL resolve_from_metadata and OpenPurpose::Maintenance must NOT consume query dedup.
    let d1 = TempStrDir::default();
    let (ds1, seg1) = make_fresh_legacy_segment(d1.as_str(), "memwal_idx").await;
    FtsMemIndexPlugin::resolve_from_metadata("memwal_idx", ds1.schema(), &seg1).unwrap();
    assert!(
        !legacy_pre_frostem_query_warned_for_test(&seg1.uuid),
        "MemWAL writer resolution must not consume the query warning dedup slot"
    );
    let _ = open_scalar_index_with_plan(
        &ds1,
        "text",
        &seg1,
        None,
        OpenPurpose::Maintenance,
        &NoOpMetricsCollector,
    )
    .await
    .unwrap();
    assert!(
        !legacy_pre_frostem_query_warned_for_test(&seg1.uuid),
        "OpenPurpose::Maintenance must not consume the query warning dedup slot"
    );
    // Subsequent query open MUST warn.
    let _ = open_scalar_index(&ds1, "text", &seg1, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(legacy_pre_frostem_query_warned_for_test(&seg1.uuid));

    // 4b. open_inverted_index_partitions with partition_ids = Some(...)
    let d2 = TempStrDir::default();
    let (ds2, seg2) = make_fresh_legacy_segment(d2.as_str(), "part_idx").await;
    let _ =
        open_inverted_index_partitions(&ds2, "text", &seg2.uuid, Some(&[0]), &NoOpMetricsCollector)
            .await
            .unwrap();
    assert!(legacy_pre_frostem_query_warned_for_test(&seg2.uuid));

    // 4c. Global statistics opener: open_fts_segment_without_coverage_shared
    let d3 = TempStrDir::default();
    let (ds3, seg3) = make_fresh_legacy_segment(d3.as_str(), "stats_idx").await;
    let stored3 = ds3.load_indices().await.unwrap();
    let schedulers = IndexReadSchedulers::default();
    let _ = open_fts_segment_without_coverage_shared(
        &ds3,
        "text",
        &seg3,
        stored3.as_ref(),
        &schedulers,
    )
    .await
    .unwrap();
    assert!(legacy_pre_frostem_query_warned_for_test(&seg3.uuid));

    // 4d. Singular open_fts_segment path via MultiMatchQuery (combined_fields.rs)
    let d4 = TempStrDir::default();
    let (ds4, seg4) = make_fresh_legacy_segment(d4.as_str(), "combined_idx").await;
    let multi = MultiMatchQuery::try_new("school".to_string(), vec!["text".to_string()]).unwrap();
    let hits = ds4
        .scan()
        .full_text_search(FullTextSearchQuery::new_query(FtsQuery::MultiMatch(multi)))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(hits.num_rows(), 1);
    assert!(legacy_pre_frostem_query_warned_for_test(&seg4.uuid));

    // 4e. AdmittedFtsSnapshot::open_index (Mandatory Gate-2 Item #1)
    let d5 = TempStrDir::default();
    let (ds5, seg5) = make_fresh_legacy_segment(d5.as_str(), "admitted_idx").await;
    let pinned_version = ds5.version().version;
    let pinned_etag = ds5.manifest_location().e_tag.clone().unwrap_or_default();
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(12 << 20));
    let memory = FtsSearchMemory::for_pool(&pool).unwrap();
    let cold = DatasetBuilder::from_uri(d5.as_str())
        .with_session(ds5.session())
        .with_version(pinned_version)
        .load_admitted_fts_snapshot(&pinned_etag, memory.clone())
        .await
        .unwrap();
    let snapshot = AdmittedFtsSnapshot::open(cold.dataset(), memory)
        .await
        .unwrap();
    let coverage = seg5.fragment_bitmap.as_ref().unwrap();
    let _ = snapshot
        .open_index("text", seg5.uuid, coverage)
        .await
        .unwrap();
    assert!(
        legacy_pre_frostem_query_warned_for_test(&seg5.uuid),
        "AdmittedFtsSnapshot::open_index must emit the query warning for legacy stemmed segments"
    );
}

#[tokio::test]
async fn test_ordinary_optimize_rebuilds_legacy_fts_covered_appended_fast_search_and_split() {
    // Case A: Already-100%-covered table (0 new rows) -> must bypass *covered shortcut & rebuild.
    let dir_a = TempStrDir::default();
    let mut ds_a = write_text_dataset(
        dir_a.as_str(),
        &[1, 2, 3, 4],
        &["university", "international", "organic", "school"],
        false,
    )
    .await;
    ds_a.create_index(
        &["text"],
        IndexType::Inverted,
        Some("text_idx".to_string()),
        &InvertedIndexParams::default().stem(true),
        true,
    )
    .await
    .unwrap();
    let legacy_a = strip_posting_format_version(&mut ds_a, "text_idx", Some(2))
        .await
        .pop()
        .unwrap();

    ds_a.optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    let after_a = ds_a.load_indices().await.unwrap();
    assert_eq!(after_a.len(), 1);
    assert_ne!(after_a[0].uuid, legacy_a.uuid);
    assert!(
        decode_raw_inverted_details(&after_a[0])
            .posting_format_version
            .is_some()
    );
    assert_eq!(
        after_a[0].fragment_bitmap.as_ref(),
        Some(ds_a.fragment_bitmap().as_ref())
    );

    // Second optimize_indices() must be an O(1) no-op.
    let version_after_rebuild = ds_a.manifest.version;
    ds_a.optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    assert_eq!(ds_a.manifest.version, version_after_rebuild);
    assert_eq!(ds_a.load_indices().await.unwrap()[0].uuid, after_a[0].uuid);

    // Case B: Appended 'school' row + fast_search=true recall check.
    let dir_b = TempStrDir::default();
    let mut ds_b = write_text_dataset(
        dir_b.as_str(),
        &[1, 2, 3, 4],
        &["university", "international", "organic", "school"],
        false,
    )
    .await;
    ds_b.create_index(
        &["text"],
        IndexType::Inverted,
        Some("text_idx".to_string()),
        &InvertedIndexParams::default().stem(true),
        true,
    )
    .await
    .unwrap();
    let legacy_b = strip_posting_format_version(&mut ds_b, "text_idx", Some(2))
        .await
        .pop()
        .unwrap();
    append_text_rows(&mut ds_b, &[5], &["school"]).await;
    assert_eq!(ds_b.fragments().len(), 2);

    ds_b.optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    let after_b = ds_b.load_indices().await.unwrap();
    assert_eq!(after_b.len(), 1);
    assert_ne!(after_b[0].uuid, legacy_b.uuid);
    assert!(
        decode_raw_inverted_details(&after_b[0])
            .posting_format_version
            .is_some()
    );
    assert_eq!(
        after_b[0].fragment_bitmap.as_ref(),
        Some(ds_b.fragment_bitmap().as_ref())
    );
    for fast in [false, true] {
        assert_eq!(count_fts_hits(&ds_b, "university", fast).await, 1);
        assert_eq!(count_fts_hits(&ds_b, "international", fast).await, 1);
        assert_eq!(count_fts_hits(&ds_b, "organic", fast).await, 1);
        assert_eq!(count_fts_hits(&ds_b, "school", fast).await, 2);
    }

    // Case C: Bounded/split ordinary optimize (`max_rows_per_task`, `max_rows_per_segment`)
    // forces an unsplit atomic full rebuild and never mixes epochs.
    let dir_c = TempStrDir::default();
    let mut ds_c = write_text_dataset(
        dir_c.as_str(),
        &[1, 2, 3],
        &["university", "international", "organic"],
        false,
    )
    .await;
    ds_c.create_index(
        &["text"],
        IndexType::Inverted,
        Some("text_idx".to_string()),
        &InvertedIndexParams::default().stem(true),
        true,
    )
    .await
    .unwrap();
    let legacy_c = strip_posting_format_version(&mut ds_c, "text_idx", Some(2))
        .await
        .pop()
        .unwrap();
    append_text_rows(&mut ds_c, &[4, 5, 6], &["school", "added", "university"]).await;

    let mut split_opts = OptimizeOptions::default();
    split_opts.max_rows_per_task = Some(2);
    split_opts.max_rows_per_segment = Some(2);
    let plan = plan_optimize_indices(&ds_c, &split_opts).await.unwrap();
    assert_eq!(plan.tasks.len(), 1, "legacy stemmed FTS must stay unsplit");
    ds_c.optimize_indices(&split_opts).await.unwrap();
    let after_c = ds_c.load_indices().await.unwrap();
    assert_eq!(after_c.len(), 1);
    assert_ne!(after_c[0].uuid, legacy_c.uuid);
    assert!(
        decode_raw_inverted_details(&after_c[0])
            .posting_format_version
            .is_some()
    );
    assert_eq!(count_fts_hits(&ds_c, "university", true).await, 2);

    // Case D: Unstemmed pre-11 control must NOT trigger unsolicited full rebuild.
    let dir_d = TempStrDir::default();
    let mut ds_d =
        write_text_dataset(dir_d.as_str(), &[1, 2], &["university", "school"], false).await;
    ds_d.create_index(
        &["text"],
        IndexType::Inverted,
        Some("unstemmed_idx".to_string()),
        &InvertedIndexParams::default().stem(false),
        true,
    )
    .await
    .unwrap();
    let legacy_d = strip_posting_format_version(&mut ds_d, "unstemmed_idx", Some(2))
        .await
        .pop()
        .unwrap();
    let version_d = ds_d.manifest.version;
    ds_d.optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    assert_eq!(ds_d.manifest.version, version_d);
    assert_eq!(ds_d.load_indices().await.unwrap()[0].uuid, legacy_d.uuid);
}

async fn create_legacy_v2_stemmed_fts_on_srid_dataset(
    dataset: &mut Dataset,
    index_name: &str,
    texts: &[&str],
) -> IndexMetadata {
    let field_id = dataset.schema().field_id("text").unwrap();
    let uuid = Uuid::new_v4();
    let store = LanceIndexStore::from_dataset_for_new(dataset, &uuid).unwrap();
    let params = InvertedIndexParams::default().stem(true);
    let train_schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COLUMN_NAME, DataType::Utf8, false),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let row_ids: Vec<u64> = (0..texts.len() as u64).collect();
    let train_batch = RecordBatch::try_new(
        train_schema.clone(),
        vec![
            Arc::new(StringArray::from(texts.to_vec())),
            Arc::new(UInt64Array::from(row_ids)),
        ],
    )
    .unwrap();
    let stream = Box::pin(RecordBatchStreamAdapter::new(
        train_schema,
        futures::stream::iter(vec![Ok(train_batch)]),
    ));
    let mut builder = InvertedIndexBuilder::new(params.clone()).at_index_version(2);
    let files = builder.update(stream, &store, None).await.unwrap();
    let mut raw_details = InvertedIndexDetails::try_from(&params).unwrap();
    raw_details.posting_format_version = None;
    let meta = IndexMetadata {
        uuid,
        name: index_name.to_string(),
        fields: vec![field_id],
        covering_fields: vec![],
        dataset_version: dataset.manifest.version,
        fragment_bitmap: Some(dataset.fragment_bitmap().as_ref().clone()),
        index_details: Some(Arc::new(prost_types::Any::from_msg(&raw_details).unwrap())),
        index_version: 2,
        created_at: Some(chrono::Utc::now()),
        base_id: None,
        files: Some(store.enrich_table_index_files(files)),
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };
    let tx = Transaction::new(
        dataset.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![meta.clone()],
            removed_indices: vec![],
        },
        None,
    );
    dataset
        .apply_commit(tx, &Default::default(), &Default::default())
        .await
        .unwrap();
    meta
}

#[tokio::test]
async fn test_ordinary_optimize_rebuilds_legacy_fts_with_overlay_update() {
    use crate::dataset::UpdateBuilder;

    let dir = TempStrDir::default();
    let mut ds = write_text_dataset(
        dir.as_str(),
        &[1, 2, 3],
        &["university", "international", "school"],
        true,
    )
    .await;
    // Authentic pre-Lance-11 row-id-domain (`v2`, `_rowid`) segment on a stable-row-id dataset.
    let legacy = create_legacy_v2_stemmed_fts_on_srid_dataset(
        &mut ds,
        "text_idx",
        &["university", "international", "school"],
    )
    .await;

    // Mutate an existing row so the table carries updated/overlaid content.
    let updated = UpdateBuilder::new(Arc::new(ds))
        .update_where("id = 3")
        .unwrap()
        .set("text", "'organic'")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let mut ds = updated.new_dataset.as_ref().clone();

    ds.optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    let after = ds.load_indices().await.unwrap();
    assert_eq!(after.len(), 1);
    assert_ne!(after[0].uuid, legacy.uuid);
    assert!(
        decode_raw_inverted_details(&after[0])
            .posting_format_version
            .is_some()
    );
    assert_eq!(count_fts_hits(&ds, "organic", true).await, 1);
    assert_eq!(count_fts_hits(&ds, "school", true).await, 0);
}

#[tokio::test]
async fn test_upgrade_and_vector_consolidation_preserve_contracts() {
    // 1. Vector consolidation (`max_rows_to_consolidate` and `consolidate_selected`)
    // on BOTH covered and uncovered legacy FTS indexes (Mandatory Gate-2 Item #2).
    let dir_cons = TempStrDir::default();
    let mut ds_cons = write_text_dataset(
        dir_cons.as_str(),
        &[1, 2, 3],
        &["university", "international", "school"],
        false,
    )
    .await;
    ds_cons
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_idx".to_string()),
            &InvertedIndexParams::default().stem(true),
            true,
        )
        .await
        .unwrap();
    let legacy_cons = strip_posting_format_version(&mut ds_cons, "text_idx", Some(2))
        .await
        .pop()
        .unwrap();
    let version_covered = ds_cons.manifest.version;

    // 1a. Covered case: unnamed max_rows_to_consolidate skips FTS cleanly.
    let mut consolidate_opts = OptimizeOptions::default();
    consolidate_opts.max_rows_to_consolidate = Some(1000);
    ds_cons.optimize_indices(&consolidate_opts).await.unwrap();
    assert_eq!(ds_cons.manifest.version, version_covered);
    assert_eq!(
        ds_cons.load_indices().await.unwrap()[0].uuid,
        legacy_cons.uuid
    );

    // 1b. Covered case: named consolidate_selected preserves existing covered-index shortcut
    // (returns empty plan / leaves legacy FTS untouched).
    let covered_plan = plan_optimize_indices(
        &ds_cons,
        &OptimizeOptions::consolidate_selected("text_idx", vec![legacy_cons.uuid]),
    )
    .await
    .unwrap();
    assert!(covered_plan.tasks.is_empty());
    assert_eq!(
        ds_cons.load_indices().await.unwrap()[0].uuid,
        legacy_cons.uuid
    );

    // 1c. Uncovered case (append a fragment so *covered is false):
    // unnamed consolidation still skips FTS; named consolidate_selected returns NotSupported.
    append_text_rows(&mut ds_cons, &[4], &["organic"]).await;
    let version_uncovered = ds_cons.manifest.version;
    ds_cons.optimize_indices(&consolidate_opts).await.unwrap();
    assert_eq!(ds_cons.manifest.version, version_uncovered);
    assert_eq!(
        ds_cons.load_indices().await.unwrap()[0].uuid,
        legacy_cons.uuid
    );

    let err = ds_cons
        .optimize_indices(&OptimizeOptions::consolidate_selected(
            "text_idx",
            vec![legacy_cons.uuid],
        ))
        .await
        .unwrap_err();
    assert!(
        matches!(err, crate::Error::NotSupported { .. }),
        "expected NotSupported for named vector consolidation on uncovered FTS, got: {err}"
    );
    assert_eq!(
        ds_cons.load_indices().await.unwrap()[0].uuid,
        legacy_cons.uuid
    );

    // 2. Minor-version upgrade (`OptimizeOptions::upgrade`) with real commits & test_minor_version
    // (Mandatory Gate-2 Item #3).
    let dir_upg = TempStrDir::default();
    let mut ds_upg = write_text_dataset(
        dir_upg.as_str(),
        &[1, 2, 3, 4],
        &["university", "international", "organic", "school"],
        false,
    )
    .await;
    ds_upg.start_tracking_index_minor_versions().await.unwrap();
    ds_upg
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_idx".to_string()),
            &InvertedIndexParams::default().stem(true),
            true,
        )
        .await
        .unwrap();
    let legacy_upg = strip_posting_format_version(&mut ds_upg, "text_idx", Some(2))
        .await
        .pop()
        .unwrap();
    let frag_a = legacy_upg.fragment_bitmap.clone().unwrap();
    append_text_rows(&mut ds_upg, &[5, 6], &["school", "added"]).await;
    assert_eq!(ds_upg.fragments().len(), 2);

    // 2a. Not behind yet -> no-op.
    let v_before = ds_upg.manifest.version;
    ds_upg
        .optimize_indices(&OptimizeOptions::upgrade(1000))
        .await
        .unwrap();
    assert_eq!(ds_upg.manifest.version, v_before);

    // Make the legacy segment genuinely behind via test_minor_version.
    test_minor_version::set(1);

    // 2b. Insufficient budget (< 4 physical rows in fragment A) -> hard cap respected, no-op.
    ds_upg
        .optimize_indices(&OptimizeOptions::upgrade(2))
        .await
        .unwrap();
    assert_eq!(ds_upg.manifest.version, v_before);
    assert_eq!(
        ds_upg.load_indices().await.unwrap()[0].uuid,
        legacy_upg.uuid
    );

    // 2c. Sufficient budget -> commits cleanly through consolidate::validate_commit,
    // replaces the legacy segment with a frostem segment covering ONLY fragment A
    // (leaving newly appended fragment B unindexed).
    ds_upg
        .optimize_indices(&OptimizeOptions::upgrade(100))
        .await
        .unwrap();
    let upgraded = ds_upg.load_indices().await.unwrap();
    assert_eq!(upgraded.len(), 1);
    assert_ne!(upgraded[0].uuid, legacy_upg.uuid);
    assert_eq!(upgraded[0].minor_version, 1);
    assert_eq!(upgraded[0].index_version, legacy_upg.index_version);
    assert_eq!(upgraded[0].fragment_bitmap.as_ref(), Some(&frag_a));
    assert!(
        decode_raw_inverted_details(&upgraded[0])
            .posting_format_version
            .is_some()
    );

    // 2d. Stable-row-ID table: rebuild_changes_index_version skips cleanly without failing
    // the version-change commit guard at optimize.rs:2245.
    let dir_srid = TempStrDir::default();
    let mut ds_srid =
        write_text_dataset(dir_srid.as_str(), &[1, 2], &["university", "school"], true).await;
    ds_srid.start_tracking_index_minor_versions().await.unwrap();
    let legacy_srid = create_legacy_v2_stemmed_fts_on_srid_dataset(
        &mut ds_srid,
        "text_idx",
        &["university", "school"],
    )
    .await;
    let v_srid = ds_srid.manifest.version;
    ds_srid
        .optimize_indices(&OptimizeOptions::upgrade(100))
        .await
        .unwrap();
    assert_eq!(ds_srid.manifest.version, v_srid);
    assert_eq!(
        ds_srid.load_indices().await.unwrap()[0].uuid,
        legacy_srid.uuid
    );

    // 2e. Multi-segment legacy FTS: partial multi-unit upgrade must be refused cleanly
    // so Snowball-2 and Snowball-3 segments are never mixed.
    let dir_multi = TempStrDir::default();
    let mut ds_multi = write_text_dataset(
        dir_multi.as_str(),
        &[1, 2],
        &["university", "school"],
        false,
    )
    .await;
    ds_multi
        .start_tracking_index_minor_versions()
        .await
        .unwrap();
    ds_multi
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_idx".to_string()),
            &InvertedIndexParams::default().stem(true),
            true,
        )
        .await
        .unwrap();
    append_text_rows(&mut ds_multi, &[3, 4], &["international", "organic"]).await;
    let mut delta_opts = OptimizeOptions::default();
    delta_opts.num_indices_to_merge = Some(0);
    ds_multi.optimize_indices(&delta_opts).await.unwrap();
    let mut multi_segs = strip_posting_format_version(&mut ds_multi, "text_idx", Some(2)).await;
    assert_eq!(multi_segs.len(), 2);
    // Ensure both segments have minor_version = 0 so both are behind test_minor_version(1).
    for seg in &mut multi_segs {
        seg.minor_version = 0;
    }
    let orig_multi = ds_multi.load_indices().await.unwrap().as_ref().clone();
    let tx_minor = Transaction::new(
        ds_multi.manifest.version,
        Operation::CreateIndex {
            new_indices: multi_segs.clone(),
            removed_indices: orig_multi,
        },
        None,
    );
    ds_multi
        .apply_commit(tx_minor, &Default::default(), &Default::default())
        .await
        .unwrap();
    let v_multi = ds_multi.manifest.version;

    // Unnamed upgrade skips cleanly with warning.
    ds_multi
        .optimize_indices(&OptimizeOptions::upgrade(100))
        .await
        .unwrap();
    assert_eq!(ds_multi.manifest.version, v_multi);

    // Named upgrade returns NotSupported directing to ordinary optimize_indices().
    let mut named_upgrade_opts = OptimizeOptions::upgrade(100);
    named_upgrade_opts.index_names = Some(vec!["text_idx".to_string()]);
    let named_err = ds_multi
        .optimize_indices(&named_upgrade_opts)
        .await
        .unwrap_err();
    assert!(
        matches!(named_err, crate::Error::NotSupported { .. }),
        "expected NotSupported for partial multi-segment legacy FTS upgrade, got: {named_err}"
    );
}

#[tokio::test]
async fn test_partitioned_v0_and_v2_remap_and_promote_preserve_legacy_provenance() {
    // 1. Unit checks for shared inferred_legacy_posting_format_version and provenance helper.
    assert_eq!(inferred_legacy_posting_format_version(0), Some(1));
    assert_eq!(inferred_legacy_posting_format_version(1), Some(1));
    assert_eq!(inferred_legacy_posting_format_version(2), Some(2));
    assert_eq!(inferred_legacy_posting_format_version(3), Some(3));
    assert_eq!(
        inferred_legacy_posting_format_version(INVERTED_ROW_ADDR_DOMAIN_VERSION as i32),
        None
    );

    let mut d_v0_match = InvertedIndexDetails {
        stem: true,
        posting_format_version: Some(1),
        ..Default::default()
    };
    maybe_preserve_legacy_posting_format_provenance(true, 0, &mut d_v0_match);
    assert_eq!(d_v0_match.posting_format_version, None);

    // v0 + V2 mismatch must NOT clear posting_format_version (would incorrectly infer 1).
    let mut d_v0_mismatch = InvertedIndexDetails {
        stem: true,
        posting_format_version: Some(2),
        ..Default::default()
    };
    maybe_preserve_legacy_posting_format_provenance(true, 0, &mut d_v0_mismatch);
    assert_eq!(d_v0_mismatch.posting_format_version, Some(2));

    // v4 must NEVER clear posting_format_version.
    let mut d_v4 = InvertedIndexDetails {
        stem: true,
        posting_format_version: Some(2),
        ..Default::default()
    };
    maybe_preserve_legacy_posting_format_provenance(
        true,
        INVERTED_ROW_ADDR_DOMAIN_VERSION as i32,
        &mut d_v4,
    );
    assert_eq!(d_v4.posting_format_version, Some(2));

    // Unstemmed segments must NOT clear posting_format_version.
    let mut d_v0_unstemmed = InvertedIndexDetails {
        stem: false,
        posting_format_version: Some(1),
        ..Default::default()
    };
    maybe_preserve_legacy_posting_format_provenance(true, 0, &mut d_v0_unstemmed);
    assert_eq!(d_v0_unstemmed.posting_format_version, Some(1));

    // Modern (index_version > 0) blank InvertedIndexDetails::default() must NOT be
    // classified as a pre-11 legacy segment (blank details only existed in <=v0.34.0 v0).
    let modern_blank_meta = IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "text_idx".to_string(),
        fields: vec![0],
        covering_fields: vec![],
        dataset_version: 1,
        fragment_bitmap: None,
        index_details: Some(Arc::new(
            prost_types::Any::from_msg(&InvertedIndexDetails::default()).unwrap(),
        )),
        index_version: 2,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };
    assert!(
        !raw_inverted_details_missing_posting_format_version(&modern_blank_meta).unwrap(),
        "modern index_version > 0 blank InvertedIndexDetails must not be treated as pre-11 legacy"
    );

    // 2. Authentic partitioned version-0 (`TokenSetFormat::Arrow`, `V1`, like Lance v0.36.0)
    // fixture: remap_index AND single-segment promote MUST preserve `posting_format_version = None`,
    // and subsequent ordinary optimize_indices() must detect & atomically rebuild it.
    let dir = TempStrDir::default();
    let mut ds = write_text_dataset(
        dir.as_str(),
        &[1, 2, 3],
        &["university", "international", "school"],
        false,
    )
    .await;
    let field_id = ds.schema().field_id("text").unwrap();
    let v0_uuid = Uuid::new_v4();
    let store = LanceIndexStore::from_dataset_for_new(&ds, &v0_uuid).unwrap();
    let params = InvertedIndexParams::default()
        .stem(true)
        .format_version(InvertedListFormatVersion::V1);
    let train_schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COLUMN_NAME, DataType::Utf8, false),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let train_batch = RecordBatch::try_new(
        train_schema.clone(),
        vec![
            Arc::new(StringArray::from(vec![
                "university",
                "international",
                "school",
            ])),
            Arc::new(UInt64Array::from(vec![0u64, 1u64, 2u64])),
        ],
    )
    .unwrap();
    let stream = Box::pin(RecordBatchStreamAdapter::new(
        train_schema,
        futures::stream::iter(vec![Ok(train_batch)]),
    ));
    let mut builder = InvertedIndexBuilder::new(params.clone())
        .at_index_version(0)
        .with_format_version(InvertedListFormatVersion::V1)
        .with_token_set_format(TokenSetFormat::Arrow);
    let files = builder.update(stream, &store, None).await.unwrap();
    let mut raw_details = InvertedIndexDetails::try_from(&params).unwrap();
    raw_details.posting_format_version = None;
    let v0_meta = IndexMetadata {
        uuid: v0_uuid,
        name: "text_v0_idx".to_string(),
        fields: vec![field_id],
        covering_fields: vec![],
        dataset_version: ds.manifest.version,
        fragment_bitmap: Some(ds.fragment_bitmap().as_ref().clone()),
        index_details: Some(Arc::new(prost_types::Any::from_msg(&raw_details).unwrap())),
        index_version: 0,
        created_at: Some(chrono::Utc::now()),
        base_id: None,
        files: Some(store.enrich_table_index_files(files)),
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };
    let tx = Transaction::new(
        ds.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![v0_meta.clone()],
            removed_indices: vec![],
        },
        None,
    );
    ds.apply_commit(tx, &Default::default(), &Default::default())
        .await
        .unwrap();

    // 2a. Remap partitioned v0 segment and commit the remapped metadata into the manifest ->
    // must retain index_version == 0 AND posting_format_version == None after commit.
    let remap_res = remap_index(
        &ds,
        &v0_uuid,
        &RowAddrTranslator::sync(RowAddrRemap::empty()),
        None,
    )
    .await
    .unwrap();
    let RemapResult::Remapped(remapped) = remap_res else {
        panic!("expected RemapResult::Remapped for partitioned v0 FTS segment");
    };
    assert_eq!(remapped.index_version, 0);
    let remapped_details =
        InvertedIndexDetails::decode(remapped.index_details.value.as_slice()).unwrap();
    assert_eq!(
        remapped_details.posting_format_version, None,
        "partitioned v0 (Arrow + V1) remap must preserve posting_format_version = None via 0 -> 1 inference"
    );
    let remapped_meta = IndexMetadata {
        uuid: remapped.new_id,
        dataset_version: ds.manifest.version,
        index_details: Some(Arc::new(remapped.index_details)),
        index_version: remapped.index_version as i32,
        files: remapped.files,
        minor_version: remapped.minor_version,
        ..v0_meta.clone()
    };
    let remap_tx = Transaction::new(
        ds.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![remapped_meta.clone()],
            removed_indices: vec![v0_meta],
        },
        None,
    );
    ds.apply_commit(remap_tx, &Default::default(), &Default::default())
        .await
        .unwrap();
    let committed_after_remap = ds.load_indices().await.unwrap();
    assert_eq!(committed_after_remap.len(), 1);
    assert_eq!(committed_after_remap[0].uuid, remapped.new_id);
    assert_eq!(committed_after_remap[0].index_version, 0);
    assert!(
        raw_inverted_details_missing_posting_format_version(&committed_after_remap[0]).unwrap(),
        "committed remapped v0 segment must still carry posting_format_version = None"
    );

    // 2b. Single-segment promote (`merge_existing_index_segments` on 1 segment) -> preserves None.
    let promoted = ds
        .merge_existing_index_segments(vec![committed_after_remap[0].clone()])
        .await
        .unwrap();
    assert_eq!(promoted.index_version, 0);
    assert!(
        raw_inverted_details_missing_posting_format_version(&promoted).unwrap(),
        "single-segment promote of v0 segment must preserve posting_format_version = None"
    );

    // 2c. Ordinary optimize_indices() on the committed remapped v0 segment detects legacy
    // provenance & atomically rebuilds it while preserving v0 Arrow layout for v0.36.0
    // reader compatibility, and records posting_format_version = Some(1) so subsequent
    // optimize_indices() is a no-op.
    ds.optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    let rebuilt = ds.load_indices().await.unwrap();
    assert_eq!(rebuilt.len(), 1);
    assert_ne!(rebuilt[0].uuid, remapped.new_id);
    assert_eq!(
        rebuilt[0].index_version, 0,
        "rebuilt partitioned v0 Arrow segment must preserve index_version = 0 for v0.36.0 compat"
    );
    let rebuilt_store = LanceIndexStore::from_dataset_for_existing(&ds, &rebuilt[0])
        .await
        .unwrap();
    let rebuilt_meta_reader = rebuilt_store.open_index_file(METADATA_FILE).await.unwrap();
    assert_eq!(
        rebuilt_meta_reader
            .schema()
            .metadata
            .get(TOKEN_SET_FORMAT_KEY)
            .map(String::as_str),
        Some("arrow"),
        "rebuilt partitioned v0 Arrow segment must preserve TokenSetFormat::Arrow"
    );
    assert_eq!(
        decode_raw_inverted_details(&rebuilt[0]).posting_format_version,
        Some(1)
    );
    assert!(
        !index_has_legacy_pre_frostem_stemmed_segments(&ds, &[&rebuilt[0]])
            .await
            .unwrap()
    );
    assert_eq!(count_fts_hits(&ds, "university", true).await, 1);
    assert_eq!(count_fts_hits(&ds, "international", true).await, 1);
    // Second optimize_indices() must be a no-op.
    ds.optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    let after_second = ds.load_indices().await.unwrap();
    assert_eq!(after_second.len(), 1);
    assert_eq!(after_second[0].uuid, rebuilt[0].uuid);

    // 2d. Metadata I/O failure propagation: read_partitioned_token_set_format must only
    // return Ok(None) when root tokens.lance is readable (unpartitioned <=v0.34.0 layout);
    // missing or unreadable metadata.lance without root tokens.lance must propagate Err so
    // transient metadata I/O failures never silently downgrade a v0 Arrow segment to FST.
    assert_eq!(
        read_partitioned_token_set_format(&rebuilt_store)
            .await
            .unwrap(),
        Some(TokenSetFormat::Arrow)
    );
    let empty_store = LanceIndexStore::from_dataset_for_new(&ds, &Uuid::new_v4()).unwrap();
    assert!(
        read_partitioned_token_set_format(&empty_store)
            .await
            .is_err(),
        "missing metadata.lance without root tokens.lance must propagate error"
    );
    let corrupt_uuid = Uuid::new_v4();
    let corrupt_dir = std::path::Path::new(dir.as_str())
        .join("_indices")
        .join(corrupt_uuid.to_string());
    std::fs::create_dir_all(&corrupt_dir).unwrap();
    std::fs::write(corrupt_dir.join(METADATA_FILE), b"not-a-lance-file").unwrap();
    let corrupt_store = LanceIndexStore::from_dataset_for_new(&ds, &corrupt_uuid).unwrap();
    assert!(
        read_partitioned_token_set_format(&corrupt_store)
            .await
            .is_err(),
        "unreadable metadata.lance without root tokens.lance must propagate error"
    );
    let legacy_uuid = Uuid::new_v4();
    let legacy_store = LanceIndexStore::from_dataset_for_new(&ds, &legacy_uuid).unwrap();
    let tok_schema = Arc::new(Schema::new(vec![Field::new("t", DataType::Utf8, false)]));
    let mut tok_writer = legacy_store
        .new_index_file(TOKENS_FILE, tok_schema.clone())
        .await
        .unwrap();
    tok_writer
        .write_record_batch(
            RecordBatch::try_new(tok_schema, vec![Arc::new(StringArray::from(vec!["a"]))]).unwrap(),
        )
        .await
        .unwrap();
    tok_writer.finish().await.unwrap();
    assert_eq!(
        read_partitioned_token_set_format(&legacy_store)
            .await
            .unwrap(),
        None,
        "unpartitioned layout with readable root tokens.lance must return Ok(None)"
    );
}

#[tokio::test]
async fn test_direct_merge_and_publication_reject_legacy_and_mixed_epochs() {
    let dir = TempStrDir::default();
    let mut ds = write_text_dataset(dir.as_str(), &[1, 2], &["university", "school"], false).await;
    ds.create_index(
        &["text"],
        IndexType::Inverted,
        Some("text_idx".to_string()),
        &InvertedIndexParams::default().stem(true),
        true,
    )
    .await
    .unwrap();
    let legacy_seg = strip_posting_format_version(&mut ds, "text_idx", Some(2))
        .await
        .pop()
        .unwrap();

    // Append fragment 1 and build a staged modern frostem segment covering fragment 1.
    append_text_rows(&mut ds, &[3, 4], &["international", "organic"]).await;
    let modern_seg = ds
        .create_index_builder(
            &["text"],
            IndexType::Inverted,
            &InvertedIndexParams::default().stem(true),
        )
        .name("text_idx".to_string())
        .replace(true)
        .fragments(vec![1])
        .execute_uncommitted()
        .await
        .unwrap();
    assert!(
        decode_raw_inverted_details(&modern_seg)
            .posting_format_version
            .is_some()
    );

    // 1. Direct merge_existing_index_segments must reject merging any legacy stemmed segment.
    let merge_err = ds
        .merge_existing_index_segments(vec![legacy_seg.clone(), modern_seg.clone()])
        .await
        .unwrap_err();
    assert!(
        matches!(merge_err, crate::Error::InvalidInput { .. })
            && merge_err.to_string().contains("rust-stemmers"),
        "expected InvalidInput rejecting legacy stemmed merge, got: {merge_err}"
    );

    // 2. Distributed publication (`commit_existing_index_segments`) must reject coexisting
    // modern frostem segment alongside retained legacy pre-11 stemmed segment.
    let pub_err = ds
        .commit_existing_index_segments("text_idx", "text", vec![modern_seg.clone()])
        .await
        .unwrap_err();
    assert!(
        matches!(pub_err, crate::Error::InvalidInput { .. })
            && pub_err.to_string().contains("rust-stemmers"),
        "expected InvalidInput rejecting mixed-epoch distributed publication, got: {pub_err}"
    );

    // 3. Optimize commit (`commit_optimize_indices`) must likewise reject publishing a
    // modern frostem segment while retaining an untouched legacy pre-11 stemmed segment.
    let read_version = ds.manifest.version;
    let opt_err = commit_optimize_indices(
        &mut ds,
        vec![IndexSegmentResult {
            plan_id: Uuid::new_v4(),
            read_version,
            group: 0,
            segment: modern_seg,
            replaces: vec![],
        }],
        &OptimizeOptions::default(),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(opt_err, crate::Error::InvalidInput { .. })
            && opt_err.to_string().contains("rust-stemmers"),
        "expected InvalidInput rejecting mixed-epoch optimize commit, got: {opt_err}"
    );
}

#[tokio::test]
async fn test_mem_wal_catch_up_advances_on_legacy_fts_rebuild() {
    let dir = TempStrDir::default();
    let mut ds = write_text_dataset(
        dir.as_str(),
        &[1, 2],
        &["university", "international"],
        false,
    )
    .await;
    ds.create_index(
        &["text"],
        IndexType::Inverted,
        Some("text_idx".to_string()),
        &InvertedIndexParams::default().stem(true),
        true,
    )
    .await
    .unwrap();
    let legacy = strip_posting_format_version(&mut ds, "text_idx", Some(2))
        .await
        .pop()
        .unwrap();

    ds.initialize_mem_wal()
        .maintained_indexes(["text_idx"])
        .execute()
        .await
        .unwrap();
    let mem_wal_details = ds.mem_wal_index_details().await.unwrap().unwrap();
    let shard_id = Uuid::new_v4();

    // Append compacted rows and advance compacted MemWAL generation without rebuilding FTS yet.
    append_text_rows(&mut ds, &[3, 4], &["organic", "school"]).await;
    let wal_tx = Transaction::new(
        ds.manifest.version,
        Operation::UpdateMemWalState {
            dir_id: mem_wal_details.dir_id,
            compacted_sstables: vec![CompactedSsTable::new(shard_id, 5)],
        },
        None,
    );
    ds.apply_commit(wal_tx, &Default::default(), &Default::default())
        .await
        .unwrap();
    let before_catchup = ds
        .mem_wal_index_details()
        .await
        .unwrap()
        .unwrap()
        .index_catchup;
    assert!(
        before_catchup.iter().all(|entry| {
            entry.index_name != "text_idx"
                || entry
                    .caught_up_generations
                    .iter()
                    .all(|g| g.shard_id != shard_id || g.generation < 5)
        }),
        "text_idx must not be caught up to generation 5 before optimize_indices()"
    );

    // Ordinary optimize_indices() must atomically rebuild the legacy pre-11 FTS index across
    // all fragments and advance MemWAL index_catchup for text_idx to generation 5.
    ds.optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    let rebuilt: Vec<IndexMetadata> = ds
        .load_indices()
        .await
        .unwrap()
        .iter()
        .filter(|idx| idx.name == "text_idx")
        .cloned()
        .collect();
    assert_eq!(rebuilt.len(), 1);
    assert_ne!(rebuilt[0].uuid, legacy.uuid);
    assert!(
        decode_raw_inverted_details(&rebuilt[0])
            .posting_format_version
            .is_some()
    );
    assert_eq!(
        rebuilt[0].fragment_bitmap.as_ref(),
        Some(ds.fragment_bitmap().as_ref())
    );
    let after_catchup = ds
        .mem_wal_index_details()
        .await
        .unwrap()
        .unwrap()
        .index_catchup;
    let caught_up_gen = after_catchup
        .iter()
        .find(|entry| entry.index_name == "text_idx")
        .and_then(|entry| {
            entry
                .caught_up_generations
                .iter()
                .find(|g| g.shard_id == shard_id)
                .map(|g| g.generation)
        });
    assert_eq!(
        caught_up_gen,
        Some(5),
        "ordinary optimize_indices() rebuild of legacy FTS must advance MemWAL catch-up to generation 5"
    );
    assert_eq!(count_fts_hits(&ds, "university", true).await, 1);
    assert_eq!(count_fts_hits(&ds, "school", true).await, 1);
}

#[tokio::test]
async fn test_modern_french_whitespace_frostem_cross_version_boundary_and_manual_rebuild() {
    // Verify the cross-version frostem 1.20260804.x -> 1.20260821.8 French elision case
    // (`z'animaux` persisted as `z'animal` under frostem 1.20260804.x with `whitespace`
    // tokenizer, queried as `animal` under frostem 1.20260821.8).
    let dir = TempStrDir::default();
    let mut ds = write_text_dataset(dir.as_str(), &[1], &["z'animaux"], false).await;
    let field_id = ds.schema().field_id("text").unwrap();
    let seg_uuid = Uuid::new_v4();
    let store = LanceIndexStore::from_dataset_for_new(&ds, &seg_uuid).unwrap();

    // Build persisted postings containing the exact frostem 1.20260804.x stem `"z'animal"`.
    let unstemmed_params = InvertedIndexParams::default()
        .base_tokenizer("whitespace".to_string())
        .language("French")
        .unwrap()
        .stem(false);
    let stemmed_params = InvertedIndexParams::default()
        .base_tokenizer("whitespace".to_string())
        .language("French")
        .unwrap()
        .stem(true);
    let train_schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COLUMN_NAME, DataType::Utf8, false),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]));
    let train_batch = RecordBatch::try_new(
        train_schema.clone(),
        vec![
            Arc::new(StringArray::from(vec!["z'animal"])),
            Arc::new(UInt64Array::from(vec![0u64])),
        ],
    )
    .unwrap();
    let stream = Box::pin(RecordBatchStreamAdapter::new(
        train_schema,
        futures::stream::iter(vec![Ok(train_batch)]),
    ));
    let mut builder = InvertedIndexBuilder::new(unstemmed_params).at_index_version(2);
    let mut files = builder.update(stream, &store, None).await.unwrap();

    // Update on-disk metadata.lance `"params"` to stem=true (matching a real Lance 11+
    // frostem 1.20260804.x French whitespace stemmed index).
    let meta_reader = store.open_index_file(METADATA_FILE).await.unwrap();
    let meta_rows = meta_reader.num_rows();
    let meta_batch = meta_reader.read_range(0..meta_rows, None).await.unwrap();
    let mut file_metadata = meta_reader.schema().metadata.clone();
    file_metadata.insert(
        "params".to_string(),
        serde_json::to_string(&stemmed_params).unwrap(),
    );
    let arrow_meta_schema: Arc<Schema> = Arc::new(meta_reader.schema().into());
    drop(meta_reader);
    let mut meta_writer = store
        .new_index_file(METADATA_FILE, arrow_meta_schema)
        .await
        .unwrap();
    meta_writer.write_record_batch(meta_batch).await.unwrap();
    let updated_meta_file = meta_writer
        .finish_with_metadata(file_metadata)
        .await
        .unwrap();
    if let Some(slot) = files.iter_mut().find(|f| f.path == METADATA_FILE) {
        *slot = updated_meta_file;
    }

    let modern_details = InvertedIndexDetails::try_from(&stemmed_params).unwrap();
    assert!(modern_details.posting_format_version.is_some());
    let modern_meta = IndexMetadata {
        uuid: seg_uuid,
        name: "fr_idx".to_string(),
        fields: vec![field_id],
        covering_fields: vec![],
        dataset_version: ds.manifest.version,
        fragment_bitmap: Some(ds.fragment_bitmap().as_ref().clone()),
        index_details: Some(Arc::new(
            prost_types::Any::from_msg(&modern_details).unwrap(),
        )),
        index_version: 2,
        created_at: Some(chrono::Utc::now()),
        base_id: None,
        files: Some(store.enrich_table_index_files(files)),
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };
    let tx = Transaction::new(
        ds.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![modern_meta.clone()],
            removed_indices: vec![],
        },
        None,
    );
    ds.apply_commit(tx, &Default::default(), &Default::default())
        .await
        .unwrap();

    // 1. Authorized pre-11 boundary preserved: modern posting_format_version=Some(...) is NOT
    // classified as pre-11 legacy, does NOT fire the pre-11 query warning, and misses `z'animaux`
    // against persisted frostem 1.20260804.x `z'animal` postings.
    assert!(
        !is_legacy_pre_frostem_stemmed_segment(&ds, "text", &modern_meta)
            .await
            .unwrap()
    );
    assert_eq!(count_fts_hits(&ds, "z'animaux", false).await, 0);
    assert!(!legacy_pre_frostem_query_warned_for_test(&seg_uuid));

    // 2. Ordinary optimize_indices() keeps the modern segment untouched (no unsolicited rebuild).
    let version_before_opt = ds.manifest.version;
    ds.optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    assert_eq!(ds.manifest.version, version_before_opt);
    assert_eq!(ds.load_indices().await.unwrap()[0].uuid, seg_uuid);

    // 3. Documented manual replace=True rebuild restores full recall under frostem 1.20260821.8.
    ds.create_index(
        &["text"],
        IndexType::Inverted,
        Some("fr_idx".to_string()),
        &stemmed_params,
        true,
    )
    .await
    .unwrap();
    assert_eq!(count_fts_hits(&ds, "z'animaux", false).await, 1);
    assert_eq!(count_fts_hits(&ds, "z'animaux", true).await, 1);
}
