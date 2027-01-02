// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Deterministic CI regression tests bounding no-position FTS prewarm cache
//! entry count and accounted cache weight for synthetic rare-token workloads.
//!
//! These small tests catch silent cache-size regressions (such as falling back
//! from [`CompactPostingListGroup`] to [`PackedPostingListGroup`], materialized
//! posting lists, or per-token `PostingList` cache entries) during ordinary PR
//! CI. Large 10M-scale validation lives in
//! `rust/lance-index/benches/fts_prewarm_cache_size.rs` and runs in
//! `.github/workflows/rust-benchmark.yml`.
//!
//! See `benchmarks/fts-prewarm-cache/README.md` for baseline measurements and
//! instructions on when and how to update these thresholds after intentional
//! layout changes.

use std::collections::BTreeMap;

use lance_core::cache::{CacheDiagnostics, CacheSnapshotMode};
use lance_core::deepsize::DeepSizeOf;
use lance_core::utils::address::RowAddress;

use super::*;
use crate::FtsPrewarmOptions;
use crate::pbold::{InvertedIndexDetails, inverted_index_details::DocumentGranularity};
use crate::scalar::inverted::{INVERTED_ROW_ADDR_DOMAIN_VERSION, InvertedIndexPlugin};

/// Small deterministic rare-token corpus size kept fast for PR CI.
const RARE_TOKEN_COUNT: usize = 4_096;
/// Generous cache capacity so no-position prewarm never evicts during tests.
const TEST_CACHE_CAPACITY_BYTES: usize = 64 * 1024 * 1024;

/// Maximum `PostingListGroup` entries expected for 4,096 rare `df = 1` tokens
/// under default adaptive byte-bounded grouping
/// (`DEFAULT_POSTING_GROUP_BYTES` = 32 KiB retained ceiling,
/// `DEFAULT_ADAPTIVE_POSTING_GROUP_SOURCE_BYTES` = 128 KiB logical source cap).
/// Calibrated against measured: 2 groups (down from 7 under 32 KiB source-only).
const MAX_RARE_4K_GROUP_ENTRIES: u64 = 4;

/// Upper bound on accounted `PostingListGroup` bytes per rare `df = 1` token
/// under default adaptive byte-bounded grouping (measured: 6.17 B/token on V3/V2,
/// vs 6.60 B/token under 32 KiB source-only, ~73-79 B/token for packed Arrow
/// groups, and ~276 B/token materialized).
const MAX_RARE_POSTING_GROUP_BYTES_PER_TOKEN: f64 = 8.5;

/// Upper bound on accounted `PostingListGroup` bytes per rare `df = 1` token
/// under fixed 128-token grouping (32 groups => slightly higher fixed group
/// header share per token than byte grouping).
const MAX_FIXED_128_POSTING_GROUP_BYTES_PER_TOKEN: f64 = 12.0;

/// Upper bound on accounted total `index_cache` bytes per rare `df = 1` token
/// across physical-cache entries (`PostingListGroup`, `PartitionPostingMetadata`,
/// `PostingGroupBoundaries`, docset arrays, and `FtsPhysicalIndex`).
/// Calibrated against measured 27.94 B/token at 4,096 tokens.
const MAX_RARE_TOTAL_CACHE_BYTES_PER_TOKEN: f64 = 36.0;

/// Upper bound on total accounted `index_cache` bytes divided by total on-disk
/// index bytes for the 4,096-token synthetic rare-token fixture
/// (measured: 0.369x on V3 and V2).
const MAX_RARE_4K_CACHE_TO_DISK_RATIO: f64 = 0.50;

/// Upper bound on accounted `PostingListGroup` bytes per token for the mixed
/// rare (`3,072` `df = 1`) + multi-doc (`128` `df = 32`) held-back fixture.
const MAX_MIXED_POSTING_GROUP_BYTES_PER_TOKEN: f64 = 64.0;

/// Upper bound on `PostingListGroup` entries for the mixed held-back fixture.
const MAX_MIXED_GROUP_ENTRIES: u64 = 32;

#[derive(Debug, Clone, Copy, Default)]
struct FixtureDiskSizes {
    invert_bytes: u64,
    total_bytes: u64,
}

#[derive(Debug, Clone)]
struct CacheBreakdown {
    total_entries: u64,
    total_bytes: u64,
    write_attempts: u64,
    untagged_entries: u64,
    untagged_bytes: u64,
    by_type: BTreeMap<String, (u64, u64)>,
}

impl CacheBreakdown {
    fn entries(&self, type_name: &str) -> u64 {
        self.by_type
            .get(type_name)
            .map(|(entries, _)| *entries)
            .unwrap_or(0)
    }

    fn bytes(&self, type_name: &str) -> u64 {
        self.by_type
            .get(type_name)
            .map(|(_, bytes)| *bytes)
            .unwrap_or(0)
    }
}

async fn collect_cache_breakdown(cache: &LanceCache) -> CacheBreakdown {
    let total_entries = cache.size().await as u64;
    let total_bytes = cache.size_bytes().await as u64;
    let diagnostics: CacheDiagnostics = cache
        .diagnostics_by_type(CacheSnapshotMode::Refreshed)
        .await;
    let write_attempts = diagnostics
        .backend
        .write_attempts
        .expect("Moka cache backend should report write_attempts");
    let occupancy = diagnostics
        .by_type
        .expect("diagnostics_by_type should populate by_type")
        .occupancy
        .expect("Moka cache backend should report per-type occupancy");

    let mut by_type = BTreeMap::new();
    let mut summed_entries = occupancy.untagged_num_entries;
    let mut summed_bytes = occupancy.untagged_size_bytes;
    for row in occupancy.types {
        summed_entries += row.num_entries;
        summed_bytes += row.size_bytes;
        by_type.insert(row.type_name, (row.num_entries, row.size_bytes));
    }

    assert_eq!(
        summed_entries, total_entries,
        "per-type + untagged entry counts should reconcile with cache.size()"
    );
    assert_eq!(
        summed_bytes, total_bytes,
        "per-type + untagged accounted cache weights should reconcile with cache.size_bytes()"
    );

    CacheBreakdown {
        total_entries,
        total_bytes,
        write_attempts,
        untagged_entries: occupancy.untagged_num_entries,
        untagged_bytes: occupancy.untagged_size_bytes,
        by_type,
    }
}

fn ensure_default_grouping_policy() {
    assert!(
        std::env::var_os("LANCE_FTS_POSTING_GROUP_MAX_BYTES").is_none()
            && std::env::var_os("LANCE_FTS_POSTING_GROUP_MAX_TOKENS").is_none(),
        "FTS prewarm cache-size regression tests require default posting grouping policy \
         (unset LANCE_FTS_POSTING_GROUP_MAX_BYTES and LANCE_FTS_POSTING_GROUP_MAX_TOKENS)"
    );
}

fn row_granularity_details() -> prost_types::Any {
    prost_types::Any::from_msg(&InvertedIndexDetails {
        document_granularity: DocumentGranularity::Row as i32,
        ..Default::default()
    })
    .unwrap()
}

fn rare_token(id: usize) -> String {
    format!("t{id:08x}")
}

async fn write_rare_singleton_partition(
    store: &Arc<LanceIndexStore>,
    format_version: InvertedListFormatVersion,
    num_tokens: usize,
) -> (InvertedIndexParams, FixtureDiskSizes) {
    let params = InvertedIndexParams::default()
        .with_position(false)
        .format_version(format_version);
    let block_size = params.posting_block_size();
    let tail_codec = format_version.posting_tail_codec();

    let mut builder = InnerBuilder::new_with_format_version_and_block_size(
        0,
        false,
        TokenSetFormat::default(),
        format_version,
        block_size,
    )
    .with_identity_column(InvertedIndexPlugin::identity_column_for_version(
        INVERTED_ROW_ADDR_DOMAIN_VERSION,
    ));

    let mut tokens = TokenSet::default();
    let mut docs = DocSet::default();
    let mut posting_lists = Vec::with_capacity(num_tokens);

    for idx in 0..num_tokens {
        let token_id = tokens.add(rare_token(idx)) as usize;
        assert_eq!(token_id, idx);
        let row_addr: u64 = RowAddress::new_from_parts(0, idx as u32).into();
        let doc_id = docs.append(row_addr, 1);
        let mut posting = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
            false, tail_codec, block_size,
        );
        posting.add(doc_id, PositionRecorder::Count(1));
        posting_lists.push(posting);
    }

    builder.set_tokens(tokens);
    builder.set_docs(docs);
    builder.set_posting_lists(posting_lists);

    let mut sizes = FixtureDiskSizes::default();
    for file in builder.write(store.as_ref()).await.unwrap() {
        sizes.total_bytes += file.size_bytes;
        if file.path.ends_with("invert.lance") {
            sizes.invert_bytes += file.size_bytes;
        }
    }

    let metadata = HashMap::from([
        (
            "partitions".to_owned(),
            serde_json::to_string(&vec![0_u64]).unwrap(),
        ),
        ("params".to_owned(), serde_json::to_string(&params).unwrap()),
        (
            TOKEN_SET_FORMAT_KEY.to_owned(),
            TokenSetFormat::default().to_string(),
        ),
        (
            POSTING_TAIL_CODEC_KEY.to_owned(),
            tail_codec.as_str().to_owned(),
        ),
        (
            FTS_FORMAT_VERSION_KEY.to_owned(),
            format_version.index_version().to_string(),
        ),
        (POSTING_BLOCK_SIZE_KEY.to_owned(), block_size.to_string()),
    ]);
    let mut writer = store
        .new_index_file(METADATA_FILE, Arc::new(Schema::empty()))
        .await
        .unwrap();
    let meta_file = writer.finish_with_metadata(metadata).await.unwrap();
    sizes.total_bytes += meta_file.size_bytes;

    (params, sizes)
}

async fn assert_rare_singleton_prewarm_bounds(format_version: InvertedListFormatVersion) {
    ensure_default_grouping_policy();

    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let (_params, disk_sizes) =
        write_rare_singleton_partition(&store, format_version, RARE_TOKEN_COUNT).await;
    assert!(disk_sizes.invert_bytes > 0);
    assert!(disk_sizes.total_bytes >= disk_sizes.invert_bytes);

    let cache = LanceCache::with_capacity(TEST_CACHE_CAPACITY_BYTES);
    let details = row_granularity_details();
    let index = InvertedIndexPlugin
        .load_index_partitions(
            store,
            &details,
            INVERTED_ROW_ADDR_DOMAIN_VERSION,
            None,
            None,
            Arc::from([0_u64]),
            &cache,
        )
        .await
        .unwrap();

    let prewarm = index
        .prewarm_with_options_result(&FtsPrewarmOptions::default())
        .await
        .unwrap();
    assert!(
        prewarm.fully_resident && prewarm.diagnostics.is_none(),
        "expected fully resident no-position prewarm for {format_version:?}, got {prewarm:?}"
    );

    let breakdown = collect_cache_breakdown(&cache).await;
    assert_eq!(
        breakdown.entries("PostingList"),
        0,
        "grouped prewarm must not admit per-token PostingList entries ({format_version:?})"
    );
    assert_eq!(
        breakdown.entries("Position"),
        0,
        "no-position prewarm must not admit Position entries ({format_version:?})"
    );
    assert_eq!(
        breakdown.entries("PostingGroupBoundaries"),
        1,
        "expected 1 PostingGroupBoundaries entry per partition ({format_version:?})"
    );
    assert_eq!(
        breakdown.entries("PartitionPostingMetadata"),
        1,
        "expected 1 PartitionPostingMetadata entry per partition ({format_version:?})"
    );

    let group_entries = breakdown.entries("PostingListGroup");
    let group_bytes = breakdown.bytes("PostingListGroup");
    assert!(
        (1..=MAX_RARE_4K_GROUP_ENTRIES).contains(&group_entries),
        "{format_version:?}: PostingListGroup entries={group_entries} outside 1..={MAX_RARE_4K_GROUP_ENTRIES} \
         (see benchmarks/fts-prewarm-cache/README.md)"
    );

    let group_bytes_per_token = group_bytes as f64 / RARE_TOKEN_COUNT as f64;
    assert!(
        group_bytes_per_token <= MAX_RARE_POSTING_GROUP_BYTES_PER_TOKEN,
        "{format_version:?}: PostingListGroup accounted bytes/token={group_bytes_per_token:.2} \
         exceeded {MAX_RARE_POSTING_GROUP_BYTES_PER_TOKEN:.2} (group_bytes={group_bytes}, \
         group_entries={group_entries}; see benchmarks/fts-prewarm-cache/README.md)"
    );

    let total_bytes_per_token = breakdown.total_bytes as f64 / RARE_TOKEN_COUNT as f64;
    assert!(
        total_bytes_per_token <= MAX_RARE_TOTAL_CACHE_BYTES_PER_TOKEN,
        "{format_version:?}: total index_cache accounted bytes/token={total_bytes_per_token:.2} \
         exceeded {MAX_RARE_TOTAL_CACHE_BYTES_PER_TOKEN:.2} (total_bytes={}, breakdown={:?}; \
         see benchmarks/fts-prewarm-cache/README.md)",
        breakdown.total_bytes,
        breakdown.by_type
    );

    let cache_to_disk_ratio = breakdown.total_bytes as f64 / disk_sizes.total_bytes as f64;
    assert!(
        cache_to_disk_ratio <= MAX_RARE_4K_CACHE_TO_DISK_RATIO,
        "{format_version:?}: cache_to_disk_ratio={cache_to_disk_ratio:.3}x exceeded \
         {MAX_RARE_4K_CACHE_TO_DISK_RATIO:.3}x (cache_bytes={}, disk_bytes={}; \
         see benchmarks/fts-prewarm-cache/README.md)",
        breakdown.total_bytes,
        disk_sizes.total_bytes
    );

    // Spot-check prewarmed queries: exact hit parity and zero cache writes.
    for sample_idx in [0_usize, RARE_TOKEN_COUNT / 2, RARE_TOKEN_COUNT - 1] {
        let expected_row: u64 = RowAddress::new_from_parts(0, sample_idx as u32).into();
        let (rows, scores) = index
            .bm25_search(
                Arc::new(Tokens::new(vec![rare_token(sample_idx)], DocType::Text)),
                Arc::new(FtsSearchParams::new().with_limit(Some(5))),
                Operator::Or,
                Arc::new(NoFilter),
                Arc::new(NoOpMetricsCollector),
                None,
            )
            .await
            .unwrap();
        assert_eq!(rows, vec![expected_row]);
        assert_eq!(scores.len(), 1);
        assert!(scores[0] > 0.0);
    }

    let after_queries = collect_cache_breakdown(&cache).await;
    assert_eq!(
        after_queries.write_attempts, breakdown.write_attempts,
        "prewarmed rare-token spot queries must not trigger additional cache writes"
    );
    assert_eq!(after_queries.total_entries, breakdown.total_entries);
}

#[tokio::test]
async fn test_no_position_rare_token_prewarm_cache_bounds_v3() {
    assert_rare_singleton_prewarm_bounds(InvertedListFormatVersion::V3).await;
}

#[tokio::test]
async fn test_no_position_rare_token_prewarm_cache_bounds_v2() {
    assert_rare_singleton_prewarm_bounds(InvertedListFormatVersion::V2).await;
}

#[tokio::test]
async fn test_no_position_rare_token_prewarm_fixed_grouping_bounds() {
    const GROUP_SIZE: u32 = 128;
    const EXPECTED_GROUPS: u64 = (RARE_TOKEN_COUNT as u64).div_ceil(GROUP_SIZE as u64);

    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let _ = write_rare_singleton_partition(&store, InvertedListFormatVersion::V3, RARE_TOKEN_COUNT)
        .await;

    let cache = LanceCache::with_capacity(TEST_CACHE_CAPACITY_BYTES);
    let reader = store.open_index_file(&posting_file_path(0)).await.unwrap();
    let mut posting_reader = PostingListReader::try_new(reader, &cache).await.unwrap();
    posting_reader.grouping = PostingGrouping::SyntheticFixed {
        group_size: GROUP_SIZE,
    };

    posting_reader
        .prewarm_posting_lists(false, 1)
        .await
        .unwrap();

    let breakdown = collect_cache_breakdown(&cache).await;
    assert_eq!(
        breakdown.entries("PostingListGroup"),
        EXPECTED_GROUPS,
        "SyntheticFixed({GROUP_SIZE}) over {RARE_TOKEN_COUNT} tokens must admit exact group count"
    );
    assert_eq!(
        breakdown.entries("PostingGroupBoundaries"),
        0,
        "SyntheticFixed grouping must not admit PostingGroupBoundaries"
    );
    assert_eq!(
        breakdown.entries("PartitionPostingMetadata"),
        0,
        "standalone PostingListReader::try_new keeps V2 metadata in a local OnceCell"
    );
    assert_eq!(breakdown.entries("PostingList"), 0);
    assert_eq!(breakdown.entries("Position"), 0);
    assert_eq!(breakdown.untagged_entries, 0);
    assert_eq!(breakdown.untagged_bytes, 0);

    let group_bytes = breakdown.bytes("PostingListGroup");
    let bytes_per_token = group_bytes as f64 / RARE_TOKEN_COUNT as f64;
    assert!(
        bytes_per_token <= MAX_FIXED_128_POSTING_GROUP_BYTES_PER_TOKEN,
        "SyntheticFixed({GROUP_SIZE}): PostingListGroup accounted bytes/token={bytes_per_token:.2} \
         exceeded {MAX_FIXED_128_POSTING_GROUP_BYTES_PER_TOKEN:.2} (group_bytes={group_bytes}; \
         see benchmarks/fts-prewarm-cache/README.md)"
    );
}

#[tokio::test]
async fn test_no_position_mixed_rare_and_multidoc_prewarm_cache_bounds() {
    ensure_default_grouping_policy();

    const RARE_TOKENS: usize = 3_072;
    const MULTIDOC_TOKENS: usize = 128;
    const MULTIDOC_DF: usize = 32;
    const TOTAL_TOKENS: usize = RARE_TOKENS + MULTIDOC_TOKENS;

    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let format_version = InvertedListFormatVersion::V3;
    let params = InvertedIndexParams::default()
        .with_position(false)
        .format_version(format_version);
    let block_size = params.posting_block_size();
    let tail_codec = format_version.posting_tail_codec();

    let mut builder = InnerBuilder::new_with_format_version_and_block_size(
        0,
        false,
        TokenSetFormat::default(),
        format_version,
        block_size,
    )
    .with_identity_column(InvertedIndexPlugin::identity_column_for_version(
        INVERTED_ROW_ADDR_DOMAIN_VERSION,
    ));

    let mut tokens = TokenSet::default();
    let mut docs = DocSet::default();
    let mut posting_lists = Vec::with_capacity(TOTAL_TOKENS);

    for doc_idx in 0..RARE_TOKENS {
        let row_addr: u64 = RowAddress::new_from_parts(0, doc_idx as u32).into();
        docs.append(row_addr, 2);
    }

    // Interleave rare df=1 tokens with multi-doc df=32 tokens so byte-bounded
    // groups contain mixed singleton + fallback slots.
    let mut rare_emitted = 0usize;
    let mut multi_emitted = 0usize;
    while rare_emitted < RARE_TOKENS || multi_emitted < MULTIDOC_TOKENS {
        for _ in 0..24 {
            if rare_emitted >= RARE_TOKENS {
                break;
            }
            tokens.add(rare_token(rare_emitted));
            let mut posting = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
                false, tail_codec, block_size,
            );
            posting.add(rare_emitted as u32, PositionRecorder::Count(1));
            posting_lists.push(posting);
            rare_emitted += 1;
        }
        if multi_emitted < MULTIDOC_TOKENS {
            tokens.add(format!("m{multi_emitted:04x}"));
            let mut posting = PostingListBuilder::new_with_posting_tail_codec_and_block_size(
                false, tail_codec, block_size,
            );
            let base = (multi_emitted * 17) % RARE_TOKENS;
            let mut doc_ids: Vec<u32> = (0..MULTIDOC_DF)
                .map(|step| ((base + step * 73) % RARE_TOKENS) as u32)
                .collect();
            doc_ids.sort_unstable();
            doc_ids.dedup();
            for doc_id in doc_ids {
                posting.add(doc_id, PositionRecorder::Count(1));
            }
            posting_lists.push(posting);
            multi_emitted += 1;
        }
    }

    builder.set_tokens(tokens);
    builder.set_docs(docs);
    builder.set_posting_lists(posting_lists);
    builder.write(store.as_ref()).await.unwrap();
    write_test_metadata(&store, vec![0], params).await;

    let cache = LanceCache::with_capacity(TEST_CACHE_CAPACITY_BYTES);
    let details = row_granularity_details();
    let index = InvertedIndexPlugin
        .load_index_partitions(
            store,
            &details,
            INVERTED_ROW_ADDR_DOMAIN_VERSION,
            None,
            None,
            Arc::from([0_u64]),
            &cache,
        )
        .await
        .unwrap();

    let prewarm = index
        .prewarm_with_options_result(&FtsPrewarmOptions::default())
        .await
        .unwrap();
    assert!(prewarm.fully_resident && prewarm.diagnostics.is_none());

    let breakdown = collect_cache_breakdown(&cache).await;
    assert_eq!(breakdown.entries("PostingList"), 0);
    assert_eq!(breakdown.entries("Position"), 0);
    assert_eq!(breakdown.entries("PostingGroupBoundaries"), 1);
    assert_eq!(breakdown.entries("PartitionPostingMetadata"), 1);

    let group_entries = breakdown.entries("PostingListGroup");
    let group_bytes = breakdown.bytes("PostingListGroup");
    assert!(
        (1..=MAX_MIXED_GROUP_ENTRIES).contains(&group_entries),
        "mixed workload PostingListGroup entries={group_entries} outside 1..={MAX_MIXED_GROUP_ENTRIES}"
    );
    let bytes_per_token = group_bytes as f64 / TOTAL_TOKENS as f64;
    assert!(
        bytes_per_token <= MAX_MIXED_POSTING_GROUP_BYTES_PER_TOKEN,
        "mixed workload PostingListGroup accounted bytes/token={bytes_per_token:.2} exceeded \
         {MAX_MIXED_POSTING_GROUP_BYTES_PER_TOKEN:.2} (group_bytes={group_bytes}, \
         group_entries={group_entries})"
    );

    // Spot-check one rare singleton token and one multi-doc token.
    let (rare_rows, _) = index
        .bm25_search(
            Arc::new(Tokens::new(vec![rare_token(123)], DocType::Text)),
            Arc::new(FtsSearchParams::new().with_limit(Some(5))),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    assert_eq!(
        rare_rows,
        vec![u64::from(RowAddress::new_from_parts(0, 123))]
    );

    let (multi_rows, _) = index
        .bm25_search(
            Arc::new(Tokens::new(vec!["m0007".to_owned()], DocType::Text)),
            Arc::new(FtsSearchParams::new().with_limit(Some(MULTIDOC_DF + 5))),
            Operator::Or,
            Arc::new(NoFilter),
            Arc::new(NoOpMetricsCollector),
            None,
        )
        .await
        .unwrap();
    assert_eq!(multi_rows.len(), MULTIDOC_DF);

    let after_queries = collect_cache_breakdown(&cache).await;
    assert_eq!(
        after_queries.write_attempts, breakdown.write_attempts,
        "prewarmed mixed-workload spot queries must not trigger additional cache writes"
    );
}

#[tokio::test]
async fn test_rare_token_compact_group_beats_packed_baseline() {
    const GROUP_ROWS: usize = 512;

    let tmpdir = TempObjDir::default();
    let store = Arc::new(LanceIndexStore::new(
        Storage::local().into(),
        tmpdir.clone(),
        Arc::new(LanceCache::no_cache()),
    ));
    let format_version = InvertedListFormatVersion::V3;
    let (params, _) = write_rare_singleton_partition(&store, format_version, GROUP_ROWS).await;
    let block_size = params.posting_block_size();
    let tail_codec = format_version.posting_tail_codec();

    let reader = store.open_index_file(&posting_file_path(0)).await.unwrap();
    let projected_batch = reader
        .read_range(0..GROUP_ROWS, Some(&[POSTING_COL, IMPACT_COL]))
        .await
        .unwrap();
    let meta_batch = reader
        .read_range(0..GROUP_ROWS, Some(&[MAX_SCORE_COL, LENGTH_COL]))
        .await
        .unwrap();
    let max_scores = meta_batch
        .column_by_name(MAX_SCORE_COL)
        .unwrap()
        .as_primitive::<Float32Type>()
        .values()
        .to_vec();
    let lengths = meta_batch
        .column_by_name(LENGTH_COL)
        .unwrap()
        .as_primitive::<UInt32Type>()
        .values()
        .to_vec();

    let compact_group = PostingListGroup::new_compact_or_packed(
        projected_batch.clone(),
        tail_codec,
        block_size,
        false,
        Some(&max_scores),
        Some(&lengths),
        Some((0, GROUP_ROWS)),
    )
    .unwrap();
    let packed_group =
        PostingListGroup::new_packed_with_block_size(projected_batch, tail_codec, block_size)
            .unwrap();

    let compact_bytes = compact_group.deep_size_of();
    let packed_bytes = packed_group.deep_size_of();
    assert!(
        compact_bytes * 4 <= packed_bytes,
        "expected CompactPostingListGroup ({compact_bytes} B, {:.2} B/token) to remain at least \
         4x smaller than PackedPostingListGroup ({packed_bytes} B, {:.2} B/token) on pure df=1 \
         rare postings",
        compact_bytes as f64 / GROUP_ROWS as f64,
        packed_bytes as f64 / GROUP_ROWS as f64,
    );
}
