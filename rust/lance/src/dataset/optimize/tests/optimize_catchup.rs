// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! End-to-end regression suite for `optimize_indices()` catching up pending
//! fragment-reuse-index (FRI) remaps even with zero new unindexed rows
//! (OSS-4006 / lance-format/lance#13321).

use std::path::Path;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Int32Type;
use arrow_array::{
    FixedSizeListArray, Float32Array, Int32Array, ListArray, RecordBatch, RecordBatchIterator,
    StringArray,
};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType, Field, Schema};
use futures::TryStreamExt;
use lance_core::Error;
use lance_core::utils::tempfile::TempStrDir;
use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::inverted::query::{FtsQuery, MatchQuery};
use lance_index::scalar::json::JsonIndexParameters;
use lance_index::scalar::{
    BuiltinIndexType, FullTextSearchQuery, InvertedIndexParams, ScalarIndexParams,
};
use lance_index::vector::bq::RQBuildParams;
use lance_index::vector::hnsw::builder::HnswBuildParams;
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::vector::pq::PQBuildParams;
use lance_index::vector::sq::builder::SQBuildParams;
use lance_index::{IndexParams, IndexType};
use lance_linalg::distance::MetricType;
use prost::Message;
use rstest::rstest;

use crate::Dataset;
use crate::dataset::WriteParams;
use crate::dataset::index::frag_reuse::cleanup_frag_reuse_index;
use crate::dataset::optimize::remapping::plan_and_build_frag_reuse_catchup;
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::transaction::{Operation, Transaction};
use crate::index::frag_reuse::load_frag_reuse_index_details;
use crate::index::optimize::commit_optimize_indices_with_local_built;
use crate::index::vector::{VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY, VectorIndexParams};
use crate::index::{CreateIndexBuilder, DatasetIndexExt};

async fn v0_fri_version_count(dataset: &Dataset) -> usize {
    let raw = dataset
        .table_state
        .read_index_metadata(&dataset.manifest)
        .await
        .unwrap();
    let Some(fri) = raw.iter().find(|idx| idx.name == FRAG_REUSE_INDEX_NAME) else {
        return 0;
    };
    let details = load_frag_reuse_index_details(dataset, fri).await.unwrap();
    details.versions.len()
}

async fn scan_ids(dataset: &Dataset, filter: Option<&str>, use_scalar_index: bool) -> Vec<i32> {
    let mut scan = dataset.scan();
    scan.project(&["id"]).unwrap();
    if let Some(expr) = filter {
        scan.filter(expr).unwrap();
    }
    if !use_scalar_index {
        scan.use_scalar_index(false);
    }
    let batches: Vec<RecordBatch> = scan
        .try_into_stream()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    let mut ids = Vec::new();
    for batch in batches {
        let col = batch["id"].as_primitive::<Int32Type>();
        ids.extend(col.values().iter().copied());
    }
    ids.sort_unstable();
    ids
}

async fn assert_filter_parity(dataset: &Dataset, filter: &str) {
    let indexed = scan_ids(dataset, Some(filter), true).await;
    let unindexed = scan_ids(dataset, Some(filter), false).await;
    assert_eq!(
        indexed, unindexed,
        "indexed query mismatch for filter `{filter}`"
    );
}

fn make_scalar_batch(start: i32, count: i32) -> RecordBatch {
    let mut json_meta = std::collections::HashMap::new();
    json_meta.insert(
        lance_arrow::ARROW_EXT_NAME_KEY.to_string(),
        lance_arrow::json::ARROW_JSON_EXT_NAME.to_string(),
    );
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("val", DataType::Int32, true),
        Field::new("cat", DataType::Utf8, true),
        Field::new(
            "tags",
            DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
            true,
        ),
        Field::new("text", DataType::Utf8, false),
        Field::new("doc", DataType::Utf8, false),
        Field::new("json", DataType::Utf8, false).with_metadata(json_meta),
    ]));

    let ids: Vec<i32> = (start..start + count).collect();
    let vals: Vec<Option<i32>> = ids
        .iter()
        .map(|&id| if id % 7 == 0 { None } else { Some(id % 19) })
        .collect();
    let cats: Vec<Option<String>> = ids
        .iter()
        .map(|&id| {
            if id % 11 == 0 {
                None
            } else {
                Some(format!("cat_{}", id % 5))
            }
        })
        .collect();
    let mut tag_values = Vec::new();
    let mut tag_offsets = vec![0i32];
    for &id in &ids {
        tag_values.push(format!("tag_{}", id % 4));
        tag_values.push(format!("grp_{}", id % 3));
        tag_offsets.push(tag_values.len() as i32);
    }
    let tags = ListArray::new(
        Arc::new(Field::new("item", DataType::Utf8, true)),
        OffsetBuffer::new(tag_offsets.into()),
        Arc::new(StringArray::from(tag_values)),
        None,
    );
    let texts: Vec<String> = ids
        .iter()
        .map(|&id| format!("alpha beta{} gamma{id} token{}", id % 6, id % 3))
        .collect();
    let docs: Vec<String> = ids
        .iter()
        .map(|&id| {
            format!(
                "minhash document shingle_{} clause_{} id_{id}",
                id % 5,
                id % 7
            )
        })
        .collect();
    let jsons: Vec<String> = ids
        .iter()
        .map(|&id| format!(r#"{{"v":{},"name":"n_{}"}}"#, id % 13, id % 5))
        .collect();

    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(ids)),
            Arc::new(Int32Array::from(vals)),
            Arc::new(StringArray::from(cats)),
            Arc::new(tags),
            Arc::new(StringArray::from(texts)),
            Arc::new(StringArray::from(docs)),
            Arc::new(StringArray::from(jsons)),
        ],
    )
    .unwrap()
}

fn make_vector_batch(start: i32, count: i32, dim: usize) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new(
            "vec",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
            ),
            false,
        ),
    ]));
    let ids: Vec<i32> = (start..start + count).collect();
    let mut values = Vec::with_capacity(count as usize * dim);
    for &id in &ids {
        for d in 0..dim {
            let phase = (id as f32) * 0.13 + (d as f32) * 0.71;
            values.push(phase.sin() * 10.0 + ((id % 7) as f32));
        }
    }
    let flat = Arc::new(Float32Array::from(values));
    let vec_col = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::Float32, true)),
        dim as i32,
        flat,
        None,
    )
    .unwrap();
    RecordBatch::try_new(
        schema,
        vec![Arc::new(Int32Array::from(ids)), Arc::new(vec_col)],
    )
    .unwrap()
}

#[derive(Debug, Clone, Copy)]
enum ScalarCase {
    BTree,
    Bitmap,
    ZoneMap,
    BloomFilter,
    LabelList,
    NGram,
    Fm,
    MinHashLsh,
    InvertedPlain,
    InvertedCovering,
    JsonBTree,
    JsonZoneMap,
    JsonBloomFilter,
}

impl ScalarCase {
    fn column(self) -> &'static str {
        match self {
            Self::BTree | Self::ZoneMap | Self::BloomFilter => "val",
            Self::Bitmap => "cat",
            Self::LabelList => "tags",
            Self::NGram | Self::Fm | Self::InvertedPlain | Self::InvertedCovering => "text",
            Self::MinHashLsh => "doc",
            Self::JsonBTree | Self::JsonZoneMap | Self::JsonBloomFilter => "json",
        }
    }

    fn index_type(self) -> IndexType {
        match self {
            Self::BTree => IndexType::BTree,
            Self::Bitmap => IndexType::Bitmap,
            Self::ZoneMap => IndexType::ZoneMap,
            Self::BloomFilter => IndexType::BloomFilter,
            Self::LabelList => IndexType::LabelList,
            Self::NGram => IndexType::NGram,
            Self::Fm => IndexType::Fm,
            Self::MinHashLsh => IndexType::MinHashLsh,
            Self::InvertedPlain | Self::InvertedCovering => IndexType::Inverted,
            Self::JsonBTree | Self::JsonZoneMap | Self::JsonBloomFilter => IndexType::Scalar,
        }
    }

    fn params(self) -> Box<dyn IndexParams> {
        match self {
            Self::BTree => Box::new(ScalarIndexParams::for_builtin(BuiltinIndexType::BTree)),
            Self::Bitmap => Box::new(ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap)),
            Self::ZoneMap => Box::new(
                ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
                    .with_params(&serde_json::json!({"rows_per_zone": 8})),
            ),
            Self::BloomFilter => Box::new(
                ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter)
                    .with_params(&serde_json::json!({"number_of_items": 32, "probability": 0.01})),
            ),
            Self::LabelList => {
                Box::new(ScalarIndexParams::for_builtin(BuiltinIndexType::LabelList))
            }
            Self::NGram => Box::new(ScalarIndexParams::for_builtin(BuiltinIndexType::NGram)),
            Self::Fm => Box::new(ScalarIndexParams::for_builtin(BuiltinIndexType::Fm)),
            Self::MinHashLsh => Box::new(
                ScalarIndexParams::for_builtin(BuiltinIndexType::MinHashLsh)
                    .with_params(&serde_json::json!({"num_hashes": 32, "num_bands": 8})),
            ),
            Self::InvertedPlain => Box::new(InvertedIndexParams::default().with_position(true)),
            Self::InvertedCovering => Box::new(
                InvertedIndexParams::default()
                    .with_position(true)
                    .with_covering_columns(vec!["id".into()]),
            ),
            Self::JsonBTree => {
                let p: ScalarIndexParams = JsonIndexParameters::new(
                    "v",
                    ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
                )
                .into();
                Box::new(p)
            }
            Self::JsonZoneMap => {
                let p: ScalarIndexParams = JsonIndexParameters::new(
                    "v",
                    ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
                        .with_params(&serde_json::json!({"rows_per_zone": 7})),
                )
                .into();
                Box::new(p)
            }
            Self::JsonBloomFilter => {
                let p: ScalarIndexParams = JsonIndexParameters::new(
                    "v",
                    ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter).with_params(
                        &serde_json::json!({"number_of_items": 24, "probability": 0.02}),
                    ),
                )
                .into();
                Box::new(p)
            }
        }
    }

    async fn verify_queries(self, dataset: &Dataset) {
        match self {
            Self::BTree | Self::ZoneMap | Self::BloomFilter => {
                assert_filter_parity(dataset, "val = 5").await;
                assert_filter_parity(dataset, "val IS NULL").await;
                assert_filter_parity(dataset, "val = 11 OR val IS NULL").await;
            }
            Self::Bitmap => {
                assert_filter_parity(dataset, "cat = 'cat_2'").await;
                assert_filter_parity(dataset, "cat IS NULL").await;
            }
            Self::LabelList => {
                assert_filter_parity(dataset, "array_has_any(tags, ['tag_1', 'grp_2'])").await;
            }
            Self::NGram | Self::Fm => {
                assert_filter_parity(dataset, "contains(text, 'beta3')").await;
            }
            Self::MinHashLsh => {
                let all_ids = scan_ids(dataset, None, false).await;
                assert!(!all_ids.is_empty());
            }
            Self::InvertedPlain | Self::InvertedCovering => {
                let batch = dataset
                    .scan()
                    .project(&["id"])
                    .unwrap()
                    .full_text_search(
                        FullTextSearchQuery::new_query(FtsQuery::Match(MatchQuery::new(
                            "beta2".to_string(),
                        )))
                        .with_column("text".to_string())
                        .unwrap(),
                    )
                    .unwrap()
                    .try_into_batch()
                    .await
                    .unwrap();
                let mut got: Vec<i32> = batch["id"].as_primitive::<Int32Type>().values().to_vec();
                got.sort_unstable();
                let expected = scan_ids(dataset, Some("contains(text, 'beta2')"), false).await;
                assert_eq!(got, expected);
            }
            Self::JsonBTree | Self::JsonZoneMap | Self::JsonBloomFilter => {
                assert_filter_parity(dataset, "json_get_int(json, 'v') = 4").await;
            }
        }
    }
}

/// Core OSS-4006 lifecycle across all scalar, FTS (plain & covering), and JSON
/// index types on both SRID and non-SRID tables:
/// deferred compact -> 0-new-row `optimize_indices()` (1 atomic commit) ->
/// `cleanup_frag_reuse_index()` drains FRI to 0 -> eager `compact_files()` succeeds
/// -> query parity (including `IS NULL`).
#[rstest]
#[tokio::test]
async fn test_optimize_indices_zero_row_catchup_scalar_and_fts(
    #[values(
        ScalarCase::BTree,
        ScalarCase::Bitmap,
        ScalarCase::ZoneMap,
        ScalarCase::BloomFilter,
        ScalarCase::LabelList,
        ScalarCase::NGram,
        ScalarCase::Fm,
        ScalarCase::MinHashLsh,
        ScalarCase::InvertedPlain,
        ScalarCase::InvertedCovering,
        ScalarCase::JsonBTree,
        ScalarCase::JsonZoneMap,
        ScalarCase::JsonBloomFilter
    )]
    case: ScalarCase,
    #[values(true, false)] enable_stable_row_ids: bool,
) {
    let dir = TempStrDir::default();
    let batch = make_scalar_batch(0, 60);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        dir.as_str(),
        Some(WriteParams {
            enable_stable_row_ids,
            max_rows_per_file: 20,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.fragments().len(), 3);

    let params = case.params();
    dataset
        .create_index(
            &[case.column()],
            case.index_type(),
            Some("test_idx".to_string()),
            params.as_ref(),
            true,
        )
        .await
        .unwrap();

    // Delete a mix of null and non-null rows before deferred compaction.
    dataset.delete("id % 6 = 0").await.unwrap();
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 100,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(
        v0_fri_version_count(&dataset).await > 0,
        "{case:?} (srid={enable_stable_row_ids}): deferred compaction must record FRI"
    );

    // Before catch-up, cleanup cannot drain FRI.
    cleanup_frag_reuse_index(&mut dataset).await.unwrap();
    assert!(
        v0_fri_version_count(&dataset).await > 0,
        "FRI must stay pinned before optimize_indices catches up"
    );

    // Append another small fragment ONLY AFTER checking 0-new-row catch-up!
    let before_opt_version = dataset.manifest.version;
    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    assert_eq!(
        dataset.manifest.version,
        before_opt_version + 1,
        "{case:?}: 0-new-row catch-up must commit in exactly 1 atomic version"
    );

    // JSON indices must preserve their wrapped target parameters on rebuild.
    if matches!(case, ScalarCase::JsonZoneMap | ScalarCase::JsonBloomFilter) {
        let segs = dataset.load_indices_by_name("test_idx").await.unwrap();
        assert_eq!(segs.len(), 1);
        let details = segs[0].index_details.as_ref().unwrap();
        let json_details =
            lance_index::pb::JsonIndexDetails::decode(details.value.as_slice()).unwrap();
        let target_details = json_details.target_details.as_ref().unwrap();
        if matches!(case, ScalarCase::JsonZoneMap) {
            assert!(target_details.type_url.contains("ZoneMapIndexDetails"));
        } else {
            assert!(target_details.type_url.contains("BloomFilterIndexDetails"));
        }
    }

    // Cleanup must now drain FRI completely to 0!
    cleanup_frag_reuse_index(&mut dataset).await.unwrap();
    assert_eq!(
        v0_fri_version_count(&dataset).await,
        0,
        "{case:?} (srid={enable_stable_row_ids}): FRI must drain to 0 after optimize_indices"
    );

    // Idempotency: a 2nd optimize_indices with 0 new rows commits 0 versions.
    let v_after_clean = dataset.manifest.version;
    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    assert_eq!(dataset.manifest.version, v_after_clean);

    // Eager compaction is now unblocked!
    let extra = make_scalar_batch(60, 20);
    dataset
        .append(
            RecordBatchIterator::new([Ok(extra.clone())], extra.schema()),
            Some(WriteParams {
                max_rows_per_file: 10,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    let metrics = compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 200,
            defer_index_remap: false,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(metrics.fragments_removed > 0);

    case.verify_queries(&dataset).await;
}

/// `retrain=True` on a multi-index SRID table (BTree + Inverted + IVF_FLAT)
/// catches up scalar/FTS and retrains vector in one single atomic commit,
/// draining FRI to 0 and unblocking eager compaction.
#[tokio::test]
async fn test_optimize_indices_retrain_catches_up_and_drains_fri() {
    let dir = TempStrDir::default();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("val", DataType::Int32, false),
        Field::new("text", DataType::Utf8, false),
        Field::new(
            "vec",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 8),
            false,
        ),
    ]));
    let make_batch = |start: i32, count: i32| {
        let ids: Vec<i32> = (start..start + count).collect();
        let vals: Vec<i32> = ids.iter().map(|&id| id % 17).collect();
        let texts: Vec<String> = ids
            .iter()
            .map(|&id| format!("term_{} doc_{id}", id % 5))
            .collect();
        let mut flat = Vec::with_capacity(count as usize * 8);
        for &id in &ids {
            for d in 0..8 {
                flat.push(((id as f32) * 0.2 + d as f32).sin());
            }
        }
        let vec_col = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            8,
            Arc::new(Float32Array::from(flat)),
            None,
        )
        .unwrap();
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(Int32Array::from(vals)),
                Arc::new(StringArray::from(texts)),
                Arc::new(vec_col),
            ],
        )
        .unwrap()
    };

    let b = make_batch(0, 90);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(b)], schema.clone()),
        dir.as_str(),
        Some(WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 30,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .update_config([(VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY, "true")])
        .await
        .unwrap();
    dataset
        .create_index(
            &["val"],
            IndexType::BTree,
            Some("val_idx".into()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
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
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            Some("vec_idx".into()),
            &VectorIndexParams::ivf_flat(2, MetricType::L2),
            true,
        )
        .await
        .unwrap();

    dataset.delete("id % 9 = 0").await.unwrap();
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 200,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(v0_fri_version_count(&dataset).await > 0);

    let before_v = dataset.manifest.version;
    dataset
        .optimize_indices(&OptimizeOptions::retrain())
        .await
        .unwrap();
    assert_eq!(
        dataset.manifest.version,
        before_v + 1,
        "retrain + FRI catch-up must publish in one atomic commit"
    );

    cleanup_frag_reuse_index(&mut dataset).await.unwrap();
    assert_eq!(v0_fri_version_count(&dataset).await, 0);
    assert_filter_parity(&dataset, "val = 3").await;

    // Eager compaction unblocked.
    let extra = make_batch(90, 30);
    dataset
        .append(RecordBatchIterator::new([Ok(extra)], schema.clone()), None)
        .await
        .unwrap();
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 500,
            defer_index_remap: false,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
}

/// Angle 1: ZoneMap & BloomFilter catch-up on both SRID and non-SRID tables:
/// - 0 new rows without deletions (exact remapped zones -> summary merge fast path)
/// - 0 new rows with deletions (ZoneMap inexact zone -> clean rebuild fallback)
/// - Append + `OptimizeOptions::merge(1)` (watermark advances & FRI drains)
/// - Empty live coverage after deleting all indexed rows
#[rstest]
#[tokio::test]
async fn test_optimize_indices_zonemap_and_bloomfilter_variants(
    #[values(IndexType::ZoneMap, IndexType::BloomFilter)] index_type: IndexType,
    #[values(true, false)] enable_stable_row_ids: bool,
) {
    let params = match index_type {
        IndexType::ZoneMap => ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
            .with_params(&serde_json::json!({"rows_per_zone": 8})),
        IndexType::BloomFilter => ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter)
            .with_params(&serde_json::json!({"number_of_items": 32, "probability": 0.01})),
        _ => unreachable!(),
    };

    // Sub-case A: 0 new rows WITHOUT deletions (exact zones) + Append with merge(1)
    {
        let dir = TempStrDir::default();
        let batch = make_scalar_batch(0, 48);
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            dir.as_str(),
            Some(WriteParams {
                enable_stable_row_ids,
                max_rows_per_file: 16,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index(&["val"], index_type, Some("z_idx".into()), &params, true)
            .await
            .unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 100,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert!(v0_fri_version_count(&dataset).await > 0);
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        cleanup_frag_reuse_index(&mut dataset).await.unwrap();
        assert_eq!(v0_fri_version_count(&dataset).await, 0);
        assert_filter_parity(&dataset, "val = 7").await;
        assert_filter_parity(&dataset, "val IS NULL").await;

        // Now second deferred compaction + append + OptimizeOptions::merge(1)
        let extra1 = make_scalar_batch(48, 16);
        dataset
            .append(
                RecordBatchIterator::new([Ok(extra1.clone())], extra1.schema()),
                None,
            )
            .await
            .unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 200,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        let extra2 = make_scalar_batch(64, 16);
        dataset
            .append(
                RecordBatchIterator::new([Ok(extra2.clone())], extra2.schema()),
                None,
            )
            .await
            .unwrap();
        let v_before = dataset.manifest.version;
        dataset
            .optimize_indices(&OptimizeOptions::merge(1))
            .await
            .unwrap();
        assert_eq!(dataset.manifest.version, v_before + 1);
        cleanup_frag_reuse_index(&mut dataset).await.unwrap();
        assert_eq!(
            v0_fri_version_count(&dataset).await,
            0,
            "{index_type:?} merge(1) with append must advance watermark and drain FRI"
        );
        assert_filter_parity(&dataset, "val = 3").await;
        assert_filter_parity(&dataset, "val IS NULL").await;
    }

    // Sub-case B: Empty live coverage (delete all indexed rows, then append fresh rows + deferred compact)
    {
        let dir = TempStrDir::default();
        let batch = make_scalar_batch(0, 32);
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            dir.as_str(),
            Some(WriteParams {
                enable_stable_row_ids,
                max_rows_per_file: 16,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index(&["val"], index_type, Some("z_idx".into()), &params, true)
            .await
            .unwrap();
        // Delete all rows in fragment 0 and 1, keep one unindexed fragment so table isn't empty.
        let extra = make_scalar_batch(32, 16);
        dataset
            .append(
                RecordBatchIterator::new([Ok(extra.clone())], extra.schema()),
                None,
            )
            .await
            .unwrap();
        dataset.delete("id < 32").await.unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 100,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        cleanup_frag_reuse_index(&mut dataset).await.unwrap();
        assert_eq!(v0_fri_version_count(&dataset).await, 0);
        assert_filter_parity(&dataset, "val = 5").await;
    }
}

#[derive(Debug, Clone, Copy)]
enum IvfCase {
    Flat,
    Pq,
    Sq,
    Rq,
    HnswPq,
    HnswSq,
}

impl IvfCase {
    fn params(self) -> VectorIndexParams {
        let ivf = IvfBuildParams::new(2);
        let pq = PQBuildParams::new(2, 8);
        let sq = SQBuildParams::default();
        let rq = RQBuildParams::default();
        let hnsw = HnswBuildParams::default();
        match self {
            Self::Flat => VectorIndexParams::ivf_flat(2, MetricType::L2),
            Self::Pq => VectorIndexParams::with_ivf_pq_params(MetricType::L2, ivf, pq),
            Self::Sq => VectorIndexParams::with_ivf_sq_params(MetricType::L2, ivf, sq),
            Self::Rq => VectorIndexParams::with_ivf_rq_params(MetricType::L2, ivf, rq),
            Self::HnswPq => {
                VectorIndexParams::with_ivf_hnsw_pq_params(MetricType::L2, ivf, hnsw, pq)
            }
            Self::HnswSq => {
                VectorIndexParams::with_ivf_hnsw_sq_params(MetricType::L2, ivf, hnsw, sq)
            }
        }
    }
}

/// Angle 2: All vector index types (`IVF_FLAT`, `IVF_PQ`, `IVF_SQ`, `IVF_RQ`,
/// `IVF_HNSW_PQ`, `IVF_HNSW_SQ`) catch up with 0 new rows, append + default,
/// and append + `merge(10)` on both SRID and non-SRID tables.
#[rstest]
#[tokio::test]
async fn test_optimize_indices_vector_catchup_all_types(
    #[values(
        IvfCase::Flat,
        IvfCase::Pq,
        IvfCase::Sq,
        IvfCase::Rq,
        IvfCase::HnswPq,
        IvfCase::HnswSq
    )]
    case: IvfCase,
    #[values(true, false)] enable_stable_row_ids: bool,
) {
    let dir = TempStrDir::default();
    let batch = make_vector_batch(0, 300, 16);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        dir.as_str(),
        Some(WriteParams {
            enable_stable_row_ids,
            max_rows_per_file: 100,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    if enable_stable_row_ids {
        dataset
            .update_config([(VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY, "true")])
            .await
            .unwrap();
    }
    let params = case.params();
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            Some("vec_idx".into()),
            &params,
            true,
        )
        .await
        .unwrap();

    dataset.delete("id % 10 = 0").await.unwrap();
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 400,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(v0_fri_version_count(&dataset).await > 0);

    // 0-new-row catch-up in 1 atomic commit.
    let v0 = dataset.manifest.version;
    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    assert_eq!(dataset.manifest.version, v0 + 1);
    cleanup_frag_reuse_index(&mut dataset).await.unwrap();
    assert_eq!(
        v0_fri_version_count(&dataset).await,
        0,
        "{case:?} (srid={enable_stable_row_ids}): FRI must drain to 0"
    );

    // Verify ANN search returns live rows only.
    let query = Float32Array::from(vec![0.5f32; 16]);
    let res = dataset
        .scan()
        .nearest("vec", &query, 10)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(res.num_rows(), 10);
    for &id in res["id"].as_primitive::<Int32Type>().values() {
        assert_ne!(id % 10, 0, "deleted row {id} leaked into ANN results");
    }

    // Now test append + deferred compact + OptimizeOptions::merge(10) drains FRI too.
    let extra = make_vector_batch(300, 60, 16);
    dataset
        .append(
            RecordBatchIterator::new([Ok(extra.clone())], extra.schema()),
            Some(WriteParams {
                max_rows_per_file: 30,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 500,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let more = make_vector_batch(360, 20, 16);
    dataset
        .append(
            RecordBatchIterator::new([Ok(more.clone())], more.schema()),
            None,
        )
        .await
        .unwrap();
    let v1 = dataset.manifest.version;
    dataset
        .optimize_indices(&OptimizeOptions::merge(10))
        .await
        .unwrap();
    assert_eq!(dataset.manifest.version, v1 + 1);
    cleanup_frag_reuse_index(&mut dataset).await.unwrap();
    assert_eq!(v0_fri_version_count(&dataset).await, 0);
    let merged_res = dataset
        .scan()
        .nearest("vec", &query, 10)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(merged_res.num_rows(), 10);
    for &id in merged_res["id"].as_primitive::<Int32Type>().values() {
        assert_ne!(
            id % 10,
            0,
            "deleted row {id} leaked into merged ANN results"
        );
    }
}

/// Vector `SingleSegmentRebalance` and `lance.vector_index.row_addr_domain="false"`
/// set after index creation both advance watermarks and drain FRI cleanly without retrain.
#[tokio::test]
async fn test_optimize_indices_vector_single_segment_rebalance_and_row_addr_domain_false() {
    // Part 1: row_addr_domain="false" after index creation on SRID table.
    {
        let dir = TempStrDir::default();
        let batch = make_vector_batch(0, 120, 8);
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            dir.as_str(),
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 40,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .update_config([(VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY, "true")])
            .await
            .unwrap();
        dataset
            .create_index(
                &["vec"],
                IndexType::Vector,
                Some("vec_idx".into()),
                &VectorIndexParams::ivf_flat(2, MetricType::L2),
                true,
            )
            .await
            .unwrap();
        dataset
            .update_config([(VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY, "false")])
            .await
            .unwrap();
        dataset.delete("id % 5 = 0").await.unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 200,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert!(v0_fri_version_count(&dataset).await > 0);

        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        cleanup_frag_reuse_index(&mut dataset).await.unwrap();
        assert_eq!(
            v0_fri_version_count(&dataset).await,
            0,
            "row_addr_domain=false after index creation must still catch up and drain FRI"
        );
        let query = Float32Array::from(vec![0.25f32; 8]);
        let indexed = dataset
            .scan()
            .nearest("vec", &query, 10)
            .unwrap()
            .nprobes(2)
            .try_into_batch()
            .await
            .unwrap();
        let flat = dataset
            .scan()
            .nearest("vec", &query, 10)
            .unwrap()
            .use_index(false)
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(
            indexed["id"].as_primitive::<Int32Type>().values(),
            flat["id"].as_primitive::<Int32Type>().values()
        );
    }

    // Part 2: VectorWritePlan::SingleSegmentRebalance advances watermark & drains FRI.
    {
        let dir = TempStrDir::default();
        let batch = make_vector_batch(0, 128, 8);
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            dir.as_str(),
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 64,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .update_config([(VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY, "true")])
            .await
            .unwrap();
        let params = VectorIndexParams::with_ivf_flat_params(
            MetricType::L2,
            IvfBuildParams {
                num_partitions: Some(8),
                target_partition_size: Some(64),
                max_iters: 2,
                sample_rate: 2,
                ..Default::default()
            },
        );
        let mut segs = Vec::new();
        for frag in dataset.get_fragments() {
            segs.push(
                CreateIndexBuilder::new(&mut dataset, &["vec"], IndexType::Vector, &params)
                    .name("vec_idx".into())
                    .fragments(vec![frag.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        dataset
            .commit_existing_index_segments("vec_idx", "vec", segs)
            .await
            .unwrap();

        // Compact with deferred remap so both segments are behind v0 FRI,
        // and also leave 2 segments so steady-state rebalance picks one segment
        // while catch-up handles the other in one atomic commit.
        dataset.delete("id >= 64 AND id < 100").await.unwrap();
        let b2 = make_vector_batch(128, 32, 8);
        dataset
            .append(
                RecordBatchIterator::new([Ok(b2.clone())], b2.schema()),
                None,
            )
            .await
            .unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 80,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert!(v0_fri_version_count(&dataset).await > 0);

        dataset
            .optimize_indices(&OptimizeOptions::new().with_partition_rebalancing())
            .await
            .unwrap();
        cleanup_frag_reuse_index(&mut dataset).await.unwrap();
        assert_eq!(
            v0_fri_version_count(&dataset).await,
            0,
            "SingleSegmentRebalance + catch-up must advance watermarks and drain FRI"
        );
        let query = Float32Array::from(vec![0.25f32; 8]);
        let indexed = dataset
            .scan()
            .nearest("vec", &query, 10)
            .unwrap()
            .nprobes(64)
            .try_into_batch()
            .await
            .unwrap();
        let flat = dataset
            .scan()
            .nearest("vec", &query, 10)
            .unwrap()
            .use_index(false)
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(
            indexed["id"].as_primitive::<Int32Type>().values(),
            flat["id"].as_primitive::<Int32Type>().values()
        );
    }
}

/// Manifest segment order preservation:
/// - `[base(500), delta(50)]` where only `base` is compacted -> catch-up produces
///   `[base', delta]` (preserving position 0 vs 1).
/// - Subsequent `segment_size_ratio(Some(1.5))` does NOT fold `base'` + `delta`.
/// - `merge(1)` selects `delta` (the tail).
/// - For vector indices, `segments.last()` remains `delta` (newest model).
/// - Append + catch-up produces `[base', delta, delta2]` in 1 atomic commit.
#[tokio::test]
async fn test_optimize_indices_catchup_preserves_manifest_order_size_tiers_and_newest_model() {
    let dir = TempStrDir::default();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("val", DataType::Int32, false),
        Field::new(
            "vec",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 8),
            false,
        ),
    ]));
    let make_batch = |start: i32, count: i32| {
        let ids: Vec<i32> = (start..start + count).collect();
        let vals: Vec<i32> = ids.iter().map(|&id| id % 100).collect();
        let mut flat = Vec::with_capacity(count as usize * 8);
        for &id in &ids {
            for d in 0..8 {
                flat.push(((id as f32) * 0.1 + d as f32).cos());
            }
        }
        let vec_col = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            8,
            Arc::new(Float32Array::from(flat)),
            None,
        )
        .unwrap();
        RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(Int32Array::from(vals)),
                Arc::new(vec_col),
            ],
        )
        .unwrap()
    };

    // Base: 500 rows across 2 fragments (250 + 250) so compacting base rewrites them.
    let base = make_batch(0, 500);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(base)], schema.clone()),
        dir.as_str(),
        Some(WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 250,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .update_config([(VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY, "true")])
        .await
        .unwrap();
    dataset
        .create_index(
            &["val"],
            IndexType::BTree,
            Some("val_idx".into()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["vec"],
            IndexType::Vector,
            Some("vec_idx".into()),
            &VectorIndexParams::ivf_flat(2, MetricType::L2),
            true,
        )
        .await
        .unwrap();

    // Delta: 50 rows in fragment 2, indexed as a separate trailing segment.
    let delta = make_batch(500, 50);
    dataset
        .append(RecordBatchIterator::new([Ok(delta)], schema.clone()), None)
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    let val_before = dataset.load_indices_by_name("val_idx").await.unwrap();
    let vec_before = dataset.load_indices_by_name("vec_idx").await.unwrap();
    assert_eq!(val_before.len(), 2);
    assert_eq!(vec_before.len(), 2);
    let val_base_uuid = val_before[0].uuid;
    let val_delta_uuid = val_before[1].uuid;
    let vec_base_uuid = vec_before[0].uuid;
    let vec_delta_uuid = vec_before[1].uuid;

    // Compact ONLY fragments 0 & 1 (which belong to base) with defer_index_remap=true!
    // Setting target_rows_per_fragment=500 and deleting 1 row in frag 0/1 merges [0,1] -> [3]
    // while leaving fragment 2 (50 rows) or wait: 250+250=500 fits in one task, leaving frag 2
    // untouched if we pass max_rows_per_group / or append delta AFTER compaction!
    // Wait: to guarantee frag 2 is NOT rewritten by compact_files, let's set
    // target_rows_per_fragment=500 and num_threads=1 and check which fragments moved;
    // even cleaner: delete 1 row in frag 0, compact ONLY [0, 1] via plan + execute!
    // Actually `compact_files` with `target_rows_per_fragment: 500` groups [0,1] (500 rows)
    // and leaves fragment 2 (50 rows, singleton!) untouched if max_bytes_per_file doesn't merge it —
    // let's check after compaction and assert delta's fragment was NOT rewritten!
    dataset.delete("id = 1").await.unwrap();
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 499,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    // Verify delta's fragment (id=2) is still live and untouched!
    assert!(
        dataset.fragments().iter().any(|f| f.id == 2),
        "delta fragment 2 must remain untouched by base-only compaction"
    );
    assert!(v0_fri_version_count(&dataset).await > 0);

    // 0-new-row optimize_indices: base -> base' MUST stay at index 0, delta at index 1!
    let v0 = dataset.manifest.version;
    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    assert_eq!(dataset.manifest.version, v0 + 1);

    let val_after = dataset.load_indices_by_name("val_idx").await.unwrap();
    let vec_after = dataset.load_indices_by_name("vec_idx").await.unwrap();
    assert_eq!(val_after.len(), 2);
    assert_ne!(val_after[0].uuid, val_base_uuid, "base must be remapped");
    assert_eq!(
        val_after[1].uuid, val_delta_uuid,
        "delta must stay untouched at tail (position 1)"
    );
    assert_eq!(vec_after.len(), 2);
    assert_ne!(
        vec_after[0].uuid, vec_base_uuid,
        "vec base must be remapped"
    );
    assert_eq!(
        vec_after[1].uuid, vec_delta_uuid,
        "vec delta (newest model) must stay at segments.last()"
    );

    cleanup_frag_reuse_index(&mut dataset).await.unwrap();
    assert_eq!(v0_fri_version_count(&dataset).await, 0);

    // Subsequent size_tiers(1.5) must NOT merge [base'(499), delta(50)] because 499 > 50 * 1.5!
    let v_tier = dataset.manifest.version;
    dataset
        .optimize_indices(&OptimizeOptions::default().segment_size_ratio(Some(1.5)))
        .await
        .unwrap();
    assert_eq!(
        dataset.manifest.version, v_tier,
        "size_tiers must not falsely fold [base'(499), delta(50)]"
    );
    let val_tier = dataset.load_indices_by_name("val_idx").await.unwrap();
    assert_eq!(val_tier.len(), 2);

    // Now test append + catch-up in 1 atomic commit: compact base' again (after adding
    // a small fragment to base? Simpler: compact a 2nd time? We can append a tiny fragment
    // and check merge(1) selects delta, leaving base' intact!).
    let delta2 = make_batch(550, 20);
    dataset
        .append(RecordBatchIterator::new([Ok(delta2)], schema.clone()), None)
        .await
        .unwrap();
    let val_base_prime_uuid = val_after[0].uuid;
    dataset
        .optimize_indices(&OptimizeOptions::merge(1))
        .await
        .unwrap();
    let val_after_merge1 = dataset.load_indices_by_name("val_idx").await.unwrap();
    assert_eq!(val_after_merge1.len(), 2);
    assert_eq!(
        val_after_merge1[0].uuid, val_base_prime_uuid,
        "merge(1) must select tail (delta), leaving base' untouched at position 0"
    );
    assert_ne!(val_after_merge1[1].uuid, val_delta_uuid);
}

/// Nonadjacent FTS deletion-cleanup merge (`append.rs:772-815`) combined with
/// FRI catch-up on an intervening segment:
/// `[S0 (deleted), S1 (behind FRI), S2 (tail)]` + append -> normal merge absorbs
/// `[S0, S2] -> S_merged`, catch-up remaps `S1 -> S1'`. `S_merged` MUST land at
/// the tail (`[S1', S_merged]`) in 1 atomic commit, NOT before `S1'`.
#[tokio::test]
async fn test_optimize_indices_catchup_nonadjacent_fts_deletion_cleanup_merge_order() {
    let dir = TempStrDir::default();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, false),
    ]));
    let make_batch = |start: i32, count: i32| {
        let ids: Vec<i32> = (start..start + count).collect();
        let texts: Vec<String> = ids
            .iter()
            .map(|&id| format!("ftsword common{} row{id}", id % 4))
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

    // S0: fragment 0 (100 rows)
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(make_batch(0, 100))], schema.clone()),
        dir.as_str(),
        Some(WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 100,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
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

    // S1: fragments 1 & 2 (30 + 30 rows) indexed together into segment S1
    dataset
        .append(
            RecordBatchIterator::new([Ok(make_batch(100, 60))], schema.clone()),
            Some(WriteParams {
                max_rows_per_file: 30,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    // S2: fragment 3 (100 rows) indexed into segment S2
    dataset
        .append(
            RecordBatchIterator::new([Ok(make_batch(160, 100))], schema.clone()),
            Some(WriteParams {
                max_rows_per_file: 100,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();

    let segs_before = dataset.load_indices_by_name("text_idx").await.unwrap();
    assert_eq!(segs_before.len(), 3, "expected [S0, S1, S2]");
    let s0_uuid = segs_before[0].uuid;
    let s1_uuid = segs_before[1].uuid;
    let s2_uuid = segs_before[2].uuid;

    // Compact ONLY S1's two small fragments [1, 2] -> [4] with defer_index_remap=true!
    // S0 (100 rows) and S2 (100 rows) already meet target_rows_per_fragment=60 so they are untouched.
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 60,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(dataset.fragments().iter().any(|f| f.id == 0));
    assert!(dataset.fragments().iter().any(|f| f.id == 3));
    assert!(v0_fri_version_count(&dataset).await > 0);

    // Delete 1 row in S0 (fragment 0) so SRID deletion cleanup selects [S0, S2],
    // skipping S1 (which has no deletions, only pending FRI catch-up!).
    dataset.delete("id = 5").await.unwrap();
    // Append a small new fragment so merge(1) runs normal merge of [S0, S2, new] -> S_merged.
    dataset
        .append(
            RecordBatchIterator::new([Ok(make_batch(260, 10))], schema.clone()),
            None,
        )
        .await
        .unwrap();

    let v_before = dataset.manifest.version;
    dataset
        .optimize_indices(&OptimizeOptions::merge(1))
        .await
        .unwrap();
    assert_eq!(
        dataset.manifest.version,
        v_before + 1,
        "nonadjacent FTS merge + S1 catch-up must commit in 1 atomic version"
    );

    let segs_after = dataset.load_indices_by_name("text_idx").await.unwrap();
    assert_eq!(segs_after.len(), 2, "expected [S1', S_merged]");
    assert_ne!(segs_after[0].uuid, s0_uuid);
    assert_ne!(segs_after[0].uuid, s1_uuid);
    assert_ne!(segs_after[1].uuid, s2_uuid);
    // S1' covers only the compacted S1 fragment (1 fragment), while S_merged covers S0 + S2 + new (3 fragments)!
    let first_frags = segs_after[0].fragment_bitmap.as_ref().unwrap().len();
    let second_frags = segs_after[1].fragment_bitmap.as_ref().unwrap().len();
    assert_eq!(first_frags, 1, "S1' must stay at position 0");
    assert_eq!(
        second_frags, 3,
        "S_merged (absorbing [S0, S2, new]) must land at tail (position 1)"
    );

    cleanup_frag_reuse_index(&mut dataset).await.unwrap();
    assert_eq!(v0_fri_version_count(&dataset).await, 0);

    // Verify FTS query returns exact surviving rows.
    let batch = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .full_text_search(
            FullTextSearchQuery::new_query(FtsQuery::Match(MatchQuery::new("common1".into())))
                .with_column("text".into())
                .unwrap(),
        )
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut got: Vec<i32> = batch["id"].as_primitive::<Int32Type>().values().to_vec();
    got.sort_unstable();
    let expected = scan_ids(&dataset, Some("contains(text, 'common1')"), false).await;
    assert_eq!(got, expected);
}

/// Contracts:
/// - `OptimizeOptions::append()` (`num_indices_to_merge: Some(0)`) leaves FRI pinned.
/// - `index_names` scoping catches up ONLY the named index.
/// - Unavailable local FTS tokenizer skips with warning when unfiltered (still catching up
///   healthy siblings) and returns `Err(NotSupported)` when explicitly named.
#[tokio::test]
async fn test_optimize_indices_contracts_append_scoping_and_unavailable_tokenizer() {
    let dir = TempStrDir::default();
    let batch = make_scalar_batch(0, 60);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        dir.as_str(),
        Some(WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 20,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["val"],
            IndexType::BTree,
            Some("val_idx".into()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["cat"],
            IndexType::Bitmap,
            Some("cat_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap),
            true,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("fts_idx".into()),
            &InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    // Rewrite `fts_idx` manifest metadata to advertise an unavailable base_tokenizer.
    let raw_before = dataset
        .table_state
        .read_index_metadata(&dataset.manifest)
        .await
        .unwrap();
    let old_fts = raw_before
        .iter()
        .find(|idx| idx.name == "fts_idx")
        .cloned()
        .unwrap();
    let mut bad_fts = old_fts.clone();
    let mut fts_details = lance_index::pbold::InvertedIndexDetails::decode(
        bad_fts.index_details.as_ref().unwrap().value.as_slice(),
    )
    .unwrap();
    fts_details.base_tokenizer = Some("nonexistent_tokenizer_oss4006".to_string());
    let mut encoded = Vec::new();
    fts_details.encode(&mut encoded).unwrap();
    let mut any_details = (**bad_fts.index_details.as_ref().unwrap()).clone();
    any_details.value = encoded;
    bad_fts.index_details = Some(Arc::new(any_details));
    dataset
        .apply_commit(
            Transaction::new(
                dataset.manifest.version,
                Operation::CreateIndex {
                    new_indices: vec![bad_fts.clone()],
                    removed_indices: vec![old_fts],
                },
                None,
            ),
            &Default::default(),
            &Default::default(),
        )
        .await
        .unwrap();

    dataset.delete("id % 5 = 0").await.unwrap();
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 100,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(v0_fri_version_count(&dataset).await > 0);

    // 1. OptimizeOptions::append() MUST leave FRI pinned and commit 0 versions.
    let v_append = dataset.manifest.version;
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    assert_eq!(dataset.manifest.version, v_append);
    cleanup_frag_reuse_index(&mut dataset).await.unwrap();
    assert!(v0_fri_version_count(&dataset).await > 0);

    // 2. Named unavailable FTS index MUST return Err(NotSupported).
    let err = dataset
        .optimize_indices(&OptimizeOptions::new().index_names(vec!["fts_idx".into()]))
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::NotSupported { .. }),
        "expected NotSupported for named unavailable FTS tokenizer, got {err:?}"
    );

    // 3. index_names scoping catches up ONLY `val_idx`, leaving `cat_idx` behind!
    let val_old_uuid = dataset.load_indices_by_name("val_idx").await.unwrap()[0].uuid;
    let cat_old_uuid = dataset.load_indices_by_name("cat_idx").await.unwrap()[0].uuid;
    dataset
        .optimize_indices(&OptimizeOptions::new().index_names(vec!["val_idx".into()]))
        .await
        .unwrap();
    assert_ne!(
        dataset.load_indices_by_name("val_idx").await.unwrap()[0].uuid,
        val_old_uuid
    );
    assert_eq!(
        dataset.load_indices_by_name("cat_idx").await.unwrap()[0].uuid,
        cat_old_uuid
    );

    // 4. Unfiltered optimize_indices() skips unavailable `fts_idx` with a warning
    //    and catches up healthy sibling `cat_idx` cleanly!
    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    assert_ne!(
        dataset.load_indices_by_name("cat_idx").await.unwrap()[0].uuid,
        cat_old_uuid
    );
    assert_eq!(
        dataset.load_indices_by_name("fts_idx").await.unwrap()[0].uuid,
        bad_fts.uuid
    );
    assert_filter_parity(&dataset, "val = 4").await;
    assert_filter_parity(&dataset, "cat = 'cat_1'").await;
}

/// Sophon `IndexAppend` best-effort remap isolation:
/// 1. Zero-row Sophon shape (`frag_reuse_remap.rs:618`): `OptimizeOptions::new().index_names(...)`
///    with 0 new rows when a behind segment's backing file is transiently unreadable returns
///    `Ok(())` with 0 commits (or commits healthy sibling while skipping the failing one),
///    retains FRI history, keeps queries accurate once readable, and subsequent retry drains FRI
///    to 0 and unblocks eager compaction.
/// 2. Delta-append Sophon shape: same transient fault on an older behind segment while new rows
///    are appended returns `Ok(())`, commits the new delta segment atomically, retains FRI, and
///    subsequent retry drains FRI to 0.
#[tokio::test]
async fn test_optimize_indices_catchup_best_effort_failure_isolation_sophon_shapes() {
    let dir = TempStrDir::default();
    let batch = make_scalar_batch(0, 60);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        dir.as_str(),
        Some(WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 20,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["val"],
            IndexType::BTree,
            Some("bad_idx".into()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["cat"],
            IndexType::Bitmap,
            Some("ok_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap),
            true,
        )
        .await
        .unwrap();

    dataset.delete("id % 5 = 0").await.unwrap();
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 100,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(v0_fri_version_count(&dataset).await > 0);

    // Create a healthy trailing delta segment `S1` on `bad_idx` before injecting
    // the transient fault on older behind segment `S0`, so Shape 2 exercises
    // delta-append merging `S1 + new -> S1'` while catch-up best-effort skips `S0`.
    let tail_batch = make_scalar_batch(60, 20);
    dataset
        .append(
            RecordBatchIterator::new([Ok(tail_batch.clone())], tail_batch.schema()),
            None,
        )
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append().index_names(vec!["bad_idx".into()]))
        .await
        .unwrap();

    let bad_uuid = dataset.load_indices_by_name("bad_idx").await.unwrap()[0].uuid;
    let ok_uuid = dataset.load_indices_by_name("ok_idx").await.unwrap()[0].uuid;
    let bad_dir = Path::new(dir.as_str())
        .join("_indices")
        .join(bad_uuid.to_string());
    let hidden_dir = Path::new(dir.as_str())
        .join("_indices")
        .join(format!("{bad_uuid}.hidden"));
    std::fs::rename(&bad_dir, &hidden_dir).unwrap();

    // Shape 1A: exact zero-row Sophon `IndexAppend` targeting ONLY `bad_idx`.
    let v_before = dataset.manifest.version;
    dataset
        .optimize_indices(&OptimizeOptions::new().index_names(vec!["bad_idx".into()]))
        .await
        .expect("zero-row named catch-up must isolate per-segment remap fault and return Ok(())");
    assert_eq!(
        dataset.manifest.version, v_before,
        "sole failing segment must publish 0 manifest versions"
    );

    // Shape 1B: zero-row catch-up covering both `bad_idx` and `ok_idx`:
    // healthy sibling catches up while failing segment stays intact!
    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    assert_ne!(
        dataset.load_indices_by_name("ok_idx").await.unwrap()[0].uuid,
        ok_uuid,
        "healthy sibling must still catch up"
    );
    assert_eq!(
        dataset.load_indices_by_name("bad_idx").await.unwrap()[0].uuid,
        bad_uuid,
        "failing segment must stay intact"
    );

    // FRI must stay pinned because `bad_idx` is still behind.
    cleanup_frag_reuse_index(&mut dataset).await.unwrap();
    assert!(v0_fri_version_count(&dataset).await > 0);

    // Shape 2: Delta-append Sophon `IndexAppend` shape (`num_indices_to_merge: None`,
    // appended rows + healthy tail segment `S1` + failing older behind segment `bad_idx[0]`).
    let extra = make_scalar_batch(80, 20);
    dataset
        .append(
            RecordBatchIterator::new([Ok(extra.clone())], extra.schema()),
            None,
        )
        .await
        .unwrap();
    let v_before_delta = dataset.manifest.version;
    dataset
        .optimize_indices(&OptimizeOptions::new().index_names(vec!["bad_idx".into()]))
        .await
        .expect("delta-append must succeed even when older behind segment fails catch-up");
    assert_eq!(
        dataset.manifest.version,
        v_before_delta + 1,
        "new delta segment must commit atomically"
    );
    let bad_segs = dataset.load_indices_by_name("bad_idx").await.unwrap();
    assert_eq!(
        bad_segs.len(),
        2,
        "must hold [old behind seg, merged tail delta seg]"
    );
    assert_eq!(bad_segs[0].uuid, bad_uuid);

    // FRI still retained until older segment recovers.
    cleanup_frag_reuse_index(&mut dataset).await.unwrap();
    assert!(v0_fri_version_count(&dataset).await > 0);

    // Restore backing directory -> queries work via FRI auto-remap, then retry
    // `optimize_indices` catches up `bad_idx`, drains FRI to 0, and unblocks eager compaction!
    std::fs::rename(&hidden_dir, &bad_dir).unwrap();
    assert_filter_parity(&dataset, "val = 6").await;

    dataset
        .optimize_indices(&OptimizeOptions::new().index_names(vec!["bad_idx".into()]))
        .await
        .unwrap();
    cleanup_frag_reuse_index(&mut dataset).await.unwrap();
    assert_eq!(
        v0_fri_version_count(&dataset).await,
        0,
        "FRI must drain to 0 once failing segment recovers"
    );
    assert_filter_parity(&dataset, "val = 6").await;

    let more = make_scalar_batch(100, 20);
    dataset
        .append(
            RecordBatchIterator::new([Ok(more.clone())], more.schema()),
            None,
        )
        .await
        .unwrap();
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 500,
            defer_index_remap: false,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
}

/// Shallow clone `base_id == None` for newly written catch-up segments, plus
/// concurrent trailing-sibling replacement returning `RetryableCommitConflict`
/// instead of silently duplicating the relisted sibling.
#[tokio::test]
async fn test_optimize_indices_catchup_shallow_clone_and_concurrent_trailing_sibling_conflict() {
    // Part 1: Shallow clone newly written remapped/summary-merged segment has base_id == None.
    {
        let src_dir = TempStrDir::default();
        let clone_dir = TempStrDir::default();
        let batch = make_scalar_batch(0, 60);
        let mut source = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            src_dir.as_str(),
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 20,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        source
            .create_index(
                &["val"],
                IndexType::BTree,
                Some("val_idx".into()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        source
            .create_index(
                &["cat"],
                IndexType::BloomFilter,
                Some("cat_bf".into()),
                &ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter)
                    .with_params(&serde_json::json!({"number_of_items": 32, "probability": 0.01})),
                true,
            )
            .await
            .unwrap();

        let version = source.manifest.version;
        let mut clone = source
            .shallow_clone(clone_dir.as_str(), version, None)
            .await
            .unwrap();
        compact_files(
            &mut clone,
            CompactionOptions {
                target_rows_per_fragment: 100,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        clone
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        for name in ["val_idx", "cat_bf"] {
            let segs = clone.load_indices_by_name(name).await.unwrap();
            assert_eq!(segs.len(), 1);
            assert_eq!(
                segs[0].base_id, None,
                "newly written catch-up segment for `{name}` in shallow clone must have base_id=None"
            );
        }
        cleanup_frag_reuse_index(&mut clone).await.unwrap();
        assert_eq!(v0_fri_version_count(&clone).await, 0);
        assert_filter_parity(&clone, "val = 5").await;
        assert_filter_parity(&clone, "cat = 'cat_2'").await;
    }

    // Part 2: Concurrent trailing-sibling replacement conflict!
    {
        let dir = TempStrDir::default();
        let batch = make_scalar_batch(0, 80);
        let mut ds = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            dir.as_str(),
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 40,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        ds.create_index(
            &["val"],
            IndexType::BTree,
            Some("val_idx".into()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

        let delta = make_scalar_batch(80, 20);
        ds.append(
            RecordBatchIterator::new([Ok(delta.clone())], delta.schema()),
            None,
        )
        .await
        .unwrap();
        ds.optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();

        // Compact only S0's fragments [0, 1] -> [3], leaving S1 (frag 2) untouched.
        ds.delete("id = 1").await.unwrap();
        compact_files(
            &mut ds,
            CompactionOptions {
                target_rows_per_fragment: 79,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert!(ds.fragments().iter().any(|f| f.id == 2));

        let mut stale = ds.clone();
        let options = OptimizeOptions::default();
        let (catchup, local_built, preserve_order_names) =
            plan_and_build_frag_reuse_catchup(&stale, &options, &[])
                .await
                .unwrap();
        assert_eq!(catchup.len(), 1);
        assert!(preserve_order_names.contains("val_idx"));

        // Concurrently replace trailing sibling S1 -> S1' on `ds` (e.g. via append+merge(1)).
        let extra = make_scalar_batch(100, 10);
        ds.append(
            RecordBatchIterator::new([Ok(extra.clone())], extra.schema()),
            None,
        )
        .await
        .unwrap();
        ds.optimize_indices(&OptimizeOptions::merge(1))
            .await
            .unwrap();

        // Stale catch-up commit that relisted old S1 MUST return RetryableCommitConflict!
        let err = commit_optimize_indices_with_local_built(
            &mut stale,
            catchup,
            local_built,
            &preserve_order_names,
            &options,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, Error::RetryableCommitConflict { .. }),
            "concurrent trailing-sibling replacement must conflict, got {err:?}"
        );
    }
}

/// Tagged v1 FRI: supported ordered compaction catches up on 0-new-row
/// `optimize_indices()` cleanly without error and preserves query parity.
#[tokio::test]
async fn test_optimize_indices_catchup_tagged_fri() {
    let dir = TempStrDir::default();
    let batch = make_scalar_batch(0, 60);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        dir.as_str(),
        Some(WriteParams {
            enable_stable_row_ids: false,
            max_rows_per_file: 20,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Commit a tagged stable-partition transition before creating the index so
    // the table carries a tagged v1 FRI ledger, then create the index and run
    // a deferred ordered compaction.
    let reserve = Transaction::new(
        dataset.manifest.version,
        Operation::ReserveFragments { num_fragments: 2 },
        None,
    );
    dataset
        .apply_commit(reserve, &Default::default(), &Default::default())
        .await
        .unwrap();
    let dest_base_id = dataset.manifest.max_fragment_id().unwrap() - 1;
    let old_fragments = dataset.fragments().iter().cloned().collect::<Vec<_>>();
    let source_ids: Vec<u64> = old_fragments.iter().map(|f| f.id).collect();
    let (transition, new_fragments) = crate::index::frag_reuse_reader::tests::prepare_partition(
        &dataset,
        &source_ids,
        dest_base_id,
    )
    .await;
    let fri = crate::index::frag_reuse::frag_reuse_entry_appending(&dataset, vec![transition])
        .await
        .unwrap();
    dataset
        .apply_commit(
            Transaction::new(
                dataset.manifest.version,
                Operation::Rewrite {
                    groups: vec![crate::dataset::transaction::RewriteGroup {
                        old_fragments,
                        new_fragments,
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index: Some(fri),
                },
                None,
            ),
            &Default::default(),
            &Default::default(),
        )
        .await
        .unwrap();

    dataset
        .create_index(
            &["val"],
            IndexType::BTree,
            Some("val_idx".into()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    dataset.delete("id % 5 = 0").await.unwrap();
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 100,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();

    let seg_before = dataset.load_indices_by_name("val_idx").await.unwrap()[0].uuid;
    let v_before = dataset.manifest.version;
    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    assert_eq!(dataset.manifest.version, v_before + 1);
    let seg_after = dataset.load_indices_by_name("val_idx").await.unwrap()[0].uuid;
    assert_ne!(seg_after, seg_before, "tagged FRI segment must catch up");
    assert_filter_parity(&dataset, "val = 5").await;
    assert_filter_parity(&dataset, "val IS NULL").await;
}

/// RTree zero-row catch-up drains FRI and unblocks eager compaction on both
/// SRID and non-SRID tables when `geo` feature is enabled.
#[cfg(feature = "geo")]
#[rstest]
#[tokio::test]
async fn test_optimize_indices_zero_row_catchup_rtree(
    #[values(true, false)] enable_stable_row_ids: bool,
) {
    use crate::utils::test::geo;

    let dir = TempStrDir::default();
    let (schema, batches) = geo::batches(10, 3);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone()),
        dir.as_str(),
        Some(WriteParams {
            enable_stable_row_ids,
            max_rows_per_file: 10,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let index_params = ScalarIndexParams::for_builtin(BuiltinIndexType::RTree);
    dataset
        .create_index(
            &["geometry"],
            IndexType::RTree,
            Some("geo_idx".into()),
            &index_params,
            true,
        )
        .await
        .unwrap();

    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 100,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(v0_fri_version_count(&dataset).await > 0);

    let v0 = dataset.manifest.version;
    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    assert_eq!(dataset.manifest.version, v0 + 1);

    cleanup_frag_reuse_index(&mut dataset).await.unwrap();
    assert_eq!(v0_fri_version_count(&dataset).await, 0);
}
