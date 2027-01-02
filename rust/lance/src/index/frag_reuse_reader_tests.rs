// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::tests::{
    field, fixture, fixture_with_index, install, persist_fixture, prepare,
    prepare_partition_with_block_rows,
};
use super::*;
use crate::dataset::WriteParams;
use crate::dataset::retrieval::evaluate_assigned_scalar_filter;
use crate::dataset::scanner::QueryFilter;
use crate::index::create::CreateIndexBuilder;
use crate::index::frag_reuse::{FriQueryPlanKey, resolve_query_segment_coverages};
use crate::index::frag_reuse_remapping::vector_supports_batch_remapping;
use crate::index::vector::VectorIndexParams;
use crate::index::vector::dedup::{DuplicatePairsOptions, find_duplicate_pairs_with_options};
use crate::index::{DatasetIndexExt, loading::DatasetIndexInternalExt};
use crate::session::index_caches::{
    DerivedIndexListingKey, IndexMetadataKey, QueryIndexListing, QueryIndexListingKey,
};
use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};
use arrow_array::types::{Float32Type, Int32Type, UInt64Type};
use arrow_array::{
    Array, FixedSizeListArray, Float32Array, RecordBatch, RecordBatchIterator, cast::AsArray,
};
use futures::TryStreamExt as _;
#[cfg(feature = "geo")]
use geo_types::line_string;
#[cfg(feature = "geo")]
use geoarrow_array::{GeoArrowArray, builder::LineStringBuilder};
#[cfg(feature = "geo")]
use geoarrow_schema::{Dimension, LineStringType};
use lance_arrow::FixedSizeListArrayExt;
#[cfg(feature = "geo")]
use lance_arrow::RecordBatchExt;
use lance_core::ROW_ADDR;
use lance_datagen::ArrayGeneratorExt;
use lance_index::IndexType;
use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use lance_index::frag_reuse::row_map::ROW_MAP_CACHE_CHUNK_BYTES;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::scalar::{BuiltinIndexType, FullTextSearchQuery, ScalarIndexParams};
use lance_select::result::IndexExprResultWireFormat;
use lance_select::{IndexExprResult, MaskDomain, RowAddrMask};
use lance_table::format::pb;
use lance_table::format::pb::fragment_reuse_index_details::{
    FragmentDigest, InlineContent, StablePartition, Transition, transition,
};
use lance_table::system_index::frag_reuse::ledger::Mapping;
use prost::Message;
use std::ops::Not;
use tokio::io::AsyncWriteExt;
use uuid::Uuid;

/// Merge all source fragments (with no deletions) into one ordered destination.
async fn merge_fragments(
    dataset: &Dataset,
    id: u64,
) -> (Transition, Vec<lance_table::format::Fragment>) {
    let sources: Vec<_> = dataset
        .fragments()
        .iter()
        .map(|fragment| FragmentDigest {
            id: fragment.id,
            physical_rows: fragment.physical_rows.unwrap() as u64,
            num_deleted_rows: 0,
        })
        .collect();
    let mut changed_row_addrs = Vec::new();
    roaring::RoaringTreemap::from_iter(sources.iter().flat_map(|source| {
        (0..source.physical_rows).map(move |offset| {
            u64::from(RowAddress::new_from_parts(source.id as u32, offset as u32))
        })
    }))
    .serialize_into(&mut changed_row_addrs)
    .unwrap();
    let batch = dataset.scan().try_into_batch().await.unwrap();
    let rewrite = crate::dataset::InsertBuilder::new(Arc::new(dataset.clone()))
        .with_params(&WriteParams {
            mode: crate::dataset::WriteMode::Append,
            ..Default::default()
        })
        .execute_uncommitted(vec![batch])
        .await
        .unwrap();
    let lance_table::transaction::Operation::Append { mut fragments } = rewrite.operation else {
        panic!("expected append fixture");
    };
    assert_eq!(fragments.len(), 1);
    fragments[0].id = id;
    let transition = Transition {
        sources,
        destinations: vec![FragmentDigest {
            id,
            physical_rows: fragments[0].physical_rows.unwrap() as u64,
            num_deleted_rows: 0,
        }],
        mapping: Some(transition::Mapping::OrderedCompaction(
            pb::fragment_reuse_index_details::OrderedCompaction { changed_row_addrs },
        )),
    };
    (transition, fragments)
}

async fn commit_tagged_rewrite(
    dataset: Dataset,
    transition: Transition,
    new_fragments: Vec<lance_table::format::Fragment>,
) -> Dataset {
    let version = dataset.manifest.version;
    let old_fragments = dataset.fragments().as_ref().clone();
    let fri = super::super::frag_reuse::frag_reuse_entry_appending(&dataset, vec![transition])
        .await
        .unwrap();
    crate::dataset::CommitBuilder::new(Arc::new(dataset))
        .execute(lance_table::transaction::Transaction::new(
            version,
            lance_table::transaction::Operation::Rewrite {
                groups: vec![lance_table::transaction::RewriteGroup {
                    old_fragments,
                    new_fragments,
                }],
                rewritten_indices: vec![],
                frag_reuse_index: Some(fri),
            },
            None,
        ))
        .await
        .unwrap()
}

async fn reserve_rewrite_destinations(dataset: &mut Dataset) {
    dataset
        .apply_commit(
            lance_table::transaction::Transaction::new(
                dataset.manifest.version,
                lance_table::transaction::Operation::ReserveFragments { num_fragments: 10 },
                None,
            ),
            &Default::default(),
            &Default::default(),
        )
        .await
        .unwrap();
}

#[rstest::rstest]
#[case::in_memory(DuplicatePairsOptions::default())]
#[case::spilled(DuplicatePairsOptions::default().with_memory_limit(0))]
#[tokio::test]
async fn tagged_remapping_translates_pairwise_staged_ids(#[case] options: DuplicatePairsOptions) {
    // Rows 0/1 and 2/3 are duplicates.
    let vectors = arrow_array::FixedSizeListArray::from_iter_primitive::<
        arrow_array::types::Float32Type,
        _,
        _,
    >([1.0, 1.0, 2.0, 2.0].map(|v| Some(vec![Some(v); 4])), 4);
    let batch = RecordBatch::try_from_iter([
        (
            "i",
            Arc::new(arrow_array::Int32Array::from_iter_values(0..4)) as arrow_array::ArrayRef,
        ),
        ("vector", Arc::new(vectors) as arrow_array::ArrayRef),
    ])
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            None,
            &crate::index::vector::VectorIndexParams::ivf_flat(
                1,
                lance_linalg::distance::DistanceType::L2,
            ),
            false,
        )
        .await
        .unwrap();

    // A tagged rewrite moves every row, so the index opens with V1Translate
    // and its files still hold the pre-rewrite row ids.
    let (transition, new_fragments) = prepare(&dataset).await;
    let dataset = commit_tagged_rewrite(dataset, transition, new_fragments).await;

    let live: std::collections::HashSet<u64> =
        dataset.scan().with_row_id().try_into_batch().await.unwrap()[crate::dataset::ROW_ID]
            .as_primitive::<arrow_array::types::UInt64Type>()
            .values()
            .iter()
            .copied()
            .collect();
    let pairs: Vec<RecordBatch> =
        find_duplicate_pairs_with_options(Arc::new(dataset), "vector", 1e-3, options)
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
    let paired: std::collections::HashSet<u64> = pairs
        .iter()
        .flat_map(|batch| {
            ["row_id_a", "row_id_b"].map(|column| {
                batch[column]
                    .as_primitive::<arrow_array::types::UInt64Type>()
                    .values()
                    .to_vec()
            })
        })
        .flatten()
        .collect();
    assert_eq!(pairs.iter().map(|b| b.num_rows()).sum::<usize>(), 2);
    assert_eq!(paired, live);
}

async fn index_vector_fragments(dataset: &mut Dataset, params: &VectorIndexParams) -> Vec<Uuid> {
    let fragments: Vec<_> = dataset.fragments().iter().map(|f| f.id as u32).collect();
    let mut segments = Vec::with_capacity(fragments.len());
    for fragment in fragments {
        segments.push(
            CreateIndexBuilder::new(dataset, &["vector"], IndexType::Vector, params)
                .name("vector_idx".into())
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    let ids = segments.iter().map(|segment| segment.uuid).collect();
    dataset
        .commit_existing_index_segments("vector_idx", "vector", segments)
        .await
        .unwrap();
    ids
}

#[rstest::rstest]
#[case::default_search("default", false, true, false, false)]
#[case::default_prefilter("default", true, true, false, false)]
#[case::all_segments("all", false, true, false, false)]
#[case::all_prefilter("all", true, true, false, false)]
#[case::partial_selection("partial", false, true, false, false)]
#[case::partial_prefilter("partial", true, true, false, false)]
#[case::reconverged("reconverged", false, true, false, false)]
#[case::reconverged_prefilter("reconverged", true, true, false, false)]
#[case::all_postfilter("all", true, false, false, false)]
#[case::partial_postfilter("partial", true, false, false, false)]
#[case::partial_fast("partial", false, false, true, false)]
#[case::segment_only("partial", false, false, false, true)]
#[tokio::test]
async fn vector_fragment_search_requires_every_contributor(
    #[case] selection: &str,
    #[case] filtered_destination: bool,
    #[case] prefilter: bool,
    #[case] is_fast: bool,
    #[case] segment_only: bool,
) {
    let mut dataset = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .col(
            "text",
            lance_datagen::array::cycle_utf8_literals(&["needle"]),
        )
        .col(
            "vector",
            lance_datagen::array::rand_vec::<arrow_array::types::Float32Type>(4.into()),
        )
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(4))
        .await
        .unwrap();
    // Not L2: the column default would hide a flat fallback that drops the index's metric.
    let params = crate::index::vector::VectorIndexParams::ivf_flat(
        1,
        lance_linalg::distance::DistanceType::Cosine,
    );
    let ids = index_vector_fragments(&mut dataset, &params).await;
    let original = dataset
        .scan()
        .filter("i = 6")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let query = original["vector"].as_fixed_size_list().value(0);
    let query = query.as_primitive::<arrow_array::types::Float32Type>();
    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;
    if selection == "reconverged" {
        // Prefer the new C segment while old A/B segments still provide D.
        // After C,D -> E their row sets must remain disjoint within E.
        let c = dataset.fragments()[0].id as u32;
        let direct = CreateIndexBuilder::new(&mut dataset, &["vector"], IndexType::Vector, &params)
            .name("vector_idx".into())
            .replace(true)
            .fragments(vec![c])
            .execute_uncommitted()
            .await
            .unwrap();
        let mut indices = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap()
            .as_ref()
            .clone();
        indices.push(direct);
        let (transition, fragments) = merge_fragments(&dataset, 20).await;
        let fri = indices
            .iter_mut()
            .find(|index| index.name == FRAG_REUSE_INDEX_NAME)
            .unwrap();
        let mut details = pb::FragmentReuseIndexDetails::decode(
            fri.index_details.as_ref().unwrap().value.as_slice(),
        )
        .unwrap();
        let Some(pb::fragment_reuse_index_details::Content::Inline(content)) = &mut details.content
        else {
            panic!("expected inline fixture");
        };
        content.transitions.push(transition);
        fri.uuid = Uuid::new_v4();
        fri.fragment_bitmap = Some(RoaringBitmap::from_iter([20]));
        fri.index_details = Some(Arc::new(prost_types::Any::from_msg(&details).unwrap()));
        Arc::make_mut(&mut dataset.manifest).fragments = fragments.into();
        persist_fixture(&mut dataset, indices).await;
    }

    let mut scan = dataset.scan();
    let is_postfilter = filtered_destination && !prefilter;
    let expected_rows = if segment_only {
        4
    } else if is_fast {
        0
    } else if is_postfilter {
        2
    } else if selection == "reconverged" && !filtered_destination {
        8
    } else {
        1
    };
    let k = if is_postfilter {
        3
    } else {
        expected_rows.max(1)
    };
    if filtered_destination {
        scan.with_fragments(vec![dataset.fragments()[0].clone()]);
        scan.filter(if prefilter { "i = 6" } else { "i != 6" })
            .unwrap();
        scan.prefilter(prefilter);
    } else if !segment_only {
        scan.with_fragments(dataset.fragments().iter().cloned().collect());
    }
    match selection {
        "all" => {
            scan.with_index_segments(ids).unwrap();
        }
        "partial" => {
            scan.with_index_segments(vec![ids[0]]).unwrap();
        }
        "default" | "reconverged" => {}
        _ => unreachable!(),
    }
    scan.nearest("vector", query, k).unwrap().nprobes(1);
    if is_fast {
        scan.fast_search();
    }
    let plan = scan.explain_plan(false).await.unwrap();
    assert_eq!(
        plan.contains("ANN"),
        selection != "partial" || segment_only,
        "{plan}"
    );
    if selection == "partial" && !is_fast && !segment_only {
        // The query names no metric, so the flat fallback ranks by the index's.
        assert!(plan.contains("KNNVectorDistance: metric=cosine"), "{plan}");
    }
    let result = scan.try_into_batch().await.unwrap();
    assert_eq!(result.num_rows(), expected_rows);
    if is_fast {
        return;
    }
    // Ordinary reads define current values and scope; no FRI coverage helper or KNN kernel
    // participates in the distance oracle.
    let mut oracle = dataset.scan();
    if filtered_destination {
        oracle.with_fragments(vec![dataset.fragments()[0].clone()]);
    }
    let source = oracle.try_into_batch().await.unwrap();
    let norm = |vector: &[f32]| {
        vector
            .iter()
            .map(|value| f64::from(*value).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let query_norm = norm(query.values());
    let mut expected = Vec::new();
    for row in 0..source.num_rows() {
        let id = source["i"].as_primitive::<Int32Type>().value(row);
        if segment_only && id >= 4 {
            continue;
        }
        if filtered_destination && prefilter && id != 6 {
            continue;
        }
        let vector = source["vector"].as_fixed_size_list().value(row);
        let vector = vector.as_primitive::<arrow_array::types::Float32Type>();
        let dot = vector
            .values()
            .iter()
            .zip(query.values())
            .map(|(value, q)| f64::from(*value) * f64::from(*q))
            .sum::<f64>();
        let distance = 1.0 - dot / (norm(vector.values()) * query_norm);
        expected.push((id, distance));
    }
    expected.sort_by(|left, right| left.1.total_cmp(&right.1));
    expected.truncate(k);
    if is_postfilter {
        expected.retain(|(id, _)| *id != 6);
    }
    let actual = result["i"].as_primitive::<Int32Type>().values();
    assert_eq!(
        actual.as_ref(),
        expected.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
        "{plan}"
    );
    if segment_only {
        // Both destinations contain rows from both segments. All rows match
        // the text filter, but only the selected segment's rows may compete.
        let query = FullTextSearchQuery::new("needle".into())
            .with_column("text".into())
            .unwrap();
        let filtered = scan
            .prefilter(true)
            .filter_query(QueryFilter::Fts(query))
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(filtered["i"].as_primitive::<Int32Type>().values(), actual);
    }
    let unique: RoaringBitmap = actual.iter().map(|id| *id as u32).collect();
    assert_eq!(unique.len() as usize, result.num_rows());
    assert_eq!(
        expected
            .iter()
            .filter(|(id, _)| unique.contains(*id as u32))
            .count() as f64
            / expected.len() as f64,
        1.0
    );
    for (row, (_, distance)) in expected.iter().enumerate() {
        let actual = f64::from(
            result["_distance"]
                .as_primitive::<arrow_array::types::Float32Type>()
                .value(row),
        );
        assert!(actual.is_finite() && (actual - distance).abs() <= 1e-5 + 1e-6 * distance.abs());
    }
    if expected_rows == 8 {
        let mut values = result["i"].as_primitive::<Int32Type>().values().to_vec();
        values.sort_unstable();
        assert_eq!(values, (0..8).collect::<Vec<_>>(), "{plan}");
    }
    // IVF_FLAT with one partition is exact: the nearest row must come from Y,
    // including when explicit selection of X requires a flat fallback.
    if !is_postfilter && !segment_only {
        assert_eq!(
            result["i"].as_primitive::<Int32Type>().value(0),
            6,
            "{plan}"
        );
    }
}

#[rstest::rstest]
#[case::bounded(2)]
#[case::default_probes(64)]
#[tokio::test]
async fn adaptive_vector_search_in_shared_fragment(
    #[case] partitions: usize,
    #[values(false, true)] batch: bool,
) {
    let centers: Vec<f32> = (0..partitions).map(|n| n as f32 * 100.0).collect();
    let mut text = vec!["other"; 2 * partitions];
    text[1] = "selected";
    text[partitions] = "unselected";
    let mut dataset = lance_datagen::gen_batch()
        .col("id", lance_datagen::array::step::<Int32Type>())
        .col("text", lance_datagen::array::cycle_utf8_literals(&text))
        .col(
            "vector",
            lance_datagen::array::cycle_vec(
                lance_datagen::array::cycle::<Float32Type>(centers.clone()),
                1.into(),
            ),
        )
        .into_ram_dataset(2.into(), (partitions as u32).into())
        .await
        .unwrap();
    let vectors =
        |values| FixedSizeListArray::try_new_from_values(Float32Array::from(values), 1).unwrap();
    let params = VectorIndexParams::with_ivf_flat_params(
        lance_linalg::distance::DistanceType::L2,
        lance_index::vector::ivf::IvfBuildParams::try_with_centroids(
            partitions,
            Arc::new(vectors(centers)),
        )
        .unwrap(),
    );
    let selected = index_vector_fragments(&mut dataset, &params).await[0];
    let single = Float32Array::from(vec![0.0]);
    let keys = vectors(vec![0.0, 0.0]);
    let key: &dyn Array = if batch { &keys } else { &single };
    let rows = if batch { 2 } else { 1 };
    let scoped = |dataset: &Dataset| {
        let mut scan = dataset.scan();
        scan.nearest("vector", key, 1)
            .unwrap()
            .with_index_segments(vec![selected])
            .unwrap()
            .prefilter(true);
        if partitions == 2 {
            scan.minimum_nprobes(1)
                .maximum_nprobes(2)
                .search_effort(0.0)
                .unwrap();
        }
        scan
    };
    if partitions == 2 {
        // Before the rewrite, the fragment alone proves this row belongs to A.
        let known = scoped(&dataset)
            .filter("id = 1")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(
            known["id"].as_primitive::<Int32Type>().values(),
            &vec![1; rows]
        );
        assert_eq!(
            known["_distance"].as_primitive::<Float32Type>().values(),
            &vec![f32::INFINITY; rows]
        );
    }
    reserve_rewrite_destinations(&mut dataset).await;
    let (transition, fragments) = merge_fragments(&dataset, 10).await;
    let mut dataset = commit_tagged_rewrite(dataset, transition, fragments).await;
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            None,
            &lance_index::scalar::InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let mut scan = scoped(&dataset);
    let fts = |word: &str| {
        QueryFilter::Fts(
            FullTextSearchQuery::new(word.into())
                .with_column("text".into())
                .unwrap(),
        )
    };
    let mut sql = scan.clone();
    scan.filter_query(fts("unselected")).unwrap();
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(
        plan.contains(if batch { "ANNIvfBatch" } else { "ANNSubIndex" }),
        "{plan}"
    );
    let mut fragment_scan = scan.clone();
    fragment_scan.with_fragments(dataset.fragments().as_ref().clone());
    let allowed = fragment_scan.try_into_batch().await.unwrap();
    assert_eq!(
        allowed["id"].as_primitive::<Int32Type>().values(),
        &vec![partitions as i32; rows]
    );
    assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), 0);
    // The equivalent SQL prefilter isolates IVF probes: the FTS plan also
    // contributes its inverted index partition to the aggregate scan metric.
    let probed = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let count = probed.clone();
    let result = sql
        .filter(&format!("id = {partitions}"))
        .unwrap()
        .scan_stats_callback(Arc::new(move |stats| {
            count.store(
                stats.all_counts[lance_datafusion::utils::PARTITIONS_SEARCHED_METRIC],
                std::sync::atomic::Ordering::Relaxed,
            );
        }))
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(result.num_rows(), 0);
    assert_eq!(
        probed.load(std::sync::atomic::Ordering::Relaxed),
        partitions
    );
    if partitions == 2 {
        let mut fast = scan.clone();
        let mut refined = scan.clone();
        for variant in [fast.fast_search(), refined.refine(1)] {
            assert_eq!(variant.try_into_batch().await.unwrap().num_rows(), 0);
        }
        // A real hit in the late partition must still be found and scored.
        let result = scan
            .filter_query(fts("selected"))
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(
            result["id"].as_primitive::<Int32Type>().values(),
            &vec![1; rows]
        );
        assert_eq!(
            result["_distance"].as_primitive::<Float32Type>().values(),
            &vec![10000.0; rows]
        );
    }
}

#[rstest::rstest]
#[case::ordered(false)]
#[case::partitioned(true)]
#[tokio::test]
async fn selected_vector_overlay_replay(
    #[case] partitioned: bool,
    #[values(false, true)] batch: bool,
) {
    let vectors = lance_datagen::array::cycle_vec(
        lance_datagen::array::cycle::<Float32Type>(vec![0., 1., 99., 100.]),
        1.into(),
    );
    // A stale row may acquire its first vector. Membership cannot be inferred
    // from the old IVF postings, which contain no entry for that row.
    let vectors = if partitioned {
        vectors.with_validity(&[true, true, false, true])
    } else {
        vectors
    };
    let mut dataset = lance_datagen::gen_batch()
        .col("id", lance_datagen::array::step::<Int32Type>())
        .col(
            "text",
            lance_datagen::array::cycle_utf8_literals(&[
                "other", "other", "chosen", "other", "sibling", "other", "other", "other",
            ]),
        )
        .col("vector", vectors)
        .into_ram_dataset(2.into(), 4.into())
        .await
        .unwrap();
    let vectors =
        |values| FixedSizeListArray::try_new_from_values(Float32Array::from(values), 1).unwrap();
    let params = VectorIndexParams::with_ivf_flat_params(
        lance_linalg::distance::DistanceType::L2,
        lance_index::vector::ivf::IvfBuildParams::try_with_centroids(
            2,
            Arc::new(vectors(vec![0., 100.])),
        )
        .unwrap(),
    );
    let segments = index_vector_fragments(&mut dataset, &params).await;
    reserve_rewrite_destinations(&mut dataset).await;
    let (transition, fragments) = if partitioned {
        prepare(&dataset).await
    } else {
        merge_fragments(&dataset, 10).await
    };
    let mut dataset = commit_tagged_rewrite(dataset, transition, fragments).await;
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            None,
            &lance_index::scalar::InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    // Tagged overlay commits remain gated. Preserve the stored source bitmaps
    // and reopen a manifest carrying a real overlay at the shared destination.
    let indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap();
    let fragment = dataset.get_fragment(10).unwrap();
    let mut writer = fragment
        .write_overlay(&dataset.schema().project(&["vector"]).unwrap())
        .await
        .unwrap();
    let offsets = if partitioned { [1, 2] } else { [2, 4] };
    let addresses = offsets.map(|off| u64::from(RowAddress::new_from_parts(10, off)));
    let updates = RecordBatch::try_from_iter([
        (
            "_rowaddr",
            Arc::new(arrow_array::UInt64Array::from_iter_values(addresses))
                as arrow_array::ArrayRef,
        ),
        ("vector", Arc::new(vectors(vec![3., 2.]))),
    ])
    .unwrap();
    writer.write_batch(&updates).await.unwrap();
    let mut group = writer.finish().await.unwrap().unwrap();
    group.overlays[0].committed_version = dataset.manifest.version + 1;
    Arc::make_mut(&mut Arc::make_mut(&mut dataset.manifest).fragments)[0].overlays = group.overlays;
    persist_fixture(&mut dataset, indices.as_ref().clone()).await;

    let single = Float32Array::from(vec![0.]);
    let keys = vectors(vec![0., 0.]);
    let key: &dyn Array = if batch { &keys } else { &single };
    let repeats = if batch { 2 } else { 1 };
    for (id, word, distance) in [(2, "chosen", 9.), (4, "sibling", 4.)] {
        for fts in [false, true] {
            let mut scan = dataset.scan();
            scan.nearest("vector", key, 1)
                .unwrap()
                .nprobes(2)
                .prefilter(true);
            if fts {
                scan.filter_query(QueryFilter::Fts(
                    FullTextSearchQuery::new(word.into())
                        .with_column("text".into())
                        .unwrap(),
                ))
                .unwrap();
            } else {
                scan.filter(&format!("id = {id}")).unwrap();
            }
            let mut selected = scan.clone();
            selected.with_index_segments(vec![segments[0]]).unwrap();
            let mut fast = selected.clone();
            let mut flat = selected.clone();
            let mut explicit = selected.clone();
            let mut both = selected.clone();
            for (variant, visible) in [
                (&mut scan, true),
                (&mut selected, id == 2),
                (fast.fast_search(), false),
                (flat.use_index(false), true),
                (
                    explicit.with_fragments(dataset.fragments().as_ref().clone()),
                    true,
                ),
                (both.with_index_segments(segments.clone()).unwrap(), true),
            ] {
                let actual = variant.try_into_batch().await.unwrap();
                let rows = if visible { repeats } else { 0 };
                assert_eq!(
                    actual["id"].as_primitive::<Int32Type>().values(),
                    &vec![id; rows]
                );
                assert_eq!(
                    actual["_distance"].as_primitive::<Float32Type>().values(),
                    &vec![distance; rows]
                );
            }
        }
    }
}

#[rstest::rstest]
#[case::membership(false)]
#[case::deleted_not(true)]
#[test_log::test(tokio::test)]
async fn assigned_bitmap_tagged_overlapping_contributors(#[case] delete_match: bool) {
    let mut dataset = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(4))
        .await
        .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::Bitmap);
    let original = dataset.fragment_bitmap().as_ref().clone();
    let mut staged = Vec::new();
    for fragment in original.iter() {
        staged.push(
            CreateIndexBuilder::new(&mut dataset, &["i"], IndexType::Bitmap, &params)
                .name("i_idx".into())
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments("i_idx", "i", staged)
        .await
        .unwrap();
    let stored = dataset.load_indices_by_name("i_idx").await.unwrap();
    assert_eq!(stored.len(), 2);
    assert!(stored.iter().all(|s| {
        s.index_version == 0
            && s.index_details
                .as_ref()
                .unwrap()
                .type_url
                .ends_with("BitmapIndexDetails")
            && s.fragment_bitmap.as_ref().unwrap().len() == 1
    }));
    assert!(
        stored[0]
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .is_disjoint(stored[1].fragment_bitmap.as_ref().unwrap())
    );
    assert_eq!(
        stored[0].fragment_bitmap.as_ref().unwrap() | stored[1].fragment_bitmap.as_ref().unwrap(),
        original
    );
    if delete_match {
        dataset.delete("i = 6").await.unwrap();
    }
    let (transition, destinations) = prepare(&dataset).await;
    let scope: RoaringBitmap = destinations.iter().map(|f| f.id as u32).collect();
    assert!(!scope.is_empty() && scope.is_disjoint(&original));
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;
    // Persist the supported reader fixture with its original, disjoint stored
    // provenance; derived destination coverage must never be written back.
    let indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    persist_fixture(&mut dataset, indices).await;
    let derived = crate::index::scalar_logical::load_named_scalar_segments(&dataset, "i", "i_idx")
        .await
        .unwrap();
    assert_eq!(derived.len(), 2);
    for segment in &derived {
        assert!(stored.iter().any(|s| s.uuid == segment.uuid));
        assert_eq!(segment.fragment_bitmap.as_ref().unwrap(), &scope);
    }
    assert!(
        !derived[0]
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .is_disjoint(derived[1].fragment_bitmap.as_ref().unwrap())
    );
    assert_eq!(dataset.fragment_bitmap().as_ref(), &scope);
    let dataset = Arc::new(dataset);
    let (sql, expr, expected_values) = if delete_match {
        (
            "NOT (i = 1 OR i = 6)",
            datafusion_expr::col("i")
                .eq(datafusion_expr::lit(1i32))
                .or(datafusion_expr::col("i").eq(datafusion_expr::lit(6i32)))
                .not(),
            vec![0, 2, 3, 4, 5, 7],
        )
    } else {
        (
            "i >= 0",
            datafusion_expr::col("i").gt_eq(datafusion_expr::lit(0i32)),
            (0..8).collect::<Vec<_>>(),
        )
    };
    assert!(expected_values.iter().any(|v| *v < 4) && expected_values.iter().any(|v| *v >= 4));
    let mut scan = dataset.scan();
    scan.filter(sql)
        .unwrap()
        .project(&["i"])
        .unwrap()
        .with_row_address()
        .use_scalar_index(false);
    let oracle = scan.try_into_batch().await.unwrap();
    let mut values = oracle["i"].as_primitive::<Int32Type>().values().to_vec();
    values.sort_unstable();
    assert_eq!(values, expected_values);
    let mut expected = oracle[ROW_ADDR]
        .as_primitive::<UInt64Type>()
        .values()
        .to_vec();
    expected.sort_unstable();
    expected.dedup();
    assert_eq!(expected.len(), expected_values.len());
    let universe = dataset
        .fragments()
        .iter()
        .flat_map(|f| {
            (0..f.physical_rows.unwrap() as u32).map(move |offset| {
                u64::from(lance_core::utils::address::RowAddress::new_from_parts(
                    f.id as u32,
                    offset,
                ))
            })
        })
        .collect::<Vec<_>>();
    let membership = |mask: &RowAddrMask| {
        universe
            .iter()
            .copied()
            .filter(|a| mask.selected(*a))
            .collect::<Vec<_>>()
    };
    let uuids = stored.iter().map(|s| s.uuid).collect::<Vec<_>>();
    for assignment in [&uuids[..1], &uuids[1..], uuids.as_slice()] {
        let (bounds, evaluated) =
            evaluate_assigned_scalar_filter(&dataset, "i_idx", &expr, &scope, assignment, &[])
                .await
                .unwrap();
        log::info!(
            "Tagged Bitmap contributor evaluation: original={original:?} stored={:?} derived={:?} R={scope:?} A={assignment:?} predicate={sql} exact={} E={evaluated:?} L={:?} H={:?}",
            stored
                .iter()
                .map(|s| (s.uuid, s.fragment_bitmap.clone()))
                .collect::<Vec<_>>(),
            derived
                .iter()
                .map(|s| (s.uuid, s.fragment_bitmap.clone()))
                .collect::<Vec<_>>(),
            bounds.is_exact(),
            membership(&bounds.lower),
            membership(&bounds.upper),
        );
        assert_eq!(bounds.domain, MaskDomain::RowAddress);
        if assignment.len() == 2 {
            assert!(bounds.is_exact());
            assert_eq!(evaluated, scope);
            assert_eq!(membership(&bounds.lower), expected);
            assert_eq!(membership(&bounds.upper), expected);
        } else {
            assert!(!bounds.is_exact());
            assert!(evaluated.is_empty());
            assert!(membership(&bounds.lower).is_empty());
            assert_eq!(membership(&bounds.upper), universe);
        }
        let batch = bounds
            .serialize(&evaluated, IndexExprResultWireFormat::TwoMask)
            .unwrap();
        let (decoded, coverage) = IndexExprResult::deserialize(&batch).unwrap();
        assert_eq!(decoded.lower, bounds.lower);
        assert_eq!(decoded.upper, bounds.upper);
        assert_eq!(decoded.domain, MaskDomain::RowAddress);
        assert_eq!(coverage, evaluated);
    }
}

#[rstest::rstest]
#[case::membership(false)]
#[case::deleted_not(true)]
#[tokio::test]
async fn assigned_label_list_tagged_overlapping_contributors(#[case] delete_match: bool) {
    let mut builder =
        arrow_array::builder::ListBuilder::new(arrow_array::builder::StringBuilder::new());
    let rows: Vec<Option<Vec<Option<&str>>>> = vec![
        Some(vec![Some("a"), Some("b")]), // i = 0 (frag 0)
        Some(vec![Some("b")]),            // i = 1 (frag 0)
        Some(vec![]),                     // i = 2 (frag 0)
        None,                             // i = 3 (frag 0)
        Some(vec![Some("a"), None]),      // i = 4 (frag 1)
        Some(vec![None]),                 // i = 5 (frag 1)
        Some(vec![Some("a"), Some("a")]), // i = 6 (frag 1, deleted in deleted_not)
        None,                             // i = 7 (frag 1)
    ];
    for entry in rows {
        match entry {
            Some(items) => {
                for item in items {
                    builder.values().append_option(item);
                }
                builder.append(true);
            }
            None => builder.append(false),
        }
    }
    let schema = Arc::new(arrow_schema::Schema::new(vec![
        arrow_schema::Field::new("i", arrow_schema::DataType::Int32, false),
        arrow_schema::Field::new(
            "labels",
            arrow_schema::DataType::List(Arc::new(arrow_schema::Field::new(
                "item",
                arrow_schema::DataType::Utf8,
                true,
            ))),
            true,
        ),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(arrow_array::Int32Array::from((0..8).collect::<Vec<_>>())),
            Arc::new(builder.finish()),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 4,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let original = dataset.fragment_bitmap().as_ref().clone();
    assert_eq!(original.len(), 2);
    let params = ScalarIndexParams::for_builtin(lance_index::scalar::BuiltinIndexType::LabelList);
    let mut staged = Vec::new();
    for fragment in original.iter() {
        staged.push(
            CreateIndexBuilder::new(&mut dataset, &["labels"], IndexType::LabelList, &params)
                .name("labels_idx".into())
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments("labels_idx", "labels", staged)
        .await
        .unwrap();
    let stored = dataset.load_indices_by_name("labels_idx").await.unwrap();
    assert_eq!(stored.len(), 2);
    assert!(stored.iter().all(|s| {
        s.index_version == lance_index::scalar::label_list::LABEL_LIST_ROW_ID_DOMAIN_VERSION as i32
            && s.index_details
                .as_ref()
                .unwrap()
                .type_url
                .ends_with("LabelListIndexDetails")
            && s.fragment_bitmap.as_ref().unwrap().len() == 1
    }));
    assert!(
        stored[0]
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .is_disjoint(stored[1].fragment_bitmap.as_ref().unwrap())
    );
    if delete_match {
        dataset.delete("i = 6").await.unwrap();
    }
    let (transition, destinations) = prepare(&dataset).await;
    let scope: RoaringBitmap = destinations.iter().map(|f| f.id as u32).collect();
    assert!(!scope.is_empty() && scope.is_disjoint(&original));
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;
    let indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    persist_fixture(&mut dataset, indices).await;
    let derived =
        crate::index::scalar_logical::load_named_scalar_segments(&dataset, "labels", "labels_idx")
            .await
            .unwrap();
    assert_eq!(derived.len(), 2);
    for segment in &derived {
        assert!(stored.iter().any(|s| s.uuid == segment.uuid));
        assert_eq!(segment.fragment_bitmap.as_ref().unwrap(), &scope);
    }
    assert!(
        !derived[0]
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .is_disjoint(derived[1].fragment_bitmap.as_ref().unwrap())
    );
    let dataset = Arc::new(dataset);
    let (sql, expected_values) = if delete_match {
        // Excludes: i=0 ('a','b'), i=3 (NULL list), i=4 ('a',NULL), i=6 (deleted), i=7 (NULL list).
        ("NOT array_has(labels, 'a')", vec![1, 2, 5])
    } else {
        ("array_has_any(labels, ['a', 'b'])", vec![0, 1, 4, 6])
    };
    let planner = lance_datafusion::planner::Planner::new(Arc::new(arrow_schema::Schema::from(
        dataset.schema(),
    )));
    let expr = planner
        .optimize_expr(planner.parse_filter(sql).unwrap())
        .unwrap();
    let mut scan = dataset.scan();
    scan.filter(sql)
        .unwrap()
        .project(&["i"])
        .unwrap()
        .with_row_address()
        .use_scalar_index(false);
    let oracle = scan.try_into_batch().await.unwrap();
    let mut values = oracle["i"].as_primitive::<Int32Type>().values().to_vec();
    values.sort_unstable();
    assert_eq!(values, expected_values);
    let mut expected = oracle[lance_core::ROW_ADDR]
        .as_primitive::<arrow_array::types::UInt64Type>()
        .values()
        .to_vec();
    expected.sort_unstable();
    expected.dedup();
    let universe = dataset
        .fragments()
        .iter()
        .flat_map(|f| {
            (0..f.physical_rows.unwrap() as u32).map(move |offset| {
                u64::from(lance_core::utils::address::RowAddress::new_from_parts(
                    f.id as u32,
                    offset,
                ))
            })
        })
        .collect::<Vec<_>>();
    let membership = |mask: &lance_select::RowAddrMask| {
        universe
            .iter()
            .copied()
            .filter(|a| mask.selected(*a))
            .collect::<Vec<_>>()
    };
    let uuids = stored.iter().map(|s| s.uuid).collect::<Vec<_>>();
    for assignment in [&uuids[..1], &uuids[1..], uuids.as_slice()] {
        let (bounds, evaluated) = crate::dataset::retrieval::evaluate_assigned_scalar_filter(
            &dataset,
            "labels_idx",
            &expr,
            &scope,
            assignment,
            &[],
        )
        .await
        .unwrap();
        log::info!(
            "Tagged LabelList contributor evaluation: original={original:?} R={scope:?} A={assignment:?} predicate={sql} exact={} E={evaluated:?} L={:?} H={:?}",
            bounds.is_exact(),
            membership(&bounds.lower),
            membership(&bounds.upper),
        );
        assert_eq!(bounds.domain, lance_select::MaskDomain::RowAddress);
        if assignment.len() == 2 {
            assert!(bounds.is_exact());
            assert_eq!(evaluated, scope);
            assert_eq!(membership(&bounds.lower), expected);
            assert_eq!(membership(&bounds.upper), expected);
        } else {
            assert!(!bounds.is_exact());
            assert!(evaluated.is_empty());
            assert!(membership(&bounds.lower).is_empty());
            assert_eq!(membership(&bounds.upper), universe);
        }
        let batch = bounds
            .serialize(
                &evaluated,
                lance_select::result::IndexExprResultWireFormat::TwoMask,
            )
            .unwrap();
        let (decoded, coverage) = lance_select::IndexExprResult::deserialize(&batch).unwrap();
        assert_eq!(decoded.lower, bounds.lower);
        assert_eq!(decoded.upper, bounds.upper);
        assert_eq!(decoded.domain, lance_select::MaskDomain::RowAddress);
        assert_eq!(coverage, evaluated);
    }
}

#[rstest::rstest]
#[case::range(false)]
#[case::deleted_match(true)]
#[tokio::test]
async fn assigned_zonemap_tagged_overlapping_contributors(#[case] delete_match: bool) {
    let mut dataset = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(4))
        .await
        .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
        .with_params(&serde_json::json!({"rows_per_zone": 2}));
    let original = dataset.fragment_bitmap().as_ref().clone();
    let mut staged = Vec::new();
    for fragment in original.iter() {
        staged.push(
            CreateIndexBuilder::new(&mut dataset, &["i"], IndexType::ZoneMap, &params)
                .name("i_idx".into())
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments("i_idx", "i", staged)
        .await
        .unwrap();
    let stored = dataset.load_indices_by_name("i_idx").await.unwrap();
    assert_eq!(stored.len(), 2);
    if delete_match {
        dataset.delete("i = 6").await.unwrap();
    }
    let (transition, destinations) = prepare(&dataset).await;
    let scope: RoaringBitmap = destinations.iter().map(|f| f.id as u32).collect();
    assert!(!scope.is_empty() && scope.is_disjoint(&original));
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;
    let indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    persist_fixture(&mut dataset, indices).await;
    let derived = crate::index::scalar_logical::load_named_scalar_segments(&dataset, "i", "i_idx")
        .await
        .unwrap();
    assert_eq!(derived.len(), 2);
    assert!(
        !derived[0]
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .is_disjoint(derived[1].fragment_bitmap.as_ref().unwrap())
    );
    let dataset = Arc::new(dataset);
    let expr = datafusion_expr::col("i").gt_eq(datafusion_expr::lit(6i32));
    let mut scan = dataset.scan();
    scan.filter("i >= 6")
        .unwrap()
        .project(&["i"])
        .unwrap()
        .with_row_address()
        .use_scalar_index(false);
    let oracle = scan.try_into_batch().await.unwrap();
    let mut expected = oracle[lance_core::ROW_ADDR]
        .as_primitive::<arrow_array::types::UInt64Type>()
        .values()
        .to_vec();
    expected.sort_unstable();
    let universe = dataset
        .fragments()
        .iter()
        .flat_map(|f| {
            (0..f.physical_rows.unwrap() as u32).map(move |offset| {
                u64::from(lance_core::utils::address::RowAddress::new_from_parts(
                    f.id as u32,
                    offset,
                ))
            })
        })
        .collect::<Vec<_>>();
    let membership = |mask: &lance_select::RowAddrMask| {
        universe
            .iter()
            .copied()
            .filter(|a| mask.selected(*a))
            .collect::<Vec<_>>()
    };
    let uuids = stored.iter().map(|s| s.uuid).collect::<Vec<_>>();
    for assignment in [&uuids[..1], &uuids[1..], uuids.as_slice()] {
        let (bounds, evaluated) = crate::dataset::retrieval::evaluate_assigned_scalar_filter(
            &dataset,
            "i_idx",
            &expr,
            &scope,
            assignment,
            &[],
        )
        .await
        .unwrap();
        assert_eq!(bounds.domain, lance_select::MaskDomain::RowAddress);
        assert!(!bounds.is_exact());
        assert!(membership(&bounds.lower).is_empty());
        let candidates = membership(&bounds.upper);
        if assignment.len() == 2 {
            assert_eq!(evaluated, scope);
            assert!(expected.iter().all(|addr| candidates.contains(addr)));
            assert!(candidates.len() < universe.len());
        } else {
            assert!(evaluated.is_empty());
            assert_eq!(candidates, universe);
        }
        let batch = bounds
            .serialize(
                &evaluated,
                lance_select::result::IndexExprResultWireFormat::TwoMask,
            )
            .unwrap();
        let (decoded, coverage) = lance_select::IndexExprResult::deserialize(&batch).unwrap();
        assert_eq!(decoded.lower, bounds.lower);
        assert_eq!(decoded.upper, bounds.upper);
        assert_eq!(coverage, evaluated);
    }
}

#[rstest::rstest]
#[case::eq(false)]
#[case::deleted_match(true)]
#[tokio::test]
async fn assigned_bloomfilter_tagged_overlapping_contributors(#[case] delete_match: bool) {
    let mut dataset = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(4))
        .await
        .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter).with_params(
        &serde_json::json!({
            "number_of_items": 8,
            "probability": 0.001,
        }),
    );
    let original = dataset.fragment_bitmap().as_ref().clone();
    let mut staged = Vec::new();
    for fragment in original.iter() {
        staged.push(
            CreateIndexBuilder::new(&mut dataset, &["i"], IndexType::BloomFilter, &params)
                .name("i_idx".into())
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments("i_idx", "i", staged)
        .await
        .unwrap();
    let stored = dataset.load_indices_by_name("i_idx").await.unwrap();
    assert_eq!(stored.len(), 2);
    if delete_match {
        dataset.delete("i = 6").await.unwrap();
    }
    let (transition, destinations) = prepare(&dataset).await;
    let scope: RoaringBitmap = destinations.iter().map(|f| f.id as u32).collect();
    assert!(!scope.is_empty() && scope.is_disjoint(&original));
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;
    let indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    persist_fixture(&mut dataset, indices).await;
    let derived = crate::index::scalar_logical::load_named_scalar_segments(&dataset, "i", "i_idx")
        .await
        .unwrap();
    assert_eq!(derived.len(), 2);
    assert!(
        !derived[0]
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .is_disjoint(derived[1].fragment_bitmap.as_ref().unwrap())
    );
    let dataset = Arc::new(dataset);
    let expr = datafusion_expr::col("i").eq(datafusion_expr::lit(6i32));
    let mut scan = dataset.scan();
    scan.filter("i = 6")
        .unwrap()
        .project(&["i"])
        .unwrap()
        .with_row_address()
        .use_scalar_index(false);
    let oracle = scan.try_into_batch().await.unwrap();
    let mut expected = oracle[lance_core::ROW_ADDR]
        .as_primitive::<arrow_array::types::UInt64Type>()
        .values()
        .to_vec();
    expected.sort_unstable();
    let universe = dataset
        .fragments()
        .iter()
        .flat_map(|f| {
            (0..f.physical_rows.unwrap() as u32).map(move |offset| {
                u64::from(lance_core::utils::address::RowAddress::new_from_parts(
                    f.id as u32,
                    offset,
                ))
            })
        })
        .collect::<Vec<_>>();
    let membership = |mask: &lance_select::RowAddrMask| {
        universe
            .iter()
            .copied()
            .filter(|a| mask.selected(*a))
            .collect::<Vec<_>>()
    };
    let uuids = stored.iter().map(|s| s.uuid).collect::<Vec<_>>();
    for assignment in [&uuids[..1], &uuids[1..], uuids.as_slice()] {
        let (bounds, evaluated) = crate::dataset::retrieval::evaluate_assigned_scalar_filter(
            &dataset,
            "i_idx",
            &expr,
            &scope,
            assignment,
            &[],
        )
        .await
        .unwrap();
        assert_eq!(bounds.domain, lance_select::MaskDomain::RowAddress);
        assert!(!bounds.is_exact());
        assert!(membership(&bounds.lower).is_empty());
        let candidates = membership(&bounds.upper);
        if assignment.len() == 2 {
            assert_eq!(evaluated, scope);
            assert!(expected.iter().all(|addr| candidates.contains(addr)));
            assert!(candidates.len() < universe.len());
        } else {
            assert!(evaluated.is_empty());
            assert_eq!(candidates, universe);
        }
        let batch = bounds
            .serialize(
                &evaluated,
                lance_select::result::IndexExprResultWireFormat::TwoMask,
            )
            .unwrap();
        let (decoded, coverage) = lance_select::IndexExprResult::deserialize(&batch).unwrap();
        assert_eq!(decoded.lower, bounds.lower);
        assert_eq!(decoded.upper, bounds.upper);
        assert_eq!(coverage, evaluated);
    }
}

#[rstest::rstest]
#[case::contains(false)]
#[case::deleted_match(true)]
#[tokio::test]
async fn assigned_ngram_tagged_overlapping_contributors(#[case] delete_match: bool) {
    let schema = Arc::new(arrow_schema::Schema::new(vec![
        arrow_schema::Field::new("i", arrow_schema::DataType::Int32, false),
        arrow_schema::Field::new("text", arrow_schema::DataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(arrow_array::Int32Array::from((0..8).collect::<Vec<_>>())),
            Arc::new(arrow_array::StringArray::from(vec![
                Some("alpha one"),
                Some("target keep"),
                Some("gamma three"),
                None,
                Some("delta four"),
                Some("epsilon five"),
                Some("target match"),
                Some("zeta seven"),
            ])),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 4,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let original = dataset.fragment_bitmap().as_ref().clone();
    assert_eq!(original.len(), 2);
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::NGram);
    let mut staged = Vec::new();
    for fragment in original.iter() {
        staged.push(
            CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::NGram, &params)
                .name("text_idx".into())
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments("text_idx", "text", staged)
        .await
        .unwrap();
    let stored = dataset.load_indices_by_name("text_idx").await.unwrap();
    assert_eq!(stored.len(), 2);
    if delete_match {
        dataset.delete("i = 6").await.unwrap();
    }
    let (transition, destinations) = prepare(&dataset).await;
    let scope: RoaringBitmap = destinations.iter().map(|f| f.id as u32).collect();
    assert!(!scope.is_empty() && scope.is_disjoint(&original));
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;
    let indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    persist_fixture(&mut dataset, indices).await;
    let derived =
        crate::index::scalar_logical::load_named_scalar_segments(&dataset, "text", "text_idx")
            .await
            .unwrap();
    assert_eq!(derived.len(), 2);
    assert!(
        !derived[0]
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .is_disjoint(derived[1].fragment_bitmap.as_ref().unwrap())
    );
    let dataset = Arc::new(dataset);
    let sql = "contains(text, 'target')";
    let planner = lance_datafusion::planner::Planner::new(Arc::new(arrow_schema::Schema::from(
        dataset.schema(),
    )));
    let expr = planner
        .optimize_expr(planner.parse_filter(sql).unwrap())
        .unwrap();
    let mut scan = dataset.scan();
    scan.filter(sql)
        .unwrap()
        .project(&["i"])
        .unwrap()
        .with_row_address()
        .use_scalar_index(false);
    let oracle = scan.try_into_batch().await.unwrap();
    let mut expected = oracle[lance_core::ROW_ADDR]
        .as_primitive::<arrow_array::types::UInt64Type>()
        .values()
        .to_vec();
    expected.sort_unstable();
    assert_eq!(expected.len(), if delete_match { 1 } else { 2 });
    let universe = dataset
        .fragments()
        .iter()
        .flat_map(|f| {
            (0..f.physical_rows.unwrap() as u32).map(move |offset| {
                u64::from(lance_core::utils::address::RowAddress::new_from_parts(
                    f.id as u32,
                    offset,
                ))
            })
        })
        .collect::<Vec<_>>();
    let membership = |mask: &lance_select::RowAddrMask| {
        universe
            .iter()
            .copied()
            .filter(|a| mask.selected(*a))
            .collect::<Vec<_>>()
    };
    let uuids = stored.iter().map(|s| s.uuid).collect::<Vec<_>>();
    for assignment in [&uuids[..1], &uuids[1..], uuids.as_slice()] {
        let (bounds, evaluated) = crate::dataset::retrieval::evaluate_assigned_scalar_filter(
            &dataset,
            "text_idx",
            &expr,
            &scope,
            assignment,
            &[],
        )
        .await
        .unwrap();
        assert_eq!(bounds.domain, lance_select::MaskDomain::RowAddress);
        assert!(!bounds.is_exact());
        assert!(membership(&bounds.lower).is_empty());
        let candidates = membership(&bounds.upper);
        if assignment.len() == 2 {
            assert_eq!(evaluated, scope);
            assert!(expected.iter().all(|addr| candidates.contains(addr)));
            assert!(candidates.len() < universe.len());
        } else {
            assert!(evaluated.is_empty());
            assert_eq!(candidates, universe);
        }
        let batch = bounds
            .serialize(
                &evaluated,
                lance_select::result::IndexExprResultWireFormat::TwoMask,
            )
            .unwrap();
        let (decoded, coverage) = lance_select::IndexExprResult::deserialize(&batch).unwrap();
        assert_eq!(decoded.lower, bounds.lower);
        assert_eq!(decoded.upper, bounds.upper);
        assert_eq!(coverage, evaluated);
    }
}

#[rstest::rstest]
#[case::complete("complete")]
#[case::missing_segment("missing")]
#[case::unsupported_version("version")]
#[case::unsupported_async_plugin("plugin")]
#[tokio::test]
async fn destination_coverage_requires_every_contributing_segment(#[case] scenario: &str) {
    let mut dataset = fixture().await;
    let params = ScalarIndexParams::default();
    let fragments: Vec<_> = dataset
        .fragments()
        .iter()
        .map(|fragment| fragment.id as u32)
        .collect();
    let mut segments = Vec::new();
    for fragment in &fragments {
        segments.push(
            CreateIndexBuilder::new(&mut dataset, &["i"], IndexType::BTree, &params)
                .name("i_idx".into())
                .replace(true)
                .fragments(vec![*fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments("i_idx", "i", segments)
        .await
        .unwrap();
    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;
    let mut indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    let second = indices
        .iter()
        .position(|index| {
            index.name == "i_idx"
                && index
                    .fragment_bitmap
                    .as_ref()
                    .is_some_and(|bitmap| bitmap.contains(fragments[1]))
        })
        .unwrap();
    match scenario {
        "missing" => {
            indices.remove(second);
        }
        "version" => {
            indices[second].index_version = i32::MAX;
        }
        "plugin" => {
            // A segment requiring an unsupported consumer must not be opened or
            // counted toward the logical index's destination coverage.
            indices[second].index_version = 0;
            indices[second].index_details = Some(Arc::new(
                prost_types::Any::from_msg(
                    &crate::index::scalar::legacy_no_batch_test::LegacyNoBatchTestIndexDetails {},
                )
                .unwrap(),
            ));
            assert!(crate::index::segment::index_is_usable(&indices[second]));
        }
        "complete" => {}
        _ => unreachable!(),
    }
    persist_fixture(&mut dataset, indices).await;
    let complete = scenario == "complete";
    let usable = crate::index::scalar_logical::load_named_scalar_segments(&dataset, "i", "i_idx")
        .await
        .unwrap();
    assert_eq!(usable.len(), if complete { 2 } else { 0 });
    for segment in &usable {
        assert_eq!(
            segment.fragment_bitmap.as_ref().unwrap(),
            dataset.fragment_bitmap().as_ref()
        );
    }
    for value in 0..8 {
        let mut scan = dataset.scan();
        scan.filter(&format!("i = {value}")).unwrap();
        let plan = scan.explain_plan(false).await.unwrap();
        assert_eq!(plan.contains("ScalarIndexQuery"), complete, "{plan}");
        let batch = scan.try_into_batch().await.unwrap();
        assert_eq!(
            batch.num_rows(),
            1,
            "missing or duplicated row {value}: {plan}"
        );
        assert_eq!(batch["i"].as_primitive::<Int32Type>().value(0), value);
    }
}

#[rstest::rstest]
#[case::only_c(false)]
#[case::both_destinations(true)]
#[tokio::test]
async fn direct_destination_coverage_preserves_partial_index_queries(#[case] both: bool) {
    let mut dataset = fixture().await;
    let params = ScalarIndexParams::default();
    let sources: Vec<_> = dataset
        .fragments()
        .iter()
        .map(|fragment| fragment.id as u32)
        .collect();
    let mut segments = Vec::new();
    for source in sources {
        segments.push(
            CreateIndexBuilder::new(&mut dataset, &["i"], IndexType::BTree, &params)
                .name("i_idx".into())
                .replace(true)
                .fragments(vec![source])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments("i_idx", "i", segments)
        .await
        .unwrap();
    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;
    let covered: Vec<_> = dataset
        .fragments()
        .iter()
        .take(if both { 2 } else { 1 })
        .map(|fragment| fragment.id as u32)
        .collect();
    let direct = CreateIndexBuilder::new(&mut dataset, &["i"], IndexType::BTree, &params)
        .name("i_idx".into())
        .replace(true)
        .fragments(covered.clone())
        .execute_uncommitted()
        .await
        .unwrap();
    let mut indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    if !both {
        // No index path reaches D, but direct coverage of C must remain usable.
        indices.retain(|index| index.name == FRAG_REUSE_INDEX_NAME);
    }
    indices.push(direct.clone());
    persist_fixture(&mut dataset, indices).await;
    let usable = crate::index::scalar_logical::load_named_scalar_segments(&dataset, "i", "i_idx")
        .await
        .unwrap();
    assert_eq!(usable.len(), 1);
    assert_eq!(usable[0].uuid, direct.uuid);
    assert_eq!(
        usable[0].fragment_bitmap,
        Some(RoaringBitmap::from_iter(covered))
    );
    let mut scan = dataset.scan();
    scan.filter("i >= 0").unwrap();
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(plan.contains("ScalarIndexQuery"), "{plan}");
    let batch = scan.try_into_batch().await.unwrap();
    let mut values = batch["i"].as_primitive::<Int32Type>().values().to_vec();
    values.sort_unstable();
    assert_eq!(values, (0..8).collect::<Vec<_>>(), "{plan}");
}

#[tokio::test]
async fn projected_coverage_does_not_skip_address_translation() {
    let mut dataset = fixture().await;
    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;
    let mut indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    let index = indices
        .iter_mut()
        .find(|index| index.name == "i_idx")
        .unwrap();
    index.fragment_bitmap = Some(dataset.fragment_bitmap().as_ref().clone());
    dataset.index_cache.clear().await;
    let key = IndexMetadataKey {
        version: dataset.manifest.version,
        store_identity: &dataset.table_state.storage.store_prefix,
        e_tag: dataset.table_state.manifest_location.e_tag.as_deref(),
    };
    dataset
        .index_cache
        .insert_with_key(&key, Arc::new(indices))
        .await;
    for value in 0..8 {
        assert_eq!(
            dataset
                .count_rows(Some(format!("i = {value}")))
                .await
                .unwrap(),
            1
        );
    }
}

#[rstest::rstest]
#[case::inline(false)]
#[case::external(true)]
#[tokio::test]
async fn scalar_queries_translate_deleted_sources_and_lazy_blocks(
    #[case] external: bool,
    #[values(
        IndexType::BTree,
        IndexType::Bitmap,
        IndexType::ZoneMap,
        IndexType::BloomFilter
    )]
    index_type: IndexType,
) {
    let mut dataset = fixture_with_index(index_type).await;
    dataset.delete("i = 3").await.unwrap();
    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    let fri = install(&mut dataset, content, destinations, external).await;
    let mapping = FragmentReuseIndex::open(&dataset, &fri).await.unwrap();

    let index = dataset.load_index_by_name("i_idx").await.unwrap().unwrap();
    assert_eq!(
        index.fragment_bitmap.as_ref().unwrap(),
        dataset.fragment_bitmap().as_ref()
    );

    let plan = dataset
        .scan()
        .filter("i = 2")
        .unwrap()
        .explain_plan(false)
        .await
        .unwrap();
    assert!(plan.contains("ScalarIndexQuery"), "{plan}");
    for value in 0..8 {
        assert_eq!(
            dataset
                .count_rows(Some(format!("i = {value}")))
                .await
                .unwrap(),
            usize::from(value != 3)
        );
    }

    let metrics = lance_index::metrics::LocalMetricsCollector::default();
    crate::index::scalar::open_scalar_index(&dataset, "i", &index, &metrics)
        .await
        .unwrap();
    assert_eq!(
        metrics
            .index_loads
            .load(std::sync::atomic::Ordering::Relaxed),
        0
    );
    // Translated entries are keyed by the segment's translation identity, not
    // by the manifest snapshot: a snapshot whose path differs but whose
    // coverage, exclusions and mapping path are unchanged is a cache hit.
    let mut other_snapshot = dataset.clone();
    other_snapshot.table_state.manifest_location.path = dataset
        .table_state
        .base
        .clone()
        .join("_versions")
        .join("999.manifest");
    crate::index::scalar::open_scalar_index(&other_snapshot, "i", &index, &metrics)
        .await
        .unwrap();
    assert_eq!(
        metrics
            .index_loads
            .load(std::sync::atomic::Ordering::Relaxed),
        0,
        "a path-only snapshot change must not evict translated entries"
    );
    let inputs = [
        u64::from(RowAddress::new_from_parts(1, 3)),
        u64::from(RowAddress::new_from_parts(0, 2)),
        u64::from(RowAddress::new_from_parts(0, 2)),
        u64::from(RowAddress::new_from_parts(0, 3)),
    ];
    assert_eq!(
        mapping.remap_row_ids(&inputs).await.unwrap(),
        vec![
            Some(u64::from(RowAddress::new_from_parts(11, 2))),
            Some(u64::from(RowAddress::new_from_parts(10, 1))),
            Some(u64::from(RowAddress::new_from_parts(10, 1))),
            None
        ]
    );
}

#[rstest::rstest]
#[case::ngram(IndexType::NGram)]
#[case::inverted(IndexType::Inverted)]
#[tokio::test]
async fn text_indices_translate_through_the_shared_remapper(#[case] index_type: IndexType) {
    let batch = arrow_array::record_batch!(
        ("i", Int32, [0, 1, 2, 3, 4, 5, 6, 7]),
        (
            "text",
            Utf8,
            [
                Some("even"),
                Some("odd"),
                Some("even"),
                Some("odd"),
                None,
                Some("odd"),
                Some("even"),
                Some("odd")
            ]
        )
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    let mut dataset = Dataset::write(
        reader,
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 4,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    if index_type == IndexType::Inverted {
        dataset
            .create_index(
                &["text"],
                index_type,
                Some("text_idx".into()),
                &lance_index::scalar::InvertedIndexParams::default(),
                true,
            )
            .await
            .unwrap();
    } else {
        dataset
            .create_index(
                &["text"],
                index_type,
                Some("text_idx".into()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
    }
    dataset.delete("i = 3").await.unwrap();
    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;
    let index = dataset
        .load_index_by_name("text_idx")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        index.fragment_bitmap.as_ref().unwrap(),
        dataset.fragment_bitmap().as_ref()
    );
    for _ in 0..2 {
        let mut scan = dataset.scan();
        if index_type == IndexType::Inverted {
            scan.full_text_search(lance_index::scalar::FullTextSearchQuery::new("even".into()))
                .unwrap();
        } else {
            scan.filter("contains(text, 'even')").unwrap();
            let plan = scan.explain_plan(false).await.unwrap();
            assert!(plan.contains("ScalarIndexQuery"), "{plan}");
        }
        let result = scan.try_into_batch().await.unwrap();
        let actual = result
            .column_by_name("i")
            .unwrap()
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(actual, std::collections::BTreeSet::from([0, 2, 6]));
    }
}

#[rstest::rstest]
#[case::lazy(false)]
#[case::prewarmed(true)]
#[tokio::test]
async fn translated_fts_preserves_cached_state_after_request_end(#[case] prewarm: bool) {
    let mut dataset = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .col("text", lance_datagen::array::fill_utf8("hit".to_string()))
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(4))
        .await
        .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_idx".into()),
            &lance_index::scalar::InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;
    let indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    persist_fixture(&mut dataset, indices).await;
    let metadata = dataset
        .load_index_by_name("text_idx")
        .await
        .unwrap()
        .unwrap();
    if prewarm {
        dataset.prewarm_index("text_idx").await.unwrap();
    } else {
        dataset
            .open_scalar_index("text", &metadata.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
    }
    let before = crate::index::scalar::cached_scalar_index_container(&dataset, &metadata.uuid)
        .await
        .unwrap();
    let before = before
        .as_any()
        .downcast_ref::<lance_index::scalar::inverted::InvertedIndex>()
        .unwrap();
    for _ in 0..2 {
        let metrics = lance_index::metrics::LocalMetricsCollector::default();
        let index = dataset
            .open_scalar_index("text", &metadata.uuid, &metrics)
            .await
            .unwrap();
        let after = index
            .as_any()
            .downcast_ref::<lance_index::scalar::inverted::InvertedIndex>()
            .unwrap();
        assert_eq!(
            (
                metrics
                    .index_loads
                    .load(std::sync::atomic::Ordering::Relaxed),
                before.shares_prewarm_state(after),
            ),
            (0, true),
            "translated FTS must preserve cached state after its request ends"
        );
        let live = Arc::downgrade(&index);
        drop(index);
        assert!(live.upgrade().is_none());
        let mut scan = dataset.scan();
        scan.full_text_search(lance_index::scalar::FullTextSearchQuery::new("hit".into()))
            .unwrap();
        let result = scan.try_into_batch().await.unwrap();
        let mut values = result["i"].as_primitive::<Int32Type>().values().to_vec();
        values.sort_unstable();
        assert_eq!(values, (0..8).collect::<Vec<_>>());
    }
}

#[tokio::test]
async fn label_list_translates_values_and_null_rows() {
    let labels = arrow_array::ListArray::from_iter_primitive::<arrow_array::types::Int64Type, _, _>(
        (0..8).map(|i| {
            if i == 4 {
                None
            } else {
                Some(vec![Some(i % 2)])
            }
        }),
    );
    let batch = RecordBatch::try_from_iter([
        (
            "i",
            Arc::new(arrow_array::Int32Array::from_iter_values(0..8)) as arrow_array::ArrayRef,
        ),
        ("labels", Arc::new(labels) as arrow_array::ArrayRef),
    ])
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    let mut dataset = Dataset::write(
        reader,
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 4,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["labels"],
            IndexType::LabelList,
            Some("labels_idx".into()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    dataset.delete("i = 3").await.unwrap();
    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;
    for (predicate, expected) in [
        ("array_has_any(labels, [0])", vec![0, 2, 6]),
        ("NOT array_has_any(labels, [0])", vec![1, 5, 7]),
    ] {
        let mut scan = dataset.scan();
        scan.filter(predicate).unwrap();
        let plan = scan.explain_plan(false).await.unwrap();
        assert!(plan.contains("ScalarIndexQuery"), "{plan}");
        let result = scan.try_into_batch().await.unwrap();
        let actual = result
            .column_by_name("i")
            .unwrap()
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(actual, expected.into_iter().collect());
    }
}

#[cfg(feature = "geo")]
#[tokio::test]
async fn rtree_queries_translate_partition_addresses() {
    let geometry_type = LineStringType::new(Dimension::XY, Default::default());
    let mut geometry = LineStringBuilder::new(geometry_type.clone());
    for i in 0..8 {
        let line = line_string![(x: i as f64, y: 0.0), (x: i as f64, y: 1.0)];
        geometry
            .push_line_string((i != 7).then_some(&line))
            .unwrap();
    }
    let batch = RecordBatch::try_new(
        Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("i", arrow_schema::DataType::Int32, false),
            geometry_type.to_field("geometry", true),
        ])),
        vec![
            Arc::new(arrow_array::Int32Array::from_iter_values(0..8)),
            geometry.finish().to_array_ref(),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 4,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["geometry"],
            IndexType::RTree,
            Some("geometry_idx".into()),
            &ScalarIndexParams::new("RTree".into()),
            true,
        )
        .await
        .unwrap();
    dataset.delete("i = 1").await.unwrap();
    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;
    let sql = "SELECT i FROM dataset WHERE ST_Intersects(geometry, ST_GeomFromText('LINESTRING (0 0.5, 6 0.5)')) ORDER BY i";
    let batches = dataset
        .sql(sql)
        .build()
        .await
        .unwrap()
        .into_batch_records()
        .await
        .unwrap();
    let ids: Vec<_> = batches
        .iter()
        .flat_map(|batch| {
            batch["i"]
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .copied()
        })
        .collect();
    assert_eq!(ids, vec![0, 2, 3, 4, 5, 6]);
    let plan = dataset
        .sql(&format!("EXPLAIN {sql}"))
        .build()
        .await
        .unwrap()
        .into_batch_records()
        .await
        .unwrap();
    let plan = arrow::util::pretty::pretty_format_batches(&plan)
        .unwrap()
        .to_string();
    assert!(plan.contains("ScalarIndexQuery"), "{plan}");
    assert_eq!(
        dataset
            .count_rows(Some("geometry IS NULL".into()))
            .await
            .unwrap(),
        1
    );
}

#[cfg(feature = "geo")]
#[rstest::rstest]
#[tokio::test]
async fn assigned_rtree_tagged_contributors(
    #[values(false, true)] stable: bool,
    #[values(false, true)] unsupported_history: bool,
) {
    let geometry_type = LineStringType::new(Dimension::XY, Default::default());
    let mut geometry = LineStringBuilder::new(geometry_type.clone());
    for i in 0..8 {
        let line = line_string![(x: i as f64, y: 0.0), (x: i as f64, y: 1.0)];
        geometry
            .push_line_string((i != 3 && i != 6).then_some(&line))
            .unwrap();
    }
    let batch = arrow_array::record_batch!(("i", Int32, [0, 1, 2, 3, 4, 5, 6, 7]))
        .unwrap()
        .try_with_column(
            geometry_type.to_field("geometry", true),
            geometry.finish().to_array_ref(),
        )
        .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 4,
            enable_stable_row_ids: stable,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::RTree);
    let original = dataset.fragment_bitmap().as_ref().clone();
    let mut staged = Vec::new();
    for fragment in original.iter() {
        staged.push(
            CreateIndexBuilder::new(&mut dataset, &["geometry"], IndexType::RTree, &params)
                .name("geometry_idx".into())
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments("geometry_idx", "geometry", staged)
        .await
        .unwrap();
    let stored = dataset.load_indices_by_name("geometry_idx").await.unwrap();
    assert_eq!(stored.len(), 2);
    assert!(
        stored[0]
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .is_disjoint(stored[1].fragment_bitmap.as_ref().unwrap())
    );
    let uuids = stored.iter().map(|s| s.uuid).collect::<Vec<_>>();
    let (mut transition, mut destinations) = prepare(&dataset).await;
    if stable {
        // The shared partition writer fixture writes new data files. Preserve
        // the actual source stable identities when assembling this reader snapshot.
        let mut scan = dataset.scan();
        scan.with_row_id().project(&["i"]).unwrap();
        let source = scan.try_into_batch().await.unwrap();
        let values = source["i"].as_primitive::<Int32Type>();
        let ids = source[lance_core::ROW_ID].as_primitive::<UInt64Type>();
        for (label, destination) in destinations.iter_mut().enumerate() {
            let retained = values
                .values()
                .iter()
                .zip(ids.values().iter())
                .filter_map(|(i, id)| ((*i % 2) as usize == label).then_some(*id))
                .collect::<Vec<_>>();
            assert_eq!(retained.len(), destination.physical_rows.unwrap());
            destination.row_id_meta = Some(lance_table::format::RowIdMeta::Inline(
                lance_table::rowids::write_row_ids(&lance_table::rowids::RowIdSequence::from(
                    retained.as_slice(),
                ))
                .into(),
            ));
        }
    }
    let rewritten: RoaringBitmap = destinations.iter().map(|f| f.id as u32).collect();
    let mut identity_geometry = LineStringBuilder::new(geometry_type.clone());
    identity_geometry
        .push_line_string(Some(&line_string![(x: 8.0, y: 0.0), (x: 8.0, y: 1.0)]))
        .unwrap();
    let appended = arrow_array::record_batch!(("i", Int32, [8]))
        .unwrap()
        .try_with_column(
            geometry_type.to_field("geometry", true),
            identity_geometry.finish().to_array_ref(),
        )
        .unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(appended.clone())], appended.schema()),
            None,
        )
        .await
        .unwrap();
    let untouched = dataset
        .fragments()
        .iter()
        .max_by_key(|f| f.id)
        .unwrap()
        .clone();
    let identity = CreateIndexBuilder::new(&mut dataset, &["geometry"], IndexType::RTree, &params)
        .name("geometry_idx".into())
        .replace(true)
        .fragments(vec![untouched.id as u32])
        .execute_uncommitted()
        .await
        .unwrap();
    destinations.push(untouched.clone());
    let content = if unsupported_history {
        transition.mapping = None;
        let mut raw = transition.encode_to_vec();
        raw.extend(field(17, b"future mapping"));
        field(2, &raw)
    } else {
        InlineContent {
            legacy_versions: vec![],
            transitions: vec![transition],
        }
        .encode_to_vec()
    };
    install(&mut dataset, content, destinations, false).await;
    let mut indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    indices.push(identity.clone());
    if stable {
        let mut manifest = dataset.manifest.as_ref().clone();
        lance_table_runtime::frag_reuse::apply_frag_reuse_with_stable_row_ids_flag(
            &mut manifest,
            &indices,
        );
        let location = dataset.manifest_location().clone();
        dataset
            .table_state
            .set_manifest(&mut dataset.manifest, Arc::new(manifest), location);
    }
    persist_fixture(&mut dataset, indices).await;
    let dataset = Arc::new(dataset);
    let planner = lance_datafusion::planner::Planner::new(Arc::new(arrow_schema::Schema::from(
        dataset.schema(),
    )));
    if unsupported_history {
        // An unknown transition prevents proving identity too; the shared
        // reader must exclude every contributor rather than guess its age.
        assert!(
            dataset
                .load_indices_by_name("geometry_idx")
                .await
                .unwrap()
                .is_empty()
        );
        for sql in [
            "geometry IS NULL",
            "ST_Intersects(geometry, ST_GeomFromText('POINT (100 100)'))",
        ] {
            let expr = planner
                .optimize_expr(planner.parse_filter(sql).unwrap())
                .unwrap();
            let error = evaluate_assigned_scalar_filter(
                &dataset,
                "geometry_idx",
                &expr,
                dataset.fragment_bitmap(),
                &uuids,
                &[],
            )
            .await
            .unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains("not committed"));
        }
        return;
    }
    let derived = dataset.load_indices_by_name("geometry_idx").await.unwrap();
    for uuid in &uuids {
        assert_eq!(
            derived
                .iter()
                .find(|s| s.uuid == *uuid)
                .unwrap()
                .fragment_bitmap
                .as_ref()
                .unwrap(),
            &rewritten
        );
    }
    let universe = dataset
        .fragments()
        .iter()
        .flat_map(|f| {
            (0..f.physical_rows.unwrap() as u32).map(move |offset| {
                u64::from(lance_core::utils::address::RowAddress::new_from_parts(
                    f.id as u32,
                    offset,
                ))
            })
        })
        .collect::<Vec<_>>();
    let membership = |mask: &RowAddrMask| {
        universe
            .iter()
            .copied()
            .filter(|a| mask.selected(*a))
            .collect::<Vec<_>>()
    };
    for fragment in dataset
        .fragments()
        .iter()
        .filter(|f| rewritten.contains(f.id as u32))
    {
        let mut scan = dataset.scan();
        scan.with_fragments(vec![fragment.clone()])
            .project(&["i"])
            .unwrap();
        let batch = scan.try_into_batch().await.unwrap();
        let sources: RoaringBitmap = batch["i"]
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .map(|i| (*i / 4) as u32)
            .collect();
        assert_eq!(sources.len(), 2);
    }
    for (sql, exact, expected_ids) in [
        ("geometry IS NULL", true, vec![3, 6]),
        (
            "ST_Intersects(geometry, ST_GeomFromText('LINESTRING (0 0.5, 7 0.5)'))",
            false,
            vec![0, 1, 2, 4, 5, 7],
        ),
        (
            "ST_Intersects(geometry, ST_GeomFromText('POINT (100 100)'))",
            false,
            vec![],
        ),
    ] {
        let expr = planner
            .optimize_expr(planner.parse_filter(sql).unwrap())
            .unwrap();
        let mut scan = dataset.scan();
        scan.filter(sql)
            .unwrap()
            .project(&["i"])
            .unwrap()
            .with_row_address()
            .use_scalar_index(false);
        let truth = scan.try_into_batch().await.unwrap();
        let mut ids = truth["i"].as_primitive::<Int32Type>().values().to_vec();
        ids.sort_unstable();
        assert_eq!(ids, expected_ids);
        let mut expected = truth[ROW_ADDR]
            .as_primitive::<UInt64Type>()
            .values()
            .to_vec();
        expected.sort_unstable();
        for assignment in [&uuids[..1], &uuids[1..], uuids.as_slice()] {
            let (bounds, covered) = evaluate_assigned_scalar_filter(
                &dataset,
                "geometry_idx",
                &expr,
                &rewritten,
                assignment,
                &[],
            )
            .await
            .unwrap();
            assert_eq!(bounds.domain, MaskDomain::RowAddress);
            if assignment.len() == 2 {
                assert_eq!(covered, rewritten);
                assert_eq!(bounds.is_exact(), exact);
                assert_eq!(membership(&bounds.upper), expected);
                if exact {
                    assert_eq!(membership(&bounds.lower), expected);
                } else {
                    assert!(membership(&bounds.lower).is_empty());
                }
            } else {
                assert!(!bounds.is_exact());
                assert!(covered.is_empty());
                assert!(membership(&bounds.lower).is_empty());
                assert_eq!(
                    membership(&bounds.upper),
                    universe
                        .iter()
                        .copied()
                        .filter(|a| rewritten.contains(
                            lance_core::utils::address::RowAddress::from(*a).fragment_id()
                        ))
                        .collect::<Vec<_>>()
                );
            }
            let batch = bounds
                .serialize(&covered, IndexExprResultWireFormat::TwoMask)
                .unwrap();
            let (decoded, coverage) = IndexExprResult::deserialize(&batch).unwrap();
            assert_eq!(decoded.is_exact(), bounds.is_exact());
            assert_eq!(decoded.lower, bounds.lower);
            assert_eq!(decoded.upper, bounds.upper);
            assert_eq!(coverage, covered);
        }
    }
    let own = RoaringBitmap::from_iter([untouched.id as u32]);
    for (sql, exact) in [
        ("geometry IS NULL", true),
        (
            "ST_Intersects(geometry, ST_GeomFromText('POINT (8 0.5)'))",
            false,
        ),
        (
            "ST_Intersects(geometry, ST_GeomFromText('POINT (100 100)'))",
            false,
        ),
    ] {
        let expr = planner
            .optimize_expr(planner.parse_filter(sql).unwrap())
            .unwrap();
        let (bounds, covered) = evaluate_assigned_scalar_filter(
            &dataset,
            "geometry_idx",
            &expr,
            &own,
            &[identity.uuid],
            &[],
        )
        .await
        .unwrap();
        assert_eq!(covered, own);
        assert_eq!(bounds.is_exact(), exact);
        assert_eq!(bounds.domain, MaskDomain::RowAddress);
        let mut scan = dataset.scan();
        scan.with_fragments(vec![untouched.clone()])
            .filter(sql)
            .unwrap()
            .project(&["i"])
            .unwrap()
            .with_row_address()
            .use_scalar_index(false);
        let truth = scan.try_into_batch().await.unwrap();
        assert_eq!(
            membership(&bounds.upper),
            truth[ROW_ADDR]
                .as_primitive::<UInt64Type>()
                .values()
                .to_vec()
        );
        let (unknown, covered) = evaluate_assigned_scalar_filter(
            &dataset,
            "geometry_idx",
            &expr,
            dataset.fragment_bitmap(),
            &[identity.uuid],
            &[],
        )
        .await
        .unwrap();
        assert!(!unknown.is_exact());
        assert!(covered.is_empty());
        assert!(membership(&unknown.lower).is_empty());
        assert_eq!(membership(&unknown.upper), universe);
    }
}

#[cfg(feature = "geo")]
#[tokio::test]
async fn assigned_rtree_legacy_v0_fri_is_excluded() {
    let dir = crate::utils::test::copy_test_data_to_tmp(
        "v14.0.2/rtree_row_id_domain/rtree_row_id_domain.lance",
    )
    .unwrap();
    let mut dataset = Dataset::open(&dir.path_str()).await.unwrap();
    let stored = dataset.load_indices_by_name("geometry_idx").await.unwrap();
    assert_eq!(stored.len(), 2);
    assert!(dataset.manifest.uses_stable_row_ids() && stored.iter().all(|s| s.index_version == 0));
    let fragments = dataset.fragments().as_ref().clone();
    install(
        &mut dataset,
        InlineContent::default().encode_to_vec(),
        fragments,
        false,
    )
    .await;
    assert!(
        dataset
            .load_indices_by_name("geometry_idx")
            .await
            .unwrap()
            .is_empty()
    );
    let dataset = Arc::new(dataset);
    let error = evaluate_assigned_scalar_filter(
        &dataset,
        "geometry_idx",
        &datafusion_expr::col("geometry").is_null(),
        dataset.fragment_bitmap(),
        &stored.iter().map(|s| s.uuid).collect::<Vec<_>>(),
        &[],
    )
    .await
    .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(error.to_string().contains("not committed"));
}

// v0: a compaction re-keys every older segment; a segment remapped after it
// stays warm through the trim.
#[tokio::test]
async fn v0_history_keeps_remapped_segments_warm_through_trim() {
    fn rows(values: std::ops::Range<i32>) -> RecordBatch {
        let ints = || Arc::new(arrow_array::Int32Array::from_iter_values(values.clone()));
        let vectors = arrow_array::FixedSizeListArray::from_iter_primitive::<
            arrow_array::types::Float32Type,
            _,
            _,
        >(values.clone().map(|v| Some(vec![Some(v as f32); 4])), 4);
        RecordBatch::try_from_iter([
            ("i", ints() as arrow_array::ArrayRef),
            ("j", ints() as arrow_array::ArrayRef),
            ("vector", Arc::new(vectors) as arrow_array::ArrayRef),
        ])
        .unwrap()
    }
    async fn index_loads(dataset: &Dataset, column: &str, name: &str) -> usize {
        let indices = dataset.load_indices().await.unwrap();
        let index = indices.iter().find(|index| index.name == name).unwrap();
        let metrics = lance_index::metrics::LocalMetricsCollector::default();
        if column == "vector" {
            // The generic open must also reuse portable state after a remap.
            dataset
                .open_generic_index(column, &index.uuid, &metrics)
                .await
                .unwrap();
        } else {
            crate::index::scalar::open_scalar_index(dataset, column, index, &metrics)
                .await
                .unwrap();
        }
        metrics
            .index_loads
            .load(std::sync::atomic::Ordering::Relaxed)
    }
    async fn assert_queries(dataset: &Dataset) {
        for (column, value) in [("i", 5), ("i", 100), ("j", 101)] {
            let filter = format!("{column} = {value}");
            assert_eq!(dataset.count_rows(Some(filter)).await.unwrap(), 1);
        }
        for value in [5, 100] {
            let query = arrow_array::Float32Array::from(vec![value as f32; 4]);
            let mut scan = dataset.scan();
            scan.nearest("vector", &query, 1).unwrap();
            let batch = scan.try_into_batch().await.unwrap();
            assert_eq!(batch["i"].as_primitive::<Int32Type>().value(0), value);
        }
    }
    async fn history(dataset: &Dataset) -> Uuid {
        let indices = crate::index::loading::load_all_indices(dataset)
            .await
            .unwrap();
        super::super::frag_reuse::v0_cache_identity(dataset, fri_entry(&indices))
    }

    // i_idx and vector_idx cover two full fragments; j_idx alone covers two
    // one-row fragments, which compaction merges.
    let initial = rows(0..12);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(initial.clone())], initial.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 6,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let btree = ScalarIndexParams::default();
    let ivf_flat = crate::index::vector::VectorIndexParams::ivf_flat(
        1,
        lance_linalg::distance::DistanceType::L2,
    );
    dataset
        .create_index(&["i"], IndexType::BTree, Some("i_idx".into()), &btree, true)
        .await
        .unwrap();
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vector_idx".into()),
            &ivf_flat,
            true,
        )
        .await
        .unwrap();
    for value in [100, 101] {
        let appended = rows(value..value + 1);
        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(appended.clone())], appended.schema()),
                None,
            )
            .await
            .unwrap();
    }
    dataset
        .create_index(&["j"], IndexType::BTree, Some("j_idx".into()), &btree, true)
        .await
        .unwrap();
    let segments = [("i", "i_idx"), ("vector", "vector_idx"), ("j", "j_idx")];
    for (column, name) in segments {
        assert_eq!(index_loads(&dataset, column, name).await, 1, "{name}");
    }

    crate::dataset::optimize::compact_files(
        &mut dataset,
        crate::dataset::optimize::CompactionOptions {
            target_rows_per_fragment: 6,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(assert_legacy_metadata(&dataset).await.is_some());
    for (column, name) in segments {
        assert_eq!(
            index_loads(&dataset, column, name).await,
            usize::from(column != "vector"),
            "portable vector state survives; scalar decoded content still reloads: {name}"
        );
        assert_eq!(
            index_loads(&dataset, column, name).await,
            0,
            "{name} is warm"
        );
    }
    assert_queries(&dataset).await;

    let compacted = history(&dataset).await;
    crate::dataset::optimize::remapping::remap_column_index(
        &mut dataset,
        &["j"],
        Some("j_idx".into()),
    )
    .await
    .unwrap();
    assert_eq!(index_loads(&dataset, "j", "j_idx").await, 1);
    crate::dataset::index::frag_reuse::cleanup_frag_reuse_index(&mut dataset)
        .await
        .unwrap();
    assert_ne!(
        history(&dataset).await,
        compacted,
        "the trim changes the history"
    );
    assert_eq!(
        index_loads(&dataset, "j", "j_idx").await,
        0,
        "j_idx stays warm"
    );
    assert_queries(&dataset).await;
}

async fn assert_legacy_metadata(dataset: &Dataset) -> Option<IndexMetadata> {
    let flag = lance_table::feature_flags::FLAG_FRAGMENT_REUSE_INDEX;
    assert_eq!(dataset.manifest.reader_feature_flags & flag, 0);
    assert_eq!(dataset.manifest.writer_feature_flags & flag, 0);
    let indices = crate::index::loading::load_all_indices(dataset)
        .await
        .unwrap();
    let fri = indices
        .iter()
        .find(|index| index.name == FRAG_REUSE_INDEX_NAME);
    for index in indices
        .iter()
        .filter(|index| index.name != FRAG_REUSE_INDEX_NAME)
    {
        let resolved =
            super::super::frag_reuse::open_row_id_remapping(dataset, index, &NoOpMetricsCollector)
                .await
                .unwrap();
        if let Some(fri) = fri {
            assert_eq!(fri.index_version, 0);
            let legacy = dataset
                .open_frag_reuse_index(&NoOpMetricsCollector)
                .await
                .unwrap()
                .unwrap();
            let Some((uuid, remapping)) = resolved else {
                // Cleared v0 histories only omit remapping for eligible
                // BloomFilter segments.
                assert!(index.fragment_bitmap.is_some());
                assert_eq!(
                    index.index_details.as_ref().and_then(|details| {
                        lance_table::format::IndexDetailsType::from_url(&details.type_url)
                    }),
                    Some(lance_table::format::IndexDetailsType::BloomFilter)
                );
                assert!(legacy.details.versions.is_empty());
                assert!(legacy.is_empty());
                continue;
            };
            assert_eq!(
                uuid,
                super::super::frag_reuse::v0_cache_identity(dataset, fri)
            );
            let super::super::frag_reuse::ResolvedRemapping::V0 { remapper, .. } = remapping else {
                panic!("V1 must use the synchronous remapper");
            };
            for version in &legacy.details.versions {
                for group in &version.groups {
                    for source in &group.old_frags {
                        for offset in 0..source.physical_rows {
                            let address =
                                RowAddress::new_from_parts(source.id as u32, offset as u32).into();
                            assert_eq!(
                                remapper.remap_row_id(address),
                                legacy.remap_row_id(address)
                            );
                        }
                    }
                }
            }
        } else {
            assert!(resolved.is_none());
        }
    }
    fri.cloned()
}

// Exercise external history with the exact InlineContent bytes emitted by
// the legacy writer, without manufacturing a 200-KB history in every test.
async fn externalize_legacy_history(dataset: &mut Dataset) {
    let mut indices = crate::index::loading::load_all_indices(dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    let fri = indices
        .iter_mut()
        .find(|index| index.name == FRAG_REUSE_INDEX_NAME)
        .unwrap();
    let mut details: pb::FragmentReuseIndexDetails =
        fri.index_details.as_ref().unwrap().to_msg().unwrap();
    let Some(pb::fragment_reuse_index_details::Content::Inline(content)) = details.content.take()
    else {
        panic!("expected inline legacy writer output");
    };
    assert!(content.transitions.is_empty());
    let bytes = content.encode_to_vec();
    // A fresh identity prevents a previously opened inline history from
    // satisfying this test through the shared session cache.
    fri.uuid = Uuid::new_v4();
    let name = "legacy-external.binpb";
    let path = dataset.indices_dir().join(fri.uuid.to_string()).join(name);
    let mut writer = dataset.table_state.storage.create(&path).await.unwrap();
    writer.write_all(&bytes).await.unwrap();
    writer.shutdown().await.unwrap();
    details.content = Some(pb::fragment_reuse_index_details::Content::External(
        pb::ExternalFile {
            path: name.into(),
            offset: 0,
            size: bytes.len() as u64,
        },
    ));
    fri.index_details = Some(Arc::new(prost_types::Any::from_msg(&details).unwrap()));
    persist_fixture(dataset, indices).await;
}

async fn assert_legacy_scalar_queries(dataset: &Dataset) {
    assert_legacy_metadata(dataset).await;
    let index = dataset
        .load_index_by_name("value_idx")
        .await
        .unwrap()
        .unwrap();
    // Force loading even when the planner chooses a scan for a small fixture.
    dataset
        .open_scalar_index("value", &index.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    for filter in ["value = 2", "value IS NULL", "value >= 2"] {
        let mut scan = dataset.scan();
        scan.use_scalar_index(false)
            .filter(filter)
            .unwrap()
            .project(&["id"])
            .unwrap();
        let expected = scan.try_into_batch().await.unwrap();
        let ids = |batch: &RecordBatch| {
            batch["id"]
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .copied()
                .collect::<std::collections::BTreeSet<_>>()
        };
        for _ in 0..2 {
            let actual = dataset
                .scan()
                .filter(filter)
                .unwrap()
                .project(&["id"])
                .unwrap()
                .try_into_batch()
                .await
                .unwrap();
            assert_eq!(
                ids(&actual),
                ids(&expected),
                "filter {filter}, version {}",
                dataset.version_id()
            );
        }
    }
}

#[rstest::rstest]
#[case::btree_inline(IndexType::BTree, false)]
#[case::btree_external(IndexType::BTree, true)]
#[case::bitmap(IndexType::Bitmap, false)]
#[case::zonemap(IndexType::ZoneMap, false)]
#[case::bloom(IndexType::BloomFilter, false)]
#[tokio::test]
async fn legacy_scalar_lifecycle_never_enters_new_reader(
    #[case] index_type: IndexType,
    #[case] external: bool,
    #[values(false, true)] defer_index_remap: bool,
) {
    // Boxed for CI clippy `large_futures`: the lifecycle future grew past 16 KiB.
    Box::pin(lance_index::scalar::LEGACY_TRAFFIC_ONLY.scope(
        (),
        LEGACY_READER_ONLY.scope((), async {
            let batch = arrow_array::record_batch!(
                ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
                (
                    "value",
                    Int32,
                    [
                        Some(0),
                        None,
                        Some(2),
                        Some(3),
                        None,
                        Some(2),
                        Some(6),
                        Some(7),
                        None,
                        Some(2),
                        Some(10),
                        Some(11)
                    ]
                )
            )
            .unwrap();
            let mut dataset = Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
                "memory://",
                Some(WriteParams {
                    max_rows_per_file: 3,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            dataset
                .create_index(
                    &["value"],
                    index_type,
                    Some("value_idx".into()),
                    &ScalarIndexParams::default(),
                    true,
                )
                .await
                .unwrap();
            assert!(assert_legacy_metadata(&dataset).await.is_none());
            assert_legacy_scalar_queries(&dataset).await;
            crate::dataset::optimize::compact_files(
                &mut dataset,
                crate::dataset::optimize::CompactionOptions {
                    target_rows_per_fragment: 6,
                    defer_index_remap,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            assert_eq!(
                assert_legacy_metadata(&dataset).await.is_some(),
                defer_index_remap
            );
            if external && defer_index_remap {
                externalize_legacy_history(&mut dataset).await;
            }
            assert_legacy_scalar_queries(&dataset).await;
            let first = dataset.clone();
            dataset.delete("id = 2").await.unwrap();
            assert_legacy_scalar_queries(&dataset).await;
            let appended =
                arrow_array::record_batch!(("id", Int32, [12]), ("value", Int32, [Some(2)]))
                    .unwrap();
            dataset
                .append(
                    RecordBatchIterator::new(vec![Ok(appended.clone())], appended.schema()),
                    None,
                )
                .await
                .unwrap();
            assert_legacy_scalar_queries(&dataset).await;
            dataset.optimize_indices(&Default::default()).await.unwrap();
            assert_legacy_scalar_queries(&dataset).await;
            crate::dataset::optimize::compact_files(
                &mut dataset,
                crate::dataset::optimize::CompactionOptions {
                    target_rows_per_fragment: 100,
                    defer_index_remap,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            assert_legacy_scalar_queries(&dataset).await;
            // Checkout shares the session cache, but must use its own FRI history.
            let historical = dataset.checkout_version(first.version_id()).await.unwrap();
            assert!(Arc::ptr_eq(&historical.session(), &dataset.session()));
            assert_legacy_scalar_queries(&historical).await;
            assert_legacy_scalar_queries(&dataset).await;
            dataset.index_statistics("value_idx").await.unwrap();
            if defer_index_remap {
                dataset
                    .index_statistics(FRAG_REUSE_INDEX_NAME)
                    .await
                    .unwrap();
            }
            let before_remap = dataset.version_id();
            let result = crate::dataset::optimize::remapping::remap_column_index(
                &mut dataset,
                &["value"],
                Some("value_idx".into()),
            )
            .await;
            if defer_index_remap {
                result.unwrap();
            } else {
                let error = result.unwrap_err();
                assert!(matches!(error, Error::NotSupported { .. }));
                assert!(error.to_string().contains("Fragment reuse index not found"));
                assert_eq!(dataset.version_id(), before_remap);
            }
            assert_legacy_scalar_queries(&dataset).await;
            crate::dataset::index::frag_reuse::cleanup_frag_reuse_index(&mut dataset)
                .await
                .unwrap();
            assert_legacy_scalar_queries(&dataset).await;
        }),
    ))
    .await;
}

#[tokio::test]
async fn legacy_reader_guard_rejects_new_entry_points() {
    let dataset = fixture().await;
    let index = dataset.load_index_by_name("i_idx").await.unwrap().unwrap();
    LEGACY_READER_ONLY
        .scope((), async {
            let Err(error) = FragmentReuseIndex::open(&dataset, &index).await else {
                panic!("guard must reject new reader construction");
            };
            assert!(matches!(error, Error::Internal { .. }));
            assert!(
                error
                    .to_string()
                    .contains("V1 operation entered the new FRI reader")
            );
            let error = load_ledger(&dataset, &index).await.unwrap_err();
            assert!(matches!(error, Error::Internal { .. }));
            assert!(
                error
                    .to_string()
                    .contains("V1 operation entered the new FRI reader")
            );
        })
        .await;
}

#[rstest::rstest]
#[case::inline(false)]
#[case::external(true)]
#[tokio::test]
async fn released_v1_dataset_uses_legacy_reader(#[case] external: bool) {
    LEGACY_READER_ONLY
        .scope((), async {
            let dir = crate::utils::test::copy_test_data_to_tmp(
                "fri_straddle_pre_6610/fri_straddle_dataset",
            )
            .unwrap();
            let mut dataset = Dataset::open(dir.std_path().to_str().unwrap())
                .await
                .unwrap();
            let initial_rows = dataset.count_rows(None).await.unwrap();
            assert!(assert_legacy_metadata(&dataset).await.is_some());
            if external {
                externalize_legacy_history(&mut dataset).await;
            }
            for _ in 0..2 {
                let index = crate::index::loading::load_all_indices(&dataset)
                    .await
                    .unwrap()
                    .iter()
                    .find(|index| index.name != FRAG_REUSE_INDEX_NAME)
                    .unwrap()
                    .clone();
                dataset
                    .open_vector_index("vec", &index.uuid, &NoOpMetricsCollector)
                    .await
                    .unwrap();
                assert_eq!(
                    dataset
                        .count_rows(Some("vec IS NOT NULL".into()))
                        .await
                        .unwrap(),
                    initial_rows
                );
                assert_legacy_metadata(&dataset).await;
            }
            let before_append = dataset.clone();
            let batch = dataset
                .scan()
                .limit(Some(1), None)
                .unwrap()
                .try_into_batch()
                .await
                .unwrap();
            dataset
                .append(
                    RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
                    None,
                )
                .await
                .unwrap();
            assert_legacy_metadata(&dataset).await;
            assert_eq!(dataset.count_rows(None).await.unwrap(), initial_rows + 1);
            let historical = dataset
                .checkout_version(before_append.version_id())
                .await
                .unwrap();
            assert!(Arc::ptr_eq(&dataset.session(), &historical.session()));
            assert_legacy_metadata(&historical).await;
            assert_eq!(historical.count_rows(None).await.unwrap(), initial_rows);
        })
        .await;
}

async fn assert_legacy_vector_queries(dataset: &Dataset) {
    assert_legacy_metadata(dataset).await;
    let index = dataset
        .load_index_by_name("vector_idx")
        .await
        .unwrap()
        .unwrap();
    dataset
        .open_vector_index("vector", &index.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let query = arrow_array::Float32Array::from(vec![5.25, 5.25, 5.25, 5.25]);
    let mut scan = dataset.scan();
    scan.nearest("vector", &query, 3)
        .unwrap()
        .use_index(false)
        .project(&["id"])
        .unwrap();
    let expected = scan.try_into_batch().await.unwrap();
    let ids = |batch: &RecordBatch| {
        batch["id"]
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>()
    };
    for _ in 0..2 {
        let mut scan = dataset.scan();
        scan.nearest("vector", &query, 3)
            .unwrap()
            .project(&["id"])
            .unwrap();
        assert!(scan.explain_plan(false).await.unwrap().contains("ANN"));
        let result = scan.try_into_batch().await.unwrap();
        // IVF-Flat with one partition is exact: recall must be 1.0.
        assert_eq!(ids(&result), ids(&expected));
    }
}

#[rstest::rstest]
#[case::eager(false, false)]
#[case::deferred_inline(true, false)]
#[case::deferred_external(true, true)]
#[tokio::test]
async fn legacy_vector_lifecycle_never_enters_new_reader(
    #[case] defer_index_remap: bool,
    #[case] external: bool,
) {
    // Boxed for CI clippy `large_futures`: the lifecycle future grew past 16 KiB.
    Box::pin(lance_index::scalar::LEGACY_TRAFFIC_ONLY.scope(
        (),
        LEGACY_READER_ONLY.scope((), async {
            let vectors = arrow_array::FixedSizeListArray::from_iter_primitive::<
                arrow_array::types::Float32Type,
                _,
                _,
            >((0..12).map(|id| Some(vec![Some(id as f32); 4])), 4);
            let batch = RecordBatch::try_from_iter([
                (
                    "id",
                    Arc::new(arrow_array::Int32Array::from_iter_values(0..12))
                        as arrow_array::ArrayRef,
                ),
                ("vector", Arc::new(vectors) as arrow_array::ArrayRef),
            ])
            .unwrap();
            let mut dataset = Dataset::write(
                RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
                "memory://",
                Some(WriteParams {
                    max_rows_per_file: 3,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            let params = crate::index::vector::VectorIndexParams::ivf_flat(
                1,
                lance_linalg::distance::DistanceType::L2,
            );
            dataset
                .create_index(
                    &["vector"],
                    IndexType::Vector,
                    Some("vector_idx".into()),
                    &params,
                    true,
                )
                .await
                .unwrap();
            assert!(assert_legacy_metadata(&dataset).await.is_none());
            assert_legacy_vector_queries(&dataset).await;
            crate::dataset::optimize::compact_files(
                &mut dataset,
                crate::dataset::optimize::CompactionOptions {
                    target_rows_per_fragment: 6,
                    defer_index_remap,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            assert_eq!(
                assert_legacy_metadata(&dataset).await.is_some(),
                defer_index_remap
            );
            if external && defer_index_remap {
                externalize_legacy_history(&mut dataset).await;
            }
            assert_legacy_vector_queries(&dataset).await;
            let first = dataset.clone();
            dataset.delete("id = 5").await.unwrap();
            assert_legacy_vector_queries(&dataset).await;
            let appended = batch.slice(11, 1);
            dataset
                .append(
                    RecordBatchIterator::new(vec![Ok(appended.clone())], appended.schema()),
                    None,
                )
                .await
                .unwrap();
            assert_legacy_vector_queries(&dataset).await;
            // Merge-all keeps a single segment, which the query helper
            // expects when reopening the index by name.
            dataset
                .optimize_indices(&lance_index::optimize::OptimizeOptions::merge(usize::MAX))
                .await
                .unwrap();
            assert_legacy_vector_queries(&dataset).await;
            crate::dataset::optimize::compact_files(
                &mut dataset,
                crate::dataset::optimize::CompactionOptions {
                    target_rows_per_fragment: 100,
                    defer_index_remap,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            dataset.prewarm_index("vector_idx").await.unwrap();
            assert_legacy_vector_queries(&dataset).await;
            let historical = dataset.checkout_version(first.version_id()).await.unwrap();
            assert!(Arc::ptr_eq(&dataset.session(), &historical.session()));
            assert_legacy_vector_queries(&historical).await;
            assert_legacy_vector_queries(&dataset).await;
            dataset.index_statistics("vector_idx").await.unwrap();
            let before_remap = dataset.version_id();
            let result = crate::dataset::optimize::remapping::remap_column_index(
                &mut dataset,
                &["vector"],
                Some("vector_idx".into()),
            )
            .await;
            if defer_index_remap {
                result.unwrap();
            } else {
                let error = result.unwrap_err();
                assert!(matches!(error, Error::NotSupported { .. }));
                assert!(error.to_string().contains("Fragment reuse index not found"));
                assert_eq!(dataset.version_id(), before_remap);
            }
            crate::dataset::index::frag_reuse::cleanup_frag_reuse_index(&mut dataset)
                .await
                .unwrap();
            assert_legacy_vector_queries(&dataset).await;
        }),
    ))
    .await;
}

#[tokio::test]
async fn released_legacy_fri_keeps_version_zero_on_append() {
    let dir =
        crate::utils::test::copy_test_data_to_tmp("fri_straddle_pre_6610/fri_straddle_dataset")
            .unwrap();
    let uri = dir.std_path().to_str().unwrap();
    let mut dataset = Dataset::open(uri).await.unwrap();
    let indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap();
    let fri = indices
        .iter()
        .find(|index| index.name == FRAG_REUSE_INDEX_NAME)
        .unwrap();
    assert_eq!(fri.index_version, 0);
    // Decode the released writer's actual Any, not a reserialized modern protobuf.
    let ledger = load_ledger(&dataset, fri).await.unwrap();
    assert!(!ledger.transitions().is_empty());
    let legacy = dataset
        .open_frag_reuse_index(&NoOpMetricsCollector)
        .await
        .unwrap()
        .unwrap();
    for transition in ledger.transitions() {
        for source in transition.sources() {
            for offset in 0..source.physical_rows {
                let original = RowAddress::new_from_parts(source.id as u32, offset as u32);
                let mut translated = Some(u64::from(original));
                while let Some(current) = translated {
                    let Some(index) = ledger.consumer(RowAddress::from(current).fragment_id())
                    else {
                        break;
                    };
                    let Mapping::OrderedCompaction(remap) = ledger.transitions()[index].mapping()
                    else {
                        unreachable!()
                    };
                    translated = remap.get(current).unwrap();
                }
                assert_eq!(translated, legacy.remap_row_id(original.into()));
            }
        }
    }
    let original_rows = dataset.count_rows(None).await.unwrap();
    let batch = dataset
        .scan()
        .limit(Some(1), None)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            None,
        )
        .await
        .unwrap();
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.count_rows(None).await.unwrap(), original_rows + 1);
    let indices = crate::index::loading::load_all_indices(&reopened)
        .await
        .unwrap();
    let fri = indices
        .iter()
        .find(|index| index.name == FRAG_REUSE_INDEX_NAME)
        .unwrap();
    assert_eq!(fri.index_version, 0);
    let flag = lance_table::feature_flags::FLAG_FRAGMENT_REUSE_INDEX;
    assert_eq!(reopened.manifest.reader_feature_flags & flag, 0);
    assert_eq!(reopened.manifest.writer_feature_flags & flag, 0);
}

#[tokio::test]
async fn legacy_vector_format_is_excluded_from_rewritten_coverage() {
    let dir = crate::utils::test::copy_test_data_to_tmp("v0.10.15/non_divisible_pq").unwrap();
    let mut dataset = Dataset::open(dir.std_path().to_str().unwrap())
        .await
        .unwrap();
    let indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap();
    let vector = indices
        .iter()
        .find(|index| !index.fields.is_empty())
        .unwrap()
        .clone();
    assert!(
        !vector_supports_batch_remapping(&dataset, &vector)
            .await
            .unwrap()
    );
    let mut destinations = dataset.fragments().to_vec();
    let sources = destinations
        .iter()
        .map(|fragment| FragmentDigest {
            id: fragment.id,
            physical_rows: 1,
            num_deleted_rows: 0,
        })
        .collect();
    for fragment in &mut destinations {
        fragment.id += 10;
    }
    let transition = Transition {
        sources,
        destinations: destinations
            .iter()
            .map(|fragment| FragmentDigest {
                id: fragment.id,
                physical_rows: 1,
                num_deleted_rows: 0,
            })
            .collect(),
        mapping: Some(transition::Mapping::StablePartition(StablePartition {
            map_id: Uuid::new_v4().to_string(),
            map_size_bytes: 1,
            base_id: None,
        })),
    };
    // No row-map file is written: the unsupported vector segment must fall back.
    install(
        &mut dataset,
        InlineContent {
            legacy_versions: vec![],
            transitions: vec![transition],
        }
        .encode_to_vec(),
        destinations,
        false,
    )
    .await;
    assert!(
        dataset
            .load_index_by_name(&vector.name)
            .await
            .unwrap()
            .is_none()
    );
    assert_eq!(dataset.count_rows(Some("id = 0".into())).await.unwrap(), 1);
}

#[rstest::rstest]
#[case::lazy(false)]
#[case::prewarmed(true)]
#[tokio::test]
async fn vector_partition_uses_shared_remapping_and_cached_reconstruction(#[case] prewarm: bool) {
    let mut dataset = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .col(
            "vector",
            lance_datagen::array::rand_vec::<arrow_array::types::Float32Type>(4.into()),
        )
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(4))
        .await
        .unwrap();
    let params = crate::index::vector::VectorIndexParams::ivf_flat(
        1,
        lance_linalg::distance::DistanceType::L2,
    );
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vector_idx".into()),
            &params,
            true,
        )
        .await
        .unwrap();
    let original = dataset
        .scan()
        .filter("i = 2")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let query = original
        .column_by_name("vector")
        .unwrap()
        .as_fixed_size_list()
        .value(0);
    let query = query.as_primitive::<arrow_array::types::Float32Type>();
    dataset.delete("i = 3").await.unwrap();
    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;
    let indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    persist_fixture(&mut dataset, indices).await;
    if prewarm {
        dataset.prewarm_index("vector_idx").await.unwrap();
    }
    let search = |dataset: Dataset| async move {
        let mut scan = dataset.scan();
        scan.nearest("vector", query, 1).unwrap();
        let plan = scan.explain_plan(false).await.unwrap();
        assert!(plan.contains("ANN"), "{plan}");
        let result = scan.try_into_batch().await.unwrap();
        assert_eq!(result.num_rows(), 1);
        assert_eq!(
            result
                .column_by_name("i")
                .unwrap()
                .as_primitive::<Int32Type>()
                .value(0),
            2
        );
    };
    for _ in 0..2 {
        search(dataset.clone()).await;
    }

    // The IVF state embeds no rows and the translated partition is keyed by
    // the segment's translation identity, which an append leaves unchanged:
    // both survive the commit. Before this keying every commit cold-started
    // the whole index.
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(original.clone())], original.schema()),
            None,
        )
        .await
        .unwrap();
    let uuid = dataset
        .load_index_by_name("vector_idx")
        .await
        .unwrap()
        .unwrap()
        .uuid;
    let metrics = lance_index::metrics::LocalMetricsCollector::default();
    let index = dataset
        .open_vector_index("vector", &uuid, &metrics)
        .await
        .unwrap();
    assert_eq!(
        metrics
            .index_loads
            .load(std::sync::atomic::Ordering::Relaxed),
        0,
        "the IVF state entry survives an append"
    );
    let ivf = index
        .as_any()
        .downcast_ref::<crate::index::vector::ivf::v2::IvfFlatIndex>()
        .unwrap();
    ivf.load_partition(0, true, &metrics).await.unwrap();
    assert_eq!(
        metrics
            .parts_loaded
            .load(std::sync::atomic::Ordering::Relaxed),
        0,
        "the translated partition entry survives an append"
    );
    search(dataset.clone()).await;
}

#[tokio::test]
async fn unsupported_scalar_type_is_not_advertised_for_rewritten_fragments() {
    let mut dataset = fixture().await;
    // Only metadata is needed: the unsupported reader must never open it.
    let mut indices = dataset.load_indices().await.unwrap().as_ref().clone();
    indices[0].index_version = 0;
    indices[0].index_details = Some(Arc::new(
        prost_types::Any::from_msg(
            &crate::index::scalar::legacy_no_batch_test::LegacyNoBatchTestIndexDetails {},
        )
        .unwrap(),
    ));
    dataset.index_cache.clear().await;
    let key = IndexMetadataKey {
        version: dataset.manifest.version,
        store_identity: &dataset.table_state.storage.store_prefix,
        e_tag: dataset.table_state.manifest_location.e_tag.as_deref(),
    };
    dataset
        .index_cache
        .insert_with_key(&key, Arc::new(indices))
        .await;
    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;
    assert!(dataset.load_index_by_name("i_idx").await.unwrap().is_none());
    assert_eq!(dataset.count_rows(Some("i = 2".into())).await.unwrap(), 1);
}

/// System indexes are table-level metadata, not per-fragment query segments:
/// MemWAL stores `fragment_bitmap: None` and has no remap plugin, so tagged
/// coverage filtering must pass it through instead of silently dropping it
/// (which would break MemWAL catch-up and statistics on any tagged table).
/// A USER index without coverage must still be dropped.
#[tokio::test]
async fn tagged_coverage_filtering_bypasses_system_indexes() {
    use lance_table::system_index::mem_wal::{
        MEM_WAL_INDEX_NAME, MemWalIndexDetails, new_mem_wal_index_meta,
    };

    let mut dataset = fixture().await;
    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;

    let mut indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    indices.push(
        new_mem_wal_index_meta(dataset.manifest.version, MemWalIndexDetails::default()).unwrap(),
    );
    indices.push(IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "uncovered_idx".into(),
        fields: vec![0],
        covering_fields: vec![],
        dataset_version: dataset.manifest.version,
        fragment_bitmap: None,
        index_details: None,
        index_version: 0,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    });
    persist_fixture(&mut dataset, indices).await;

    let loaded = dataset.load_indices().await.unwrap();
    assert!(
        loaded.iter().any(|index| index.name == MEM_WAL_INDEX_NAME),
        "the MemWAL system index must survive tagged coverage filtering"
    );
    assert!(
        loaded
            .iter()
            .any(|index| index.name == FRAG_REUSE_INDEX_NAME)
    );
    assert!(
        !loaded.iter().any(|index| index.name == "uncovered_idx"),
        "a user index without fragment coverage must still be dropped"
    );
    assert!(
        dataset
            .open_mem_wal_index(&NoOpMetricsCollector)
            .await
            .unwrap()
            .is_some(),
        "the MemWAL index must open on a tagged table"
    );
}

#[tokio::test]
async fn republished_tag_rebuilds_coverage_with_the_same_fragment_reuse_index() {
    let dir = lance_core::utils::tempfile::TempStrDir::default();
    let mut root = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .into_dataset(&dir, FragmentCount::from(2), FragmentRowCount::from(4))
        .await
        .unwrap();
    let mut dev = root
        .create_branch("dev", root.manifest.version, None)
        .await
        .unwrap();
    let (transition, destinations) = prepare(&dev).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    let fri = install(&mut dev, content, destinations, false).await;
    let indices = crate::index::loading::load_all_indices(&dev).await.unwrap();
    persist_fixture(&mut dev, indices.as_ref().clone()).await;
    let parent = dev.clone();
    let mut previous = None;
    for name in ["first", "second"] {
        let mut publication = parent.clone();
        let index = publication
            .create_index(
                &["i"],
                IndexType::BTree,
                Some(name.into()),
                &ScalarIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        if previous.is_none() {
            publication
                .tags()
                .create("pin", publication.manifest.version)
                .await
                .unwrap();
        }
        let tagged = root.checkout_version("pin").await.unwrap();
        assert_eq!(
            tagged.manifest_location().path,
            publication.manifest_location().path
        );
        let listing = tagged.load_indices().await.unwrap();
        assert!(listing.iter().any(|entry| entry.uuid == fri.uuid));
        let selected = listing
            .iter()
            .find(|entry| entry.uuid == index.uuid)
            .unwrap();
        assert_eq!(
            resolve_query_segment_coverages(&tagged, &[selected])
                .await
                .unwrap(),
            vec![tagged.fragment_bitmap().as_ref().clone()]
        );
        if let Some((path, uuid)) = &previous {
            assert_eq!(path, &tagged.manifest_location().path);
            assert_ne!(*uuid, index.uuid);
        } else {
            let path = tagged.manifest_location().path.clone();
            publication.table_state.storage.delete(&path).await.unwrap();
            previous = Some((path, index.uuid));
        }
    }
}

async fn tagged_fts_with_false_coverage(uri: &str, external: bool) -> (Dataset, IndexMetadata) {
    let batch = arrow_array::record_batch!(
        ("i", Int32, [0, 1, 2, 3]),
        ("text", Utf8, ["old", "old", "new", "new"])
    )
    .unwrap();
    let rows = |start| RecordBatchIterator::new([Ok(batch.slice(start, 2))], batch.schema());
    let mut dataset = Dataset::write(
        rows(0),
        uri,
        Some(WriteParams {
            enable_stable_row_ids: true,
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
            &lance_index::scalar::InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    dataset.append(rows(2), None).await.unwrap();
    dataset
        .create_index(
            &["i"],
            IndexType::BTree,
            Some("i_idx".into()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();

    // Only the BTree publication covers F1. Give FTS the same claim and
    // carry it through a tagged rewrite whose output lacks row lineage.
    let mut stored = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    let text = stored
        .iter_mut()
        .find(|idx| idx.name == "text_idx")
        .unwrap();
    assert!(text.fragment_bitmap.as_mut().unwrap().insert(1));
    persist_fixture(&mut dataset, stored).await;
    let (transition, mut dest) = compact_fragment(&dataset, 1, 10).await;
    dest.row_id_meta = dataset.fragments()[1].row_id_meta.clone();
    dest.last_updated_at_version_meta = None;
    let live = vec![dataset.fragments()[0].clone(), dest];
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    let fri = install(&mut dataset, content, live, external).await;
    (dataset, fri)
}

#[tokio::test]
async fn default_fts_statistics_skip_external_reuse_ledger() {
    use crate::dataset::optimize::tests::undeferrable_withdrawal::open_with_budgeted_failing_reads;
    use crate::index::IndexScanStatisticsOptions;
    use std::sync::atomic::Ordering;

    let dir = lance_core::utils::tempfile::TempStrDir::default();
    let (mut dataset, fri) = tagged_fts_with_false_coverage(dir.as_str(), true).await;
    let stored = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap();
    persist_fixture(&mut dataset, stored.as_ref().clone()).await;
    let (dataset, remaining) = open_with_budgeted_failing_reads(
        dir.as_str(),
        format!("{}/details.binpb", fri.uuid),
        usize::MAX,
    )
    .await;
    let stats = dataset
        .index_scan_statistics("text_idx", IndexScanStatisticsOptions::default())
        .await
        .unwrap();
    assert_eq!(remaining.load(Ordering::SeqCst), usize::MAX);
    assert!(stats.coverage.is_none());
    assert!(stats.segments[0].covered_fragment_ids.is_none());

    let detailed = IndexScanStatisticsOptions::default().with_segment_stats(true);
    dataset
        .index_scan_statistics("text_idx", detailed)
        .await
        .unwrap_err();
    assert!(remaining.load(Ordering::SeqCst) < usize::MAX);
    remaining.store(0, Ordering::SeqCst);

    // The two new rows are absent from the postings despite the stored claim.
    let hits = dataset
        .scan()
        .with_fts_index_name("text_idx")
        .unwrap()
        .full_text_search(lance_index::scalar::FullTextSearchQuery::new("new".into()))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut ids = hits["i"].as_primitive::<Int32Type>().values().to_vec();
    ids.sort_unstable();
    assert_eq!(ids, [2, 3]);
    let stats = dataset
        .index_scan_statistics("text_idx", detailed)
        .await
        .unwrap();
    assert_eq!(
        stats.coverage.unwrap().uncovered_fragment_ids,
        RoaringBitmap::from_iter([10])
    );
}

#[tokio::test]
async fn tagged_fts_withdrawals_keep_both_query_plans_warm() {
    let (dataset, fri) = tagged_fts_with_false_coverage("memory://", false).await;
    let listing = dataset.load_indices().await.unwrap();
    let claimed = listing.iter().find(|idx| idx.name == "text_idx").unwrap();
    assert_eq!(
        claimed.fragment_bitmap,
        Some(RoaringBitmap::from_iter([0, 10]))
    );
    let cache = dataset
        .index_cache
        .with_key_prefix(dataset.table_state.manifest_location.path.as_ref());
    let mut plans = HashMap::new();
    for _ in 0..2 {
        for (name, expected) in [
            ("i_idx", RoaringBitmap::from_iter([0, 10])),
            ("text_idx", RoaringBitmap::from_iter([0])),
        ] {
            let segment = dataset.load_index_by_name(name).await.unwrap().unwrap();
            assert_eq!(segment.fragment_bitmap.as_ref(), Some(&expected));
            let resolved = resolve_query_segment_coverages(&dataset, &[&segment])
                .await
                .unwrap();
            assert_eq!(resolved, [expected]);
            let key = FriQueryPlanKey {
                fri_uuid: &fri.uuid,
                withdrawn_segment: (name == "text_idx").then_some(segment.uuid),
            };
            let plan = cache.get_with_key(&key).await.unwrap();
            let first_plan = plans.entry(name).or_insert_with(|| plan.clone());
            assert!(Arc::ptr_eq(first_plan, &plan), "rebuilt the {name} plan");
        }
    }
}

#[tokio::test]
async fn tagged_remapping_plans_coverage_once_per_snapshot() {
    use crate::index::frag_reuse::{
        OpenPurpose, ResolvedRemapping, open_row_id_remapping, open_row_id_remapping_with_plan,
    };

    let mut dataset = fixture().await;
    let params = ScalarIndexParams::default();
    let fragments: Vec<_> = dataset
        .fragments()
        .iter()
        .map(|fragment| fragment.id as u32)
        .collect();
    let mut segments = Vec::new();
    for fragment in &fragments {
        segments.push(
            CreateIndexBuilder::new(&mut dataset, &["i"], IndexType::BTree, &params)
                .name("i_idx".into())
                .replace(true)
                .fragments(vec![*fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments("i_idx", "i", segments)
        .await
        .unwrap();
    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;

    let indices = dataset.load_indices().await.unwrap();
    let fri = indices
        .iter()
        .find(|index| index.name == FRAG_REUSE_INDEX_NAME)
        .unwrap();
    assert_ne!(fri.index_version, 0);
    let siblings: Vec<_> = indices
        .iter()
        .filter(|index| index.name == "i_idx")
        .cloned()
        .collect();
    assert_eq!(siblings.len(), 2);

    let plan_cache = dataset
        .index_cache
        .with_key_prefix(dataset.table_state.manifest_location.path.as_ref());
    let key = FriQueryPlanKey {
        fri_uuid: &fri.uuid,
        withdrawn_segment: None,
    };
    assert!(
        plan_cache.get_with_key(&key).await.is_none(),
        "no plan may exist before the first tagged open"
    );

    let first = open_row_id_remapping(&dataset, &siblings[0], &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(matches!(
        first,
        Some((_, ResolvedRemapping::V1Translate { .. }))
    ));
    let plan = plan_cache
        .get_with_key(&key)
        .await
        .expect("the first tagged open must publish the snapshot plan");
    assert!(plan.segments.contains_key(&siblings[1].uuid));
    let resolved = resolve_query_segment_coverages(&dataset, &siblings.iter().collect::<Vec<_>>())
        .await
        .unwrap();
    for (metadata, coverage) in siblings.iter().zip(resolved) {
        assert_eq!(Some(coverage), metadata.fragment_bitmap);
    }

    // Later opens must resolve from the published plan instead of re-running
    // the whole-dataset sibling scan: with the sibling dropped from the cached
    // plan, it is a registered segment the plan derives no coverage for. A
    // query refuses it (the listing excludes it, no scan covers its rows);
    // maintenance opens it as an empty translation, not with the coverage a
    // fresh scan would find.
    let mut pruned = plan.as_ref().clone();
    pruned.segments.remove(&siblings[1].uuid);
    plan_cache.insert_with_key(&key, Arc::new(pruned)).await;
    let no_sibling_coverage = resolve_query_segment_coverages(&dataset, &[&siblings[1]])
        .await
        .unwrap_err();
    assert!(
        no_sibling_coverage
            .to_string()
            .contains("FRI query coverage is unavailable"),
        "{no_sibling_coverage}"
    );
    let mapping = FragmentReuseIndex::open(&dataset, fri).await.unwrap();
    let empty = RoaringBitmap::new();
    let no_coverage = mapping.translation_fingerprint(&empty, &empty, &[]);
    let planned = match &plan.segments[&siblings[1].uuid] {
        crate::index::frag_reuse::SegmentRemappingPlan::Translate { fingerprint, .. } => {
            *fingerprint
        }
        other => panic!("the sibling translates: {other:?}"),
    };
    assert_ne!(planned, no_coverage);
    let refused = open_row_id_remapping(&dataset, &siblings[1], &NoOpMetricsCollector)
        .await
        .unwrap_err();
    assert!(
        refused
            .to_string()
            .contains("excludes it from the index listing"),
        "{refused}"
    );
    match open_row_id_remapping_with_plan(
        &dataset,
        &siblings[1],
        None,
        OpenPurpose::Maintenance,
        &NoOpMetricsCollector,
    )
    .await
    .unwrap()
    {
        Some((_, ResolvedRemapping::V1Translate { fingerprint, .. })) => {
            assert_eq!(fingerprint, no_coverage, "the pruned plan was recomputed");
        }
        other => panic!("expected an empty translation, got {other:?}"),
    }

    // With the real plan restored, the sibling opens as a cache hit on the
    // same plan entry; nothing is recomputed or re-published.
    plan_cache.insert_with_key(&key, plan.clone()).await;
    let second = open_row_id_remapping(&dataset, &siblings[1], &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(matches!(
        second,
        Some((_, ResolvedRemapping::V1Translate { .. }))
    ));
    let republished = plan_cache.get_with_key(&key).await.unwrap();
    assert!(
        Arc::ptr_eq(&plan, &republished),
        "the second open must reuse the published plan instead of rebuilding it"
    );
    for value in 0..8 {
        assert_eq!(
            dataset
                .count_rows(Some(format!("i = {value}")))
                .await
                .unwrap(),
            1
        );
    }

    // Warm opens must not invoke load_indices (whose tagged post-processing
    // recomputes coverage): replace the session metadata listing with one that
    // keeps only the FRI entry, so any listing-derived resolution of the
    // sibling would fail. The open must still succeed from the cached plan.
    let metadata_key = IndexMetadataKey {
        version: dataset.manifest.version,
        store_identity: &dataset.table_state.storage.store_prefix,
        e_tag: dataset.table_state.manifest_location.e_tag.as_deref(),
    };
    dataset
        .index_cache
        .insert_with_key(&metadata_key, Arc::new(vec![fri.clone()]))
        .await;
    let query_key = QueryIndexListingKey(DerivedIndexListingKey {
        version: dataset.manifest.version,
        store_identity: &dataset.table_state.storage.store_prefix,
        e_tag: dataset.table_state.manifest_location.e_tag.as_deref(),
    });
    dataset
        .index_cache
        .insert_with_key(
            &query_key,
            Arc::new(QueryIndexListing {
                indices: Arc::new(vec![fri.clone()]),
                retry_derivation: false,
            }),
        )
        .await;
    let warm = open_row_id_remapping(&dataset, &siblings[1], &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(
        matches!(warm, Some((_, ResolvedRemapping::V1Translate { .. }))),
        "a warm open must resolve purely from the cached plan"
    );
}

#[tokio::test]
async fn committed_sources_own_their_manifest_bitmap_in_every_plan() {
    use crate::index::frag_reuse::{
        SegmentRemappingPlan, open_row_id_remapping, plan_staged_segments,
    };

    let mut dataset = fixture().await;
    let params = ScalarIndexParams::default();
    let fragments: Vec<_> = dataset
        .fragments()
        .iter()
        .map(|fragment| fragment.id as u32)
        .collect();
    let mut segments = Vec::new();
    for fragment in &fragments {
        segments.push(
            CreateIndexBuilder::new(&mut dataset, &["i"], IndexType::BTree, &params)
                .name("i_idx".into())
                .replace(true)
                .fragments(vec![*fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments("i_idx", "i", segments)
        .await
        .unwrap();
    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;

    let manifest = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap();
    let fri = manifest
        .iter()
        .find(|index| index.name == FRAG_REUSE_INDEX_NAME)
        .unwrap();
    let committed = manifest
        .iter()
        .find(|index| index.name == "i_idx")
        .unwrap()
        .clone();
    let stored = committed.fragment_bitmap.clone().unwrap();
    // The caller holds the derived listing entry, whose bitmap is the
    // rewritten coverage rather than the manifest's.
    let derived = dataset
        .load_indices()
        .await
        .unwrap()
        .iter()
        .find(|index| index.uuid == committed.uuid)
        .unwrap()
        .clone();
    assert_ne!(derived.fragment_bitmap.as_ref(), Some(&stored));
    let mut staged = derived.clone();
    staged.uuid = Uuid::new_v4();

    let ownership = |plan: &SegmentRemappingPlan| match plan {
        SegmentRemappingPlan::Translate { ownership, .. } => ownership.clone(),
        other => panic!("expected a translation, got {other:?}"),
    };
    let plans = plan_staged_segments(&dataset, &[derived.clone(), staged.clone()])
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        ownership(&plans[&committed.uuid]).map(|ownership| ownership.stored),
        Some(stored.clone()),
        "a committed source owns its manifest bitmap, not the caller's"
    );
    assert_eq!(
        ownership(&plans[&staged.uuid]),
        None,
        "a staged source admits every resolved row"
    );

    open_row_id_remapping(&dataset, &committed, &NoOpMetricsCollector)
        .await
        .unwrap();
    let snapshot = dataset
        .index_cache
        .with_key_prefix(dataset.table_state.manifest_location.path.as_ref())
        .get_with_key(&FriQueryPlanKey {
            fri_uuid: &fri.uuid,
            withdrawn_segment: None,
        })
        .await
        .unwrap();
    assert_eq!(
        ownership(&snapshot.segments[&committed.uuid]).map(|ownership| ownership.stored),
        Some(stored)
    );
}

#[tokio::test]
async fn resolver_dispatch_follows_fri_version_and_segment_need() {
    use crate::index::frag_reuse::{ResolvedRemapping, open_row_id_remapping};

    // No FRI: nothing to resolve.
    let mut dataset = fixture().await;
    let segment = dataset.load_index_by_name("i_idx").await.unwrap().unwrap();
    assert!(
        open_row_id_remapping(&dataset, &segment, &NoOpMetricsCollector)
            .await
            .unwrap()
            .is_none()
    );

    // The transition rewrites both original fragments; a fragment appended
    // afterwards stays outside the mapped graph entirely.
    let (transition, mut destinations) = prepare(&dataset).await;
    let appended = arrow_array::record_batch!(("i", Int32, [100])).unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(appended.clone())], appended.schema()),
            None,
        )
        .await
        .unwrap();
    let untouched_fragment = dataset
        .fragments()
        .iter()
        .max_by_key(|fragment| fragment.id)
        .unwrap()
        .clone();
    let untouched = CreateIndexBuilder::new(
        &mut dataset,
        &["i"],
        IndexType::BTree,
        &ScalarIndexParams::default(),
    )
    .name("i_untouched".into())
    .replace(true)
    .fragments(vec![untouched_fragment.id as u32])
    .execute_uncommitted()
    .await
    .unwrap();
    destinations.push(untouched_fragment);
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;
    let mut all = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    all.push(untouched.clone());
    persist_fixture(&mut dataset, all).await;

    // The committed segment covers rewritten fragments: it needs translation.
    let indices = dataset.load_indices().await.unwrap();
    let segment = indices.iter().find(|index| index.name == "i_idx").unwrap();
    let resolved = open_row_id_remapping(&dataset, segment, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(
        matches!(resolved, Some((_, ResolvedRemapping::V1Translate { .. }))),
        "{resolved:?}"
    );

    // The untouched segment resolves to identity and carries no remapper.
    let resolved = open_row_id_remapping(&dataset, &untouched, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(
        matches!(resolved, Some((_, ResolvedRemapping::V1Identity))),
        "{resolved:?}"
    );

    // A segment absent from the committed listing cannot be resolved.
    let mut unknown = untouched.clone();
    unknown.uuid = Uuid::new_v4();
    let error = open_row_id_remapping(&dataset, &unknown, &NoOpMetricsCollector)
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("requires committed segment metadata"),
        "{error}"
    );
}

#[tokio::test]
async fn resolver_dispatch_v0_uses_the_compact_handle() {
    let mut dataset = fixture().await;
    crate::dataset::optimize::compact_files(
        &mut dataset,
        crate::dataset::optimize::CompactionOptions {
            target_rows_per_fragment: 100,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    // assert_legacy_metadata asserts every segment resolves to V0 with a
    // handle equivalent to the compact legacy index.
    assert!(assert_legacy_metadata(&dataset).await.is_some());
}

#[tokio::test]
async fn assigned_fm_tagged_translation_is_excluded() {
    let batch = arrow_array::record_batch!(
        ("i", Int32, [0, 1, 2, 3, 4, 5, 6, 7]),
        (
            "text",
            Utf8,
            [
                "row0", "row1", "row2", "row3", "row4", "row5", "row6", "row7"
            ]
        )
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 4,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let source_scope = dataset.fragment_bitmap().as_ref().clone();
    assert_eq!(source_scope.len(), 2);
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::Fm);
    let mut staged = Vec::new();
    for fragment in source_scope.iter() {
        staged.push(
            CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Fm, &params)
                .name("text_idx".into())
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments("text_idx", "text", staged)
        .await
        .unwrap();
    let stored = dataset.load_indices_by_name("text_idx").await.unwrap();
    assert_eq!(stored.len(), 2);
    assert!(
        stored[0]
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .is_disjoint(stored[1].fragment_bitmap.as_ref().unwrap())
    );
    let uuids = stored.iter().map(|s| s.uuid).collect::<Vec<_>>();
    let (transition, mut destinations) = prepare(&dataset).await;
    let rewritten: RoaringBitmap = destinations.iter().map(|f| f.id as u32).collect();
    let appended =
        arrow_array::record_batch!(("i", Int32, [8]), ("text", Utf8, ["extra8"])).unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(appended.clone())], appended.schema()),
            None,
        )
        .await
        .unwrap();
    let untouched = dataset
        .fragments()
        .iter()
        .max_by_key(|f| f.id)
        .unwrap()
        .clone();
    let identity = CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Fm, &params)
        .name("text_idx".into())
        .replace(true)
        .fragments(vec![untouched.id as u32])
        .execute_uncommitted()
        .await
        .unwrap();
    destinations.push(untouched.clone());
    install(
        &mut dataset,
        InlineContent {
            legacy_versions: vec![],
            transitions: vec![transition],
        }
        .encode_to_vec(),
        destinations,
        false,
    )
    .await;
    let indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    persist_fixture(&mut dataset, indices).await;
    // Each destination really contains rows from both original segment scopes.
    for fragment in dataset
        .fragments()
        .iter()
        .filter(|f| rewritten.contains(f.id as u32))
    {
        let mut scan = dataset.scan();
        scan.with_fragments(vec![fragment.clone()])
            .project(&["i"])
            .unwrap();
        let rows = scan.try_into_batch().await.unwrap();
        let sources: RoaringBitmap = rows["i"]
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .map(|i| (*i / 4) as u32)
            .collect();
        assert_eq!(sources.len(), 2);
    }
    let planner = lance_datafusion::planner::Planner::new(Arc::new(arrow_schema::Schema::from(
        dataset.schema(),
    )));
    assert!(
        crate::index::scalar_logical::load_named_scalar_segments(&dataset, "text", "text_idx")
            .await
            .unwrap()
            .is_empty()
    );
    let dataset = Arc::new(dataset);
    for sql in ["contains(text, 'row')", "contains(text, 'missing')"] {
        let expr = planner
            .optimize_expr(planner.parse_filter(sql).unwrap())
            .unwrap();
        for assignment in [&uuids[..1], &uuids[1..], uuids.as_slice()] {
            // Unsupported translated segments are absent from the query-visible
            // roster. Even all original UUIDs cannot establish an exact empty answer.
            let error = evaluate_assigned_scalar_filter(
                &dataset,
                "text_idx",
                &expr,
                &rewritten,
                assignment,
                &[],
            )
            .await
            .unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
            assert!(error.to_string().contains("not committed"), "{error}");
        }
    }
    let mut dataset = dataset.as_ref().clone();
    let mut indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    indices.push(identity.clone());
    persist_fixture(&mut dataset, indices).await;
    let dataset = Arc::new(dataset);
    let usable =
        crate::index::scalar_logical::load_named_scalar_segments(&dataset, "text", "text_idx")
            .await
            .unwrap();
    assert_eq!(usable.len(), 1);
    assert_eq!(usable[0].uuid, identity.uuid);
    let scope = RoaringBitmap::from_iter([untouched.id as u32]);
    let expr = planner
        .optimize_expr(planner.parse_filter("contains(text, 'extra')").unwrap())
        .unwrap();
    let (bounds, covered) =
        evaluate_assigned_scalar_filter(&dataset, "text_idx", &expr, &scope, &[identity.uuid], &[])
            .await
            .unwrap();
    assert!(bounds.is_exact());
    assert_eq!(covered, scope);
    assert_eq!(bounds.domain, MaskDomain::RowAddress);
    let address = u64::from(RowAddress::new_from_parts(untouched.id as u32, 0));
    assert!(bounds.lower.selected(address) && bounds.upper.selected(address));
    let mut scan = dataset.scan();
    scan.filter("contains(text, 'extra')")
        .unwrap()
        .project(&["i"])
        .unwrap()
        .with_row_address()
        .use_scalar_index(false);
    let oracle = scan.try_into_batch().await.unwrap();
    assert_eq!(
        oracle["i"].as_primitive::<Int32Type>().values().as_ref(),
        &[8]
    );
    assert_eq!(
        oracle[ROW_ADDR]
            .as_primitive::<UInt64Type>()
            .values()
            .as_ref(),
        &[address]
    );
    for fragment in dataset.fragments().iter() {
        for offset in 0..fragment.physical_rows.unwrap() as u32 {
            let candidate = u64::from(RowAddress::new_from_parts(fragment.id as u32, offset));
            assert_eq!(bounds.lower.selected(candidate), candidate == address);
            assert_eq!(bounds.upper.selected(candidate), candidate == address);
        }
    }
    let absent_sql = "contains(text, 'missing')";
    let absent_expr = planner
        .optimize_expr(planner.parse_filter(absent_sql).unwrap())
        .unwrap();
    let mut absent_scan = dataset.scan();
    absent_scan
        .with_fragments(vec![untouched.clone()])
        .filter(absent_sql)
        .unwrap()
        .use_scalar_index(false);
    assert_eq!(absent_scan.try_into_batch().await.unwrap().num_rows(), 0);
    let (empty, covered) = evaluate_assigned_scalar_filter(
        &dataset,
        "text_idx",
        &absent_expr,
        &scope,
        &[identity.uuid],
        &[],
    )
    .await
    .unwrap();
    // Exact bounds and complete evaluation coverage require no residual.
    assert!(empty.is_exact());
    assert_eq!(covered, scope);
    assert_eq!(empty.domain, MaskDomain::RowAddress);
    assert_eq!(empty.lower, RowAddrMask::allow_nothing());
    assert_eq!(empty.upper, RowAddrMask::allow_nothing());
    for expr in [&expr, &absent_expr] {
        let (unknown, covered) = evaluate_assigned_scalar_filter(
            &dataset,
            "text_idx",
            expr,
            dataset.fragment_bitmap(),
            &[identity.uuid],
            &[],
        )
        .await
        .unwrap();
        assert!(!unknown.is_exact());
        assert!(covered.is_empty());
        assert_eq!(unknown.domain, MaskDomain::RowAddress);
        assert_eq!(unknown.lower, RowAddrMask::allow_nothing());
        for fragment in dataset.fragments().iter() {
            for offset in 0..fragment.physical_rows.unwrap() as u32 {
                let address = u64::from(RowAddress::new_from_parts(fragment.id as u32, offset));
                assert!(!unknown.lower.selected(address));
                assert!(unknown.upper.selected(address));
            }
        }
    }
}

#[tokio::test]
async fn legacy_api_plugin_keeps_untouched_segments_available() {
    use crate::index::frag_reuse::{ResolvedRemapping, open_row_id_remapping};

    // LegacyNoBatchTestPlugin only implements the legacy synchronous API
    // (supports_batch_row_id_remapping is false).
    let batch = arrow_array::record_batch!(
        ("i", Int32, [0, 1, 2, 3, 4, 5, 6, 7]),
        (
            "text",
            Utf8,
            [
                "row0", "row1", "row2", "row3", "row4", "row5", "row6", "row7"
            ]
        )
    )
    .unwrap();
    let mut dataset = crate::Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 4,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::new("LegacyNoBatchTest".to_string());
    dataset
        .create_index(
            &["text"],
            IndexType::Scalar,
            Some("text_idx".into()),
            &params,
            true,
        )
        .await
        .unwrap();
    let (transition, mut destinations) = prepare(&dataset).await;
    let appended =
        arrow_array::record_batch!(("i", Int32, [8]), ("text", Utf8, ["extra8"])).unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(appended.clone())], appended.schema()),
            None,
        )
        .await
        .unwrap();
    let untouched_fragment = dataset
        .fragments()
        .iter()
        .max_by_key(|fragment| fragment.id)
        .unwrap()
        .clone();
    let untouched = CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Scalar, &params)
        .name("text_idx".into())
        .replace(true)
        .fragments(vec![untouched_fragment.id as u32])
        .execute_uncommitted()
        .await
        .unwrap();
    destinations.push(untouched_fragment);
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;

    // The committed segment needs translation, which the legacy-API-only plugin
    // cannot do: it is excluded from coverage and queries fall back to a scan,
    // still returning correct rows.
    let usable =
        crate::index::scalar_logical::load_named_scalar_segments(&dataset, "text", "text_idx")
            .await
            .unwrap();
    assert!(usable.is_empty());
    let mut scan = dataset.scan();
    scan.filter("text = 'row2'").unwrap();
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(!plan.contains("ScalarIndexQuery"), "{plan}");
    let rows = scan.try_into_batch().await.unwrap();
    assert_eq!(rows.num_rows(), 1, "{plan}");
    assert_eq!(rows["i"].as_primitive::<Int32Type>().value(0), 2);

    // The untouched segment resolves to identity, loads through the
    // plugin's original entry point, and serves queries: the availability win
    // for legacy-API-only plugins.
    let mut all = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    all.push(untouched.clone());
    persist_fixture(&mut dataset, all).await;
    let resolved = open_row_id_remapping(&dataset, &untouched, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(
        matches!(resolved, Some((_, ResolvedRemapping::V1Identity))),
        "{resolved:?}"
    );
    let usable =
        crate::index::scalar_logical::load_named_scalar_segments(&dataset, "text", "text_idx")
            .await
            .unwrap();
    assert_eq!(usable.len(), 1);
    assert_eq!(usable[0].uuid, untouched.uuid);
    let mut scan = dataset.scan();
    scan.filter("text = 'extra8'").unwrap();
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(plan.contains("ScalarIndexQuery"), "{plan}");
    let rows = scan.try_into_batch().await.unwrap();
    assert_eq!(rows.num_rows(), 1, "{plan}");
    assert_eq!(rows["i"].as_primitive::<Int32Type>().value(0), 8);
    // Rows in fragments the identity segment does not cover still come back
    // correctly through the scan side of the plan.
    assert_eq!(
        dataset
            .count_rows(Some("text = 'row2'".into()))
            .await
            .unwrap(),
        1
    );
}

#[tokio::test]
async fn legacy_traffic_guard_rejects_batch_entry_points() {
    let mut dataset = fixture().await;
    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;
    let indices = dataset.load_indices().await.unwrap();
    let segment = indices
        .iter()
        .find(|index| index.name == "i_idx")
        .unwrap()
        .clone();
    lance_index::scalar::LEGACY_TRAFFIC_ONLY
        .scope((), async {
            let error = crate::index::frag_reuse::open_row_id_remapping(
                &dataset,
                &segment,
                &NoOpMetricsCollector,
            )
            .await
            .unwrap_err();
            assert!(
                error.to_string().contains("entered batch row-ID remapping"),
                "{error}"
            );
            let error = lance_index::scalar::check_batch_remapping_entry().unwrap_err();
            assert!(
                error.to_string().contains("entered batch row-ID remapping"),
                "{error}"
            );
        })
        .await;
}

#[tokio::test]
async fn tagged_append_preserves_stored_segment_provenance() {
    let mut dataset = fixture().await;
    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;
    let indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    persist_fixture(&mut dataset, indices).await;

    let serialize = |bitmap: &Option<roaring::RoaringBitmap>| {
        bitmap.as_ref().map(|bitmap| {
            let mut bytes = Vec::new();
            bitmap.serialize_into(&mut bytes).unwrap();
            bytes
        })
    };
    let before: Vec<_> = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .iter()
        .map(|index| (index.uuid, serialize(&index.fragment_bitmap)))
        .collect();
    assert!(!before.is_empty());

    // Query first so the session holds rewritten (derived) coverage; the
    // commit below must not leak it into stored metadata.
    assert_eq!(dataset.count_rows(Some("i = 2".into())).await.unwrap(), 1);
    let appended = arrow_array::record_batch!(("i", Int32, [100])).unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(appended.clone())], appended.schema()),
            None,
        )
        .await
        .unwrap();

    // Snapshot-derived coverage must never be persisted back to a manifest:
    // every stored segment keeps byte-identical provenance.
    let after = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap();
    for (uuid, bitmap) in &before {
        let stored = after.iter().find(|index| index.uuid == *uuid).unwrap();
        assert_eq!(&serialize(&stored.fragment_bitmap), bitmap, "{uuid}");
    }
    assert_eq!(dataset.count_rows(Some("i = 100".into())).await.unwrap(), 1);
}

// End-to-end composition: a v1 FRI whose only transition is DROPPED (unknown
// field) over an indexed dataset. The scalar consumer must fall back to scanning
// (the segment cannot claim coverage through a dropped mapping) and every value
// count must match the pre-FRI direct-scan truth, so no rows are lost and no
// stale pre-transition rows are returned. This exercises the full query path
// (planner + scalar consumer + FRI reader) end to end; the guard's own
// fail-without-fix witness is the unit test
// `dropped_unknown_transition_denies_identity_to_live_segment`.
#[rstest::rstest]
#[case::inline(false)]
#[case::external(true)]
#[tokio::test]
async fn dropped_unknown_transition_forces_scalar_query_to_scan(#[case] external: bool) {
    let mut dataset = fixture_with_index(IndexType::BTree).await;

    let (mut transition, destinations) = prepare(&dataset).await;
    transition.mapping = None;
    let mut raw = transition.encode_to_vec();
    raw.extend(field(17, b"future mapping"));
    let fri = install(&mut dataset, field(2, &raw), destinations, external).await;

    // Ground truth from an explicitly index-DISABLED scan of the reclustered
    // snapshot, so the comparison is against a real scan and not the index path.
    let truth: Vec<usize> = {
        let mut counts = Vec::new();
        for value in 0..8 {
            let mut scan = dataset.scan();
            scan.filter(&format!("i = {value}")).unwrap();
            scan.use_scalar_index(false);
            counts.push(scan.try_into_batch().await.unwrap().num_rows());
        }
        counts
    };
    let mapping = FragmentReuseIndex::open(&dataset, &fri).await.unwrap();
    assert!(mapping.ledger.has_unsupported_transitions());
    assert!(mapping.ledger.transitions().is_empty());

    // The scalar index must not be used: the dropped unknown transition forbids
    // identity, so the segment cannot claim coverage and the query scans.
    let plan = dataset
        .scan()
        .filter("i = 2")
        .unwrap()
        .explain_plan(false)
        .await
        .unwrap();
    assert!(!plan.contains("ScalarIndexQuery"), "{plan}");

    // Every value count still matches the direct-scan truth: no rows lost and no
    // stale pre-transition rows returned.
    for (value, &expected) in truth.iter().enumerate() {
        assert_eq!(
            dataset
                .count_rows(Some(format!("i = {value}")))
                .await
                .unwrap(),
            expected,
            "value {value}"
        );
    }
}

#[rstest::rstest]
#[case::zonemap(IndexType::ZoneMap)]
#[case::bloomfilter(IndexType::BloomFilter)]
#[tokio::test]
async fn test_fragment_pruning_retains_tagged_remapped_coverage(#[case] index_type: IndexType) {
    let mut dataset = fixture_with_index(index_type).await;
    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;

    let metadata = dataset.load_indices_by_name("i_idx").await.unwrap();
    assert_eq!(metadata.len(), 1);
    let index = dataset
        .open_scalar_index("i", &metadata[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let value = datafusion::scalar::ScalarValue::Int32(Some(100));
    let query: Box<dyn lance_index::scalar::AnyQuery> = match index_type {
        IndexType::ZoneMap => Box::new(lance_index::scalar::SargableQuery::Equals(value)),
        _ => Box::new(lance_index::scalar::BloomFilterQuery::Equals(value)),
    };
    // Opening a tagged index requires its remapping plan. Detect row-level
    // translation specifically by guarding the query after the open.
    let result = lance_index::scalar::LEGACY_TRAFFIC_ONLY
        .scope(
            (),
            index.candidate_fragment_ids(query.as_ref(), &NoOpMetricsCollector),
        )
        .await
        .unwrap();
    assert!(result.is_none());

    let candidates = dataset
        .candidate_fragment_ids(crate::dataset::scanner::ExprFilter::Sql("i = 100".into()))
        .await
        .unwrap();
    assert_eq!(candidates, RoaringBitmap::from_iter([10, 11]));
}

// Combination: FRI effective coverage x #9449 fragment-scope pruning.
//
// Two BTree segments each cover one source fragment (S1 -> F0, S2 -> F1). An FRI
// reclusters F0,F1 into destinations {10,11} with rows interleaved, so after the
// rewrite each segment's EFFECTIVE coverage spans both destinations. A scope over
// one destination must therefore keep BOTH segments (querying one reclustered
// fragment can still need multiple old segments). An unrelated index that never
// covers the destinations must be pruned, proving the pruning actually fires
// rather than opening everything.
#[tokio::test]
async fn fragment_scope_prunes_on_fri_effective_coverage() {
    use crate::index::scalar_logical::{open_scalar_index_segments, scalar_index_fragment_bitmap};

    let mut dataset = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(4))
        .await
        .unwrap();
    let params = ScalarIndexParams::default();
    let source_fragments: Vec<u32> = dataset.fragments().iter().map(|f| f.id as u32).collect();

    // One BTree segment per source fragment, committed as one logical index.
    let mut segments = Vec::new();
    for fragment in &source_fragments {
        segments.push(
            CreateIndexBuilder::new(&mut dataset, &["i"], IndexType::BTree, &params)
                .name("i_idx".into())
                .fragments(vec![*fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments("i_idx", "i", segments)
        .await
        .unwrap();

    // Recluster F0,F1 -> destinations {10,11}, rows interleaved by parity
    // (F10 = even i {0,2,4,6}, F11 = odd i {1,3,5,7}).
    let (transition, destinations) = prepare(&dataset).await;
    let destination_ids: Vec<u32> = destinations.iter().map(|f| f.id as u32).collect();
    assert_eq!(destination_ids, vec![10, 11]);
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;

    // Add an UNRELATED third segment S3 over a fresh fragment the recluster never
    // touched (values 8..12), extending the same logical index. Its coverage does
    // not intersect the {10,11} destinations, so a destination-scoped query must
    // prune it.
    let appended = arrow_array::record_batch!(("i", Int32, [8, 9, 10, 11])).unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(appended.clone())], appended.schema()),
            None,
        )
        .await
        .unwrap();
    // The appended fragment is the one that is NOT a recluster destination.
    // (`max()` would pick destination 11 and silently build S3 directly over
    // F11, where "direct coverage wins" would hand F11 to S3 and narrow S1/S2 to
    // {10}: a different scenario.)
    let s3_fragment = dataset
        .fragments()
        .iter()
        .map(|f| f.id as u32)
        .find(|id| !destination_ids.contains(id))
        .unwrap();
    let s3 = CreateIndexBuilder::new(&mut dataset, &["i"], IndexType::BTree, &params)
        .name("i_idx".into())
        .replace(true)
        .fragments(vec![s3_fragment])
        .execute_uncommitted()
        .await
        .unwrap();
    let mut indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    indices.push(s3);
    persist_fixture(&mut dataset, indices).await;

    // Effective coverage of the reclustered pair is the destinations; S3 stays on
    // its own fragment. Pruning consumes the EFFECTIVE bitmaps.
    let effective = scalar_index_fragment_bitmap(&dataset, "i", "i_idx")
        .await
        .unwrap()
        .unwrap();
    assert!(effective.contains(10) && effective.contains(11));

    // Open the index scoped to destination F10 and COUNT segment loads: both
    // reclustered contributors (S1, S2) must load, S3 must not (its coverage does
    // not intersect {10}).
    let scope_f10 = RoaringBitmap::from_iter([10]);
    let metrics = lance_index::metrics::LocalMetricsCollector::default();
    let scoped =
        open_scalar_index_segments(&dataset, "i", "i_idx", Some(&scope_f10), None, &metrics)
            .await
            .unwrap();
    assert_eq!(
        metrics
            .index_loads
            .load(std::sync::atomic::Ordering::Relaxed),
        2,
        "exactly the two reclustered contributors load under an F10 scope; S3 is pruned"
    );

    // Opener layer: the scoped open selects WHICH segments to load; it does NOT
    // row-filter. S1 and S2 both cover F10 and F11, so a full-range search over
    // the opened index legitimately returns the COMPLETE contributor address set
    // (every reclustered row, in both destinations). This proves both
    // contributors were opened and searched, not that rows are scoped here.
    use lance_index::scalar::{SargableQuery, SearchResult};
    use std::ops::Bound;
    let result = scoped
        .search(
            &SargableQuery::Range(
                Bound::Included(datafusion::scalar::ScalarValue::Int32(Some(0))),
                Bound::Included(datafusion::scalar::ScalarValue::Int32(Some(7))),
            ),
            &metrics,
        )
        .await
        .unwrap();
    let SearchResult::Exact(row_addrs) = result else {
        panic!("expected exact scalar search result");
    };
    let found: std::collections::BTreeSet<u32> = row_addrs
        .true_rows()
        .row_addrs()
        .unwrap()
        .map(|row_addr| RowAddress::from(u64::from(row_addr)).fragment_id())
        .collect();
    assert_eq!(
        found,
        std::collections::BTreeSet::from([10, 11]),
        "both contributors are opened, so the opener returns rows in BOTH destinations \
         (row-level fragment scope is the scanner's job, not the opener's)"
    );
    let mut opener_values: Vec<(u32, u32)> = row_addrs
        .true_rows()
        .row_addrs()
        .unwrap()
        .map(|row_addr| {
            let addr = RowAddress::from(u64::from(row_addr));
            (addr.fragment_id(), addr.row_offset())
        })
        .collect();
    opener_values.sort_unstable();
    assert_eq!(
        opener_values,
        vec![
            (10, 0),
            (10, 1),
            (10, 2),
            (10, 3),
            (11, 0),
            (11, 1),
            (11, 2),
            (11, 3)
        ],
        "the opener search returns every reclustered row from both contributors"
    );

    // Scanner layer: a full query that scopes to F10 must return EXACTLY the F10
    // rows (even values 0,2,4,6), excluding F11, proving the downstream consumer
    // applies the row-level fragment scope on top of the opened segments.
    let f10 = dataset
        .fragments()
        .iter()
        .find(|f| f.id == 10)
        .unwrap()
        .clone();
    let mut scan = dataset.scan();
    scan.with_fragments(vec![f10]);
    scan.filter("i >= 0").unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    let mut values = batch["i"].as_primitive::<Int32Type>().values().to_vec();
    values.sort_unstable();
    assert_eq!(
        values,
        vec![0, 2, 4, 6],
        "an F10-scoped scanner query returns exactly F10 rows, from both contributors"
    );

    // A scope disjoint from the effective coverage prunes every segment.
    assert!(
        open_scalar_index_segments(
            &dataset,
            "i",
            "i_idx",
            Some(&RoaringBitmap::from_iter([999])),
            None,
            &lance_index::metrics::NoOpMetricsCollector,
        )
        .await
        .is_err(),
        "a scope disjoint from effective coverage must prune every segment"
    );
}

/// One reclustered source advertises both destinations, but it only stores half
/// of their rows. Selecting that UUID alone must fail so the caller can pass
/// every contributor; the complete UUID set still counts the destinations.
#[tokio::test]
async fn selected_segment_recluster_requires_every_contributor() {
    let mut dataset = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(4))
        .await
        .unwrap();
    let params = ScalarIndexParams::default();
    let source_fragments: Vec<u32> = dataset.fragments().iter().map(|f| f.id as u32).collect();
    let mut segments = Vec::new();
    for fragment in &source_fragments {
        segments.push(
            CreateIndexBuilder::new(&mut dataset, &["i"], IndexType::BTree, &params)
                .name("i_idx".into())
                .fragments(vec![*fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments("i_idx", "i", segments)
        .await
        .unwrap();
    let stored = dataset.load_indices_by_name("i_idx").await.unwrap();
    let selected_uuid = stored[0].uuid;
    let sibling_uuid = stored[1].uuid;

    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;

    let current = dataset.load_indices_by_name("i_idx").await.unwrap();
    let selected = current
        .iter()
        .find(|segment| segment.uuid == selected_uuid)
        .unwrap();
    assert_eq!(
        selected.fragment_bitmap.as_ref(),
        Some(dataset.fragment_bitmap().as_ref())
    );

    let message = dataset
        .count_indexed_rows("i_idx", "i >= 0", Some(&[selected_uuid]), None)
        .await
        .unwrap_err()
        .to_string();
    assert!(message.contains(&sibling_uuid.to_string()), "{message}");
    assert!(message.contains("[10, 11]"), "{message}");

    let both = [selected_uuid, sibling_uuid];
    let positive = dataset
        .count_indexed_rows("i_idx", "i >= 0", Some(&both), None)
        .await
        .unwrap();
    let greater = dataset
        .count_indexed_rows("i_idx", "i > 0", Some(&both), None)
        .await
        .unwrap();
    let negative = dataset
        .count_indexed_rows("i_idx", "NOT (i = 0)", Some(&both), None)
        .await
        .unwrap();
    let logical = dataset
        .count_indexed_rows("i_idx", "i >= 0", None, None)
        .await
        .unwrap();
    assert_eq!((positive, greater, negative, logical), (8, 7, 7, 8));
}

// Combination: the derived-listing cache holds the FULL effective listing per
// snapshot; each scoped query filters an independent copy. Querying one
// destination then the other on the same snapshot must both be correct: the
// first (cold) query populates the cache, the second (warm) query must not be
// served a listing trimmed to the first scope.
#[tokio::test]
async fn fragment_scope_cache_hit_is_scope_independent() {
    let mut dataset = fixture_with_index(IndexType::BTree).await;
    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;

    // After the parity recluster the destinations both hold predicate-satisfying
    // rows: F10 = even values {0,2,4,6}, F11 = odd values {1,3,5,7}.
    let fragment = |id: u32| {
        dataset
            .fragments()
            .iter()
            .find(|f| f.id as u32 == id)
            .unwrap()
            .clone()
    };

    // Collect the sorted `i` values a scan returns for one destination fragment,
    // with the scalar index either used or disabled. Every query runs on the SAME
    // dataset, so the first (F10) query populates the derived-listing cache and
    // the second (F11) query hits it.
    let values_for = |frag_id: u32, use_scalar: bool| {
        let dataset = dataset.clone();
        async move {
            let mut scan = dataset.scan();
            scan.with_fragments(vec![fragment(frag_id)]);
            scan.filter("i >= 0").unwrap();
            scan.use_scalar_index(use_scalar);
            let batch = scan.try_into_batch().await.unwrap();
            let mut values = batch["i"].as_primitive::<Int32Type>().values().to_vec();
            values.sort_unstable();
            values
        }
    };

    // F10 first (cold cache), then F11 (warm cache). Each scoped, index-using
    // result must equal the same fragment scanned with the index disabled, by
    // value (row identity + multiplicity). A cache poisoned by the F10 scope would
    // make the F11 result wrong.
    let f10_index = values_for(10, true).await;
    let f10_scan = values_for(10, false).await;
    let f11_index = values_for(11, true).await;
    let f11_scan = values_for(11, false).await;

    assert_eq!(f10_index, f10_scan, "F10 scoped result must match a scan");
    assert_eq!(
        f11_index, f11_scan,
        "F11 scoped result must match a scan after the F10 query populated the cache"
    );
    assert_eq!(f10_index, vec![0, 2, 4, 6], "{f10_index:?}");
    assert_eq!(f11_index, vec![1, 3, 5, 7], "{f11_index:?}");
    // No cross-scope leak: F10's rows never appear in F11's result and vice versa.
    assert!(f10_index.iter().all(|v| v % 2 == 0));
    assert!(f11_index.iter().all(|v| v % 2 == 1));

    // The derived listing is still served from the cache (same Arc) across calls.
    let first = dataset.load_indices().await.unwrap();
    let second = dataset.load_indices().await.unwrap();
    assert!(Arc::ptr_eq(&first, &second));
}

// P1 guard witness: index coverage PROJECTED onto live destinations {10,11}
// while the segment's STORED addresses are the retired sources F0/F1, and the
// transition that would map F0/F1 -> F10/F11 is DROPPED (unknown field). Direct
// coverage of the live destinations would be granted, but the translator cannot
// map the pre-transition addresses, so those rows would be dropped and the scan
// fallback suppressed. The third-state guard must instead grant NO coverage, so
// the query scans and matches an index-disabled scan. Verified cold and warm,
// and this fails without the guard.
#[tokio::test]
async fn projected_bitmap_with_dropped_transition_scans_not_drops() {
    let mut dataset = fixture_with_index(IndexType::BTree).await;

    let (mut transition, destinations) = prepare(&dataset).await;
    transition.mapping = None;
    let mut raw = transition.encode_to_vec();
    raw.extend(field(17, b"future mapping"));
    install(&mut dataset, field(2, &raw), destinations, false).await;

    // Project the index coverage onto the live destination fragments while its
    // stored addresses remain the retired sources. This is the identity-eligible
    // "direct coverage of live fragments" shape the guard must reject.
    let mut indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    let index = indices
        .iter_mut()
        .find(|index| index.name == "i_idx")
        .unwrap();
    index.fragment_bitmap = Some(dataset.fragment_bitmap().as_ref().clone());
    dataset.index_cache.clear().await;
    let key = IndexMetadataKey {
        version: dataset.manifest.version,
        store_identity: &dataset.table_state.storage.store_prefix,
        e_tag: dataset.table_state.manifest_location.e_tag.as_deref(),
    };
    dataset
        .index_cache
        .insert_with_key(&key, Arc::new(indices))
        .await;

    // Truth: an index-disabled scan of the reclustered snapshot.
    let mut truth = Vec::new();
    for value in 0..8 {
        let mut scan = dataset.scan();
        scan.filter(&format!("i = {value}")).unwrap();
        scan.use_scalar_index(false);
        truth.push(scan.try_into_batch().await.unwrap().num_rows());
    }

    // Index-using queries must match the truth, both cold (first derive) and warm
    // (cache hit). Without the guard, coverage is granted, the translator drops
    // the F0/F1 addresses, and these counts come up short.
    for _pass in 0..2 {
        for (value, &expected) in truth.iter().enumerate() {
            let mut scan = dataset.scan();
            scan.filter(&format!("i = {value}")).unwrap();
            assert_eq!(
                scan.try_into_batch().await.unwrap().num_rows(),
                expected,
                "value {value}"
            );
        }
    }
}

// Shared fixture for the vector and FTS prefilter tests: eight rows in two
// fragments, `vector = [i, 0, 0, 0]` so distances are deterministic, and every
// row's `text` is "hit" so a text query matches all rows.
fn scoped_prefilter_batch() -> RecordBatch {
    use arrow_array::types::Float32Type;
    use arrow_array::{ArrayRef, FixedSizeListArray, Int32Array, StringArray};
    let i: Vec<i32> = (0..8).collect();
    let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        i.iter()
            .map(|v| Some(vec![Some(*v as f32), Some(0.0), Some(0.0), Some(0.0)])),
        4,
    );
    RecordBatch::try_from_iter(vec![
        ("i", Arc::new(Int32Array::from(i)) as ArrayRef),
        ("vector", Arc::new(vectors) as ArrayRef),
        (
            "text",
            Arc::new(StringArray::from(vec!["hit"; 8])) as ArrayRef,
        ),
    ])
    .unwrap()
}

// Build the non-trivial subset-scope scenario: a scalar index on `i` created
// BEFORE the recluster (so it is FRI-translated and its effective coverage is
// both destinations {10,11}), then a search index (`build` closure) created
// AFTER the recluster over destination F10 ONLY. With `fast_search`, the search
// range is exactly F10 while the scalar prefilter covers F10 and F11, and F11
// holds rows that satisfy the scalar predicate.
async fn scoped_prefilter_dataset<F>(build: F) -> Dataset
where
    F: for<'a> FnOnce(
        &'a mut Dataset,
    )
        -> std::pin::Pin<Box<dyn std::future::Future<Output = IndexMetadata> + 'a>>,
{
    let batch = scoped_prefilter_batch();
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    let mut dataset = Dataset::write(
        reader,
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 4,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["i"],
            IndexType::BTree,
            Some("i_idx".into()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let (transition, destinations) = prepare(&dataset).await;
    assert_eq!(
        destinations.iter().map(|f| f.id as u32).collect::<Vec<_>>(),
        vec![10, 11]
    );
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;
    let direct = build(&mut dataset).await;
    let mut indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    indices.push(direct);
    persist_fixture(&mut dataset, indices).await;
    dataset
}

// Combination: vector search with a scalar prefilter over an FRI-reclustered
// dataset, with a NON-TRIVIAL subset scope. The vector index covers only F10
// and `fast_search` restricts the search to that range, so the scalar prefilter
// (scanner `partition_frags_by_coverage` -> `with_fragment_scope({10})`) runs
// under a scope strictly smaller than its {10,11} effective coverage. F11 holds
// rows that satisfy the predicate AND whose vectors are closer to the query, so
// any leak of F11 rows, or filtering applied only after top-k, shows up in the
// result. The control keeps the vector index and only switches the scalar
// prefilter to its scan-based form (it is not an index-free search).
#[tokio::test]
async fn vector_prefilter_scopes_to_subset_with_fri_translation() {
    let dataset = scoped_prefilter_dataset(|dataset| {
        Box::pin(async move {
            let vparams = crate::index::vector::VectorIndexParams::ivf_flat(
                1,
                lance_linalg::distance::DistanceType::L2,
            );
            CreateIndexBuilder::new(dataset, &["vector"], IndexType::Vector, &vparams)
                .name("vector_idx".into())
                .fragments(vec![10])
                .execute_uncommitted()
                .await
                .unwrap()
        })
    })
    .await;

    // Query sits on i = 7 (in F11): distances are 7 -> 0, 6 -> 1, 5 -> 2, 4 -> 3.
    // Predicate `i >= 4` matches {4,6} in F10 and {5,7} in F11.
    let query = arrow_array::Float32Array::from(vec![7.0f32, 0.0, 0.0, 0.0]);
    let run = |k: usize, use_scalar: bool| {
        let query = query.clone();
        let dataset = dataset.clone();
        async move {
            let mut scan = dataset.scan();
            scan.nearest("vector", &query, k).unwrap();
            scan.fast_search();
            scan.filter("i >= 4").unwrap();
            scan.prefilter(true);
            scan.use_scalar_index(use_scalar);
            let batch = scan.try_into_batch().await.unwrap();
            let mut values = batch["i"].as_primitive::<Int32Type>().values().to_vec();
            values.sort_unstable();
            values
        }
    };

    // The query reaches the scoped scalar prefilter feeding ANN.
    let plan = {
        let mut scan = dataset.scan();
        scan.nearest("vector", &query, 8).unwrap();
        scan.fast_search();
        scan.filter("i >= 4").unwrap();
        scan.prefilter(true);
        scan.explain_plan(false).await.unwrap()
    };
    assert!(plan.contains("ScalarIndexQuery"), "{plan}");
    assert!(plan.contains("ANN"), "{plan}");

    // All F10 matches are kept and no F11 match leaks, even though F11's
    // vectors are the closest.
    assert_eq!(run(8, true).await, vec![4, 6]);
    // Filtering happens before top-k: the single nearest row is 6 (F10), not
    // the globally closest 7 (F11).
    assert_eq!(run(1, true).await, vec![6]);
    // Scan-based scalar prefilter control (vector index still used).
    assert_eq!(run(8, false).await, vec![4, 6]);
}

// Combination: full-text search with a scalar prefilter under the same
// non-trivial subset scope. The inverted index covers only F10 and
// `fast_search` restricts the search range to it, so the FRI-translated scalar
// prefilter (effective coverage {10,11}) runs scoped to {10}. Every row's text
// matches, and F11 holds predicate-satisfying rows, so any F11 leak shows up.
#[tokio::test]
async fn fts_prefilter_scopes_to_subset_with_fri_translation() {
    let dataset = scoped_prefilter_dataset(|dataset| {
        Box::pin(async move {
            CreateIndexBuilder::new(
                dataset,
                &["text"],
                IndexType::Inverted,
                &lance_index::scalar::InvertedIndexParams::default(),
            )
            .name("text_idx".into())
            .fragments(vec![10])
            .execute_uncommitted()
            .await
            .unwrap()
        })
    })
    .await;

    let run = |use_scalar: bool| {
        let dataset = dataset.clone();
        async move {
            let mut scan = dataset.scan();
            scan.full_text_search(lance_index::scalar::FullTextSearchQuery::new("hit".into()))
                .unwrap();
            scan.fast_search();
            scan.filter("i >= 4").unwrap();
            scan.prefilter(true);
            scan.use_scalar_index(use_scalar);
            let batch = scan.try_into_batch().await.unwrap();
            let mut values = batch["i"].as_primitive::<Int32Type>().values().to_vec();
            values.sort_unstable();
            values
        }
    };

    // The query reaches the scoped scalar prefilter feeding the text search.
    let plan = {
        let mut scan = dataset.scan();
        scan.full_text_search(lance_index::scalar::FullTextSearchQuery::new("hit".into()))
            .unwrap();
        scan.fast_search();
        scan.filter("i >= 4").unwrap();
        scan.prefilter(true);
        scan.explain_plan(false).await.unwrap()
    };
    assert!(plan.contains("ScalarIndexQuery"), "{plan}");
    assert!(plan.contains("MatchQuery"), "{plan}");

    // All F10 matches, no F11 leak; scan-based scalar prefilter control agrees.
    assert_eq!(run(true).await, vec![4, 6]);
    assert_eq!(run(false).await, vec![4, 6]);
}

// ---- cache identity: translated entries follow the translation state ----

/// Open `i_idx` through the real scalar path, returning how many index loads
/// it took (0 = served from the cache) and the cached container.
async fn open_i_idx(dataset: &Dataset) -> (usize, Arc<dyn lance_index::scalar::ScalarIndex>) {
    let index = dataset.load_index_by_name("i_idx").await.unwrap().unwrap();
    let (loads, container) = open_segment(dataset, &index).await;
    (
        loads,
        container.expect("a translating open leaves its container in the cache"),
    )
}

/// `(index loads, cached container)`: the container is absent on a plugin's
/// non-batch path when it caches state instead of a whole object.
async fn open_segment(
    dataset: &Dataset,
    index: &IndexMetadata,
) -> (usize, Option<Arc<dyn lance_index::scalar::ScalarIndex>>) {
    let metrics = lance_index::metrics::LocalMetricsCollector::default();
    crate::index::scalar::open_scalar_index(dataset, "i", index, &metrics)
        .await
        .unwrap();
    let container = crate::index::scalar::cached_scalar_index_container(dataset, &index.uuid).await;
    (
        metrics
            .index_loads
            .load(std::sync::atomic::Ordering::Relaxed),
        container,
    )
}

fn same_container(
    a: &Arc<dyn lance_index::scalar::ScalarIndex>,
    b: &Arc<dyn lance_index::scalar::ScalarIndex>,
) -> bool {
    std::ptr::addr_eq(Arc::as_ptr(a), Arc::as_ptr(b))
}

async fn count(dataset: &Dataset, value: i32) -> usize {
    dataset
        .count_rows(Some(format!("i = {value}")))
        .await
        .unwrap()
}

/// A translating `i_idx` over the reclustered fixture, persisted so later
/// commits (appends, deletes, new histories) build on a real snapshot.
async fn persisted_translating_fixture() -> Dataset {
    let mut dataset = fixture().await;
    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;
    let indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    persist_fixture(&mut dataset, indices).await;
    let plan = dataset
        .scan()
        .filter("i = 2")
        .unwrap()
        .explain_plan(false)
        .await
        .unwrap();
    assert!(plan.contains("ScalarIndexQuery"), "{plan}");
    dataset
}

fn fri_entry(indices: &[IndexMetadata]) -> &IndexMetadata {
    indices
        .iter()
        .find(|index| index.name == FRAG_REUSE_INDEX_NAME)
        .unwrap()
}

async fn append_rows(dataset: &mut Dataset, values: &[i32]) -> lance_table::format::Fragment {
    let batch = RecordBatch::try_from_iter([(
        "i",
        Arc::new(arrow_array::Int32Array::from(values.to_vec())) as arrow_array::ArrayRef,
    )])
    .unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            None,
        )
        .await
        .unwrap();
    dataset
        .fragments()
        .iter()
        .max_by_key(|fragment| fragment.id)
        .unwrap()
        .clone()
}

/// Rewrite fragment `source_id` into a new fragment `dest_id` with an
/// ordered-compaction transition (rows keep their order): the transition and
/// the uncommitted destination fragment.
async fn compact_fragment(
    dataset: &Dataset,
    source_id: u64,
    dest_id: u64,
) -> (Transition, lance_table::format::Fragment) {
    let source = dataset
        .fragments()
        .iter()
        .find(|fragment| fragment.id == source_id)
        .unwrap()
        .clone();
    let batch = {
        let mut scan = dataset.scan();
        scan.with_fragments(vec![source.clone()]);
        scan.try_into_batch().await.unwrap()
    };
    let transaction = crate::dataset::InsertBuilder::new(Arc::new(dataset.clone()))
        .with_params(&WriteParams {
            mode: crate::dataset::WriteMode::Append,
            ..Default::default()
        })
        .execute_uncommitted(vec![batch])
        .await
        .unwrap();
    let lance_table::transaction::Operation::Append { fragments } = transaction.operation else {
        unreachable!()
    };
    let mut destination = fragments.into_iter().next().unwrap();
    destination.id = dest_id;
    let physical_rows = source.physical_rows.unwrap() as u64;
    let deleted: Vec<u32> = dataset
        .get_fragment(source_id as usize)
        .unwrap()
        .get_deletion_vector()
        .await
        .unwrap()
        .map(|vector| vector.iter().collect())
        .unwrap_or_default();
    let mut changed_row_addrs = Vec::new();
    roaring::RoaringTreemap::from_iter(
        (0..physical_rows as u32)
            .filter(|row| !deleted.contains(row))
            .map(|row| u64::from(RowAddress::new_from_parts(source_id as u32, row))),
    )
    .serialize_into(&mut changed_row_addrs)
    .unwrap();
    let transition = Transition {
        sources: vec![FragmentDigest {
            id: source_id,
            physical_rows,
            num_deleted_rows: deleted.len() as u64,
        }],
        destinations: vec![FragmentDigest {
            id: dest_id,
            physical_rows: destination.physical_rows.unwrap() as u64,
            num_deleted_rows: 0,
        }],
        mapping: Some(transition::Mapping::OrderedCompaction(
            pb::fragment_reuse_index_details::OrderedCompaction { changed_row_addrs },
        )),
    };
    (transition, destination)
}

/// Persist a snapshot over exactly the `live` fragments with every index
/// entry, the FRI included, left as it is.
async fn persist_live(dataset: &mut Dataset, live: Vec<lance_table::format::Fragment>) {
    let indices = crate::index::loading::load_all_indices(dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    Arc::make_mut(&mut dataset.manifest).fragments = live.into();
    persist_fixture(dataset, indices).await;
}

/// Replace the FRI entry with a fresh one (new UUID) holding `transitions`,
/// over exactly the `live` fragments, and persist the snapshot. Stored
/// segment provenance is taken from the raw listing, as a real rewrite
/// commit would keep it.
async fn install_history(
    dataset: &mut Dataset,
    transitions: Vec<Transition>,
    live: Vec<lance_table::format::Fragment>,
) -> IndexMetadata {
    let mut indices = crate::index::loading::load_all_indices(dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    indices.retain(|index| index.name != FRAG_REUSE_INDEX_NAME);
    let content = InlineContent {
        legacy_versions: vec![],
        transitions,
    }
    .encode_to_vec();
    let fri = IndexMetadata {
        uuid: Uuid::new_v4(),
        fields: vec![],
        covering_fields: vec![],
        name: FRAG_REUSE_INDEX_NAME.into(),
        dataset_version: dataset.manifest.version,
        fragment_bitmap: Some(live.iter().map(|fragment| fragment.id as u32).collect()),
        index_details: Some(Arc::new(prost_types::Any {
            type_url: "/lance.table.FragmentReuseIndexDetails".into(),
            value: field(1, &content),
        })),
        index_version: 1,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };
    indices.push(fri.clone());
    Arc::make_mut(&mut dataset.manifest).fragments = live.into();
    persist_fixture(dataset, indices).await;
    fri
}

// An append adds fragments no stored address refers to: the segment's
// coverage, exclusions and mapping path are unchanged, so its translated
// entries stay warm. Before this keying, every commit cold-started them.
#[tokio::test]
async fn tagged_append_keeps_translated_entries_warm() {
    let mut dataset = persisted_translating_fixture().await;
    let (loads, before) = open_i_idx(&dataset).await;
    assert_eq!(loads, 1, "cold open loads the index");
    assert_eq!(count(&dataset, 2).await, 1);

    append_rows(&mut dataset, &[100]).await;
    let (loads, after) = open_i_idx(&dataset).await;
    assert_eq!(loads, 0, "an append must not evict translated entries");
    assert!(same_container(&before, &after));
    assert_eq!(count(&dataset, 2).await, 1);
    assert_eq!(count(&dataset, 100).await, 1, "the appended row is scanned");
}

// Dropping a live destination changes the segment's coverage: the entry must
// go cold even though the FRI entry (and its UUID) is untouched.
#[tokio::test]
async fn coverage_change_misses_without_new_fri() {
    let mut dataset = persisted_translating_fixture().await;
    let (loads, _) = open_i_idx(&dataset).await;
    assert_eq!(loads, 1);
    let fri_before = fri_entry(
        &crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap(),
    )
    .uuid;

    // F10 holds the even values. Drop it from the manifest (what deleting all
    // of its rows does once tagged maintenance lands) with the FRI entry left
    // exactly as it is.
    let live: Vec<_> = dataset
        .fragments()
        .iter()
        .filter(|fragment| fragment.id != 10)
        .cloned()
        .collect();
    persist_live(&mut dataset, live).await;
    assert!(
        !dataset.fragment_bitmap().contains(10),
        "{:?}",
        dataset.fragment_bitmap()
    );
    let fri_after = fri_entry(
        &crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap(),
    )
    .uuid;
    assert_eq!(fri_before, fri_after);

    let (loads, _) = open_i_idx(&dataset).await;
    assert_eq!(loads, 1, "a coverage change must miss");
    for value in 0..8 {
        assert_eq!(count(&dataset, value).await, usize::from(value % 2 == 1));
    }
}

// A new transition over a fragment on the segment's path changes the path:
// the entry must go cold, and the new hop must be applied.
#[tokio::test]
async fn relevant_transition_misses_translated_entries() {
    let mut dataset = persisted_translating_fixture().await;
    let (loads, _) = open_i_idx(&dataset).await;
    assert_eq!(loads, 1);
    let first = decode_transitions(&dataset).await;
    assert_eq!(first.len(), 1);

    let (second, destination) = compact_fragment(&dataset, 10, 20).await;
    let live = vec![
        dataset
            .fragments()
            .iter()
            .find(|f| f.id == 11)
            .unwrap()
            .clone(),
        destination,
    ];
    let mut transitions = first;
    transitions.push(second);
    install_history(&mut dataset, transitions, live).await;

    let (loads, _) = open_i_idx(&dataset).await;
    assert_eq!(loads, 1, "a transition on the path must miss");
    for value in 0..8 {
        assert_eq!(count(&dataset, value).await, 1, "value {value}");
    }
}

// A new history (fresh FRI UUID) whose extra transition rewrites fragments
// the segment never covered leaves the segment's translation identity
// unchanged: its entries stay warm. This pins the "relevant state only"
// rule; keying on the FRI UUID would cold-start every segment here.
#[tokio::test]
async fn unrelated_transition_keeps_translated_entries_warm() {
    let mut dataset = persisted_translating_fixture().await;
    let (loads, before) = open_i_idx(&dataset).await;
    assert_eq!(loads, 1);
    let fri_before = fri_entry(
        &crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap(),
    )
    .uuid;
    let first = decode_transitions(&dataset).await;

    let appended = append_rows(&mut dataset, &[100, 101]).await;
    let (second, destination) = compact_fragment(&dataset, appended.id, 20).await;
    let mut live: Vec<_> = dataset
        .fragments()
        .iter()
        .filter(|fragment| fragment.id != appended.id)
        .cloned()
        .collect();
    live.push(destination);
    let mut transitions = first;
    transitions.push(second);
    let fri_after = install_history(&mut dataset, transitions, live).await.uuid;
    assert_ne!(fri_before, fri_after);

    let (loads, after) = open_i_idx(&dataset).await;
    assert_eq!(
        loads, 0,
        "a transition off the segment's path must not evict its entries"
    );
    assert!(same_container(&before, &after));
    for value in 0..8 {
        assert_eq!(count(&dataset, value).await, 1, "value {value}");
    }
    assert_eq!(count(&dataset, 100).await, 1);
    assert_eq!(count(&dataset, 101).await, 1);
}

/// The transitions of the dataset's current (inline) FRI history.
async fn decode_transitions(dataset: &Dataset) -> Vec<Transition> {
    let indices = crate::index::loading::load_all_indices(dataset)
        .await
        .unwrap();
    let fri = fri_entry(&indices);
    let details = fri.index_details.as_ref().unwrap();
    let details = pb::FragmentReuseIndexDetails::decode(details.value.as_slice()).unwrap();
    let Some(pb::fragment_reuse_index_details::Content::Inline(inline)) = details.content else {
        panic!("fixture histories are inline");
    };
    inline.transitions
}

// An untouched segment loads without a remapper, so its entries depend only
// on the index file: two appends later they are still warm.
#[tokio::test]
async fn identity_segment_survives_two_appends() {
    use crate::index::frag_reuse::{ResolvedRemapping, open_row_id_remapping};

    let mut dataset = fixture().await;
    let (transition, mut destinations) = prepare(&dataset).await;
    let untouched_fragment = append_rows(&mut dataset, &[100]).await;
    let untouched = CreateIndexBuilder::new(
        &mut dataset,
        &["i"],
        IndexType::BTree,
        &ScalarIndexParams::default(),
    )
    .name("i_untouched".into())
    .replace(true)
    .fragments(vec![untouched_fragment.id as u32])
    .execute_uncommitted()
    .await
    .unwrap();
    destinations.push(untouched_fragment);
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;
    let mut all = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    all.push(untouched.clone());
    persist_fixture(&mut dataset, all).await;
    let resolved = open_row_id_remapping(&dataset, &untouched, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(matches!(resolved, Some((_, ResolvedRemapping::V1Identity))));

    let (loads, before) = open_segment(&dataset, &untouched).await;
    assert_eq!(loads, 1);
    assert_eq!(count(&dataset, 100).await, 1);
    append_rows(&mut dataset, &[200]).await;
    append_rows(&mut dataset, &[300]).await;
    let (loads, after) = open_segment(&dataset, &untouched).await;
    assert_eq!(loads, 0, "identity entries depend only on the index file");
    if let (Some(before), Some(after)) = (&before, &after) {
        assert!(same_container(before, after));
    }
    assert_eq!(count(&dataset, 100).await, 1);
    assert_eq!(count(&dataset, 300).await, 1);
}

// A legacy-layout full-text index (tokens, postings and documents at the
// index root, no metadata file) keeps its per-document lengths aligned with
// the row ids it was built with, so it cannot be translated under a tagged
// history. The tagged reader excludes the segment from coverage, and a real
// full-text query on the tagged table returns exactly what an index-free scan
// returns: neither misaligned scores nor an error.
#[tokio::test]
async fn legacy_layout_fts_on_tagged_table_is_excluded_and_scans() {
    let batch = arrow_array::record_batch!(
        ("i", Int32, [0, 1, 2, 3, 4, 5, 6, 7]),
        (
            "text",
            Utf8,
            [
                Some("even"),
                Some("odd"),
                Some("even"),
                Some("odd"),
                None,
                Some("odd"),
                Some("even"),
                Some("odd")
            ]
        )
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
    let mut dataset = Dataset::write(
        reader,
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 4,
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
            // The fixture below rewrites the initial partition's file names.
            &lance_index::scalar::InvertedIndexParams::default().num_workers(1),
            true,
        )
        .await
        .unwrap();
    let index = dataset
        .load_index_by_name("text_idx")
        .await
        .unwrap()
        .unwrap();

    // Rewrite the single-partition index into the legacy layout: the
    // partition files move to the root names and the metadata file goes.
    let index_dir = dataset.indices_dir().join(index.uuid.to_string());
    for name in ["tokens.lance", "invert.lance", "docs.lance"] {
        let from = index_dir.clone().join(format!("part_0_{name}"));
        let to = index_dir.clone().join(name);
        dataset.table_state.storage.copy(&from, &to).await.unwrap();
        dataset.table_state.storage.delete(&from).await.unwrap();
    }
    dataset
        .table_state
        .storage
        .delete(&index_dir.clone().join("metadata.lance"))
        .await
        .unwrap();

    dataset.delete("i = 3").await.unwrap();
    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;

    // Excluded from coverage: no usable segment is advertised for the column.
    let usable =
        crate::index::scalar_logical::load_named_scalar_segments(&dataset, "text", "text_idx")
            .await
            .unwrap();
    assert!(usable.is_empty(), "{usable:?}");

    // The truth: an index-free scan of the tagged snapshot.
    let mut scan = dataset.scan();
    scan.filter("text = 'even'").unwrap();
    scan.use_scalar_index(false);
    let expected = scan
        .try_into_batch()
        .await
        .unwrap()
        .column_by_name("i")
        .unwrap()
        .as_primitive::<Int32Type>()
        .values()
        .iter()
        .copied()
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(expected, std::collections::BTreeSet::from([0, 2, 6]));

    // A real full-text query on the tagged table matches it, cold and warm.
    for _ in 0..2 {
        let mut scan = dataset.scan();
        // The column is named: a column-less query discovers its columns from
        // the usable segments, and this snapshot advertises none.
        scan.full_text_search(
            lance_index::scalar::FullTextSearchQuery::new("even".into())
                .with_column("text".into())
                .unwrap(),
        )
        .unwrap();
        let actual = scan
            .try_into_batch()
            .await
            .unwrap()
            .column_by_name("i")
            .unwrap()
            .as_primitive::<Int32Type>()
            .values()
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(actual, expected);
    }
}

// Vector merge on a tagged table: the merge reads the existing IVF segment
// through the translating storage loader, so the merged segment holds live
// addresses, and it commits the union of the selected segments' stored bitmaps
// (provenance). The reader keeps deriving coverage of both destinations from
// that provenance, the merged segment answers ANN queries for them together
// with the newly appended rows, and trim retains the transition the provenance
// still names. (Segments trained separately do not share IVF centroids and are
// not mergeable, so the merge folds new data into one translated segment.)
#[tokio::test]
async fn vector_merge_keeps_translated_coverage_on_tagged_tables() {
    use crate::dataset::index::frag_reuse::cleanup_frag_reuse_index;
    use arrow_array::types::Float32Type;
    use arrow_array::{ArrayRef, FixedSizeListArray, Int32Array};
    use lance_index::optimize::OptimizeOptions;

    let mut dataset = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .col(
            "vector",
            lance_datagen::array::rand_vec::<Float32Type>(4.into()),
        )
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(4))
        .await
        .unwrap();
    let params = crate::index::vector::VectorIndexParams::ivf_flat(
        1,
        lance_linalg::distance::DistanceType::L2,
    );
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vector_idx".into()),
            &params,
            true,
        )
        .await
        .unwrap();
    let original = dataset
        .scan()
        .filter("i = 6")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let query = original["vector"].as_fixed_size_list().value(0);
    let query = query.as_primitive::<Float32Type>().clone();

    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;
    let indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    persist_fixture(&mut dataset, indices).await;

    // New rows to fold into the translated segment; their vectors sit far from
    // the query so the nearest row stays i = 6.
    let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        (0..4).map(|_| {
            Some(vec![
                Some(1000.0f32),
                Some(1000.0),
                Some(1000.0),
                Some(1000.0),
            ])
        }),
        4,
    );
    let appended = RecordBatch::try_from_iter(vec![
        (
            "i",
            Arc::new(Int32Array::from(vec![8, 9, 10, 11])) as ArrayRef,
        ),
        ("vector", Arc::new(vectors) as ArrayRef),
    ])
    .unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(appended.clone())], appended.schema()),
            None,
        )
        .await
        .unwrap();

    let nearest = |dataset: Dataset, use_index: bool| {
        let query = query.clone();
        async move {
            let mut scan = dataset.scan();
            scan.nearest("vector", &query, 1).unwrap();
            scan.use_index(use_index);
            let plan = scan.explain_plan(false).await.unwrap();
            let batch = scan.try_into_batch().await.unwrap();
            (plan, batch["i"].as_primitive::<Int32Type>().value(0))
        }
    };
    let (_, truth) = nearest(dataset.clone(), false).await;
    assert_eq!(truth, 6);

    dataset
        .optimize_indices(&OptimizeOptions::merge(1))
        .await
        .unwrap();

    // One merged segment whose stored bitmap keeps the retired provenance and
    // adds the appended fragment.
    let stored: Vec<_> = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .iter()
        .filter(|index| index.name == "vector_idx")
        .cloned()
        .collect();
    assert_eq!(stored.len(), 1, "{stored:?}");
    let provenance = stored[0].fragment_bitmap.clone().unwrap();
    assert!(
        provenance.contains(0) && provenance.contains(1),
        "{provenance:?}"
    );

    // Derived coverage spans every live fragment and the ANN path serves the
    // query with the right row.
    let derived = dataset
        .load_indices()
        .await
        .unwrap()
        .iter()
        .filter(|index| index.name == "vector_idx")
        .filter_map(|index| index.fragment_bitmap.clone())
        .fold(RoaringBitmap::new(), |acc, b| acc | b);
    assert_eq!(derived, dataset.fragment_bitmap().as_ref().clone());
    let (plan, found) = nearest(dataset.clone(), true).await;
    assert!(plan.contains("ANN"), "{plan}");
    assert_eq!(found, truth);

    // Trim retains the transition the merged segment's provenance still names.
    cleanup_frag_reuse_index(&mut dataset).await.unwrap();
    assert!(
        dataset
            .load_index_by_name(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
            .is_some()
    );
    let (plan, found) = nearest(dataset.clone(), true).await;
    assert!(plan.contains("ANN"), "{plan}");
    assert_eq!(found, truth);
}

// The default optimize's steady-state rebalance of a translated vector
// segment: the rebalanced file is read through the translating loader, so
// its bitmap is the stored provenance (as a merge publishes), not stored ∩
// live, which is empty for the retired sources and would turn every indexed
// row of the partition's destinations into a scan.
#[tokio::test]
async fn vector_rebalance_keeps_translated_coverage_on_tagged_tables() {
    use arrow_array::types::Float32Type;
    use arrow_array::{ArrayRef, FixedSizeListArray, Int32Array};
    use lance_index::optimize::OptimizeOptions;

    let mut dataset = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .col(
            "vector",
            lance_datagen::array::rand_vec::<Float32Type>(4.into()),
        )
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(4))
        .await
        .unwrap();
    let mut ivf = lance_index::vector::ivf::IvfBuildParams::new(1);
    ivf.target_partition_size = Some(1);
    let params = crate::index::vector::VectorIndexParams::with_ivf_flat_params(
        lance_linalg::distance::DistanceType::L2,
        ivf,
    );
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vector_idx".into()),
            &params,
            true,
        )
        .await
        .unwrap();
    let original = dataset
        .scan()
        .filter("i = 6")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let query = original["vector"].as_fixed_size_list().value(0);
    let query = query.as_primitive::<Float32Type>().clone();

    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;
    let indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    persist_fixture(&mut dataset, indices).await;
    let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        (0..4).map(|_| Some(vec![Some(1000.0f32); 4])),
        4,
    );
    let appended = RecordBatch::try_from_iter(vec![
        (
            "i",
            Arc::new(Int32Array::from(vec![8, 9, 10, 11])) as ArrayRef,
        ),
        ("vector", Arc::new(vectors) as ArrayRef),
    ])
    .unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(appended.clone())], appended.schema()),
            None,
        )
        .await
        .unwrap();
    let derived = |dataset: &Dataset| {
        let dataset = dataset.clone();
        async move {
            dataset
                .load_indices()
                .await
                .unwrap()
                .iter()
                .filter(|index| index.name == "vector_idx")
                .filter_map(|index| index.fragment_bitmap.clone())
                .fold(RoaringBitmap::new(), |acc, b| acc | b)
        }
    };
    let nearest = |dataset: &Dataset| {
        let dataset = dataset.clone();
        let query = query.clone();
        async move {
            let mut scan = dataset.scan();
            scan.nearest("vector", &query, 1).unwrap();
            let plan = scan.explain_plan(false).await.unwrap();
            let batch = scan.try_into_batch().await.unwrap();
            (plan, batch["i"].as_primitive::<Int32Type>().value(0))
        }
    };

    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    assert_eq!(
        derived(&dataset).await,
        dataset.fragment_bitmap().as_ref().clone()
    );
    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    assert_eq!(
        derived(&dataset).await,
        dataset.fragment_bitmap().as_ref().clone(),
        "the rebalance keeps the translated coverage"
    );
    let (plan, found) = nearest(&dataset).await;
    assert!(plan.contains("ANN"), "{plan}");
    assert_eq!(found, 6);
}

// Inverted append then merge on a tagged table: the merged segment's old
// data is the coverage the reader derives for the translated segment and its
// bitmap is that live coverage plus the appended fragment, so the full-text
// index still covers the partition's destinations after both optimizations.
#[tokio::test]
async fn inverted_merge_commits_live_coverage_on_tagged_tables() {
    use arrow_array::{ArrayRef, Int32Array, StringArray};
    use lance_index::optimize::OptimizeOptions;

    let mut dataset = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .col("text", lance_datagen::array::fill_utf8("hit".to_string()))
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(4))
        .await
        .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            Some("text_idx".into()),
            &lance_index::scalar::InvertedIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;
    let indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    persist_fixture(&mut dataset, indices).await;
    let appended = RecordBatch::try_from_iter(vec![
        (
            "i",
            Arc::new(Int32Array::from(vec![8, 9, 10, 11])) as ArrayRef,
        ),
        (
            "text",
            Arc::new(StringArray::from(vec!["hit"; 4])) as ArrayRef,
        ),
    ])
    .unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(appended.clone())], appended.schema()),
            None,
        )
        .await
        .unwrap();
    let derived = |dataset: &Dataset| {
        let dataset = dataset.clone();
        async move {
            dataset
                .load_indices()
                .await
                .unwrap()
                .iter()
                .filter(|index| index.name == "text_idx")
                .filter_map(|index| index.fragment_bitmap.clone())
                .fold(RoaringBitmap::new(), |acc, b| acc | b)
        }
    };
    let hits = |dataset: &Dataset| {
        let dataset = dataset.clone();
        async move {
            let mut scan = dataset.scan();
            scan.full_text_search(lance_index::scalar::FullTextSearchQuery::new("hit".into()))
                .unwrap();
            scan.try_into_batch().await.unwrap().num_rows()
        }
    };

    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    assert_eq!(
        derived(&dataset).await,
        dataset.fragment_bitmap().as_ref().clone()
    );
    assert_eq!(hits(&dataset).await, 12);
    dataset
        .optimize_indices(&OptimizeOptions::merge(2))
        .await
        .unwrap();
    let stored: Vec<_> = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .iter()
        .filter(|index| index.name == "text_idx")
        .cloned()
        .collect();
    assert_eq!(stored.len(), 1, "{stored:?}");
    assert_eq!(
        stored[0].fragment_bitmap.clone().unwrap(),
        dataset.fragment_bitmap().as_ref().clone(),
        "the merge commits the live coverage its file is written for"
    );
    assert_eq!(
        derived(&dataset).await,
        dataset.fragment_bitmap().as_ref().clone(),
        "the merge keeps the translated coverage"
    );
    assert_eq!(hits(&dataset).await, 12);
}

// Under a history this build cannot interpret the reader lists no user
// segment, so every fragment looks unindexed; optimize must not rebuild the
// table over and over (each result would be excluded again) but leave it
// alone like trim, superseded pruning and remap do.
#[tokio::test]
async fn optimize_is_a_no_op_under_an_unsupported_history() {
    use lance_index::optimize::OptimizeOptions;

    let mut dataset = fixture().await;
    let (mut transition, destinations) = prepare(&dataset).await;
    transition.mapping = None;
    let mut raw = transition.encode_to_vec();
    raw.extend(field(17, b"future mapping"));
    install(&mut dataset, field(2, &raw), destinations, false).await;
    let indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    persist_fixture(&mut dataset, indices).await;
    let version = dataset.manifest.version;
    let before: Vec<Uuid> = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .iter()
        .map(|index| index.uuid)
        .collect();
    assert!(
        dataset
            .load_indices()
            .await
            .unwrap()
            .iter()
            .all(|index| index.name != "i_idx")
    );
    for _ in 0..2 {
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        assert_eq!(dataset.manifest.version, version, "nothing committed");
        let after: Vec<Uuid> = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap()
            .iter()
            .map(|index| index.uuid)
            .collect();
        assert_eq!(after, before, "no segment written");
    }
    // A distributed driver gets nothing to run either.
    let plan = crate::index::optimize::plan_optimize_indices(&dataset, &OptimizeOptions::default())
        .await
        .unwrap();
    assert!(plan.tasks.is_empty() && plan.merges.is_empty(), "{plan:?}");
}

// After a tagged rewrite every segment's stored bitmap names only retired
// fragments, yet the tagged reader derives live coverage for it: a retrain
// with nothing unindexed still rebuilds the index, as it did before
// optimize ran as a plan.
#[tokio::test]
async fn retrain_rebuilds_a_tagged_index_with_nothing_unindexed() {
    use arrow_array::types::Float32Type;
    use lance_index::optimize::OptimizeOptions;

    let mut dataset = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .col(
            "vector",
            lance_datagen::array::rand_vec::<Float32Type>(4.into()),
        )
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(4))
        .await
        .unwrap();
    let mut ivf = lance_index::vector::ivf::IvfBuildParams::new(1);
    ivf.target_partition_size = Some(1);
    let params = crate::index::vector::VectorIndexParams::with_ivf_flat_params(
        lance_linalg::distance::DistanceType::L2,
        ivf,
    );
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vector_idx".into()),
            &params,
            true,
        )
        .await
        .unwrap();
    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;
    let indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    persist_fixture(&mut dataset, indices).await;

    let vector_segments = |indices: &[IndexMetadata]| {
        indices
            .iter()
            .filter(|index| index.name == "vector_idx")
            .cloned()
            .collect::<Vec<_>>()
    };
    let before = vector_segments(
        &crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap(),
    );
    assert!(
        dataset
            .unindexed_fragments("vector_idx")
            .await
            .unwrap()
            .is_empty()
    );
    assert!(before.iter().all(|segment| {
        segment
            .effective_fragment_bitmap(dataset.fragment_bitmap())
            .is_some_and(|bitmap| bitmap.is_empty())
    }));

    dataset
        .optimize_indices(&OptimizeOptions::retrain())
        .await
        .unwrap();
    let after = vector_segments(
        &crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap(),
    );
    assert!(
        !after.is_empty()
            && after
                .iter()
                .all(|segment| before.iter().all(|old| old.uuid != segment.uuid)),
        "retrain did not rebuild the index: {before:?} -> {after:?}"
    );
}

// The segment state matrix at the open layer. On one tagged snapshot
// (F0, F1 partitioned into F10, F11; F12 appended) a segment of every state:
//
// | state                | listing         | query open by uuid | maintenance open        |
// |----------------------|-----------------|--------------------|-------------------------|
// | identity (live only) | served, {12}    | serves             | serves (identity)       |
// | translating          | served, {10,11} | serves             | serves (translation)    |
// | partially withdrawn  | excluded        | error              | empty translation       |
// | empty last (files)   | excluded        | error              | empty translation       |
// | superseded           | excluded        | error              | empty translation       |
// | bitmap None          | excluded        | error              | skip (NotSupported)     |
// | corrupt details      | excluded        | error              | error                   |
//
// A query never opens an excluded segment (no scan was scheduled for its
// rows); maintenance replaces what it reads as empty, skips what it cannot
// translate and fails on what it cannot interpret. The deferred definition
// (no files) never reaches an open: the optimizer trains it from its
// definition (`awaits_training`); the withdrawn-to-empty scalar and vector
// rebuilds, the superseded prune and the remap skips are pinned by their own
// tests.
#[tokio::test]
async fn segment_state_matrix_at_the_open_layer() {
    use crate::index::frag_reuse::{
        OpenPurpose, ResolvedRemapping, open_row_id_remapping, open_row_id_remapping_with_plan,
    };
    use arrow_array::{ArrayRef, Int32Array};

    let mut dataset = fixture().await;
    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    let fri = install(&mut dataset, content, destinations, false).await;
    let appended = RecordBatch::try_from_iter(vec![(
        "i",
        Arc::new(Int32Array::from(vec![8, 9, 10, 11])) as ArrayRef,
    )])
    .unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(appended.clone())], appended.schema()),
            None,
        )
        .await
        .unwrap();
    // The appended fragment: live and on no lineage.
    let live_only = dataset
        .fragments()
        .iter()
        .map(|f| f.id as u32)
        .find(|id| !matches!(id, 10 | 11))
        .unwrap();
    let mut indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    let translating = indices
        .iter()
        .find(|index| index.name == "i_idx")
        .cloned()
        .unwrap();
    let derive = |name: &str, bitmap: Option<RoaringBitmap>| {
        let mut segment = translating.clone();
        segment.uuid = Uuid::new_v4();
        segment.name = name.to_string();
        segment.fragment_bitmap = bitmap;
        segment
    };
    let identity = derive("identity_idx", Some(RoaringBitmap::from_iter([live_only])));
    let partial = derive("partial_idx", Some(RoaringBitmap::from_iter([0u32])));
    let empty_last = derive("empty_idx", Some(RoaringBitmap::new()));
    let unknown = derive("unknown_idx", None);
    let mut corrupt = derive("corrupt_idx", translating.fragment_bitmap.clone());
    corrupt.index_details = None;
    // A newer sibling over both destinations supersedes the translating
    // segment of its own name.
    let mut superseded = derive("superseded_idx", translating.fragment_bitmap.clone());
    superseded.name = "superseded_idx".into();
    let direct = CreateIndexBuilder::new(
        &mut dataset,
        &["i"],
        IndexType::BTree,
        &ScalarIndexParams::default(),
    )
    .name("superseded_idx".into())
    .replace(true)
    .fragments(vec![10, 11])
    .execute_uncommitted()
    .await
    .unwrap();
    indices.extend([
        identity.clone(),
        partial.clone(),
        empty_last.clone(),
        unknown.clone(),
        corrupt.clone(),
        superseded.clone(),
        direct.clone(),
    ]);
    persist_fixture(&mut dataset, indices).await;

    let listed: HashMap<Uuid, RoaringBitmap> = dataset
        .load_indices()
        .await
        .unwrap()
        .iter()
        .filter_map(|index| Some((index.uuid, index.fragment_bitmap.clone()?)))
        .collect();
    let mapping = FragmentReuseIndex::open(&dataset, &fri).await.unwrap();
    let empty = RoaringBitmap::new();
    let no_coverage = mapping.translation_fingerprint(&empty, &empty, &[]);

    #[derive(Debug, PartialEq)]
    enum Cell {
        Serves,
        Empty,
        Skip,
        Error,
    }
    let query = |segment: &IndexMetadata| {
        let dataset = dataset.clone();
        let segment = segment.clone();
        async move {
            match open_row_id_remapping(&dataset, &segment, &NoOpMetricsCollector).await {
                Ok(_) => Cell::Serves,
                Err(_) => Cell::Error,
            }
        }
    };
    let maintenance = |segment: &IndexMetadata| {
        let dataset = dataset.clone();
        let segment = segment.clone();
        async move {
            match open_row_id_remapping_with_plan(
                &dataset,
                &segment,
                None,
                OpenPurpose::Maintenance,
                &NoOpMetricsCollector,
            )
            .await
            {
                Ok(Some((_, ResolvedRemapping::V1Translate { fingerprint, .. })))
                    if fingerprint == no_coverage =>
                {
                    Cell::Empty
                }
                Ok(_) => Cell::Serves,
                Err(error) if error.to_string().contains("cannot be translated") => Cell::Skip,
                Err(_) => Cell::Error,
            }
        }
    };
    let rows: [(&str, &IndexMetadata, Option<RoaringBitmap>, Cell, Cell); 7] = [
        (
            "identity",
            &identity,
            Some(RoaringBitmap::from_iter([live_only])),
            Cell::Serves,
            Cell::Serves,
        ),
        (
            "translating",
            &translating,
            Some(RoaringBitmap::from_iter([10u32, 11])),
            Cell::Serves,
            Cell::Serves,
        ),
        (
            "partially withdrawn",
            &partial,
            None,
            Cell::Error,
            Cell::Empty,
        ),
        ("empty last", &empty_last, None, Cell::Error, Cell::Empty),
        ("superseded", &superseded, None, Cell::Error, Cell::Empty),
        ("bitmap None", &unknown, None, Cell::Error, Cell::Skip),
        ("corrupt", &corrupt, None, Cell::Error, Cell::Error),
    ];
    for (state, segment, listing, query_cell, maintenance_cell) in rows {
        assert_eq!(
            listed.get(&segment.uuid).cloned(),
            listing,
            "{state}: listing"
        );
        assert_eq!(query(segment).await, query_cell, "{state}: query open");
        assert_eq!(
            maintenance(segment).await,
            maintenance_cell,
            "{state}: maintenance open"
        );
    }
    assert_eq!(
        listed.get(&direct.uuid),
        Some(&RoaringBitmap::from_iter([10u32, 11])),
        "the direct sibling serves the destinations"
    );
}

// The untested seam: a legacy-format vector file on a tagged table. Legacy
// readers only take the v0 remapper handle, which is `None` on a tagged
// history, so the tagged reader must exclude such a segment from coverage
// (`vector_supports_batch_remapping` is false for pre-(0,3) files) and the
// query must scan flat, rather than serve untranslated addresses through ANN.
#[tokio::test]
async fn legacy_vector_format_on_tagged_table_is_excluded_and_scans() {
    let mut dataset = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .col(
            "vector",
            lance_datagen::array::rand_vec::<arrow_array::types::Float32Type>(4.into()),
        )
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(64))
        .await
        .unwrap();
    // The legacy file format exists for IVF_PQ; enough rows to train a
    // 4-bit codebook over two sub-vectors.
    let mut params = crate::index::vector::VectorIndexParams::ivf_pq(
        1,
        4,
        2,
        lance_linalg::distance::DistanceType::L2,
        10,
    );
    params.version(crate::index::vector::IndexFileVersion::Legacy);
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vector_idx".into()),
            &params,
            true,
        )
        .await
        .unwrap();
    let uuid = dataset
        .load_index_by_name("vector_idx")
        .await
        .unwrap()
        .unwrap()
        .uuid;
    assert_eq!(
        dataset.vector_index_types("vector", &[uuid]).await.unwrap(),
        [IndexType::IvfPq]
    );
    let original = dataset
        .scan()
        .filter("i = 6")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let query = original["vector"].as_fixed_size_list().value(0);
    let query = query
        .as_primitive::<arrow_array::types::Float32Type>()
        .clone();

    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;

    assert!(matches!(
        dataset.vector_index_types("vector", &[uuid]).await,
        Err(Error::IndexNotFound { .. })
    ));
    // Excluded from the query listing: no coverage the reader can honor.
    assert!(
        !dataset
            .load_indices()
            .await
            .unwrap()
            .iter()
            .any(|index| index.name == "vector_idx"),
        "a legacy-format vector segment cannot be translated and must not claim coverage"
    );
    let mut scan = dataset.scan();
    scan.nearest("vector", &query, 1).unwrap();
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(!plan.contains("ANN"), "{plan}");
    let batch = scan.try_into_batch().await.unwrap();
    assert_eq!(batch["i"].as_primitive::<Int32Type>().value(0), 6);
}

/// Row-map label IO of one translating query on `dataset`: `(requests, bytes)`
/// against files under `_fri/`, plus the single matching value.
async fn fri_read_cost(dataset: &Dataset, value: i32) -> (usize, u64) {
    let filter = format!("i = {value}");
    let plan = dataset
        .scan()
        .filter(&filter)
        .unwrap()
        .explain_plan(false)
        .await
        .unwrap();
    assert!(plan.contains("ScalarIndexQuery"), "{plan}");
    dataset.table_state.storage.as_ref().io_stats_incremental();
    let batch = dataset
        .scan()
        .filter(&filter)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let stats = dataset.table_state.storage.as_ref().io_stats_incremental();
    assert_eq!(batch.num_rows(), 1, "{filter}");
    assert_eq!(
        batch
            .column_by_name("i")
            .unwrap()
            .as_primitive::<Int32Type>()
            .value(0),
        value
    );
    let fri: Vec<_> = stats
        .requests
        .iter()
        .filter(|request| request.path.as_ref().contains("/_fri/"))
        .collect();
    let bytes = fri
        .iter()
        .map(|request| {
            let range = request
                .range
                .as_ref()
                .unwrap_or_else(|| panic!("unranged FRI read: {request:?}"));
            range.end - range.start
        })
        .sum();
    (fri.len(), bytes)
}

// The row-map chunk cache only pays off when the index cache can retain a
// ~4 MiB chunk. Opened through the real dataset path with an index cache too
// small for that, a translating query must read exactly the block it needs
// instead of loading a whole chunk it cannot keep; with a cache that can keep
// the chunk, the second query is served entirely from memory. Measured on the
// dataset's own IO tracker: both request counts and bytes.
#[tokio::test]
async fn row_map_reads_follow_index_cache_capacity() {
    let dir = lance_core::utils::tempfile::TempStrDir::default();
    let mut dataset = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .into_dataset(&dir, FragmentCount::from(2), FragmentRowCount::from(16384))
        .await
        .unwrap();
    dataset
        .create_index(
            &["i"],
            IndexType::BTree,
            Some("i_idx".into()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    // 256-row blocks: a 32-block chunk is 8192 labels (16 KiB), a block 512 B,
    // so the row map spans four chunks and a chunk read is many times a block.
    let source_ids: Vec<u64> = dataset.fragments().iter().map(|f| f.id).collect();
    let (transition, destinations) =
        prepare_partition_with_block_rows(&dataset, &source_ids, 10, 256).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;
    let indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    persist_fixture(&mut dataset, indices).await;
    let uri = dataset.uri().to_string();
    drop(dataset);

    // Two rows in different BTree pages (so the second query cannot be served
    // by a cached translated page) but in the same row-map chunk.
    let (first, second) = (5000, 300);
    let open = |capacity: Option<usize>| {
        let uri = uri.clone();
        async move {
            let builder = crate::dataset::builder::DatasetBuilder::from_uri(&uri);
            match capacity {
                Some(capacity) => builder.with_index_cache_size_bytes(capacity),
                None => builder,
            }
            .load()
            .await
            .unwrap()
        }
    };

    // Default cache: the chunk is loaded once and retained, so a second query
    // in the same chunk performs no FRI IO at all.
    let dataset = open(None).await;
    let (default_requests, default_bytes) = fri_read_cost(&dataset, first).await;
    assert!(default_requests > 0);
    assert_eq!(
        fri_read_cost(&dataset, second).await,
        (0, 0),
        "a retained chunk serves the second query"
    );

    // Cache disabled: nothing can be retained, so each query pays the row-map
    // open plus one block read, never a chunk.
    let dataset = open(Some(0)).await;
    let (zero_requests, zero_bytes) = fri_read_cost(&dataset, first).await;
    assert!(
        zero_bytes < default_bytes,
        "without a cache a query reads a block, not a chunk: {zero_bytes} vs {default_bytes}"
    );
    assert!(
        zero_requests <= default_requests,
        "{zero_requests} vs {default_requests}"
    );
    let (repeat_requests, repeat_bytes) = fri_read_cost(&dataset, second).await;
    assert!(repeat_requests > 0);
    assert!(
        repeat_bytes < default_bytes,
        "{repeat_bytes} vs {default_bytes}"
    );

    // Cache smaller than one production chunk (4 MiB): the reader itself is
    // retained but labels are read per block, so the second query costs one
    // block read and no chunk is ever loaded.
    let dataset = open(Some(ROW_MAP_CACHE_CHUNK_BYTES - 1)).await;
    let (small_requests, small_bytes) = fri_read_cost(&dataset, first).await;
    assert!(
        small_bytes < default_bytes,
        "below chunk capacity a query reads a block, not a chunk: {small_bytes} vs {default_bytes}"
    );
    assert!(
        small_requests <= default_requests,
        "{small_requests} vs {default_requests}"
    );
    let (block_requests, block_bytes) = fri_read_cost(&dataset, second).await;
    assert_eq!(block_requests, 1, "exactly the block read");
    assert!(block_bytes < small_bytes, "{block_bytes} vs {small_bytes}");
}

/// Which index kinds the engine's single deferred-remap capability predicate
/// (`segment_supports_batch_remapping`) classifies as deferrable at this pin.
/// Asserts current behavior, so a later reclassification of HNSW shows up here.
#[tokio::test]
async fn capability_predicate_classifies_hnsw_as_deferrable() {
    use arrow_array::types::Float32Type;
    use lance_datagen::{BatchCount, RowCount, array};
    use lance_index::vector::hnsw::builder::HnswBuildParams;
    use lance_index::vector::ivf::IvfBuildParams;
    use lance_index::vector::sq::builder::SQBuildParams;

    let reader = lance_datagen::gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("vector", array::rand_vec::<Float32Type>(32.into()))
        .into_reader_rows(RowCount::from(512), BatchCount::from(1));
    let mut dataset = Dataset::write(reader, "memory://hnsw_capability", None)
        .await
        .unwrap();
    let params = crate::index::vector::VectorIndexParams::with_ivf_hnsw_sq_params(
        lance_linalg::distance::MetricType::L2,
        IvfBuildParams {
            num_partitions: Some(2),
            ..Default::default()
        },
        HnswBuildParams {
            max_level: 4,
            m: 8,
            ef_construction: 32,
            prefetch_distance: None,
        },
        SQBuildParams::default(),
    );
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("hnsw_idx".into()),
            &params,
            false,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("id_idx".into()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();

    let indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap();
    let hnsw = indices.iter().find(|i| i.name == "hnsw_idx").unwrap();
    let btree = indices.iter().find(|i| i.name == "id_idx").unwrap();

    // A modern-format HNSW segment: the engine says it CAN defer, because
    // `vector_supports_batch_remapping` tests only the index file version.
    assert_eq!(
        super::segment_supports_batch_remapping(&dataset, hnsw)
            .await
            .unwrap(),
        Some(true),
        "HNSW is deferrable at this pin"
    );
    // A BTree segment: deferrable through the scalar plugin capability.
    assert_eq!(
        super::segment_supports_batch_remapping(&dataset, btree)
            .await
            .unwrap(),
        Some(true),
        "BTree keeps its normal deferred behavior"
    );
    // Absent details is the fail-closed third state.
    let mut opaque = hnsw.clone();
    opaque.index_details = None;
    assert_eq!(
        super::segment_supports_batch_remapping(&dataset, &opaque)
            .await
            .unwrap(),
        None,
        "unreadable metadata is neither deferrable nor silently withdrawn"
    );
}

// The commit check reads every segment of the name from its own index file,
// never through the fragment reuse history: neither the new segment, which is
// not in the manifest yet, nor a retained one the reader derives no coverage
// for, which a query refuses, fails the commit.
#[tokio::test]
async fn raw_vector_commit_reads_staged_and_uncovered_segments() {
    use crate::dataset::CommitBuilder;
    use crate::dataset::transaction::{Operation, Transaction};
    use crate::index::frag_reuse::open_row_id_remapping;

    let mut dataset = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .col(
            "vector",
            lance_datagen::array::rand_vec::<arrow_array::types::Float32Type>(4.into()),
        )
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(4))
        .await
        .unwrap();
    let params = crate::index::vector::VectorIndexParams::ivf_flat(
        1,
        lance_linalg::distance::DistanceType::L2,
    );
    dataset
        .create_index(
            &["vector"],
            IndexType::Vector,
            Some("vector_idx".into()),
            &params,
            false,
        )
        .await
        .unwrap();
    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;
    let mut indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    let superseded = indices
        .iter()
        .find(|index| index.name == "vector_idx")
        .cloned()
        .unwrap();
    // A sibling built directly over the destinations owns them, so the reader
    // derives no coverage for the segment built before the rewrite.
    let destination_ids = dataset
        .fragments()
        .iter()
        .map(|fragment| fragment.id as u32)
        .collect::<Vec<_>>();
    let mut direct = CreateIndexBuilder::new(&mut dataset, &["vector"], IndexType::Vector, &params)
        .name("worker_idx".into())
        .fragments(destination_ids)
        .execute_uncommitted()
        .await
        .unwrap();
    direct.name = "vector_idx".into();
    indices.push(direct);
    persist_fixture(&mut dataset, indices).await;
    let Err(err) = open_row_id_remapping(&dataset, &superseded, &NoOpMetricsCollector).await else {
        panic!("a query must refuse a segment the reader derives no coverage for");
    };
    assert!(
        matches!(err, lance_core::Error::NotSupported { .. })
            && err.to_string().contains("query coverage is unavailable"),
        "{err:?}"
    );

    let rows = dataset.scan().try_into_batch().await.unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(rows.clone())], rows.schema()),
            None,
        )
        .await
        .unwrap();
    let appended = dataset
        .fragments()
        .iter()
        .map(|fragment| fragment.id as u32)
        .max()
        .unwrap();
    let mut staged = CreateIndexBuilder::new(&mut dataset, &["vector"], IndexType::Vector, &params)
        .name("worker_idx".into())
        .fragments(vec![appended])
        .execute_uncommitted()
        .await
        .unwrap();
    staged.name = "vector_idx".into();
    let staged_uuid = staged.uuid;

    let transaction = Transaction::new(
        dataset.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![staged],
            removed_indices: vec![],
        },
        None,
    );
    let dataset = CommitBuilder::new(Arc::new(dataset))
        .execute(transaction)
        .await
        .unwrap();
    let segments: Vec<_> = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .iter()
        .filter(|index| index.name == "vector_idx")
        .map(|index| index.uuid)
        .collect();
    assert_eq!(segments.len(), 3, "{segments:?}");
    assert!(segments.contains(&staged_uuid) && segments.contains(&superseded.uuid));

    // One search across the two segments the reader lists, the direct sibling
    // and the new one, against an exact scan.
    let query = arrow_array::Float32Array::from(vec![0.0f32; 4]);
    let mut row_ids = Vec::new();
    for use_index in [true, false] {
        let mut scan = dataset.scan();
        scan.with_row_id()
            .nearest("vector", &query, 4)
            .unwrap()
            .use_index(use_index);
        if use_index {
            let plan = scan.explain_plan(true).await.unwrap();
            assert!(plan.contains("deltas=2"), "{plan}");
        }
        let found = scan.try_into_batch().await.unwrap();
        row_ids.push(
            found[lance_core::ROW_ID]
                .as_primitive::<arrow_array::types::UInt64Type>()
                .values()
                .iter()
                .copied()
                .collect::<std::collections::HashSet<_>>(),
        );
    }
    let recall = row_ids[0].intersection(&row_ids[1]).count() as f32 / 4.0;
    assert!(recall >= 0.5, "recall {recall}");
}

// A segment of an older format, like an index extension's, has no metadata
// the check reads without opening it, so it is opened, on the identity plan:
// under the tagged history the snapshot has no plan for a staged segment, and
// a retained legacy one whose fragments a rewrite moved is one the history
// cannot translate. Opened so, the two are still compared.
#[rstest::rstest]
#[case::same_metric(lance_linalg::distance::DistanceType::L2)]
#[case::other_metric(lance_linalg::distance::DistanceType::Dot)]
#[tokio::test]
async fn raw_vector_commit_opens_legacy_segments_on_the_identity_plan(
    #[case] staged_metric: lance_linalg::distance::DistanceType,
) {
    use crate::dataset::CommitBuilder;
    use crate::dataset::transaction::{Operation, Transaction};
    use crate::index::frag_reuse::{MissingCoverageReason, segment_coverage_reason};
    use crate::index::vector::ivf::v2::tests::build_legacy_v1_segment;
    use lance_linalg::distance::DistanceType;

    // 256 rows: enough to train a legacy codebook.
    let mut dataset = lance_datagen::gen_batch()
        .col("i", lance_datagen::array::step::<Int32Type>())
        .col(
            "vector",
            lance_datagen::array::rand_vec::<arrow_array::types::Float32Type>(8.into()),
        )
        .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(128))
        .await
        .unwrap();
    let retained = build_legacy_v1_segment(&dataset, DistanceType::L2, vec![0, 1]).await;
    persist_fixture(&mut dataset, vec![retained.clone()]).await;
    let (transition, destinations) = prepare(&dataset).await;
    let content = InlineContent {
        legacy_versions: vec![],
        transitions: vec![transition],
    }
    .encode_to_vec();
    install(&mut dataset, content, destinations, false).await;
    let indices = crate::index::loading::load_all_indices(&dataset)
        .await
        .unwrap()
        .as_ref()
        .clone();
    persist_fixture(&mut dataset, indices).await;
    assert_eq!(
        segment_coverage_reason(&dataset, &retained).await.unwrap(),
        Some(MissingCoverageReason::Unsupported)
    );

    let rows = dataset.scan().try_into_batch().await.unwrap();
    dataset
        .append(
            RecordBatchIterator::new(vec![Ok(rows.clone())], rows.schema()),
            None,
        )
        .await
        .unwrap();
    let appended = dataset
        .fragments()
        .iter()
        .map(|fragment| fragment.id as u32)
        .max()
        .unwrap();
    let staged = build_legacy_v1_segment(&dataset, staged_metric, vec![appended]).await;

    let transaction = Transaction::new(
        dataset.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![staged.clone()],
            removed_indices: vec![],
        },
        None,
    );
    let result = CommitBuilder::new(Arc::new(dataset))
        .execute(transaction)
        .await;
    if staged_metric == DistanceType::L2 {
        let dataset = result.unwrap();
        let segments: Vec<_> = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap()
            .iter()
            .filter(|index| index.name == "shared")
            .map(|index| index.uuid)
            .collect();
        assert_eq!(segments, vec![retained.uuid, staged.uuid]);
    } else {
        let err = result.unwrap_err();
        assert!(
            matches!(err, lance_core::Error::InvalidInput { .. }),
            "expected InvalidInput, got {err:?}"
        );
        assert!(
            err.to_string().contains("Dot") && err.to_string().contains("L2"),
            "{err}"
        );
    }
}
