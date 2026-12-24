// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Index segments staged before a deferred compaction, merged and committed
//! after it: the merged coverage follows rows through the compaction only for
//! fragments whose indexed data has not changed since the segments were built.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Int32Type};
use arrow_array::{ArrayRef, Int32Array, RecordBatch, RecordBatchIterator};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use lance_core::utils::tempfile::TempStrDir;
use lance_datagen::{BatchCount, RowCount, array, gen_batch};
use lance_index::IndexType;
use lance_index::frag_reuse::{CompactFragReuseIndex, FragReuseIndexDetails};
use lance_index::scalar::{
    BuiltinIndexType, FullTextSearchQuery, InvertedIndexParams, ScalarIndexParams,
};
use lance_table::format::IndexMetadata;
use lance_table::format::overlay::OverlayCoverage;
use roaring::RoaringBitmap;
use rstest::rstest;
use uuid::Uuid;

use super::dataset_overlay_index_masking::{
    commit_overlay, create_base_dataset_with, i32_array, ids_matching,
};
use crate::Dataset;
use crate::dataset::index::frag_reuse::cleanup_frag_reuse_index;
use crate::dataset::optimize::remapping::remap_column_index;
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::transaction::{Operation, Transaction};
use crate::dataset::{
    MergeInsertBuilder, MergeInsertWriteMode, NewColumnTransform, WhenMatched, WhenNotMatched,
    WriteDestination, WriteParams,
};
use crate::index::{
    CreateIndexBuilder, DatasetIndexExt, IntoIndexSegment,
    provenance::fresh_fragments,
    provenance::{StagedCoverageMode, prune_stale_segment_coverage},
    vector::details::vector_index_details_default,
};
use crate::utils::test::compact_into_two;
#[cfg(feature = "geo")]
use crate::utils::test::geo;

/// `age` staged one segment per fragment; a committed index on `id` gives the
/// compaction an index to defer.
async fn btree_staged() -> (Dataset, Vec<lance_table::format::IndexMetadata>) {
    let mut dataset = create_base_dataset_with(false).await;
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let fragment_ids = dataset
        .get_fragments()
        .iter()
        .map(|fragment| fragment.id() as u32)
        .collect();
    let staged = crate::utils::test::stage_index_segments(
        &mut dataset,
        "age",
        IndexType::BTree,
        &ScalarIndexParams::default(),
        "age_staged",
        fragment_ids,
    )
    .await;
    (dataset, staged)
}

/// Compacts everything into one fragment with deferred remap; returns its id.
async fn btree_compact(dataset: &mut Dataset) -> u64 {
    compact_files(
        dataset,
        CompactionOptions {
            target_rows_per_fragment: 12,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    dataset.get_fragments()[0].id() as u64
}

#[rstest]
#[case::both_inputs(true)]
#[case::first_input_only(false)]
#[tokio::test]
async fn fts_covering_merge_across_append(
    #[case] stage_appended: bool,
    #[values(false, true)] stable_row_ids: bool,
) -> crate::Result<()> {
    let rows = |id: i32| -> crate::Result<_> {
        let batch = arrow_array::record_batch!(("id", Int32, [id]), ("text", Utf8, ["pear"]))?;
        let schema = batch.schema();
        Ok(RecordBatchIterator::new([Ok(batch)], schema))
    };
    let mut dataset = Dataset::write(
        rows(10)?,
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await?;
    let params = InvertedIndexParams::default().with_covering_columns(vec!["id".into()]);
    let stage = async |ds: &mut Dataset, fragment| {
        ds.create_index_builder(&["text"], IndexType::Inverted, &params)
            .name("fts".into())
            .fragments(vec![fragment])
            .execute_uncommitted()
            .await
    };
    let mut segments = vec![stage(&mut dataset, 0).await?];
    dataset.append(rows(20)?, None).await?;
    if stage_appended {
        segments.push(stage(&mut dataset, 1).await?);
    }
    // A published index gives compaction a remap to defer.
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await?;
    let destination = btree_compact(&mut dataset).await as u32;
    assert_eq!(
        dataset.fragment_bitmap().as_ref(),
        &RoaringBitmap::from([2])
    );
    let merged = dataset.merge_existing_index_segments(segments).await?;
    dataset
        .commit_existing_index_segments("fts", "text", vec![merged])
        .await?;

    let indices = dataset.load_indices_by_name("fts").await?;
    assert_eq!(indices.len(), 1);
    assert_eq!(
        indices[0]
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .contains(destination),
        stage_appended
    );
    for fast in [false, true] {
        let mut scan = dataset.scan();
        scan.full_text_search(FullTextSearchQuery::new("pear".into()).with_column("text".into())?)?
            .project(&["id"])?;
        if fast {
            scan.fast_search();
        }
        let hits = scan.try_into_batch().await?;
        let mut ids = hits["id"].as_primitive::<Int32Type>().values().to_vec();
        ids.sort_unstable();
        assert_eq!(
            ids,
            if fast && !stage_appended {
                vec![]
            } else {
                vec![10, 20]
            }
        );
    }
    Ok(())
}

/// [`btree_staged`], then [`btree_compact`].
async fn btree_staged_over_a_compaction() -> (Dataset, Vec<lance_table::format::IndexMetadata>, u64)
{
    let (mut dataset, staged) = btree_staged().await;
    let rewritten = btree_compact(&mut dataset).await;
    (dataset, staged, rewritten)
}

/// Compacts, then merges and commits the `age` segments.
async fn btree_merge_and_commit(
    mut dataset: Dataset,
    staged: Vec<lance_table::format::IndexMetadata>,
) -> Dataset {
    btree_compact(&mut dataset).await;
    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    dataset
        .commit_existing_index_segments("age_staged", "age", vec![merged])
        .await
        .unwrap();
    dataset
}

/// A restore removes an overlay the segments indexed: coverage is dropped.
#[rstest]
#[tokio::test]
async fn test_btree_merge_drops_coverage_a_restore_took_an_overlay_from(
    #[values(false, true)] clean_build: bool,
) {
    let mut dataset = create_base_dataset_with(false).await;
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let before_overlay = dataset.manifest.version;
    let fragment = dataset.get_fragments()[0].id() as u64;
    let mut dataset = commit_overlay(
        dataset,
        "age_overlay",
        fragment,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([0u32])),
        vec![i32_array([Some(999)])],
    )
    .await;
    let fragment_ids = dataset
        .get_fragments()
        .iter()
        .map(|fragment| fragment.id() as u32)
        .collect();
    let staged = crate::utils::test::stage_index_segments(
        &mut dataset,
        "age",
        IndexType::BTree,
        &ScalarIndexParams::default(),
        "age_staged",
        fragment_ids,
    )
    .await;

    let mut dataset = dataset.checkout_version(before_overlay).await.unwrap();
    dataset.restore().await.unwrap();
    if clean_build {
        clean_up(&dataset, vec![staged[0].dataset_version]).await;
    }
    let dataset = Box::pin(btree_merge_and_commit(dataset, staged)).await;

    assert_eq!(
        ids_matching(&dataset, "age = 0").await,
        vec![0],
        "the restored value is missing: the merged index still answers with the \
         overlay the restore took away"
    );
    assert!(ids_matching(&dataset, "age = 999").await.is_empty());
}

/// A restore revives a row the segments never indexed: coverage is dropped.
#[tokio::test]
async fn test_btree_merge_drops_coverage_a_restore_revived_a_row_in() {
    let mut dataset = create_base_dataset_with(false).await;
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let before_delete = dataset.manifest.version;
    dataset.delete("id = 3").await.unwrap();
    let fragment_ids = dataset
        .get_fragments()
        .iter()
        .map(|fragment| fragment.id() as u32)
        .collect();
    let staged = crate::utils::test::stage_index_segments(
        &mut dataset,
        "age",
        IndexType::BTree,
        &ScalarIndexParams::default(),
        "age_staged",
        fragment_ids,
    )
    .await;

    let mut dataset = dataset.checkout_version(before_delete).await.unwrap();
    dataset.restore().await.unwrap();
    let dataset = Box::pin(btree_merge_and_commit(dataset, staged)).await;

    assert_eq!(
        ids_matching(&dataset, "age = 30").await,
        vec![3],
        "the revived row is missing: the merged index claimed a fragment holding a \
         row it never indexed"
    );
}

#[rstest]
#[case::cleanup_revives_all(true, false, true, false)]
#[case::cleanup_revives_some(true, true, true, false)]
#[case::cleanup_more_deletions(true, true, false, false)]
#[case::cleanup_from_updated_handle(true, false, true, true)]
#[case::distributed_revives_all(false, false, true, false)]
#[case::distributed_revives_some(false, true, true, false)]
#[case::distributed_more_deletions(false, true, false, false)]
#[tokio::test]
async fn test_create_index_revived_rows(
    #[case] is_after_cleanup: bool,
    #[case] has_prior_deletion: bool,
    #[case] has_revived_rows: bool,
    #[case] submit_from_updated_handle: bool,
) {
    let mut build = create_base_dataset_with(false).await;
    if has_prior_deletion {
        build.delete("id = 1").await.unwrap();
    }
    let restore_version = build.manifest.version;
    build.delete("id = 3").await.unwrap();
    let params = ScalarIndexParams::default();
    let staged = CreateIndexBuilder::new(&mut build, &["id"], IndexType::BTree, &params)
        .name("staged".to_string())
        .execute_uncommitted()
        .await
        .unwrap();
    assert_eq!(
        staged.fragment_bitmap,
        Some(RoaringBitmap::from_iter([0, 1]))
    );

    let mut current = if has_revived_rows {
        let mut restored = build.checkout_version(restore_version).await.unwrap();
        restored.restore().await.unwrap();
        restored
    } else {
        let mut deleted = build.clone();
        deleted.delete("id = 4").await.unwrap();
        deleted
    };
    let intervening_version = current.manifest.version;
    current
        .append(
            gen_batch()
                .col("id", array::fill::<Int32Type>(12))
                .col("age", array::fill::<Int32Type>(120))
                .into_reader_rows(RowCount::from(1), BatchCount::from(1)),
            None,
        )
        .await
        .unwrap();

    let committed = if is_after_cleanup {
        // Remove precisely the restore/delete commit: the build snapshot and
        // its deletion file survive, but transaction replay cannot see it.
        let path = current
            .manifest_location()
            .naming_scheme
            .manifest_path(&current.table_state.base, intervening_version);
        current.table_state.storage.delete(&path).await.unwrap();
        let mut submission = if submit_from_updated_handle {
            current.clone()
        } else {
            build.clone()
        };
        submission
            .apply_commit(
                Transaction::new(
                    build.manifest.version,
                    Operation::CreateIndex {
                        new_indices: vec![staged],
                        removed_indices: vec![],
                    },
                    None,
                ),
                &Default::default(),
                &Default::default(),
            )
            .await
            .unwrap();
        submission
    } else {
        // Untagged tables do not replay the staged segment's transactions.
        current
            .commit_existing_index_segments("staged", "id", vec![staged])
            .await
            .unwrap();
        current
    };

    assert_eq!(
        ids_matching(&committed, "id = 3").await,
        if has_revived_rows { vec![3] } else { vec![] }
    );
    let mut scan = committed.scan();
    scan.use_scalar_index(false);
    scan.filter("id = 3").unwrap();
    assert_eq!(
        scan.try_into_batch().await.unwrap().num_rows(),
        usize::from(has_revived_rows)
    );
    assert_eq!(ids_matching(&committed, "id = 7").await, vec![7]);
    assert_eq!(ids_matching(&committed, "id = 12").await, vec![12]);
    let indices = committed.load_indices().await.unwrap();
    let index = indices.iter().find(|index| index.name == "staged").unwrap();
    assert_eq!(
        index.fragment_bitmap,
        Some(if has_revived_rows {
            RoaringBitmap::from_iter([1])
        } else {
            RoaringBitmap::from_iter([0, 1])
        })
    );
}

/// Rewrites `column` of `fragment` into a new file.
async fn replace_column(
    dataset: Dataset,
    fragment: u64,
    column: &str,
    values: ArrayRef,
) -> Dataset {
    let schema = dataset.schema().project(&[column]).unwrap();
    let batch = RecordBatch::try_new(Arc::new(ArrowSchema::from(&schema)), vec![values]).unwrap();
    let replacement = dataset
        .get_fragment(fragment as usize)
        .unwrap()
        .write_columns(futures::stream::iter([Ok(batch)]), &schema)
        .await
        .unwrap();
    let read_version = dataset.version().version;
    Dataset::commit(
        WriteDestination::Dataset(Arc::new(dataset)),
        Operation::DataReplacement {
            replacements: vec![replacement],
            data_change: true,
        },
        Some(read_version),
        None,
        None,
        Arc::new(Default::default()),
        false,
    )
    .await
    .unwrap()
}

/// Rows per fragment in the RTree tests.
#[cfg(feature = "geo")]
const RTREE_ROWS_PER_FRAGMENT: i32 = 10;

fn fragment_ids(dataset: &Dataset) -> Vec<u32> {
    dataset
        .get_fragments()
        .iter()
        .map(|fragment| fragment.id() as u32)
        .collect()
}

#[cfg(feature = "geo")]
async fn rtree_compact(dataset: &mut Dataset, fragments_per_group: i32) {
    compact_files(
        dataset,
        geo::deferred_compaction(RTREE_ROWS_PER_FRAGMENT, fragments_per_group),
        None,
    )
    .await
    .unwrap();
}

/// Overlays the geometry of one row of `fragment_id`.
#[cfg(feature = "geo")]
async fn rtree_overlay_geometry(dataset: Dataset, field_id: i32, fragment_id: u64) -> Dataset {
    commit_overlay(
        dataset,
        "geometry_overlay",
        fragment_id,
        &[field_id],
        OverlayCoverage::dense(RoaringBitmap::from_iter([0u32])),
        vec![geo::line_strings(9_999, 1)],
    )
    .await
}

/// Asserts the merged index covers nothing, so its rows are scanned.
#[cfg(feature = "geo")]
async fn assert_merge_covers_nothing(
    dataset: &Dataset,
    staged: Vec<lance_table::format::IndexMetadata>,
    what: &str,
) {
    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    let coverage = merged
        .fragment_bitmap
        .as_ref()
        .expect("a merged segment records what it covers");
    assert!(
        coverage.is_empty(),
        "the merged index claimed a fragment {what}, so its superseded entries \
         would be served instead of rescanned"
    );
}

/// A dataset with a committed RTree index and RTree segments staged over every
/// fragment, plus the geometry field id.
#[cfg(feature = "geo")]
async fn rtree_staged(
    dir: &TempStrDir,
    fragments: i32,
) -> (Dataset, Vec<lance_table::format::IndexMetadata>, i32) {
    let (mut dataset, params) =
        geo::dataset_with_committed_rtree_index(dir.as_str(), RTREE_ROWS_PER_FRAGMENT, fragments)
            .await;
    let geometry = dataset.schema().field("geometry").unwrap().id;
    let sources = fragment_ids(&dataset);
    let staged = geo::stage_rtree_segments(&mut dataset, &params, sources).await;
    (dataset, staged, geometry)
}

/// When an overlay on the indexed column lands, relative to the compactions.
#[cfg(feature = "geo")]
#[derive(Clone, Copy, Debug)]
enum OverlayTiming {
    /// On the compaction's output.
    AfterCompaction,
    /// On a source; the compaction folds it into the output.
    BeforeCompaction,
    /// On a source of each first-round group, then two compactions; the
    /// fragments that folded them are gone.
    BeforeTwoCompactions,
    /// On the first compaction's output, folded in by the second.
    BetweenCompactions,
}

/// A final overlay is refreshable. Once folded into a compaction it can no longer
/// identify the rows to replace.
#[cfg(feature = "geo")]
#[rstest]
#[case::after_compaction(OverlayTiming::AfterCompaction)]
#[case::before_compaction(OverlayTiming::BeforeCompaction)]
#[case::before_two_compactions(OverlayTiming::BeforeTwoCompactions)]
#[case::between_compactions(OverlayTiming::BetweenCompactions)]
#[tokio::test]
async fn test_rtree_merge_coverage_depends_on_whether_compaction_folded_the_overlay(
    #[case] timing: OverlayTiming,
) {
    let dir = TempStrDir::default();
    let fragments = match timing {
        OverlayTiming::AfterCompaction | OverlayTiming::BeforeCompaction => 3,
        OverlayTiming::BeforeTwoCompactions | OverlayTiming::BetweenCompactions => 4,
    };
    let (mut dataset, staged, geometry) = rtree_staged(&dir, fragments).await;
    let first = |dataset: &Dataset| fragment_ids(dataset)[0] as u64;

    match timing {
        OverlayTiming::AfterCompaction => {
            rtree_compact(&mut dataset, 3).await;
            let produced = first(&dataset);
            dataset = rtree_overlay_geometry(dataset, geometry, produced).await;
        }
        OverlayTiming::BeforeCompaction => {
            let source = first(&dataset);
            dataset = rtree_overlay_geometry(dataset, geometry, source).await;
            rtree_compact(&mut dataset, 3).await;
        }
        OverlayTiming::BeforeTwoCompactions => {
            // Folding a newer overlay drops the output from the committed
            // index, and compaction never mixes indexed and unindexed
            // fragments, so both first-round outputs must fold one for the
            // second compaction to merge them.
            let sources = fragment_ids(&dataset);
            for source in [sources[0], sources[2]] {
                dataset = rtree_overlay_geometry(dataset, geometry, source as u64).await;
            }
            rtree_compact(&mut dataset, 2).await;
            rtree_compact(&mut dataset, 4).await;
            assert_eq!(dataset.get_fragments().len(), 1);
        }
        OverlayTiming::BetweenCompactions => {
            rtree_compact(&mut dataset, 2).await;
            assert_eq!(dataset.get_fragments().len(), 2);
            let intermediate = first(&dataset);
            dataset = rtree_overlay_geometry(dataset, geometry, intermediate).await;
            rtree_compact(&mut dataset, 4).await;
            assert_eq!(dataset.get_fragments().len(), 1);
        }
    }

    if matches!(timing, OverlayTiming::AfterCompaction) {
        let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
        assert_eq!(
            merged.fragment_bitmap,
            Some(fragment_ids(&dataset).into_iter().collect())
        );
        dataset
            .commit_existing_index_segments("geometry_idx", "geometry", vec![merged])
            .await
            .unwrap();
        assert_rtree_overlay_entries(&dataset).await;
        return;
    }
    assert_merge_covers_nothing(
        &dataset,
        staged,
        &format!("an overlay reached ({timing:?})"),
    )
    .await;
}

/// Inspect the physical tree through its spatial search, bypassing the scanner's
/// exact geometry recheck and overlay compensation.
#[cfg(feature = "geo")]
async fn assert_rtree_overlay_entries(dataset: &Dataset) {
    use super::dataset_overlay_index_masking::scalar_index_hits;
    use lance_geo::query::{GeoQuery, RelationQuery};

    for (x, count) in [(-1, 0), (9_999, 1)] {
        let geometry = geo::line_strings(x, 1);
        let query = GeoQuery::IntersectQuery(RelationQuery {
            value: datafusion::scalar::ScalarValue::try_from_array(&geometry, 0).unwrap(),
            field: arrow_schema::Field::from(dataset.schema().field("geometry").unwrap()),
        });
        assert_eq!(
            scalar_index_hits(dataset, "geometry", "geometry_idx", &query).await,
            count,
            "query at {x}"
        );
    }
}

#[cfg(feature = "geo")]
#[rstest]
#[case::explicit(None)]
#[case::optimize(Some(false))]
#[case::distributed_optimize(Some(true))]
#[tokio::test]
async fn test_rtree_merge_refreshes_overlay_and_keeps_coverage(#[case] optimize: Option<bool>) {
    use lance_index::optimize::OptimizeOptions;

    let dir = TempStrDir::default();
    let (dataset, staged, field) = rtree_staged(&dir, 2).await;
    let mut dataset = rtree_overlay_geometry(dataset, field, 0).await;
    if let Some(bounded) = optimize {
        dataset
            .commit_existing_index_segments("geometry_idx", "geometry", staged)
            .await
            .unwrap();
        let options = OptimizeOptions::merge(2).max_rows_per_task(bounded.then_some(10));
        if bounded {
            use crate::index::optimize::{commit_optimize_indices, plan_optimize_indices};
            let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
            let mut tasks = Vec::new();
            for task in &plan.tasks {
                tasks.extend(task.execute(&dataset).await.unwrap());
            }
            let mut merged = Vec::new();
            for group in &plan.merges {
                merged.extend(group.execute(&dataset, &tasks).await.unwrap());
            }
            commit_optimize_indices(&mut dataset, merged, &options)
                .await
                .unwrap();
        } else {
            dataset.optimize_indices(&options).await.unwrap();
        }
    } else {
        let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
        dataset
            .commit_existing_index_segments("geometry_idx", "geometry", vec![merged])
            .await
            .unwrap();
    }
    let segments = dataset.load_indices_by_name("geometry_idx").await.unwrap();
    assert_eq!(segments.len(), 1);
    assert_eq!(
        segments[0].fragment_bitmap,
        Some([0, 1].into_iter().collect())
    );
    assert_rtree_overlay_entries(&dataset).await;
}

/// An overlay folded into one group does not cost coverage of another group.
#[cfg(feature = "geo")]
#[tokio::test]
async fn test_rtree_merge_keeps_coverage_when_a_materialized_overlay_is_on_another_group() {
    let dir = TempStrDir::default();
    let (mut dataset, params) =
        geo::dataset_with_committed_rtree_index(dir.as_str(), RTREE_ROWS_PER_FRAGMENT, 4).await;
    let geometry = dataset.schema().field("geometry").unwrap().id;
    // Only the pair the overlay leaves alone.
    let ours = fragment_ids(&dataset).split_off(2);
    let staged = geo::stage_rtree_segments(&mut dataset, &params, ours).await;

    let overlaid = fragment_ids(&dataset)[0] as u64;
    let mut dataset = rtree_overlay_geometry(dataset, geometry, overlaid).await;
    rtree_compact(&mut dataset, 2).await;
    assert_eq!(dataset.get_fragments().len(), 2);

    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    let coverage = merged
        .fragment_bitmap
        .as_ref()
        .expect("a merged segment records what it covers");
    assert_eq!(
        coverage.len(),
        1,
        "the merged index gave up coverage over an overlay materialized into a \
         rewrite group its segments never covered, costing a flat scan for nothing"
    );
}

/// The same rule for BTree: an overlay folded in by compaction drops coverage.
#[rstest]
#[tokio::test]
async fn test_btree_merge_drops_a_fragment_a_compaction_materialized_an_overlay_into(
    #[values(false, true)] clean_build: bool,
) {
    let (dataset, staged) = btree_staged().await;
    let source = dataset.get_fragments()[0].id() as u64;
    let mut dataset = commit_overlay(
        dataset,
        "age_overlay",
        source,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([0u32])),
        vec![i32_array([Some(999)])],
    )
    .await;
    btree_compact(&mut dataset).await;
    if clean_build {
        clean_up(&dataset, vec![staged[0].dataset_version]).await;
    }
    assert!(
        dataset
            .get_fragments()
            .iter()
            .all(|fragment| fragment.metadata().overlays.is_empty()),
        "the compaction materializes the overlay into the fragment it writes"
    );

    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    dataset
        .commit_existing_index_segments("age_staged", "age", vec![merged])
        .await
        .unwrap();
    assert_eq!(
        ids_matching(&dataset, "age = 999").await,
        vec![0],
        "the overlaid value is missing: the merged index claimed the fragment the \
         compaction materialized the overlay into"
    );
    assert!(
        ids_matching(&dataset, "age = 0").await.is_empty(),
        "the value the overlay replaced is still answered"
    );
}

/// A data replacement after the compaction drops coverage (RTree).
#[cfg(feature = "geo")]
#[tokio::test]
async fn test_rtree_merge_drops_a_fragment_replaced_since_the_compaction() {
    let dir = TempStrDir::default();
    let (mut dataset, params) =
        geo::dataset_with_committed_rtree_index(dir.as_str(), RTREE_ROWS_PER_FRAGMENT, 3).await;
    let sources = fragment_ids(&dataset);
    let staged = geo::stage_rtree_segments(&mut dataset, &params, sources).await;
    rtree_compact(&mut dataset, 3).await;
    let rewritten = fragment_ids(&dataset)[0];

    let dataset = replace_column(
        dataset,
        rewritten as u64,
        "geometry",
        geo::line_strings(9_999, RTREE_ROWS_PER_FRAGMENT * 3),
    )
    .await;

    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    assert!(
        !merged.fragment_bitmap.as_ref().unwrap().contains(rewritten),
        "the merged index claimed a remapped fragment whose geometry file was replaced"
    );
}

/// A data replacement after the compaction drops coverage (BTree).
#[tokio::test]
async fn test_btree_merge_drops_a_fragment_replaced_since_the_compaction() {
    let (dataset, staged, rewritten) = btree_staged_over_a_compaction().await;
    let replaced = Arc::new(Int32Array::from_iter_values((0..12).map(|_| 999))) as ArrayRef;
    let mut dataset = replace_column(dataset, rewritten, "age", replaced).await;

    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    dataset
        .commit_existing_index_segments("age_staged", "age", vec![merged])
        .await
        .unwrap();
    assert_eq!(
        ids_matching(&dataset, "age = 999").await.len(),
        12,
        "the replaced values are missing: the merged index claimed a fragment whose \
         indexed column was rewritten after the compaction produced it"
    );
}

/// An in-place update on the compaction's output drops coverage (BTree).
#[tokio::test]
async fn test_btree_merge_drops_a_fragment_updated_in_place_since_the_compaction() {
    use crate::dataset::{MergeInsertBuilder, MergeInsertWriteMode, WhenMatched, WhenNotMatched};
    let (mut dataset, staged, rewritten) = btree_staged_over_a_compaction().await;
    // A column the patch leaves alone, so the update rewrites `age` in place.
    dataset
        .add_columns(
            crate::dataset::NewColumnTransform::SqlExpressions(vec![("spare".into(), "42".into())]),
            None,
            None,
        )
        .await
        .unwrap();
    let patch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, true),
            ArrowField::new("age", DataType::Int32, true),
        ])),
        vec![
            Arc::new(Int32Array::from(vec![0])),
            Arc::new(Int32Array::from(vec![999])),
        ],
    )
    .unwrap();
    let schema = patch.schema();
    let mut merge = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".into()]).unwrap();
    merge
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns);
    let (dataset, _) = merge
        .try_build()
        .unwrap()
        .execute_reader(RecordBatchIterator::new([Ok(patch)], schema))
        .await
        .unwrap();
    let mut dataset = Arc::unwrap_or_clone(dataset);
    let fragments = dataset.get_fragments();
    assert_eq!(fragments.len(), 1, "the update must stay in place");
    assert_eq!(fragments[0].id() as u64, rewritten);

    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    dataset
        .commit_existing_index_segments("age_staged", "age", vec![merged])
        .await
        .unwrap();
    assert_eq!(ids_matching(&dataset, "age = 999").await.len(), 1);
    assert_eq!(ids_matching(&dataset, "age = 0").await, Vec::<i32>::new());
    let covered = dataset
        .load_indices()
        .await
        .unwrap()
        .iter()
        .filter(|index| index.name == "age_staged")
        .map(|index| index.fragment_bitmap.clone().unwrap())
        .fold(RoaringBitmap::new(), |covered, bitmap| covered | bitmap);
    assert!(!covered.contains(rewritten as u32));
}

/// An overlay on the compaction's output is refreshed from the current values (BTree).
#[tokio::test]
async fn test_btree_merge_refreshes_a_fragment_overlaid_since_compaction() {
    let (dataset, staged, rewritten) = btree_staged_over_a_compaction().await;

    let mut dataset = commit_overlay(
        dataset,
        "age_overlay",
        rewritten,
        &[1],
        OverlayCoverage::dense(RoaringBitmap::from_iter([0u32])),
        vec![i32_array([Some(999)])],
    )
    .await;

    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    assert_eq!(
        merged.fragment_bitmap,
        Some([rewritten as u32].into_iter().collect())
    );
    dataset
        .commit_existing_index_segments("age_staged", "age", vec![merged])
        .await
        .unwrap();
    assert_eq!(ids_matching(&dataset, "age = 999").await, vec![0]);
    assert!(ids_matching(&dataset, "age = 0").await.is_empty());
}

/// A data replacement on a source before the compaction drops coverage.
#[cfg(feature = "geo")]
#[tokio::test]
async fn test_rtree_merge_drops_a_fragment_replaced_before_the_compaction() {
    let dir = TempStrDir::default();
    let (schema, batches) = geo::batches(RTREE_ROWS_PER_FRAGMENT, 3);
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let mut dataset = Dataset::write(
        reader,
        dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: RTREE_ROWS_PER_FRAGMENT as usize,
            enable_stable_row_ids: false,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    // On `id`, so the compaction has an index to defer.
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("committed_id_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::RTree);
    let source = fragment_ids(&dataset);
    let staged = geo::stage_rtree_segments(&mut dataset, &params, source.clone()).await;
    let replaced = source[0];

    let mut dataset = replace_column(
        dataset,
        replaced as u64,
        "geometry",
        geo::line_strings(9_999, RTREE_ROWS_PER_FRAGMENT),
    )
    .await;

    let before = dataset
        .merge_existing_index_segments(staged.clone())
        .await
        .unwrap();
    assert!(
        !before.fragment_bitmap.as_ref().unwrap().contains(replaced),
        "a merge before the compaction must already refuse the replaced source"
    );

    rtree_compact(&mut dataset, 3).await;
    let rewritten = fragment_ids(&dataset)[0];
    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    assert!(
        !merged.fragment_bitmap.as_ref().unwrap().contains(rewritten),
        "the merged index claimed a fragment the compaction wrote replacement \
         geometry into"
    );
}

/// If the manifest the compaction committed is cleaned up, coverage is dropped.
#[tokio::test]
async fn test_btree_merge_drops_a_fragment_whose_creation_manifest_was_cleaned_up() {
    let (dataset, staged, rewritten) = btree_staged_over_a_compaction().await;
    let compaction = dataset.manifest.version;
    let kept = dataset
        .merge_existing_index_segments(staged.clone())
        .await
        .unwrap();
    assert_eq!(
        kept.fragment_bitmap.as_ref().unwrap(),
        &RoaringBitmap::from_iter([rewritten as u32]),
        "with its history intact the merge follows the rows through the compaction"
    );

    let compaction_manifest = dataset
        .checkout_version(compaction)
        .await
        .unwrap()
        .table_state
        .manifest_location
        .path
        .clone();
    dataset
        .table_state
        .storage
        .delete(&compaction_manifest)
        .await
        .unwrap();
    let retained = dataset
        .versions()
        .await
        .unwrap()
        .iter()
        .map(|version| version.version)
        .collect::<Vec<_>>();
    assert!(!retained.contains(&compaction));
    assert!(
        (1..compaction).all(|version| retained.contains(&version)),
        "only the compaction's own manifest is gone"
    );

    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    assert!(
        merged.fragment_bitmap.as_ref().unwrap().is_empty(),
        "the merged index claimed a fragment it can no longer prove anything about: \
         the manifest the compaction wrote has been cleaned up"
    );
}

/// Two groups compacted separately, the second overlaid first: the first
/// compaction does not vouch for the second's inputs, and the second's
/// staleness does not cost the first its coverage.
#[cfg(feature = "geo")]
#[tokio::test]
async fn test_rtree_merge_drops_a_group_overlaid_while_another_was_compacted() {
    let dir = TempStrDir::default();
    let (mut dataset, params) =
        geo::dataset_with_committed_rtree_index(dir.as_str(), RTREE_ROWS_PER_FRAGMENT, 4).await;
    let sources = fragment_ids(&dataset);
    let geometry = dataset.schema().field("geometry").unwrap().id;
    let staged = geo::stage_rtree_segments(&mut dataset, &params, sources.clone()).await;

    // Overlay the second group before either compaction.
    let held_back = [sources[2], sources[3]];
    let mut dataset = rtree_overlay_geometry(dataset, geometry, held_back[0] as u64).await;

    let pair = CompactionOptions {
        target_rows_per_fragment: (RTREE_ROWS_PER_FRAGMENT * 2) as usize,
        defer_index_remap: true,
        ..Default::default()
    };
    compact_files(
        &mut dataset,
        CompactionOptions {
            excluded_fragment_ids: held_back.to_vec(),
            ..pair.clone()
        },
        None,
    )
    .await
    .unwrap();
    let clean = fragment_ids(&dataset)
        .into_iter()
        .find(|id| !held_back.contains(id))
        .unwrap();
    compact_files(&mut dataset, pair, None).await.unwrap();

    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    let coverage = merged
        .fragment_bitmap
        .as_ref()
        .expect("a merged segment records what it covers");
    assert_eq!(
        coverage.iter().collect::<Vec<_>>(),
        vec![clean],
        "only the clean group's output may be covered: the overlaid group changed, \
         and another group's compaction does not vouch for it"
    );
}

/// Version-history reads by a merge over `fragments` fragments compacted in pairs.
#[cfg(feature = "geo")]
async fn rtree_merge_history_reads(dir: &TempStrDir, fragments: i32) -> usize {
    let (mut dataset, params) =
        geo::dataset_with_committed_rtree_index(dir.as_str(), RTREE_ROWS_PER_FRAGMENT, fragments)
            .await;
    let sources = fragment_ids(&dataset);
    let staged = geo::stage_rtree_segments(&mut dataset, &params, sources).await;
    rtree_compact(&mut dataset, 2).await;
    let groups = fragments / 2;
    assert_eq!(dataset.get_fragments().len(), groups as usize);

    let _ = dataset.table_state.storage.as_ref().io_stats_incremental();
    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    assert_eq!(
        merged.fragment_bitmap.as_ref().unwrap().len() as i32,
        groups,
        "every group is covered whole, so coverage follows the rows"
    );
    dataset
        .table_state
        .storage
        .as_ref()
        .io_stats_incremental()
        .requests
        .iter()
        .filter(|request| request.path.to_string().contains("_versions"))
        .count()
}

/// History reads do not grow with the number of groups one compaction rewrites.
#[cfg(feature = "geo")]
#[tokio::test]
async fn test_rtree_merge_dates_every_group_of_a_compaction_together() {
    let two = TempStrDir::default();
    let four = TempStrDir::default();
    let two_groups = rtree_merge_history_reads(&two, 4).await;
    let four_groups = rtree_merge_history_reads(&four, 8).await;
    assert_eq!(
        four_groups, two_groups,
        "doubling the groups took the merge from {two_groups} reads of version \
         history to {four_groups}: it reads history per group rather than once per \
         compaction"
    );
}

/// Unrelated commits after a retired intermediate output do not cost coverage.
#[cfg(feature = "geo")]
#[tokio::test]
async fn test_rtree_merge_keeps_coverage_when_later_commits_follow_a_retired_output() {
    let dir = TempStrDir::default();
    let (mut dataset, params) =
        geo::dataset_with_committed_rtree_index(dir.as_str(), RTREE_ROWS_PER_FRAGMENT, 4).await;
    let sources = fragment_ids(&dataset);
    let staged = geo::stage_rtree_segments(&mut dataset, &params, sources).await;

    // The second compaction retires the first one's outputs.
    rtree_compact(&mut dataset, 2).await;
    rtree_compact(&mut dataset, 4).await;
    assert_eq!(dataset.get_fragments().len(), 1);

    // Commits that touch no fragment at all.
    for setting in 0..10 {
        dataset
            .update_config([("unrelated".to_string(), setting.to_string())])
            .await
            .unwrap();
    }

    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    assert_eq!(
        merged.fragment_bitmap.as_ref().unwrap().len(),
        1,
        "coverage was given up over commits that changed no geometry"
    );
}

/// A group retired without a reuse mapping does not cost a mapped group its
/// coverage.
#[cfg(feature = "geo")]
#[tokio::test]
async fn test_rtree_merge_keeps_a_mapped_group_when_another_was_retired_unmapped() {
    let dir = TempStrDir::default();
    let (mut dataset, params) =
        geo::dataset_with_committed_rtree_index(dir.as_str(), RTREE_ROWS_PER_FRAGMENT, 4).await;
    let sources = fragment_ids(&dataset);
    let staged = geo::stage_rtree_segments(&mut dataset, &params, sources.clone()).await;

    let pair = |excluded: Vec<u32>, defer: bool| CompactionOptions {
        target_rows_per_fragment: (RTREE_ROWS_PER_FRAGMENT * 2) as usize,
        defer_index_remap: defer,
        excluded_fragment_ids: excluded,
        ..Default::default()
    };
    // One pair remapped inline, so it leaves no mapping.
    compact_files(&mut dataset, pair(sources[2..].to_vec(), false), None)
        .await
        .unwrap();
    // The other pair deferred.
    compact_files(&mut dataset, pair(sources[..2].to_vec(), true), None)
        .await
        .unwrap();

    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    assert_eq!(
        merged.fragment_bitmap.as_ref().unwrap().len(),
        1,
        "the deferred pair's coverage was given up because an unrelated pair was \
         retired without a reuse mapping"
    );
}

const ROWS: i32 = 6;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Op {
    Append,
    Delete,
    UpdateInPlace,
    Overlay,
    Compact,
    CompactFoldingOverlays,
    AddColumn,
    Config,
}

struct Workload {
    rng: Mutex<u64>,
    next_id: Mutex<i32>,
    values: Mutex<i32>,
}

impl Workload {
    fn next(&self, bound: u64) -> u64 {
        let mut rng = self.rng.lock().unwrap();
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        *rng % bound
    }

    /// `len` operations, with compactions only if `compact`.
    fn draw(&self, len: usize, compact: bool) -> Vec<Op> {
        use Op::*;
        let all = [
            Append,
            Delete,
            UpdateInPlace,
            Overlay,
            Compact,
            Compact,
            CompactFoldingOverlays,
            AddColumn,
            Config,
        ];
        let kinds = all
            .into_iter()
            .filter(|op| compact || !matches!(op, Compact | CompactFoldingOverlays))
            .collect::<Vec<_>>();
        (0..len)
            .map(|_| kinds[self.next(kinds.len() as u64) as usize])
            .collect()
    }

    fn new_value(&self) -> i32 {
        let mut values = self.values.lock().unwrap();
        *values += 1;
        1_000_000 + *values
    }

    async fn run(&self, mut dataset: Dataset, ops: &[Op]) -> Dataset {
        for op in ops {
            dataset.checkout_latest().await.unwrap();
            match op {
                Op::Append => {
                    let first = {
                        let mut next_id = self.next_id.lock().unwrap();
                        *next_id += ROWS;
                        *next_id - ROWS
                    };
                    let ids = (first..first + ROWS).collect::<Vec<_>>();
                    let schema = Arc::new(ArrowSchema::from(dataset.schema()));
                    let columns = schema
                        .fields()
                        .iter()
                        .map(|field| match field.name().as_str() {
                            "id" => Arc::new(Int32Array::from(ids.clone())) as ArrayRef,
                            "val" => {
                                Arc::new(Int32Array::from_iter_values(ids.iter().map(|id| id * 10)))
                            }
                            "spare" => Arc::new(Int32Array::from(vec![42; ROWS as usize])),
                            _ => arrow_array::new_null_array(field.data_type(), ROWS as usize),
                        })
                        .collect();
                    let batch = RecordBatch::try_new(schema, columns).unwrap();
                    let reader = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
                    dataset.append(reader, None).await.unwrap();
                }
                Op::Delete => {
                    let filter = format!("id % 11 = {}", self.next(11));
                    dataset.delete(&filter).await.unwrap();
                }
                Op::UpdateInPlace => {
                    let id = self.next(*self.next_id.lock().unwrap() as u64) as i32;
                    let patch = RecordBatch::try_new(
                        Arc::new(ArrowSchema::new(vec![
                            ArrowField::new("id", DataType::Int32, true),
                            ArrowField::new("val", DataType::Int32, true),
                        ])),
                        vec![
                            Arc::new(Int32Array::from(vec![id])),
                            Arc::new(Int32Array::from(vec![self.new_value()])),
                        ],
                    )
                    .unwrap();
                    let schema = patch.schema();
                    let mut merge =
                        MergeInsertBuilder::try_new(Arc::new(dataset.clone()), vec!["id".into()])
                            .unwrap();
                    merge
                        .when_matched(WhenMatched::UpdateAll)
                        .when_not_matched(WhenNotMatched::DoNothing)
                        .write_mode(MergeInsertWriteMode::RewriteColumns);
                    merge
                        .try_build()
                        .unwrap()
                        .execute_reader(RecordBatchIterator::new([Ok(patch)], schema))
                        .await
                        .unwrap();
                }
                Op::Overlay => {
                    let fragments = dataset.get_fragments();
                    let fragment = fragments[self.next(fragments.len() as u64) as usize].id();
                    let val = dataset.schema().field("val").unwrap().id;
                    let value = self.new_value();
                    dataset = commit_overlay(
                        dataset,
                        &format!("overlay_{value}"),
                        fragment as u64,
                        &[val],
                        OverlayCoverage::dense(RoaringBitmap::from_iter([0u32])),
                        vec![Arc::new(Int32Array::from(vec![Some(value)]))],
                    )
                    .await;
                }
                Op::Compact | Op::CompactFoldingOverlays => {
                    let options = CompactionOptions {
                        target_rows_per_fragment: (ROWS * (2 + self.next(3) as i32)) as usize,
                        defer_index_remap: true,
                        max_overlays_per_fragment: (*op == Op::CompactFoldingOverlays).then_some(0),
                        ..Default::default()
                    };
                    compact_files(&mut dataset, options, None).await.unwrap();
                }
                Op::AddColumn => {
                    let name = format!("extra_{}", dataset.manifest.version);
                    dataset
                        .add_columns(
                            crate::dataset::NewColumnTransform::SqlExpressions(vec![(
                                name,
                                "CAST(NULL AS INT)".into(),
                            )]),
                            None,
                            None,
                        )
                        .await
                        .unwrap();
                }
                Op::Config => {
                    dataset.update_config([("touched", "true")]).await.unwrap();
                }
            }
        }
        dataset.checkout_latest().await.unwrap();
        dataset
    }
}

/// `fragments` fragments of `id`, `val = id * 10` and `spare`, on disk, with a
/// committed index on `id` so a deferred compaction records its groups.
async fn val_table(uri: &str, fragments: i32) -> Dataset {
    let rows = fragments * ROWS;
    let batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, true),
            ArrowField::new("val", DataType::Int32, true),
            ArrowField::new("spare", DataType::Int32, true),
        ])),
        vec![
            Arc::new(Int32Array::from_iter_values(0..rows)),
            Arc::new(Int32Array::from_iter_values((0..rows).map(|id| id * 10))),
            Arc::new(Int32Array::from(vec![42; rows as usize])),
        ],
    )
    .unwrap();
    let reader = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
    let params = WriteParams {
        max_rows_per_file: ROWS as usize,
        ..Default::default()
    };
    let mut dataset = Dataset::write(reader, uri, Some(params)).await.unwrap();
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
    dataset
}

async fn rewrite_column(dataset: Dataset, id: i32, column: &str) -> Dataset {
    let patch = arrow_array::record_batch!(("id", Int32, [id]), (column, Int32, [999])).unwrap();
    let schema = patch.schema();
    let mut merge = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".into()]).unwrap();
    merge
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns);
    let (updated, _) = merge
        .try_build()
        .unwrap()
        .execute_reader(RecordBatchIterator::new([Ok(patch)], schema))
        .await
        .unwrap();
    Arc::unwrap_or_clone(updated)
}

/// One uncommitted `val_idx` segment per fragment in `fragments`.
async fn stage_val(dataset: &Dataset, fragments: Vec<u32>) -> Vec<IndexMetadata> {
    crate::utils::test::stage_index_segments(
        &mut dataset.clone(),
        "val",
        IndexType::BTree,
        &ScalarIndexParams::default(),
        "val_idx",
        fragments,
    )
    .await
}

/// How many rows hold each `val` among those `filter` selects, through
/// `val_idx`, or among all rows by a scan.
async fn val_counts(dataset: &Dataset, filter: Option<&str>) -> HashMap<i32, usize> {
    let mut scan = dataset.scan();
    scan.project(&["val"]).unwrap();
    match filter {
        Some(filter) => scan.filter(filter).unwrap(),
        None => scan.use_scalar_index(false),
    };
    let batch = scan.try_into_batch().await.unwrap();
    let mut counts = HashMap::new();
    for val in batch["val"].as_primitive::<Int32Type>().values() {
        *counts.entry(*val).or_default() += 1;
    }
    counts
}

/// Checks that looking up `values` together and a few of them alone, and a
/// few ranges, through `val_idx` finds what a scan finds.
async fn assert_val_lookups_match_scan(
    dataset: &Dataset,
    values: impl IntoIterator<Item = i32>,
    trace: &str,
) {
    let scanned = val_counts(dataset, None).await;
    let values = values.into_iter().collect::<Vec<_>>();
    let list = values
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let found = val_counts(dataset, Some(&format!("val IN ({list})"))).await;
    let want = values
        .iter()
        .filter_map(|value| Some((*value, *scanned.get(value)?)))
        .collect::<HashMap<_, _>>();
    assert_eq!(found, want, "{trace}: val IN {values:?}");
    for value in [values.first(), values.get(values.len() / 2), values.last()]
        .into_iter()
        .flatten()
    {
        let found = dataset
            .count_rows(Some(format!("val = {value}")))
            .await
            .unwrap();
        let want = scanned.get(value).copied().unwrap_or(0);
        assert_eq!(found, want, "{trace}: val = {value}");
    }
    for bound in [0, 100, 500, 1_000, 1_000_000, 2_000_000] {
        let found = dataset
            .count_rows(Some(format!("val < {bound}")))
            .await
            .unwrap();
        let want = scanned
            .iter()
            .filter(|(value, _)| **value < bound)
            .map(|(_, count)| count)
            .sum::<usize>();
        assert_eq!(found, want, "{trace}: val < {bound}");
    }
}

async fn val_idx_coverage(dataset: &Dataset) -> RoaringBitmap {
    let index = dataset
        .load_index_by_name("val_idx")
        .await
        .unwrap()
        .unwrap();
    index.fragment_bitmap.unwrap()
}

/// Prefer a valid direct source; after a restore, the original sources may still cover the destination.
#[rstest]
#[case::partial_unchanged(false, false, false)]
#[case::partial_updated(false, true, false)]
#[case::partial_restored(false, true, true)]
#[case::full_unchanged(true, false, false)]
#[case::full_updated(true, true, false)]
#[case::full_restored(true, true, true)]
#[tokio::test]
async fn test_merge_validates_the_source_serving_each_output(
    #[case] full_input_coverage: bool,
    #[case] update: bool,
    #[case] restore: bool,
) {
    let mut dataset = val_table("memory://", 3).await;
    let sources = if full_input_coverage {
        vec![0, 1, 2]
    } else {
        vec![0, 2]
    };
    let mut staged = stage_val(&dataset, sources).await;
    let outputs = compact_into_two(&mut dataset, &[0, 1]).await;
    let directly_covered = outputs[1] as u32;
    let before_update = dataset.manifest.version;

    if update {
        dataset = rewrite_column(dataset, ROWS, "val").await;
    } else {
        // Date the direct segment later without changing its indexed data.
        dataset.update_config([("touched", "true")]).await.unwrap();
    }
    assert_eq!(
        fragment_ids(&dataset),
        vec![2, outputs[0] as u32, directly_covered]
    );
    staged.extend(stage_val(&dataset, vec![directly_covered]).await);

    if restore {
        dataset = dataset.checkout_version(before_update).await.unwrap();
        dataset.restore().await.unwrap();
    }

    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    let mut covered = RoaringBitmap::from_iter([2]);
    if full_input_coverage {
        covered.insert(outputs[0] as u32);
    }
    if !restore || full_input_coverage {
        covered.insert(directly_covered);
    }
    dataset
        .commit_existing_index_segments("val_idx", "val", vec![merged])
        .await
        .unwrap();
    assert_uses_val_idx(&dataset, "val >= 120").await;
    assert_val_lookups_match_scan(&dataset, [60, 120, 999], "").await;
    assert_eq!(val_idx_coverage(&dataset).await, covered);
}

/// A direct replacement remains authoritative when another compaction combines it
/// with a fragment from a different segment.
#[tokio::test]
async fn test_merge_keeps_the_direct_source_through_a_later_shared_destination() {
    let mut dataset = val_table("memory://", 3).await;
    let mut sources = stage_val(&dataset, vec![0, 1, 2]).await;
    let val = dataset.schema().field("val").unwrap().id;
    dataset = commit_overlay(
        dataset,
        "new_value",
        0,
        &[val],
        OverlayCoverage::dense([0].into_iter().collect()),
        vec![i32_array([Some(999)])],
    )
    .await;
    let first = compact_deferred(&mut dataset, &[0, 1]).await;
    sources.extend(stage_val(&dataset, vec![first]).await);
    let last = compact_deferred(&mut dataset, &[first, 2]).await;
    let merged = dataset
        .merge_existing_index_segments(sources)
        .await
        .unwrap();
    assert_eq!(merged.fragment_bitmap, Some([last].into_iter().collect()));
    dataset
        .commit_existing_index_segments("val_idx", "val", vec![merged])
        .await
        .unwrap();
    assert_uses_val_idx(&dataset, "val = 999").await;
    assert_val_lookups_match_scan(&dataset, [0, 120, 999], "two compactions").await;
}

/// Refreshing a live fragment beside a compaction preserves coverage of both groups.
#[rstest]
#[case::retained(false, false)]
#[case::cleaned(true, false)]
#[case::mixed_segment(true, true)]
#[tokio::test]
async fn test_btree_merge_refreshes_an_overlaid_fragment_beside_a_compaction(
    #[case] clean_build: bool,
    #[case] single_segment: bool,
) {
    let dir = TempStrDir::default();
    let mut dataset = val_table(dir.as_str(), 3).await;
    let built = dataset.version_id();
    let staged = if single_segment {
        vec![
            dataset
                .create_index_builder(&["val"], IndexType::BTree, &ScalarIndexParams::default())
                .name("val_idx".into())
                .fragments(vec![0, 1, 2])
                .execute_uncommitted()
                .await
                .unwrap(),
        ]
    } else {
        stage_val(&dataset, vec![0, 1, 2]).await
    };
    let val = dataset.schema().field("val").unwrap().id;
    let mut dataset = commit_overlay(
        dataset,
        "overlay",
        2,
        &[val],
        OverlayCoverage::dense(RoaringBitmap::from_iter([0u32])),
        vec![i32_array([Some(999)])],
    )
    .await;
    let options = CompactionOptions {
        target_rows_per_fragment: (2 * ROWS) as usize,
        defer_index_remap: true,
        excluded_fragment_ids: vec![2],
        ..Default::default()
    };
    compact_files(&mut dataset, options, None).await.unwrap();
    if clean_build {
        clean_up(&dataset, vec![built]).await;
        dataset = Dataset::open(dir.as_str()).await.unwrap();
    }
    let compacted = fragment_ids(&dataset)
        .into_iter()
        .find(|id| *id != 2)
        .unwrap();

    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    dataset
        .commit_existing_index_segments("val_idx", "val", vec![merged])
        .await
        .unwrap();

    let probes = (0..18).map(|id| id * 10).chain([999]);
    assert_val_lookups_match_scan(&dataset, probes, "").await;
    assert_eq!(
        val_idx_coverage(&dataset).await,
        RoaringBitmap::from_iter([2, compacted])
    );
}

/// Stages `val` segments in two batches at different versions while a seeded
/// workload runs, merges them, runs more of it before the commit, and checks
/// every lookup against a scan. Returns how many fragments the merged index
/// covers.
async fn merge_under_workload(seed: u64) -> u64 {
    let dir = TempStrDir::default();
    let rows = 12 * ROWS;
    let dataset = val_table(dir.as_str(), 12).await;
    let workload = Workload {
        rng: Mutex::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1),
        next_id: Mutex::new(rows),
        values: Mutex::new(0),
    };

    let mut staged = stage_val(&dataset, (0..6).collect()).await;
    // No compaction yet, so the second batch is staged at a later version.
    let before = workload.draw(3, false);
    let dataset = Box::pin(workload.run(dataset, &before)).await;
    let later = fragment_ids(&dataset)
        .into_iter()
        .filter(|id| (6..12).contains(id))
        .collect::<Vec<_>>();
    staged.extend(stage_val(&dataset, later).await);
    let between = workload.draw(3, true);
    let dataset = Box::pin(workload.run(dataset, &between)).await;
    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    let racing = workload.draw(workload.next(3) as usize, true);
    let mut dataset = Box::pin(workload.run(dataset, &racing)).await;
    dataset
        .commit_existing_index_segments("val_idx", "val", vec![merged])
        .await
        .unwrap();
    dataset.checkout_latest().await.unwrap();

    let trace = format!("seed {seed} {before:?} {between:?} {racing:?}");
    let coverage = val_idx_coverage(&dataset).await;
    let live = fragment_ids(&dataset)
        .into_iter()
        .collect::<RoaringBitmap>();
    assert!(
        coverage.is_subset(&live),
        "{trace}: {coverage:?} is not a subset of {live:?}"
    );
    let next_id = *workload.next_id.lock().unwrap();
    let values = *workload.values.lock().unwrap();
    let probes = (0..next_id)
        .map(|id| id * 10)
        .chain((1..=values).map(|n| 1_000_000 + n));
    assert_val_lookups_match_scan(&dataset, probes, &trace).await;
    coverage.len()
}

/// Segments staged in two batches, merged and committed while other writes,
/// overlays and deferred compactions run before, between and after: every
/// lookup through the merged index matches a scan, and fragments the changes
/// did not reach keep their coverage.
#[tokio::test]
async fn test_merged_index_matches_a_scan_under_a_workload() {
    let mut covered = 0;
    for seed in 0..4 {
        covered += Box::pin(merge_under_workload(seed)).await;
    }
    assert!(covered >= 3, "only {covered} fragments stayed covered");
}

/// The fragment that holds the row with `id`.
async fn fragment_of(dataset: &Dataset, id: i32) -> u32 {
    let mut scan = dataset.scan();
    scan.filter(&format!("id = {id}"))
        .unwrap()
        .with_row_address()
        .project(&["id"])
        .unwrap();
    let batch = scan.try_into_batch().await.unwrap();
    (batch[lance_core::ROW_ADDR]
        .as_primitive::<arrow_array::types::UInt64Type>()
        .value(0)
        >> 32) as u32
}

async fn clean_up(dataset: &Dataset, versions: Vec<u64>) {
    let policy = crate::dataset::cleanup::CleanupPolicyBuilder::default()
        .versions(versions)
        .unwrap()
        .build();
    dataset.cleanup_with_policy(policy).await.unwrap();
}

async fn remove_build_record(dataset: &Dataset, segment: &IndexMetadata) {
    let directory = dataset.indices_dir().join(segment.uuid.to_string());
    dataset
        .table_state
        .storage
        .delete(&directory.join(crate::index::provenance::STAGED_COVERAGE_FILE))
        .await
        .unwrap();
}

#[rstest]
#[tokio::test]
async fn test_merge_after_cleanup_requires_proof_for_unregistered_input(
    #[values(false, true)] keep_record: bool,
) {
    let dir = TempStrDir::default();
    let mut dataset = val_table(dir.as_str(), 2).await;
    let build_version = dataset.manifest.version;
    let mut staged = stage_val(&dataset, vec![0, 1]).await;
    let uncommitted = staged.pop().unwrap();
    if !keep_record {
        remove_build_record(&dataset, &uncommitted).await;
    }
    dataset
        .commit_existing_index_segments("val_idx", "val", staged)
        .await
        .unwrap();
    clean_up(&dataset, vec![build_version]).await;

    let mut sources = dataset.load_indices_by_name("val_idx").await.unwrap();
    sources.push(uncommitted);
    let merged = dataset
        .merge_existing_index_segments(sources)
        .await
        .unwrap();
    let mut expected = RoaringBitmap::from_iter([0]);
    if keep_record {
        expected.insert(1);
    }
    assert_eq!(merged.fragment_bitmap, Some(expected));
    dataset
        .commit_existing_index_segments("val_idx", "val", vec![merged])
        .await
        .unwrap();
    assert_uses_val_idx(&dataset, "val = 0").await;
    assert_val_lookups_match_scan(&dataset, [0, ROWS * 10], "").await;
}

#[derive(Debug, PartialEq)]
enum Change {
    Config,
    Delete,
    Restore,
    Rewrite,
    RewriteOther,
}

/// The build manifest has gone away. The index must still find every live row,
/// including rows in a fragment whose old postings cannot be trusted.
#[rstest]
#[tokio::test]
async fn test_staged_coverage_after_build_cleanup(
    #[values(
        Change::Config,
        Change::Delete,
        Change::Restore,
        Change::Rewrite,
        Change::RewriteOther
    )]
    change: Change,
    #[values(false, true)] merge: bool,
) {
    let dir = TempStrDir::default();
    let mut dataset = val_table(dir.as_str(), 3).await;
    let original = dataset.version_id();
    if change == Change::Restore {
        dataset.delete("id = 1").await.unwrap();
    }
    let built = dataset.version_id();
    let mut segments = Vec::new();
    for fragments in [vec![0, 1], vec![2]] {
        segments.push(
            dataset
                .create_index_builder(&["val"], IndexType::BTree, &ScalarIndexParams::default())
                .name("val_idx".into())
                .fragments(fragments)
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    match change {
        Change::Restore => {
            dataset = dataset.checkout_version(original).await.unwrap();
            dataset.restore().await.unwrap();
        }
        Change::Delete => {
            dataset.delete("id = 1").await.unwrap();
        }
        Change::Rewrite => dataset = rewrite_column(dataset, 1, "val").await,
        Change::RewriteOther => dataset = rewrite_column(dataset, 1, "spare").await,
        Change::Config => {
            dataset.update_config([("next", "batch")]).await.unwrap();
        }
    }
    clean_up(&dataset, vec![built]).await;
    let mut dataset = Dataset::open(dir.as_str()).await.unwrap();
    assert!(matches!(
        dataset.checkout_version(built).await,
        Err(crate::Error::DatasetNotFound { .. }
            | crate::Error::NotFound { .. }
            | crate::Error::VersionNotFound { .. })
    ));
    if merge {
        if change == Change::Config {
            segments[0].files = None;
            segments[1].files = Some(Vec::new());
        }
        segments = vec![
            dataset
                .merge_existing_index_segments(segments)
                .await
                .unwrap(),
        ];
    }
    dataset
        .commit_existing_index_segments("val_idx", "val", segments)
        .await
        .unwrap();
    let indices = dataset.load_indices_by_name("val_idx").await.unwrap();
    let covered = indices.iter().fold(RoaringBitmap::new(), |mut all, index| {
        all |= index.fragment_bitmap.as_ref().unwrap();
        all
    });
    let expected = match change {
        Change::Restore | Change::Rewrite => vec![1, 2],
        Change::Config | Change::Delete | Change::RewriteOther => vec![0, 1, 2],
    };
    assert_eq!(covered, RoaringBitmap::from_iter(expected));
    assert_uses_val_idx(&dataset, "val = 70").await;
    assert_val_lookups_match_scan(&dataset, [0, 10, 70, 120, 999], "").await;
}

/// Neither a sibling fragment nor a later append contributed postings to this build.
#[rstest]
#[tokio::test]
async fn test_merge_after_build_cleanup_rejects_inflated_coverage(
    #[values(false, true)] clean_before_merge: bool,
) {
    let dir = TempStrDir::default();
    let mut dataset = val_table(dir.as_str(), 3).await;
    let built = dataset.version_id();
    let mut staged = stage_val(&dataset, vec![0, 1]).await;
    dataset.update_config([("next", "batch")]).await.unwrap();
    let batch = arrow_array::record_batch!(
        ("id", Int32, [18]),
        ("val", Int32, [180]),
        ("spare", Int32, [42])
    )
    .unwrap();
    let schema = batch.schema();
    dataset
        .append(RecordBatchIterator::new([Ok(batch)], schema), None)
        .await
        .unwrap();
    if clean_before_merge {
        clean_up(&dataset, vec![built]).await;
        dataset = Dataset::open(dir.as_str()).await.unwrap();
    }
    staged[0].fragment_bitmap.as_mut().unwrap().extend([2, 3]);
    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    if !clean_before_merge {
        clean_up(&dataset, vec![built]).await;
        dataset = Dataset::open(dir.as_str()).await.unwrap();
    }
    let coverage = merged.fragment_bitmap.clone();
    dataset
        .commit_existing_index_segments("val_idx", "val", vec![merged])
        .await
        .unwrap();
    assert_val_lookups_match_scan(&dataset, [0, 70, 120, 180], "").await;
    assert_eq!(coverage, Some(RoaringBitmap::from_iter([0, 1])));
}

/// The file for fragment 0 cannot supply fragment 2, even when the
/// coordinator did not send a file list or a remap bypasses normalization.
#[rstest]
#[case::same_snapshot(false, false)]
#[case::deferred_compaction(true, false)]
#[case::older_watermark(true, true)]
#[tokio::test]
async fn test_merge_rejects_an_unindexed_sibling(#[case] compact: bool, #[case] backdate: bool) {
    let dir = TempStrDir::default();
    let mut dataset = val_table(dir.as_str(), 3).await;
    let original = dataset.version_id();
    if backdate {
        dataset.update_config([("next", "batch")]).await.unwrap();
    }
    let mut staged = stage_val(&dataset, vec![0, 1]).await;
    if backdate {
        staged[0].dataset_version = original;
    }
    staged[0].fragment_bitmap.as_mut().unwrap().insert(2);
    let expected = if compact {
        RoaringBitmap::from_iter([compact_deferred(&mut dataset, &[0, 1]).await])
    } else {
        staged[0].files = Some(Vec::new());
        RoaringBitmap::from_iter([0, 1])
    };
    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    let coverage = merged.fragment_bitmap.clone();
    dataset
        .commit_existing_index_segments("val_idx", "val", vec![merged])
        .await
        .unwrap();
    assert_val_lookups_match_scan(&dataset, [0, 60, 120], "").await;
    assert_eq!(coverage, Some(expected));
}

/// A merge includes overlays through its own snapshot. The caller must
/// not advance its watermark past a subsequent update.
#[rstest]
#[case::at_overlay(false)]
#[case::merge_again(true)]
#[tokio::test]
async fn test_merge_after_build_cleanup_rejects_advanced_watermark(#[case] merge_again: bool) {
    let dir = TempStrDir::default();
    let mut dataset = val_table(dir.as_str(), 2).await;
    commit_val_idx(&mut dataset, IndexType::BTree).await;
    let registered = dataset.load_indices_by_name("val_idx").await.unwrap();
    let mut merged = dataset
        .merge_existing_index_segments(registered)
        .await
        .unwrap();
    assert_eq!(merged.dataset_version, dataset.version_id());
    let field = dataset.schema().field("val").unwrap().id;
    let mut dataset = commit_overlay(
        dataset,
        "overlay",
        1,
        &[field],
        OverlayCoverage::dense(RoaringBitmap::from_iter([0u32])),
        vec![i32_array([Some(999)])],
    )
    .await;
    let overlay = dataset.version_id();
    let claimed = if merge_again {
        dataset.update_config([("next", "merge")]).await.unwrap();
        dataset.version_id()
    } else {
        overlay
    };
    merged.dataset_version = claimed;
    dataset.drop_index("val_idx").await.unwrap();
    clean_up(&dataset, vec![claimed]).await;
    let mut dataset = Dataset::open(dir.as_str()).await.unwrap();
    if merge_again {
        merged = dataset
            .merge_existing_index_segments(vec![merged])
            .await
            .unwrap();
    }
    dataset
        .commit_existing_index_segments("val_idx", "val", vec![merged])
        .await
        .unwrap();
    assert_val_lookups_match_scan(&dataset, [0, 60, 999], "").await;
    let indices = dataset.load_indices_by_name("val_idx").await.unwrap();
    assert!(
        indices
            .iter()
            .all(|idx| !idx.fragment_bitmap.as_ref().unwrap().contains(1))
    );
}

/// An unrelated earlier compaction can predate publication of the source.
#[tokio::test]
async fn test_registered_merge_after_build_cleanup_skips_unrelated_rewrite() {
    let dir = TempStrDir::default();
    let mut dataset = val_table(dir.as_str(), 4).await;
    let built = dataset.version_id();
    let staged = dataset
        .create_index_builder(&["val"], IndexType::BTree, &ScalarIndexParams::default())
        .name("val_idx".into())
        .fragments(vec![2, 3])
        .execute_uncommitted()
        .await
        .unwrap();
    dataset.update_config([("next", "batch")]).await.unwrap();
    let unrelated = compact_deferred(&mut dataset, &[0, 1]).await;
    dataset
        .commit_existing_index_segments("val_idx", "val", vec![staged])
        .await
        .unwrap();
    let destination = compact_deferred(&mut dataset, &[2, 3]).await;
    assert!(destination > unrelated);
    clean_up(&dataset, vec![built]).await;
    let dataset = Dataset::open(dir.as_str()).await.unwrap();
    let registered = dataset.load_indices_by_name("val_idx").await.unwrap();
    let merged = dataset
        .merge_existing_index_segments(registered)
        .await
        .unwrap();
    assert_eq!(
        merged.fragment_bitmap,
        Some(RoaringBitmap::from_iter([destination]))
    );
}

/// A retained pre-rewrite manifest can still confirm the inputs of the first
/// group. Without the build record only the second group can be verified.
#[rstest]
#[tokio::test]
async fn test_btree_merge_after_build_cleanup(#[values(false, true)] keep_record: bool) {
    let dir = TempStrDir::default();
    let mut dataset = val_table(dir.as_str(), 4).await;
    let lost = dataset.manifest.version;
    let mut staged = stage_val(&dataset, vec![0, 1]).await;
    if !keep_record {
        remove_build_record(&dataset, &staged[0]).await;
    }
    dataset.update_config([("next", "batch")]).await.unwrap();
    staged.extend(stage_val(&dataset, vec![2, 3]).await);
    let options = CompactionOptions {
        target_rows_per_fragment: (2 * ROWS) as usize,
        defer_index_remap: true,
        ..Default::default()
    };
    compact_files(&mut dataset, options, None).await.unwrap();
    clean_up(&dataset, vec![lost]).await;

    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    dataset
        .commit_existing_index_segments("val_idx", "val", vec![merged])
        .await
        .unwrap();

    assert_val_lookups_match_scan(&dataset, (0..24).map(|id| id * 10), "").await;
    let mut expected = RoaringBitmap::from_iter([fragment_of(&dataset, 12).await]);
    if keep_record {
        expected.insert(fragment_of(&dataset, 0).await);
    }
    assert_eq!(val_idx_coverage(&dataset).await, expected);
}

/// Rewriting a column the index does not cover, even one stored in the same
/// file as the indexed column, keeps the coverage.
#[tokio::test]
async fn test_btree_merge_keeps_a_fragment_whose_other_column_was_rewritten() {
    let dir = TempStrDir::default();
    let mut dataset = val_table(dir.as_str(), 2).await;
    let staged = stage_val(&dataset, vec![0, 1]).await;
    let options = CompactionOptions {
        target_rows_per_fragment: (2 * ROWS) as usize,
        defer_index_remap: true,
        ..Default::default()
    };
    compact_files(&mut dataset, options, None).await.unwrap();
    let patch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, true),
            ArrowField::new("spare", DataType::Int32, true),
        ])),
        vec![
            Arc::new(Int32Array::from(vec![0])),
            Arc::new(Int32Array::from(vec![7])),
        ],
    )
    .unwrap();
    let schema = patch.schema();
    let mut merge = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".into()]).unwrap();
    merge
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns);
    let (dataset, _) = merge
        .try_build()
        .unwrap()
        .execute_reader(RecordBatchIterator::new([Ok(patch)], schema))
        .await
        .unwrap();
    let mut dataset = Arc::unwrap_or_clone(dataset);

    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    dataset
        .commit_existing_index_segments("val_idx", "val", vec![merged])
        .await
        .unwrap();

    assert_val_lookups_match_scan(&dataset, (0..12).map(|id| id * 10), "").await;
    assert_eq!(
        val_idx_coverage(&dataset).await,
        fragment_ids(&dataset)
            .into_iter()
            .collect::<RoaringBitmap>()
    );
}

/// An index on `s.x`, where `s` is a packed struct: rewriting `s` in place on
/// the compaction's output rewrites one physical column for the parent, and
/// that fragment is left out of the merged coverage.
#[tokio::test]
async fn test_btree_merge_leaves_out_a_rewritten_packed_parent() {
    use arrow_array::StructArray;
    use arrow_schema::Fields;
    use lance_encoding::constants::PACKED_STRUCT_META_KEY;

    let children = Fields::from(vec![ArrowField::new("x", DataType::Int32, false)]);
    let mut packed = ArrowField::new("s", DataType::Struct(children.clone()), false);
    packed.set_metadata(HashMap::from([(
        PACKED_STRUCT_META_KEY.to_string(),
        "true".to_string(),
    )]));
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("spare", DataType::Int32, false),
        packed.clone(),
    ]));
    let ids = Arc::new(Int32Array::from_iter_values(0..12)) as ArrayRef;
    let xs = Arc::new(StructArray::new(children.clone(), vec![ids.clone()], None)) as ArrayRef;
    let batch = RecordBatch::try_new(schema.clone(), vec![ids.clone(), ids, xs]).unwrap();
    let dir = TempStrDir::default();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        dir.as_str(),
        Some(WriteParams {
            max_rows_per_file: ROWS as usize,
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_1),
            ..Default::default()
        }),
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
    let staged = crate::utils::test::stage_index_segments(
        &mut dataset.clone(),
        "s.x",
        IndexType::BTree,
        &ScalarIndexParams::default(),
        "x_idx",
        vec![0, 1],
    )
    .await;
    let options = CompactionOptions {
        target_rows_per_fragment: (2 * ROWS) as usize,
        defer_index_remap: true,
        ..Default::default()
    };
    compact_files(&mut dataset, options, None).await.unwrap();
    let patch = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            packed,
        ])),
        vec![
            Arc::new(Int32Array::from(vec![3])) as ArrayRef,
            Arc::new(StructArray::new(
                children,
                vec![Arc::new(Int32Array::from(vec![333])) as ArrayRef],
                None,
            )) as ArrayRef,
        ],
    )
    .unwrap();
    MergeInsertBuilder::try_new(Arc::new(dataset.clone()), vec!["id".into()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .try_build()
        .unwrap()
        .execute_batches(vec![patch])
        .await
        .unwrap();
    dataset.checkout_latest().await.unwrap();

    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    dataset
        .commit_existing_index_segments("x_idx", "s.x", vec![merged])
        .await
        .unwrap();

    for (filter, expected) in [("s.x = 333", 1), ("s.x = 3", 0)] {
        let mut scan = dataset.scan();
        scan.filter(filter).unwrap().use_scalar_index(false);
        assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), expected);
        assert_eq!(
            dataset.count_rows(Some(filter.into())).await.unwrap(),
            expected,
            "{filter} through the index"
        );
    }
}

/// Every source of a shared destination needs proof, even after cleanup.
#[cfg(feature = "geo")]
#[rstest]
#[case::missing_record(false, false)]
#[case::staged(true, false)]
#[case::registered(true, true)]
#[tokio::test]
async fn test_rtree_merge_after_build_cleanup(#[case] keep_record: bool, #[case] registered: bool) {
    let dir = TempStrDir::default();
    let (mut dataset, staged, _) = rtree_staged(&dir, 2).await;
    let built = if registered {
        dataset.load_indices_by_name("committed_idx").await.unwrap()[0].dataset_version
    } else {
        dataset.version_id()
    };
    if !keep_record {
        remove_build_record(&dataset, &staged[0]).await;
    }
    rtree_compact(&mut dataset, 2).await;
    clean_up(&dataset, vec![built]).await;
    let mut dataset = Dataset::open(dir.as_str()).await.unwrap();

    if !keep_record {
        assert_merge_covers_nothing(&dataset, staged, "with an unverified source").await;
        return;
    }
    let staged = if registered {
        dataset.load_indices_by_name("committed_idx").await.unwrap()
    } else {
        staged
    };
    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    assert_eq!(
        merged.fragment_bitmap.as_ref(),
        Some(dataset.fragment_bitmap().as_ref())
    );
    dataset
        .commit_existing_index_segments("committed_idx", "geometry", vec![merged])
        .await
        .unwrap();
    // Two lines meet at the boundary between the original fragments.
    super::dataset_geo::assert_rtree_scan_rows(
        &dataset,
        "ST_Intersects(geometry, ST_GeomFromText('POINT (10 10)'))",
        vec![9, 10],
    )
    .await;
}

/// Commits `val_idx` over every fragment of a [`val_table`].
async fn commit_val_idx(dataset: &mut Dataset, index_type: IndexType) {
    let params = match index_type {
        IndexType::ZoneMap => ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
        _ => ScalarIndexParams::default(),
    };
    dataset
        .create_index(&["val"], index_type, Some("val_idx".into()), &params, false)
        .await
        .unwrap();
}

/// Rewrites `compacted` into one fragment, deferring the index remap; returns
/// the new fragment's id.
async fn compact_deferred(dataset: &mut Dataset, compacted: &[u32]) -> u32 {
    let excluded_fragment_ids = fragment_ids(dataset)
        .into_iter()
        .filter(|id| !compacted.contains(id))
        .collect();
    let options = CompactionOptions {
        target_rows_per_fragment: 1_000,
        defer_index_remap: true,
        excluded_fragment_ids,
        ..Default::default()
    };
    compact_files(dataset, options, None).await.unwrap();
    fragment_ids(dataset).into_iter().max().unwrap()
}

async fn assert_uses_val_idx(dataset: &Dataset, filter: &str) {
    let mut scan = dataset.scan();
    scan.filter(filter).unwrap().project(&["val"]).unwrap();
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(plan.contains("@val_idx("), "{filter}: {plan}");
}

/// A `val_idx` committed before two chained deferred compactions, the second
/// rewriting the first one's output, is merged and committed after both: its
/// coverage follows the rows through both rewrites, and lookups go through the
/// index and match a scan.
#[rstest]
#[tokio::test]
async fn test_merge_follows_coverage_through_chained_compactions(
    #[values(IndexType::BTree, IndexType::ZoneMap)] index_type: IndexType,
    #[values(false, true)] clean_build: bool,
) {
    let dir = TempStrDir::default();
    let mut dataset = val_table(dir.as_str(), 4).await;
    let built = dataset.version_id();
    commit_val_idx(&mut dataset, index_type).await;
    let first = compact_deferred(&mut dataset, &[0, 1]).await;
    // Groups are runs of fragment ids, so the output's neighbour is fragment 3.
    let second = compact_deferred(&mut dataset, &[3, first]).await;
    if clean_build {
        clean_up(&dataset, vec![built]).await;
        dataset = Dataset::open(dir.as_str()).await.unwrap();
    }
    let history = dataset.frag_reuse_index().await.unwrap().unwrap();
    assert_eq!(history.details.versions.len(), 2);
    assert!(
        history.details.versions[1]
            .old_frag_ids()
            .contains(&(first as u64))
    );

    let segments = dataset.load_indices_by_name("val_idx").await.unwrap();
    let merged = dataset
        .merge_existing_index_segments(segments)
        .await
        .unwrap();
    assert_eq!(
        merged.fragment_bitmap.clone().unwrap(),
        RoaringBitmap::from_iter([2, second])
    );
    dataset
        .commit_existing_index_segments("val_idx", "val", vec![merged])
        .await
        .unwrap();

    assert_eq!(
        val_idx_coverage(&dataset).await,
        RoaringBitmap::from_iter([2, second])
    );
    assert_uses_val_idx(&dataset, "val < 100").await;
    assert_val_lookups_match_scan(&dataset, (0..24).map(|id| id * 10), "").await;
}

/// The `val_idx` segment of a [`val_table`], saved after two chained deferred
/// compactions moved its coverage onto the second one's output, with the index
/// then dropped and the first compaction's record trimmed: `id_idx`, caught up
/// past the first compaction only, keeps just the second one's record. Returns
/// the saved segment and the second compaction's output.
async fn segment_saved_behind_a_trimmed_link(uri: &str) -> (Vec<IndexMetadata>, u32) {
    let mut dataset = val_table(uri, 4).await;
    commit_val_idx(&mut dataset, IndexType::BTree).await;
    let first = compact_deferred(&mut dataset, &[0, 1]).await;
    remap_column_index(&mut dataset, &["id"], Some("id_idx".into()))
        .await
        .unwrap();
    let second = compact_deferred(&mut dataset, &[3, first]).await;
    let saved = dataset.load_indices_by_name("val_idx").await.unwrap();
    assert_eq!(
        saved[0].fragment_bitmap.clone().unwrap(),
        RoaringBitmap::from_iter([2, second])
    );
    dataset.drop_index("val_idx").await.unwrap();
    cleanup_frag_reuse_index(&mut dataset).await.unwrap();
    let history = dataset.frag_reuse_index().await.unwrap().unwrap();
    assert_eq!(history.details.versions.len(), 1);
    assert_eq!(
        history.details.versions[0].new_frag_ids(),
        vec![second as u64]
    );
    (saved, second)
}

/// The history can no longer translate the rows a saved segment reaches its
/// last fragment through once a link of their chain is trimmed: merged after
/// that, the segment does not cover that fragment, only the one no compaction
/// touched.
#[tokio::test]
async fn test_merge_does_not_cover_a_fragment_behind_a_trimmed_link() {
    let dir = TempStrDir::default();
    let (saved, _) = segment_saved_behind_a_trimmed_link(dir.as_str()).await;
    let mut dataset = Dataset::open(dir.as_str()).await.unwrap();

    let merged = dataset.merge_existing_index_segments(saved).await.unwrap();
    assert_eq!(
        merged.fragment_bitmap.clone().unwrap(),
        RoaringBitmap::from_iter([2])
    );
    dataset
        .commit_existing_index_segments("val_idx", "val", vec![merged])
        .await
        .unwrap();
    assert_uses_val_idx(&dataset, "val >= 120 AND val < 180").await;
    assert_val_lookups_match_scan(&dataset, (0..24).map(|id| id * 10), "").await;
}

/// The indexed column of a chain's intermediate fragment changes between the
/// two compactions, through an overlay the second one folds in: a segment saved
/// before it is merged without the second compaction's output.
#[tokio::test]
async fn test_merge_does_not_cover_a_chain_whose_data_changed_between_compactions() {
    let dir = TempStrDir::default();
    let mut dataset = val_table(dir.as_str(), 4).await;
    commit_val_idx(&mut dataset, IndexType::BTree).await;
    let first = compact_deferred(&mut dataset, &[0, 1]).await;
    let saved = dataset.load_indices_by_name("val_idx").await.unwrap();
    dataset.drop_index("val_idx").await.unwrap();
    let val = dataset.schema().field("val").unwrap().id;
    let mut dataset = commit_overlay(
        dataset,
        "overlay",
        first as u64,
        &[val],
        OverlayCoverage::dense(RoaringBitmap::from_iter([0u32])),
        vec![i32_array([Some(999)])],
    )
    .await;
    compact_deferred(&mut dataset, &[3, first]).await;

    let merged = dataset.merge_existing_index_segments(saved).await.unwrap();
    assert_eq!(
        merged.fragment_bitmap.clone().unwrap(),
        RoaringBitmap::from_iter([2])
    );
    dataset
        .commit_existing_index_segments("val_idx", "val", vec![merged])
        .await
        .unwrap();
    let probes = (0..24).map(|id| id * 10).chain([999]);
    assert_val_lookups_match_scan(&dataset, probes, "").await;
}

/// The `val_idx` segment of a four-fragment [`val_table`], saved after three
/// compactions that each rewrite two fragments into two, so that outputs
/// share their sources: 0 and 1 into 4 and 5, 2 and 3 into 6 and 7, then 5
/// and 6 into 8 and 9. With the index then dropped only `id_idx` holds the
/// history back, and it was caught up past the first compaction: if `trimmed`,
/// a cleanup then trims that compaction's record, and only that one.
async fn segment_saved_over_shared_sources(
    uri: &str,
    index_type: IndexType,
    trimmed: bool,
) -> Vec<IndexMetadata> {
    let mut dataset = val_table(uri, 4).await;
    commit_val_idx(&mut dataset, index_type).await;
    let first = compact_into_two(&mut dataset, &[0, 1]).await;
    remap_column_index(&mut dataset, &["id"], Some("id_idx".into()))
        .await
        .unwrap();
    let second = compact_into_two(&mut dataset, &[2, 3]).await;
    let third = compact_into_two(&mut dataset, &[first[1], second[0]]).await;
    assert_eq!([first, second, third].concat(), [4, 5, 6, 7, 8, 9]);
    let saved = dataset.load_indices_by_name("val_idx").await.unwrap();
    assert_eq!(
        saved[0].fragment_bitmap.clone().unwrap(),
        RoaringBitmap::from_iter([4, 7, 8, 9])
    );
    dataset.drop_index("val_idx").await.unwrap();
    if trimmed {
        cleanup_frag_reuse_index(&mut dataset).await.unwrap();
        let kept = dataset.frag_reuse_index().await.unwrap().unwrap();
        assert_eq!(kept.details.versions.len(), 2);
    }
    saved
}

/// Merged while every record is kept, the saved segment covers each current
/// fragment. Once a cleanup trimmed the first record it covers 7 alone: 4 no
/// longer traces to the build, and neither do 8 and 9, which hold 5's rows,
/// although following 7's sources forward reaches the compaction that
/// produced them through their other source, 6. Lookups match a scan either
/// way.
#[rstest]
#[tokio::test]
async fn test_merge_covers_shared_sources_only_through_kept_links(
    #[values(IndexType::BTree, IndexType::ZoneMap)] index_type: IndexType,
    #[values(false, true)] trimmed: bool,
) {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let saved = segment_saved_over_shared_sources(uri, index_type, trimmed).await;
    let covered = RoaringBitmap::from_iter(if trimmed { vec![7] } else { vec![4, 7, 8, 9] });

    let mut dataset = Dataset::open(uri).await.unwrap();
    let merged = dataset.merge_existing_index_segments(saved).await.unwrap();
    assert_eq!(merged.fragment_bitmap.clone().unwrap(), covered);
    dataset
        .commit_existing_index_segments("val_idx", "val", vec![merged])
        .await
        .unwrap();
    assert_eq!(val_idx_coverage(&dataset).await, covered);
    assert_uses_val_idx(&dataset, "val >= 180").await;
    assert_val_lookups_match_scan(&dataset, (0..24).map(|id| id * 10), "").await;
}

/// Fragments 0 to 3 of a [`val_table`], each with its own staged `val_idx`
/// segment, rewritten as in [`segment_saved_over_shared_sources`]: 0 and 1
/// into 4 and 5, 2 and 3 into 6 and 7, then 5 and 6 into 8 and 9. Returns the
/// staged segments.
async fn shared_sources_staged_per_fragment(dataset: &mut Dataset) -> Vec<IndexMetadata> {
    let staged = stage_val(dataset, vec![0, 1, 2, 3]).await;
    let first = compact_into_two(dataset, &[0, 1]).await;
    let second = compact_into_two(dataset, &[2, 3]).await;
    let third = compact_into_two(dataset, &[first[1], second[0]]).await;
    assert_eq!([first, second, third].concat(), [4, 5, 6, 7, 8, 9]);
    staged
}

/// [`shared_sources_staged_per_fragment`], merging the segments of only some of
/// the fragments: the last group then has one input the merge traces and one
/// it never indexed. Its outputs are covered only when both inputs were: the
/// history remaps coverage across a group only when every input is covered,
/// and checking freshness only removes coverage, so tracing one input of the
/// group claims nothing for its outputs.
#[rstest]
#[case::first_pair(vec![0, 1], vec![4], "val < 60")]
#[case::second_pair(vec![2, 3], vec![7], "val >= 180")]
#[case::every_fragment(vec![0, 1, 2, 3], vec![4, 7, 8, 9], "val < 100")]
#[tokio::test]
async fn test_merge_covers_a_shared_group_only_when_every_input_was_covered(
    #[case] merged_fragments: Vec<u32>,
    #[case] covered: Vec<u32>,
    #[case] indexed_filter: &str,
) {
    let dir = TempStrDir::default();
    let mut dataset = val_table(dir.as_str(), 4).await;
    let segments = shared_sources_staged_per_fragment(&mut dataset)
        .await
        .into_iter()
        .filter(|segment| {
            let bitmap = segment.fragment_bitmap.as_ref().unwrap();
            merged_fragments
                .iter()
                .any(|fragment| bitmap.contains(*fragment))
        })
        .collect::<Vec<_>>();
    let merged = dataset
        .merge_existing_index_segments(segments)
        .await
        .unwrap();
    let covered = RoaringBitmap::from_iter(covered);
    assert_eq!(merged.fragment_bitmap.clone().unwrap(), covered);
    dataset
        .commit_existing_index_segments("val_idx", "val", vec![merged])
        .await
        .unwrap();
    assert_eq!(val_idx_coverage(&dataset).await, covered);
    assert_uses_val_idx(&dataset, indexed_filter).await;
    assert_val_lookups_match_scan(&dataset, (0..24).map(|id| id * 10), "").await;
}

/// How 8 leaves the coverage of [`segment_beside_a_broken_chain`].
#[derive(Debug, Clone, Copy)]
enum Uncovered {
    /// An in-place rewrite of its indexed column prunes it from the index.
    Rewritten,
    /// The segment is published without it; its data is unchanged.
    Unclaimed,
}

/// The shared-sources history of [`segment_saved_over_shared_sources`], with
/// `val_idx` committed, then 8 taken out of its coverage while 9 stays and the
/// segment stays dated at its build. The segment is saved, the index dropped,
/// and the first compaction's record trimmed: the group that produced 8 and 9
/// then has one input, 6, that traces to the build, and one, 5, that no longer
/// does. Returns the saved segment, covering 4, 7 and 9, and the values to
/// look up.
async fn segment_beside_a_broken_chain(
    uri: &str,
    uncovered: Uncovered,
) -> (Dataset, Vec<IndexMetadata>, Vec<i32>) {
    let mut dataset = val_table(uri, 4).await;
    let built = dataset.manifest.version;
    commit_val_idx(&mut dataset, IndexType::BTree).await;
    let first = compact_into_two(&mut dataset, &[0, 1]).await;
    remap_column_index(&mut dataset, &["id"], Some("id_idx".into()))
        .await
        .unwrap();
    let second = compact_into_two(&mut dataset, &[2, 3]).await;
    let third = compact_into_two(&mut dataset, &[first[1], second[0]]).await;
    assert_eq!([first, second, third].concat(), [4, 5, 6, 7, 8, 9]);
    let mut probes = (0..24).map(|id| id * 10).collect::<Vec<_>>();
    let saved = match uncovered {
        Uncovered::Rewritten => {
            let replaced =
                Arc::new(Int32Array::from_iter_values((0..ROWS).map(|_| 999))) as ArrayRef;
            dataset = replace_column(dataset, 8, "val", replaced).await;
            probes.push(999);
            let error = dataset
                .drop_index(lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME)
                .await
                .unwrap_err();
            assert!(matches!(error, crate::Error::InvalidInput { .. }));
            assert!(
                error
                    .to_string()
                    .contains("may still need its row-address mappings"),
                "{error}"
            );
            dataset.load_indices_by_name("val_idx").await.unwrap()
        }
        Uncovered::Unclaimed => {
            let mut saved = dataset.load_indices_by_name("val_idx").await.unwrap();
            saved[0].fragment_bitmap.as_mut().unwrap().remove(8);
            saved
        }
    };
    assert_eq!(
        saved[0].fragment_bitmap.clone().unwrap(),
        RoaringBitmap::from_iter([4, 7, 9])
    );
    assert_eq!(saved[0].dataset_version, built);
    dataset.drop_index("val_idx").await.unwrap();
    cleanup_frag_reuse_index(&mut dataset).await.unwrap();
    let kept = dataset.frag_reuse_index().await.unwrap().unwrap();
    assert_eq!(kept.details.versions.len(), 2);
    (dataset, saved, probes)
}

/// Merged, the segment of [`segment_beside_a_broken_chain`] covers 7 alone: 9
/// is dated by the broken chain, and 8 is not claimed back, since the merge
/// claims only what the history remaps the segment's own coverage onto.
#[rstest]
#[tokio::test]
async fn test_merge_does_not_cover_an_output_beside_one_whose_chain_is_broken(
    #[values(Uncovered::Rewritten, Uncovered::Unclaimed)] uncovered: Uncovered,
) {
    let dir = TempStrDir::default();
    let (mut dataset, saved, probes) = segment_beside_a_broken_chain(dir.as_str(), uncovered).await;

    let merged = dataset.merge_existing_index_segments(saved).await.unwrap();
    let covered = RoaringBitmap::from_iter([7]);
    assert_eq!(merged.fragment_bitmap.clone().unwrap(), covered);
    dataset
        .commit_existing_index_segments("val_idx", "val", vec![merged])
        .await
        .unwrap();
    assert_eq!(val_idx_coverage(&dataset).await, covered);
    assert_uses_val_idx(&dataset, "val >= 180").await;
    assert_val_lookups_match_scan(&dataset, probes, "").await;
}

/// Segments staged at version `v` over `fragments` of a [`val_table`], before
/// the chained compactions (0, 1) -> 4 and (3, 4) -> 5. Tracing 5 back reaches
/// 0, 1 and 3, all in `v`'s snapshot whether the segments indexed them or not.
async fn chain_over_staged_segments(
    dataset: &mut Dataset,
    fragments: Vec<u32>,
) -> Vec<IndexMetadata> {
    let staged = stage_val(dataset, fragments).await;
    let first = compact_deferred(dataset, &[0, 1]).await;
    let second = compact_deferred(dataset, &[3, first]).await;
    assert_eq!([first, second], [4, 5]);
    staged
}

/// Merged, the segments of [`chain_over_staged_segments`] cover 5 only when
/// they indexed every source: the history remaps coverage across a group only
/// when every input is covered, so a merge that leaves out 1 or 3 claims
/// neither 4 nor 5.
#[rstest]
#[case::only_the_first_input(vec![0], vec![])]
#[case::one_input_of_each_group(vec![0, 3], vec![])]
#[case::every_input(vec![0, 1, 3], vec![5])]
#[tokio::test]
async fn test_merge_covers_a_chain_only_when_its_segments_indexed_every_source(
    #[case] merged_fragments: Vec<u32>,
    #[case] covered: Vec<u32>,
) {
    let dir = TempStrDir::default();
    let mut dataset = val_table(dir.as_str(), 4).await;
    let staged = chain_over_staged_segments(&mut dataset, merged_fragments).await;

    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    let covered = RoaringBitmap::from_iter(covered);
    assert_eq!(merged.fragment_bitmap.clone().unwrap(), covered);
    dataset
        .commit_existing_index_segments("val_idx", "val", vec![merged])
        .await
        .unwrap();
    assert_eq!(val_idx_coverage(&dataset).await, covered);
    if !covered.is_empty() {
        assert_uses_val_idx(&dataset, "val < 60").await;
    }
    assert_val_lookups_match_scan(&dataset, (0..24).map(|id| id * 10), "").await;
}

#[derive(Debug, Clone, Copy)]
enum SegmentFreshnessCheck {
    PruneStaleSegmentCoverage,
    FreshFragments,
}

impl SegmentFreshnessCheck {
    async fn marks_stale(self, dataset: &Dataset, segment: IndexMetadata) -> bool {
        match self {
            Self::PruneStaleSegmentCoverage => {
                let mut segments = [segment.into_index_segment().unwrap()];
                prune_stale_segment_coverage(
                    dataset,
                    &mut segments,
                    &RoaringBitmap::new(),
                    StagedCoverageMode::Commit,
                )
                .await
                .unwrap();
                !segments[0].fragment_bitmap().contains(0)
            }
            Self::FreshFragments => {
                let no_compactions = CompactFragReuseIndex::try_new(
                    Uuid::new_v4(),
                    FragReuseIndexDetails { versions: vec![] },
                )
                .unwrap();
                !fresh_fragments(dataset, &no_compactions, &[segment])
                    .await
                    .unwrap()
                    .contains(0)
            }
        }
    }
}

/// A segment goes stale on a fragment once its carried column gains a data
/// file there, and not when another column does, whether or not `fields`
/// repeats the carried column.
#[rstest]
#[case::prune_stale_segment_coverage(SegmentFreshnessCheck::PruneStaleSegmentCoverage)]
#[case::fresh_fragments(SegmentFreshnessCheck::FreshFragments)]
#[tokio::test]
async fn test_covering_dependency(#[case] check: SegmentFreshnessCheck) {
    let test_dir = TempStrDir::default();
    let reader = gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("vector", array::rand_vec::<Float32Type>(8.into()))
        .into_reader_rows(RowCount::from(10), BatchCount::from(1));
    let mut dataset = Dataset::write(reader, &test_dir, None).await.unwrap();
    let built_at = dataset.manifest.version;
    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![("payload".into(), "id * 2".into())]),
            None,
            None,
        )
        .await
        .unwrap();

    let vector_field_id = dataset.schema().field_id("vector").unwrap();
    for (carried, stale) in [("payload", true), ("id", false)] {
        let carried_id = dataset.schema().field_id(carried).unwrap();
        for fields in [vec![vector_field_id, carried_id], vec![vector_field_id]] {
            let segment = IndexMetadata {
                uuid: Uuid::new_v4(),
                name: "vector_idx".to_string(),
                fields: fields.clone(),
                covering_fields: vec![carried_id],
                dataset_version: built_at,
                fragment_bitmap: Some(RoaringBitmap::from([0])),
                index_details: Some(Arc::new(vector_index_details_default())),
                index_version: IndexType::Vector.version(),
                created_at: None,
                base_id: None,
                files: None,
                clustering_id: None,
                metadata: Default::default(),
                local_fragment_aliases: Default::default(),
                minor_version: 0,
            };
            assert_eq!(
                check.marks_stale(&dataset, segment).await,
                stale,
                "{check:?}, fields {fields:?}: a segment carrying `{carried}` after \
                 add_columns wrote `payload`"
            );
        }
    }
}
