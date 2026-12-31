// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Choose the segments of a merge by size: [`OptimizeOptions::segment_size_ratio`].

use super::*;

pub(super) fn validate_options(options: &OptimizeOptions) -> Result<()> {
    let Some(ratio) = options.segment_size_ratio else {
        return Ok(());
    };
    if !ratio.is_finite() || ratio <= 0.0 {
        return Err(Error::invalid_input(format!(
            "segment_size_ratio must be finite and > 0.0, got {ratio}"
        )));
    }
    if options.num_indices_to_merge.is_some()
        || options.retrain
        || consolidate::is_consolidation(options)
    {
        return Err(Error::invalid_input(format!(
            "segment_size_ratio={ratio} chooses the segments to merge, so it cannot be combined with num_indices_to_merge, retrain, a consolidation or an upgrade"
        )));
    }
    Ok(())
}

/// `options` for one index, with the merge count that its segment sizes ask for.
///
/// Segments are measured in rows and not in bytes. The indices of a table that
/// were optimized together then have their boundaries at the same fragments,
/// and compaction can still combine the fragments in between.
pub(super) async fn resolve_merge_count(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
    unindexed: &[Fragment],
    fragment_rows: &HashMap<u32, u64>,
    options: &OptimizeOptions,
) -> Result<OptimizeOptions> {
    let mut resolved = options.clone();
    let Some(ratio) = options.segment_size_ratio else {
        return Ok(resolved);
    };
    let rows_in = |fragments: &RoaringBitmap| -> u64 {
        fragments
            .iter()
            .filter_map(|id| fragment_rows.get(&id))
            .sum()
    };
    let new_rows = rows_in(&unindexed.iter().map(|f| f.id as u32).collect());

    // An index that awaits training has nothing to measure or merge.
    if segments
        .iter()
        .any(|segment| is_definition_only_segment(segment))
    {
        return Ok(resolved);
    }
    let last = *segments.last().expect("an index has at least one segment");
    let is_vector = segment_has_vector_details(last);
    let tagged_coverage = tagged_segment_coverage(dataset, segments, None).await?;
    // A merge of vector segments does not count the dormant ones.
    let live = dataset.load_fragment_bitmap().await?;
    let candidates = if is_vector {
        partition_dormant_vector_segments(&live, segments, tagged_coverage.as_ref()).0
    } else {
        segments.to_vec()
    };
    // A segment from before fragment bitmaps does not tell its size, so it and
    // the older ones stay as they are.
    let mut segment_rows = candidates
        .iter()
        .rev()
        .map_while(|segment| match &tagged_coverage {
            Some(coverage) => coverage.get(&segment.uuid).map(rows_in),
            None => segment
                .effective_fragment_bitmap(&live)
                .map(|coverage| rows_in(&coverage)),
        })
        .collect::<Vec<_>>();
    segment_rows.reverse();

    let mut count = merge_count(&segment_rows, new_rows, ratio);
    if is_vector && count > 0 {
        let newest = &candidates[candidates.len() - count..];
        let mergeable = count_sharing_newest_model(dataset, newest).await?;
        if mergeable < count {
            let newest_rows = &segment_rows[segment_rows.len() - mergeable..];
            count = merge_count(newest_rows, new_rows, ratio);
        }
    }
    // An unset count lets a vector index append, or rebalance its partitions
    // when they have outgrown their size. Other indices would merge a segment.
    resolved.num_indices_to_merge = (count > 0 || !is_vector).then_some(count);
    Ok(resolved)
}

/// How many of the newest segments, given oldest first, to merge with
/// `new_rows`.
///
/// As `CompactionOptions::compaction_size_ratio` does with fragments, this
/// leaves out the oldest segments for as long as each holds more than `ratio`
/// times the rows after it. So a segment that stays outweighs all newer ones
/// together, which keeps the number of segments logarithmic in the size of the
/// table.
fn merge_count(segment_rows: &[u64], new_rows: u64, ratio: f32) -> usize {
    let mut rows_after = new_rows + segment_rows.iter().sum::<u64>();
    let start = segment_rows.iter().position(|&rows| {
        rows_after -= rows;
        // Without live rows a segment is no reason to write the newer ones again.
        rows > 0 && rows as f64 <= ratio as f64 * rows_after as f64
    });
    let mut start = match start {
        Some(start) => start,
        None if new_rows > 0 => segment_rows.len(),
        None => return 0,
    };
    // But a merge right after it replaces it at no cost.
    while start > 0 && segment_rows[start - 1] == 0 {
        start -= 1;
    }
    segment_rows.len() - start
}

/// How many of the newest `segments`, given oldest first, share the model of
/// the newest one, which a merge requires. None if that one is in the legacy
/// format: such an index keeps the behavior of an unset merge count.
async fn count_sharing_newest_model(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
) -> Result<usize> {
    let Some((newest, older)) = segments.split_last() else {
        return Ok(0);
    };
    let (field_path, _) = index_field_path(dataset, newest).await?;
    let probe = |segment| {
        probe_vector_segment_descriptor(
            dataset,
            &field_path,
            segment,
            None,
            OpenPurpose::Maintenance,
        )
    };
    let newest_descriptor = probe(*newest).await?;
    if newest_descriptor.is_legacy() {
        return Ok(0);
    }
    let mut count = 1;
    for segment in older.iter().rev() {
        if segment.index_version != newest.index_version {
            break;
        }
        let descriptor = probe(*segment).await?;
        let compatibility = check_vector_descriptors_compatibility(
            dataset,
            &[&newest_descriptor, &descriptor],
            "choosing segments to merge by size",
        )
        .await?;
        if compatibility != VectorSegmentCompatibility::SharedModel {
            break;
        }
        count += 1;
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;

    use arrow_array::cast::AsArray;
    use arrow_array::types::{Float32Type, Int32Type};
    use arrow_array::{
        FixedSizeListArray, Float32Array, RecordBatch, RecordBatchIterator, StringArray,
    };
    use arrow_schema::{DataType, Field};
    use lance_arrow::{FixedSizeListArrayExt, RecordBatchExt};
    use lance_datagen::{RowCount, Seed, array, gen_batch};
    use lance_index::scalar::{FullTextSearchQuery, ScalarIndexParams};
    use lance_index::vector::ivf::IvfBuildParams;
    use lance_index::{IndexParams, IndexType};
    use lance_linalg::distance::DistanceType;
    use rstest::rstest;

    use crate::dataset::{UpdateBuilder, WriteParams};
    use crate::index::CreateIndexBuilder;
    use crate::index::vector::VectorIndexParams;

    const NAME: &str = "idx";
    const RATIO: f32 = 1.5;
    const DIM: u32 = 16;

    #[rstest]
    #[case::no_segments(&[], 100, 0)]
    #[case::large_segment_stays(&[1_000], 100, 0)]
    #[case::at_the_ratio(&[150], 100, 1)]
    #[case::above_the_ratio(&[151], 100, 0)]
    #[case::older_segments_stay(&[1_000, 100], 100, 1)]
    #[case::merged_rows_count(&[1_000, 200, 100], 100, 2)]
    #[case::small_ones_reach_a_large_one(&[1_000, 400, 200, 100], 100, 4)]
    #[case::takes_all_after_the_oldest(&[100, 1_000], 10, 2)]
    #[case::empty_segment(&[1_000, 0], 100, 1)]
    #[case::empty_oldest_segment(&[0, 1_000, 100], 100, 1)]
    #[case::only_empty_segments(&[0, 0], 0, 0)]
    #[case::no_new_rows(&[1_000, 100, 100], 0, 2)]
    #[case::settled(&[1_000, 200], 0, 0)]
    fn test_merge_count(#[case] segments: &[u64], #[case] new_rows: u64, #[case] expected: usize) {
        assert_eq!(merge_count(segments, new_rows, RATIO), expected);
    }

    /// `count` rows with consecutive ids, the text `row<id>` and a random vector.
    fn rows(first_id: i32, count: u64) -> RecordBatch {
        let batch = gen_batch()
            .with_seed(Seed::from(first_id as u64))
            .col("id", array::step_custom::<Int32Type>(first_id, 1))
            .col("vector", array::rand_vec::<Float32Type>(DIM.into()))
            .into_batch_rows(RowCount::from(count))
            .unwrap();
        let text = StringArray::from_iter_values(
            (first_id..first_id + count as i32).map(|id| format!("row{id}")),
        );
        batch
            .try_with_column(Field::new("text", DataType::Utf8, true), Arc::new(text))
            .unwrap()
    }

    async fn write(count: u64, enable_stable_row_ids: bool) -> Dataset {
        let batch = rows(0, count);
        let params = WriteParams {
            enable_stable_row_ids,
            ..Default::default()
        };
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        Dataset::write(reader, "memory://", Some(params))
            .await
            .unwrap()
    }

    async fn append(dataset: &mut Dataset, count: u64) {
        let first_id = dataset.count_rows(None).await.unwrap() as i32;
        let batch = rows(first_id, count);
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        dataset.append(reader, None).await.unwrap();
    }

    async fn create_index(dataset: &mut Dataset, index_type: IndexType) {
        let (column, params): (_, Box<dyn IndexParams>) = match index_type {
            IndexType::BTree => ("id", Box::new(ScalarIndexParams::default())),
            IndexType::Inverted => ("text", Box::new(InvertedIndexParams::default())),
            _ => ("vector", Box::new(flat_params(0.0))),
        };
        dataset
            .create_index(
                &[column],
                index_type,
                Some(NAME.into()),
                params.as_ref(),
                true,
            )
            .await
            .unwrap();
    }

    /// One partition, so that no partition is ever split or joined.
    fn flat_params(centroid: f32) -> VectorIndexParams {
        let centroid = Float32Array::from(vec![centroid; DIM as usize]);
        let centroids = FixedSizeListArray::try_new_from_values(centroid, DIM as i32).unwrap();
        let ivf = IvfBuildParams::try_with_centroids(1, Arc::new(centroids)).unwrap();
        VectorIndexParams::with_ivf_flat_params(DistanceType::L2, ivf)
    }

    fn by_size() -> OptimizeOptions {
        OptimizeOptions::default().segment_size_ratio(Some(RATIO))
    }

    async fn segments(dataset: &Dataset) -> Vec<IndexMetadata> {
        dataset.load_indices_by_name(NAME).await.unwrap()
    }

    /// The rows of each segment, oldest first.
    async fn segment_rows(dataset: &Dataset) -> Vec<u64> {
        let fragment_rows = rows_by_fragment(dataset).await.unwrap();
        segments(dataset)
            .await
            .iter()
            .map(|segment| {
                let coverage = segment.fragment_bitmap.as_ref().unwrap();
                coverage.iter().map(|id| fragment_rows[&id]).sum()
            })
            .collect()
    }

    /// The ids that the index finds for `id`: that row, or for a vector index
    /// the ten nearest neighbors of its vector.
    async fn search(
        dataset: &Dataset,
        index_type: IndexType,
        id: i32,
        use_index: bool,
    ) -> Vec<i32> {
        let mut scan = dataset.scan();
        match index_type {
            IndexType::BTree => {
                scan.use_scalar_index(use_index);
                scan.filter(&format!("id = {id}")).unwrap();
            }
            IndexType::Inverted => {
                scan.full_text_search(FullTextSearchQuery::new(format!("row{id}")))
                    .unwrap();
            }
            _ => {
                let row = rows_with_id(dataset, id).await;
                let query = row["vector"].as_fixed_size_list().value(0);
                scan.nearest("vector", query.as_ref(), 10).unwrap();
                scan.use_index(use_index);
            }
        }
        scan.project(&["id"]).unwrap();
        let batch = scan.try_into_batch().await.unwrap();
        batch["id"].as_primitive::<Int32Type>().values().to_vec()
    }

    async fn rows_with_id(dataset: &Dataset, id: i32) -> RecordBatch {
        let mut scan = dataset.scan();
        scan.use_scalar_index(false);
        scan.filter(&format!("id = {id}")).unwrap();
        scan.try_into_batch().await.unwrap()
    }

    #[rstest]
    #[tokio::test]
    async fn test_segment_size_ratio_merges_small_segments(
        #[values(IndexType::BTree, IndexType::Inverted, IndexType::IvfFlat)] index_type: IndexType,
        #[values(false, true)] enable_stable_row_ids: bool,
    ) {
        let mut dataset = write(500, enable_stable_row_ids).await;
        create_index(&mut dataset, index_type).await;
        let expected: [&[u64]; 7] = [
            &[500, 50],
            &[500, 100],
            &[500, 100, 50],
            &[500, 200],
            &[500, 200, 50],
            &[500, 200, 100],
            // The small segments and the new rows add up to 350 rows.
            &[850],
        ];
        for sizes in expected {
            append(&mut dataset, 50).await;
            dataset.optimize_indices(&by_size()).await.unwrap();
            assert_eq!(segment_rows(&dataset).await, sizes);
            for id in [0, 499, dataset.count_rows(None).await.unwrap() as i32 - 1] {
                let found = search(&dataset, index_type, id, true).await;
                assert_eq!(found[0], id);
                if index_type != IndexType::Inverted {
                    assert_eq!(found, search(&dataset, index_type, id, false).await);
                }
            }
        }
    }

    #[rstest]
    #[tokio::test]
    async fn test_segment_size_ratio_without_new_rows(
        #[values(IndexType::BTree, IndexType::Inverted, IndexType::IvfFlat)] index_type: IndexType,
    ) {
        let mut dataset = write(500, false).await;
        create_index(&mut dataset, index_type).await;
        for _ in 0..4 {
            append(&mut dataset, 50).await;
            dataset
                .optimize_indices(&OptimizeOptions::append())
                .await
                .unwrap();
        }
        assert_eq!(segment_rows(&dataset).await, [500, 50, 50, 50, 50]);

        dataset.optimize_indices(&by_size()).await.unwrap();
        assert_eq!(segment_rows(&dataset).await, [500, 200]);
        assert_eq!(search(&dataset, index_type, 699, true).await[0], 699);

        let version = dataset.manifest.version;
        dataset.optimize_indices(&by_size()).await.unwrap();
        assert_eq!(dataset.manifest.version, version);
    }

    /// With stable row ids, a merge count also folds in every older segment
    /// with deleted rows. One update in a large segment would make every later
    /// merge write that segment again.
    #[rstest]
    #[tokio::test]
    async fn test_segment_size_ratio_leaves_large_segment_with_deletions(
        #[values(false, true)] enable_stable_row_ids: bool,
    ) {
        let mut dataset = write(500, enable_stable_row_ids).await;
        create_index(&mut dataset, IndexType::Inverted).await;
        let large = segments(&dataset).await[0].uuid;
        let mut dataset = UpdateBuilder::new(Arc::new(dataset))
            .update_where("id = 3")
            .unwrap()
            .set("text", "'row1000'")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset
            .as_ref()
            .clone();

        for sizes in [[499, 51], [499, 101]] {
            append(&mut dataset, 50).await;
            dataset.optimize_indices(&by_size()).await.unwrap();
            assert_eq!(segment_rows(&dataset).await, sizes);
            assert_eq!(segments(&dataset).await[0].uuid, large);
            assert!(
                search(&dataset, IndexType::Inverted, 3, true)
                    .await
                    .is_empty()
            );
            assert_eq!(search(&dataset, IndexType::Inverted, 1000, true).await, [3]);
        }
    }

    #[tokio::test]
    async fn test_segment_size_ratio_keeps_models_apart() {
        let mut dataset = write(400, false).await;
        append(&mut dataset, 100).await;
        append(&mut dataset, 100).await;
        let mut built = Vec::new();
        for (fragment, centroid) in [(0, 0.0), (1, 1.0), (2, 1.0)] {
            let params = flat_params(centroid);
            built.push(
                CreateIndexBuilder::new(&mut dataset, &["vector"], IndexType::Vector, &params)
                    .name(NAME.to_string())
                    .fragments(vec![fragment])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        dataset
            .commit_existing_index_segments(NAME, "vector", built)
            .await
            .unwrap();
        let other_model = segments(&dataset).await[0].uuid;

        // By size alone, the 300 new rows would take all three segments.
        append(&mut dataset, 300).await;
        dataset.optimize_indices(&by_size()).await.unwrap();
        assert_eq!(segment_rows(&dataset).await, [400, 500]);
        assert_eq!(segments(&dataset).await[0].uuid, other_model);
        assert_eq!(
            search(&dataset, IndexType::IvfFlat, 899, true).await,
            search(&dataset, IndexType::IvfFlat, 899, false).await
        );
    }

    #[rstest]
    #[case::zero(OptimizeOptions::default().segment_size_ratio(Some(0.0)))]
    #[case::nan(OptimizeOptions::default().segment_size_ratio(Some(f32::NAN)))]
    #[case::merge_count(OptimizeOptions::merge(1).segment_size_ratio(Some(RATIO)))]
    #[case::retrain(OptimizeOptions::retrain().segment_size_ratio(Some(RATIO)))]
    #[case::consolidate(OptimizeOptions::consolidate(100).segment_size_ratio(Some(RATIO)))]
    #[case::upgrade(OptimizeOptions::upgrade(100).segment_size_ratio(Some(RATIO)))]
    fn test_segment_size_ratio_rejects_other_modes(#[case] options: OptimizeOptions) {
        let error = validate_options(&options).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("segment_size_ratio"), "{error}");
    }
}
