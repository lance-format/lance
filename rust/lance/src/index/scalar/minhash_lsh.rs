// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::merge::RowMergePlan;
use super::segment_merge::{MergeSources, downcast_sources, open_dyn_source};
use crate::index::frag_reuse::StagedRemappingPlans;
use crate::index::frag_reuse_with_stable_row_ids::{
    has_frag_reuse_with_stable_row_ids, is_hidden_by_frag_reuse,
};
use crate::{Dataset, Result};
use futures::future::try_join_all;
use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use lance_index::progress::IndexBuildProgress;
use lance_index::scalar::CreatedIndex;
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::scalar::minhash_lsh::MinHashLshIndex;
use lance_table::format::{IndexMetadata, Manifest};
use std::sync::Arc;

/// Select withdrawn definitions for MinHash parameter lookup under a supported
/// tagged history. Their signatures remain excluded from query planning; queries
/// use only the stored hashing parameters for a flat scan over the live rows.
pub fn withdrawn_minhash_definitions<'a>(
    manifest: &Manifest,
    stored: &'a [IndexMetadata],
) -> impl Iterator<Item = &'a IndexMetadata> + use<'a> {
    let has_tagged_history = stored
        .iter()
        .any(|index| index.name == FRAG_REUSE_INDEX_NAME && index.index_version == 1);
    let hide_incompatible = has_frag_reuse_with_stable_row_ids(manifest, stored);
    stored.iter().filter(move |index| {
        has_tagged_history
            && crate::index::segment::index_is_usable(index)
            && (!hide_incompatible || !is_hidden_by_frag_reuse(index))
            && crate::index::segment::segment_has_minhashlsh_details(index)
            && index
                .fragment_bitmap
                .as_ref()
                .is_some_and(|bitmap| bitmap.is_empty())
    })
}

pub(super) async fn merge_segments(
    dataset: &Dataset,
    merge: &MergeSources<'_>,
    staged: Option<&StagedRemappingPlans>,
    plan: &mut RowMergePlan,
    new_store: &LanceIndexStore,
    progress: Arc<dyn IndexBuildProgress>,
) -> Result<CreatedIndex> {
    let field_path = merge.field_path();
    let segments = merge.segments();
    let opened = try_join_all(segments.iter().map(|&segment| {
        open_dyn_source(
            dataset,
            field_path,
            segment,
            staged.and_then(|plans| plans.get(&segment.uuid)),
        )
    }))
    .await?;
    let new_data = plan
        .take_training_stream(
            dataset,
            field_path,
            &opened[0].update_criteria().data_criteria,
        )
        .await?;
    let source_indices = downcast_sources::<MinHashLshIndex>(&opened, segments, "MinHash LSH")?;
    let sources = source_indices
        .iter()
        .zip(&plan.source_filters)
        .map(|(source, filter)| (*source, filter.as_ref()))
        .collect::<Vec<_>>();

    MinHashLshIndex::merge_segments(&sources, new_data, new_store, progress).await
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::cast::AsArray;
    use arrow_array::types::{Int32Type, UInt64Type};
    use arrow_array::{
        ArrayRef, Int32Array, RecordBatch, RecordBatchIterator, StringArray, UInt64Array,
    };
    use arrow_schema::{DataType, Field, Schema};
    use futures::future::try_join_all;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_index::IndexType;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::optimize::OptimizeOptions;
    use lance_index::scalar::lance_format::LanceIndexStore;
    use lance_index::scalar::minhash_lsh::{
        BANDS_FILENAME, MINHASH_LSH_INDEX_VERSION, MinHashLshIndex, MinHashQuery,
        SIGNATURES_FILENAME,
    };
    use lance_index::scalar::{
        BuiltinIndexType, IndexStore, ScalarIndexParams, index_files_to_table,
    };
    use lance_table::format::IndexMetadata;
    use roaring::RoaringBitmap;
    use rstest::rstest;
    use uuid::Uuid;

    use crate::dataset::builder::DatasetBuilder;
    use crate::dataset::index::LanceIndexStoreExt;
    use crate::dataset::optimize::{CompactionOptions, compact_files};
    use crate::dataset::scanner::Scanner;
    use crate::dataset::{UpdateBuilder, WriteMode, WriteParams};
    use crate::index::append::fragment_reuse_affects_segments;
    use crate::index::optimize::{commit_optimize_indices, plan_optimize_indices};
    use crate::index::{
        CreateIndexBuilder, DatasetIndexExt, IndexScanStatisticsOptions,
        loading::DatasetIndexInternalExt,
    };
    use crate::{Dataset, Error};

    const INDEX_NAME: &str = "text_minhash";

    fn schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("text", DataType::Utf8, true),
        ]))
    }

    /// Rows form one near-duplicate cluster that differs only in the row number,
    /// so every row is its own exact match and its neighbors are close.
    fn row_text(id: i32) -> String {
        format!(
            "row number {id} shares one long tail of words alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
        )
    }

    fn batch(ids: std::ops::Range<i32>) -> RecordBatch {
        let texts: Vec<String> = ids.clone().map(row_text).collect();
        RecordBatch::try_new(
            schema(),
            vec![
                Arc::new(Int32Array::from_iter_values(ids)) as ArrayRef,
                Arc::new(StringArray::from(texts)) as ArrayRef,
            ],
        )
        .unwrap()
    }

    fn params() -> ScalarIndexParams {
        ScalarIndexParams::for_builtin(BuiltinIndexType::MinHashLsh)
            .with_params(&serde_json::json!({"num_hashes": 32, "num_bands": 8}))
    }

    /// Rewrite a freshly built MinHash segment in the pre-migration row-id
    /// layout: `_rowid` replaces `_rowaddr`, stored addresses become row ids,
    /// and the file metadata is stamped at version 0. No historical MinHash
    /// fixture exists, so the v0 artifact is produced from a current segment.
    async fn rewrite_as_row_id_domain(
        dataset: &Dataset,
        segment: &IndexMetadata,
        enable_stable_row_ids: bool,
    ) -> IndexMetadata {
        let source = LanceIndexStore::from_dataset_for_existing(dataset, segment)
            .await
            .unwrap();
        let legacy_uuid = Uuid::new_v4();
        let legacy = LanceIndexStore::from_dataset_for_new(dataset, &legacy_uuid).unwrap();
        let mut files = Vec::new();
        for name in [BANDS_FILENAME, SIGNATURES_FILENAME] {
            let reader = source.open_index_file(name).await.unwrap();
            let batch = reader.read_range(0..reader.num_rows(), None).await.unwrap();
            let mut metadata = reader.schema().metadata.clone();
            metadata.insert("minhash_lsh_index_version".into(), "0".into());
            let old_schema = batch.schema();
            let fields = old_schema
                .fields()
                .iter()
                .map(|field| {
                    if field.name() == lance_core::ROW_ADDR {
                        Arc::new(field.as_ref().clone().with_name(lance_core::ROW_ID))
                    } else {
                        field.clone()
                    }
                })
                .collect::<Vec<_>>();
            let schema = Arc::new(Schema::new(fields));
            let mut columns = batch.columns().to_vec();
            if name == SIGNATURES_FILENAME && enable_stable_row_ids {
                let ids = batch[lance_core::ROW_ADDR].as_primitive::<UInt64Type>();
                columns[0] = Arc::new(UInt64Array::from_iter_values(
                    ids.values()
                        .iter()
                        .map(|address| (address >> 32) * 2 + (address & 0xffff_ffff)),
                ));
            }
            let mut writer = legacy.new_index_file(name, schema.clone()).await.unwrap();
            writer
                .write_record_batch(RecordBatch::try_new(schema, columns).unwrap())
                .await
                .unwrap();
            if name == BANDS_FILENAME {
                let key = "minhash_lsh_page_table_buffer";
                let buffer = reader
                    .read_global_buffer(metadata[key].parse().unwrap())
                    .await
                    .unwrap();
                let id = writer.add_global_buffer(buffer).await.unwrap();
                metadata.insert(key.into(), id.to_string());
            }
            files.push(writer.finish_with_metadata(metadata).await.unwrap());
        }
        IndexMetadata {
            uuid: legacy_uuid,
            index_version: 0,
            files: Some(index_files_to_table(files)),
            ..segment.clone()
        }
    }

    /// A non-stable-row-id table may hold a pre-migration v0 segment beside a
    /// current v1 segment for disjoint fragments: both store the same numbers,
    /// so the merge writes one v1 segment covering both. A stable-row-id table
    /// cannot, because the legacy segment's ids are not addresses.
    #[rstest::rstest]
    #[tokio::test]
    async fn test_merge_legacy_and_current_disjoint_segments(
        #[values(false, true)] enable_stable_row_ids: bool,
    ) {
        let dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch(0..4))], schema()),
            dir.as_str(),
            Some(WriteParams {
                max_rows_per_file: 2,
                enable_stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let mut fragment_ids = dataset
            .get_fragments()
            .iter()
            .map(|fragment| fragment.id() as u32)
            .collect::<Vec<_>>();
        fragment_ids.sort_unstable();
        assert_eq!(fragment_ids.len(), 2);
        let params = params();

        let legacy =
            CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::MinHashLsh, &params)
                .name(INDEX_NAME.into())
                .fragments(vec![fragment_ids[0]])
                .execute_uncommitted()
                .await
                .unwrap();
        let legacy = rewrite_as_row_id_domain(&dataset, &legacy, enable_stable_row_ids).await;
        dataset
            .commit_existing_index_segments(INDEX_NAME, "text", vec![legacy.clone()])
            .await
            .unwrap();

        let current =
            CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::MinHashLsh, &params)
                .name(INDEX_NAME.into())
                .replace(true)
                .fragments(vec![fragment_ids[1]])
                .execute_uncommitted()
                .await
                .unwrap();
        assert!(current.results_are_row_addrs());

        let merged = dataset
            .merge_existing_index_segments(vec![legacy, current])
            .await;
        if enable_stable_row_ids {
            let err = merged.unwrap_err();
            assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
            assert!(err.to_string().contains("cannot be merged"), "{err}");
            // The committed legacy segment still answers for its fragment.
            assert_eq!(
                search_text_ids(dataset.scan().fast_search(), row_text(0), 1).await,
                vec![0]
            );
            return;
        }

        let merged = merged.unwrap();
        assert_eq!(merged.index_version, MINHASH_LSH_INDEX_VERSION as i32);
        assert_eq!(
            merged
                .fragment_bitmap
                .as_ref()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            fragment_ids
        );
        dataset
            .commit_existing_index_segments(INDEX_NAME, "text", vec![merged])
            .await
            .unwrap();

        let reopened = Dataset::open(dir.as_str()).await.unwrap();
        for id in [0, 3] {
            assert_eq!(
                search_text_ids(reopened.scan().fast_search(), row_text(id), 1).await,
                vec![id]
            );
        }
    }

    async fn write(uri: &str, ids: std::ops::Range<i32>, rows_per_file: usize) -> Dataset {
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch(ids))], schema()),
            uri,
            Some(WriteParams {
                max_rows_per_file: rows_per_file,
                ..Default::default()
            }),
        )
        .await
        .unwrap()
    }

    async fn append(uri: &str, ids: std::ops::Range<i32>) -> Dataset {
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch(ids))], schema()),
            uri,
            Some(WriteParams {
                max_rows_per_file: 4,
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap()
    }

    async fn create_index_segments(dataset: &mut Dataset, fragments_per_segment: usize) {
        let fragments: Vec<_> = dataset.fragment_bitmap().iter().collect();
        let groups = fragments.chunks(fragments_per_segment);
        let mut staged = Vec::with_capacity(groups.len());
        for group in groups {
            staged.push(
                CreateIndexBuilder::new(dataset, &["text"], IndexType::MinHashLsh, &params())
                    .name(INDEX_NAME.into())
                    .fragments(group.to_vec())
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        dataset
            .commit_existing_index_segments(INDEX_NAME, "text", staged)
            .await
            .unwrap();
    }

    async fn search_ids(dataset: &Dataset, id: i32, limit: usize) -> Vec<i32> {
        search_text_ids(&mut dataset.scan(), row_text(id), limit).await
    }

    async fn search_text_ids(
        scan: &mut Scanner,
        text: impl Into<String>,
        limit: usize,
    ) -> Vec<i32> {
        scan.minhash_search(MinHashQuery::new(text, "text"))
            .unwrap()
            .limit(Some(limit as i64), None)
            .unwrap()
            .project(&["id"])
            .unwrap();
        let batch = scan.try_into_batch().await.unwrap();
        batch["id"].as_primitive::<Int32Type>().values().to_vec()
    }

    async fn explain(dataset: &Dataset) -> String {
        let mut scan = dataset.scan();
        scan.minhash_search(MinHashQuery::new(row_text(0), "text"))
            .unwrap()
            .limit(Some(1), None)
            .unwrap();
        scan.explain_plan(false).await.unwrap()
    }

    /// A search takes its hash parameters from the index, so it needs one that
    /// covers no live rows as much as one that covers them all.
    #[rstest]
    #[tokio::test]
    async fn test_search_with_index_that_covers_no_live_rows(
        #[values(false, true)] enable_stable_row_ids: bool,
    ) {
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch(0..0))], schema()),
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["text"],
                IndexType::MinHashLsh,
                Some(INDEX_NAME.into()),
                &params(),
                true,
            )
            .await
            .unwrap();
        assert!(search_ids(&dataset, 7, 1).await.is_empty());

        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(batch(0..20))], schema()),
                None,
            )
            .await
            .unwrap();
        assert_eq!(search_ids(&dataset, 7, 1).await, vec![7]);

        // The update moves every indexed row to a fragment the index does not cover.
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        let updated = UpdateBuilder::new(Arc::new(dataset))
            .set("text", "concat('updated ', text)")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset;
        let text = format!("updated {}", row_text(7));
        assert_eq!(search_text_ids(&mut updated.scan(), text, 1).await, vec![7]);
    }

    /// An index that covers no live rows answers only when no other index does.
    /// It scores every row on the fly, and `fast_search` gets nothing from it.
    #[tokio::test]
    async fn test_search_prefers_index_that_covers_live_rows() {
        let mut dataset = write("memory://", 0..0, 4).await;
        for (name, rows) in [("unused", 0..20), (INDEX_NAME, 20..24)] {
            dataset
                .create_index(
                    &["text"],
                    IndexType::MinHashLsh,
                    Some(name.into()),
                    &params(),
                    true,
                )
                .await
                .unwrap();
            dataset
                .append(
                    RecordBatchIterator::new(vec![Ok(batch(rows))], schema()),
                    None,
                )
                .await
                .unwrap();
        }

        let plan = explain(&dataset).await;
        assert!(plan.contains("MinHashSearch: column=text"), "{plan}");
        assert_eq!(search_ids(&dataset, 7, 1).await, vec![7]);
        assert_eq!(search_ids(&dataset, 22, 1).await, vec![22]);
        assert_eq!(
            search_text_ids(dataset.scan().fast_search(), row_text(7), 1).await,
            vec![7]
        );
    }

    #[tokio::test]
    async fn test_distributed_segments_commit_merge_and_query() {
        let mut dataset = write("memory://", 0..12, 4).await;
        let fragments = dataset.get_fragments();
        assert_eq!(fragments.len(), 3);

        let mut staged = Vec::with_capacity(fragments.len());
        for fragment in &fragments {
            staged.push(
                CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::MinHashLsh, &params())
                    .name(INDEX_NAME.to_string())
                    .fragments(vec![fragment.id() as u32])
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        dataset
            .commit_existing_index_segments(INDEX_NAME, "text", staged.clone())
            .await
            .unwrap();
        assert_eq!(
            dataset
                .load_indices_by_name(INDEX_NAME)
                .await
                .unwrap()
                .len(),
            3
        );
        assert!(explain(&dataset).await.contains("segments=3"));
        for id in [0, 5, 11] {
            assert_eq!(search_ids(&dataset, id, 1).await, vec![id]);
        }
        let neighbors = search_ids(&dataset, 5, 12).await;
        assert_eq!(neighbors[0], 5);
        assert!(
            neighbors.len() > 1,
            "cluster rows must be candidates: {neighbors:?}"
        );

        // A segment built with different parameters cannot join the index
        let drifted_params = ScalarIndexParams::for_builtin(BuiltinIndexType::MinHashLsh)
            .with_params(&serde_json::json!({"num_hashes": 32, "num_bands": 8, "shingle_size": 4}));
        let drifted = CreateIndexBuilder::new(
            &mut dataset,
            &["text"],
            IndexType::MinHashLsh,
            &drifted_params,
        )
        .name(INDEX_NAME.to_string())
        .replace(true)
        .fragments(vec![fragments[1].id() as u32])
        .execute_uncommitted()
        .await
        .unwrap();
        let err = dataset
            .commit_existing_index_segments(INDEX_NAME, "text", vec![drifted])
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        assert!(err.to_string().contains("identical parameters"), "{err}");
        // Merging the committed segments yields one segment with the same answers
        let merged = dataset
            .merge_existing_index_segments(staged.clone())
            .await
            .unwrap();
        assert_eq!(
            merged.fragment_bitmap.as_ref().unwrap(),
            dataset.fragment_bitmap().as_ref()
        );
        assert!(
            merged
                .index_details
                .as_ref()
                .unwrap()
                .type_url
                .ends_with("MinHashLshIndexDetails")
        );
        dataset
            .commit_existing_index_segments(INDEX_NAME, "text", vec![merged])
            .await
            .unwrap();
        assert_eq!(
            dataset
                .load_indices_by_name(INDEX_NAME)
                .await
                .unwrap()
                .len(),
            1
        );
        assert!(explain(&dataset).await.contains("segments=1"));
        assert_eq!(search_ids(&dataset, 5, 12).await, neighbors);
        dataset.prewarm_index(INDEX_NAME).await.unwrap();
        assert_eq!(search_ids(&dataset, 11, 1).await, vec![11]);
    }

    #[tokio::test]
    async fn test_optimize_appends_delta_then_merges() {
        let test_dir = TempStrDir::default();
        let uri = test_dir.as_str();
        let mut dataset = write(uri, 0..4, 4).await;
        dataset
            .create_index(
                &["text"],
                IndexType::MinHashLsh,
                Some(INDEX_NAME.into()),
                &params(),
                true,
            )
            .await
            .unwrap();

        // append(): the new fragment gets its own delta segment
        let mut dataset = append(uri, 4..8).await;
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        let dataset = DatasetBuilder::from_uri(uri).load().await.unwrap();
        assert_eq!(
            dataset
                .load_indices_by_name(INDEX_NAME)
                .await
                .unwrap()
                .len(),
            2
        );
        assert_eq!(search_ids(&dataset, 6, 1).await, vec![6]);
        assert_eq!(search_ids(&dataset, 1, 1).await, vec![1]);

        // Default optimize merges the newest segment with the next fragment
        // and drops the deleted row from the rewritten signatures.
        let _ = dataset;
        let mut dataset = append(uri, 8..12).await;
        dataset.delete("id = 5").await.unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        let dataset = DatasetBuilder::from_uri(uri).load().await.unwrap();
        let segments = dataset.load_indices_by_name(INDEX_NAME).await.unwrap();
        assert_eq!(segments.len(), 2);
        let merged = segments
            .iter()
            .find(|segment| segment.fragment_bitmap.as_ref().unwrap().len() == 2)
            .unwrap();
        let index = dataset
            .open_scalar_index("text", &merged.uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let index = index.as_any().downcast_ref::<MinHashLshIndex>().unwrap();
        assert_eq!(index.num_docs(), 7);
        for id in [1, 6, 10] {
            assert_eq!(search_ids(&dataset, id, 1).await, vec![id]);
        }

        // Merging every segment produces one segment from the stored signatures.
        let mut dataset = dataset;
        dataset
            .optimize_indices(&OptimizeOptions::merge(2))
            .await
            .unwrap();
        let dataset = DatasetBuilder::from_uri(uri).load().await.unwrap();
        assert_eq!(
            dataset
                .load_indices_by_name(INDEX_NAME)
                .await
                .unwrap()
                .len(),
            1
        );
        for id in [1, 6, 10] {
            assert_eq!(search_ids(&dataset, id, 1).await, vec![id]);
        }
        assert_eq!(dataset.count_rows(None).await.unwrap(), 11);
    }

    #[rstest]
    #[case::one_build(8, 8, None, 1, 1)]
    #[case::parallel_builds(8, 4, None, 2, 1)]
    #[case::bounded_segments(8, 4, Some(8), 2, 2)]
    #[case::merge_only(0, 4, None, 0, 1)]
    #[tokio::test]
    async fn test_bounded_optimize_reuses_signatures(
        #[case] added: i32,
        #[case] task_limit: u64,
        #[case] segment_limit: Option<u64>,
        #[case] task_count: usize,
        #[case] segment_count: usize,
    ) {
        let dir = TempStrDir::default();
        let mut dataset = write(dir.as_str(), 0..8, 4).await;
        create_index_segments(&mut dataset, 1).await;
        dataset.delete("id = 1").await.unwrap();
        let old_files: Vec<_> = dataset
            .fragments()
            .iter()
            .flat_map(|fragment| fragment.files.iter().map(|file| file.path.clone()))
            .collect();

        if added > 0 {
            dataset = append(dir.as_str(), 8..8 + added).await;
        }

        let options = OptimizeOptions::merge(2)
            .max_rows_per_task(Some(task_limit))
            .max_rows_per_segment(segment_limit);
        dataset.table_state.storage.io_stats_incremental();
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert_eq!(plan.tasks.len(), task_count);
        assert_eq!(plan.merges.len(), segment_count);
        assert_eq!(
            plan.tasks
                .iter()
                .map(|task| task.old_segments.len())
                .sum::<usize>(),
            if task_count == 1 { 2 } else { 0 }
        );

        let built: Vec<_> = try_join_all(plan.tasks.iter().map(|task| task.execute(&dataset)))
            .await
            .unwrap()
            .into_iter()
            .flatten()
            .collect();
        let merged = try_join_all(
            plan.merges
                .iter()
                .map(|merge| merge.execute(&dataset, &built)),
        )
        .await
        .unwrap()
        .into_iter()
        .flatten()
        .collect();
        commit_optimize_indices(&mut dataset, merged, &options)
            .await
            .unwrap();
        let rescan = dataset
            .table_state
            .storage
            .io_stats_incremental()
            .requests
            .into_iter()
            .find(|request| {
                old_files
                    .iter()
                    .any(|file| request.path.as_ref().ends_with(file))
            });
        assert!(rescan.is_none(), "old data was rescanned: {rescan:?}");

        let segments = dataset.load_indices_by_name(INDEX_NAME).await.unwrap();
        assert_eq!(segments.len(), segment_count);
        assert_eq!(
            segments
                .iter()
                .flat_map(|segment| segment.fragment_bitmap.as_ref().unwrap().iter())
                .collect::<RoaringBitmap>(),
            **dataset.fragment_bitmap()
        );
        for id in (0..8 + added).filter(|&id| id != 1) {
            assert_eq!(
                search_text_ids(dataset.scan().fast_search(), row_text(id), 1).await,
                vec![id]
            );
        }
        let hits = search_text_ids(dataset.scan().fast_search(), row_text(1), 16).await;
        assert!(!hits.contains(&1), "{hits:?}");
    }

    #[tokio::test]
    async fn test_bounded_optimize_filters_stable_row_id_updates() {
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch(0..8))], schema()),
            "memory://",
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 4,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        dataset
            .create_index(
                &["text"],
                IndexType::MinHashLsh,
                Some(INDEX_NAME.into()),
                &params(),
                true,
            )
            .await
            .unwrap();
        let replacement = "fresh asparagus jicama kohlrabi arugula";
        let mut dataset = UpdateBuilder::new(Arc::new(dataset))
            .update_where("id = 1")
            .unwrap()
            .set("text", &format!("'{replacement}'"))
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset
            .as_ref()
            .clone();
        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(batch(8..9))], schema()),
                None,
            )
            .await
            .unwrap();
        let options = OptimizeOptions::merge(1).max_rows_per_task(Some(1));
        let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
        assert_eq!(plan.tasks.len(), 2);
        assert_eq!(plan.merges[0].old_segments.len(), 1);
        dataset.optimize_indices(&options).await.unwrap();

        assert_eq!(
            search_text_ids(dataset.scan().fast_search(), replacement, 1).await,
            vec![1]
        );
        let hits = search_text_ids(dataset.scan().fast_search(), row_text(1), 9).await;
        assert!(!hits.contains(&1), "found a stale signature: {hits:?}");
        assert_eq!(
            search_text_ids(dataset.scan().fast_search(), row_text(8), 1).await,
            vec![8]
        );
    }

    #[rstest]
    #[case::unbounded(false)]
    #[case::bounded(true)]
    #[tokio::test]
    async fn test_deferred_compaction_survives_merge_and_optimize(#[case] bounded: bool) {
        // A deferred compaction leaves the stored row ids in the old fragments;
        // merges and updates must remap them the way queries do, otherwise the
        // rebuilt segment claims the compacted fragment without its rows.
        let test_dir = TempStrDir::default();
        let uri = test_dir.as_str();
        let mut dataset = write(uri, 0..6, 2).await;
        dataset
            .create_index(
                &["text"],
                IndexType::MinHashLsh,
                Some(INDEX_NAME.into()),
                &params(),
                true,
            )
            .await
            .unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 10,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        let mut dataset = DatasetBuilder::from_uri(uri).load().await.unwrap();
        let segments = dataset.load_indices_by_name(INDEX_NAME).await.unwrap();
        let old_uuid = segments[0].uuid;
        if !bounded {
            // An explicit merge of the deferred segment
            let merged = dataset
                .merge_existing_index_segments(segments)
                .await
                .unwrap();
            dataset
                .commit_existing_index_segments(INDEX_NAME, "text", vec![merged])
                .await
                .unwrap();
            for id in 0..6 {
                assert_eq!(search_ids(&dataset, id, 1).await, vec![id]);
            }
        }

        let append_end = if bounded { 14 } else { 7 };
        let mut dataset = append(uri, 6..append_end).await;
        let options = if bounded {
            assert!(
                dataset
                    .open_frag_reuse_index(&NoOpMetricsCollector)
                    .await
                    .unwrap()
                    .is_some()
            );
            let options = OptimizeOptions::default()
                .max_rows_per_task(Some(4))
                .max_rows_per_segment(Some(4));
            let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
            // The compacted fragment is indivisible. The two appended
            // fragments and the old owner must all participate.
            assert_eq!(plan.tasks.len(), 3);
            assert!(plan.tasks.iter().all(|task| task.rebuild
                && task.fragments.len() == 1
                && task.old_segments.is_empty()));
            assert_eq!(plan.merges.len(), 3);
            assert!(
                plan.merges
                    .iter()
                    .all(|merge| merge.old_segments.is_empty() && merge.replaces == [old_uuid])
            );
            options
        } else {
            // An append followed by the default optimize updates the segment
            OptimizeOptions::default()
        };
        dataset.optimize_indices(&options).await.unwrap();
        let segments = dataset.load_indices_by_name(INDEX_NAME).await.unwrap();
        assert_eq!(segments.len(), if bounded { 3 } else { 1 });
        if bounded {
            assert!(segments.iter().all(|segment| segment.uuid != old_uuid));
        }
        assert_eq!(
            segments
                .iter()
                .flat_map(|segment| segment.fragment_bitmap.as_ref().unwrap().iter())
                .collect::<RoaringBitmap>(),
            **dataset.fragment_bitmap()
        );
        for id in 0..append_end {
            let mut scan = dataset.scan();
            if bounded {
                scan.fast_search();
            }
            assert_eq!(search_text_ids(&mut scan, row_text(id), 1).await, vec![id]);
        }
    }

    #[rstest]
    #[case::deferred_compaction(false)]
    #[case::shallow_clone(true)]
    #[tokio::test]
    async fn test_single_task_optimize_reuses_signatures_after_relocation(
        #[case] shallow_clone: bool,
    ) {
        let dir = TempStrDir::default();
        let mut dataset = write(&format!("{}/source", dir.as_str()), 0..8, 2).await;
        create_index_segments(&mut dataset, 2).await;
        dataset.delete("id = 1").await.unwrap();

        if shallow_clone {
            dataset = dataset
                .shallow_clone(
                    &format!("{}/clone", dir.as_str()),
                    dataset.version_id(),
                    None,
                )
                .await
                .unwrap();
        } else {
            compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: 4,
                    defer_index_remap: true,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
        }

        let sources = dataset.load_indices_by_name(INDEX_NAME).await.unwrap();
        assert_eq!(sources.len(), 2);
        if shallow_clone {
            assert!(sources.iter().all(|source| source.base_id.is_some()));
        } else {
            let remap = dataset
                .open_frag_reuse_index(&NoOpMetricsCollector)
                .await
                .unwrap()
                .unwrap();
            assert!(fragment_reuse_affects_segments(&remap, sources.iter()));
        }

        let data_files: Vec<_> = dataset
            .fragments()
            .iter()
            .flat_map(|fragment| fragment.files.iter().map(|file| file.path.clone()))
            .collect();
        // For a shallow clone the data files are read through the base store.
        let data_store = dataset
            .storage(dataset.fragments()[0].files[0].base_id)
            .await
            .unwrap();
        data_store.io_stats_incremental();
        dataset
            .optimize_indices(&OptimizeOptions::merge(2))
            .await
            .unwrap();
        let requests = data_store.io_stats_incremental().requests;
        let rescan = requests.iter().find(|request| {
            data_files
                .iter()
                .any(|file| request.path.as_ref().ends_with(file))
        });
        assert!(rescan.is_none(), "old text was rescanned: {rescan:?}");

        let segments = dataset.load_indices_by_name(INDEX_NAME).await.unwrap();
        assert_eq!(segments.len(), 1);
        assert!(segments[0].base_id.is_none());
        assert_eq!(
            segments[0].fragment_bitmap.as_ref(),
            Some(dataset.fragment_bitmap().as_ref())
        );
        for id in (0..8).filter(|&id| id != 1) {
            assert_eq!(
                search_text_ids(dataset.scan().fast_search(), row_text(id), 1).await,
                vec![id]
            );
        }
        let hits = search_text_ids(dataset.scan().fast_search(), row_text(1), 8).await;
        assert!(!hits.contains(&1), "{hits:?}");
    }

    #[tokio::test]
    async fn test_compaction_remaps_index() {
        let test_dir = TempStrDir::default();
        let uri = test_dir.as_str();
        let mut dataset = write(uri, 0..6, 2).await;
        assert_eq!(dataset.get_fragments().len(), 3);
        dataset
            .create_index(
                &["text"],
                IndexType::MinHashLsh,
                Some(INDEX_NAME.into()),
                &params(),
                true,
            )
            .await
            .unwrap();
        dataset.delete("id = 2").await.unwrap();

        let metrics = compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 10,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert!(metrics.fragments_removed > 0 && metrics.fragments_added > 0);
        let dataset = DatasetBuilder::from_uri(uri).load().await.unwrap();
        assert_eq!(dataset.get_fragments().len(), 1);
        let segments = dataset.load_indices_by_name(INDEX_NAME).await.unwrap();
        assert_eq!(segments.len(), 1);
        assert_eq!(
            segments[0].fragment_bitmap.as_ref().unwrap(),
            dataset.fragment_bitmap().as_ref()
        );
        for id in [0, 3, 5] {
            assert_eq!(search_ids(&dataset, id, 1).await, vec![id]);
        }
        let neighbors = search_ids(&dataset, 2, 6).await;
        assert!(
            !neighbors.contains(&2),
            "deleted row must stay gone: {neighbors:?}"
        );
    }

    #[rstest]
    #[case::canonical(None)]
    #[case::mixed_case(Some("/LANCE.INDEX.PB.minhashlshindexdetails"))]
    #[tokio::test]
    async fn test_stable_row_ids_preserve_minhash_through_merge_and_compaction(
        #[case] alias: Option<&str>,
    ) {
        let dir = TempStrDir::default();
        let uri = dir.as_str();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch(0..4))], schema()),
            uri,
            Some(WriteParams {
                max_rows_per_file: 2,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        create_index_segments(&mut dataset, 1).await;
        let mut segments = dataset.load_indices_by_name(INDEX_NAME).await.unwrap();
        assert_eq!(segments.len(), 2);
        if let Some(alias) = alias {
            for segment in &mut segments {
                Arc::make_mut(segment.index_details.as_mut().unwrap()).type_url = alias.into();
            }
            dataset
                .commit_existing_index_segments(INDEX_NAME, "text", segments)
                .await
                .unwrap();
        }

        let mut dataset = DatasetBuilder::from_uri(uri).load().await.unwrap();
        assert_eq!(search_ids(&dataset, 2, 1).await, vec![2]);
        let segments = dataset.load_indices_by_name(INDEX_NAME).await.unwrap();
        let mut merged = dataset
            .merge_existing_index_segments(segments)
            .await
            .unwrap();
        assert_eq!(merged.index_version, MINHASH_LSH_INDEX_VERSION as i32);
        if let Some(alias) = alias {
            Arc::make_mut(merged.index_details.as_mut().unwrap()).type_url = alias.into();
        }
        let before_rewrite = merged.uuid;
        dataset
            .commit_existing_index_segments(INDEX_NAME, "text", vec![merged])
            .await
            .unwrap();
        let mut dataset = DatasetBuilder::from_uri(uri).load().await.unwrap();
        assert_eq!(search_ids(&dataset, 2, 1).await, vec![2]);
        let metrics = compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 10,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(metrics.fragments_removed, 2);
        assert_eq!(metrics.fragments_added, 1);

        let dataset = DatasetBuilder::from_uri(uri).load().await.unwrap();
        assert_eq!(
            dataset.fragment_bitmap().iter().collect::<Vec<_>>(),
            vec![2]
        );
        for detailed in [false, true] {
            let stats = dataset
                .index_scan_statistics(
                    INDEX_NAME,
                    IndexScanStatisticsOptions::default().with_segment_stats(detailed),
                )
                .await
                .unwrap();
            assert_eq!(stats.segments.len(), 1);
            assert_ne!(stats.segments[0].uuid, before_rewrite);
            assert_eq!(
                stats.segments[0].covered_fragment_ids.as_ref(),
                Some(dataset.fragment_bitmap().as_ref()),
            );
            let coverage = stats.coverage.unwrap();
            assert_eq!(coverage.covered_fragment_live_rows, Some(4));
            assert_eq!(coverage.uncovered_fragment_live_rows, Some(0));
        }
        let mut scan = dataset.scan();
        let full_scan = scan
            .filter("id = 2")
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(
            search_text_ids(dataset.scan().fast_search(), row_text(2), 1).await,
            full_scan["id"]
                .as_primitive::<Int32Type>()
                .values()
                .to_vec(),
        );
    }

    /// A merge always writes the current (row-address-domain) layout and
    /// copies each source's stored identifiers as-is. A segment persisted
    /// before that move stores row ids: on a stable-row-id dataset they differ
    /// from addresses, so merging it must be refused rather than corrupt every
    /// id; without stable row ids they coincide, so the merge succeeds and
    /// upgrades the segment to the current version. Build such a segment by
    /// hand -- the only way a real segment this old would still exist.
    #[rstest::rstest]
    #[tokio::test]
    async fn test_merge_legacy_row_id_domain_segment(
        #[values(false, true)] enable_stable_row_ids: bool,
    ) {
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch(0..6))], schema()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 2,
                enable_stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let segment =
            CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::MinHashLsh, &params())
                .name(INDEX_NAME.into())
                .execute_uncommitted()
                .await
                .unwrap();
        let legacy_segment =
            rewrite_as_row_id_domain(&dataset, &segment, enable_stable_row_ids).await;
        let legacy_uuid = legacy_segment.uuid;
        dataset
            .commit_existing_index_segments(INDEX_NAME, "text", vec![legacy_segment])
            .await
            .unwrap();

        // The legacy segment is still readable on its own.
        let before = search_ids(&dataset, 2, 6).await;
        assert!(before.contains(&2), "before merge: {before:?}");

        let segments = dataset.load_indices_by_name(INDEX_NAME).await.unwrap();
        let merged = dataset.merge_existing_index_segments(segments).await;
        if enable_stable_row_ids {
            // Merging must be refused outright, not silently corrupt the ids.
            let err = merged.unwrap_err();
            assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
            assert!(err.to_string().contains("cannot be merged"), "{err}");
        } else {
            let merged = merged.unwrap();
            assert_eq!(merged.index_version, MINHASH_LSH_INDEX_VERSION as i32);
            dataset
                .commit_existing_index_segments(INDEX_NAME, "text", vec![merged])
                .await
                .unwrap();
        }

        // Either way the index still answers correctly.
        assert_eq!(search_ids(&dataset, 2, 6).await, before);

        if enable_stable_row_ids {
            dataset
                .append(
                    RecordBatchIterator::new(vec![Ok(batch(6..8))], schema()),
                    Some(WriteParams {
                        max_rows_per_file: 1,
                        ..Default::default()
                    }),
                )
                .await
                .unwrap();
            let options = OptimizeOptions::merge(1).max_rows_per_task(Some(1));
            let plan = plan_optimize_indices(&dataset, &options).await.unwrap();
            assert_eq!(plan.tasks.len(), 5);
            assert!(
                plan.tasks
                    .iter()
                    .all(|t| t.rebuild && t.fragments.len() == 1)
            );
            assert_eq!(plan.merges[0].replaces, [legacy_uuid]);

            dataset.optimize_indices(&options).await.unwrap();
            let segments = dataset.load_indices_by_name(INDEX_NAME).await.unwrap();
            assert_eq!(segments.len(), 1);
            assert_eq!(segments[0].index_version, MINHASH_LSH_INDEX_VERSION as i32);
            for id in 0..8 {
                assert_eq!(
                    search_text_ids(dataset.scan().fast_search(), row_text(id), 1).await,
                    vec![id]
                );
            }
        }
    }

    /// Declared-vs-physical version mismatch on MinHash LSH must fail closed across
    /// cold open, warm-cache reuse (no cross-version cache poisoning), rebind, and merge.
    #[tokio::test]
    async fn test_minhash_declared_vs_physical_mismatch_cold_warm_rebind_and_merge() {
        use lance_index::metrics::NoOpMetricsCollector;

        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch(0..6))], schema()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 2,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let v1_segment =
            CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::MinHashLsh, &params())
                .name(INDEX_NAME.into())
                .execute_uncommitted()
                .await
                .unwrap();
        let v0_physical = rewrite_as_row_id_domain(&dataset, &v1_segment, true).await;

        // 1. Open valid v0 segment first to populate the index cache, then attempt to open
        //    the same UUID with declared `index_version = 1` -> must NOT reuse warm v0 entry;
        //    must fail closed with `Error::CorruptFile`.
        let valid_v0 = crate::index::scalar::open_scalar_index(
            &dataset,
            "text",
            &v0_physical,
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
        assert!(!valid_v0.results_are_row_addresses());

        let mut forged_v1 = v0_physical.clone();
        forged_v1.index_version = MINHASH_LSH_INDEX_VERSION as i32;
        let err = crate::index::scalar::open_scalar_index(
            &dataset,
            "text",
            &forged_v1,
            &NoOpMetricsCollector,
        )
        .await
        .err()
        .unwrap();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err}");

        // 2. Cold open on forged v1 (clear cache) also fails closed with CorruptFile.
        dataset.index_cache.clear().await;
        let err = crate::index::scalar::open_scalar_index(
            &dataset,
            "text",
            &forged_v1,
            &NoOpMetricsCollector,
        )
        .await
        .err()
        .unwrap();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err}");

        // 3. Merging a forged v1 segment (physical v0) on SRID fails closed with CorruptFile.
        dataset
            .commit_existing_index_segments(INDEX_NAME, "text", vec![forged_v1])
            .await
            .unwrap();
        let segs = dataset.load_indices_by_name(INDEX_NAME).await.unwrap();
        let merge_err = dataset
            .merge_existing_index_segments(segs)
            .await
            .unwrap_err();
        assert!(
            matches!(merge_err, Error::CorruptFile { .. }),
            "{merge_err}"
        );

        // 4. Opposite direction: physical v1 declared as v0 also fails closed.
        let mut forged_v0 = v1_segment.clone();
        forged_v0.index_version = 0;
        let err = crate::index::scalar::open_scalar_index(
            &dataset,
            "text",
            &forged_v0,
            &NoOpMetricsCollector,
        )
        .await
        .err()
        .unwrap();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err}");
    }

    /// MinHash segments whose derived coverage is empty (e.g. partial tagged partition
    /// provenance) must stay discoverable for hashing parameters so queries fall back cleanly
    /// to flat search without opening the empty segment, while stored-empty withdrawn segments
    /// remain excluded.
    #[tokio::test]
    async fn test_minhash_zero_derived_coverage_flat_fallback_and_withdrawn_segments() {
        use crate::index::frag_reuse::frag_reuse_entry_appending;
        use crate::index::frag_reuse_reader::tests::prepare_partition;
        use lance_table::transaction::{Operation, RewriteGroup, Transaction};

        let dir = TempStrDir::default();
        let uri = dir.as_str();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch(0..4))], schema()),
            uri,
            Some(WriteParams {
                max_rows_per_file: 2,
                enable_stable_row_ids: false,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        // Index ONLY fragment 0 (leaving fragment 1 unindexed).
        let seg0 =
            CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::MinHashLsh, &params())
                .name(INDEX_NAME.into())
                .fragments(vec![0])
                .execute_uncommitted()
                .await
                .unwrap();
        dataset
            .commit_existing_index_segments(INDEX_NAME, "text", vec![seg0.clone()])
            .await
            .unwrap();

        // StablePartition {0, 1} into {10, 11}: seg0 only covers half the partition, so its
        // derived live coverage is empty, yet its stored bitmap `{0}` is non-empty.
        dataset
            .apply_commit(
                Transaction::new(
                    dataset.manifest.version,
                    Operation::ReserveFragments { num_fragments: 20 },
                    None,
                ),
                &Default::default(),
                &Default::default(),
            )
            .await
            .unwrap();
        let old_fragments = dataset.fragments().to_vec();
        let (transition, new_fragments) = prepare_partition(&dataset, &[0, 1], 10).await;
        let fri = frag_reuse_entry_appending(&dataset, vec![transition])
            .await
            .unwrap();
        let read_version = dataset.manifest.version;
        dataset = crate::dataset::write::CommitBuilder::new(Arc::new(dataset))
            .execute(Transaction::new(
                read_version,
                Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments,
                        new_fragments,
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index: Some(fri),
                },
                None,
            ))
            .await
            .unwrap();

        // 1. All-empty derived coverage: index metadata is still retained (for params),
        //    plan falls back cleanly to flat search (no MinHashSearchExec), and results match.
        let loaded = dataset.load_indices_by_name(INDEX_NAME).await.unwrap();
        assert_eq!(loaded.len(), 1);
        assert!(loaded[0].fragment_bitmap.as_ref().unwrap().is_empty());
        let plan = explain(&dataset).await;
        assert!(!plan.contains("MinHashSearch"), "{plan}");
        assert_eq!(search_ids(&dataset, 2, 1).await, vec![2]);

        // 2. Mixed live + empty segments: append fragment 20 and index it; MinHashSearchExec
        //    opens only the live segment and flat-scans the uncovered destinations.
        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(batch(4..6))], schema()),
                Some(WriteParams {
                    max_rows_per_file: 2,
                    enable_stable_row_ids: false,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        let appended = dataset
            .fragments()
            .iter()
            .map(|f| f.id as u32)
            .max()
            .unwrap();
        let seg_live =
            CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::MinHashLsh, &params())
                .name(INDEX_NAME.into())
                .fragments(vec![appended])
                .replace(true)
                .execute_uncommitted()
                .await
                .unwrap();
        dataset
            .commit_existing_index_segments(INDEX_NAME, "text", vec![seg_live])
            .await
            .unwrap();
        let plan = explain(&dataset).await;
        assert!(plan.contains("MinHashSearch"), "{plan}");
        assert_eq!(search_ids(&dataset, 5, 1).await, vec![5]);
        assert_eq!(search_ids(&dataset, 2, 1).await, vec![2]);

        // 3. Stored-empty withdrawn segment is NOT advertised in the query listing,
        //    yet when it is the only segment left under a tagged history, flat search
        //    still recovers hashing parameters without opening its stale signatures.
        let mut withdrawn = seg0.clone();
        withdrawn.uuid = Uuid::new_v4();
        withdrawn.fragment_bitmap = Some(RoaringBitmap::new());
        dataset
            .commit_existing_index_segments(INDEX_NAME, "text", vec![withdrawn.clone()])
            .await
            .unwrap();
        assert!(
            dataset
                .load_indices_by_name(INDEX_NAME)
                .await
                .unwrap()
                .iter()
                .all(|s| s.uuid != withdrawn.uuid)
        );

        let existing: Vec<_> = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap()
            .iter()
            .filter(|idx| idx.name == INDEX_NAME)
            .cloned()
            .collect();
        let mut withdrawn_meta = withdrawn;
        withdrawn_meta.uuid = Uuid::new_v4();
        withdrawn_meta.fragment_bitmap = Some(RoaringBitmap::new());
        let read_version = dataset.manifest.version;
        dataset = crate::dataset::write::CommitBuilder::new(Arc::new(dataset))
            .execute(Transaction::new(
                read_version,
                Operation::CreateIndex {
                    new_indices: vec![withdrawn_meta],
                    removed_indices: existing,
                },
                None,
            ))
            .await
            .unwrap();
        assert!(
            dataset
                .load_indices_by_name(INDEX_NAME)
                .await
                .unwrap()
                .is_empty()
        );
        let plan = explain(&dataset).await;
        assert!(!plan.contains("MinHashSearch"), "{plan}");
        assert_eq!(search_ids(&dataset, 2, 1).await, vec![2]);
    }

    /// Mismatched MinHash hashing parameters across zero-derived-coverage, mixed
    /// live + zero-derived-coverage, or withdrawn segments must fail closed instead
    /// of silently running flat search or mixing parameters across branches.
    #[tokio::test]
    async fn test_minhash_mismatched_params_rejected_across_empty_mixed_and_withdrawn_segments() {
        use crate::index::frag_reuse::frag_reuse_entry_appending;
        use crate::index::frag_reuse_reader::tests::prepare_partition;
        use lance_table::transaction::{Operation, RewriteGroup, Transaction};

        let alt_params = || {
            ScalarIndexParams::for_builtin(BuiltinIndexType::MinHashLsh)
                .with_params(&serde_json::json!({"num_hashes": 16, "num_bands": 4}))
        };

        let dir = TempStrDir::default();
        let uri = dir.as_str();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch(0..6))], schema()),
            uri,
            Some(WriteParams {
                max_rows_per_file: 2,
                enable_stable_row_ids: false,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        // Build two segments with different hashing parameters over fragments 0 and 1
        // (leaving fragment 2 unindexed so partitioning {0, 1, 2} yields empty derived
        // coverage for both).
        let seg_p1 =
            CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::MinHashLsh, &params())
                .name(INDEX_NAME.into())
                .fragments(vec![0])
                .execute_uncommitted()
                .await
                .unwrap();
        let seg_p2 = CreateIndexBuilder::new(
            &mut dataset,
            &["text"],
            IndexType::MinHashLsh,
            &alt_params(),
        )
        .name(INDEX_NAME.into())
        .fragments(vec![1])
        .execute_uncommitted()
        .await
        .unwrap();

        // Install a tagged StablePartition over {0, 1, 2} -> {10, 11}.
        dataset
            .apply_commit(
                Transaction::new(
                    dataset.manifest.version,
                    Operation::ReserveFragments { num_fragments: 20 },
                    None,
                ),
                &Default::default(),
                &Default::default(),
            )
            .await
            .unwrap();
        let old_fragments = dataset.fragments().to_vec();
        let (transition, new_fragments) = prepare_partition(&dataset, &[0, 1, 2], 10).await;
        let fri = frag_reuse_entry_appending(&dataset, vec![transition])
            .await
            .unwrap();
        let read_version = dataset.manifest.version;
        dataset = crate::dataset::write::CommitBuilder::new(Arc::new(dataset))
            .execute(Transaction::new(
                read_version,
                Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments,
                        new_fragments,
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index: Some(fri),
                },
                None,
            ))
            .await
            .unwrap();

        let replace_segments = |ds: Dataset, new_segments: Vec<IndexMetadata>| async move {
            let existing: Vec<_> = crate::index::loading::load_all_indices(&ds)
                .await
                .unwrap()
                .iter()
                .filter(|idx| idx.name == INDEX_NAME)
                .cloned()
                .collect();
            let read_version = ds.manifest.version;
            crate::dataset::write::CommitBuilder::new(Arc::new(ds))
                .execute(Transaction::new(
                    read_version,
                    Operation::CreateIndex {
                        new_indices: new_segments,
                        removed_indices: existing,
                    },
                    None,
                ))
                .await
                .unwrap()
        };

        let try_search = |ds: &Dataset| {
            let ds = ds.clone();
            async move {
                let mut scan = ds.scan();
                scan.minhash_search(MinHashQuery::new(row_text(2), "text"))
                    .unwrap()
                    .limit(Some(1), None)
                    .unwrap()
                    .project(&["id"])
                    .unwrap();
                scan.try_into_batch().await
            }
        };

        // (a) Multiple zero-derived-coverage segments with mismatched params must fail closed.
        dataset = replace_segments(dataset, vec![seg_p1.clone(), seg_p2.clone()]).await;
        let err = try_search(&dataset).await.unwrap_err();
        assert!(matches!(err, crate::Error::InvalidInput { .. }), "{err}");
        assert!(
            err.to_string().contains("must share identical parameters"),
            "{err}"
        );

        // (b) Mixed live + zero-derived-coverage segments with mismatched params must fail closed.
        let seg_live_p2 = CreateIndexBuilder::new(
            &mut dataset,
            &["text"],
            IndexType::MinHashLsh,
            &alt_params(),
        )
        .name(INDEX_NAME.into())
        .fragments(vec![10])
        .replace(true)
        .execute_uncommitted()
        .await
        .unwrap();
        dataset = replace_segments(dataset, vec![seg_p1.clone(), seg_live_p2]).await;
        let err = try_search(&dataset).await.unwrap_err();
        assert!(matches!(err, crate::Error::InvalidInput { .. }), "{err}");
        assert!(
            err.to_string().contains("must share identical parameters"),
            "{err}"
        );

        // (c) Multiple withdrawn (stored-empty) segments with mismatched params must fail closed.
        let mut withdrawn_p1 = seg_p1.clone();
        withdrawn_p1.uuid = Uuid::new_v4();
        withdrawn_p1.fragment_bitmap = Some(RoaringBitmap::new());
        let mut withdrawn_p2 = seg_p2.clone();
        withdrawn_p2.uuid = Uuid::new_v4();
        withdrawn_p2.fragment_bitmap = Some(RoaringBitmap::new());
        dataset = replace_segments(dataset, vec![withdrawn_p1.clone(), withdrawn_p2]).await;
        let err = try_search(&dataset).await.unwrap_err();
        assert!(matches!(err, crate::Error::InvalidInput { .. }), "{err}");
        assert!(
            err.to_string().contains("must share identical parameters"),
            "{err}"
        );

        // (d) Withdrawn segment paired with an unusable sibling of the same logical index
        //     must fail closed instead of falling back to flat search with the withdrawn params.
        let mut unusable_sibling = seg_p1.clone();
        unusable_sibling.uuid = Uuid::new_v4();
        unusable_sibling.index_version = i32::MAX;
        dataset = replace_segments(dataset, vec![withdrawn_p1, unusable_sibling]).await;
        let err = try_search(&dataset).await.unwrap_err();
        assert!(matches!(err, crate::Error::InvalidInput { .. }), "{err}");
        assert!(
            err.to_string().contains("incompatible or excluded sibling"),
            "{err}"
        );
    }
}
