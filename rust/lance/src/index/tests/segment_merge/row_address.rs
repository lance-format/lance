// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use arrow::datatypes::UInt64Type;
use arrow_array::{ArrayRef, RecordBatchReader};
use lance_core::{ROW_ADDR, ROW_ID};

const INDEX_NAME: &str = "vector_idx";
const ROWS: usize = 40;
const DIM: i32 = 8;

async fn write_dataset(uri: &str, vector_offset: f32) -> Dataset {
    let vectors = FixedSizeListArray::try_new_from_values(
        Float32Array::from_iter_values(
            (0..ROWS).flat_map(|id| std::iter::repeat_n(id as f32 + vector_offset, DIM as usize)),
        ),
        DIM,
    )
    .unwrap();
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from_iter_values(0..ROWS as i32)) as ArrayRef,
        ),
        ("vector", Arc::new(vectors) as ArrayRef),
    ])
    .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: 10,
            max_rows_per_group: 10,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .update_config([(
            crate::index::vector::VECTOR_INDEX_ROW_ADDR_DOMAIN_CONFIG_KEY,
            "true",
        )])
        .await
        .unwrap();
    let batch = dataset
        .scan()
        .with_row_id()
        .with_row_address()
        .try_into_batch()
        .await
        .unwrap();
    assert_ne!(
        batch[ROW_ID].as_primitive::<UInt64Type>().values(),
        batch[ROW_ADDR].as_primitive::<UInt64Type>().values(),
    );
    dataset
}

async fn shard(dataset: &mut Dataset, name: &str, fragments: Vec<u32>) -> IndexMetadata {
    let centroids =
        FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0; DIM as usize]), DIM)
            .unwrap();
    let params = VectorIndexParams::with_ivf_flat_params(
        MetricType::L2,
        IvfBuildParams::try_with_centroids(1, Arc::new(centroids)).unwrap(),
    );
    let segment = dataset
        .create_index_builder(&["vector"], IndexType::Vector, &params)
        .name(name.to_string())
        .fragments(fragments)
        .execute_uncommitted()
        .await
        .unwrap();
    assert!(segment.results_are_row_addrs());
    segment
}

async fn commit(dataset: &mut Dataset, segments: &[IndexMetadata]) {
    dataset
        .commit_existing_index_segments(
            INDEX_NAME,
            "vector",
            segments
                .iter()
                .map(segment_from_metadata)
                .collect::<Vec<_>>(),
        )
        .await
        .unwrap();
}

async fn assert_full_coverage(dataset: &Dataset) {
    let segments = dataset.load_indices_by_name(INDEX_NAME).await.unwrap();
    assert_eq!(segments.len(), 1);
    assert!(segments[0].results_are_row_addrs());
    assert_eq!(
        segments[0].fragment_bitmap.as_ref(),
        Some(dataset.fragment_bitmap().as_ref())
    );
}

async fn search(dataset: &Dataset, indexed: bool, k: usize) -> Vec<(i32, u64)> {
    let query = Float32Array::from(vec![0.0; DIM as usize]);
    let mut scan = dataset.scan();
    scan.project(&["id"]).unwrap().with_row_id();
    scan.nearest("vector", &query, k)
        .unwrap()
        .use_index(indexed)
        .nprobes(1);
    if indexed {
        scan.fast_search();
        let plan = scan.explain_plan(false).await.unwrap();
        assert!(plan.contains("ANNIvf"), "{plan}");
    }
    let found = scan.try_into_batch().await.unwrap();
    let mut rows = found["id"]
        .as_primitive::<Int32Type>()
        .values()
        .iter()
        .copied()
        .zip(
            found[ROW_ID]
                .as_primitive::<UInt64Type>()
                .values()
                .iter()
                .copied(),
        )
        .collect::<Vec<_>>();
    rows.sort_unstable();
    rows
}

async fn assert_parity(dataset: &Dataset, deleted: &[i32]) {
    let indexed = search(dataset, true, ROWS).await;
    let exhaustive = search(dataset, false, ROWS).await;
    assert_eq!(
        indexed,
        exhaustive,
        "indexed={} exhaustive={}",
        indexed.len(),
        exhaustive.len()
    );
    assert_eq!(indexed.len(), ROWS - deleted.len());
    assert!(indexed.iter().any(|(id, _)| *id == ROWS as i32 - 1));
    assert!(indexed.iter().all(|(id, _)| !deleted.contains(id)));
}

async fn raw_addresses(dataset: &Dataset, metadata: &IndexMetadata) -> Vec<u64> {
    let index = dataset
        .open_vector_index_from_metadata_with_plan(
            "vector",
            metadata,
            Some(&SegmentRemappingPlan::Identity),
            OpenPurpose::Maintenance,
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
    let mut addresses = Vec::new();
    for partition in 0..index.ivf_model().num_partitions() {
        for batch in index.partition_storage_batches(partition).await.unwrap() {
            addresses.extend_from_slice(batch[ROW_ID].as_primitive::<UInt64Type>().values());
        }
    }
    addresses.sort_unstable();
    addresses
}

fn output_files(segment: &IndexMetadata) -> Vec<IndexMergeFile> {
    segment
        .files
        .as_deref()
        .unwrap()
        .iter()
        .filter(|file| file.path != crate::index::provenance::STAGED_COVERAGE_FILE)
        .map(IndexMergeFile::from)
        .collect()
}

#[tokio::test]
async fn test_v4_fan_out_merge_honors_deletions_and_payload() {
    let dir = TempStrDir::default();
    let mut dataset = write_dataset(dir.as_str(), 0.0).await;
    let left = shard(&mut dataset, INDEX_NAME, vec![0, 1]).await;
    let right = shard(&mut dataset, INDEX_NAME, vec![2, 3]).await;
    commit(&mut dataset, &[left, right]).await;

    dataset.delete("id = 11").await.unwrap();
    let plan = dataset
        .plan_index_segment_merge(INDEX_NAME, 2, None)
        .await
        .unwrap();
    let result = dataset.execute_index_merge_task(&plan, 0).await.unwrap();
    let output = result.output_metadata(
        INDEX_NAME,
        result.output.uuid,
        result
            .output
            .files
            .iter()
            .map(lance_table::format::IndexFile::from)
            .collect(),
    );
    let addresses = raw_addresses(&dataset, &output).await;
    let live = dataset
        .scan()
        .with_row_address()
        .try_into_batch()
        .await
        .unwrap();
    let mut live = live[ROW_ADDR]
        .as_primitive::<UInt64Type>()
        .values()
        .to_vec();
    live.sort_unstable();
    assert_eq!(
        addresses, live,
        "the worker must retain exactly its live source rows"
    );

    // The second delete lands after the worker ran. It changes query results,
    // but the coordinator must still validate against the planned snapshot.
    dataset.delete("id = 21").await.unwrap();

    let alternate_dir = TempStrDir::default();
    let mut alternate = write_dataset(alternate_dir.as_str(), 1000.0).await;
    alternate.delete("id = 11").await.unwrap();
    let changed = shard(&mut alternate, INDEX_NAME, vec![0, 1, 2, 3]).await;
    assert_eq!(raw_addresses(&alternate, &changed).await, addresses);
    let mut forged = result.clone();
    forged.output.uuid = changed.uuid;
    forged.output.files = output_files(&changed);
    let from = alternate.indices_dir().join(changed.uuid.to_string());
    let to = dataset.indices_dir().join(changed.uuid.to_string());
    let source_storage = alternate.storage(None).await.unwrap();
    let target_storage = dataset.storage(None).await.unwrap();
    for file in &forged.output.files {
        let payload = source_storage
            .read_one_all(&from.clone().join(file.path.as_str()))
            .await
            .unwrap();
        target_storage
            .put(&to.clone().join(file.path.as_str()), payload.as_ref())
            .await
            .unwrap();
    }
    let err = dataset
        .commit_index_merge_results(&plan, vec![forged])
        .await
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("does not hold the payload of its claimed sources"),
        "{err}"
    );

    dataset
        .commit_index_merge_results(&plan, vec![result])
        .await
        .unwrap();
    assert_full_coverage(&dataset).await;
    assert_parity(&dataset, &[11, 21]).await;
}

async fn deferred_rewrite(dataset: &mut Dataset) {
    compact_files(
        dataset,
        CompactionOptions {
            target_rows_per_fragment: 20,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    let fri = crate::index::loading::find_frag_reuse_index_meta(dataset)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(fri.index_version, 0);
}

#[rstest]
#[case::delayed_commit(true)]
#[case::active_fri(false)]
#[tokio::test]
async fn test_v4_local_merge_with_v0_fri(#[case] delay_commit_across_rewrite: bool) {
    let dir = TempStrDir::default();
    let mut dataset = write_dataset(dir.as_str(), 0.0).await;
    if !delay_commit_across_rewrite {
        // Build the shards on the live destinations. Merging shards built
        // before the rewrite would require recovering their retired coverage
        // at merge time (tracked in #9527).
        deferred_rewrite(&mut dataset).await;
    }
    let fragments = dataset.fragment_bitmap().iter().collect::<Vec<_>>();
    let (left, right) = fragments.split_at(fragments.len() / 2);
    let left = shard(&mut dataset, INDEX_NAME, left.to_vec()).await;
    let right = shard(&mut dataset, INDEX_NAME, right.to_vec()).await;
    let merged = dataset
        .merge_existing_index_segments(vec![left, right])
        .await
        .unwrap();
    if delay_commit_across_rewrite {
        deferred_rewrite(&mut dataset).await;
    }
    assert_eq!(raw_addresses(&dataset, &merged).await.len(), ROWS);
    commit(&mut dataset, &[merged]).await;
    dataset.delete("id = 21").await.unwrap();
    assert_full_coverage(&dataset).await;
    assert_parity(&dataset, &[21]).await;
}

#[tokio::test]
async fn test_v4_fan_out_rejects_v0_fri_with_withdrawn_ownership() {
    use crate::dataset::transaction::{UpdateMode, UpdatedFragmentOffsets};

    let dir = TempStrDir::default();
    let mut dataset = write_dataset(dir.as_str(), 0.0).await;
    let original = shard(&mut dataset, INDEX_NAME, vec![0, 1, 2, 3]).await;
    commit(&mut dataset, std::slice::from_ref(&original)).await;
    deferred_rewrite(&mut dataset).await;

    // Rewrite one vector in place. The old segment's files still contain it,
    // but its coverage loses the updated fragment and append adds a new owner.
    let old = dataset
        .scan()
        .filter("id = 0")
        .unwrap()
        .with_row_id()
        .with_row_address()
        .try_into_batch()
        .await
        .unwrap();
    let row_addr = old[ROW_ADDR].as_primitive::<UInt64Type>().value(0);
    let fragment_id = lance_core::utils::address::RowAddress::from(row_addr).fragment_id();
    let mut fragment = dataset.get_fragment(fragment_id as usize).unwrap();
    let replacement = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![1000.0; DIM as usize]),
        DIM,
    )
    .unwrap();
    let batch = RecordBatch::try_from_iter([
        (ROW_ID, old[ROW_ID].clone()),
        ("vector", Arc::new(replacement) as ArrayRef),
    ])
    .unwrap();
    let schema = batch.schema();
    let reader: Box<dyn RecordBatchReader + Send> =
        Box::new(RecordBatchIterator::new([Ok(batch)], schema));
    let updated = fragment
        .update_columns_with_offsets(reader, ROW_ID, ROW_ID)
        .await
        .unwrap();
    let updated_id = updated.fragment.id;
    let version = dataset.version_id();
    dataset = Dataset::commit(
        crate::dataset::WriteDestination::Dataset(Arc::new(dataset)),
        Operation::Update {
            removed_fragment_ids: vec![],
            updated_fragments: vec![updated.fragment],
            new_fragments: vec![],
            fields_modified: updated.fields_modified,
            mem_wal_dir_id: None,
            compacted_sstables: vec![],
            fields_for_preserving_frag_bitmap: vec![],
            update_mode: Some(UpdateMode::RewriteColumns),
            inserted_rows_filter: None,
            updated_fragment_offsets: Some(UpdatedFragmentOffsets(HashMap::from([(
                updated_id,
                updated.matched_offsets,
            )]))),
        },
        Some(version),
        None,
        None,
        Default::default(),
        true,
    )
    .await
    .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    let exhaustive = search(&dataset, false, 1).await;
    assert_eq!(exhaustive[0].0, 1);
    assert_eq!(search(&dataset, true, 1).await, exhaustive);

    let plan = dataset
        .plan_index_segment_merge(INDEX_NAME, 2, None)
        .await
        .unwrap();
    assert_eq!(plan.tasks.len(), 1);
    let err = dataset
        .execute_index_merge_task(&plan, 0)
        .await
        .unwrap_err();
    assert!(matches!(err, Error::NotSupported { .. }), "{err}");
    assert!(
        err.to_string().contains("requires per-source ownership"),
        "{err}"
    );

    // Supply readable files from a fresh shard to exercise the coordinator's
    // own guard independently of the failed worker.
    let output = shard(&mut dataset, "readable_output", plan.tasks[0].coverage()).await;
    let result = stub_merge_result(&plan, 0, output.uuid, output_files(&output), Uuid::new_v4());
    let err = dataset
        .commit_index_merge_results(&plan, vec![result])
        .await
        .unwrap_err();
    assert!(matches!(err, Error::NotSupported { .. }), "{err}");
    assert!(
        err.to_string().contains("requires per-source ownership"),
        "{err}"
    );
    assert_eq!(search(&dataset, true, 1).await, exhaustive);
    assert_parity(&dataset, &[]).await;
}

/// An in-place column rewrite drops the rewritten fragment from the source
/// segment's advertised bitmap without removing its old vectors from the file,
/// and without a deletion vector. Merging must keep the per-source ownership
/// filter: otherwise the stale vector returns when the replacement segment
/// restores the fragment, and a query ranks row 0 by its old zero vector.
#[tokio::test]
async fn test_withdrawn_ownership_is_filtered_without_fri() {
    use crate::dataset::transaction::{UpdateMode, UpdatedFragmentOffsets};

    let dir = TempStrDir::default();
    let mut dataset = write_dataset(dir.as_str(), 0.0).await;
    let original = shard(&mut dataset, INDEX_NAME, vec![0, 1, 2, 3]).await;
    commit(&mut dataset, std::slice::from_ref(&original)).await;

    let old = dataset
        .scan()
        .filter("id = 0")
        .unwrap()
        .with_row_id()
        .with_row_address()
        .try_into_batch()
        .await
        .unwrap();
    let row_addr = old[ROW_ADDR].as_primitive::<UInt64Type>().value(0);
    let fragment_id = lance_core::utils::address::RowAddress::from(row_addr).fragment_id();
    let mut fragment = dataset.get_fragment(fragment_id as usize).unwrap();
    let replacement = FixedSizeListArray::try_new_from_values(
        Float32Array::from(vec![1000.0; DIM as usize]),
        DIM,
    )
    .unwrap();
    let batch = RecordBatch::try_from_iter([
        (ROW_ID, old[ROW_ID].clone()),
        ("vector", Arc::new(replacement) as ArrayRef),
    ])
    .unwrap();
    let schema = batch.schema();
    let reader: Box<dyn RecordBatchReader + Send> =
        Box::new(RecordBatchIterator::new([Ok(batch)], schema));
    let updated = fragment
        .update_columns_with_offsets(reader, ROW_ID, ROW_ID)
        .await
        .unwrap();
    let updated_id = updated.fragment.id;
    let version = dataset.version_id();
    dataset = Dataset::commit(
        crate::dataset::WriteDestination::Dataset(Arc::new(dataset)),
        Operation::Update {
            removed_fragment_ids: vec![],
            updated_fragments: vec![updated.fragment],
            new_fragments: vec![],
            fields_modified: updated.fields_modified,
            mem_wal_dir_id: None,
            compacted_sstables: vec![],
            fields_for_preserving_frag_bitmap: vec![],
            update_mode: Some(UpdateMode::RewriteColumns),
            inserted_rows_filter: None,
            updated_fragment_offsets: Some(UpdatedFragmentOffsets(HashMap::from([(
                updated_id,
                updated.matched_offsets,
            )]))),
        },
        Some(version),
        None,
        None,
        Default::default(),
        true,
    )
    .await
    .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    let exhaustive = search(&dataset, false, 1).await;
    assert_eq!(exhaustive[0].0, 1);
    assert_eq!(search(&dataset, true, 1).await, exhaustive);

    let plan = dataset
        .plan_index_segment_merge(INDEX_NAME, 2, None)
        .await
        .unwrap();
    assert_eq!(plan.tasks.len(), 1);
    let result = dataset.execute_index_merge_task(&plan, 0).await.unwrap();
    dataset
        .commit_index_merge_results(&plan, vec![result])
        .await
        .unwrap();
    assert_eq!(
        search(&dataset, true, 1).await,
        exhaustive,
        "a withdrawn vector must not return after the merge"
    );
}
