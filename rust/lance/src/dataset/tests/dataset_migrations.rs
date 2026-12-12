// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::fs::File;
use std::sync::Arc;
use std::vec;

use crate::dataset::builder::DatasetBuilder;
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::transaction::Operation;
use crate::dataset::{ColumnAlteration, CommitBuilder, InsertBuilder, NewColumnTransform};
use crate::index::DatasetIndexExt;
use crate::utils::test::copy_test_data_to_tmp;
use crate::{Dataset, Error, Result};
use lance_arrow::RecordBatchExt;
use lance_core::datatypes::FieldId;
use lance_core::utils::tempfile::TempStrDir;
use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use lance_index::{IndexCriteria, IndexType, scalar::ScalarIndexParams};
use lance_table::feature_flags::{FLAG_NON_REUSABLE_FIELD_IDS, FLAG_STABLE_ROW_IDS};
use lance_table::format::{Fragment, IndexMetadata, RowIdMeta};
use lance_table::rowids::read_row_ids;

use crate::dataset::write::{WriteMode, WriteParams};
use arrow::compute::concat_batches;
use arrow::ipc::reader::FileReader;
use arrow_array::types::{Float32Type, Int64Type, UInt64Type};
use arrow_array::{
    Array, ArrayRef, Float32Array, Int32Array, Int64Array, ListArray, RecordBatchIterator,
    StructArray, UInt32Array,
};
use arrow_array::{RecordBatch, cast::AsArray, record_batch};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use lance_file::version::LanceFileVersion;

use futures::{StreamExt, TryStreamExt};
use rstest::rstest;

pub(super) async fn scan_dataset(uri: &str) -> Result<Vec<RecordBatch>> {
    let results = Dataset::open(uri)
        .await?
        .scan()
        .try_into_stream()
        .await?
        .try_collect::<Vec<_>>()
        .await?;
    Ok(results)
}

#[rstest]
#[tokio::test]
async fn test_v0_7_5_migration() {
    // We migrate to add Fragment.physical_rows and DeletionFile.num_deletions
    // after this version.

    // Copy over table
    let test_dir = copy_test_data_to_tmp("v0.7.5/with_deletions").unwrap();
    let test_uri = test_dir.path_str();

    // Assert num rows, deletions, and physical rows are all correct.
    let dataset = Dataset::open(&test_uri).await.unwrap();
    assert_eq!(dataset.uuid(), None);
    // A v0.7.5 deletion file has no explicit path.
    let deletion_file = dataset.get_fragments()[0]
        .metadata()
        .deletion_file
        .clone()
        .unwrap();
    assert_eq!(deletion_file.path, None);
    assert_eq!(
        lance_table::io::deletion::relative_deletion_file_path(0, &deletion_file),
        "_deletions/0-1-8958018423523767581.arrow"
    );
    assert_eq!(dataset.count_rows(None).await.unwrap(), 90);
    assert_eq!(dataset.count_deleted_rows().await.unwrap(), 10);
    let total_physical_rows = futures::stream::iter(dataset.get_fragments())
        .then(|f| async move { f.physical_rows().await })
        .try_fold(0, |acc, x| async move { Ok(acc + x) })
        .await
        .unwrap();
    assert_eq!(total_physical_rows, 100);

    // Append 5 rows
    let schema = Arc::new(ArrowSchema::from(dataset.schema()));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int64Array::from_iter_values(100..105))],
    )
    .unwrap();
    let batches = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
    let write_params = WriteParams {
        mode: WriteMode::Append,
        enable_table_uuid: true,
        ..Default::default()
    };
    let dataset = Dataset::write(batches, &test_uri, Some(write_params))
        .await
        .unwrap();
    // The creation option cannot assign an identity to an existing table.
    assert_eq!(dataset.uuid(), None);

    // Assert num rows, deletions, and physical rows are all correct.
    assert_eq!(dataset.count_rows(None).await.unwrap(), 95);
    assert_eq!(dataset.count_deleted_rows().await.unwrap(), 10);
    let total_physical_rows = futures::stream::iter(dataset.get_fragments())
        .then(|f| async move { f.physical_rows().await })
        .try_fold(0, |acc, x| async move { Ok(acc + x) })
        .await
        .unwrap();
    assert_eq!(total_physical_rows, 105);

    dataset.validate().await.unwrap();

    // Scan data and assert it is as expected.
    let expected = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int64Array::from_iter_values(
            (0..10).chain(20..105),
        ))],
    )
    .unwrap();
    let actual_batches = dataset
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let actual = concat_batches(&actual_batches[0].schema(), &actual_batches).unwrap();
    assert_eq!(actual, expected);
}

#[rstest]
#[tokio::test]
async fn test_fix_v0_8_0_broken_migration() {
    // The migration from v0.7.5 was broken in 0.8.0. This validates we can
    // automatically fix tables that have this problem.

    // Copy over table
    let test_dir = copy_test_data_to_tmp("v0.8.0/migrated_from_v0.7.5").unwrap();
    let test_uri = test_dir.path_str();
    let test_uri = &test_uri;

    // Assert num rows, deletions, and physical rows are all correct, even
    // though stats are bad.
    let dataset = Dataset::open(test_uri).await.unwrap();
    assert_eq!(dataset.count_rows(None).await.unwrap(), 92);
    assert_eq!(dataset.count_deleted_rows().await.unwrap(), 10);
    let total_physical_rows = futures::stream::iter(dataset.get_fragments())
        .then(|f| async move { f.physical_rows().await })
        .try_fold(0, |acc, x| async move { Ok(acc + x) })
        .await
        .unwrap();
    assert_eq!(total_physical_rows, 102);

    // Append 5 rows to table.
    let schema = Arc::new(ArrowSchema::from(dataset.schema()));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int64Array::from_iter_values(100..105))],
    )
    .unwrap();
    let batches = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
    let write_params = WriteParams {
        mode: WriteMode::Append,
        data_storage_version: Some(LanceFileVersion::Legacy),
        ..Default::default()
    };
    let dataset = Dataset::write(batches, test_uri, Some(write_params))
        .await
        .unwrap();

    // Assert statistics are all now correct.
    let physical_rows: Vec<_> = dataset
        .get_fragments()
        .iter()
        .map(|f| f.metadata().physical_rows)
        .collect();
    assert_eq!(physical_rows, vec![Some(100), Some(2), Some(5)]);
    let num_deletions: Vec<_> = dataset
        .get_fragments()
        .iter()
        .map(|f| {
            f.metadata()
                .deletion_file
                .as_ref()
                .and_then(|df| df.num_deleted_rows)
        })
        .collect();
    assert_eq!(num_deletions, vec![Some(10), None, None]);
    assert_eq!(dataset.count_rows(None).await.unwrap(), 97);

    // Scan data and assert it is as expected.
    let expected = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int64Array::from_iter_values(
            (0..10).chain(20..100).chain(0..2).chain(100..105),
        ))],
    )
    .unwrap();
    let actual_batches = dataset
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let actual = concat_batches(&actual_batches[0].schema(), &actual_batches).unwrap();
    assert_eq!(actual, expected);
}

#[rstest]
#[case::legacy(LanceFileVersion::Legacy)]
#[case::v1_v2_mixed_rejected(LanceFileVersion::Stable)]
#[tokio::test]
async fn test_v0_8_14_invalid_index_fragment_bitmap(
    #[case] data_storage_version: LanceFileVersion,
) {
    // Old versions of lance could create an index whose fragment bitmap was
    // invalid because it did not include fragments that were part of the index
    //
    // We need to make sure we do not rely on the fragment bitmap in these older
    // versions and instead fall back to a slower legacy behavior
    let test_dir = copy_test_data_to_tmp("v0.8.14/corrupt_index").unwrap();
    let test_uri = test_dir.path_str();
    let test_uri = &test_uri;

    let mut dataset = Dataset::open(test_uri).await.unwrap();

    // Uncomment to reproduce the issue.  The below query will panic
    // let mut scan = dataset.scan();
    // let query_vec = Float32Array::from(vec![0_f32; 128]);
    // let scan_fut = scan
    //     .nearest("vector", &query_vec, 2000)
    //     .unwrap()
    //     .nprobes(4)
    //     .prefilter(true)
    //     .try_into_stream()
    //     .await
    //     .unwrap()
    //     .try_collect::<Vec<_>>()
    //     .await
    //     .unwrap();

    // Add some data and recalculate the index, forcing a migration
    let mut scan = dataset.scan();
    let data = scan
        .limit(Some(10), None)
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let schema = data[0].schema();
    let data = RecordBatchIterator::new(data.into_iter().map(arrow::error::Result::Ok), schema);

    let broken_version = dataset.version().version;

    // Any transaction, no matter how simple, should trigger the fragment bitmap to be recalculated
    let append_result = dataset
        .append(
            data,
            Some(WriteParams {
                data_storage_version: Some(data_storage_version),
                ..Default::default()
            }),
        )
        .await;

    if matches!(data_storage_version, LanceFileVersion::Stable) {
        let error = append_result.unwrap_err();
        assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("V1 and V2 storage versions cannot be mixed"),
            "{error}"
        );
        assert_eq!(
            Dataset::open(test_uri).await.unwrap().version().version,
            broken_version
        );
        return;
    }
    append_result.unwrap();

    for idx in dataset.load_indices().await.unwrap().iter() {
        // The corrupt fragment_bitmap does not contain 0 but the
        // restored one should
        assert!(idx.fragment_bitmap.as_ref().unwrap().contains(0));
    }

    let mut dataset = dataset.checkout_version(broken_version).await.unwrap();
    dataset.restore().await.unwrap();

    // Running compaction right away should work (this is verifying compaction
    // is not broken by the potentially malformed fragment bitmaps)
    compact_files(&mut dataset, CompactionOptions::default(), None)
        .await
        .unwrap();

    for idx in dataset.load_indices().await.unwrap().iter() {
        assert!(idx.fragment_bitmap.as_ref().unwrap().contains(0));
    }

    let mut scan = dataset.scan();
    let query_vec = Float32Array::from(vec![0_f32; 128]);
    let batches = scan
        .nearest("vector", &query_vec, 2000)
        .unwrap()
        .minimum_nprobes(4)
        .maximum_nprobes(4)
        .prefilter(true)
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

    let row_count = batches.iter().map(|batch| batch.num_rows()).sum::<usize>();
    assert_eq!(row_count, 1900);
}

/// The repair above is triggered by the writer version of the manifest being
/// committed *from*, and a successful commit stamps the current one. So a
/// commit that cannot open the index has exactly one chance at the corrupt
/// bitmap, and carrying it through unverified would hand a later build a
/// bitmap that looks migrated.
#[tokio::test]
async fn test_v0_8_14_invalid_index_fragment_bitmap_repair_is_not_lost() {
    let test_dir = copy_test_data_to_tmp("v0.8.14/corrupt_index").unwrap();
    let test_uri = test_dir.path_str();

    let indices_dir = test_dir.std_path().join("_indices");
    let stashed_dir = test_dir.std_path().join("_indices_stashed");
    std::fs::rename(&indices_dir, &stashed_dir).unwrap();

    let mut dataset = Dataset::open(&test_uri).await.unwrap();
    dataset.delete("false").await.unwrap();

    for idx in dataset.load_indices().await.unwrap().iter() {
        assert_eq!(
            idx.fragment_bitmap, None,
            "a bitmap the migration could not verify must be recorded as unknown"
        );
    }

    std::fs::rename(&stashed_dir, &indices_dir).unwrap();

    let mut dataset = Dataset::open(&test_uri).await.unwrap();
    dataset.delete("false").await.unwrap();

    for idx in dataset.load_indices().await.unwrap().iter() {
        assert!(
            idx.fragment_bitmap.as_ref().unwrap().contains(0),
            "the first build that can open the index must repair the coverage"
        );
    }
}

#[tokio::test]
async fn test_fix_v0_10_5_corrupt_schema() {
    // Schemas could be corrupted by successive calls to `add_columns` and
    // `drop_columns`. We should be able to detect this by checking for
    // duplicate field ids. We should be able to fix this in new commits
    // by dropping unused data files and re-writing the schema.

    // Copy over table
    let test_dir = copy_test_data_to_tmp("v0.10.5/corrupt_schema").unwrap();
    let test_uri = test_dir.path_str();
    let test_uri = &test_uri;

    let mut dataset = Dataset::open(test_uri).await.unwrap();

    let validate_res = dataset.validate().await;
    assert!(validate_res.is_err());

    // Force a migration.
    dataset.delete("false").await.unwrap();
    dataset.validate().await.unwrap();

    let data = dataset.scan().try_into_batch().await.unwrap();
    assert_eq!(
        data["b"]
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values(),
        &[0, 4, 8, 12]
    );
    assert_eq!(
        data["c"]
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values(),
        &[0, 5, 10, 15]
    );
}

#[tokio::test]
async fn test_deep_clone_repairs_legacy_schema_without_activation() {
    let source_dir = copy_test_data_to_tmp("v0.10.5/corrupt_schema").unwrap();
    let clone_uri = TempStrDir::default();
    let mut source = Dataset::open(&source_dir.path_str()).await.unwrap();

    let mut cloned = source
        .deep_clone(clone_uri.as_str(), source.version().version, None)
        .await
        .unwrap();

    cloned.delete("false").await.unwrap();
    cloned.validate().await.unwrap();
    assert!(!cloned.manifest.uses_non_reusable_field_ids());
    assert_eq!(
        cloned.manifest.reader_feature_flags & FLAG_NON_REUSABLE_FIELD_IDS,
        0
    );
    assert_eq!(
        cloned.manifest.writer_feature_flags & FLAG_NON_REUSABLE_FIELD_IDS,
        0
    );
}

#[tokio::test]
async fn test_non_reusable_field_id_migration_repairs_legacy_schema_before_activation() {
    let test_dir = copy_test_data_to_tmp("v0.10.5/corrupt_schema").unwrap();
    let mut dataset = Dataset::open(&test_dir.path_str()).await.unwrap();

    dataset.migrate_to_non_reusable_field_ids().await.unwrap();

    dataset.validate().await.unwrap();
    assert!(dataset.manifest.uses_non_reusable_field_ids());
    assert_eq!(
        dataset.manifest.reader_feature_flags & FLAG_NON_REUSABLE_FIELD_IDS,
        0
    );
    assert_ne!(
        dataset.manifest.writer_feature_flags & FLAG_NON_REUSABLE_FIELD_IDS,
        0
    );

    let activation_version = dataset.version().version;
    dataset.migrate_to_non_reusable_field_ids().await.unwrap();
    assert_eq!(dataset.version().version, activation_version);
}

#[tokio::test]
async fn test_fix_v0_21_0_corrupt_fragment_bitmap() {
    // In v0.21.0 and earlier, delta indices had a bug where the fragment bitmap
    // could contain fragments that are part of other index deltas.

    // Copy over table
    let test_dir = copy_test_data_to_tmp("v0.21.0/bad_index_fragment_bitmap").unwrap();
    let test_uri = test_dir.path_str();
    let test_uri = &test_uri;

    let mut dataset = Dataset::open(test_uri).await.unwrap();

    let validate_res = dataset.validate().await;
    assert!(validate_res.is_err());
    assert_eq!(dataset.load_indices().await.unwrap()[0].name, "vector_idx");

    // Calling index statistics will force a migration
    let stats = dataset.index_statistics("vector_idx").await.unwrap();
    let stats: serde_json::Value = serde_json::from_str(&stats).unwrap();
    assert_eq!(stats["num_indexed_fragments"], 2);

    dataset.checkout_latest().await.unwrap();
    dataset.validate().await.unwrap();

    let indices = dataset.load_indices().await.unwrap();
    assert_eq!(indices.len(), 2);
    fn get_bitmap(meta: &IndexMetadata) -> Vec<u32> {
        meta.fragment_bitmap.as_ref().unwrap().iter().collect()
    }
    assert_eq!(get_bitmap(&indices[0]), vec![0]);
    assert_eq!(get_bitmap(&indices[1]), vec![1]);
}

/// Unlike the pre-0.8.15 trigger, an overlap is re-derived from the index
/// metadata on every commit, so it asks to be recalculated again on its own. A
/// commit that cannot open the index has nothing to preserve and must leave the
/// coverage alone: `None` is a state modern indices are not built to recover
/// from, since `calculate_included_frags` exists only for old manifests.
#[tokio::test]
async fn test_v0_21_0_corrupt_fragment_bitmap_kept_when_index_cannot_be_opened() {
    let test_dir = copy_test_data_to_tmp("v0.21.0/bad_index_fragment_bitmap").unwrap();
    let test_uri = test_dir.path_str();

    std::fs::rename(
        test_dir.std_path().join("_indices"),
        test_dir.std_path().join("_indices_stashed"),
    )
    .unwrap();

    fn coverage(indices: &[IndexMetadata]) -> Vec<(String, Option<Vec<u32>>)> {
        let mut coverage = indices
            .iter()
            .map(|idx| {
                (
                    idx.uuid.to_string(),
                    idx.fragment_bitmap
                        .as_ref()
                        .map(|bitmap| bitmap.iter().collect()),
                )
            })
            .collect::<Vec<_>>();
        coverage.sort();
        coverage
    }

    let mut dataset = Dataset::open(&test_uri).await.unwrap();
    let before = coverage(&dataset.load_indices().await.unwrap());

    dataset.delete("false").await.unwrap();

    assert_eq!(
        coverage(&dataset.load_indices().await.unwrap()),
        before,
        "coverage the overlap check will ask about again must be left as it stands"
    );
}

#[tokio::test]
async fn test_v8_decimal_zonemap_missing_extrema() {
    async fn query_ids(
        dataset: &Dataset,
        predicate: &str,
        use_scalar_index: bool,
    ) -> (String, Vec<i64>) {
        let mut scan = dataset.scan();
        scan.project(&["id"])
            .unwrap()
            .use_scalar_index(use_scalar_index)
            .filter(predicate)
            .unwrap();
        let plan = scan.explain_plan(false).await.unwrap();
        let batch = scan.try_into_batch().await.unwrap();
        let ids = batch["id"]
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values()
            .to_vec();
        (plan, ids)
    }

    let test_dir = copy_test_data_to_tmp("v8.0.0/decimal_zonemap").unwrap();
    let dataset = Dataset::open(&test_dir.path_str()).await.unwrap();

    for predicate in [
        "value = arrow_cast(2.00, 'Decimal128(10, 2)')",
        "value >= arrow_cast(2.00, 'Decimal128(10, 2)') AND \
         value < arrow_cast(3.00, 'Decimal128(10, 2)')",
        "value IN (arrow_cast(2.00, 'Decimal128(10, 2)'), \
         arrow_cast(4.00, 'Decimal128(10, 2)'))",
    ] {
        let (indexed_plan, indexed_ids) = query_ids(&dataset, predicate, true).await;
        let (flat_plan, flat_ids) = query_ids(&dataset, predicate, false).await;

        assert!(indexed_plan.contains("ScalarIndexQuery"), "{indexed_plan}");
        assert!(!flat_plan.contains("ScalarIndexQuery"), "{flat_plan}");
        assert_eq!(
            indexed_ids, flat_ids,
            "indexed query diverged for {predicate}"
        );
        assert_eq!(flat_ids, vec![2]);
    }
}

#[tokio::test]
async fn test_max_fragment_id_migration() {
    // v0.5.9 and earlier did not store the max fragment id in the manifest.
    // This test ensures that we can read such datasets and migrate them to
    // the latest version, which requires the max fragment id to be present.
    {
        let test_dir = copy_test_data_to_tmp("v0.5.9/no_fragments").unwrap();
        let test_uri = test_dir.path_str();
        let test_uri = &test_uri;
        let dataset = Dataset::open(test_uri).await.unwrap();

        assert_eq!(dataset.manifest.max_fragment_id, None);
        assert_eq!(dataset.manifest.max_fragment_id(), None);
    }

    {
        let test_dir = copy_test_data_to_tmp("v0.5.9/dataset_with_fragments").unwrap();
        let test_uri = test_dir.path_str();
        let test_uri = &test_uri;
        let dataset = Dataset::open(test_uri).await.unwrap();

        assert_eq!(dataset.manifest.max_fragment_id, None);
        assert_eq!(dataset.manifest.max_fragment_id(), Some(2));
    }
}

#[tokio::test]
async fn test_index_without_file_sizes() {
    // Test that we can open indices created before the `files` field was added
    // to IndexMetadata. The index should still work correctly, falling back to
    // HEAD calls for file sizes.

    let test_dir = copy_test_data_to_tmp("pre_file_sizes/index_without_file_sizes").unwrap();
    let test_uri = test_dir.path_str();

    // Open the dataset
    let dataset = Dataset::open(&test_uri).await.unwrap();

    // Verify the index exists and has no file size info
    let indices = dataset.load_indices().await.unwrap();
    assert_eq!(indices.len(), 1);
    let index = &indices[0];
    assert_eq!(index.name, "values_idx");
    assert!(
        index.files.is_none() || index.files.as_ref().unwrap().is_empty(),
        "Index should not have file size info (created with old version)"
    );
    // A manifest predating `covering_fields` decodes it as empty, so the keyed
    // prefix is the whole of `fields` -- exactly what selection assumed before
    // covering existed.
    assert!(
        index.covering_fields.is_empty(),
        "Index from old version should declare no covered columns"
    );

    // Selection derives the keyed count as `fields.len() - covering_fields.len()`.
    // On this old metadata it must still resolve to the one indexed column;
    // otherwise the filter below would quietly fall back to a full scan and
    // still return the right row.
    let selected = dataset
        .load_scalar_index(IndexCriteria::default().for_column("values"))
        .await
        .unwrap();
    assert_eq!(
        selected.map(|idx| idx.name),
        Some("values_idx".to_string()),
        "an old single-field index must still be selected for its column"
    );

    // Verify the index still works - scan with a filter that uses the index
    let batch = dataset
        .scan()
        .filter("values = 'value_42'")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(batch.num_rows(), 1);

    // Verify describe_indices returns None for total_size_bytes for old indices
    let descriptions = dataset.describe_indices(None).await.unwrap();
    assert_eq!(descriptions.len(), 1);
    assert!(
        descriptions[0].total_size_bytes().is_none(),
        "Old index without file sizes should return None for total_size_bytes"
    );
}

#[tokio::test]
async fn test_index_file_size_migration() {
    // Test that file sizes are migrated when a write operation is performed
    // on a dataset with an index missing file sizes.

    let test_dir = copy_test_data_to_tmp("pre_file_sizes/index_without_file_sizes").unwrap();
    let test_uri = test_dir.path_str();

    // Open the dataset and verify the index has no file sizes
    let dataset = Dataset::open(&test_uri).await.unwrap();
    let indices = dataset.load_indices().await.unwrap();
    assert!(
        indices[0].files.is_none() || indices[0].files.as_ref().unwrap().is_empty(),
        "Index should not have file size info before migration"
    );

    // Perform a write operation (append) to trigger migration
    let batch = arrow_array::record_batch!(
        ("id", Int64, [100, 101]),
        ("values", Utf8, ["value_100", "value_101"])
    )
    .unwrap();
    let dataset = InsertBuilder::new(Arc::new(dataset))
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        })
        .execute(vec![batch])
        .await
        .unwrap();

    // Verify the index now has file sizes after migration
    let indices = dataset.load_indices().await.unwrap();
    let index = &indices[0];
    assert!(
        index.files.is_some() && !index.files.as_ref().unwrap().is_empty(),
        "Index should have file size info after migration"
    );

    // Verify each file has a positive size
    for file in index.files.as_ref().unwrap() {
        assert!(
            file.size_bytes > 0,
            "File {} should have positive size after migration",
            file.path
        );
    }

    // Verify describe_indices now returns total_size_bytes
    let descriptions = dataset.describe_indices(None).await.unwrap();
    assert!(
        descriptions[0].total_size_bytes().is_some(),
        "Index should have total_size_bytes after migration"
    );
    assert!(
        descriptions[0].total_size_bytes().unwrap() > 0,
        "Total size should be positive after migration"
    );
}

/// Regression test for issue #5702: project_by_schema should reorder fields inside List<Struct>.
///
/// This test reads a dataset with:
/// - Fragment 0: List<Struct<a, b, c>> with all fields + "extra" column
/// - Fragment 1: List<Struct<c, b>> with reordered/missing inner struct fields
///
/// Before the fix, reading would fail with:
/// "Incorrect datatype for StructArray field expected List(Struct(...)) got List(Struct(...))"
#[tokio::test]
async fn test_list_struct_field_reorder_issue_5702() {
    let test_dir = copy_test_data_to_tmp("v1.0.1/list_struct_reorder.lance")
        .expect("Failed to copy test data");
    let test_uri = test_dir.path_str();

    let dataset = Dataset::open(&test_uri)
        .await
        .expect("Failed to open dataset");

    // Verify we have 2 fragments
    assert_eq!(dataset.get_fragments().len(), 2);

    // This read would fail before the fix for #5702
    let batches = scan_dataset(&test_uri)
        .await
        .expect("Failed to scan dataset");
    let batch = concat_batches(&batches[0].schema(), batches.iter()).expect("Failed to concat");

    // Verify we got all 4 rows
    assert_eq!(batch.num_rows(), 4);

    // Verify schema has expected columns
    assert_eq!(batch.schema().fields().len(), 3); // id, data, extra
}

/// Regression test for issue #6936: v6.0.1 truncated a miniblock's structural
/// level count to u16 while retaining the complete RLE payload.
#[tokio::test]
async fn test_v6_0_1_miniblock_level_count_overflow() {
    let test_dir = copy_test_data_to_tmp("v6.0.1/miniblock_level_count_overflow.lance").unwrap();
    let test_uri = test_dir.path_str();
    let dataset = Dataset::open(&test_uri).await.unwrap();

    let batch = dataset.scan().try_into_batch().await.unwrap();
    assert_eq!(batch.num_rows(), 66_049);

    let captions = batch["captions"]
        .as_any()
        .downcast_ref::<ListArray>()
        .unwrap();
    let values = captions
        .values()
        .as_any()
        .downcast_ref::<UInt32Array>()
        .unwrap();
    assert_eq!(values.len(), 16_416);
    assert_eq!(values.values().as_ref(), (0..16_416).collect::<Vec<_>>());

    let offsets = captions.value_offsets();
    assert_eq!(offsets[513], 16_416);
    assert!(offsets[513..].iter().all(|offset| *offset == 16_416));
    assert_eq!(captions.null_count(), 32_768);
    assert!(captions.is_valid(513));
    assert_eq!(captions.value(513).len(), 0);
    assert!(captions.is_null(514));
    assert!(captions.is_valid(66_047));
    assert_eq!(captions.value(66_047).len(), 0);
    assert!(captions.is_null(66_048));
}

fn int8_dictionary_strings(array: &ArrayRef) -> Vec<Option<String>> {
    assert_eq!(
        array.data_type(),
        &DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8))
    );
    arrow::compute::cast(array, &DataType::Utf8)
        .unwrap()
        .as_string::<i32>()
        .iter()
        .map(|value| value.map(str::to_owned))
        .collect()
}

/// Lance 10.0.0 appended a null slot at index 128 to this full Int8 dictionary
/// and stored its indices as 32 bits under the declared Int8 key type.
#[tokio::test]
async fn test_v10_0_0_dictionary_null_slot_past_key_type() {
    let test_dir = copy_test_data_to_tmp("v10.0.0/null_slot_v2_0.lance").unwrap();
    let dataset = Dataset::open(&test_dir.path_str()).await.unwrap();

    let batch = dataset.scan().try_into_batch().await.unwrap();

    let expected = (0..128)
        .map(|i| Some(format!("v{i:03}")))
        .chain([None, Some("v005".to_owned()), None])
        .collect::<Vec<_>>();
    assert_eq!(int8_dictionary_strings(&batch["d"]), expected);
}

/// Lance 10.0.0 merged two chunks of 100 distinct Int8 dictionary values into one
/// page and stored its indices as 32 bits under the declared Int8 key type.
#[tokio::test]
async fn test_v10_0_0_dictionary_merged_past_key_type() {
    let test_dir = copy_test_data_to_tmp("v10.0.0/disjoint_v2_1.lance").unwrap();
    let dataset = Dataset::open(&test_dir.path_str()).await.unwrap();

    let batches = dataset
        .scan()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    // Each batch carries its own Int8 dictionary, and together they do not fit one.
    assert!(batches.iter().all(|batch| batch.num_rows() <= 128));
    let actual = batches
        .iter()
        .flat_map(|batch| int8_dictionary_strings(&batch["d"]))
        .collect::<Vec<_>>();

    let expected = (0..200)
        .map(|i| (i % 100 % 25 != 3).then(|| format!("v{i:03}")))
        .collect::<Vec<_>>();
    assert_eq!(actual, expected);
}

/// The v11 writer only packed literal `true`. Truthy aliases in these stable
/// files must still read their separate child columns, including after appends.
#[rstest]
#[case::scan(None)]
#[case::narrow(Some(vec!["s.b"]))]
#[case::reorder(Some(vec!["s.b", "s.a"]))]
#[case::true_packed(Some(vec!["canonical.b"]))]
#[case::project(Some(vec!["s.b", "alias.b", "nested.s.b", "canonical.b", "items", "id"]))]
#[tokio::test]
async fn test_v11_0_0_packed_struct_metadata(
    #[values("2.1", "2.2")] version: &str,
    #[values(false, true)] append: bool,
    #[case] columns: Option<Vec<&str>>,
) {
    let dir = copy_test_data_to_tmp("v11.0.0/packed_struct_metadata").unwrap();
    let mut expected = FileReader::try_new(
        File::open(dir.std_path().join("expected.arrow")).unwrap(),
        None,
    )
    .unwrap()
    .next()
    .unwrap()
    .unwrap();
    let uri = format!("{}/v{version}.lance", dir.path_str());
    let dataset = Dataset::open(&uri).await.unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    if append {
        Dataset::write(
            RecordBatchIterator::new(vec![Ok(expected.clone())], expected.schema()),
            &uri,
            Some(WriteParams {
                mode: WriteMode::Append,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        expected = concat_batches(&expected.schema(), [&expected, &expected]).unwrap();
    }
    let check_packed_fallback = !append && matches!(columns.as_deref(), Some(["canonical.b"]));
    let dataset = if check_packed_fallback {
        // Keep the tail inside the footer and offset tables to distinguish an
        // eager fallback from an indexed read of the canonical packed column.
        DatasetBuilder::from_uri(&uri)
            .with_block_size(64)
            .load()
            .await
            .unwrap()
    } else {
        Dataset::open(&uri).await.unwrap()
    };
    let projection = columns
        .map(|columns| dataset.schema().project(&columns).unwrap())
        .unwrap_or_else(|| dataset.schema().clone());
    let mut scan = dataset.scan();
    scan.project_with_schema(&projection).unwrap();
    let expected = expected
        .project_by_schema(&scan.schema().await.unwrap())
        .unwrap();
    let actual = scan.try_into_batch().await.unwrap();
    assert_eq!(actual, expected);
    if check_packed_fallback {
        let data_file = &dataset.manifest.fragments[0].files[0];
        assert!(
            data_file
                .column_indices
                .iter()
                .filter(|&&index| index >= 0)
                .count()
                > 4
        );
        let file_bytes = std::fs::read(
            std::path::Path::new(&uri)
                .join("data")
                .join(&data_file.path),
        )
        .unwrap();
        let region = super::dataset_common::column_metadata_region(&file_bytes);
        let data_file_path = dataset.data_dir().join(data_file.path.as_str());
        let stats = dataset.table_state.object_store.io_stats_incremental();
        assert!(
            stats.requests.iter().any(|request| {
                request.path == data_file_path
                    && request
                        .range
                        .as_ref()
                        .is_some_and(|range| range.start <= region.start && range.end >= region.end)
            }),
            "expected full column metadata for the v11 file, got {:?}",
            stats.requests
        );
    }

    let indices = if append {
        vec![7, 3, 4, 0, 1, 5]
    } else {
        vec![3, 0, 1]
    };
    let actual = dataset.take(&indices, Arc::new(projection)).await.unwrap();
    let expected = expected
        .take(&UInt32Array::from(
            indices.iter().map(|&i| i as u32).collect::<Vec<_>>(),
        ))
        .unwrap();
    assert_eq!(actual, expected);
}

/// Lance 11.0.0 wrote a zero control-word byte before each value of the second file's
/// full-zip pages while their layouts record no control-word bits. The binary column
/// could not be read and the vector column read back shifted by one byte per value.
/// A batch size of 3 rows reads each padded page in two parts.
#[rstest]
#[case::scan(None, None)]
#[case::scan_small_batches(None, Some(3))]
#[case::take(Some(vec![2, 5, 7]), None)]
#[tokio::test]
async fn test_v11_0_0_fullzip_padded_control_words(
    #[case] rows: Option<Vec<u64>>,
    #[case] batch_size: Option<usize>,
) {
    let test_dir = copy_test_data_to_tmp("v11.0.0/fullzip_padded_control_words.lance").unwrap();
    let dataset = Dataset::open(&test_dir.path_str()).await.unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);

    let (batch, rows) = match rows {
        Some(rows) => {
            let schema = Arc::new(dataset.schema().clone());
            (dataset.take(&rows, schema).await.unwrap(), rows)
        }
        None => {
            let mut scan = dataset.scan();
            if let Some(batch_size) = batch_size {
                scan.batch_size(batch_size);
            }
            (scan.try_into_batch().await.unwrap(), (0..8).collect())
        }
    };
    assert_eq!(batch.num_rows(), rows.len());
    let binary = batch["binary"].as_fixed_size_list();
    let vector = batch["vector"].as_fixed_size_list();
    let binary_items = binary.values().as_struct().column_by_name("b").unwrap();
    let binary_items = binary_items.as_binary::<i64>();
    let vector_items = vector.values().as_struct().column_by_name("v").unwrap();
    let vector_items = vector_items.as_fixed_size_list();
    for (index, row) in rows.into_iter().enumerate() {
        // Rows 0 and 1 are null lists.
        assert_eq!(binary.is_valid(index), row >= 2, "row {row}");
        assert_eq!(vector.is_valid(index), row >= 2, "row {row}");
        if row < 2 {
            continue;
        }
        for item in [row as u32 * 2, row as u32 * 2 + 1] {
            let position = index * 2 + (item % 2) as usize;
            assert_eq!(binary_items.value(position), item.to_le_bytes().repeat(75));
            let expected = (item * 128..(item + 1) * 128)
                .map(|value| value as f32)
                .collect::<Vec<_>>();
            assert_eq!(
                vector_items
                    .value(position)
                    .as_primitive::<Float32Type>()
                    .values(),
                expected.as_slice()
            );
        }
    }
}

/// `array_length` reads these pages through the list structure path, which skips the
/// values.
#[rstest]
#[case::binary("binary")]
#[case::vector("vector")]
#[tokio::test]
async fn test_v11_0_0_fullzip_padded_control_words_list_length(#[case] column: &str) {
    let test_dir = copy_test_data_to_tmp("v11.0.0/fullzip_padded_control_words.lance").unwrap();
    let dataset = Dataset::open(&test_dir.path_str()).await.unwrap();
    let expression = format!("array_length({column})");
    let lengths = dataset
        .scan()
        .project_with_transform(&[("length", expression.as_str())])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let lengths = lengths["length"].as_primitive::<UInt64Type>();
    let expected = (0..8)
        .map(|row| (row >= 2).then_some(2))
        .collect::<Vec<_>>();
    assert_eq!(lengths.iter().collect::<Vec<_>>(), expected);
}

/// Lance 4.0.1 wrote a zero control-word byte before each value that a merge_insert
/// updating only some columns stored, while the page layout records no control-word
/// bits (#6338).
#[tokio::test]
async fn test_v4_0_1_merge_insert_padded_control_words() {
    let test_dir = copy_test_data_to_tmp("v4.0.1/merge_insert_padded_control_words.lance").unwrap();
    let dataset = Dataset::open(&test_dir.path_str()).await.unwrap();

    let mut scanner = dataset.scan();
    scanner.project(&["id", "a"]).unwrap();
    let batch = scanner.try_into_batch().await.unwrap();
    let ids = batch["id"].as_primitive::<Int64Type>();
    let values = batch["a"].as_binary::<i32>();
    let mut rows = (0..batch.num_rows())
        .map(|row| (ids.value(row), values.value(row).to_vec()))
        .collect::<Vec<_>>();
    rows.sort();
    assert_eq!(rows, [(0, vec![1_u8; 256]), (1, vec![2_u8; 256])]);
}

// Helper: create a simple dataset with one fragment of `n` rows at the given URI.
async fn make_simple_dataset(uri: &str, n: i64) -> Dataset {
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "id",
        DataType::Int64,
        false,
    )]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int64Array::from_iter_values(0..n))],
    )
    .unwrap();
    Dataset::write(RecordBatchIterator::new(vec![Ok(batch)], schema), uri, None)
        .await
        .unwrap()
}

#[tokio::test]
async fn test_new_datasets_use_legacy_field_ids_until_explicit_migration() {
    let source_uri = TempStrDir::default();
    let mut dataset = make_simple_dataset(source_uri.as_str(), 10).await;
    assert!(!dataset.manifest.uses_non_reusable_field_ids());
    assert_eq!(dataset.manifest.max_allocated_field_id, None);
    assert_eq!(
        dataset.manifest.reader_feature_flags & FLAG_NON_REUSABLE_FIELD_IDS,
        0
    );
    assert_eq!(
        dataset.manifest.writer_feature_flags & FLAG_NON_REUSABLE_FIELD_IDS,
        0
    );
    let created_version = dataset.version().version;

    dataset.migrate_to_non_reusable_field_ids().await.unwrap();
    assert_eq!(dataset.version().version, created_version + 1);
    assert!(dataset.manifest.uses_non_reusable_field_ids());
    assert_eq!(
        dataset.manifest.max_allocated_field_id,
        Some(FieldId::from(0))
    );
    assert_eq!(
        dataset.manifest.reader_feature_flags & FLAG_NON_REUSABLE_FIELD_IDS,
        0
    );
    assert_ne!(
        dataset.manifest.writer_feature_flags & FLAG_NON_REUSABLE_FIELD_IDS,
        0
    );
    let activation_version = dataset.version().version;

    dataset.migrate_to_non_reusable_field_ids().await.unwrap();
    assert_eq!(dataset.version().version, activation_version);
}

#[tokio::test]
async fn test_non_reusable_field_id_restore_boundary_and_high_water_mark() {
    let source_uri = "memory://";
    let dataset = make_simple_dataset(source_uri, 2).await;
    let legacy_version = dataset.version().version;
    let legacy_id = dataset.schema().field("id").unwrap().id;
    let batch = record_batch!(("replacement", Utf8, ["three", "four"])).unwrap();
    let expected = batch.clone();
    let mut dataset = InsertBuilder::new(Arc::new(dataset))
        .with_params(&WriteParams {
            mode: WriteMode::Overwrite,
            max_rows_per_file: 1,
            ..Default::default()
        })
        .execute(vec![batch])
        .await
        .unwrap();
    assert_eq!(dataset.schema().field("replacement").unwrap().id, legacy_id);
    dataset.migrate_to_non_reusable_field_ids().await.unwrap();
    let activation_version = dataset.version().version;

    dataset
        .add_columns(
            NewColumnTransform::AllNulls(Arc::new(ArrowSchema::new(vec![ArrowField::new(
                "new_field",
                DataType::Int32,
                true,
            )]))),
            None,
            None,
        )
        .await
        .unwrap();
    assert_eq!(
        dataset.manifest.max_allocated_field_id,
        Some(FieldId::from(1))
    );

    let mut activation_snapshot = dataset.checkout_version(activation_version).await.unwrap();
    activation_snapshot.restore().await.unwrap();
    assert_eq!(
        activation_snapshot.manifest.max_allocated_field_id,
        Some(FieldId::from(1))
    );
    assert_eq!(
        activation_snapshot.manifest.reader_feature_flags & FLAG_NON_REUSABLE_FIELD_IDS,
        0
    );
    assert!(activation_snapshot.schema().field("new_field").is_none());

    // The old snapshot is readable, but publishing it would bind the same ID to
    // a different field even if we retained the current high-water mark.
    let current_version = activation_snapshot.version().version;
    let mut legacy_snapshot = dataset.checkout_version(legacy_version).await.unwrap();
    assert_eq!(legacy_snapshot.schema().field("id").unwrap().id, legacy_id);
    assert_eq!(
        legacy_snapshot
            .scan()
            .try_into_batch()
            .await
            .unwrap()
            .num_rows(),
        2
    );
    let err = legacy_snapshot.restore().await.unwrap_err();
    assert!(
        matches!(err, lance_core::Error::InvalidInput { .. }),
        "{err}"
    );
    assert!(
        err.to_string()
            .contains("non-reusable field IDs were activated after that version"),
        "{err}"
    );
    dataset.checkout_latest().await.unwrap();
    assert_eq!(dataset.version().version, current_version);
    assert_eq!(dataset.schema().field("replacement").unwrap().id, legacy_id);
    assert_eq!(
        dataset.manifest.max_allocated_field_id,
        Some(FieldId::from(1))
    );
    assert_eq!(dataset.manifest.fragments.len(), 2);
    assert_eq!(dataset.scan().try_into_batch().await.unwrap(), expected);
}

#[tokio::test]
async fn test_shallow_clone_preserves_non_reusable_field_id_state() {
    let source_uri = TempStrDir::default();
    let clone_uri = TempStrDir::default();
    let mut dataset = make_simple_dataset(source_uri.as_str(), 10).await;
    dataset.migrate_to_non_reusable_field_ids().await.unwrap();

    let cloned = dataset
        .shallow_clone(clone_uri.as_str(), dataset.version().version, None)
        .await
        .unwrap();

    assert_eq!(
        cloned.manifest.max_allocated_field_id,
        dataset.manifest.max_allocated_field_id
    );
    assert_eq!(
        cloned.manifest.reader_feature_flags & FLAG_NON_REUSABLE_FIELD_IDS,
        0
    );
    assert_ne!(
        cloned.manifest.writer_feature_flags & FLAG_NON_REUSABLE_FIELD_IDS,
        0
    );
}

#[tokio::test]
async fn test_overwrite_assigns_all_new_field_ids() {
    let source_uri = TempStrDir::default();
    let mut dataset = make_simple_dataset(source_uri.as_str(), 10).await;
    dataset.migrate_to_non_reusable_field_ids().await.unwrap();

    let batch = record_batch!(("id", Int64, [0, 1]), ("replacement", Int64, [10, 11])).unwrap();
    let schema = batch.schema();
    let overwritten = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        source_uri.as_str(),
        Some(WriteParams {
            mode: WriteMode::Overwrite,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        overwritten.schema().field("id").unwrap().id,
        FieldId::from(1)
    );
    assert_eq!(
        overwritten.schema().field("replacement").unwrap().id,
        FieldId::from(2)
    );
    assert_eq!(
        overwritten.manifest.max_allocated_field_id,
        Some(FieldId::from(2))
    );
}

#[tokio::test]
async fn test_raw_arrow_overwrite_assigns_new_ids_to_reordered_fields() {
    let batch = record_batch!(("a", Int64, [1, 2]), ("b", Int64, [3, 4])).unwrap();
    let mut dataset = InsertBuilder::new("memory://")
        .execute(vec![batch])
        .await
        .unwrap();
    dataset.migrate_to_non_reusable_field_ids().await.unwrap();

    let reordered_batch = record_batch!(("b", Int64, [30, 40]), ("a", Int64, [10, 20])).unwrap();
    let expected = reordered_batch.clone();
    let overwritten = InsertBuilder::new(Arc::new(dataset))
        .with_params(&WriteParams {
            mode: WriteMode::Overwrite,
            max_rows_per_file: 1,
            ..Default::default()
        })
        .execute(vec![reordered_batch])
        .await
        .unwrap();

    assert_eq!(
        overwritten.schema().field("b").unwrap().id,
        FieldId::from(2)
    );
    assert_eq!(
        overwritten.schema().field("a").unwrap().id,
        FieldId::from(3)
    );
    assert_eq!(overwritten.manifest.fragments.len(), 2);
    assert_eq!(overwritten.scan().try_into_batch().await.unwrap(), expected);
    assert!(
        overwritten
            .manifest
            .fragments
            .iter()
            .flat_map(|fragment| &fragment.files)
            .all(|file| file.fields.as_ref() == [FieldId::from(2), FieldId::from(3)])
    );
}

#[rstest]
#[tokio::test]
async fn test_repeated_overwrite_assigns_new_nested_field_ids(
    #[values(false, true)] activate: bool,
) {
    let nested = StructArray::from(record_batch!(("value", Int32, [1, 2])).unwrap());
    let batch = RecordBatch::try_from_iter([("s", Arc::new(nested) as ArrayRef)]).unwrap();
    let dir = TempStrDir::default();
    let mut dataset = InsertBuilder::new(&dir)
        .execute(vec![batch.clone()])
        .await
        .unwrap();
    if activate {
        dataset.migrate_to_non_reusable_field_ids().await.unwrap();
    }
    let original = dataset.clone();
    for first_id in [2, 4] {
        InsertBuilder::new(Arc::new(dataset))
            .with_params(&WriteParams {
                mode: WriteMode::Overwrite,
                max_rows_per_file: 1,
                ..Default::default()
            })
            .execute(vec![batch.clone()])
            .await
            .unwrap();
        dataset = Dataset::open(dir.as_str()).await.unwrap();
        let expected_ids = if activate {
            vec![FieldId::from(first_id), FieldId::from(first_id + 1)]
        } else {
            vec![FieldId::from(0), FieldId::from(1)]
        };
        assert_eq!(
            dataset
                .schema()
                .fields_pre_order()
                .map(|field| field.id)
                .collect::<Vec<_>>(),
            expected_ids
        );
        assert_eq!(
            dataset.manifest.max_allocated_field_id,
            activate.then_some(FieldId::from(first_id + 1))
        );
        assert_eq!(dataset.manifest.fragments.len(), 2);
        assert_eq!(dataset.scan().try_into_batch().await.unwrap(), batch);
    }
    assert_eq!(original.scan().try_into_batch().await.unwrap(), batch);
}

#[tokio::test]
async fn test_non_reusable_field_id_rename_and_nullability_preserve_identity() {
    let source_uri = TempStrDir::default();
    let mut dataset = make_simple_dataset(source_uri.as_str(), 10).await;
    dataset.migrate_to_non_reusable_field_ids().await.unwrap();

    dataset
        .alter_columns(&[ColumnAlteration::new("id".to_string())
            .rename("renamed".to_string())
            .set_nullable(true)])
        .await
        .unwrap();

    let renamed = dataset.schema().field("renamed").unwrap();
    assert_eq!(renamed.id, FieldId::from(0));
    assert!(renamed.nullable);
    assert_eq!(
        dataset.manifest.max_allocated_field_id,
        Some(FieldId::from(0))
    );

    dataset
        .alter_columns(&[ColumnAlteration::new("renamed".to_string()).cast_to(DataType::Int32)])
        .await
        .unwrap();

    assert_eq!(
        dataset.schema().field("renamed").unwrap().id,
        FieldId::from(1)
    );
    assert_eq!(
        dataset.manifest.max_allocated_field_id,
        Some(FieldId::from(1))
    );
}

#[tokio::test]
async fn test_non_reusable_field_id_multi_cast_uses_schema_order() {
    let batch = record_batch!(("a", Int32, [1, 2]), ("b", Int32, [3, 4])).unwrap();
    let mut dataset = InsertBuilder::new("memory://")
        .with_params(&WriteParams {
            max_rows_per_file: 1,
            ..Default::default()
        })
        .execute(vec![batch])
        .await
        .unwrap();
    dataset.migrate_to_non_reusable_field_ids().await.unwrap();

    dataset
        .alter_columns(&[
            ColumnAlteration::new("b".to_string()).cast_to(DataType::Int64),
            ColumnAlteration::new("a".to_string()).cast_to(DataType::Int64),
        ])
        .await
        .unwrap();

    assert_eq!(dataset.schema().field("a").unwrap().id, FieldId::from(2));
    assert_eq!(dataset.schema().field("b").unwrap().id, FieldId::from(3));
    assert_eq!(
        dataset.manifest.max_allocated_field_id,
        Some(FieldId::from(3))
    );
    dataset.validate().await.unwrap();
    assert_eq!(dataset.manifest.fragments.len(), 2);
    assert_eq!(
        dataset.scan().try_into_batch().await.unwrap(),
        record_batch!(("a", Int64, [1, 2]), ("b", Int64, [3, 4])).unwrap()
    );
}

fn field_with_id(name: &str, id: i32) -> ArrowField {
    ArrowField::new(name, DataType::Int32, true).with_metadata(HashMap::from([(
        "lance:field_id".to_string(),
        id.to_string(),
    )]))
}

async fn write_new_dataset(uri: &str, fields: Vec<ArrowField>) -> Result<Dataset> {
    let schema = Arc::new(ArrowSchema::new(fields));
    let columns = (0..schema.fields().len())
        .map(|_| Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef)
        .collect();
    let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
    Dataset::write(RecordBatchIterator::new(vec![Ok(batch)], schema), uri, None).await
}

#[tokio::test]
async fn test_new_dataset_keeps_supplied_field_ids() {
    let uri = TempStrDir::default();
    let mut dataset = write_new_dataset(
        uri.as_str(),
        vec![
            field_with_id("a", 0),
            field_with_id("b", 3),
            ArrowField::new("c", DataType::Int32, true),
        ],
    )
    .await
    .unwrap();

    let ids = |dataset: &Dataset| {
        dataset
            .schema()
            .fields
            .iter()
            .map(|field| (field.name.clone(), field.id))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        ids(&dataset),
        vec![
            ("a".to_string(), FieldId::from(0)),
            ("b".to_string(), FieldId::from(3)),
            ("c".to_string(), FieldId::from(4))
        ]
    );
    let fragment = dataset.get_fragments()[0].metadata().clone();
    assert_eq!(
        fragment.files[0].fields.as_ref(),
        &[FieldId::from(0), FieldId::from(3), FieldId::from(4)]
    );

    dataset
        .add_columns(
            NewColumnTransform::AllNulls(Arc::new(ArrowSchema::new(vec![ArrowField::new(
                "d",
                DataType::Int32,
                true,
            )]))),
            None,
            None,
        )
        .await
        .unwrap();
    assert_eq!(dataset.schema().field("d").unwrap().id, FieldId::from(5));
    let batch = dataset.scan().try_into_batch().await.unwrap();
    assert_eq!(batch.column_by_name("b").unwrap().null_count(), 0);
}

/// Overwriting a table with non-reusable IDs writes fresh IDs (`a`=2, `b`=3).
/// A commit schema supplying them swapped is refused instead of swapping the
/// columns.
#[tokio::test]
async fn test_overwrite_refuses_supplied_ids_that_permute_written_ones() {
    let uri = TempStrDir::default();
    let mut dataset = write_new_dataset(
        uri.as_str(),
        vec![
            ArrowField::new("a", DataType::Int32, true),
            ArrowField::new("b", DataType::Int32, true),
        ],
    )
    .await
    .unwrap();
    dataset.migrate_to_non_reusable_field_ids().await.unwrap();

    let supplied = Arc::new(ArrowSchema::new(vec![
        field_with_id("a", 3),
        field_with_id("b", 2),
    ]));
    let batch = RecordBatch::try_new(
        supplied.clone(),
        vec![
            Arc::new(Int32Array::from(vec![10, 20])),
            Arc::new(Int32Array::from(vec![100, 200])),
        ],
    )
    .unwrap();
    let params = WriteParams {
        mode: WriteMode::Overwrite,
        ..Default::default()
    };
    let dataset = Arc::new(dataset);
    let mut transaction = InsertBuilder::new(dataset.clone())
        .with_params(&params)
        .execute_uncommitted(vec![batch])
        .await
        .unwrap();
    let Operation::Overwrite { schema, .. } = &mut transaction.operation else {
        panic!("expected Overwrite");
    };
    assert_eq!(schema.field_ids(), vec![FieldId::from(2), FieldId::from(3)]);
    *schema = lance_core::datatypes::Schema::try_from(supplied.as_ref()).unwrap();

    let err = CommitBuilder::new(dataset)
        .execute(transaction)
        .await
        .unwrap_err();
    assert!(err.to_string().contains("ambiguous"), "{err}");
}

/// A MemWAL flush keeps its base table's field IDs even at or past the new-table
/// limit: the generation's own column can get an ID at the limit, and a column
/// added to the base table can already have one.
#[rstest::rstest]
#[case::at_the_limit(lance_core::datatypes::NEW_TABLE_FIELD_ID_LIMIT - 1, false)]
#[case::added_column_past_the_limit(lance_core::datatypes::NEW_TABLE_FIELD_ID_LIMIT - 1, true)]
#[case::ordinary(42, false)]
#[tokio::test]
async fn test_memwal_flush_keeps_base_ids_past_the_new_table_limit(
    #[case] supplied_id: i32,
    #[case] add_column: bool,
) {
    use crate::dataset::mem_wal::{DatasetMemWalExt, write::ShardWriterConfig};
    use std::time::Duration;

    let uri = TempStrDir::default();
    let mut dataset = write_new_dataset(uri.as_str(), vec![field_with_id("id", supplied_id)])
        .await
        .unwrap();
    if add_column {
        dataset
            .add_columns(
                NewColumnTransform::AllNulls(Arc::new(ArrowSchema::new(vec![ArrowField::new(
                    "value",
                    DataType::Int32,
                    true,
                )]))),
                None,
                None,
            )
            .await
            .unwrap();
        assert_eq!(
            dataset.schema().field("value").unwrap().id,
            FieldId::from(lance_core::datatypes::NEW_TABLE_FIELD_ID_LIMIT)
        );
    }
    dataset.initialize_mem_wal().execute().await.unwrap();
    let shard_id = uuid::Uuid::new_v4();
    let writer = dataset
        .mem_wal_writer(
            shard_id,
            ShardWriterConfig::new(shard_id).with_max_wal_flush_interval(Duration::from_millis(5)),
        )
        .await
        .unwrap();
    let schema = Arc::new(ArrowSchema::from(dataset.schema()));
    let columns = (0..schema.fields().len())
        .map(|_| Arc::new(Int32Array::from(vec![7])) as ArrayRef)
        .collect();
    writer
        .put(vec![RecordBatch::try_new(schema, columns).unwrap()])
        .await
        .unwrap();
    let fence = writer.force_freeze_active().await.unwrap();
    let flushed = fence.wait().await;
    writer.abort().await.unwrap();
    flushed.unwrap();
}

#[tokio::test]
async fn test_new_dataset_rejects_a_field_id_that_leaves_no_room() {
    let uri = TempStrDir::default();
    let err = write_new_dataset(uri.as_str(), vec![field_with_id("a", 1 << 30)])
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("too large for a new table"),
        "{err}"
    );
}

#[tokio::test]
async fn test_migrate_to_stable_row_ids_basic() {
    // Create a dataset without stable row IDs (the default).
    let mut dataset = make_simple_dataset("memory://migrate_basic", 10).await;
    assert!(
        !dataset.manifest.uses_stable_row_ids(),
        "should not have stable row IDs yet"
    );

    // Append a second batch using InsertBuilder so we share the same object store.
    let schema = Arc::new(ArrowSchema::from(dataset.schema()));
    let batch2 = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int64Array::from_iter_values(10..20))],
    )
    .unwrap();
    dataset = InsertBuilder::new(Arc::new(dataset))
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        })
        .execute(vec![batch2])
        .await
        .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);

    // Run the migration.
    dataset.migrate_to_stable_row_ids().await.unwrap();

    // FLAG_STABLE_ROW_IDS must be set in both reader and writer flags.
    assert_ne!(
        dataset.manifest.reader_feature_flags & FLAG_STABLE_ROW_IDS,
        0,
        "reader_feature_flags should have FLAG_STABLE_ROW_IDS"
    );
    assert_ne!(
        dataset.manifest.writer_feature_flags & FLAG_STABLE_ROW_IDS,
        0,
        "writer_feature_flags should have FLAG_STABLE_ROW_IDS"
    );
    assert!(dataset.manifest.uses_stable_row_ids());

    // All fragments must have row_id_meta set.
    for frag in dataset.manifest.fragments.iter() {
        assert!(
            frag.row_id_meta.is_some(),
            "fragment {} should have row_id_meta after migration",
            frag.id
        );
    }

    // next_row_id should equal the total number of physical rows (10 + 10 = 20).
    assert_eq!(dataset.manifest.next_row_id, 20);

    // Appending after migration should correctly assign row IDs from next_row_id.
    let batch3 = RecordBatch::try_new(
        Arc::new(ArrowSchema::from(dataset.schema())),
        vec![Arc::new(Int64Array::from_iter_values(20..25))],
    )
    .unwrap();
    let dataset_after_append = InsertBuilder::new(Arc::new(dataset.clone()))
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            ..Default::default()
        })
        .execute(vec![batch3])
        .await
        .unwrap();

    // The new fragment should also have row_id_meta.
    let new_frag = dataset_after_append.manifest.fragments.last().unwrap();
    assert!(
        new_frag.row_id_meta.is_some(),
        "new fragment after migration should have row_id_meta"
    );
    // next_row_id should have advanced by the 5 newly appended rows.
    assert_eq!(dataset_after_append.manifest.next_row_id, 25);

    dataset.validate().await.unwrap();
}

#[tokio::test]
async fn test_migrate_to_stable_row_ids_ignores_system_indices() {
    // Compaction with deferred index remap registers the fragment-reuse
    // system index (`__lance_frag_reuse`) for rewritten, indexed fragments.
    // It is internal bookkeeping, not a user index the migration would
    // invalidate, and the user may have already dropped every user index —
    // the migration must not be gated on it.
    let uri = "memory://migrate_system_idx";
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "values",
        DataType::Int64,
        false,
    )]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int64Array::from_iter_values(0..10))],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema.clone()),
        uri,
        Some(WriteParams {
            max_rows_per_file: 5,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);

    dataset
        .create_index(
            &["values"],
            IndexType::Scalar,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();

    compact_files(
        &mut dataset,
        CompactionOptions {
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();

    // Drop the user index; only the bookkeeping system index remains.
    let user_index_name = dataset
        .load_indices()
        .await
        .unwrap()
        .iter()
        .map(|idx| idx.name.clone())
        .find(|name| name != FRAG_REUSE_INDEX_NAME)
        .expect("user index should exist after compaction");
    dataset.drop_index(&user_index_name).await.unwrap();
    let index_names: Vec<String> = dataset
        .load_indices()
        .await
        .unwrap()
        .iter()
        .map(|idx| idx.name.clone())
        .collect();
    assert_eq!(
        index_names,
        vec![FRAG_REUSE_INDEX_NAME.to_string()],
        "precondition: only the fragment-reuse system index remains"
    );

    dataset.migrate_to_stable_row_ids().await.unwrap();
    assert!(
        dataset.manifest.uses_stable_row_ids(),
        "migration must succeed with only the fragment-reuse index present"
    );

    // The migration must drop the fragment-reuse index rather than carry it
    // forward. It maps old row addresses to new ones, and the read path
    // attaches it to every index it opens, so a survivor would rewrite the
    // freshly issued stable row ids as if they were addresses.
    let remaining: Vec<String> = dataset
        .load_indices()
        .await
        .unwrap()
        .iter()
        .map(|idx| idx.name.clone())
        .collect();
    assert!(
        remaining.is_empty(),
        "migration must leave no indices behind, got {remaining:?}"
    );

    // An index built after the migration must return the row it covers. With
    // the fragment-reuse index still attached this lookup finds nothing: the
    // remapper rewrites row id 0 into the compacted fragment's address space,
    // which no live row carries.
    dataset
        .create_index(
            &["values"],
            IndexType::Scalar,
            None,
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let matched = dataset
        .scan()
        .filter("values = 0")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap()
        .num_rows();
    assert_eq!(
        matched, 1,
        "an index built after the migration must find the row it covers"
    );

    // Deleting enough rows to materialize a compaction task (the default
    // materialize-deletions threshold is 10%) exercises the commit path once
    // more on the migrated dataset.
    dataset.delete("values >= 7").await.unwrap();
    let metrics = compact_files(&mut dataset, CompactionOptions::default(), None)
        .await
        .unwrap();
    assert!(
        metrics.fragments_removed > 0,
        "precondition: the compaction must do real work, got metrics {metrics:?}"
    );
    dataset.validate().await.unwrap();
}

#[tokio::test]
async fn test_migrate_to_stable_row_ids_already_migrated() {
    // Create a dataset that already uses stable row IDs.
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "id",
        DataType::Int64,
        false,
    )]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int64Array::from_iter_values(0..5))],
    )
    .unwrap();
    let write_params = WriteParams {
        enable_stable_row_ids: true,
        ..Default::default()
    };
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://already_migrated",
        Some(write_params),
    )
    .await
    .unwrap();

    assert!(dataset.manifest.uses_stable_row_ids());
    let version_before = dataset.manifest.version;

    // Calling migrate on an already-migrated dataset should be a no-op.
    dataset.migrate_to_stable_row_ids().await.unwrap();

    // Version must not have changed.
    assert_eq!(
        dataset.manifest.version, version_before,
        "migrate should be a no-op when already migrated"
    );
    assert!(dataset.manifest.uses_stable_row_ids());
}

#[tokio::test]
async fn test_migrate_to_stable_row_ids_empty() {
    // Create an empty dataset (schema-only, no fragments).
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "id",
        DataType::Int64,
        false,
    )]));
    let empty_reader = RecordBatchIterator::new(
        std::iter::empty::<std::result::Result<RecordBatch, arrow_schema::ArrowError>>(),
        schema.clone(),
    );
    let mut dataset = Dataset::write(empty_reader, "memory://migrate_empty", None)
        .await
        .unwrap();

    assert!(!dataset.manifest.uses_stable_row_ids());
    assert_eq!(dataset.get_fragments().len(), 0);

    // Migration on an empty dataset should succeed without error.
    dataset.migrate_to_stable_row_ids().await.unwrap();

    assert!(dataset.manifest.uses_stable_row_ids());
    assert_eq!(dataset.manifest.next_row_id, 0);
    dataset.validate().await.unwrap();
}

#[tokio::test]
async fn test_migrate_to_stable_row_ids_with_deletions() {
    // Create a single-fragment dataset of 10 rows then soft-delete 3 of them.
    let mut dataset = make_simple_dataset("memory://migrate_deletions", 10).await;
    dataset.delete("id < 3").await.unwrap();

    assert_eq!(dataset.count_rows(None).await.unwrap(), 7);
    assert_eq!(dataset.count_deleted_rows().await.unwrap(), 3);

    // physical_rows counts the pre-deletion slots; row IDs must cover all of
    // them so that the deleted rows' IDs are never reused.
    let physical_rows = dataset.get_fragments()[0].metadata().physical_rows.unwrap();
    assert_eq!(physical_rows, 10);

    dataset.migrate_to_stable_row_ids().await.unwrap();

    assert!(dataset.manifest.uses_stable_row_ids());
    assert!(dataset.manifest.fragments[0].row_id_meta.is_some());

    // next_row_id must equal physical_rows (10), not logical rows (7).
    assert_eq!(dataset.manifest.next_row_id, 10);

    dataset.validate().await.unwrap();
}

#[tokio::test]
async fn test_migrate_legacy_stable_row_ids_then_take_after_compaction() -> Result<()> {
    let dir = copy_test_data_to_tmp("v0.8.0/migrated_from_v0.7.5").unwrap();
    let uri = dir.path_str();
    let mut dataset = Dataset::open(&uri).await?;
    let expected: Vec<_> = (0..10).chain(20..100).chain(0..2).collect();
    assert!(dataset.manifest.writer_version.is_none());
    assert!(!dataset.manifest.uses_stable_row_ids());
    assert_eq!(dataset.count_rows(None).await?, expected.len());
    assert_ne!(dataset.manifest.fragments[0].physical_rows, Some(100));

    let original_version = dataset.version_id();
    dataset.delete("false").await?;
    let mut dataset = Dataset::open(&uri).await?;
    assert!(dataset.version_id() > original_version);
    assert!(dataset.manifest.writer_version.is_some());
    assert_eq!(
        dataset
            .manifest
            .fragments
            .iter()
            .map(|fragment| fragment.physical_rows)
            .collect::<Vec<_>>(),
        [Some(100), Some(2)]
    );

    dataset.migrate_to_stable_row_ids().await?;
    assert!(dataset.manifest.uses_stable_row_ids());
    assert_eq!(dataset.manifest.next_row_id, 102);
    let before = dataset
        .scan()
        .with_row_id()
        .with_row_address()
        .try_into_batch()
        .await?;
    let row_ids = before["_rowid"].as_primitive::<UInt64Type>().values();
    let old_addresses = before["_rowaddr"].as_primitive::<UInt64Type>().values();
    assert_eq!(
        before
            .column(0)
            .as_primitive::<Int64Type>()
            .values()
            .as_ref(),
        expected
    );
    let mut unique_ids = row_ids.to_vec();
    unique_ids.sort_unstable();
    unique_ids.dedup();
    assert_eq!(unique_ids.len(), expected.len());

    let metrics = compact_files(&mut dataset, CompactionOptions::default(), None).await?;
    assert!(metrics.fragments_removed > 0, "{metrics:?}");
    let dataset = Dataset::open(&uri).await?;
    let scanned = dataset
        .scan()
        .with_row_id()
        .with_row_address()
        .try_into_batch()
        .await?;
    let addresses_by_id: HashMap<_, _> = scanned["_rowid"]
        .as_primitive::<UInt64Type>()
        .values()
        .iter()
        .copied()
        .zip(
            scanned["_rowaddr"]
                .as_primitive::<UInt64Type>()
                .values()
                .iter()
                .copied(),
        )
        .collect();
    assert_eq!(scanned.num_rows(), expected.len());
    assert_eq!(addresses_by_id.len(), expected.len());
    let after = Arc::new(dataset.clone())
        .take_builder(row_ids, dataset.schema().clone())?
        .with_row_address(true)
        .execute()
        .await?;
    assert_eq!(
        after
            .column(0)
            .as_primitive::<Int64Type>()
            .values()
            .as_ref(),
        expected
    );
    let new_addresses = after["_rowaddr"].as_primitive::<UInt64Type>().values();
    let expected_addresses: Vec<_> = row_ids.iter().map(|id| addresses_by_id[id]).collect();
    assert_eq!(new_addresses.as_ref(), expected_addresses);
    assert_ne!(old_addresses, new_addresses);
    dataset.validate().await?;
    Ok(())
}

#[tokio::test]
async fn test_migrate_to_stable_row_ids_blocked_by_index() {
    // Create a 2-fragment dataset and build a BTree index on it.
    let dir = TempStrDir::default();
    let mut dataset = make_simple_dataset(dir.as_str(), 10).await;
    let schema = Arc::new(ArrowSchema::from(dataset.schema()));
    let batch2 = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int64Array::from_iter_values(10..20))],
    )
    .unwrap();
    dataset = InsertBuilder::new(Arc::new(dataset))
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            enable_stable_row_ids: true,
            ..Default::default()
        })
        .execute(vec![batch2])
        .await
        .unwrap();
    assert!(!dataset.manifest.uses_stable_row_ids());

    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            Some("my_btree".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    let version_before = dataset.version_id();
    let indexes_before = dataset.load_indices().await.unwrap();
    let [index_before] = indexes_before.as_slice() else {
        panic!("expected one index, got {indexes_before:?}");
    };
    assert_eq!(index_before.fragment_bitmap.as_ref().unwrap().len(), 2);

    // Migration must be rejected because the BTree index exists.
    let err = dataset
        .migrate_to_stable_row_ids()
        .await
        .expect_err("migration should fail when indexes exist");

    assert!(
        err.to_string().contains("my_btree"),
        "error should name the blocking index, got: {err}"
    );

    let mut dataset = Dataset::open(dir.as_str()).await.unwrap();
    assert_eq!(dataset.version_id(), version_before);
    assert!(!dataset.manifest.uses_stable_row_ids());
    let live = dataset.scan().try_into_batch().await.unwrap();
    assert_eq!(
        live["id"].as_primitive::<Int64Type>().values().as_ref(),
        (0..20).collect::<Vec<_>>()
    );
    let indexes_after = dataset.load_indices().await.unwrap();
    let [index_after] = indexes_after.as_slice() else {
        panic!("expected one index, got {indexes_after:?}");
    };
    assert_eq!(index_after.uuid, index_before.uuid);
    assert_eq!(index_after.fragment_bitmap, index_before.fragment_bitmap);

    // After dropping the index the migration succeeds.
    dataset.drop_index("my_btree").await.unwrap();
    dataset.migrate_to_stable_row_ids().await.unwrap();
    assert!(dataset.manifest.uses_stable_row_ids());

    // Re-create the index and verify it works correctly.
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

    let results = dataset
        .scan()
        .filter("id = 15")
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();

    assert_eq!(results.num_rows(), 1);
    let id_col = results["id"].as_any().downcast_ref::<Int64Array>().unwrap();
    assert_eq!(id_col.value(0), 15);
}

/// The migration numbers from the mark it is handed, so any manifest carrying a
/// non-zero one cannot reissue ids the earlier versions still hold.
#[rstest]
#[case::fresh(0, vec![0..4, 4..10])]
#[case::carried_mark(30, vec![30..34, 34..40])]
fn test_migration_allocates_from_the_given_mark(
    #[case] start: u64,
    #[case] expected: Vec<std::ops::Range<u64>>,
) {
    let mut fragments: Vec<Fragment> = [4usize, 6]
        .iter()
        .enumerate()
        .map(|(i, rows)| {
            let mut f = Fragment::new(i as u64);
            f.physical_rows = Some(*rows);
            f
        })
        .collect();

    let next = Dataset::assign_stable_row_ids_for_migration(&mut fragments, start).unwrap();
    assert_eq!(next, expected.last().unwrap().end);

    let sequences: Vec<Vec<u64>> = fragments
        .iter()
        .map(|f| {
            let RowIdMeta::Inline(data) = f.row_id_meta.as_ref().unwrap() else {
                panic!("migration writes inline row id meta");
            };
            read_row_ids(data).unwrap().iter().collect()
        })
        .collect();
    let expected: Vec<Vec<u64>> = expected.into_iter().map(|r| r.collect()).collect();
    assert_eq!(sequences, expected);
}

#[tokio::test]
async fn test_count_rows_falls_back_to_files() {
    // Three fragments of 10 rows, 2 rows deleted from each.
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "id",
        DataType::Int64,
        false,
    )]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int64Array::from_iter_values(0..30))],
    )
    .unwrap();
    let write_params = WriteParams {
        max_rows_per_file: 10,
        ..Default::default()
    };
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(vec![Ok(batch)], schema),
        "memory://count_rows_partial_counts",
        Some(write_params),
    )
    .await
    .unwrap();
    dataset.delete("id % 10 < 2").await.unwrap();
    assert_eq!(dataset.count_rows(None).await.unwrap(), 24);

    // Drop the physical row count from one fragment and the deletion count
    // from another, as manifests written by old versions may have; those
    // are counted from their files and the third from the manifest.
    let mut manifest = dataset.manifest.as_ref().clone();
    let mut fragments = manifest.fragments.as_ref().clone();
    fragments[0].physical_rows = None;
    fragments[1]
        .deletion_file
        .as_mut()
        .unwrap()
        .num_deleted_rows = None;
    manifest.fragments = Arc::new(fragments);
    dataset.manifest = Arc::new(manifest);
    assert_eq!(dataset.count_rows(None).await.unwrap(), 24);
    assert_eq!(dataset.count_deleted_rows().await.unwrap(), 6);

    // A fragment without data files is valid when the manifest carries a
    // trustworthy row count (as when the only physical column is dropped);
    // the cached count then supplies the length.
    let mut no_files = dataset.clone();
    let mut manifest = no_files.manifest.as_ref().clone();
    let mut fragments = manifest.fragments.as_ref().clone();
    fragments[2].files.clear();
    manifest.fragments = Arc::new(fragments);
    no_files.manifest = Arc::new(manifest);
    assert_eq!(no_files.count_rows(None).await.unwrap(), 24);

    // Without a writer version the cached count of a file-less fragment is not
    // trusted (#1531), so count_rows reports an error.
    let mut manifest = no_files.manifest.as_ref().clone();
    manifest.writer_version = None;
    no_files.manifest = Arc::new(manifest);
    let err = no_files.count_rows(None).await.unwrap_err();
    assert!(matches!(err, Error::NotFound { .. }), "{err}");

    // Without a writer version no physical row count in the manifest is
    // trusted (#1531), not even one smaller than the deletion count.
    let mut manifest = dataset.manifest.as_ref().clone();
    manifest.writer_version = None;
    let mut fragments = manifest.fragments.as_ref().clone();
    fragments[2].physical_rows = Some(1);
    manifest.fragments = Arc::new(fragments);
    dataset.manifest = Arc::new(manifest);
    assert_eq!(
        crate::dataset::fragment_slice_planning_metadata(
            dataset.manifest(),
            &dataset.fragments()[2]
        ),
        (None, false)
    );
    assert_eq!(dataset.count_rows(None).await.unwrap(), 24);
}
