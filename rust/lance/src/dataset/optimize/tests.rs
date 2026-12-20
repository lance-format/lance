// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compaction tests that need crate-private hooks. The rest of the compaction
//! tests live in the `maintenance_suite` integration target.

use std::borrow::Cow;
use std::collections::HashMap;
use std::io::Cursor;

use lance_index::frag_reuse::{CompactFragReuseIndexHandle, FRAG_REUSE_INDEX_NAME};
use lance_index::scalar::ScalarIndexParams;
use lance_index::{Index, IndexType};
use lance_table::format::Fragment;
use lance_table_runtime::optimize::commit::reserve_fragment_ids;
use lance_testing::datagen::{BatchGenerator, IncrementingInt32, RandomVector};
use roaring::{RoaringBitmap, RoaringTreemap};

use super::*;
use crate::dataset::WriteParams;
use crate::dataset::optimize::remapping::{transpose_row_addrs, transpose_row_ids_from_digest};
use crate::index::DatasetIndexExt;
use crate::index::frag_reuse::{load_frag_reuse_index_details, open_frag_reuse_index};

async fn create_scalar_index(dataset: &mut Dataset, col: &str, replace: bool) {
    dataset
        .create_index(
            &[col],
            IndexType::Scalar,
            Some("scalar".into()),
            &ScalarIndexParams::default(),
            replace,
        )
        .await
        .unwrap();
}

#[tokio::test]
async fn test_defer_index_remap() {
    let mut data_gen = BatchGenerator::new()
        .col(Box::new(
            RandomVector::new().vec_width(128).named("vec".to_owned()),
        ))
        .col(Box::new(IncrementingInt32::new().named("i".to_owned())));

    let mut dataset = Dataset::write(
        data_gen.batch(6_000),
        "memory://test/table",
        Some(WriteParams {
            max_rows_per_file: 1_000, // 6 files
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Create another same dataset to mimic behavior without deferred index remap
    let mut data_gen2 = BatchGenerator::new()
        .col(Box::new(
            RandomVector::new().vec_width(128).named("vec".to_owned()),
        ))
        .col(Box::new(IncrementingInt32::new().named("i".to_owned())));

    let mut dataset2 = Dataset::write(
        data_gen2.batch(6_000),
        "memory://test/table",
        Some(WriteParams {
            max_rows_per_file: 1_000, // 6 files
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Delete some rows to create deletions
    dataset.delete("i < 500").await.unwrap();
    dataset2.delete("i < 500").await.unwrap();

    // Create the same scalar index on both datasets so deferred and immediate
    // remapping are compared under the same conditions.
    create_scalar_index(&mut dataset, "i", false).await;
    create_scalar_index(&mut dataset2, "i", false).await;

    // Verify the initial state - no fragment reuse index should exist
    let initial_indices = dataset.load_indices().await.unwrap();
    assert_eq!(initial_indices.len(), 1);
    assert_eq!(initial_indices[0].name, "scalar");

    // Store the original scalar index UUID for comparison
    let original_scalar_uuid = initial_indices[0].uuid;

    // Plan and execute compaction manually
    let options = CompactionOptions {
        target_rows_per_fragment: 2_000,
        defer_index_remap: true,
        ..Default::default()
    };
    let options2 = CompactionOptions {
        target_rows_per_fragment: 2_000,
        defer_index_remap: false,
        ..Default::default()
    };

    let plan = plan_compaction(&dataset, &options).await.unwrap();
    let plan2 = plan_compaction(&dataset2, &options2).await.unwrap();

    let mut expected_all_old_frag_ids = Vec::new();
    let mut expected_all_new_frag_ids = Vec::new();
    let mut expected_all_new_frag_bitmap = RoaringBitmap::new();
    let mut expected_all_row_id_map = HashMap::new();
    let mut deferred_results = Vec::new();
    let mut immediate_results = Vec::new();

    for (task, task2) in plan.tasks().iter().zip(plan2.tasks()) {
        let deferred_result = rewrite_files(Cow::Borrowed(&dataset), task.clone(), &options)
            .await
            .unwrap();
        let immediate_result = rewrite_files(Cow::Borrowed(&dataset2), task2.clone(), &options2)
            .await
            .unwrap();

        // Both should produce row_addrs (address-style row IDs)
        assert!(deferred_result.row_addrs.is_some());
        assert!(!deferred_result.row_addrs.as_ref().unwrap().is_empty());
        assert!(!deferred_result.row_addrs.as_ref().unwrap().is_empty());
        assert!(!deferred_result.original_fragments.is_empty());
        assert!(!deferred_result.new_fragments.is_empty());

        assert!(immediate_result.row_addrs.is_some());
        assert!(!immediate_result.original_fragments.is_empty());
        assert!(!immediate_result.new_fragments.is_empty());

        // Both should capture the same row addresses
        assert_eq!(deferred_result.row_addrs, immediate_result.row_addrs);

        deferred_results.push(deferred_result);
        immediate_results.push(immediate_result);
    }

    // Reserve fragment IDs for immediate results to build expected values
    {
        let frags: Vec<&mut Fragment> = immediate_results
            .iter_mut()
            .flat_map(|r| r.new_fragments.iter_mut())
            .collect();
        reserve_fragment_ids(
            &dataset2.table_view().to_table(),
            frags.into_iter(),
            &LanceCompactionHooks::new(&dataset2, None).runtime(),
        )
        .await
        .unwrap();
    }

    // Build expected values by transposing using the immediate results
    for immediate_result in &immediate_results {
        let row_addrs_bytes = immediate_result.row_addrs.as_ref().unwrap();
        let row_addrs =
            RoaringTreemap::deserialize_from(&mut Cursor::new(row_addrs_bytes)).unwrap();
        let transposed = transpose_row_addrs(
            row_addrs,
            &immediate_result.original_fragments,
            &immediate_result.new_fragments,
        );
        expected_all_row_id_map.extend(transposed);
        immediate_result.new_fragments.iter().for_each(|frag| {
            expected_all_new_frag_bitmap.insert(frag.id as u32);
        });
        expected_all_new_frag_ids.extend(
            immediate_result
                .new_fragments
                .iter()
                .map(|s| s.id)
                .collect::<Vec<_>>(),
        );
        expected_all_old_frag_ids.extend(
            immediate_result
                .original_fragments
                .iter()
                .map(|s| s.id)
                .collect::<Vec<_>>(),
        );
    }

    // Now commit the first compaction (using deferred results)
    let first_metrics = commit_compaction(
        &mut dataset,
        deferred_results.clone(),
        Arc::new(DatasetIndexRemapperOptions::default()),
        &options,
    )
    .await
    .unwrap();

    // Verify compaction happened
    assert!(first_metrics.fragments_removed > 0);
    assert!(first_metrics.fragments_added > 0);

    // Load and verify the fragment reuse index content
    let Some(frag_reuse_index_meta) = dataset
        .load_index_by_name(FRAG_REUSE_INDEX_NAME)
        .await
        .unwrap()
    else {
        panic!("Fragment reuse index must be available");
    };

    assert_eq!(
        frag_reuse_index_meta.fragment_bitmap.clone().unwrap(),
        expected_all_new_frag_bitmap
    );
    let frag_reuse_details = load_frag_reuse_index_details(&dataset, &frag_reuse_index_meta)
        .await
        .unwrap();
    let frag_reuse_index =
        open_frag_reuse_index(frag_reuse_index_meta.uuid, frag_reuse_details.as_ref())
            .await
            .unwrap();
    let stats = CompactFragReuseIndexHandle(Arc::new(frag_reuse_index.clone()))
        .statistics()
        .unwrap();
    assert_eq!(
        serde_json::to_string(&stats).unwrap(),
        dataset
            .index_statistics(FRAG_REUSE_INDEX_NAME)
            .await
            .unwrap()
    );

    // Verify the index has one version with the correct dataset version
    let compaction_version = &frag_reuse_index.details.versions[0];
    assert_eq!(frag_reuse_index.details.versions.len(), 1);
    assert_eq!(
        compaction_version.dataset_version,
        frag_reuse_index_meta.dataset_version
    );

    // Verify the index compaction version information matches the RewriteResults
    let mut compacted_all_old_frag_digests = Vec::new();
    let mut compacted_all_new_frag_digests = Vec::new();
    let mut transposed_map = HashMap::new();
    for group in compaction_version.groups.iter() {
        let changed_row_addr_bytes = &group.changed_row_addrs;
        let mut cursor = Cursor::new(&changed_row_addr_bytes);
        let changed_row_addrs = RoaringTreemap::deserialize_from(&mut cursor).unwrap();
        compacted_all_old_frag_digests.extend(group.old_frags.clone());
        compacted_all_new_frag_digests.extend(group.new_frags.clone());

        let group_transposed_map =
            transpose_row_ids_from_digest(changed_row_addrs, &group.old_frags, &group.new_frags);
        transposed_map.extend(group_transposed_map);
    }
    assert_eq!(transposed_map, expected_all_row_id_map);
    assert_eq!(
        compacted_all_old_frag_digests
            .iter()
            .map(|f| f.id)
            .collect::<Vec<_>>(),
        expected_all_old_frag_ids
    );
    assert_eq!(
        compacted_all_new_frag_digests
            .iter()
            .map(|f| f.id)
            .collect::<Vec<_>>(),
        expected_all_new_frag_ids
    );

    // Verify the scalar index UUID is unchanged (it should not be remapped yet)
    let Some(current_scalar_index) = dataset.load_index_by_name("scalar").await.unwrap() else {
        panic!("scalar index must be available");
    };
    assert_eq!(current_scalar_index.uuid, original_scalar_uuid);
}
