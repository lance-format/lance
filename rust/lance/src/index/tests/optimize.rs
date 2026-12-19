// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::dataset::transaction::RewriteGroup;
use crate::index::frag_reuse::{
    MissingCoverageReason, frag_reuse_entry_appending, segment_coverage_reason,
};
use crate::index::frag_reuse_reader::tests::{persist_fixture, prepare_partition};

#[tokio::test]
async fn fm_optimize_under_tagged_history_preserves_usable_coverage() {
    let mut dataset = gen_batch()
        .col("i", array::step::<Int32Type>())
        .col(
            "text",
            array::cycle_utf8_literals(&["hello world", "lance"]),
        )
        .into_ram_dataset(FragmentCount(4), FragmentRowCount(2))
        .await
        .unwrap();
    dataset
        .create_index(
            &["text"],
            IndexType::Fm,
            Some("text_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::Fm),
            false,
        )
        .await
        .unwrap();
    dataset
        .apply_commit(
            Transaction::new(
                dataset.manifest.version,
                Operation::ReserveFragments { num_fragments: 2 },
                None,
            ),
            &Default::default(),
            &Default::default(),
        )
        .await
        .unwrap();
    let old_fragments = dataset.fragments()[..2].to_vec();
    let (transition, new_fragments) = prepare_partition(&dataset, &[0, 1], 4).await;
    let frag_reuse_index = Some(
        frag_reuse_entry_appending(&dataset, vec![transition])
            .await
            .unwrap(),
    );
    dataset
        .apply_commit(
            Transaction::new(
                dataset.manifest.version,
                Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments,
                        new_fragments,
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index,
                },
                None,
            ),
            &Default::default(),
            &Default::default(),
        )
        .await
        .unwrap();

    let before = dataset.load_indices_by_name("text_idx").await.unwrap();
    assert_eq!(before.len(), 1);
    assert_eq!(
        before[0].fragment_bitmap,
        Some(RoaringBitmap::from_iter([2, 3]))
    );
    assert_eq!(
        segment_coverage_reason(&dataset, &before[0]).await.unwrap(),
        None
    );
    assert_eq!(
        dataset.unindexed_fragments("text_idx").await.unwrap().len(),
        2
    );

    // Repeated maintenance must keep the directly readable segment rather than
    // replace it with one the reader excludes for covering destinations 4 and 5.
    for _ in 0..2 {
        dataset
            .optimize_indices(&OptimizeOptions::default())
            .await
            .unwrap();
        assert_eq!(
            dataset.load_indices_by_name("text_idx").await.unwrap(),
            before
        );
        assert_eq!(
            dataset.unindexed_fragments("text_idx").await.unwrap().len(),
            2
        );
        dataset.index_statistics("text_idx").await.unwrap();
    }

    let plan = crate::index::optimize::plan_optimize_indices(&dataset, &OptimizeOptions::default())
        .await
        .unwrap();
    assert!(plan.tasks.is_empty());
    assert!(plan.merges.is_empty());

    let error = dataset
        .optimize_indices(&OptimizeOptions::default().index_names(vec!["text_idx".into()]))
        .await
        .unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }), "{error}");
    assert!(
        error.to_string().contains("cannot be translated"),
        "{error}"
    );

    // Retaining history must not block a rebuild once its destinations are gone.
    dataset.delete("i < 4").await.unwrap();
    assert!(
        dataset
            .load_indices()
            .await
            .unwrap()
            .iter()
            .any(lance_table::system_index::frag_reuse::metadata::is_tagged)
    );
    let appended = gen_batch()
        .col("i", array::step::<Int32Type>())
        .col(
            "text",
            array::cycle_utf8_literals(&["hello world", "lance"]),
        )
        .into_reader_rows(RowCount::from(2), BatchCount::from(1));
    dataset.append(appended, None).await.unwrap();

    let bounded = OptimizeOptions::default().max_rows_per_task(Some(2));
    let plan = crate::index::optimize::plan_optimize_indices(&dataset, &bounded)
        .await
        .unwrap();
    assert!(plan.tasks.is_empty() && plan.merges.is_empty());
    let error = dataset
        .optimize_indices(&bounded.index_names(vec!["text_idx".into()]))
        .await
        .unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }), "{error}");
    assert!(error.to_string().contains("as a split build"), "{error}");

    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    assert!(
        dataset
            .unindexed_fragments("text_idx")
            .await
            .unwrap()
            .is_empty()
    );
    dataset.index_statistics("text_idx").await.unwrap();
}

#[rstest]
#[case::unsupported(false, MissingCoverageReason::Unsupported)]
#[case::withdrawn(false, MissingCoverageReason::Withdrawn)]
#[case::empty(true, MissingCoverageReason::Withdrawn)]
#[tokio::test]
async fn test_optimize_skips_an_index_without_fragment_reuse_translation(
    #[case] is_empty: bool,
    #[case] expected_reason: MissingCoverageReason,
) {
    let mut dataset = gen_batch()
        .col("i", array::step::<Int32Type>())
        .col(
            "text",
            array::cycle_utf8_literals(&["hello world", "lance"]),
        )
        .into_ram_dataset(
            FragmentCount(if is_empty { 0 } else { 2 }),
            FragmentRowCount(2),
        )
        .await
        .unwrap();
    let fm_params = ScalarIndexParams::for_builtin(BuiltinIndexType::Fm);
    dataset
        .create_index(
            &["text"],
            IndexType::Fm,
            Some("text_idx".into()),
            &fm_params,
            false,
        )
        .await
        .unwrap();
    let original = load_all_indices_by_name(&dataset, "text_idx")
        .await
        .unwrap()[0]
        .clone();
    if is_empty {
        assert_eq!(dataset.count_rows(None).await.unwrap(), 0);
        let reader = gen_batch()
            .col("i", array::step::<Int32Type>())
            .col(
                "text",
                array::cycle_utf8_literals(&["hello world", "lance"]),
            )
            .into_reader_rows(RowCount::from(2), BatchCount::from(2));
        dataset
            .append(
                reader,
                Some(WriteParams {
                    max_rows_per_file: 2,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
    }
    dataset
        .create_index(
            &["i"],
            IndexType::BTree,
            Some("i_idx".into()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    dataset
        .apply_commit(
            Transaction::new(
                dataset.manifest.version,
                Operation::ReserveFragments { num_fragments: 2 },
                None,
            ),
            &Default::default(),
            &Default::default(),
        )
        .await
        .unwrap();
    let old_fragments = dataset.fragments().to_vec();
    let (transition, new_fragments) = prepare_partition(&dataset, &[0, 1], 2).await;
    let frag_reuse_index = Some(
        frag_reuse_entry_appending(&dataset, vec![transition])
            .await
            .unwrap(),
    );
    dataset
        .apply_commit(
            Transaction::new(
                dataset.manifest.version,
                Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments,
                        new_fragments,
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index,
                },
                None,
            ),
            &Default::default(),
            &Default::default(),
        )
        .await
        .unwrap();

    let appended = gen_batch()
        .col("i", array::step::<Int32Type>())
        .col(
            "text",
            array::cycle_utf8_literals(&["hello world", "lance"]),
        )
        .into_reader_rows(RowCount::from(2), BatchCount::from(1));
    dataset.append(appended, None).await.unwrap();

    // A sibling on a fragment outside the rewrite history is directly readable.
    // It must also be preserved when the old segment cannot be translated.
    let sibling = dataset
        .create_index_builder(&["text"], IndexType::Fm, &fm_params)
        .name("text_idx".into())
        .fragments(vec![4])
        .replace(true)
        .execute_uncommitted()
        .await
        .unwrap();
    dataset
        .apply_commit(
            Transaction::new(
                dataset.manifest.version,
                Operation::CreateIndex {
                    new_indices: vec![sibling],
                    removed_indices: vec![],
                },
                None,
            ),
            &Default::default(),
            &Default::default(),
        )
        .await
        .unwrap();
    if expected_reason == MissingCoverageReason::Unsupported {
        // Current compaction withdraws this coverage. Preserve a fixture with
        // retained coverage to exercise readers of existing tagged histories.
        let mut indices = crate::index::loading::load_all_indices(&dataset)
            .await
            .unwrap()
            .as_ref()
            .clone();
        let segment = indices
            .iter_mut()
            .find(|segment| segment.uuid == original.uuid)
            .unwrap();
        *segment = original;
        persist_fixture(&mut dataset, indices).await;
    }
    let before = load_all_indices_by_name(&dataset, "text_idx")
        .await
        .unwrap();
    assert_eq!(before.len(), 2);
    assert_eq!(
        segment_coverage_reason(&dataset, &before[0]).await.unwrap(),
        Some(expected_reason)
    );
    assert_eq!(
        segment_coverage_reason(&dataset, &before[1]).await.unwrap(),
        None
    );

    let plan = crate::index::optimize::plan_optimize_indices(&dataset, &OptimizeOptions::default())
        .await
        .unwrap();
    assert_eq!(plan.tasks.len(), 1);
    assert_eq!(plan.tasks[0].reference.name, "i_idx");
    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    assert_eq!(
        load_all_indices_by_name(&dataset, "text_idx")
            .await
            .unwrap(),
        before
    );
    assert!(
        dataset
            .unindexed_fragments("i_idx")
            .await
            .unwrap()
            .is_empty()
    );
    dataset.validate().await.unwrap();

    let error = dataset
        .optimize_indices(&OptimizeOptions::default().index_names(vec!["text_idx".into()]))
        .await
        .unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }), "{error}");
    assert!(
        error.to_string().contains("cannot be translated"),
        "{error}"
    );
}

#[tokio::test]
async fn test_optimize_trains_vector_definition_under_tagged_history() {
    let mut dataset = gen_batch()
        .col("i", array::step::<Int32Type>())
        .col("vec", array::rand_vec::<Float32Type>(Dimension::from(4)))
        .into_ram_dataset(FragmentCount(2), FragmentRowCount(4))
        .await
        .unwrap();
    dataset
        .create_index_builder(
            &["vec"],
            IndexType::Vector,
            &VectorIndexParams::ivf_flat(1, MetricType::L2),
        )
        .name("vec_idx".into())
        .train(false)
        .await
        .unwrap();
    dataset
        .apply_commit(
            Transaction::new(
                dataset.manifest.version,
                Operation::ReserveFragments { num_fragments: 2 },
                None,
            ),
            &Default::default(),
            &Default::default(),
        )
        .await
        .unwrap();
    let old_fragments = dataset.fragments().to_vec();
    let (transition, new_fragments) = prepare_partition(&dataset, &[0, 1], 2).await;
    let frag_reuse_index = Some(
        frag_reuse_entry_appending(&dataset, vec![transition])
            .await
            .unwrap(),
    );
    dataset
        .apply_commit(
            Transaction::new(
                dataset.manifest.version,
                Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments,
                        new_fragments,
                    }],
                    rewritten_indices: vec![],
                    frag_reuse_index,
                },
                None,
            ),
            &Default::default(),
            &Default::default(),
        )
        .await
        .unwrap();
    let before = load_all_indices_by_name(&dataset, "vec_idx").await.unwrap();
    assert_eq!(before.len(), 1);
    assert!(crate::index::append::is_definition_only_segment(&before[0]));
    assert_eq!(
        segment_coverage_reason(&dataset, &before[0]).await.unwrap(),
        Some(MissingCoverageReason::Withdrawn)
    );
    let plan = crate::index::optimize::plan_optimize_indices(&dataset, &OptimizeOptions::default())
        .await
        .unwrap();
    assert_eq!(plan.tasks.len(), 1);
    assert_eq!(plan.tasks[0].reference.name, "vec_idx");

    dataset
        .optimize_indices(&OptimizeOptions::default())
        .await
        .unwrap();
    let after = dataset.load_indices_by_name("vec_idx").await.unwrap();
    assert_eq!(after.len(), 1);
    assert_ne!(after[0].uuid, before[0].uuid);
    assert_eq!(
        after[0].fragment_bitmap.as_ref().unwrap(),
        dataset.table_state.fragment_bitmap.as_ref()
    );
    dataset.validate().await.unwrap();

    let rows = dataset.scan().try_into_batch().await.unwrap();
    let query = rows["vec"].as_fixed_size_list().value(0);
    let expected = dataset
        .scan()
        .nearest("vec", query.as_ref(), 4)
        .unwrap()
        .use_index(false)
        .project(&["i"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let actual = dataset
        .scan()
        .nearest("vec", query.as_ref(), 4)
        .unwrap()
        .project(&["i"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let expected = expected["i"].as_primitive::<Int32Type>();
    let actual = actual["i"].as_primitive::<Int32Type>();
    let hits = actual
        .values()
        .iter()
        .filter(|id| expected.values().contains(id))
        .count();
    let recall = hits as f64 / expected.len() as f64;
    assert_eq!(recall, 1.0);
}
