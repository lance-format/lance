// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Cleanup tests for indices.

use super::*;
use lance_core::datatypes::FieldId;

async fn write_dummy_index_artifact(dataset: &Dataset, uuid: Uuid) -> Result<()> {
    let index_dir = dataset.indices_dir().join(uuid.to_string());
    dataset
        .table_state
        .object_store
        .as_ref()
        .put(&index_dir.clone().join("index.idx"), b"idx")
        .await?;
    dataset
        .table_state
        .object_store
        .as_ref()
        .put(&index_dir.clone().join("auxiliary.idx"), b"aux")
        .await?;
    Ok(())
}

async fn write_dummy_staging_partial(
    dataset: &Dataset,
    staging_uuid: Uuid,
    shard_uuid: Uuid,
) -> Result<()> {
    let shard_dir = dataset
        .indices_dir()
        .join(staging_uuid.to_string())
        .join(format!("partial_{}", shard_uuid));
    dataset
        .table_state
        .object_store
        .as_ref()
        .put(&shard_dir.clone().join("index.idx"), b"idx")
        .await?;
    dataset
        .table_state
        .object_store
        .as_ref()
        .put(&shard_dir.clone().join("auxiliary.idx"), b"aux")
        .await?;
    Ok(())
}

fn dummy_index_metadata(
    dataset: &Dataset,
    field_id: i32,
    uuid: Uuid,
    fragment_bitmap: impl IntoIterator<Item = u32>,
) -> IndexMetadata {
    IndexMetadata {
        uuid,
        name: "some_index".to_string(),
        fields: vec![FieldId::from(field_id)],
        covering_fields: vec![],
        dataset_version: dataset.version().version,
        fragment_bitmap: Some(fragment_bitmap.into_iter().collect()),
        index_details: None,
        index_version: IndexType::Vector.version(),
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    }
}

#[tokio::test]
async fn cleanup_removes_preexisting_empty_index_directories() {
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();

    let mut dataset = fixture.open().await.unwrap();
    let field_id = dataset.schema().field("indexable").unwrap().id;
    let stale_uuid = Uuid::new_v4();
    let nested_stale_uuid = Uuid::new_v4();
    let referenced_uuid = Uuid::new_v4();

    std::fs::create_dir_all(fixture.local_index_dir(stale_uuid)).unwrap();
    std::fs::create_dir_all(
        fixture
            .local_index_dir(nested_stale_uuid)
            .join("empty_nested_dir"),
    )
    .unwrap();
    std::fs::create_dir_all(fixture.local_index_dir(referenced_uuid)).unwrap();

    let referenced_index = dummy_index_metadata(&dataset, field_id.get(), referenced_uuid, [0_u32]);
    let create_index_tx = Transaction::new(
        dataset.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![referenced_index],
            removed_indices: vec![],
        },
        None,
    );
    dataset
        .apply_commit(create_index_tx, &Default::default(), &Default::default())
        .await
        .unwrap();

    let real_now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap();
    MockClock::set_system_time(real_now + TimeDelta::try_days(10).unwrap().to_std().unwrap());
    let in_progress_uuid = Uuid::new_v4();
    write_dummy_index_artifact(&dataset, in_progress_uuid)
        .await
        .unwrap();
    let in_progress_empty_dir = fixture
        .local_index_dir(in_progress_uuid)
        .join("empty_in_progress_dir");
    std::fs::create_dir_all(&in_progress_empty_dir).unwrap();

    let removed = fixture
        .run_cleanup(utc_now() - TimeDelta::try_days(7).unwrap())
        .await
        .unwrap();

    assert_eq!(removed.index_files_removed, 0);
    assert!(!fixture.local_index_dir(stale_uuid).exists());
    assert!(!fixture.local_index_dir(nested_stale_uuid).exists());
    assert!(fixture.local_index_dir(referenced_uuid).exists());
    assert!(fixture.local_index_dir(in_progress_uuid).exists());
    assert!(in_progress_empty_dir.exists());
}

#[rstest]
#[case::default_policy(false, true)]
#[case::delete_unverified(true, false)]
#[tokio::test]
async fn cleanup_applies_unverified_policy_to_fresh_empty_index_directory(
    #[case] delete_unverified: bool,
    #[case] should_preserve: bool,
) {
    let real_now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap();
    MockClock::set_system_time(real_now);

    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    let in_progress_dir = fixture.local_index_dir(Uuid::new_v4());
    std::fs::create_dir_all(&in_progress_dir).unwrap();

    fixture
        .run_cleanup_with_override(
            utc_now() - TimeDelta::try_days(7).unwrap(),
            Some(delete_unverified),
            None,
        )
        .await
        .unwrap();

    assert_eq!(in_progress_dir.exists(), should_preserve);
}

#[cfg(unix)]
#[rstest]
#[case::indices("_indices")]
#[case::sidecars("data")]
#[tokio::test]
async fn cleanup_does_not_remove_empty_directory_through_symlink(#[case] subtree: &str) {
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();

    let outside = tempfile::tempdir().unwrap();
    let outside_empty_dir = outside.path().join("must_remain");
    std::fs::create_dir_all(&outside_empty_dir).unwrap();

    let link_path = std::path::Path::new(fixture.tmpdir.as_str())
        .join("my_db")
        .join(subtree)
        .join(Uuid::new_v4().to_string());
    std::fs::create_dir_all(link_path.parent().unwrap()).unwrap();
    std::os::unix::fs::symlink(outside.path(), &link_path).unwrap();

    fixture
        .run_cleanup_with_override(utc_now(), Some(true), None)
        .await
        .unwrap();

    assert!(outside_empty_dir.exists());
    assert!(link_path.is_symlink());
}

#[tokio::test]
async fn cleanup_old_replaced_segment_keeps_still_referenced_segments() {
    // Real segments: a commit reads the index files of the vector segments
    // that share a name.
    async fn build_segment(dataset: &mut Dataset, name: &str, fragment: u32) -> IndexMetadata {
        dataset
            .create_index_builder(
                &["indexable"],
                IndexType::Vector,
                &VectorIndexParams::ivf_flat(1, MetricType::L2),
            )
            .name(name.to_string())
            .fragments(vec![fragment])
            .execute_uncommitted()
            .await
            .unwrap()
    }

    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    fixture.append_some_data().await.unwrap();
    fixture.append_some_data().await.unwrap();

    let mut dataset = fixture.open().await.unwrap();
    let fragments = dataset
        .get_fragments()
        .iter()
        .map(|fragment| fragment.id() as u32)
        .collect::<Vec<_>>();

    let index_a = build_segment(&mut dataset, "some_index", fragments[0]).await;
    let index_b = build_segment(&mut dataset, "some_index", fragments[1]).await;
    let seg_a = index_a.uuid;
    let seg_b = index_b.uuid;
    let initial_tx = Transaction::new(
        dataset.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![index_a.clone(), index_b.clone()],
            removed_indices: vec![],
        },
        None,
    );
    dataset
        .apply_commit(initial_tx, &Default::default(), &Default::default())
        .await
        .unwrap();

    MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());

    // A build may not take the name of an existing index.
    let mut index_c = build_segment(&mut dataset, "worker_idx", fragments[2]).await;
    index_c.name = "some_index".to_string();
    let seg_c = index_c.uuid;
    let replace_tx = Transaction::new(
        dataset.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![index_c.clone()],
            removed_indices: vec![index_a.clone()],
        },
        None,
    );
    dataset
        .apply_commit(replace_tx, &Default::default(), &Default::default())
        .await
        .unwrap();

    // Cleanup counts every object under the retired segment, including its
    // staged coverage receipt, which is outside the manifest's file list.
    let retired_files = dataset
        .table_state
        .object_store
        .list(Some(dataset.indices_dir().join(seg_a.to_string())))
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let removed = fixture
        .run_cleanup(utc_now() - TimeDelta::try_days(7).unwrap())
        .await
        .unwrap();

    assert_eq!(removed.index_files_removed, retired_files.len() as u64);
    assert!(!fixture.local_index_dir(seg_a).exists());
    assert!(
        !dataset
            .table_state
            .object_store
            .as_ref()
            .exists(
                &dataset
                    .indices_dir()
                    .clone()
                    .join(seg_a.to_string())
                    .join("index.idx")
            )
            .await
            .unwrap()
    );
    assert!(
        dataset
            .table_state
            .object_store
            .as_ref()
            .exists(
                &dataset
                    .indices_dir()
                    .clone()
                    .join(seg_b.to_string())
                    .join("index.idx")
            )
            .await
            .unwrap()
    );
    assert!(
        dataset
            .table_state
            .object_store
            .as_ref()
            .exists(
                &dataset
                    .indices_dir()
                    .clone()
                    .join(seg_c.to_string())
                    .join("index.idx")
            )
            .await
            .unwrap()
    );
}

#[tokio::test]
async fn cleanup_recent_replaced_index_with_short_retention() {
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();
    fixture.append_some_data().await.unwrap();

    let mut dataset = fixture.open().await.unwrap();
    let field_id = dataset.schema().field("indexable").unwrap().id;
    let old_uuid = Uuid::new_v4();
    let current_uuid = Uuid::new_v4();

    let old_index = dummy_index_metadata(&dataset, field_id.get(), old_uuid, [0_u32, 1]);
    dataset
        .apply_commit(
            Transaction::new(
                dataset.manifest.version,
                Operation::CreateIndex {
                    new_indices: vec![old_index.clone()],
                    removed_indices: vec![],
                },
                None,
            ),
            &Default::default(),
            &Default::default(),
        )
        .await
        .unwrap();

    MockClock::set_system_time(TimeDelta::try_minutes(1).unwrap().to_std().unwrap());
    let current_index = dummy_index_metadata(&dataset, field_id.get(), current_uuid, [0_u32, 1]);
    dataset
        .apply_commit(
            Transaction::new(
                dataset.manifest.version,
                Operation::CreateIndex {
                    new_indices: vec![current_index],
                    removed_indices: vec![old_index],
                },
                None,
            ),
            &Default::default(),
            &Default::default(),
        )
        .await
        .unwrap();

    // Model index artifacts whose storage timestamp is newer than the retained
    // manifest. UUID verification must not be hidden by the manifest cutoff.
    MockClock::set_system_time(TimeDelta::try_minutes(2).unwrap().to_std().unwrap());
    write_dummy_index_artifact(&dataset, old_uuid)
        .await
        .unwrap();
    write_dummy_index_artifact(&dataset, current_uuid)
        .await
        .unwrap();

    let short_retention = TimeDelta::try_seconds(30).unwrap();
    let removed = fixture
        .run_cleanup(utc_now() - short_retention)
        .await
        .unwrap();
    assert_eq!(removed.old_versions, 3);
    assert_eq!(removed.index_files_removed, 2);

    let old_index_file = dataset
        .indices_dir()
        .join(old_uuid.to_string())
        .join("index.idx");
    let current_index_file = dataset
        .indices_dir()
        .join(current_uuid.to_string())
        .join("index.idx");
    assert!(
        !dataset
            .table_state
            .object_store
            .as_ref()
            .exists(&old_index_file)
            .await
            .unwrap()
    );
    assert!(
        dataset
            .table_state
            .object_store
            .as_ref()
            .exists(&current_index_file)
            .await
            .unwrap()
    );
}

#[tokio::test]
async fn cleanup_old_uncommitted_index_artifacts() {
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();

    let dataset = fixture.open().await.unwrap();
    let staging_uuid = Uuid::new_v4();
    let shard_uuid = Uuid::new_v4();
    let built_segment_uuid = Uuid::new_v4();

    write_dummy_staging_partial(&dataset, staging_uuid, shard_uuid)
        .await
        .unwrap();
    write_dummy_index_artifact(&dataset, built_segment_uuid)
        .await
        .unwrap();

    MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());

    let removed = fixture
        .run_cleanup(utc_now() - TimeDelta::try_days(7).unwrap())
        .await
        .unwrap();

    assert_eq!(removed.old_versions, 0);
    assert_eq!(removed.index_files_removed, 4);
    assert!(!fixture.local_index_dir(staging_uuid).exists());
    assert!(!fixture.local_index_dir(built_segment_uuid).exists());
    assert!(
        !dataset
            .table_state
            .object_store
            .as_ref()
            .exists(
                &dataset
                    .indices_dir()
                    .clone()
                    .join(staging_uuid.to_string())
                    .join(format!("partial_{}", shard_uuid))
                    .join("index.idx"),
            )
            .await
            .unwrap()
    );
    assert!(
        !dataset
            .table_state
            .object_store
            .as_ref()
            .exists(
                &dataset
                    .indices_dir()
                    .clone()
                    .join(built_segment_uuid.to_string())
                    .join("index.idx"),
            )
            .await
            .unwrap()
    );
}
