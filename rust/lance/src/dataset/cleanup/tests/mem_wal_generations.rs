// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Cleanup of the data files of MemWAL generations.

use super::*;
use crate::dataset::mem_wal::DatasetMemWalExt;
use crate::dataset::mem_wal::compaction::mem_wal_base_name;
use lance_index::optimize::OptimizeOptions;
use lance_table::system_index::mem_wal::{
    CompactedSsTable, MEM_WAL_INDEX_NAME, MemWalIndexDetails, new_mem_wal_index_meta,
};

const SIDECAR: &str = "10000000000000000000000000000000.blob";

fn ids(ids: std::ops::Range<i32>) -> impl RecordBatchReader + Send + 'static {
    let schema = Arc::new(ArrowSchema::new(vec![Field::new(
        "id",
        DataType::Int32,
        false,
    )]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int32Array::from_iter_values(ids))],
    )
    .unwrap();
    RecordBatchIterator::new([Ok(batch)], schema)
}

async fn commit(dataset: Dataset, operation: Operation) -> Dataset {
    let transaction = Transaction::new(dataset.manifest.version, operation, None);
    CommitBuilder::new(Arc::new(dataset))
        .execute(transaction)
        .await
        .unwrap()
}

/// A table holding ids `0..10`, with a legacy (`_mem_wal/`) MemWAL.
async fn table_with_mem_wal(fixture: &MockDatasetFixture) -> Dataset {
    fixture.create_with_data(ids(0..10)).await.unwrap();
    let dataset = *fixture.open().await.unwrap();
    let mem_wal =
        new_mem_wal_index_meta(dataset.manifest.version, MemWalIndexDetails::default()).unwrap();
    commit(
        dataset,
        Operation::CreateIndex {
            new_indices: vec![mem_wal],
            removed_indices: vec![],
        },
    )
    .await
}

async fn compact(dataset: Dataset, shard: Uuid, generation: u64) -> Dataset {
    commit(
        dataset,
        Operation::UpdateMemWalState {
            dir_id: String::new(),
            compacted_sstables: vec![CompactedSsTable::new(shard, generation)],
        },
    )
    .await
}

/// Files of one flushed generation, relative to the object store.
struct Generation {
    folder: String,
    data_file: Path,
    sidecar: Path,
    /// Owned by the MemWAL garbage collector.
    mem_wal_owned: Vec<Path>,
}

impl Generation {
    fn sidecar_dir(&self, fixture: &MockDatasetFixture, shard: Uuid) -> std::path::PathBuf {
        let key = self
            .data_file
            .filename()
            .unwrap()
            .strip_suffix(".lance")
            .unwrap();
        std::path::Path::new(fixture.tmpdir.as_str())
            .join("my_db")
            .join("_mem_wal")
            .join(shard.to_string())
            .join(&self.folder)
            .join("data")
            .join(key)
    }
}

/// Flush `ids` as generation `generation` of `shard` and adopt its data file
/// in place through a base registered for the generation's `data/` directory,
/// as compaction by reference does.
async fn adopt_generation(
    fixture: &MockDatasetFixture,
    dataset: Dataset,
    shard: Uuid,
    generation: u64,
    rows: std::ops::Range<i32>,
) -> (Dataset, Generation) {
    adopt_generation_with(fixture, dataset, shard, generation, rows, false).await
}

/// [`adopt_generation`], with the base flagged `remove_when_unreferenced` as
/// compaction by reference registers it when `removable`.
async fn adopt_generation_with(
    fixture: &MockDatasetFixture,
    dataset: Dataset,
    shard: Uuid,
    generation: u64,
    rows: std::ops::Range<i32>,
    removable: bool,
) -> (Dataset, Generation) {
    let folder = format!("a1b2c3d4_gen_{generation}");
    let name = mem_wal_base_name("", &shard, &folder);
    let mut base = BasePath::new(
        0,
        format!("{}/_mem_wal/{shard}/{folder}/data", fixture.dataset_path),
        Some(name.clone()),
        false,
    );
    base.remove_when_unreferenced = removable;
    let dataset = Arc::new(dataset).add_bases(vec![base], None).await.unwrap();
    let base_id = dataset
        .manifest
        .base_paths
        .values()
        .find(|base| base.name.as_deref() == Some(name.as_str()))
        .unwrap()
        .id;
    let dataset = Dataset::write(
        ids(rows),
        &fixture.dataset_path,
        Some(WriteParams {
            mode: WriteMode::Append,
            store_params: Some(fixture.os_params()),
            commit_handler: Some(Arc::new(RenameCommitHandler)),
            target_bases: Some(vec![base_id]),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let file = &dataset.fragments().last().unwrap().files[0];
    assert_eq!(file.base_id, Some(base_id));
    let generation_dir = dataset
        .table_state
        .base
        .clone()
        .join("_mem_wal")
        .join(shard.to_string())
        .join(folder.as_str());
    let data_dir = generation_dir.clone().join("data");
    let data_file = data_dir.clone().join(file.path.as_str());
    let sidecar = data_dir
        .clone()
        .join(file.path.strip_suffix(".lance").unwrap())
        .join(SIDECAR);
    let mem_wal_owned = vec![
        generation_dir.clone().join("_versions").join("1.manifest"),
        generation_dir
            .clone()
            .join("_pk_index")
            .join("page_data.lance"),
        generation_dir.clone().join("bloom_filter.bin"),
    ];
    let store = &dataset.table_state.object_store;
    for path in mem_wal_owned.iter().chain([&sidecar]) {
        store.put(path, b"generation").await.unwrap();
    }
    assert!(store.exists(&data_file).await.unwrap());
    (
        dataset,
        Generation {
            folder,
            data_file,
            sidecar,
            mem_wal_owned,
        },
    )
}

async fn clean(fixture: &MockDatasetFixture) -> RemovalStats {
    fixture
        .run_cleanup_with_policy(
            CleanupPolicyBuilder::default()
                .before_timestamp(utc_now())
                // Isolate the coverage rule from file ages.
                .delete_unverified(true)
                .build(),
        )
        .await
        .unwrap()
}

async fn exists(fixture: &MockDatasetFixture, path: &Path) -> bool {
    let dataset = fixture.open().await.unwrap();
    dataset.table_state.object_store.exists(path).await.unwrap()
}

#[tokio::test]
async fn cleanup_owns_covered_generation_data_once_unreferenced() {
    MockClock::set_system_time(Duration::ZERO);
    let fixture = MockDatasetFixture::try_new().unwrap();
    let dataset = table_with_mem_wal(&fixture).await;
    let shard = Uuid::new_v4();
    let (dataset, generation) = adopt_generation(&fixture, dataset, shard, 1, 100..110).await;
    compact(dataset, shard, 1).await;

    // Covered, but the latest version reads the adopted file.
    MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());
    clean(&fixture).await;
    assert!(exists(&fixture, &generation.data_file).await);
    assert!(exists(&fixture, &generation.sidecar).await);
    assert_eq!(fixture.count_rows().await.unwrap(), 20);

    // Deleting every adopted row drops the fragment; once the versions that
    // read it expire, nothing references the file.
    fixture.delete_data("id >= 100").await.unwrap();
    MockClock::set_system_time(TimeDelta::try_days(20).unwrap().to_std().unwrap());
    let removed = clean(&fixture).await;

    assert!(!exists(&fixture, &generation.data_file).await);
    assert!(!exists(&fixture, &generation.sidecar).await);
    assert!(!generation.sidecar_dir(&fixture, shard).exists());
    assert_gt!(removed.data_files_removed, 1);
    for path in &generation.mem_wal_owned {
        assert!(exists(&fixture, path).await, "{path} must stay");
    }
    assert_eq!(fixture.count_rows().await.unwrap(), 10);
}

#[tokio::test]
async fn cleanup_keeps_generation_data_until_indices_catch_up() {
    MockClock::set_system_time(Duration::ZERO);
    let fixture = MockDatasetFixture::try_new().unwrap();
    let mut dataset = table_with_mem_wal(&fixture).await;
    dataset
        .create_index(
            &["id"],
            IndexType::Scalar,
            Some("id_idx".into()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let shard = Uuid::new_v4();
    let (dataset, generation) = adopt_generation(&fixture, dataset, shard, 1, 100..110).await;
    // The index does not cover the adopted fragment, so it earns no catch-up.
    let mut dataset = compact(dataset, shard, 1).await;
    let details = dataset.mem_wal_index_details().await.unwrap().unwrap();
    assert!(
        !details
            .index_catchup
            .iter()
            .any(|progress| progress.index_name == "id_idx")
    );

    // A file no manifest references, in a generation the index lags.
    let store = dataset.table_state.object_store.clone();
    let data_dir = generation.data_file.parent().unwrap();
    let orphan = data_dir.clone().join("orphan.lance");
    let orphan_sidecar = data_dir.clone().join("orphan").join(SIDECAR);
    store.put(&orphan, b"orphan").await.unwrap();
    store.put(&orphan_sidecar, b"orphan").await.unwrap();

    MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());
    clean(&fixture).await;
    assert!(exists(&fixture, &orphan).await);
    assert!(exists(&fixture, &orphan_sidecar).await);

    // Indexing the adopted fragment catches the index up to generation 1.
    dataset
        .optimize_indices(&OptimizeOptions::append().index_names(vec!["id_idx".to_string()]))
        .await
        .unwrap();
    let details = dataset.mem_wal_index_details().await.unwrap().unwrap();
    let progress = details
        .index_catchup
        .iter()
        .find(|progress| progress.index_name == "id_idx")
        .unwrap();
    assert_eq!(progress.caught_up_generation_for_shard(&shard), Some(1));

    MockClock::set_system_time(TimeDelta::try_days(20).unwrap().to_std().unwrap());
    clean(&fixture).await;
    assert!(!exists(&fixture, &orphan).await);
    assert!(!exists(&fixture, &orphan_sidecar).await);
    // Still read by the latest version.
    assert!(exists(&fixture, &generation.data_file).await);
    assert!(exists(&fixture, &generation.sidecar).await);
}

#[tokio::test]
async fn cleanup_keeps_generations_past_the_compaction_watermark() {
    MockClock::set_system_time(Duration::ZERO);
    let fixture = MockDatasetFixture::try_new().unwrap();
    let dataset = table_with_mem_wal(&fixture).await;
    let shard = Uuid::new_v4();
    let (dataset, first) = adopt_generation(&fixture, dataset, shard, 1, 100..110).await;
    let (dataset, second) = adopt_generation(&fixture, dataset, shard, 2, 200..210).await;
    compact(dataset, shard, 1).await;
    fixture.delete_data("id >= 100").await.unwrap();

    MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());
    clean(&fixture).await;
    assert!(!exists(&fixture, &first.data_file).await);
    assert!(exists(&fixture, &second.data_file).await);
    assert!(exists(&fixture, &second.sidecar).await);
}

#[tokio::test]
async fn explain_reports_mem_wal_generation_data() {
    MockClock::set_system_time(Duration::ZERO);
    let fixture = MockDatasetFixture::try_new().unwrap();
    let dataset = table_with_mem_wal(&fixture).await;
    let shard = Uuid::new_v4();
    let (dataset, generation) = adopt_generation(&fixture, dataset, shard, 1, 100..110).await;
    compact(dataset, shard, 1).await;
    fixture.delete_data("id >= 100").await.unwrap();

    MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());
    let dataset = fixture.open().await.unwrap();
    let explanation = dataset
        .cleanup(
            CleanupPolicyBuilder::default()
                .before_timestamp(utc_now())
                .delete_unverified(true)
                .build(),
        )
        .explain()
        .await
        .unwrap();
    let candidates = explanation
        .candidate_files
        .iter()
        .map(|file| file.path.clone())
        .collect::<HashSet<String>>();
    assert!(candidates.contains(&generation.data_file.to_string()));
    assert!(candidates.contains(&generation.sidecar.to_string()));
    assert!(exists(&fixture, &generation.data_file).await);
}

#[tokio::test]
async fn cleanup_collects_a_retired_directory_whose_bases_were_removed() {
    MockClock::set_system_time(Duration::ZERO);
    let fixture = MockDatasetFixture::try_new().unwrap();
    let dataset = table_with_mem_wal(&fixture).await;
    let shard = Uuid::new_v4();
    let (dataset, generation) =
        adopt_generation_with(&fixture, dataset, shard, 1, 100..110, true).await;
    compact(dataset, shard, 1).await;

    // The delete drops the generation's fragment, and with it the base.
    fixture.delete_data("id >= 100").await.unwrap();
    let dataset = fixture.open().await.unwrap();
    assert!(dataset.manifest.base_paths.is_empty());
    // Without a MemWAL, the directory is retired, and only versions that
    // expire now still name it.
    let mem_wal = dataset
        .load_indices()
        .await
        .unwrap()
        .iter()
        .find(|index| index.name == MEM_WAL_INDEX_NAME)
        .unwrap()
        .clone();
    commit(
        *dataset,
        Operation::CreateIndex {
            new_indices: vec![],
            removed_indices: vec![mem_wal],
        },
    )
    .await;

    MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());
    clean(&fixture).await;
    assert!(!exists(&fixture, &generation.data_file).await);
    assert!(!exists(&fixture, &generation.sidecar).await);
    for path in &generation.mem_wal_owned {
        assert!(exists(&fixture, path).await, "{path} must stay");
    }
    assert_eq!(fixture.count_rows().await.unwrap(), 10);
}

#[tokio::test]
async fn cleanup_of_a_shallow_clone_keeps_the_source_generation_data() {
    MockClock::set_system_time(Duration::ZERO);
    let fixture = MockDatasetFixture::try_new().unwrap();
    let dataset = table_with_mem_wal(&fixture).await;
    let shard = Uuid::new_v4();
    let (dataset, generation) =
        adopt_generation_with(&fixture, dataset, shard, 1, 100..110, true).await;
    let mut source = compact(dataset, shard, 1).await;

    let clone_uri = format!("{}/clone", fixture.tmpdir.as_str());
    let version = source.manifest.version;
    let mut clone = source
        .shallow_clone(&clone_uri, version, Some(fixture.os_params()))
        .await
        .unwrap();
    assert!(
        clone
            .manifest
            .base_paths
            .values()
            .any(|base| base.remove_when_unreferenced)
    );
    // Rewriting the clone's fragments into its own root drops its references
    // to the generation, which removes the base from the clone only.
    compact_files(&mut clone, CompactionOptions::default(), None)
        .await
        .unwrap();
    assert!(
        !clone
            .manifest
            .base_paths
            .values()
            .any(|base| base.remove_when_unreferenced)
    );

    MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());
    cleanup_old_versions(
        &clone,
        CleanupPolicyBuilder::default()
            .before_timestamp(utc_now())
            .delete_unverified(true)
            .build(),
    )
    .await
    .unwrap();

    assert!(exists(&fixture, &generation.data_file).await);
    assert!(exists(&fixture, &generation.sidecar).await);
    let source = fixture.open().await.unwrap();
    assert!(
        source
            .manifest
            .base_paths
            .values()
            .any(|base| base.remove_when_unreferenced)
    );
    assert_eq!(fixture.count_rows().await.unwrap(), 20);
    assert_eq!(clone.count_rows(None).await.unwrap(), 20);
}
