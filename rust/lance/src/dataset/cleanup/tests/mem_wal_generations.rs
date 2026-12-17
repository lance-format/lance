// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Cleanup of the data files of MemWAL generations, as a ShardWriter flushes
//! them and compaction by reference adopts them.

use super::*;
use crate::dataset::mem_wal::util::shard_base_path;
use crate::dataset::mem_wal::{
    CompactByReferenceOutcome, CompactSsTablesByReference, DatasetMemWalExt, ShardWriterConfig,
};
use lance_file::version::LanceFileVersion;
use lance_index::mem_wal::SsTable;
use lance_index::optimize::OptimizeOptions;
use lance_table::feature_flags::MANAGED_BLOBS_META_KEY;
use lance_table::system_index::mem_wal::MEM_WAL_INDEX_NAME;

fn schema() -> Arc<ArrowSchema> {
    let id = Field::new("id", DataType::Int32, false).with_metadata(HashMap::from([(
        "lance-schema:unenforced-primary-key".to_string(),
        "true".to_string(),
    )]));
    Arc::new(ArrowSchema::new(vec![id, blob_field("blob", true)]))
}

/// Rows `ids`, each with a payload the MemWAL packs into a sidecar.
fn rows(ids: std::ops::Range<i32>) -> RecordBatch {
    let mut blobs = BlobArrayBuilder::new(ids.len());
    for id in ids.clone() {
        blobs.push_bytes(vec![id as u8; 100 * 1024]).unwrap();
    }
    RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(Int32Array::from_iter_values(ids)),
            blobs.finish().unwrap(),
        ],
    )
    .unwrap()
}

async fn commit(dataset: Dataset, operation: Operation) -> Dataset {
    let transaction = Transaction::new(dataset.manifest.version, operation, None);
    CommitBuilder::new(Arc::new(dataset))
        .execute(transaction)
        .await
        .unwrap()
}

/// A table holding ids `0..10`, with `managed` blobs and a MemWAL.
async fn table_with_mem_wal(fixture: &MockDatasetFixture, managed: bool) -> Dataset {
    let batch = rows(0..10);
    let schema = Arc::new(schema().as_ref().clone().with_metadata(HashMap::from([(
        MANAGED_BLOBS_META_KEY.to_string(),
        managed.to_string(),
    )])));
    let batch = RecordBatch::try_new(schema.clone(), batch.columns().to_vec()).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        &fixture.dataset_path,
        Some(WriteParams {
            store_params: Some(fixture.os_params()),
            commit_handler: Some(Arc::new(RenameCommitHandler)),
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.manifest.has_managed_blobs(), managed);
    dataset.initialize_mem_wal().execute().await.unwrap();
    dataset
}

/// Flush rows `ids` as generation `generation` of `shard` through a
/// ShardWriter.
async fn flush(
    dataset: &Dataset,
    shard: Uuid,
    generation: u64,
    ids: std::ops::Range<i32>,
) -> SsTable {
    let config =
        ShardWriterConfig::new(shard).with_max_wal_flush_interval(Duration::from_millis(5));
    let writer = dataset.mem_wal_writer(shard, config).await.unwrap();
    writer.put(vec![rows(ids)]).await.unwrap();
    let fence = writer.force_freeze_active().await.unwrap();
    assert_eq!(fence.frozen_generation(), Some(generation));
    fence.wait().await.unwrap();
    let manifest = writer.manifest().await.unwrap().unwrap();
    writer.close().await.unwrap();
    manifest
        .sstables
        .into_iter()
        .find(|sstable| sstable.generation == generation)
        .unwrap()
}

/// Files of one flushed generation, relative to the object store.
struct Generation {
    shard: Uuid,
    data_file: Path,
    sidecars: Vec<Path>,
    /// The local directory holding the sidecars.
    sidecar_dir: std::path::PathBuf,
    /// Owned by the MemWAL garbage collector.
    mem_wal_owned: Vec<Path>,
}

impl Generation {
    async fn of(
        fixture: &MockDatasetFixture,
        dataset: &Dataset,
        shard: Uuid,
        sstable: &SsTable,
    ) -> Self {
        let details = dataset.mem_wal_index_details().await.unwrap().unwrap();
        let base = &dataset.table_state.base;
        let dir = shard_base_path(base, &details.dir_id, &shard).join(sstable.path.as_str());
        let data_dir = dir.clone().join("data");
        let files: Vec<Path> = dataset
            .table_state
            .object_store
            .read_dir_all(&dir, None)
            .map_ok(|meta| meta.location)
            .try_collect()
            .await
            .unwrap();
        let (data, mem_wal_owned): (Vec<_>, Vec<_>) = files
            .into_iter()
            .partition(|path| path.prefix_matches(&data_dir));
        let (sidecars, data_files): (Vec<_>, Vec<_>) = data
            .into_iter()
            .partition(|path| path.extension() == Some("blob"));
        let [data_file] = data_files.as_slice() else {
            panic!("{data_files:?}");
        };
        assert!(!sidecars.is_empty());
        assert!(!mem_wal_owned.is_empty());
        let sidecar_dir = std::path::Path::new(fixture.tmpdir.as_str())
            .join("my_db")
            .join(remove_prefix(&sidecars[0].parent().unwrap(), base).to_string());
        Self {
            shard,
            data_file: data_file.clone(),
            sidecars,
            sidecar_dir,
            mem_wal_owned,
        }
    }
}

/// Compact `sstable` of `shard` into the table by reference.
async fn adopt(
    fixture: &MockDatasetFixture,
    dataset: Dataset,
    shard: Uuid,
    sstable: SsTable,
) -> (Dataset, Generation) {
    let dir_id = dataset
        .mem_wal_index_details()
        .await
        .unwrap()
        .unwrap()
        .dir_id;
    let outcome =
        CompactSsTablesByReference::new(Arc::new(dataset), dir_id, shard, vec![sstable.clone()])
            .execute()
            .await
            .unwrap();
    assert!(
        matches!(outcome, CompactByReferenceOutcome::Committed(_)),
        "{outcome:?}"
    );
    let dataset = *fixture.open().await.unwrap();
    let generation = Generation::of(fixture, &dataset, shard, &sstable).await;
    (dataset, generation)
}

/// Flush rows `ids` as generation 1 of a new shard and adopt it.
async fn adopt_generation(
    fixture: &MockDatasetFixture,
    dataset: Dataset,
    ids: std::ops::Range<i32>,
) -> (Dataset, Generation) {
    let shard = Uuid::new_v4();
    let sstable = flush(&dataset, shard, 1, ids).await;
    adopt(fixture, dataset, shard, sstable).await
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

/// Assert that each of `paths` exists, or, when not `expected`, that none does.
async fn all_exist(fixture: &MockDatasetFixture, paths: &[Path], expected: bool) {
    for path in paths {
        assert_eq!(exists(fixture, path).await, expected, "{path}");
    }
}

#[tokio::test]
async fn cleanup_owns_covered_generation_data_once_unreferenced() {
    MockClock::set_system_time(Duration::ZERO);
    let fixture = MockDatasetFixture::try_new().unwrap();
    let dataset = table_with_mem_wal(&fixture, true).await;
    let (_, generation) = adopt_generation(&fixture, dataset, 100..110).await;

    // Covered, but the latest version reads the adopted file.
    MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());
    clean(&fixture).await;
    assert!(exists(&fixture, &generation.data_file).await);
    all_exist(&fixture, &generation.sidecars, true).await;
    assert_eq!(fixture.count_rows().await.unwrap(), 20);

    // Deleting every adopted row drops the fragment; once the versions that
    // read it expire, nothing references the file or its sidecars.
    fixture.delete_data("id >= 100").await.unwrap();
    MockClock::set_system_time(TimeDelta::try_days(20).unwrap().to_std().unwrap());
    let removed = clean(&fixture).await;

    assert!(!exists(&fixture, &generation.data_file).await);
    all_exist(&fixture, &generation.sidecars, false).await;
    assert!(!generation.sidecar_dir.exists());
    assert_gt!(removed.data_files_removed, 1);
    all_exist(&fixture, &generation.mem_wal_owned, true).await;
    assert_eq!(fixture.count_rows().await.unwrap(), 10);
}

#[tokio::test]
async fn cleanup_keeps_generation_data_until_indices_catch_up() {
    MockClock::set_system_time(Duration::ZERO);
    let fixture = MockDatasetFixture::try_new().unwrap();
    let mut dataset = table_with_mem_wal(&fixture, true).await;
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
    // A MemWAL maintains every index unless told otherwise. Unmaintained, the
    // index gets no segment in the generation to adopt, so the pass earns it
    // no catch-up.
    dataset
        .update_mem_wal_maintained_indexes(Some(vec![]))
        .await
        .unwrap();
    let (mut dataset, generation) = adopt_generation(&fixture, dataset, 100..110).await;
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
    let orphan_sidecar = data_dir
        .clone()
        .join("orphan")
        .join("10000000000000000000000000000000.blob");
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
    assert_eq!(
        progress.caught_up_generation_for_shard(&generation.shard),
        Some(1)
    );

    MockClock::set_system_time(TimeDelta::try_days(20).unwrap().to_std().unwrap());
    clean(&fixture).await;
    assert!(!exists(&fixture, &orphan).await);
    assert!(!exists(&fixture, &orphan_sidecar).await);
    // Still read by the latest version.
    assert!(exists(&fixture, &generation.data_file).await);
    all_exist(&fixture, &generation.sidecars, true).await;
}

#[tokio::test]
async fn cleanup_keeps_generations_past_the_compaction_watermark() {
    MockClock::set_system_time(Duration::ZERO);
    let fixture = MockDatasetFixture::try_new().unwrap();
    let dataset = table_with_mem_wal(&fixture, true).await;
    let shard = Uuid::new_v4();
    let first = flush(&dataset, shard, 1, 100..110).await;
    let second = flush(&dataset, shard, 2, 200..210).await;
    let (dataset, first) = adopt(&fixture, dataset, shard, first).await;
    let second = Generation::of(&fixture, &dataset, shard, &second).await;
    fixture.delete_data("id >= 100").await.unwrap();

    MockClock::set_system_time(TimeDelta::try_days(10).unwrap().to_std().unwrap());
    clean(&fixture).await;
    assert!(!exists(&fixture, &first.data_file).await);
    all_exist(&fixture, &first.sidecars, false).await;
    assert!(exists(&fixture, &second.data_file).await);
    all_exist(&fixture, &second.sidecars, true).await;
}

#[tokio::test]
async fn explain_reports_mem_wal_generation_data() {
    MockClock::set_system_time(Duration::ZERO);
    let fixture = MockDatasetFixture::try_new().unwrap();
    let dataset = table_with_mem_wal(&fixture, true).await;
    let (_, generation) = adopt_generation(&fixture, dataset, 100..110).await;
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
    for sidecar in &generation.sidecars {
        assert!(candidates.contains(&sidecar.to_string()), "{sidecar}");
    }
    assert!(exists(&fixture, &generation.data_file).await);
}

#[tokio::test]
async fn cleanup_collects_a_retired_directory_whose_bases_were_removed() {
    MockClock::set_system_time(Duration::ZERO);
    let fixture = MockDatasetFixture::try_new().unwrap();
    let dataset = table_with_mem_wal(&fixture, true).await;
    let (_, generation) = adopt_generation(&fixture, dataset, 100..110).await;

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
    all_exist(&fixture, &generation.sidecars, false).await;
    all_exist(&fixture, &generation.mem_wal_owned, true).await;
    assert_eq!(fixture.count_rows().await.unwrap(), 10);
}

/// The table's blobs are not Managed, so a rewrite copies the adopted payloads
/// into the clone's own `data/` and the clone stops referencing the
/// generation.
#[tokio::test]
async fn cleanup_of_a_shallow_clone_keeps_the_source_generation_data() {
    MockClock::set_system_time(Duration::ZERO);
    let fixture = MockDatasetFixture::try_new().unwrap();
    let dataset = table_with_mem_wal(&fixture, false).await;
    let (mut source, generation) = adopt_generation(&fixture, dataset, 100..110).await;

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
    all_exist(&fixture, &generation.sidecars, true).await;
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
