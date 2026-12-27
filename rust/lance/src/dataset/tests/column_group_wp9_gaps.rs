// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! WP9 / M9 §12.3 gap tests: Q4 crash and failure injection, the
//! imported/external/true-base read-only boundary, distributed cleanup
//! fail-closed, orphan grace and the `#12768` field-28 / bit-27 wire boundary.
//!
//! Every test drives real dataset APIs against local object stores. Tests whose
//! subject is deliberately provisional or fail-closed pending an external
//! decision say so in their doc comment instead of pretending the capability
//! is implemented.

use std::collections::BTreeSet;
use std::num::NonZeroU32;
use std::path::{Path as StdPath, PathBuf};
use std::sync::Arc;
use std::time::{Duration as StdDuration, UNIX_EPOCH};

use arrow_array::{Array, ArrayRef, Int32Array, RecordBatch, RecordBatchIterator};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use futures::{StreamExt, TryStreamExt};
use lance_core::utils::tempfile::TempStrDir;
use lance_core::{Error, Result};
use lance_index::IndexType;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::scalar::ScalarIndexParams;
use lance_io::storage::StorageParams;
use lance_table::feature_flags::{FLAG_COLUMN_GROUP_LAYOUT, FLAG_TYPE_PROMOTION};
use lance_table::format::{BasePath, ColumnManifest, IndexMetadata, ManifestBuildConfig};
use lance_table::io::column_manifest::read_column_manifest_checked;
use mock_instant::thread_local::MockClock;
use prost::Message;
use uuid::Uuid;

use crate::Dataset;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::cleanup::distributed::{
    CleanupDeleteFence, CleanupDeleteRecord, CleanupDeleteStreams, CleanupMergeOutput,
    CleanupMergeSummary, CleanupPlanHeader, CleanupRecord, CleanupScanSummary, CleanupWork,
    DeleteStage, execute_delete_plan, merge_partition, scan_partition,
};
use crate::dataset::cleanup::{CleanupFileKind, CleanupPolicy, PayloadMergeConfig, RemovalStats};
use crate::dataset::transaction::{Operation, Transaction};
use crate::dataset::{
    ColumnGroupInfo, ColumnGroupKey, ColumnGroupMode, ColumnGroupSpec, ColumnGroupWriteMode,
    NewColumnTransform, WriteMode, WriteParams,
};
use crate::index::DatasetIndexExt;
use crate::index::artifacts::ArtifactWarningCode;
use crate::index::scalar::open_scalar_index;
use crate::utils::test::FailingProxyStore;

// ---------------------------------------------------------------------------
// Shared fixtures and helpers
// ---------------------------------------------------------------------------

const ROWS: usize = 8;

fn q4_schema() -> Arc<ArrowSchema> {
    Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("a", DataType::Int32, true),
        ArrowField::new("b", DataType::Int32, false),
        ArrowField::new("c", DataType::Int32, true),
    ]))
}

/// Two fragments, so a group has two data files and the Q4 data commit is
/// non-trivial.
fn q4_batches(schema: &Arc<ArrowSchema>, fragments: usize) -> Vec<RecordBatch> {
    (0..fragments)
        .map(|fragment| {
            let base = (fragment * 1000) as i32;
            let columns = vec![
                Arc::new(Int32Array::from_iter_values(0..ROWS as i32)) as ArrayRef,
                Arc::new(Int32Array::from_iter_values(
                    (100 + base)..(100 + base + ROWS as i32),
                )) as ArrayRef,
                Arc::new(Int32Array::from_iter_values(
                    (200 + base)..(200 + base + ROWS as i32),
                )) as ArrayRef,
                Arc::new(Int32Array::from_iter_values(
                    (300 + base)..(300 + base + ROWS as i32),
                )) as ArrayRef,
            ];
            RecordBatch::try_new(schema.clone(), columns).unwrap()
        })
        .collect()
}

fn base_id_for_path(dataset: &Dataset, path: &StdPath) -> u32 {
    let needle = path.to_str().unwrap();
    dataset
        .manifest()
        .base_paths
        .iter()
        .find_map(|(id, base)| base.path.contains(needle).then_some(*id))
        .unwrap_or_else(|| {
            panic!(
                "base at {needle} is not registered: {:?}",
                dataset.manifest().base_paths
            )
        })
}

fn files_under(root: &StdPath) -> BTreeSet<String> {
    fn walk(dir: &StdPath, root: &StdPath, out: &mut BTreeSet<String>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, root, out);
            } else if let Ok(relative) = path.strip_prefix(root) {
                out.insert(relative.to_string_lossy().into_owned());
            }
        }
    }
    let mut out = BTreeSet::new();
    walk(root, root, &mut out);
    out
}

fn files_with_suffix(root: &StdPath, suffix: &str) -> Vec<String> {
    files_under(root)
        .into_iter()
        .filter(|path| path.ends_with(suffix))
        .collect()
}

fn set_mtime(path: &StdPath, seconds_since_epoch: u64) {
    let file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    file.set_times(
        std::fs::FileTimes::new()
            .set_modified(UNIX_EPOCH + StdDuration::from_secs(seconds_since_epoch)),
    )
    .unwrap();
}

fn wrapped_store_params(fail: &Arc<FailingProxyStore>) -> StorageParams {
    StorageParams {
        backend_wrappers: vec![fail.clone()],
        ..Default::default()
    }
}

fn group_info(dataset: &Dataset, name: &str) -> ColumnGroupInfo {
    dataset
        .list_column_groups()
        .unwrap()
        .into_iter()
        .find(|group| group.name.as_deref() == Some(name))
        .unwrap_or_else(|| panic!("missing column group `{name}`"))
}

async fn group_object(dataset: &Dataset, group_id: u32) -> ColumnManifest {
    let reference = dataset
        .manifest()
        .column_manifests
        .iter()
        .find(|reference| reference.group_id == group_id)
        .expect("every definition has a reference");
    let (store, path) = dataset
        .table_view()
        .group_manifest_location(reference)
        .await
        .unwrap();
    read_column_manifest_checked(
        store.as_ref(),
        &path,
        &reference.manifest_path,
        reference.manifest_size,
    )
    .await
    .unwrap()
}

async fn index_by_name(dataset: &Dataset, name: &str) -> IndexMetadata {
    let mut found = dataset.load_indices_by_name(name).await.unwrap();
    assert_eq!(found.len(), 1, "index `{name}` should have one segment");
    found.remove(0)
}

async fn int_values(dataset: &Dataset, column: &str) -> Vec<i32> {
    let batch = dataset
        .scan()
        .project(&[column])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    batch
        .column(0)
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap()
        .values()
        .to_vec()
}

async fn filtered_rows(dataset: &Dataset, filter: &str) -> usize {
    let batches = dataset
        .scan()
        .filter(filter)
        .unwrap()
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    batches.iter().map(|batch| batch.num_rows()).sum()
}

fn expected_tl_values() -> Vec<i32> {
    (100..100 + ROWS as i32)
        .chain(1100..1100 + ROWS as i32)
        .collect()
}

async fn write_q4_fixture() -> (Q4Fixture, Dataset) {
    let root = tempfile::tempdir().unwrap();
    let base1 = tempfile::tempdir().unwrap();
    let base2 = tempfile::tempdir().unwrap();
    let uri = root.path().to_str().unwrap();
    let schema = q4_schema();
    let batches = q4_batches(&schema, 2);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(4),
            initial_bases: Some(vec![
                BasePath::new(
                    1,
                    format!("file://{}", base1.path().display()),
                    Some("wp9-base-1".into()),
                    false,
                ),
                BasePath::new(
                    2,
                    format!("file://{}", base2.path().display()),
                    Some("wp9-base-2".into()),
                    false,
                ),
            ]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let base1_id = base_id_for_path(&dataset, base1.path());
    let base2_id = base_id_for_path(&dataset, base2.path());
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("tl_red".into(), "a".into())]),
            None,
            None,
            ColumnGroupSpec {
                key: ColumnGroupKey {
                    name: "traffic_light".to_string(),
                    version: "v1".to_string(),
                },
                mode: ColumnGroupWriteMode::NewGeneration,
                columns: vec!["tl_red".to_string()],
                base_id: Some(base1_id),
            },
        )
        .await
        .unwrap();
    dataset
        .create_index_on_base(
            &["tl_red"],
            IndexType::BTree,
            Some("tl_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
            base1_id,
        )
        .await
        .unwrap();
    let group_id = group_info(&dataset, "traffic_light").group_id;
    (
        Q4Fixture {
            root,
            base1,
            base2,
            base1_id,
            base2_id,
            group_id,
        },
        dataset,
    )
}

struct Q4Fixture {
    root: tempfile::TempDir,
    base1: tempfile::TempDir,
    base2: tempfile::TempDir,
    base1_id: u32,
    base2_id: u32,
    group_id: u32,
}

impl Q4Fixture {
    fn uri(&self) -> &str {
        self.root.path().to_str().unwrap()
    }

    fn base2_uri(&self) -> String {
        format!("file://{}", self.base2.path().display())
    }

    /// Open the dataset with injectable stores on the dataset root and on the
    /// Q4 target base. Source-base reads stay unwrapped.
    async fn open_with_faults(
        &self,
        root_fail: Arc<FailingProxyStore>,
        base2_fail: Arc<FailingProxyStore>,
    ) -> Dataset {
        DatasetBuilder::from_uri(self.uri())
            .with_store_params(wrapped_store_params(&root_fail))
            .with_base_store_params(self.base2_uri(), wrapped_store_params(&base2_fail))
            .load()
            .await
            .unwrap()
    }

    async fn group_data_files(&self, dataset: &Dataset) -> Vec<String> {
        let object = group_object(dataset, self.group_id).await;
        object
            .fragments
            .iter()
            .flat_map(|fragment| fragment.files.iter())
            .filter(|file| file.base_id == Some(self.base2_id))
            .map(|file| file.path.clone())
            .collect()
    }
}

// ---------------------------------------------------------------------------
// 1. Q4 crash / failure injection
// ---------------------------------------------------------------------------

/// Crash while copying the group's data files (0% and 50% of the copies):
/// nothing is published, the old version still reads from the source base, the
/// target base only holds unreferenced copies, and a retry converges.
#[rstest::rstest]
#[case::no_copy_succeeds(0, 0)]
#[case::half_copied(1, 1)]
#[tokio::test]
async fn q4_data_copy_crash_points_leave_the_old_version_and_retry_converges(
    #[case] skip_puts: usize,
    #[case] copied_files: usize,
) {
    let (fixture, _dataset) = write_q4_fixture().await;
    let uri = fixture.uri();
    let expected = expected_tl_values();
    let version_before = Dataset::open(uri).await.unwrap().version_id();

    let root_fail = Arc::new(FailingProxyStore::new());
    let base2_fail = Arc::new(FailingProxyStore::new());
    base2_fail.fail_after_n("put", ".lance", skip_puts, "injected Q4 data copy failure");
    let mut dataset = fixture
        .open_with_faults(root_fail.clone(), base2_fail.clone())
        .await;
    let error = dataset
        .move_column_group("traffic_light", "v1", fixture.base2_id)
        .await
        .unwrap_err();
    assert!(
        error.to_string().contains("injected Q4 data copy failure"),
        "unexpected error: {error}"
    );
    drop(dataset);
    drop(root_fail);
    drop(base2_fail);

    // The failed copy published nothing: version, definition and reads are
    // unchanged, and the target base only holds unreferenced data copies.
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(
        reopened.version_id(),
        version_before,
        "a failed data copy must not publish a version"
    );
    assert_eq!(
        group_info(&reopened, "traffic_light").base_id,
        Some(fixture.base1_id)
    );
    assert_eq!(int_values(&reopened, "tl_red").await, expected);
    let copied = files_with_suffix(fixture.base2.path(), ".lance");
    assert_eq!(
        copied.len(),
        copied_files,
        "target base files after the injected failure: {copied:?}"
    );
    assert!(
        !fixture.base2.path().join("_column_manifests").exists(),
        "the failed data commit must not publish a group object on the target base"
    );
    let old = reopened.checkout_version(version_before).await.unwrap();
    assert_eq!(
        group_info(&old, "traffic_light").base_id,
        Some(fixture.base1_id)
    );
    assert_eq!(int_values(&old, "tl_red").await, expected);

    // Retrying from a clean handle converges in the two Q4 commits.
    let mut retry = Dataset::open(uri).await.unwrap();
    retry
        .move_column_group("traffic_light", "v1", fixture.base2_id)
        .await
        .unwrap();
    assert_eq!(retry.version_id(), version_before + 2);

    let finished = Dataset::open(uri).await.unwrap();
    assert_eq!(finished.version_id(), version_before + 2);
    assert_eq!(
        group_info(&finished, "traffic_light").base_id,
        Some(fixture.base2_id)
    );
    let moved = fixture.group_data_files(&finished).await;
    assert_eq!(
        moved.len(),
        2,
        "two group data files (one per fragment) move to the target base"
    );
    for path in &moved {
        assert!(
            fixture.base2.path().join(path).is_file(),
            "moved data file {path} must exist on the target base"
        );
    }
    assert_eq!(int_values(&finished, "tl_red").await, expected);
    assert!(filtered_rows(&finished, "tl_red = 100").await > 0);
    let old = finished.checkout_version(version_before).await.unwrap();
    assert_eq!(
        group_info(&old, "traffic_light").base_id,
        Some(fixture.base1_id)
    );
    assert_eq!(int_values(&old, "tl_red").await, expected);
}

/// A failure while publishing the data commit is atomic: the data copies are
/// already on the target base, but no manifest, group definition or read state
/// changes. Retrying republishes the data commit and then the index commit.
#[tokio::test]
async fn q4_data_commit_failure_is_atomic_and_retry_converges() {
    let (fixture, _dataset) = write_q4_fixture().await;
    let uri = fixture.uri();
    let expected = expected_tl_values();
    let version_before = Dataset::open(uri).await.unwrap().version_id();

    let root_fail = Arc::new(FailingProxyStore::new());
    root_fail.fail_after_n(
        "put",
        ".manifest",
        0,
        "injected Q4 data commit manifest failure",
    );
    let mut dataset = fixture
        .open_with_faults(root_fail.clone(), Arc::new(FailingProxyStore::new()))
        .await;
    let error = dataset
        .move_column_group("traffic_light", "v1", fixture.base2_id)
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("injected Q4 data commit manifest failure"),
        "unexpected error: {error}"
    );
    drop(dataset);
    drop(root_fail);

    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(
        reopened.version_id(),
        version_before,
        "a failed data commit must not publish a version"
    );
    assert_eq!(
        group_info(&reopened, "traffic_light").base_id,
        Some(fixture.base1_id)
    );
    assert_eq!(int_values(&reopened, "tl_red").await, expected);
    assert_eq!(
        files_with_suffix(fixture.base2.path(), ".lance").len(),
        2,
        "both data copies completed before the commit failed"
    );
    let old = reopened.checkout_version(version_before).await.unwrap();
    assert_eq!(
        group_info(&old, "traffic_light").base_id,
        Some(fixture.base1_id)
    );
    assert_eq!(int_values(&old, "tl_red").await, expected);

    // Retrying from a clean handle republishes the data commit and then moves
    // the co-located index, so both commits land exactly once.
    let mut retry = Dataset::open(uri).await.unwrap();
    retry
        .move_column_group("traffic_light", "v1", fixture.base2_id)
        .await
        .unwrap();
    assert_eq!(retry.version_id(), version_before + 2);
    let finished = Dataset::open(uri).await.unwrap();
    assert_eq!(
        group_info(&finished, "traffic_light").base_id,
        Some(fixture.base2_id)
    );
    assert_eq!(fixture.group_data_files(&finished).await.len(), 2);
    let index = index_by_name(&finished, "tl_idx").await;
    assert_eq!(index.base_id, Some(fixture.base2_id));
    assert_eq!(int_values(&finished, "tl_red").await, expected);
    assert!(filtered_rows(&finished, "tl_red = 100").await > 0);
}

/// Crash while copying the co-located index files: the data commit already
/// landed (the caller saw an error but the data moved), a partial identical
/// index copy is present on the target base, and retrying only finishes the
/// index relocation.
#[tokio::test]
async fn q4_index_copy_failure_retry_only_finishes_the_index_relocation() {
    let (fixture, dataset) = write_q4_fixture().await;
    let uri = fixture.uri();
    let expected = expected_tl_values();
    let version_before = dataset.version_id();
    let index_before = index_by_name(&dataset, "tl_idx").await;
    let index_uuid = index_before.uuid;
    let index_digest = index_before.content_digest.clone();
    let index_files = index_before.files.clone().expect("digest-bearing files");
    assert!(
        !index_files.is_empty(),
        "the fixture index must record its files"
    );
    let data_file_count = 2;
    // Let every data copy (and, when the index has more than one file, one
    // index file) succeed, then fail the next `.lance` put.
    let skip_puts = if index_files.len() > 1 {
        data_file_count + 1
    } else {
        data_file_count
    };

    let root_fail = Arc::new(FailingProxyStore::new());
    let base2_fail = Arc::new(FailingProxyStore::new());
    base2_fail.fail_after_n("put", ".lance", skip_puts, "injected Q4 index copy failure");
    let mut moving = fixture
        .open_with_faults(root_fail.clone(), base2_fail.clone())
        .await;
    let error = moving
        .move_column_group("traffic_light", "v1", fixture.base2_id)
        .await
        .unwrap_err();
    assert!(
        error.to_string().contains("injected Q4 index copy failure"),
        "unexpected error: {error}"
    );
    drop(moving);
    drop(root_fail);
    drop(base2_fail);

    // The data commit landed, the index commit did not: the intermediate
    // version is readable and still answers through the source-base index.
    let intermediate = Dataset::open(uri).await.unwrap();
    assert_eq!(
        intermediate.version_id(),
        version_before + 1,
        "the data commit must have landed before the index copy failed"
    );
    assert_eq!(
        group_info(&intermediate, "traffic_light").base_id,
        Some(fixture.base2_id)
    );
    let mid_index = index_by_name(&intermediate, "tl_idx").await;
    assert_eq!(mid_index.uuid, index_uuid);
    assert_eq!(mid_index.base_id, Some(fixture.base1_id));
    assert_eq!(mid_index.column_group_id, Some(fixture.group_id));
    assert_eq!(mid_index.content_digest, index_digest);
    assert_eq!(int_values(&intermediate, "tl_red").await, expected);
    assert!(
        filtered_rows(&intermediate, "tl_red = 100").await > 0,
        "the intermediate version must stay readable through the old index"
    );
    let index_prefix = format!("{index_uuid}/");
    let partial_index_files: BTreeSet<String> = files_under(fixture.base2.path())
        .into_iter()
        .filter(|path| path.starts_with(&index_prefix))
        .collect();
    assert_eq!(
        partial_index_files.len(),
        skip_puts - data_file_count,
        "the target index directory must hold only the completed partial copies"
    );
    // Mark the completed partial copies with an old mtime so the retry can be
    // shown to reuse them instead of rewriting identical bytes.
    for relative in &partial_index_files {
        set_mtime(&fixture.base2.path().join(relative), 100);
    }

    // Retrying from a clean handle finishes the index relocation and reuses
    // the partial identical copies. The group-owned index metadata lives in
    // the group object, so relocating it rewrites that object on the target
    // base; no data file may be added, removed or rewritten.
    let base2_before_retry = files_under(fixture.base2.path());
    let target_data_files = |files: &BTreeSet<String>| -> BTreeSet<String> {
        files
            .iter()
            .filter(|path| path.ends_with(".lance") && !path.contains('/'))
            .cloned()
            .collect()
    };
    let data_before_retry = target_data_files(&base2_before_retry);
    let mut retry = Dataset::open(uri).await.unwrap();
    retry
        .move_column_group("traffic_light", "v1", fixture.base2_id)
        .await
        .unwrap();
    assert_eq!(
        retry.version_id(),
        version_before + 2,
        "the retry must commit only the index relocation"
    );
    let base2_after_retry = files_under(fixture.base2.path());
    assert_eq!(
        target_data_files(&base2_after_retry),
        data_before_retry,
        "the index retry must not move, duplicate or rewrite data files"
    );
    for file in &index_files {
        let relative = format!("{index_uuid}/{}", file.path);
        assert!(
            base2_after_retry.contains(&relative),
            "index file {relative} must exist on the target base after the retry"
        );
    }
    for relative in &partial_index_files {
        let path = fixture.base2.path().join(relative);
        assert_eq!(
            std::fs::metadata(&path).unwrap().modified().unwrap(),
            UNIX_EPOCH + StdDuration::from_secs(100),
            "partial index file {relative} must be reused, not rewritten"
        );
    }
    for path in base2_after_retry.difference(&base2_before_retry) {
        let rewritten_group_object = path.starts_with("_column_manifests/");
        let missing_index_file = path.starts_with(&index_prefix);
        assert!(
            rewritten_group_object || missing_index_file,
            "the index retry wrote an unexpected object on the target base: {path}"
        );
    }
    if let Some(path) = base2_before_retry.difference(&base2_after_retry).next() {
        panic!("the index retry removed an object on the target base: {path}");
    }

    let finished = Dataset::open(uri).await.unwrap();
    let final_index = index_by_name(&finished, "tl_idx").await;
    assert_eq!(
        final_index.uuid, index_uuid,
        "relocation keeps the segment UUID"
    );
    assert_eq!(final_index.base_id, Some(fixture.base2_id));
    assert_eq!(final_index.column_group_id, Some(fixture.group_id));
    assert_eq!(final_index.content_digest, index_digest);
    assert_eq!(final_index.files, Some(index_files.clone()));
    for file in &index_files {
        assert!(
            fixture
                .base2
                .path()
                .join(index_uuid.to_string())
                .join(&file.path)
                .is_file(),
            "relocated index file {} must exist on the target base",
            file.path
        );
        assert!(
            fixture
                .base1
                .path()
                .join(index_uuid.to_string())
                .join(&file.path)
                .is_file(),
            "the source index file {} must stay for old versions",
            file.path
        );
    }
    assert_eq!(fixture.group_data_files(&finished).await.len(), 2);
    assert_eq!(int_values(&finished, "tl_red").await, expected);
    assert!(filtered_rows(&finished, "tl_red = 100").await > 0);
}

/// Crash while publishing the index relocation commit (all index files copied,
/// no manifest): the intermediate version stays current and retrying only
/// commits the index relocation, without touching data or copying again.
#[tokio::test]
async fn q4_index_commit_failure_retry_converges_without_moving_data_twice() {
    let (fixture, dataset) = write_q4_fixture().await;
    let uri = fixture.uri();
    let expected = expected_tl_values();
    let version_before = dataset.version_id();
    let index_before = index_by_name(&dataset, "tl_idx").await;
    let index_uuid = index_before.uuid;
    let index_digest = index_before.content_digest.clone();
    let index_files = index_before.files.clone().expect("digest-bearing files");

    // Let the data commit's manifest write pass, fail the index commit's.
    let root_fail = Arc::new(FailingProxyStore::new());
    root_fail.fail_after_n(
        "put",
        ".manifest",
        1,
        "injected Q4 index commit manifest failure",
    );
    let mut moving = fixture
        .open_with_faults(root_fail.clone(), Arc::new(FailingProxyStore::new()))
        .await;
    let error = moving
        .move_column_group("traffic_light", "v1", fixture.base2_id)
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("injected Q4 index commit manifest failure"),
        "unexpected error: {error}"
    );
    drop(moving);
    drop(root_fail);

    // Data committed; index files copied to the target but not referenced yet.
    let intermediate = Dataset::open(uri).await.unwrap();
    assert_eq!(
        intermediate.version_id(),
        version_before + 1,
        "only the data commit may have landed"
    );
    let mid_index = index_by_name(&intermediate, "tl_idx").await;
    assert_eq!(mid_index.uuid, index_uuid);
    assert_eq!(mid_index.base_id, Some(fixture.base1_id));
    assert_eq!(mid_index.column_group_id, Some(fixture.group_id));
    let mid_data = fixture.group_data_files(&intermediate).await;
    assert_eq!(mid_data.len(), 2, "the data files must not be duplicated");
    assert_eq!(int_values(&intermediate, "tl_red").await, expected);
    for file in &index_files {
        assert!(
            fixture
                .base2
                .path()
                .join(index_uuid.to_string())
                .join(&file.path)
                .is_file(),
            "the index file {} was fully copied before the commit failed",
            file.path
        );
    }

    let data_before_retry = fixture.group_data_files(&intermediate).await;
    let base2_before_retry = files_under(fixture.base2.path());
    let index_prefix = format!("{index_uuid}/");
    let target_data_files = |files: &BTreeSet<String>| -> BTreeSet<String> {
        files
            .iter()
            .filter(|path| path.ends_with(".lance") && !path.contains('/'))
            .cloned()
            .collect()
    };
    let data_on_target_before_retry = target_data_files(&base2_before_retry);
    // The index files are already complete on the target; mark them old so the
    // retry proves it reuses them instead of rewriting them.
    for relative in base2_before_retry
        .iter()
        .filter(|path| path.starts_with(&index_prefix))
    {
        set_mtime(&fixture.base2.path().join(relative), 100);
    }
    let mut retry = Dataset::open(uri).await.unwrap();
    retry
        .move_column_group("traffic_light", "v1", fixture.base2_id)
        .await
        .unwrap();
    assert_eq!(
        retry.version_id(),
        version_before + 2,
        "the retry must commit only the index relocation"
    );
    let base2_after_retry = files_under(fixture.base2.path());
    assert_eq!(
        target_data_files(&base2_after_retry),
        data_on_target_before_retry,
        "the retry must not move, duplicate or rewrite data files"
    );
    for relative in base2_before_retry
        .iter()
        .filter(|path| path.starts_with(&index_prefix))
    {
        let path = fixture.base2.path().join(relative);
        assert_eq!(
            std::fs::metadata(&path).unwrap().modified().unwrap(),
            UNIX_EPOCH + StdDuration::from_secs(100),
            "an already complete target index file {relative} must be reused, not rewritten"
        );
    }
    for path in base2_after_retry.difference(&base2_before_retry) {
        assert!(
            path.starts_with("_column_manifests/"),
            "the index retry wrote an unexpected object on the target base: {path}"
        );
    }
    for path in base2_before_retry.difference(&base2_after_retry) {
        assert!(
            path.starts_with("_column_manifests/"),
            "the index retry removed an unexpected object on the target base: {path}"
        );
    }

    let finished = Dataset::open(uri).await.unwrap();
    assert_eq!(
        fixture.group_data_files(&finished).await,
        data_before_retry,
        "the retry must not move the data files again"
    );
    assert_eq!(fixture.group_data_files(&finished).await.len(), 2);
    let final_index = index_by_name(&finished, "tl_idx").await;
    assert_eq!(final_index.uuid, index_uuid);
    assert_eq!(final_index.base_id, Some(fixture.base2_id));
    assert_eq!(final_index.content_digest, index_digest);
    assert_eq!(int_values(&finished, "tl_red").await, expected);
    assert!(filtered_rows(&finished, "tl_red = 100").await > 0);
    let old = finished.checkout_version(version_before).await.unwrap();
    assert_eq!(
        group_info(&old, "traffic_light").base_id,
        Some(fixture.base1_id)
    );
    assert_eq!(int_values(&old, "tl_red").await, expected);
}

/// Both Q4 commits landed but the caller never saw the acknowledgement
/// ("committed but unconfirmed"): retrying the same move is a no-op that
/// allocates no version and writes no object.
#[tokio::test]
async fn q4_completed_move_retry_is_a_no_op_after_an_unconfirmed_commit() {
    let (fixture, _dataset) = write_q4_fixture().await;
    let uri = fixture.uri();
    let expected = expected_tl_values();
    let version_before = Dataset::open(uri).await.unwrap().version_id();

    let mut first = Dataset::open(uri).await.unwrap();
    first
        .move_column_group("traffic_light", "v1", fixture.base2_id)
        .await
        .unwrap();
    let version_after = first.version_id();
    assert_eq!(version_after, version_before + 2);
    drop(first);

    let root_before = files_under(fixture.root.path());
    let base1_before = files_under(fixture.base1.path());
    let base2_before = files_under(fixture.base2.path());

    let mut retry = Dataset::open(uri).await.unwrap();
    retry
        .move_column_group("traffic_light", "v1", fixture.base2_id)
        .await
        .unwrap();
    assert_eq!(
        retry.version_id(),
        version_after,
        "a retry after a completed move must not allocate a version"
    );
    assert_eq!(files_under(fixture.root.path()), root_before);
    assert_eq!(files_under(fixture.base1.path()), base1_before);
    assert_eq!(files_under(fixture.base2.path()), base2_before);

    let finished = Dataset::open(uri).await.unwrap();
    assert_eq!(
        group_info(&finished, "traffic_light").base_id,
        Some(fixture.base2_id)
    );
    let index = index_by_name(&finished, "tl_idx").await;
    assert_eq!(index.base_id, Some(fixture.base2_id));
    assert_eq!(fixture.group_data_files(&finished).await.len(), 2);
    assert_eq!(int_values(&finished, "tl_red").await, expected);
}

// ---------------------------------------------------------------------------
// 3. Distributed cleanup fail-closed
// ---------------------------------------------------------------------------

/// A plain (legacy, L0) table with no column groups and no data-only base
/// keeps working through the full distributed cleanup protocol.
#[tokio::test]
async fn distributed_cleanup_still_runs_for_a_plain_legacy_table() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("label", DataType::Utf8, true),
    ]));
    let batch = || {
        arrow_array::record_batch!(("id", Int32, [1, 2, 3]), ("label", Utf8, ["a", "b", "c"]))
            .unwrap()
    };
    let first = Dataset::write(
        RecordBatchIterator::new([Ok(batch())], schema.clone()),
        uri,
        Some(WriteParams {
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let second = Dataset::write(
        RecordBatchIterator::new([Ok(batch())], schema.clone()),
        Arc::new(first.clone()),
        Some(WriteParams {
            mode: WriteMode::Overwrite,
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let current = second.version_id();
    assert_eq!(current, 2);
    assert!(!second.manifest().has_column_groups());
    assert!(
        second
            .manifest()
            .base_paths
            .values()
            .all(|base| base.is_dataset_root),
        "the positive fixture must not register a data-only base"
    );
    let old_data = dir
        .path()
        .join("data")
        .join(first.manifest().fragments[0].files[0].path.as_str());
    assert!(old_data.is_file(), "the superseded data file must exist");

    let stats = run_distributed_cleanup(
        &second,
        CleanupPolicy {
            before_version: Some(current),
            delete_unverified: true,
            ..Default::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(stats.old_versions, 1);
    assert!(stats.data_files_removed >= 1, "stats: {stats:?}");
    assert!(
        !old_data.exists(),
        "the superseded data file must be removed"
    );
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), current);
    assert_eq!(reopened.count_rows(None).await.unwrap(), 3);
}

/// Distributed cleanup fails closed before deleting anything for tables whose
/// base objects are not transported by the scan/reduce protocol: a root-grouped
/// table, a grouped table with a data-only base, and (deliberately, from the
/// code-review P0 fix) a non-grouped table that registers a data-only base.
/// Only a plain legacy table with no data-only base may run distributed cleanup
/// (see [`distributed_cleanup_still_runs_for_a_plain_legacy_table`]).
#[tokio::test]
async fn distributed_cleanup_rejects_grouped_and_data_only_base_tables_without_deleting() {
    let batch = || {
        arrow_array::record_batch!(
            ("id", Int32, [1, 2, 3]),
            ("label", Utf8, ["a", "b", "c"]),
            ("value", Int32, [10, 20, 30])
        )
        .unwrap()
    };

    // 1) Root-grouped table.
    let root_grouped_dir = tempfile::tempdir().unwrap();
    let root_grouped_uri = root_grouped_dir.path().to_str().unwrap();
    let schema = batch().schema();
    let params = || WriteParams {
        column_groups: ColumnGroupMode::Fixed(1),
        skip_auto_cleanup: true,
        ..Default::default()
    };
    let mut root_grouped = Dataset::write(
        RecordBatchIterator::new([Ok(batch())], schema.clone()),
        root_grouped_uri,
        Some(params()),
    )
    .await
    .unwrap();
    root_grouped
        .append(
            RecordBatchIterator::new([Ok(batch())], schema.clone()),
            None,
        )
        .await
        .unwrap();
    assert!(!root_grouped.manifest().column_groups.is_empty());
    let before = files_under(root_grouped_dir.path());
    let error = root_grouped
        .cleanup(CleanupPolicy {
            before_version: Some(root_grouped.version_id()),
            delete_unverified: true,
            ..Default::default()
        })
        .plan_distributed(NonZeroU32::new(2).unwrap(), None)
        .await
        .err()
        .unwrap();
    assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
    let message = error.to_string();
    assert!(
        message.contains("column groups") && message.contains("No objects were deleted"),
        "unexpected message: {message}"
    );
    assert_eq!(files_under(root_grouped_dir.path()), before);
    assert_eq!(
        Dataset::open(root_grouped_uri).await.unwrap().version_id(),
        root_grouped.version_id()
    );

    // 2) Grouped table with a data-only base.
    let (root, base, grouped) = write_grouped_base_fixture().await;
    let before_root = files_under(StdPath::new(root.as_str()));
    let before_base = files_under(StdPath::new(base.as_str()));
    let error = grouped
        .cleanup(CleanupPolicy {
            before_version: Some(grouped.version_id()),
            delete_unverified: true,
            ..Default::default()
        })
        .plan_distributed(NonZeroU32::new(2).unwrap(), None)
        .await
        .err()
        .unwrap();
    assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
    let message = error.to_string();
    assert!(
        message.contains("column groups") && message.contains("No objects were deleted"),
        "unexpected message: {message}"
    );
    assert_eq!(files_under(StdPath::new(root.as_str())), before_root);
    assert_eq!(files_under(StdPath::new(base.as_str())), before_base);
    assert_eq!(
        Dataset::open(root.as_str()).await.unwrap().version_id(),
        grouped.version_id()
    );

    // 3) Non-grouped table that registers a data-only base: deliberately
    //    rejected too, because base sweeps rely on the same un-transported
    //    reference maps (code-review P0-1; see known-boundaries).
    let base_only_root = tempfile::tempdir().unwrap();
    let base_only_base = tempfile::tempdir().unwrap();
    let base_only_uri = base_only_root.path().to_str().unwrap();
    let base_uri = format!("file://{}", base_only_base.path().display());
    let mut base_only = Dataset::write(
        RecordBatchIterator::new([Ok(batch())], schema.clone()),
        base_only_uri,
        Some(WriteParams {
            initial_bases: Some(vec![BasePath::new(7, base_uri, None, false)]),
            target_bases: Some(vec![7]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    base_only
        .append(
            RecordBatchIterator::new([Ok(batch())], schema.clone()),
            None,
        )
        .await
        .unwrap();
    assert!(base_only.manifest().column_groups.is_empty());
    assert!(base_only.manifest().column_manifests.is_empty());
    assert!(
        base_only
            .manifest()
            .base_paths
            .values()
            .any(|registered| !registered.is_dataset_root),
        "fixture must register a data-only base"
    );
    let before_root = files_under(base_only_root.path());
    let before_base = files_under(base_only_base.path());
    let error = base_only
        .cleanup(CleanupPolicy {
            before_version: Some(base_only.version_id()),
            delete_unverified: true,
            ..Default::default()
        })
        .plan_distributed(NonZeroU32::new(2).unwrap(), None)
        .await
        .err()
        .unwrap();
    assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
    let message = error.to_string();
    assert!(
        message.contains("data-only base") && message.contains("No objects were deleted"),
        "unexpected message: {message}"
    );
    assert_eq!(files_under(base_only_root.path()), before_root);
    assert_eq!(files_under(base_only_base.path()), before_base);
    assert_eq!(
        Dataset::open(base_only_uri).await.unwrap().version_id(),
        base_only.version_id()
    );
}

struct NoopFence;

#[async_trait::async_trait]
impl CleanupDeleteFence for NoopFence {
    async fn check(&self) -> Result<()> {
        Ok(())
    }
}

fn boxed_stream<T: Send + 'static>(
    items: Vec<T>,
) -> futures::stream::BoxStream<'static, Result<T>> {
    futures::stream::iter(items.into_iter().map(Ok)).boxed()
}

/// Drive the public distributed protocol end to end for one small table:
/// plan, scan every work item, merge each partition, then execute deletions.
async fn run_distributed_cleanup(dataset: &Dataset, policy: CleanupPolicy) -> Result<RemovalStats> {
    let partitions = 2u32;
    let operation = dataset.cleanup(policy);
    let plan = operation
        .plan_distributed(NonZeroU32::new(partitions).unwrap(), None)
        .await?;
    let header = CleanupPlanHeader::decode(&plan.header().encode()?)?;

    let mut works = Vec::new();
    let mut work_stream = plan.work();
    while let Some(work) = work_stream.try_next().await? {
        works.push(CleanupWork::decode(&header, &work.encode()?)?);
    }
    drop(work_stream);

    let mut controls = Vec::new();
    let mut groups: Vec<Vec<CleanupRecord>> = vec![Vec::new(); partitions as usize];
    for work in works {
        let mut stream = scan_partition(dataset, &header, work, None);
        while let Some(record) = stream.try_next().await? {
            let partition = record.partition(&header)?;
            let decoded = CleanupRecord::decode(&header, partition, &record.encode()?)?;
            match partition {
                None => controls.push(decoded),
                Some(p) => groups[p as usize].push(decoded),
            }
        }
    }
    let summary = plan.finish_scan(boxed_stream(controls)).await?;
    let summary = CleanupScanSummary::decode(&header, &summary.encode()?)?;

    let mut receipts = Vec::new();
    let mut payloads = Vec::new();
    let mut aux = Vec::new();
    let mut manifests = Vec::new();
    for (partition, group) in groups.into_iter().enumerate() {
        let mut merged = merge_partition(
            &header,
            &summary,
            partition as u32,
            PayloadMergeConfig::default(),
            boxed_stream(group),
        );
        while let Some(output) = merged.try_next().await? {
            match output {
                CleanupMergeOutput::Complete(receipt) => {
                    receipts.push(CleanupMergeSummary::decode(&header, &receipt.encode()?)?);
                }
                CleanupMergeOutput::Delete(record) => {
                    let record = CleanupDeleteRecord::decode(&header, &record.encode()?)?;
                    match record.stage() {
                        DeleteStage::Payloads => payloads.push(record),
                        DeleteStage::DescriptorsAndAux => aux.push(record),
                        DeleteStage::Manifests => manifests.push(record),
                    }
                }
            }
        }
    }
    let report = execute_delete_plan(
        dataset,
        &header,
        &summary,
        CleanupDeleteStreams {
            receipts: boxed_stream(receipts),
            payloads: boxed_stream(payloads),
            descriptors_and_aux: boxed_stream(aux),
            manifests: boxed_stream(manifests),
        },
        Arc::new(NoopFence),
    )
    .await?;
    Ok(report.stats)
}

// ---------------------------------------------------------------------------
// 4. Orphan index grace (`ORPHAN_INDEX_GRACE` is not a separate setting)
// ---------------------------------------------------------------------------

/// Write a grouped table with one data-only base and a group-owned index on it.
async fn write_grouped_base_fixture() -> (TempStrDir, TempStrDir, Dataset) {
    let root = TempStrDir::default();
    let base = TempStrDir::default();
    let uri = root.as_str();
    let batch =
        arrow_array::record_batch!(("id", Int32, [1, 2, 3]), ("label", Utf8, ["a", "b", "c"]))
            .unwrap();
    let params = WriteParams {
        column_groups: ColumnGroupMode::Fixed(1),
        initial_bases: Some(vec![BasePath::new(
            1,
            base.as_str().to_string(),
            None,
            false,
        )]),
        skip_auto_cleanup: true,
        ..Default::default()
    };
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        uri,
        Some(params),
    )
    .await
    .unwrap();
    dataset
        .add_columns_with_groups(
            NewColumnTransform::SqlExpressions(vec![("base_only".into(), "id".into())]),
            None,
            None,
            ColumnGroupSpec {
                key: ColumnGroupKey {
                    name: "base_group".to_string(),
                    version: "v1".to_string(),
                },
                mode: ColumnGroupWriteMode::NewGeneration,
                columns: vec!["base_only".to_string()],
                base_id: Some(1),
            },
        )
        .await
        .unwrap();
    dataset
        .create_index_on_base(
            &["base_only"],
            IndexType::BTree,
            Some("base_only_idx".into()),
            &ScalarIndexParams::default(),
            true,
            1,
        )
        .await
        .unwrap();
    (root, base, dataset)
}

/// `ORPHAN_INDEX_GRACE` has no independent environment variable or config in
/// this implementation: the grace for unreferenced index directories is the
/// cleanup operation's unverified minimum age (default seven days, adjustable
/// through [`CleanupOperation::with_unverified_min_age`]); an explicit
/// `delete_unverified` bypasses it. This test pins the observable behaviour for
/// different grace values on both the dataset root and a data-only base.
#[tokio::test]
async fn orphan_index_grace_follows_unverified_min_age_and_explicit_delete() {
    let (root, base, dataset) = write_grouped_base_fixture().await;
    let current = dataset.version_id();
    let root_path = StdPath::new(root.as_str());
    let base_path = StdPath::new(base.as_str());

    // Two hours before cleanup "now" (day 10).
    let now = 10 * 86_400u64;
    MockClock::set_system_time(StdDuration::from_secs(now));
    let orphan_age = 2 * 3_600u64;
    let orphan_mtime = now - orphan_age;

    let root_orphan_dir = root_path.join("_indices").join(Uuid::new_v4().to_string());
    std::fs::create_dir_all(&root_orphan_dir).unwrap();
    let root_orphan = root_orphan_dir.join("index.idx");
    std::fs::write(&root_orphan, b"root-orphan-index").unwrap();
    set_mtime(&root_orphan, orphan_mtime);

    let base_orphan_dir = base_path.join(Uuid::new_v4().to_string());
    std::fs::create_dir_all(&base_orphan_dir).unwrap();
    let base_orphan = base_orphan_dir.join("index.idx");
    std::fs::write(&base_orphan, b"base-orphan-index").unwrap();
    set_mtime(&base_orphan, orphan_mtime);

    let policy = CleanupPolicy {
        before_version: Some(current),
        ..Default::default()
    };

    // Default grace (7 days): the 2-hour-old orphans survive.
    let default_stats = dataset.cleanup(policy.clone()).execute().await.unwrap();
    assert!(
        root_orphan.exists(),
        "default grace must keep a young root orphan"
    );
    assert!(
        base_orphan.exists(),
        "default grace must keep a young base orphan"
    );
    assert_eq!(default_stats.index_files_removed, 0);

    // A grace longer than the orphan's age keeps it as well.
    dataset
        .cleanup(policy.clone())
        .with_unverified_min_age(StdDuration::from_secs(4 * 3_600))
        .execute()
        .await
        .unwrap();
    assert!(
        root_orphan.exists(),
        "4h grace must keep a 2h-old root orphan"
    );
    assert!(
        base_orphan.exists(),
        "4h grace must keep a 2h-old base orphan"
    );

    // A grace shorter than the orphan's age makes both eligible, and Explain
    // agrees with Execute.
    let short_grace = CleanupPolicy {
        before_version: Some(current),
        ..Default::default()
    };
    let explanation = dataset
        .cleanup(short_grace.clone())
        .with_unverified_min_age(StdDuration::from_secs(3_600))
        .explain()
        .await
        .unwrap();
    let candidates: Vec<_> = explanation
        .candidate_files
        .iter()
        .filter(|candidate| {
            candidate.path.ends_with("index.idx")
                && candidate.kind == CleanupFileKind::Index
                && candidate.unverified
        })
        .collect();
    assert_eq!(
        candidates.len(),
        2,
        "Explain must list both aged orphan index directories: {:?}",
        explanation.candidate_files
    );
    let removed = dataset
        .cleanup(short_grace)
        .with_unverified_min_age(StdDuration::from_secs(3_600))
        .execute()
        .await
        .unwrap();
    assert_eq!(removed, explanation.stats);
    assert!(
        !root_orphan_dir.exists(),
        "1h grace must reclaim the root orphan"
    );
    assert!(
        !base_orphan_dir.exists(),
        "1h grace must reclaim the base orphan"
    );

    // The referenced group index and data on the base are untouched.
    let reopened = Dataset::open(root.as_str()).await.unwrap();
    assert_eq!(reopened.version_id(), current);
    assert_eq!(
        reopened
            .load_indices_by_name("base_only_idx")
            .await
            .unwrap()
            .len(),
        1
    );
    assert_eq!(reopened.count_rows(None).await.unwrap(), 3);

    // Explicit `delete_unverified` bypasses the grace for a brand-new orphan.
    let young_dir = base_path.join(Uuid::new_v4().to_string());
    std::fs::create_dir_all(&young_dir).unwrap();
    let young_file = young_dir.join("index.idx");
    std::fs::write(&young_file, b"young-orphan").unwrap();
    set_mtime(&young_file, now);
    dataset
        .cleanup(CleanupPolicy {
            before_version: Some(current),
            delete_unverified: true,
            ..Default::default()
        })
        .execute()
        .await
        .unwrap();
    assert!(
        !young_dir.exists(),
        "explicit delete_unverified must reclaim a young orphan index directory"
    );
}

/// A version retained by a tag protects its base index directory past the
/// grace and past an explicit `delete_unverified`, until the tag is removed.
#[tokio::test]
async fn tagged_version_protects_index_directory_beyond_grace() {
    let (root, base, mut dataset) = write_grouped_base_fixture().await;
    let _ = root;
    let current = dataset.version_id();
    let index_uuid = index_by_name(&dataset, "base_only_idx").await.uuid;
    dataset.tags().create("keep", current).await.unwrap();
    let base_path = StdPath::new(base.as_str());
    let index_dir = base_path.join(index_uuid.to_string());
    assert!(
        index_dir.is_dir(),
        "fixture writes the index under <uuid>/ on the base"
    );

    // Drop the index from the current version so only the tagged version names
    // the directory.
    dataset.drop_index("base_only_idx").await.unwrap();
    let after_drop = dataset.version_id();

    // Explicit cleanup of every version before the current one: the tag keeps
    // the old version (and its index directory) retained.
    dataset
        .cleanup(CleanupPolicy {
            before_version: Some(after_drop),
            delete_unverified: true,
            error_if_tagged_old_versions: false,
            ..Default::default()
        })
        .with_unverified_min_age(StdDuration::from_secs(1))
        .execute()
        .await
        .unwrap();
    assert!(
        index_dir.is_dir(),
        "a tagged version must protect its base index directory"
    );
    let tagged = dataset.checkout_version("keep").await.unwrap();
    assert_eq!(
        tagged
            .load_indices_by_name("base_only_idx")
            .await
            .unwrap()
            .len(),
        1
    );

    // Once the tag is gone the expired version is reclaimed.
    dataset.tags().delete("keep").await.unwrap();
    dataset
        .cleanup(CleanupPolicy {
            before_version: Some(after_drop),
            delete_unverified: true,
            error_if_tagged_old_versions: false,
            ..Default::default()
        })
        .with_unverified_min_age(StdDuration::from_secs(1))
        .execute()
        .await
        .unwrap();
    assert!(
        !index_dir.exists(),
        "without the tag the expired base index directory must be reclaimed"
    );
    assert_eq!(
        Dataset::open(root.as_str()).await.unwrap().version_id(),
        after_drop
    );
}

// ---------------------------------------------------------------------------
// 2. Imported / external-base / true-base boundaries
// ---------------------------------------------------------------------------

fn strip_digests(indices: &mut [IndexMetadata], name: &str) -> usize {
    let mut stripped = 0;
    for index in indices.iter_mut().filter(|index| index.name == name) {
        index.files = None;
        index.content_digest = None;
        stripped += 1;
    }
    stripped
}

/// Publish `dataset`'s manifest (with `indices` as the live index list) as one
/// new version through the direct-write path. Group references are cleared so
/// the publish rewrites the group objects for the modified manifest.
async fn rewrite_manifest(dataset: &Dataset, indices: Option<Vec<IndexMetadata>>) -> Dataset {
    let mut manifest = dataset.manifest().clone();
    manifest.version += 1;
    for reference in &mut manifest.column_manifests {
        reference.manifest_path.clear();
        reference.manifest_size = None;
    }
    let naming_scheme = dataset.table_state.manifest_location.naming_scheme;
    crate::dataset::write_manifest_file(
        dataset.table_state.storage.as_ref(),
        dataset.table_state.commit_handler.as_ref(),
        &dataset.table_state.base,
        &mut manifest,
        indices,
        &ManifestBuildConfig::default(),
        naming_scheme,
        None,
        false,
    )
    .await
    .unwrap();
    Dataset::open(dataset.uri()).await.unwrap()
}

async fn apply_create_index(
    dataset: &mut Dataset,
    new_indices: Vec<IndexMetadata>,
    removed_indices: Vec<IndexMetadata>,
) -> crate::Result<()> {
    let transaction = Transaction::new(
        dataset.manifest.version,
        Operation::CreateIndex {
            new_indices,
            removed_indices,
        },
        None,
    );
    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await
}

/// A legacy/imported digest-less segment on a B table is read-only: queries
/// and metadata reads work, index relocation and UUID/metadata replacement are
/// refused, an append does not materialise its file list or digest, and GC
/// keeps the external-base objects.
#[tokio::test]
async fn imported_digestless_index_on_a_false_base_is_read_only() {
    let (fixture, mut dataset) = write_q4_fixture().await;
    let global = dataset
        .create_index_builder(&["id"], IndexType::BTree, &ScalarIndexParams::default())
        .name("imported_id_idx".to_string())
        .column_group_id(None)
        .base_id(Some(fixture.base1_id))
        .await
        .unwrap();
    assert_eq!(global.column_group_id, None);
    assert_eq!(global.base_id, Some(fixture.base1_id));
    assert!(
        global.content_digest.is_some(),
        "the fresh fixture index must carry digests before it is stripped"
    );
    let imported_uuid = global.uuid;
    let imported_files = global.files.clone().expect("digest-bearing files");
    let imported_paths: Vec<PathBuf> = imported_files
        .iter()
        .map(|file| {
            fixture
                .base1
                .path()
                .join(imported_uuid.to_string())
                .join(&file.path)
        })
        .collect();
    for path in &imported_paths {
        assert!(
            path.is_file(),
            "fixture index file {} must exist",
            path.display()
        );
    }

    // Rewrite the segment as a legacy/imported digest-less entry on the B table.
    let mut indices = dataset.load_indices().await.unwrap().as_ref().clone();
    assert_eq!(strip_digests(&mut indices, "imported_id_idx"), 1);
    let mut dataset = rewrite_manifest(&dataset, Some(indices)).await;
    let read_at = dataset.version_id();
    let loaded = index_by_name(&dataset, "imported_id_idx").await;
    assert_eq!(loaded.uuid, imported_uuid);
    assert_eq!(loaded.base_id, Some(fixture.base1_id));
    assert_eq!(loaded.column_group_id, None);
    assert!(loaded.files.is_none() && loaded.content_digest.is_none());

    // Read path: queries, direct index open from the external base, and the
    // artifacts warning that names the missing content identity.
    assert_eq!(filtered_rows(&dataset, "id = 2").await, 2);
    let scalar = open_scalar_index(&dataset, "id", &loaded, &NoOpMetricsCollector)
        .await
        .unwrap();
    drop(scalar);
    let artifacts = dataset.index_artifacts(None).await.unwrap();
    assert!(
        artifacts
            .warnings
            .iter()
            .any(|warning| warning.code == ArtifactWarningCode::DigestUnavailable),
        "digest-less imported segments must be reported: {:?}",
        artifacts.warnings
    );

    // Relocation is refused; the version, base and files stay unchanged.
    for target in [None, Some(fixture.base1_id)] {
        let error = if target.is_none() {
            dataset
                .move_index_to_root("imported_id_idx")
                .await
                .unwrap_err()
        } else {
            dataset
                .move_index_to_base("imported_id_idx", fixture.base2_id)
                .await
                .unwrap_err()
        };
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        let message = error.to_string();
        assert!(
            message.contains("digest-less") && message.contains("relocat"),
            "unexpected error: {message}"
        );
    }
    assert_eq!(dataset.version_id(), read_at);
    let unchanged = index_by_name(&dataset, "imported_id_idx").await;
    assert_eq!(unchanged.base_id, Some(fixture.base1_id));
    assert!(unchanged.files.is_none() && unchanged.content_digest.is_none());

    // Illegal metadata replacement with the same UUID is refused: neither a
    // base change nor an owner change may rewrite an imported segment.
    let mut rebound = loaded.clone();
    rebound.base_id = Some(fixture.base2_id);
    let error = apply_create_index(&mut dataset, vec![rebound], vec![loaded.clone()])
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    let message = error.to_string();
    assert!(
        (message.contains("cannot be replaced") || message.contains("does not allow replacing"))
            && message.contains("digest-less"),
        "unexpected error: {message}"
    );
    let mut owned = loaded.clone();
    owned.column_group_id = Some(fixture.group_id);
    let error = apply_create_index(&mut dataset, vec![owned], vec![loaded.clone()])
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error.to_string().contains("owner changed"),
        "unexpected error: {error}"
    );
    assert_eq!(dataset.version_id(), read_at);

    // An append (which runs the index migration hook) must not materialise a
    // file list or a digest for the imported segment.
    let batch = dataset.scan().try_into_batch().await.unwrap();
    dataset
        .append(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            None,
        )
        .await
        .unwrap();
    assert_eq!(filtered_rows(&dataset, "id = 2").await, 4);
    let after_append = index_by_name(&dataset, "imported_id_idx").await;
    assert_eq!(after_append.uuid, imported_uuid);
    assert_eq!(after_append.base_id, Some(fixture.base1_id));
    assert_eq!(after_append.column_group_id, None);
    assert!(
        after_append.files.is_none() && after_append.content_digest.is_none(),
        "migration must not upgrade a digest-less imported segment"
    );

    // GC keeps the external-base objects referenced by a live version.
    let current = dataset.version_id();
    dataset
        .cleanup(CleanupPolicy {
            before_version: Some(current),
            delete_unverified: true,
            ..Default::default()
        })
        .execute()
        .await
        .unwrap();
    for path in &imported_paths {
        assert!(
            path.is_file(),
            "cleanup must keep the imported external-base index file {}",
            path.display()
        );
    }
    let reopened = Dataset::open(fixture.uri()).await.unwrap();
    assert_eq!(reopened.version_id(), current);
    assert_eq!(
        reopened
            .load_indices_by_name("imported_id_idx")
            .await
            .unwrap()
            .len(),
        1
    );
    assert_eq!(filtered_rows(&reopened, "id = 2").await, 4);
}

/// Q4 refuses a group whose co-located group-owned index has no digest before
/// copying anything: the data commit would otherwise leave an intermediate
/// version whose index could never be relocated.
#[tokio::test]
async fn q4_refuses_a_group_whose_colocated_index_has_no_digest() {
    let (fixture, dataset) = write_q4_fixture().await;
    let uri = fixture.uri();
    let current = dataset.version_id();
    let mut indices = dataset.load_indices().await.unwrap().as_ref().clone();
    assert_eq!(strip_digests(&mut indices, "tl_idx"), 1);
    let dataset = rewrite_manifest(&dataset, Some(indices)).await;
    let version = dataset.version_id();
    assert_eq!(version, current + 1);
    let expected = expected_tl_values();

    let mut dataset = dataset;
    let error = dataset
        .move_column_group("traffic_light", "v1", fixture.base2_id)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    let message = error.to_string();
    assert!(
        message.contains("co-located index 'tl_idx'") && message.contains("digest"),
        "unexpected error: {message}"
    );
    assert_eq!(
        dataset.version_id(),
        version,
        "the move must be refused before any data commit"
    );
    assert_eq!(
        group_info(&dataset, "traffic_light").base_id,
        Some(fixture.base1_id)
    );
    assert_eq!(
        files_with_suffix(fixture.base2.path(), ".lance").len(),
        0,
        "no data may be copied when the co-located index cannot be relocated"
    );
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(int_values(&reopened, "tl_red").await, expected);
    assert!(filtered_rows(&reopened, "tl_red = 100").await > 0);
}

/// A grouped table with one false base and one true (`is_dataset_root=true`)
/// base, plus a root/global BTree index.
async fn write_true_base_fixture() -> (
    tempfile::TempDir,
    tempfile::TempDir,
    tempfile::TempDir,
    u32,
    u32,
    Dataset,
) {
    let root = tempfile::tempdir().unwrap();
    let base1 = tempfile::tempdir().unwrap();
    let true_base = tempfile::tempdir().unwrap();
    let uri = root.path().to_str().unwrap();
    let schema = q4_schema();
    let batches = q4_batches(&schema, 2);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new(batches.into_iter().map(Ok), schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: ROWS,
            column_groups: ColumnGroupMode::Fixed(4),
            initial_bases: Some(vec![
                BasePath::new(
                    1,
                    format!("file://{}", base1.path().display()),
                    Some("wp9-false-base".into()),
                    false,
                ),
                BasePath::new(
                    2,
                    format!("file://{}", true_base.path().display()),
                    Some("wp9-true-base".into()),
                    true,
                ),
            ]),
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let base1_id = base_id_for_path(&dataset, base1.path());
    let true_id = base_id_for_path(&dataset, true_base.path());
    dataset
        .create_index(
            &["a"],
            IndexType::BTree,
            Some("true_idx".to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    (root, base1, true_base, base1_id, true_id, dataset)
}

/// Re-publish `name` as a root/global segment whose metadata names the true
/// base, copying its files to `<true-base>/_indices/<uuid>/`, then remove the
/// root copies so every read must resolve through `base_id`.
async fn place_index_on_true_base(
    dataset: &Dataset,
    name: &str,
    true_base_id: u32,
    strip: bool,
) -> (Dataset, IndexMetadata, Vec<String>) {
    let index = index_by_name(dataset, name).await;
    let files = index.files.clone().expect("digest-bearing index files");
    let root_store = dataset.storage(None).await.unwrap();
    let true_store = dataset.storage(Some(true_base_id)).await.unwrap();
    let source_dir = dataset.indices_dir().join(index.uuid.to_string());
    let target_dir = dataset
        .index_dir_for_base(Some(true_base_id))
        .unwrap()
        .join(index.uuid.to_string());
    for file in &files {
        let source = source_dir.clone().join(file.path.as_str());
        let target = target_dir.clone().join(file.path.as_str());
        let bytes = root_store.read_one_all(&source).await.unwrap();
        true_store.put(&target, &bytes).await.unwrap();
    }
    let mut indices = dataset.load_indices().await.unwrap().as_ref().clone();
    let mut moved = None;
    for candidate in &mut indices {
        if candidate.name == name {
            candidate.base_id = Some(true_base_id);
            if strip {
                candidate.files = None;
                candidate.content_digest = None;
            }
            moved = Some(candidate.clone());
        }
    }
    let moved = moved.expect("the index to place must be live");
    let rewritten = rewrite_manifest(dataset, Some(indices)).await;
    for file in &files {
        let source = source_dir.clone().join(file.path.as_str());
        root_store.delete(&source).await.unwrap();
    }
    (
        rewritten,
        moved,
        files.iter().map(|file| file.path.clone()).collect(),
    )
}

/// A root/global segment that already lives on a true extra base stays
/// readable and queryable, can be evacuated to the root (same UUID and digest),
/// and is never a target for new writes or moves.
#[tokio::test]
async fn true_base_index_is_readable_and_evacuable_but_never_a_write_target() {
    let (root, _base1, true_base, base1_id, true_id, dataset) = write_true_base_fixture().await;
    let uri = root.path().to_str().unwrap();
    assert!(dataset.manifest().base_paths[&true_id].is_dataset_root);
    assert!(!dataset.manifest().base_paths[&base1_id].is_dataset_root);

    let (mut dataset, moved, file_paths) =
        place_index_on_true_base(&dataset, "true_idx", true_id, false).await;
    let uuid = moved.uuid;
    for path in &file_paths {
        assert!(
            true_base
                .path()
                .join("_indices")
                .join(uuid.to_string())
                .join(path)
                .is_file(),
            "fixture must place {path} on the true base"
        );
        assert!(
            !root
                .path()
                .join("_indices")
                .join(uuid.to_string())
                .join(path)
                .exists(),
            "the root copy of {path} must be gone to prove base routing"
        );
    }

    // Read path: metadata, direct index open and a filtered query all resolve
    // the segment through the true base.
    let loaded = index_by_name(&dataset, "true_idx").await;
    assert_eq!(loaded.uuid, uuid);
    assert_eq!(loaded.base_id, Some(true_id));
    assert_eq!(loaded.column_group_id, None);
    let scalar = open_scalar_index(&dataset, "a", &loaded, &NoOpMetricsCollector)
        .await
        .unwrap();
    drop(scalar);
    assert_eq!(filtered_rows(&dataset, "a = 105").await, 1);

    // Writing a new index or moving an existing one into the true base fails
    // closed and leaves the version and the true base untouched.
    let version = dataset.version_id();
    let error = dataset
        .create_index_on_base(
            &["b"],
            IndexType::BTree,
            Some("true_write_idx".into()),
            &ScalarIndexParams::default(),
            true,
            true_id,
        )
        .await
        .unwrap_err();
    assert!(
        error.to_string().contains("is_dataset_root=true"),
        "{error}"
    );
    let error = dataset
        .move_index_to_base("true_idx", true_id)
        .await
        .unwrap_err();
    assert!(
        error.to_string().contains("is_dataset_root=true"),
        "{error}"
    );
    assert_eq!(dataset.version_id(), version);

    // Evacuation to the root is allowed and keeps the UUID and content digest.
    let digest = loaded.content_digest.clone();
    let files = loaded.files.clone();
    dataset.move_index_to_root("true_idx").await.unwrap();
    assert_eq!(dataset.version_id(), version + 1);
    let evacuated = index_by_name(&dataset, "true_idx").await;
    assert_eq!(evacuated.uuid, uuid);
    assert_eq!(evacuated.base_id, None);
    assert_eq!(evacuated.column_group_id, None);
    assert_eq!(evacuated.content_digest, digest);
    assert_eq!(evacuated.files, files);
    for path in &file_paths {
        assert!(
            root.path()
                .join("_indices")
                .join(uuid.to_string())
                .join(path)
                .is_file(),
            "evacuated index file {path} must exist at the root"
        );
        assert!(
            true_base
                .path()
                .join("_indices")
                .join(uuid.to_string())
                .join(path)
                .is_file(),
            "the true-base copy of {path} stays for old versions"
        );
    }
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), version + 1);
    assert_eq!(filtered_rows(&reopened, "a = 105").await, 1);
}

/// A digest-less imported segment on a true extra base is readable from that
/// base but read-only: it cannot be relocated off the true base, cannot be
/// written into, and keeps its files untouched.
#[tokio::test]
async fn digestless_imported_index_on_a_true_base_stays_read_only() {
    let (root, _base1, true_base, base1_id, true_id, dataset) = write_true_base_fixture().await;
    let (mut dataset, moved, file_paths) =
        place_index_on_true_base(&dataset, "true_idx", true_id, true).await;
    let uuid = moved.uuid;
    let version = dataset.version_id();

    let loaded = index_by_name(&dataset, "true_idx").await;
    assert_eq!(loaded.uuid, uuid);
    assert_eq!(loaded.base_id, Some(true_id));
    assert_eq!(loaded.column_group_id, None);
    assert!(
        loaded.files.is_none() && loaded.content_digest.is_none(),
        "the fixture must be digest-less"
    );

    // Read path still resolves through the true base (root copies are gone).
    assert_eq!(filtered_rows(&dataset, "a = 105").await, 1);
    let scalar = open_scalar_index(&dataset, "a", &loaded, &NoOpMetricsCollector)
        .await
        .unwrap();
    drop(scalar);
    let artifacts = dataset.index_artifacts(None).await.unwrap();
    assert!(
        artifacts
            .warnings
            .iter()
            .any(|warning| warning.code == ArtifactWarningCode::DigestUnavailable),
        "digest-less segments on a true base must be reported: {:?}",
        artifacts.warnings
    );

    // Relocation off the true base (to the root or a false base) is refused.
    let error = dataset.move_index_to_root("true_idx").await.unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    let message = error.to_string();
    assert!(
        message.contains("digest-less") && message.contains("relocat"),
        "unexpected error: {message}"
    );
    let error = dataset
        .move_index_to_base("true_idx", base1_id)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    let message = error.to_string();
    assert!(
        message.contains("digest-less") && message.contains("relocat"),
        "unexpected error: {message}"
    );
    assert_eq!(dataset.version_id(), version);
    let unchanged = index_by_name(&dataset, "true_idx").await;
    assert_eq!(unchanged.base_id, Some(true_id));
    assert!(unchanged.files.is_none() && unchanged.content_digest.is_none());

    // Still never a write target.
    let error = dataset
        .create_index_on_base(
            &["b"],
            IndexType::BTree,
            Some("true_write_idx".into()),
            &ScalarIndexParams::default(),
            true,
            true_id,
        )
        .await
        .unwrap_err();
    assert!(
        error.to_string().contains("is_dataset_root=true"),
        "{error}"
    );
    for path in &file_paths {
        assert!(
            true_base
                .path()
                .join("_indices")
                .join(uuid.to_string())
                .join(path)
                .is_file(),
            "the true-base file {path} must not be modified or deleted"
        );
    }
    assert_eq!(
        filtered_rows(
            &Dataset::open(root.path().to_str().unwrap()).await.unwrap(),
            "a = 105"
        )
        .await,
        1
    );
}

// ---------------------------------------------------------------------------
// 5. `#12768` boundary: field 28 / bit 27 are not assigned in this build
// ---------------------------------------------------------------------------

async fn write_l0_rows(uri: &str) -> Dataset {
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "id",
        DataType::Int32,
        false,
    )]));
    let batch = arrow_array::record_batch!(("id", Int32, [1, 2, 3])).unwrap();
    Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        uri,
        Some(WriteParams {
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

/// Encode the current manifest with extra `flags` and append an unknown
/// length-delimited field 28.
///
/// PROVISIONAL (#12768): upstream `#12768` claims Manifest field 28 for
/// `field_promotions` and feature bit 27 for `FLAG_TYPE_PROMOTION`; neither is
/// implemented or allocated in this build. This helper therefore only
/// encodes field 28 as an unknown wire field (a tiny message with field 1 = 1)
/// to pin protobuf unknown-field tolerance. It does not claim the field's
/// schema.
fn manifest_with_unknown_field_28(dataset: &Dataset, flags: u64) -> Vec<u8> {
    let mut manifest = dataset.manifest().clone();
    manifest.reader_feature_flags |= flags;
    manifest.writer_feature_flags |= flags;
    let mut bytes = lance_table::format::pb::Manifest::from(&manifest).encode_to_vec();
    // Field 28, wire type 2 (length-delimited), payload `08 01`.
    bytes.extend_from_slice(&[0xE2, 0x01, 0x02, 0x08, 0x01]);
    bytes
}

/// PROVISIONAL: an unknown field 28 is tolerated on both an L0 manifest and an
/// empty LB manifest (layout flag only, no group fields), and the table still
/// reads. This is the positive side of the `#12768` coexistence rule: field 28
/// alone is not evidence of the retired 7A port.
#[tokio::test]
async fn provisional_unknown_field_28_is_tolerated_on_l0_and_empty_lb() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let dataset = write_l0_rows(uri).await;

    let bytes = manifest_with_unknown_field_28(&dataset, 0);
    let opened = DatasetBuilder::from_uri(uri)
        .with_serialized_manifest(&bytes)
        .unwrap()
        .load()
        .await
        .unwrap();
    assert!(!opened.manifest().has_column_groups());
    assert_eq!(opened.count_rows(None).await.unwrap(), 3);

    let bytes = manifest_with_unknown_field_28(&dataset, FLAG_COLUMN_GROUP_LAYOUT);
    let opened = DatasetBuilder::from_uri(uri)
        .with_serialized_manifest(&bytes)
        .unwrap()
        .load()
        .await
        .unwrap();
    assert!(
        opened.manifest().has_column_groups(),
        "the paired layout flag must classify the manifest as the B layout"
    );
    assert!(opened.manifest().column_groups.is_empty());
    assert!(opened.manifest().column_manifests.is_empty());
    assert_eq!(opened.count_rows(None).await.unwrap(), 3);
}

/// Bit 27 is reserved for `#12768` (`FLAG_TYPE_PROMOTION`) and unsupported in
/// this build. It must be refused as an unsupported feature flag naming that
/// bit, never diagnosed as the retired 7A prototype, on L0 and empty LB and
/// with an unknown field 28 present. The stored table is untouched.
#[tokio::test]
async fn reserved_bit_27_is_refused_as_type_promotion_not_as_an_old_port() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap();
    let dataset = write_l0_rows(uri).await;
    let before = files_under(dir.path());

    for flags in [
        FLAG_TYPE_PROMOTION,
        FLAG_TYPE_PROMOTION | FLAG_COLUMN_GROUP_LAYOUT,
    ] {
        let bytes = manifest_with_unknown_field_28(&dataset, flags);
        let error = DatasetBuilder::from_uri(uri)
            .with_serialized_manifest(&bytes)
            .unwrap()
            .load()
            .await
            .unwrap_err();
        assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
        let message = error.to_string();
        assert!(
            message.contains("2^27") || message.contains("FLAG_TYPE_PROMOTION"),
            "the error must name the reserved bit: {message}"
        );
        assert!(
            !message.contains("prototype") && !message.contains("retired"),
            "bit 27 is #12768's reserved bit and must not be diagnosed as an old port: {message}"
        );
    }

    assert_eq!(
        files_under(dir.path()),
        before,
        "a refused load must not touch objects"
    );
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.count_rows(None).await.unwrap(), 3);
}
