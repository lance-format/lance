// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::dataset::mem_wal::nested_btree::NestedBTree;
use crate::dataset::mem_wal::scanner::{DatasetCache, SsTableCache, SsTableWarmer};
use crate::dataset::mem_wal::test_util::ShardManifestRenameFailure;
use crate::dataset::mem_wal::util::{manifest_filename, shard_manifest_path};
use crate::index::DatasetIndexExt;
use crate::io::exec::scalar_index::ScalarIndexExec;
use crate::session::Session;
use arrow_array::Int32Array;
use datafusion::physical_plan::{ExecutionPlan, collect, displayable};
use datafusion::prelude::SessionContext;
use lance_index::IndexType;
use lance_index::scalar::ScalarIndexParams;
use lance_io::object_store::ObjectStoreParams;
use lance_table::format::{IndexMetadata, Manifest};
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};

const INDEX: &str = "attrs_idx";

fn row(has_blob: bool, id: i32, code: i32) -> RecordBatch {
    let batch = blob_row(id, b"packed");
    let batch = if has_blob {
        batch
    } else {
        batch.project(&[0, 2]).unwrap()
    };
    let attrs = StructArray::from(vec![(
        Arc::new(Field::new("code", DataType::Int32, true)),
        Arc::new(Int32Array::from(vec![code])) as ArrayRef,
    )]);
    with_column(batch, "attrs", Arc::new(attrs))
}

async fn fixture(has_blob: bool) -> Fixture {
    let mut fixture = Fixture::new(row(has_blob, 90, 0)).await;
    fixture
        .dataset
        .create_index(
            &["attrs.code"],
            IndexType::BTree,
            Some(INDEX.to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    fixture
        .dataset
        .initialize_mem_wal()
        .unsharded()
        .maintained_indexes(Vec::<String>::new())
        .execute()
        .await
        .unwrap();
    fixture
        .dataset
        .update_mem_wal_maintained_indexes(Some(vec![INDEX.to_string()]))
        .await
        .unwrap();
    fixture
}

async fn fault_fixture() -> Fixture {
    let mut fixture = fixture(true).await;
    // The dataset supplies the storage settings for its WAL writer.
    fixture.dataset = DatasetBuilder::from_uri(&fixture.uri)
        .with_store_params(fixture.config.store_params.clone().unwrap())
        .load()
        .await
        .unwrap();
    fixture
}

fn shard_snapshot(manifest: &ShardManifest) -> ShardSnapshot {
    manifest.sstables.iter().fold(
        ShardSnapshot::new(manifest.shard_id)
            .with_spec_id(manifest.shard_spec_id)
            .with_current_generation(manifest.current_generation),
        |snapshot, table| snapshot.with_sstable(table.generation, table.path.clone()),
    )
}

#[rstest]
#[case::non_blob(false, 1)]
#[case::blob(true, 2)]
#[tokio::test]
async fn test_nested_btree_uses_finalized_generation(#[case] has_blob: bool, #[case] version: u64) {
    let mut fixture = fixture(has_blob).await;
    let shard = fixture.config.shard_id;
    let writer = fixture
        .dataset
        .mem_wal_writer_builder(shard)
        .with_full_config(fixture.config.clone())
        .open()
        .await
        .unwrap();
    fixture.config.dir_id = writer.config().dir_id.clone();
    writer.put(vec![row(has_blob, 1, 7)]).await.unwrap();
    writer.close().await.unwrap();

    let manifest = fixture.manifest().await;
    let generation = Dataset::open(&fixture.generation_uri(&manifest.sstables[0].path))
        .await
        .unwrap();
    assert_eq!(generation.version().version, version);
    let indices = generation.load_indices().await.unwrap();
    assert_eq!(indices.len(), 1);
    assert_eq!(indices[0].name, INDEX);

    let plan = LsmScanner::new(
        Arc::new(fixture.dataset.clone()),
        vec![shard_snapshot(&manifest)],
        vec!["id".to_string()],
    )
    .with_mem_wal_dir_id(&fixture.config.dir_id)
    .with_memtable_filter_indexes(true)
    .project(&["id"])
    .unwrap()
    .filter("attrs.code = 7")
    .unwrap()
    .create_plan()
    .await
    .unwrap();
    let plan = displayable(plan.as_ref()).indent(false).to_string();
    assert!(
        plan.contains("ScalarIndexQuery") && plan.contains("@attrs_idx("),
        "has_blob={has_blob}, generation_version={version}:\n{plan}"
    );
}
#[derive(Debug)]
struct CachedWarmer {
    cache: Arc<SsTableCache>,
    session: Arc<Session>,
    completed: AtomicBool,
}

#[lance_derive::async_trait]
impl SsTableWarmer for CachedWarmer {
    async fn warm(&self, path: &str) -> Result<()> {
        self.cache
            .get_or_open(path, Some(self.session.clone()), None)
            .await?;
        self.completed.store(true, Ordering::Release);
        Ok(())
    }
}

fn scalar_index_exec<'a>(plan: &'a dyn ExecutionPlan, uri: &str) -> Option<&'a ScalarIndexExec> {
    if let Some(exec) = plan.downcast_ref::<ScalarIndexExec>()
        && exec.dataset().uri() == uri
    {
        return Some(exec);
    }
    plan.children()
        .into_iter()
        .find_map(|child| scalar_index_exec(child.as_ref(), uri))
}

async fn keys(plan: Arc<dyn ExecutionPlan>) -> Vec<i32> {
    let context = SessionContext::new();
    let batches = collect(plan, context.task_ctx()).await.unwrap();
    let mut keys: Vec<_> = batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .copied()
        })
        .collect();
    keys.sort_unstable();
    keys
}

#[derive(Debug)]
struct ScalarDisabled;

#[lance_derive::async_trait]
impl DatasetCache for ScalarDisabled {
    async fn get_or_open(
        &self,
        path: &str,
        _session: Option<Arc<Session>>,
        store_params: Option<ObjectStoreParams>,
    ) -> Result<Arc<Dataset>> {
        let session = Arc::new(Session::default().with_cache_identity(None));
        let mut builder = DatasetBuilder::from_uri(path).with_session(session);
        if let Some(params) = store_params {
            builder = builder.with_store_params(params);
        }
        let mut dataset = builder.load().await?;
        Arc::make_mut(&mut dataset.manifest).index_section = None;
        Ok(Arc::new(dataset))
    }

    async fn retain_paths(&self, _live_paths: &HashSet<String>) {}
}

async fn plan(
    fixture: &Fixture,
    snapshot: ShardSnapshot,
    session: Arc<Session>,
    cache: Option<Arc<dyn DatasetCache>>,
    filter: &str,
) -> Arc<dyn ExecutionPlan> {
    let mut scanner = LsmScanner::new(
        Arc::new(fixture.dataset.clone()),
        vec![snapshot],
        vec!["id".into()],
    )
    .with_mem_wal_dir_id(&fixture.config.dir_id)
    .with_session(session);
    if let Some(params) = &fixture.config.store_params {
        scanner = scanner.with_store_params(params.clone());
    }
    if let Some(cache) = cache {
        scanner = scanner.with_sstable_cache(cache);
    }
    scanner
        .project(&["id"])
        .unwrap()
        .filter(filter)
        .unwrap()
        .create_plan()
        .await
        .unwrap()
}

#[rstest]
#[case::unpublished(ShardManifestRenameFailure::BeforePublish)]
#[case::lost_ack(ShardManifestRenameFailure::AfterPublish)]
#[tokio::test]
async fn test_nested_btree_uses_published_index_after_takeover(
    #[case] failure: ShardManifestRenameFailure,
) {
    let mut fixture = fault_fixture().await;
    let session = Arc::new(Session::default());
    let cache = Arc::new(SsTableCache::new(4));
    let shard = fixture.config.shard_id;
    fixture.config.session = Some(session.clone());
    let warmer = Arc::new(CachedWarmer {
        session: session.clone(),
        cache: cache.clone(),
        completed: AtomicBool::new(false),
    });
    fixture.config.warmer = Some(warmer.clone());
    let writer = fixture
        .dataset
        .mem_wal_writer_builder(shard)
        .with_full_config(fixture.config.clone())
        .open()
        .await
        .unwrap();
    fixture.config.dir_id = writer.config().dir_id.clone();
    writer
        .put(vec![row(true, 1, 7), row(true, 2, 8), row(true, 3, 7)])
        .await
        .unwrap();
    let target = fixture.target(1).await;
    let pending = fixture.manifest().await;
    let manifest_path = shard_manifest_path(&fixture.base, &fixture.config.dir_id, &shard)
        .join(manifest_filename(pending.next_version()));
    fixture
        .controls
        .fail_manifest_rename(manifest_path, failure);
    assert!(writer.close().await.is_err());
    assert!(fixture.controls.manifest_rename_failures() > 0);
    assert!(warmer.completed.load(Ordering::Acquire));

    let uri = fixture.generation_uri(&target.generation_dir);
    let warmed = cache
        .get_or_open(&uri, Some(session.clone()), None)
        .await
        .unwrap();
    assert_eq!(warmed.version_id(), 2);
    let old_index = warmed.load_index_by_name(INDEX).await.unwrap().unwrap();
    let data_path = fixture
        .data_dir(&target)
        .join(target.data_file_name.as_str());
    let data_before = fixture.store.read_one_all(&data_path).await.unwrap();

    let after_commit = fixture.manifest().await;
    if failure == ShardManifestRenameFailure::BeforePublish {
        assert!(after_commit.sstables.is_empty());
        assert_eq!(after_commit.current_generation, target.generation);
        assert_eq!(after_commit.replay_after_wal_entry_position, 0);
        let unpublished = shard_snapshot(&after_commit)
            .with_sstable(target.generation, target.generation_dir.clone());
        let read = plan(
            &fixture,
            unpublished,
            session.clone(),
            None,
            "attrs.code = 7",
        )
        .await;
        assert!(scalar_index_exec(read.as_ref(), &uri).is_none());
    } else {
        assert_eq!(after_commit.sstables.len(), 1);
        assert_eq!(after_commit.sstables[0].path, target.generation_dir);
        assert_eq!(after_commit.current_generation, target.generation + 1);
        assert!(after_commit.replay_after_wal_entry_position >= 1);
    }

    fixture.controls.clear_manifest_rename_failure();
    fixture
        .dataset
        .mem_wal_writer_builder(shard)
        .with_full_config(fixture.config.clone())
        .open()
        .await
        .unwrap()
        .close()
        .await
        .unwrap();

    let published = fixture.manifest().await;
    assert_eq!(published.sstables.len(), 1);
    assert_eq!(published.sstables[0].path, target.generation_dir);
    assert_eq!(published.current_generation, target.generation + 1);
    assert!(published.replay_after_wal_entry_position >= 1);
    assert_eq!(
        fixture.store.read_one_all(&data_path).await.unwrap(),
        data_before
    );

    let independent = Dataset::open(&uri).await.unwrap();
    let new_index = independent
        .load_index_by_name(INDEX)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        independent.fragments()[0].files[0].path,
        target.data_file_name
    );
    assert_eq!(new_index.dataset_version, independent.version_id() - 1);
    if failure == ShardManifestRenameFailure::BeforePublish {
        assert_eq!(independent.version_id(), 3);
        assert_ne!(new_index.uuid, old_index.uuid);
    } else {
        assert_eq!(independent.version_id(), 2);
        assert_eq!(new_index.uuid, old_index.uuid);
    }

    let snapshot = shard_snapshot(&published);
    let direct = plan(
        &fixture,
        snapshot.clone(),
        session.clone(),
        None,
        "attrs.code = 7",
    )
    .await;
    let exec = scalar_index_exec(direct.as_ref(), &uri).unwrap();
    assert_eq!(exec.dataset().version_id(), independent.version_id());
    assert!(exec.expr().to_string().contains("@attrs_idx("));
    let selected = exec.dataset().load_indices_by_name(INDEX).await.unwrap();
    assert_eq!(selected.len(), 1);
    assert_eq!(selected[0].uuid, new_index.uuid);
    if let Some(segments) = exec.segment_uuids() {
        assert!(segments.contains(&new_index.uuid));
    }
    let cached = plan(
        &fixture,
        snapshot.clone(),
        session.clone(),
        Some(cache.clone()),
        "attrs.code = 7",
    )
    .await;
    assert!(scalar_index_exec(cached.as_ref(), &uri).is_none());
    let cached_handle = cache
        .get_or_open(&uri, Some(session.clone()), None)
        .await
        .unwrap();
    assert!(Arc::ptr_eq(&cached_handle, &warmed));

    let oracle = plan(
        &fixture,
        snapshot,
        session,
        Some(Arc::new(ScalarDisabled)),
        "attrs.code = 7",
    )
    .await;
    assert!(scalar_index_exec(oracle.as_ref(), &uri).is_none());
    let expected = keys(oracle).await;
    assert_eq!(expected, [1, 3]);
    assert_eq!(keys(direct).await, expected);
    assert_eq!(keys(cached).await, expected);
}
#[tokio::test]
async fn test_nested_btree_refines_finalized_blob_results() {
    let mut fixture = fixture(true).await;
    let shard = fixture.config.shard_id;
    let writer = fixture
        .dataset
        .mem_wal_writer_builder(shard)
        .with_full_config(fixture.config.clone())
        .open()
        .await
        .unwrap();
    fixture.config.dir_id = writer.config().dir_id.clone();

    let null_parent = StructArray::new(
        vec![Arc::new(Field::new("code", DataType::Int32, true))].into(),
        vec![Arc::new(Int32Array::from(vec![7]))],
        Some(arrow::buffer::NullBuffer::from(vec![false])),
    );
    writer
        .put(vec![
            row(true, 1, 7),
            row(true, 2, 7),
            row(true, 2, 8),
            with_column(blob_row(3, b"packed"), "attrs", Arc::new(null_parent)),
            row(true, 4, 7),
            row(true, 5, 7),
            row(true, 7, 7),
            row(true, 8, 7),
        ])
        .await
        .unwrap();
    writer
        .force_freeze_active()
        .await
        .unwrap()
        .wait()
        .await
        .unwrap();
    writer
        .delete(vec![row(true, 4, 0).project(&[0]).unwrap()])
        .await
        .unwrap();
    writer
        .put(vec![row(true, 5, 8), row(true, 9, 7)])
        .await
        .unwrap();
    writer.close().await.unwrap();

    let manifest = fixture.manifest().await;
    assert_eq!(manifest.sstables.len(), 2);
    let snapshot = shard_snapshot(&manifest);
    let session = Arc::new(Session::default());
    let filter = "attrs.code = 7 AND id != 8";
    let indexed = plan(&fixture, snapshot.clone(), session.clone(), None, filter).await;
    let oracle = plan(
        &fixture,
        snapshot,
        session,
        Some(Arc::new(ScalarDisabled)),
        filter,
    )
    .await;
    for sstable in &manifest.sstables {
        let uri = fixture.generation_uri(&sstable.path);
        assert!(scalar_index_exec(indexed.as_ref(), &uri).is_some());
        assert!(scalar_index_exec(oracle.as_ref(), &uri).is_none());
    }
    let expected = keys(oracle).await;
    assert_eq!(expected, [1, 7, 9]);
    assert_eq!(keys(indexed).await, expected);
}

#[tokio::test]
async fn test_nested_btree_rejects_unverifiable_finalized_generation() {
    let mut fixture = fixture(true).await;
    let shard = fixture.config.shard_id;
    let writer = fixture
        .dataset
        .mem_wal_writer_builder(shard)
        .with_full_config(fixture.config.clone())
        .open()
        .await
        .unwrap();
    fixture.config.dir_id = writer.config().dir_id.clone();
    writer.put(vec![row(true, 1, 7)]).await.unwrap();
    writer.close().await.unwrap();

    let manifest = fixture.manifest().await;
    let uri = fixture.generation_uri(&manifest.sstables[0].path);
    let mut dataset = Dataset::open(&uri).await.unwrap();
    let field_id = dataset.schema().field("attrs.code").unwrap().id;
    let nested = NestedBTree::resolve(INDEX, dataset.schema(), field_id).unwrap();
    let build_version = nested.generation_build_version(&dataset, true).unwrap();
    let actual_indices = dataset.load_indices().await.unwrap();
    assert!(nested.has_generation_index(&actual_indices, build_version, true));
    assert!(!nested.has_generation_index(&[], build_version, true));
    type IndexMutation = fn(&mut IndexMetadata);
    let index_cases: [(&str, IndexMutation); 5] = [
        ("unmatched name", |index| index.name.push_str("_other")),
        ("stale build", |index| index.dataset_version += 1),
        ("wrong keyed field", |index| index.fields[0] += 1),
        ("missing coverage", |index| index.fragment_bitmap = None),
        ("external index", |index| index.base_id = Some(1)),
    ];
    for (name, mutate) in index_cases {
        let mut indices = actual_indices.as_ref().clone();
        mutate(&mut indices[0]);
        assert!(
            !nested.has_generation_index(&indices, build_version, true),
            "{name}"
        );
    }
    let mut duplicate = actual_indices.as_ref().clone();
    duplicate.push(duplicate[0].clone());
    assert!(!nested.has_generation_index(&duplicate, build_version, true));

    type LayoutMutation = fn(&mut Manifest, i32);
    let layout_cases: [(&str, LayoutMutation); 7] = [
        ("fragment position changes", |manifest, _| {
            Arc::make_mut(&mut manifest.fragments)[0].id = 1
        }),
        ("unknown row count", |manifest, _| {
            Arc::make_mut(&mut manifest.fragments)[0].physical_rows = None
        }),
        ("unsupported file version", |manifest, _| {
            Arc::make_mut(&mut manifest.fragments)[0].files[0].file_minor_version = 0
        }),
        ("external data file", |manifest, _| {
            Arc::make_mut(&mut manifest.fragments)[0].files[0].base_id = Some(1)
        }),
        ("stable row ids", |manifest, _| {
            manifest.reader_feature_flags |= lance_table::feature_flags::FLAG_STABLE_ROW_IDS
        }),
        ("unmatched leaf id", |manifest, id| {
            manifest.schema.field_by_id_mut(id).unwrap().id += 128
        }),
        ("conflicting leaf name", |manifest, id| {
            let mut field = manifest.schema.field_by_id(id).unwrap().clone();
            field.name = "attrs.code".into();
            field.id += 128;
            manifest.schema.fields.push(field);
        }),
    ];
    for (name, mutate) in layout_cases {
        let mut manifest = dataset.manifest().clone();
        mutate(&mut manifest, field_id);
        assert!(
            nested
                .generation_build_version(&dataset.with_manifest_view(Arc::new(manifest)), true)
                .is_none(),
            "{name}"
        );
    }

    // A normal CreateIndex commit also has a v-1 index stamp on the same
    // fragment, but only the native finalizer publishes without a transaction.
    dataset
        .create_index(
            &["attrs.code"],
            IndexType::BTree,
            Some(INDEX.to_string()),
            &ScalarIndexParams::default(),
            true,
        )
        .await
        .unwrap();
    assert_eq!(dataset.version_id(), 3);
    let current = dataset.load_index_by_name(INDEX).await.unwrap().unwrap();
    assert_eq!(current.dataset_version, 2);
    let read = plan(
        &fixture,
        shard_snapshot(&manifest),
        Arc::new(Session::default()),
        None,
        "attrs.code = 7",
    )
    .await;
    assert!(scalar_index_exec(read.as_ref(), &uri).is_none());
    assert_eq!(keys(read).await, [1]);
}

#[tokio::test]
async fn test_nested_btree_falls_back_before_blob_finalization() {
    let mut fixture = fault_fixture().await;
    let shard = fixture.config.shard_id;
    let writer = fixture
        .dataset
        .mem_wal_writer_builder(shard)
        .with_full_config(fixture.config.clone())
        .open()
        .await
        .unwrap();
    fixture.config.dir_id = writer.config().dir_id.clone();
    writer.put(vec![row(true, 1, 7)]).await.unwrap();
    let target = fixture.target(1).await;
    // The index files were built, but the bloom-write fault stops the
    // generation before it can commit an index section.
    fixture.fail_close(writer, true).await;

    let manifest = fixture.manifest().await;
    assert!(manifest.sstables.is_empty());
    let uri = fixture.generation_uri(&target.generation_dir);
    let generation = Dataset::open(&uri).await.unwrap();
    assert_eq!(generation.version_id(), 1);
    assert!(generation.load_indices().await.unwrap().is_empty());
    let snapshot = shard_snapshot(&manifest).with_sstable(target.generation, target.generation_dir);
    let read = plan(
        &fixture,
        snapshot,
        Arc::new(Session::default()),
        None,
        "attrs.code = 7",
    )
    .await;
    assert!(scalar_index_exec(read.as_ref(), &uri).is_none());
}
