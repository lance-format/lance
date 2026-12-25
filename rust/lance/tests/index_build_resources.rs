// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{any::Any, path::Path, process::Command, sync::Arc};

use arrow_array::{
    Array, FixedSizeListArray, RecordBatch, RecordBatchIterator,
    cast::AsArray,
    record_batch,
    types::Float32Type,
    types::{Int32Type, UInt32Type, UInt64Type},
};
use arrow_schema::{DataType, Schema};
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryLimit};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use futures::StreamExt;
use lance::dataset::{WriteParams, builder::DatasetBuilder};
use lance::index::{
    CreateIndexBuilder, DatasetIndexExt, optimize::plan_optimize_indices,
    vector::sq::build_sq_model,
};
use lance::session::Session;
use lance::{
    Dataset, Error, IndexBuildCoordinatorConfig, IndexBuildOptions, IndexBuildResources,
    configure_index_build_coordinator, index_build_admission_stats,
};
use lance_core::{
    ROW_ADDR,
    cache::LanceCache,
    deepsize::{Context, DeepSizeOf},
    utils::{
        row_addr_remap::RowAddrRemap,
        tempfile::{TempDir, TempStrDir},
        tokio::MemoryOwned,
    },
};
use lance_datafusion::exec::{
    LanceExecutionOptions, get_session_context, get_task_context, new_session_context_with_runtime,
};
use lance_encoding::utils::batch::ResourceBatchStream;
use lance_index::{
    IndexType,
    optimize::OptimizeOptions,
    scalar::{
        BuiltinIndexType, IndexFile, IndexReader, IndexStore, IndexWriter, RowAddrTranslator,
        ScalarIndex, ScalarIndexParams,
        bloomfilter::{
            BloomFilterIndex, BloomFilterIndexBuilder, BloomFilterIndexPlugin,
            merge_bloomfilter_indices_with_new_data,
        },
        btree::train_btree_index_with_resources,
        inverted::{
            InvertedIndex, InvertedIndexBuilder, InvertedIndexParams, InvertedIndexPlugin,
            builder::InnerBuilder,
        },
        lance_format::LanceIndexStore,
        ngram::NGramIndexBuilder,
        registry::{ScalarIndexPlugin, VALUE_COLUMN_NAME},
        sort::{BatchSpillWriter, merge_batch_spills},
        zonemap::{
            ReusedZones, ScannedZones, ZoneMapIndex, ZoneMapIndexBuilder, ZoneMapIndexPlugin,
            ZoneMapSegmentBase, build_zonemap_segment, merge_zonemap_indices_with_filters,
            write_zonemap_segment,
        },
    },
    vector::sq::builder::SQBuildParams,
};
use lance_io::{
    spill::LocalSpillStore,
    storage::{Path as StorePath, Storage},
};
use lance_linalg::distance::DistanceType;
use roaring::RoaringBitmap;
use tokio::io::AsyncWriteExt;

async fn write_dataset(uri: &str) -> Dataset {
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        ("text", Utf8, ["a", "b", "c", "d"])
    )
    .unwrap();
    let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]].map(|row| Some(row.map(Some))),
        2,
    );
    let batch = RecordBatch::try_from_iter([
        ("id", batch["id"].clone()),
        ("text", batch["text"].clone()),
        ("vector", Arc::new(vectors)),
    ])
    .unwrap();
    let schema = batch.schema();
    Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

fn assert_unsupported(error: Error, expected: &str) {
    assert!(matches!(error, Error::NotSupported { .. }), "{error}");
    assert!(error.to_string().contains(expected), "{error}");
}

#[tokio::test]
async fn bounded_builds_refuse_before_polling_input() {
    let mut dataset = write_dataset("memory://").await;
    assert_eq!(dataset.get_fragments().len(), 2);
    let params = ScalarIndexParams::default();
    let reader = RecordBatchIterator::new(
        std::iter::from_fn(|| panic!("bounded build polled preprocessed input")),
        Arc::new(dataset.schema().into()),
    );
    let options = IndexBuildOptions {
        memory_limit_bytes: Some(8 << 20),
        ..Default::default()
    };
    let error = CreateIndexBuilder::new(&mut dataset, &["id"], IndexType::BTree, &params)
        .with_index_build_options(options.clone())
        .preprocessed_data(Box::new(reader))
        .execute_uncommitted()
        .await
        .unwrap_err();
    assert_unsupported(error, "dataset-owned training inputs");

    let error = dataset
        .index_segment_builder(&["id"], IndexType::BTree, &params)
        .with_index_build_options(options.clone())
        .execute()
        .await
        .unwrap_err();
    assert_unsupported(error, "local main-branch table");

    let optimize = OptimizeOptions::new().with_index_build_options(options);
    assert_unsupported(
        dataset.optimize_indices(&optimize).await.unwrap_err(),
        "local main-branch table",
    );
    assert_unsupported(
        plan_optimize_indices(&dataset, &optimize)
            .await
            .unwrap_err(),
        "optimize indices",
    );
    assert!(dataset.load_indices().await.unwrap().is_empty());
}

#[rstest::rstest]
#[case::typed(&InvertedIndexParams::default().memory_limit_mb(2))]
#[case::json(&ScalarIndexParams {
    index_type: "INVERTED".into(),
    params: Some(r#"{"worker_memory_limit_m\u0062":2}"#.into()),
})]
#[tokio::test]
async fn legacy_fts_mib_conflicts_with_operation_memory(
    #[case] params: &dyn lance_index::IndexParams,
) {
    let mut dataset = write_dataset("memory://").await;
    let error = CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Inverted, params)
        .with_index_build_options(IndexBuildOptions {
            memory_limit_bytes: Some(8 << 20),
            ..Default::default()
        })
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains("FTS memory_limit_mb=2 conflicts"),
        "{error}"
    );
}

#[tokio::test]
async fn legacy_fts_worker_setting_still_works_on_ordinary_builds() {
    let mut dataset = write_dataset("memory://").await;
    dataset
        .create_index(
            &["text"],
            IndexType::Inverted,
            None,
            &InvertedIndexParams::default().memory_limit_mb(16),
            false,
        )
        .await
        .unwrap();
    assert_eq!(dataset.load_indices().await.unwrap().len(), 1);
}

#[tokio::test]
async fn process_defaults_and_guards_across_sessions() {
    const CHILD: &str = "LANCE_TEST_INDEX_BUILD_PROCESS_DEFAULTS";
    if std::env::var_os(CHILD).is_none() {
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "process_defaults_and_guards_across_sessions",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    let dir = TempStrDir::default();
    let mut first = write_dataset(&dir).await;
    let second = DatasetBuilder::from_uri(dir.as_ref())
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap();
    const GRANT: usize = 1 << 20;
    let config = IndexBuildCoordinatorConfig {
        total_memory_limit_bytes: GRANT + 4096 + 512,
        default_memory_limit_bytes: GRANT,
        max_queued_builds: 1,
    };
    configure_index_build_coordinator(config).unwrap();
    let first_resources = IndexBuildResources::acquire(
        IndexBuildOptions::default(),
        first.session().shared_spill_store(),
    )
    .await
    .unwrap();
    let second_resources = IndexBuildResources::acquire(
        IndexBuildOptions::default(),
        second.session().shared_spill_store(),
    );
    tokio::pin!(second_resources);
    assert!(futures::poll!(&mut second_resources).is_pending());
    assert_eq!(index_build_admission_stats().unwrap().queued_builds, 1);
    let error = first
        .create_index(
            &["id"],
            IndexType::NGram,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap_err();
    assert_unsupported(error, "memory_limit_bytes=Some(1048576)");
    let error = second
        .merge_existing_index_segments(Vec::new())
        .await
        .unwrap_err();
    assert_unsupported(error, "merge existing index segments");
    drop(first_resources);
    let second_resources = second_resources.await.unwrap();
    assert_eq!(second_resources.options().memory_limit_bytes, Some(GRANT));
    assert_eq!(second.count_rows(None).await.unwrap(), 4);
    drop(second_resources);
    assert_eq!(
        index_build_admission_stats().unwrap().granted_memory_bytes,
        0
    );
}

#[rstest::rstest]
#[case::tracked(false)]
#[case::untracked(true)]
fn build_runtime_shares_pool_and_disk_across_executions(#[case] skip_logging: bool) {
    let resources = IndexBuildResources::try_new(
        IndexBuildOptions {
            memory_limit_bytes: Some(1 << 20),
            ..Default::default()
        },
        Arc::new(LocalSpillStore::default()),
    )
    .unwrap();
    let options = LanceExecutionOptions {
        skip_logging,
        ..Default::default()
    };
    let session = new_session_context_with_runtime(&options, resources.runtime_env().clone());
    assert!(Arc::ptr_eq(&session.runtime_env(), resources.runtime_env()));
    assert!(!Arc::ptr_eq(
        &session.runtime_env(),
        &get_session_context(&options).runtime_env()
    ));

    let first = get_task_context(&session, &options).unwrap();
    let second = get_task_context(&session, &options).unwrap();
    for task in [&first, &second] {
        assert!(Arc::ptr_eq(
            &task.runtime_env().disk_manager,
            resources.disk_manager()
        ));
        assert!(Arc::ptr_eq(
            &task.runtime_env().cache_manager,
            &session.runtime_env().cache_manager
        ));
    }
    let MemoryLimit::Finite(bytes) = resources.memory_pool().memory_limit() else {
        panic!("expected a finite operator limit");
    };
    let full = MemoryConsumer::new("first execution").register(first.memory_pool());
    let other = MemoryConsumer::new("second execution").register(second.memory_pool());
    full.try_grow(bytes).unwrap();
    assert_eq!(
        resources.statistics().snapshot().accounted_memory_bytes,
        bytes
    );
    let error = other.try_grow(1).unwrap_err();
    assert!(error.to_string().contains("second execution"));
    drop(full);
    other.try_grow(bytes).unwrap();
}

#[derive(Debug)]
struct UntouchedIndexStore;

impl DeepSizeOf for UntouchedIndexStore {
    fn deep_size_of_children(&self, _: &mut Context) -> usize {
        0
    }
}

#[async_trait::async_trait]
impl IndexStore for UntouchedIndexStore {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn clone_arc(&self) -> Arc<dyn IndexStore> {
        panic!("cloned the destination store")
    }
    fn io_parallelism(&self) -> usize {
        panic!("read destination configuration")
    }
    fn with_io_priority(&self, _: u64) -> Arc<dyn IndexStore> {
        panic!("changed destination I/O priority")
    }
    fn with_io_buffer_size(&self, _: u64) -> Arc<dyn IndexStore> {
        panic!("changed destination I/O buffer size")
    }
    async fn new_index_file(
        &self,
        name: &str,
        _: Arc<Schema>,
    ) -> lance::Result<Box<dyn IndexWriter>> {
        panic!("created {name} before checking admission")
    }
    async fn open_index_file(&self, name: &str) -> lance::Result<Arc<dyn IndexReader>> {
        panic!("opened {name} before checking admission")
    }
    async fn copy_index_file(&self, name: &str, _: &dyn IndexStore) -> lance::Result<IndexFile> {
        panic!("copied {name} before checking admission")
    }
    async fn rename_index_file(&self, name: &str, _: &str) -> lance::Result<IndexFile> {
        panic!("renamed {name} before checking admission")
    }
    async fn delete_index_file(&self, name: &str) -> lance::Result<()> {
        panic!("deleted {name} before checking admission")
    }
    async fn list_files_with_sizes(&self) -> lance::Result<Vec<IndexFile>> {
        panic!("listed the destination before checking admission")
    }
}

fn local_index_store(path: &Path) -> LanceIndexStore {
    std::fs::create_dir_all(path).unwrap();
    LanceIndexStore::new(
        Arc::new(Storage::local()),
        StorePath::from_absolute_path(path).unwrap(),
        Arc::new(LanceCache::no_cache()),
    )
}

#[tokio::test]
async fn maintenance_admission_at_direct_entry_points() {
    const FIXTURE: &str = "LANCE_TEST_MAINTENANCE_ADMISSION_FIXTURE";
    const BOUNDED: &str = "LANCE_TEST_MAINTENANCE_ADMISSION_BOUNDED";
    let Some(uri) = std::env::var_os(FIXTURE) else {
        let directory = TempStrDir::default();
        let mut dataset = write_dataset(&directory).await;
        for (index_type, builtin, name) in [
            (IndexType::ZoneMap, BuiltinIndexType::ZoneMap, "zones"),
            (
                IndexType::BloomFilter,
                BuiltinIndexType::BloomFilter,
                "bloom",
            ),
        ] {
            dataset
                .create_index(
                    &["id"],
                    index_type,
                    Some(name.to_string()),
                    &ScalarIndexParams::for_builtin(builtin),
                    false,
                )
                .await
                .unwrap();
        }
        dataset
            .create_index(
                &["text"],
                IndexType::Inverted,
                Some("fts".into()),
                &InvertedIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        for bounded in ["0", "1"] {
            let result = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "maintenance_admission_at_direct_entry_points",
                    "--nocapture",
                ])
                .env(FIXTURE, directory.as_ref())
                .env(BOUNDED, bounded)
                .output()
                .unwrap();
            assert!(
                result.status.success(),
                "{}
{}",
                String::from_utf8_lossy(&result.stdout),
                String::from_utf8_lossy(&result.stderr)
            );
        }
        return;
    };
    let uri = uri.into_string().unwrap();
    let dataset = DatasetBuilder::from_uri(&uri).load().await.unwrap();
    let indices = dataset.load_indices().await.unwrap();
    let cache = LanceCache::no_cache();
    let mut loaded = Vec::new();
    for (name, plugin) in [
        ("zones", &ZoneMapIndexPlugin as &dyn ScalarIndexPlugin),
        ("bloom", &BloomFilterIndexPlugin as &dyn ScalarIndexPlugin),
        ("fts", &InvertedIndexPlugin as &dyn ScalarIndexPlugin),
    ] {
        let index = indices.iter().find(|index| index.name == name).unwrap();
        let store = local_index_store(
            &Path::new(&uri)
                .join("_indices")
                .join(index.uuid.to_string()),
        );
        loaded.push(
            plugin
                .load_index(
                    Arc::new(store),
                    index.index_details.as_deref().unwrap(),
                    u32::try_from(index.index_version).unwrap(),
                    None,
                    &cache,
                )
                .await
                .unwrap(),
        );
    }
    let zone = loaded[0].as_any().downcast_ref::<ZoneMapIndex>().unwrap();
    let bloom = loaded[1]
        .as_any()
        .downcast_ref::<BloomFilterIndex>()
        .unwrap();
    let fts = loaded[2].as_any().downcast_ref::<InvertedIndex>().unwrap();
    let mapping = RowAddrRemap::direct([(0, None)].into_iter().collect());
    let sq_params = SQBuildParams::default();
    let ngram = NGramIndexBuilder::try_new(Default::default()).unwrap();
    let coverage = RoaringBitmap::from_iter([0, 1]);
    let bounded = std::env::var(BOUNDED).unwrap() == "1";
    if bounded {
        configure_index_build_coordinator(IndexBuildCoordinatorConfig {
            total_memory_limit_bytes: (1 << 20) + 4096 + 512,
            default_memory_limit_bytes: 1 << 20,
            max_queued_builds: 1,
        })
        .unwrap();
    }
    let directory = TempDir::default();
    let batch = record_batch!(
        (VALUE_COLUMN_NAME, Int32, [5, 6]),
        (ROW_ADDR, UInt64, [0, 1])
    )
    .unwrap();
    let schema = batch.schema();
    let scan = || {
        RecordBatchStreamAdapter::new(schema.clone(), futures::stream::iter([Ok(batch.clone())]))
    };
    let untouched = UntouchedIndexStore;
    let input = || {
        RecordBatchStreamAdapter::new(
            schema.clone(),
            futures::stream::poll_fn(|_| {
                panic!("maintenance polled training input before admission")
            }),
        )
    };
    let new_zone = || ZoneMapSegmentBase::New(Default::default());
    let physical_rows = [(0, 2)].into_iter().collect();
    let zone_builder =
        || ZoneMapIndexBuilder::try_new(Default::default(), DataType::Int32).unwrap();
    let bloom_builder = || BloomFilterIndexBuilder::try_new(Default::default()).unwrap();
    if bounded {
        let translator = RowAddrTranslator::sync(mapping.clone());
        for result in [
            fts.remap(&mapping, &untouched).await,
            fts.remap_streaming(&translator, &untouched).await,
            fts.remap_with_columns(translator.as_ref(), &untouched, &[])
                .await,
        ] {
            let Err(error) = result else {
                panic!("FTS remap succeeded with process policy");
            };
            assert_unsupported(error, "FTS remap");
        }
        let mut builder = InvertedIndexBuilder::from_existing_index(
            InvertedIndexParams::default(),
            None,
            vec![0],
            Default::default(),
            None,
            RoaringBitmap::new(),
        );
        let source = Arc::new(UntouchedIndexStore);
        let error = builder
            .remap(&mapping, source.clone(), &untouched)
            .await
            .unwrap_err();
        assert_unsupported(error, "FTS remap");
        let error = builder
            .remap_streaming(&translator, source, &untouched)
            .await
            .unwrap_err();
        assert_unsupported(error, "FTS remap");
        let mut partition = InnerBuilder::new(0, false, Default::default());
        let error = partition.remap(&mapping).await.unwrap_err();
        assert_unsupported(error, "FTS remap");

        for column in ["vector", "missing"] {
            let error = build_sq_model(&dataset, column, DistanceType::L2, &sq_params)
                .await
                .unwrap_err();
            assert_unsupported(error, "SQ training");
        }
        let error = ngram
            .write_index(&untouched, Vec::new(), None)
            .await
            .unwrap_err();
        assert_unsupported(error, "n-gram index write");
        assert_eq!(
            index_build_admission_stats().unwrap().granted_memory_bytes,
            0
        );
        let error = zone_builder().write_index(&untouched).await.unwrap_err();
        assert_unsupported(error, "zone map index write");
        let error = bloom_builder().write_index(&untouched).await.unwrap_err();
        assert_unsupported(error, "Bloom filter index write");
        for (result, stage) in [
            (
                write_zonemap_segment(
                    new_zone(),
                    &DataType::Int32,
                    ReusedZones::new(true),
                    ScannedZones::default(),
                    &[],
                    &untouched,
                )
                .await,
                "zone map segment write",
            ),
            (
                build_zonemap_segment(
                    new_zone(),
                    &DataType::Int32,
                    ReusedZones::new(true),
                    None,
                    &physical_rows,
                    &[0],
                    &untouched,
                )
                .await,
                "zone map segment build",
            ),
            (
                build_zonemap_segment(
                    new_zone(),
                    &DataType::Int32,
                    ReusedZones::new(true),
                    Some(Box::pin(input())),
                    &physical_rows,
                    &[0],
                    &untouched,
                )
                .await,
                "zone map segment build",
            ),
            (
                merge_zonemap_indices_with_filters(&[(zone, &coverage)], &untouched).await,
                "zone map segment merge",
            ),
            (
                merge_bloomfilter_indices_with_new_data(
                    &[(bloom, &coverage)],
                    Box::pin(input()),
                    &untouched,
                )
                .await,
                "Bloom filter segment merge",
            ),
        ] {
            let Err(error) = result else {
                panic!("{stage} succeeded with process policy");
            };
            assert_unsupported(error, stage);
        }
    } else {
        let remap_store = local_index_store(&directory.std_path().join("fts-remap"));
        let remapped = fts.remap(&mapping, &remap_store).await.unwrap();
        assert!(!remapped.files.is_empty());
        let model = build_sq_model(&dataset, "vector", DistanceType::L2, &sq_params)
            .await
            .unwrap();
        assert_eq!(model.metadata().bounds, 1.0..8.0);
        let ngram_store = local_index_store(&directory.std_path().join("ngram-write"));
        ngram
            .write_index(&ngram_store, Vec::new(), None)
            .await
            .unwrap();
        assert_eq!(ngram_store.list_files_with_sizes().await.unwrap().len(), 1);
        let direct_zone = local_index_store(&directory.std_path().join("direct-zone"));
        let direct_bloom = local_index_store(&directory.std_path().join("direct-bloom"));
        assert!(
            !zone_builder()
                .write_index(&direct_zone)
                .await
                .unwrap()
                .is_empty()
        );
        assert!(
            !bloom_builder()
                .write_index(&direct_bloom)
                .await
                .unwrap()
                .is_empty()
        );
        let write = local_index_store(&directory.std_path().join("write"));
        let zone_merge = local_index_store(&directory.std_path().join("zone-merge"));
        let bloom_merge = local_index_store(&directory.std_path().join("bloom-merge"));
        assert!(
            !write_zonemap_segment(
                new_zone(),
                &DataType::Int32,
                ReusedZones::new(true),
                ScannedZones::default(),
                &[],
                &write
            )
            .await
            .unwrap()
            .files
            .is_empty()
        );
        assert!(
            !merge_zonemap_indices_with_filters(&[(zone, &coverage)], &zone_merge)
                .await
                .unwrap()
                .files
                .is_empty()
        );
        let new_fragments = RoaringBitmap::from_iter([1]);
        assert!(
            !merge_bloomfilter_indices_with_new_data(
                &[(bloom, &new_fragments)],
                Box::pin(scan()),
                &bloom_merge
            )
            .await
            .unwrap()
            .files
            .is_empty()
        );
    }
}

#[path = "index_build_resources/publication.rs"]
mod publication;

#[path = "index_build_resources/maintenance.rs"]
mod maintenance;

#[rstest::rstest]
#[case::btree(IndexType::BTree, BuiltinIndexType::BTree, false)]
#[case::bitmap(IndexType::Bitmap, BuiltinIndexType::Bitmap, true)]
#[tokio::test]
async fn bounded_scalar_create_and_optimize(
    #[case] index_type: IndexType,
    #[case] kind: BuiltinIndexType,
    #[case] stable_row_ids: bool,
) {
    let dir = TempStrDir::default();
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3, 4, 5, 6, 7]),
        (
            "value",
            Utf8,
            [
                None,
                Some("e"),
                Some("a"),
                Some("c"),
                None,
                Some("a"),
                Some("d"),
                Some("a")
            ]
        )
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.slice(0, 7))], batch.schema()),
        dir.as_ref(),
        Some(WriteParams {
            enable_stable_row_ids: stable_row_ids,
            max_rows_per_file: 3,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.delete("id = 2").await.unwrap();
    let read_budget = Arc::new(lance_io::read_budget::ReadMemoryBudget::new(1));
    if stable_row_ids {
        dataset = DatasetBuilder::from_uri(dir.as_ref())
            .with_session(Arc::new(
                Session::default().with_read_memory_budget(read_budget.clone()),
            ))
            .load()
            .await
            .unwrap();
    }
    let options = IndexBuildOptions {
        memory_limit_bytes: Some(64 << 20),
        spill_limit_bytes: Some(16 << 20),
    };
    let params = ScalarIndexParams::for_builtin(kind);
    let context = dataset
        .acquire_index_build_resources(options.clone())
        .await
        .unwrap()
        .unwrap();
    let mismatch = CreateIndexBuilder::new(&mut dataset, &["value"], index_type, &params)
        .with_index_build_options(IndexBuildOptions {
            spill_limit_bytes: Some(8 << 20),
            ..options.clone()
        })
        .with_index_build_resources(context.clone())
        .await
        .unwrap_err();
    assert!(matches!(mismatch, Error::InvalidInput { .. }), "{mismatch}");
    assert!(
        mismatch
            .to_string()
            .contains("do not match the resolved build options")
    );
    assert_eq!(context.memory_pool().reserved(), 0);

    let index = CreateIndexBuilder::new(&mut dataset, &["value"], index_type, &params)
        .with_index_build_options(options.clone())
        .with_index_build_resources(context.clone())
        .await
        .unwrap();
    assert_eq!(index.fragment_bitmap.unwrap().len(), 3);
    assert_eq!(context.memory_pool().reserved(), 0);
    if stable_row_ids {
        assert!(read_budget.stats().overdrawn_bytes > 0);
        assert_eq!(read_budget.reserved_bytes(), 0);
    }
    let before = dataset.version_id();
    let reused = CreateIndexBuilder::new(&mut dataset, &["value"], index_type, &params)
        .with_index_build_options(options.clone())
        .with_index_build_resources(context)
        .await
        .unwrap_err();
    assert!(matches!(reused, Error::InvalidInput { .. }), "{reused}");
    assert!(reused.to_string().contains("already ran an invocation"));
    assert_eq!(dataset.version_id(), before);

    dataset
        .append(
            RecordBatchIterator::new([Ok(batch.slice(7, 1))], batch.schema()),
            None,
        )
        .await
        .unwrap();
    dataset
        .optimize_indices(&OptimizeOptions::merge(1).with_index_build_options(options))
        .await
        .unwrap();
    for (predicate, expected) in [("value = 'a'", vec![5, 7]), ("value IS NULL", vec![0, 4])] {
        let result = dataset
            .scan()
            .project(&["id"])
            .unwrap()
            .filter(predicate)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let mut ids = result["id"]
            .as_any()
            .downcast_ref::<arrow_array::Int32Array>()
            .unwrap()
            .values()
            .to_vec();
        ids.sort_unstable();
        assert_eq!(ids, expected);
    }
}

#[tokio::test]
async fn bounded_btree_refuses_an_insufficient_grant_before_publication() {
    let dir = TempStrDir::default();
    let mut dataset = write_dataset(dir.as_ref()).await;
    let version = dataset.version_id();
    let error = CreateIndexBuilder::new(
        &mut dataset,
        &["id"],
        IndexType::BTree,
        &ScalarIndexParams::default(),
    )
    .with_index_build_options(IndexBuildOptions {
        memory_limit_bytes: Some(512 << 10),
        spill_limit_bytes: Some(1 << 20),
    })
    .await
    .unwrap_err();
    assert!(matches!(error, Error::External { .. }), "{error}");
    assert!(
        error.to_string().contains("index publication metadata"),
        "{error}"
    );
    assert_eq!(dataset.version_id(), version);
    assert!(dataset.load_indices().await.unwrap().is_empty());
}

#[rstest::rstest]
#[case::empty(0, 0, 8, 0)]
#[case::all_null(9, 9, 4, 0)]
#[case::null_prefix(17, 5, 4, 0)]
#[case::high_cardinality(129, 1, 64, 8)]
#[case::wide_value(3, 1, 2, 131072)]
#[tokio::test]
async fn test_resource_btree_sorted_output(
    #[case] rows: usize,
    #[case] nulls: usize,
    #[case] page_rows: usize,
    #[case] key_bytes: usize,
    #[values(0_u8, 1, 2)] batching: u8,
) {
    let directory = tempfile::tempdir().unwrap();
    let store = local_index_store(directory.path());
    let resources = lance_index::resources::IndexBuildResources::try_new(
        IndexBuildOptions {
            memory_limit_bytes: Some(16 * 1024 * 1024),
            spill_limit_bytes: Some(8 * 1024 * 1024),
        },
        Arc::new(LocalSpillStore::new().unwrap()),
    )
    .unwrap();
    let pool = resources.memory_pool().clone();
    let callback = resources.scratch_memory_pool();
    let schema = Arc::new(
        MemoryOwned::try_new(callback.as_ref(), "test source schema", 4096, || {
            Ok(Arc::new(arrow_schema::Schema::new(vec![
                arrow_schema::Field::new("value", arrow_schema::DataType::Utf8, true),
                arrow_schema::Field::new("_rowaddr", arrow_schema::DataType::UInt64, false),
            ])))
        })
        .unwrap(),
    );
    let input_schema = schema.clone();
    let input_pool = callback.clone();
    let source = futures::stream::iter(0..rows)
        .map(move |row| {
            MemoryOwned::try_new(
                input_pool.as_ref(),
                "test source row",
                4096 + key_bytes * 4,
                || {
                    let value =
                        (row >= nulls).then(|| format!("{row:04}{}", "x".repeat(key_bytes)));
                    Ok(arrow_array::RecordBatch::try_new(
                        input_schema.value().clone(),
                        vec![
                            Arc::new(arrow_array::StringArray::from(vec![value])),
                            Arc::new(arrow_array::UInt64Array::from(vec![row as u64])),
                        ],
                    )?)
                },
            )
            .and_then(|batch| batch.with_owner(input_schema.clone()))
        })
        .boxed();
    let mut batches =
        ResourceBatchStream::try_new(source, schema, callback.clone(), page_rows).unwrap();
    batches = match batching {
        1 => batches.with_byte_target(1).unwrap(),
        2 => batches.with_input_boundaries().unwrap(),
        _ => batches,
    };
    let files = train_btree_index_with_resources(batches, &store, resources.clone())
        .await
        .unwrap();
    assert_eq!(files.len(), 2);
    drop(resources);
    drop(callback);
    assert_eq!(pool.reserved(), 0);
    let pages = store.open_index_file("page_data.lance").await.unwrap();
    assert_eq!(pages.num_rows(), rows);
    let actual = pages.read_range(0..rows, None).await.unwrap();
    let values = actual.column_by_name("values").unwrap().as_string::<i32>();
    let ids = actual
        .column_by_name("ids")
        .unwrap()
        .as_primitive::<UInt64Type>();
    for row in 0..rows {
        assert_eq!(values.is_null(row), row < nulls);
        if row >= nulls {
            assert_eq!(
                values.value(row),
                format!("{row:04}{}", "x".repeat(key_bytes))
            );
        }
        assert_eq!(ids.value(row), row as u64);
    }
    let lookup = store.open_index_file("page_lookup.lance").await.unwrap();
    let count = rows.div_ceil(page_rows);
    assert_eq!(lookup.num_rows(), count);
    let stats = lookup.read_range(0..count, None).await.unwrap();
    let minimums = stats.column_by_name("min").unwrap().as_string::<i32>();
    let maximums = stats.column_by_name("max").unwrap().as_string::<i32>();
    let null_counts = stats
        .column_by_name("null_count")
        .unwrap()
        .as_primitive::<UInt32Type>();
    let page_numbers = stats
        .column_by_name("page_idx")
        .unwrap()
        .as_primitive::<UInt32Type>();
    for page in 0..count {
        let start = page * page_rows;
        let end = ((page + 1) * page_rows).min(rows) - 1;
        assert_eq!(minimums.is_null(page), start < nulls);
        assert_eq!(maximums.is_null(page), end < nulls);
        if start >= nulls {
            assert_eq!(
                minimums.value(page),
                format!("{start:04}{}", "x".repeat(key_bytes))
            );
        }
        if end >= nulls {
            assert_eq!(
                maximums.value(page),
                format!("{end:04}{}", "x".repeat(key_bytes))
            );
        }
        assert_eq!(
            null_counts.value(page) as usize,
            nulls.saturating_sub(start).min(end - start + 1)
        );
        assert_eq!(page_numbers.value(page) as usize, page);
    }
}

#[rstest::rstest]
#[case::empty(0)]
#[case::nullable(3)]
#[tokio::test]
async fn test_resource_batch_spill_roundtrip(#[case] rows: usize) {
    let resources = lance_index::resources::IndexBuildResources::try_new(
        IndexBuildOptions {
            memory_limit_bytes: Some(8 * 1024 * 1024),
            spill_limit_bytes: Some(1024 * 1024),
        },
        Arc::new(LocalSpillStore::new().unwrap()),
    )
    .unwrap();
    let pool = resources.memory_pool().clone();
    let callback = resources.scratch_memory_pool();
    let schema = Arc::new(
        MemoryOwned::try_new(callback.as_ref(), "test schema", 8192, || {
            Ok(Arc::new(arrow_schema::Schema::new(vec![
                arrow_schema::Field::new("value", arrow_schema::DataType::Utf8, true),
                arrow_schema::Field::new("id", arrow_schema::DataType::UInt64, false),
            ])))
        })
        .unwrap(),
    );
    let mut writer = BatchSpillWriter::try_new(schema.clone(), resources.clone())
        .await
        .unwrap();
    for frame in 0..2 {
        let batch = MemoryOwned::try_new(callback.as_ref(), "test frame", 8192, || {
            Ok(arrow_array::RecordBatch::try_new(
                schema.value().clone(),
                vec![
                    Arc::new(arrow_array::StringArray::from(
                        (0..rows)
                            .map(|row| (row != 1).then(|| format!("value-{}", frame * rows + row)))
                            .collect::<Vec<_>>(),
                    )),
                    Arc::new(arrow_array::UInt64Array::from(
                        (0..rows)
                            .map(|row| (frame * rows + row) as u64)
                            .collect::<Vec<_>>(),
                    )),
                ],
            )?)
        })
        .unwrap()
        .with_owner(schema.clone())
        .unwrap();
        writer.append(batch).await.unwrap();
    }
    let run = Arc::new(writer.finish().await.unwrap());
    assert_eq!(run.num_rows(), (rows * 2) as u64);
    let mut reader = run.clone().reader().await.unwrap();
    for frame in 0..2 {
        let batch = reader.next_batch().await.unwrap().unwrap();
        assert_eq!(batch.value().num_rows(), rows);
        let values = batch.value()["value"].as_string::<i32>();
        let ids = batch.value()["id"].as_primitive::<UInt64Type>();
        for row in 0..rows {
            assert_eq!(values.is_null(row), row == 1);
            if row != 1 {
                assert_eq!(values.value(row), format!("value-{}", frame * rows + row));
            }
            assert_eq!(ids.value(row), (frame * rows + row) as u64);
        }
    }
    assert!(reader.next_batch().await.unwrap().is_none());
    drop(reader);
    let mut reader = run.clone().reader().await.unwrap();
    let output = reader.next_batch().await.unwrap().unwrap();
    drop(reader);
    drop(run);
    drop(schema);
    drop(resources);
    drop(callback);
    assert!(pool.reserved() > 0);
    assert_eq!(output.value().num_rows(), rows);
    drop(output);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn test_resource_batch_spill_disk_failure_releases_quota() {
    let resources = lance_index::resources::IndexBuildResources::try_new(
        IndexBuildOptions {
            memory_limit_bytes: Some(8 * 1024 * 1024),
            spill_limit_bytes: Some(64),
        },
        Arc::new(LocalSpillStore::new().unwrap()),
    )
    .unwrap();
    let pool = resources.memory_pool().clone();
    let callback = resources.scratch_memory_pool();
    let schema = Arc::new(
        MemoryOwned::try_new(callback.as_ref(), "test schema", 8192, || {
            Ok(Arc::new(arrow_schema::Schema::new(vec![
                arrow_schema::Field::new("value", arrow_schema::DataType::Int32, false),
            ])))
        })
        .unwrap(),
    );
    let mut writer = BatchSpillWriter::try_new(schema.clone(), resources.clone())
        .await
        .unwrap();
    let input = MemoryOwned::try_new(callback.as_ref(), "test frame", 8192, || {
        Ok(arrow_array::RecordBatch::try_new(
            schema.value().clone(),
            vec![Arc::new(arrow_array::Int32Array::from(vec![1, 2, 3]))],
        )?)
    })
    .unwrap()
    .with_owner(schema.clone())
    .unwrap();
    let error = writer.append(input).await.unwrap_err();
    assert!(matches!(error, Error::DiskCapExceeded { .. }));
    let error = writer.finish().await.err().unwrap();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(error.to_string().contains("failed or cancelled"));
    let (mut writer, spill) = resources.spill_store().new_spill().await.unwrap();
    writer.write_all(&[0_u8; 64]).await.unwrap();
    lance_io::traits::Writer::shutdown(&mut writer)
        .await
        .unwrap();
    drop(writer);
    drop(spill);
    drop(schema);
    drop(callback);
    drop(resources);
    assert_eq!(pool.reserved(), 0);
}

#[rstest::rstest]
#[case::both_empty(0, 0, 3)]
#[case::empty_left(0, 5, 3)]
#[case::empty_right(5, 0, 3)]
#[case::interleaved(5, 5, 3)]
#[case::one_row_frames(5, 5, 1)]
#[tokio::test]
async fn test_resource_batch_spill_merge(
    #[case] left_rows: usize,
    #[case] right_rows: usize,
    #[case] output_rows: usize,
) {
    let resources = lance_index::resources::IndexBuildResources::try_new(
        IndexBuildOptions {
            memory_limit_bytes: Some(8 * 1024 * 1024),
            spill_limit_bytes: Some(4 * 1024 * 1024),
        },
        Arc::new(LocalSpillStore::new().unwrap()),
    )
    .unwrap();
    let pool = resources.memory_pool().clone();
    let callback = resources.scratch_memory_pool();
    let schema = Arc::new(
        MemoryOwned::try_new(callback.as_ref(), "test schema", 8192, || {
            Ok(Arc::new(arrow_schema::Schema::new(vec![
                arrow_schema::Field::new("value", arrow_schema::DataType::Int32, true),
                arrow_schema::Field::new("id", arrow_schema::DataType::UInt64, false),
            ])))
        })
        .unwrap(),
    );
    let mut runs = Vec::with_capacity(2);
    for (side, rows) in [left_rows, right_rows].into_iter().enumerate() {
        let mut writer = BatchSpillWriter::try_new(schema.clone(), resources.clone())
            .await
            .unwrap();
        for start in (0..rows).step_by(2) {
            let end = (start + 2).min(rows);
            let batch = MemoryOwned::try_new(callback.as_ref(), "test merge frame", 8192, || {
                Ok(arrow_array::RecordBatch::try_new(
                    schema.value().clone(),
                    vec![
                        Arc::new(arrow_array::Int32Array::from(
                            (start..end)
                                .map(|row| (row != 0).then_some((row * 2 + side) as i32))
                                .collect::<Vec<_>>(),
                        )),
                        Arc::new(arrow_array::UInt64Array::from(
                            (start..end)
                                .map(|row| (row * 2 + side) as u64)
                                .collect::<Vec<_>>(),
                        )),
                    ],
                )?)
            })
            .unwrap()
            .with_owner(schema.clone())
            .unwrap();
            writer.append(batch).await.unwrap();
        }
        runs.push(Arc::new(writer.finish().await.unwrap()));
    }
    let right = runs.pop().unwrap();
    let left = runs.pop().unwrap();
    let merged = Arc::new(
        merge_batch_spills(left, right, "value", Default::default(), output_rows)
            .await
            .unwrap(),
    );
    assert_eq!(merged.num_rows(), (left_rows + right_rows) as u64);
    let mut reader = merged.clone().reader().await.unwrap();
    let mut values = Vec::new();
    let mut ids = Vec::new();
    while let Some(batch) = reader.next_batch().await.unwrap() {
        assert!(batch.value().num_rows() <= output_rows);
        let keys = batch.value()["value"].as_primitive::<Int32Type>();
        let addresses = batch.value()["id"].as_primitive::<UInt64Type>();
        for row in 0..batch.value().num_rows() {
            values.push((!keys.is_null(row)).then(|| keys.value(row)));
            ids.push(addresses.value(row));
        }
    }
    let mut expected = [left_rows, right_rows]
        .into_iter()
        .enumerate()
        .flat_map(|(side, rows)| {
            (0..rows).map(move |row| (row != 0).then_some((row * 2 + side) as i32))
        })
        .collect::<Vec<_>>();
    expected.sort_unstable();
    assert_eq!(values, expected);
    ids.sort_unstable();
    let mut expected_ids = [left_rows, right_rows]
        .into_iter()
        .enumerate()
        .flat_map(|(side, rows)| (0..rows).map(move |row| (row * 2 + side) as u64))
        .collect::<Vec<_>>();
    expected_ids.sort_unstable();
    assert_eq!(ids, expected_ids);
    drop(reader);
    drop(merged);
    drop(schema);
    drop(callback);
    drop(resources);
    assert_eq!(pool.reserved(), 0);
}

#[rstest::rstest]
#[case::empty(0, 0, 8, false, false, false)]
#[case::ample(513, 128, 64, false, false, false)]
#[case::wide_pressure(4097, 128, 8, true, false, false)]
#[tokio::test]
async fn test_resource_external_sort(
    #[case] rows: usize,
    #[case] key_bytes: usize,
    #[case] memory_mb: usize,
    #[case] expect_spill: bool,
    #[case] all_null: bool,
    #[case] descending: bool,
) {
    let resources = lance_index::resources::IndexBuildResources::try_new(
        IndexBuildOptions {
            memory_limit_bytes: Some(memory_mb * 1024 * 1024),
            spill_limit_bytes: Some(16 * 1024 * 1024),
        },
        Arc::new(LocalSpillStore::new().unwrap()),
    )
    .unwrap();
    let pool = resources.memory_pool().clone();
    let callback = resources.scratch_memory_pool();
    let schema = Arc::new(
        MemoryOwned::try_new(callback.as_ref(), "test schema", 8192, || {
            Ok(Arc::new(arrow_schema::Schema::new(vec![
                arrow_schema::Field::new("value", arrow_schema::DataType::Utf8, true),
                arrow_schema::Field::new("id", arrow_schema::DataType::UInt64, false),
            ])))
        })
        .unwrap(),
    );
    let input_schema = schema.clone();
    let input_pool = callback.clone();
    let source = futures::stream::iter(
        std::iter::once(None)
            .chain((0..rows).step_by(17).map(Some))
            .chain([None, None]),
    )
    .map(move |start| {
        MemoryOwned::try_new(
            input_pool.as_ref(),
            "test sort input",
            8192 + 17 * (key_bytes + 128),
            || {
                let Some(start) = start else {
                    return Ok(RecordBatch::new_empty(input_schema.value().clone()));
                };
                let ids = (start..(start + 17).min(rows))
                    .map(|row| (rows - row - 1) as u64)
                    .collect::<Vec<_>>();
                let values = ids
                    .iter()
                    .map(|id| {
                        (!all_null && id % 11 != 0)
                            .then(|| format!("{:03}{}", id % 97, "x".repeat(key_bytes)))
                    })
                    .collect::<Vec<_>>();
                Ok(arrow_array::RecordBatch::try_new(
                    input_schema.value().clone(),
                    vec![
                        Arc::new(arrow_array::StringArray::from(values)),
                        Arc::new(arrow_array::UInt64Array::from(ids)),
                    ],
                )?)
            },
        )
        .and_then(|batch| batch.with_owner(input_schema.clone()))
    })
    .boxed();
    let mut sorted = lance_index::scalar::sort::ResourceSortStream::try_new(
        source,
        schema.clone(),
        resources.clone(),
        "value",
        arrow_schema::SortOptions {
            descending,
            nulls_first: !descending,
        },
        64,
    )
    .unwrap();
    let mut values = Vec::with_capacity(rows);
    let mut ids = Vec::with_capacity(rows);
    while let Some(batch) = sorted.next_batch().await.unwrap() {
        assert!(batch.value().num_rows() <= 64);
        let keys = batch.value()["value"].as_string::<i32>();
        let addresses = batch.value()["id"].as_primitive::<UInt64Type>();
        for row in 0..batch.value().num_rows() {
            let id = addresses.value(row);
            let value = (!keys.is_null(row)).then(|| keys.value(row).to_owned());
            let expected = (!all_null && id % 11 != 0)
                .then(|| format!("{:03}{}", id % 97, "x".repeat(key_bytes)));
            assert_eq!(value, expected);
            values.push(value);
            ids.push(id);
        }
    }
    assert_eq!(sorted.spill_count() > 0, expect_spill);
    assert!(values.windows(2).all(|pair| if descending {
        match (&pair[0], &pair[1]) {
            (None, Some(_)) => false,
            (Some(_), None) | (None, None) => true,
            (Some(left), Some(right)) => left >= right,
        }
    } else {
        pair[0] <= pair[1]
    }));
    ids.sort_unstable();
    assert_eq!(ids, (0..rows as u64).collect::<Vec<_>>());
    drop(sorted);
    drop(schema);
    drop(callback);
    drop(resources);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn test_resource_external_sort_cancel_source() {
    let resources = lance_index::resources::IndexBuildResources::try_new(
        IndexBuildOptions {
            memory_limit_bytes: Some(8 * 1024 * 1024),
            ..Default::default()
        },
        Arc::new(LocalSpillStore::new().unwrap()),
    )
    .unwrap();
    let pool = resources.memory_pool().clone();
    let callback = resources.scratch_memory_pool();
    let schema = Arc::new(
        MemoryOwned::try_new(callback.as_ref(), "test schema", 8192, || {
            Ok(Arc::new(arrow_schema::Schema::new(vec![
                arrow_schema::Field::new("value", arrow_schema::DataType::Int32, true),
            ])))
        })
        .unwrap(),
    );
    let mut sorted = lance_index::scalar::sort::ResourceSortStream::try_new(
        futures::stream::pending().boxed(),
        schema,
        resources.clone(),
        "value",
        Default::default(),
        64,
    )
    .unwrap();
    assert!(futures::FutureExt::now_or_never(sorted.next_batch()).is_none());
    let error = sorted.next_batch().await.err().unwrap();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(error.to_string().contains("cannot resume"));
    drop(sorted);
    drop(callback);
    drop(resources);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn test_resource_btree_byte_limited_pages() {
    let dir = TempStrDir::default();
    let key = |id| format!("{id:03}{}", "x".repeat(4096));
    let batch = record_batch!(
        ("id", Int32, (0..43).rev().collect::<Vec<_>>()),
        ("value", Utf8, (0..43).rev().map(key).collect::<Vec<_>>())
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        dir.as_ref(),
        Some(WriteParams {
            max_rows_per_file: 15,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree)
        .with_params(&serde_json::json!({ "zone_size": 7 }));
    CreateIndexBuilder::new(&mut dataset, &["value"], IndexType::BTree, &params)
        .with_index_build_options(IndexBuildOptions {
            memory_limit_bytes: Some(32 << 20),
            spill_limit_bytes: Some(8 << 20),
        })
        .await
        .unwrap();
    let result = dataset
        .scan()
        .project(&["id"])
        .unwrap()
        .filter(&format!(
            "value IN ('{}','{}','{}')",
            key(6),
            key(7),
            key(42)
        ))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut ids = result["id"]
        .as_any()
        .downcast_ref::<arrow_array::Int32Array>()
        .unwrap()
        .values()
        .to_vec();
    ids.sort_unstable();
    assert_eq!(ids, [6, 7, 42]);
}

#[tokio::test]
async fn bounded_scalar_publication_catches_up_to_append() {
    let dir = TempStrDir::default();
    let mut building = write_dataset(dir.as_ref()).await;
    let read_version = building.version_id();
    let mut writer = building.clone();
    let data = writer
        .scan()
        .limit(Some(1), None)
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    writer
        .append(
            RecordBatchIterator::new([Ok(data.clone())], data.schema()),
            None,
        )
        .await
        .unwrap();
    let segment = CreateIndexBuilder::new(
        &mut building,
        &["id"],
        IndexType::Bitmap,
        &ScalarIndexParams::default(),
    )
    .with_index_build_options(IndexBuildOptions {
        memory_limit_bytes: Some(64 << 20),
        spill_limit_bytes: Some(16 << 20),
    })
    .await
    .unwrap();
    assert_eq!(segment.dataset_version, read_version);
    assert_eq!(segment.fragment_bitmap.unwrap().len(), 2);
    assert_eq!(building.version_id(), writer.version_id() + 1);
    assert_eq!(building.count_rows(None).await.unwrap(), 5);
}

#[tokio::test]
async fn bounded_bitmap_sorts_boolean_input() {
    let dir = TempStrDir::default();
    let batch = record_batch!(
        ("id", Int32, [0, 1, 2, 3, 4]),
        (
            "value",
            Boolean,
            [Some(true), None, Some(false), Some(true), None]
        )
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        dir.as_ref(),
        Some(WriteParams {
            max_rows_per_file: 3,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    CreateIndexBuilder::new(
        &mut dataset,
        &["value"],
        IndexType::Bitmap,
        &ScalarIndexParams::default(),
    )
    .with_index_build_options(IndexBuildOptions {
        memory_limit_bytes: Some(32 << 20),
        spill_limit_bytes: Some(8 << 20),
    })
    .await
    .unwrap();
    for (predicate, expected) in [("value = true", vec![0, 3]), ("value IS NULL", vec![1, 4])] {
        let result = dataset
            .scan()
            .project(&["id"])
            .unwrap()
            .filter(predicate)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let mut ids = result["id"].as_primitive::<Int32Type>().values().to_vec();
        ids.sort_unstable();
        assert_eq!(ids, expected);
    }
}
