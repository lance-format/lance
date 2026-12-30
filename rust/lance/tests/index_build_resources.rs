// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{any::Any, path::Path, process::Command, sync::Arc};

use arrow_array::{
    FixedSizeListArray, RecordBatch, RecordBatchIterator, record_batch, types::Float32Type,
};
use arrow_schema::{DataType, Schema};
use datafusion::execution::memory_pool::{MemoryConsumer, MemoryLimit};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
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
    },
};
use lance_datafusion::exec::{
    LanceExecutionOptions, get_session_context, get_task_context, new_session_context_with_runtime,
};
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
        inverted::{
            InvertedIndex, InvertedIndexBuilder, InvertedIndexParams, InvertedIndexPlugin,
            builder::InnerBuilder,
        },
        lance_format::LanceIndexStore,
        ngram::NGramIndexBuilder,
        registry::{ScalarIndexPlugin, VALUE_COLUMN_NAME},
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
    assert_unsupported(error, "BTree create");

    let error = dataset
        .index_segment_builder(&["id"], IndexType::BTree, &params)
        .with_index_build_options(options.clone())
        .execute()
        .await
        .unwrap_err();
    assert_unsupported(error, "BTree create");

    let optimize = OptimizeOptions::new().with_index_build_options(options);
    assert_unsupported(
        dataset.optimize_indices(&optimize).await.unwrap_err(),
        "optimize indices",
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
            IndexType::BTree,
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

#[path = "index_build_resources/maintenance.rs"]
mod maintenance;
