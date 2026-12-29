// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Exercise registration from a downstream crate, without changing the builtin registry.

use std::sync::{Arc, LazyLock, OnceLock};

use arrow_array::{ListArray, RecordBatch, RecordBatchIterator, record_batch, types::Int32Type};
use arrow_schema::{DataType, Field};
use datafusion::execution::SendableRecordBatchStream;
use lance::{
    Dataset,
    dataset::{
        CommitBuilder, UpdateBuilder, WriteParams,
        optimize::{CompactionOptions, compact_files},
        transaction::{Operation, Transaction},
    },
    index::{DatasetIndexExt, DatasetIndexInternalExt, register_scalar_index_plugin},
};
use lance_core::{Error, Result, cache::LanceCache};
use lance_derive::async_trait;
use lance_file::reader::{FileReader, FileReaderOptions};
use lance_index::{
    IndexType,
    metrics::NoOpMetricsCollector,
    optimize::OptimizeOptions,
    progress::IndexBuildProgress,
    registry::IndexPluginRegistry,
    scalar::{
        CreatedIndex, IndexStore, OldIndexDataFilter, RowIdRemapper, ScalarIndex,
        ScalarIndexParams,
        expression::{SargableQueryParser, ScalarQueryParser},
        label_list::{LabelListIndex, LabelListIndexPlugin},
        registry::{BasicTrainer, ScalarIndexMerger, ScalarIndexPlugin, TrainingRequest},
        seed::{IndexSeedWriter, SEED_META_KEY_PREFIX},
        zonemap::{ZoneMapIndexPlugin, ZoneMapSeedVersion, ZoneMapSeedWriter},
    },
};
use lance_io::{
    scheduler::{ScanScheduler, SchedulerConfig},
    utils::CachedFileSize,
};
use prost::Name;
use rstest::rstest;
use tempfile::tempdir;

#[derive(Clone, PartialEq, prost::Message)]
struct ExampleIndexDetails {}

impl Name for ExampleIndexDetails {
    const NAME: &'static str = "ExampleIndexDetails";
    const PACKAGE: &'static str = "example.index";
}

#[derive(Debug, Default)]
struct ExampleIndexPlugin {
    max_version: OnceLock<u32>,
}

const ROWS_PER_ZONE: u64 = 2;

// Every test registers before its first dataset operation, even when tests run concurrently.
static REGISTRATION: LazyLock<()> = LazyLock::new(|| {
    register_scalar_index_plugin::<ExampleIndexDetails, ExampleIndexPlugin>().unwrap();
    register_scalar_index_plugin::<TagsIndexDetails, TagsPlugin>().unwrap();
});

#[async_trait]
impl BasicTrainer for ExampleIndexPlugin {
    fn new_training_request(
        &self,
        params: &str,
        field: &Field,
    ) -> Result<Box<dyn TrainingRequest>> {
        ZoneMapIndexPlugin.new_training_request(params, field)
    }

    async fn train_index(
        &self,
        data: SendableRecordBatchStream,
        index_store: &dyn IndexStore,
        request: Box<dyn TrainingRequest>,
        fragment_ids: Option<Vec<u32>>,
        progress: Arc<dyn IndexBuildProgress>,
    ) -> Result<CreatedIndex> {
        let mut created = ZoneMapIndexPlugin
            .train_index(data, index_store, request, fragment_ids, progress)
            .await?;
        created.index_details = prost_types::Any::from_msg(&ExampleIndexDetails {})?;
        Ok(created)
    }
}

#[async_trait]
impl ScalarIndexPlugin for ExampleIndexPlugin {
    // Deliberately does not implement `can_remap`: this plugin predates the
    // metadata capability and must keep compiling through its default.
    fn basic_trainer(&self) -> Option<&dyn BasicTrainer> {
        Some(self)
    }

    fn name(&self) -> &str {
        "Example"
    }

    fn provides_exact_answer(&self) -> bool {
        false
    }

    /// The example delegates its storage to ZoneMap, so it supports exactly
    /// the file versions that plugin writes and reads.
    fn current_minor_version(
        &self,
        _index_version: u32,
        _index_details: &prost_types::Any,
    ) -> Option<u32> {
        Some(0)
    }

    fn version(&self) -> u32 {
        *self
            .max_version
            .get()
            .expect("version requires an attached registry")
    }

    fn attach_registry(&self, registry: Arc<IndexPluginRegistry>) {
        let delegate = registry.get_plugin_by_name("zonemap").unwrap();
        self.max_version.set(delegate.version()).unwrap();
    }

    fn new_query_parser(
        &self,
        index_name: String,
        _index_details: &prost_types::Any,
    ) -> Option<Box<dyn ScalarQueryParser>> {
        Some(Box::new(SargableQueryParser::new(
            index_name,
            self.name().to_string(),
            true,
        )))
    }

    async fn load_index(
        &self,
        index_store: Arc<dyn IndexStore>,
        index_details: &prost_types::Any,
        index_version: u32,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Arc<dyn ScalarIndex>> {
        ZoneMapIndexPlugin
            .load_index(
                index_store,
                index_details,
                index_version,
                frag_reuse_index,
                cache,
            )
            .await
    }

    async fn create_seed_writer(
        &self,
        field_path: &str,
        data_type: &DataType,
        index_details: &prost_types::Any,
    ) -> Result<Option<Box<dyn IndexSeedWriter>>> {
        index_details.to_msg::<ExampleIndexDetails>()?;
        Ok(Some(Box::new(
            ZoneMapSeedWriter::new(field_path, ROWS_PER_ZONE, data_type.clone())?
                .with_version(ZoneMapSeedVersion::V0),
        )))
    }
}

#[rstest]
#[case::compaction(true)]
#[case::row_rewrite(false)]
#[tokio::test]
async fn external_address_index_keeps_rewritten_rows_visible(#[case] compact: bool) {
    LazyLock::force(&REGISTRATION);
    let directory = tempdir().unwrap();
    let batch = record_batch!(
        ("value", Int64, [1, 2, 3, 4]),
        ("other", Int64, [10, 20, 30, 40])
    )
    .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        directory.path().to_str().unwrap(),
        Some(WriteParams {
            max_rows_per_file: 2,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["value"],
            IndexType::Scalar,
            Some("example_index".to_string()),
            &ScalarIndexParams::new("example".to_string()),
            false,
        )
        .await
        .unwrap();
    let mut before = dataset.scan();
    before.filter("value = 3").unwrap();
    assert!(
        before
            .explain_plan(false)
            .await
            .unwrap()
            .contains("ScalarIndex")
    );
    assert_eq!(before.try_into_batch().await.unwrap().num_rows(), 1);

    if compact {
        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 4,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(dataset.fragments().len(), 1);
    } else {
        let result = UpdateBuilder::new(Arc::new(dataset))
            .update_where("value = 3")
            .unwrap()
            .set("other", "99")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        assert_eq!(result.rows_updated, 1);
        dataset = result.new_dataset.as_ref().clone();
    }

    let reopened = Dataset::open(dataset.uri()).await.unwrap();
    let indices = reopened.load_indices().await.unwrap();
    let coverage = indices[0].fragment_bitmap.as_ref().unwrap();
    assert!(coverage.iter().all(|fragment| fragment < 2));
    if compact {
        assert!(coverage.is_empty());
    } else {
        assert_eq!(coverage.iter().collect::<Vec<_>>(), [0, 1]);
    }
    let mut full_scan = reopened.scan();
    full_scan
        .filter("value = 3")
        .unwrap()
        .use_scalar_index(false);
    let expected = full_scan.try_into_batch().await.unwrap();
    assert_eq!(expected.num_rows(), 1);
    let mut indexed_scan = reopened.scan();
    indexed_scan.filter("value = 3").unwrap();
    let actual = indexed_scan.try_into_batch().await.unwrap();
    assert_eq!(actual, expected, "rewritten rows must remain visible");
}

/// The example plugin predates `ScalarIndexPlugin::can_remap`, so the metadata
/// capability defaults to `true` and compaction keeps the existing
/// load-and-check path. The loaded index still reports
/// `ScalarIndex::can_remap == false`; that must keep it on the safe fallback
/// path instead of attempting a remap it does not support.
#[tokio::test]
async fn legacy_external_plugin_can_remap_false_stays_on_fallback() {
    LazyLock::force(&REGISTRATION);
    let directory = tempdir().unwrap();
    let batch = record_batch!(
        ("value", Int64, [1, 2, 3, 4]),
        ("other", Int64, [10, 20, 30, 40])
    )
    .unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        directory.path().to_str().unwrap(),
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["value"],
            IndexType::Scalar,
            Some("example_index".to_string()),
            &ScalarIndexParams::new("example".to_string()),
            false,
        )
        .await
        .unwrap();

    let before = dataset.load_indices().await.unwrap();
    let opened = dataset
        .open_scalar_index("value", &before[0].uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    #[allow(deprecated)]
    let can_remap = opened.can_remap();
    assert!(!can_remap);

    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 4,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(dataset.fragments().len(), 1);
    let after = dataset.load_indices().await.unwrap();
    assert_eq!(after.len(), before.len());
    // `created_at` is re-encoded at a different subsecond precision on
    // Windows, so compare the stable fields that identify an untouched index.
    assert_eq!(after[0].uuid, before[0].uuid);
    assert_eq!(after[0].fragment_bitmap, before[0].fragment_bitmap);
    assert_eq!(after[0].index_details, before[0].index_details);
    assert_eq!(after[0].index_version, before[0].index_version);

    let mut full_scan = dataset.scan();
    full_scan
        .filter("value = 3")
        .unwrap()
        .use_scalar_index(false);
    let expected = full_scan.try_into_batch().await.unwrap();
    assert_eq!(expected.num_rows(), 1);
    let mut indexed_scan = dataset.scan();
    indexed_scan.filter("value = 3").unwrap();
    let actual = indexed_scan.try_into_batch().await.unwrap();
    assert_eq!(actual, expected);
}

#[tokio::test]
async fn register_create_open_and_cache_external_index() {
    LazyLock::force(&REGISTRATION);
    let directory = tempdir().unwrap();
    let uri = directory.path().to_str().unwrap();
    let batch = record_batch!(("value", Int64, [1, 2, 3, 4])).unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.fragments().len(), 2);
    dataset
        .create_index(
            &["value"],
            IndexType::Scalar,
            Some("example_index".to_string()),
            &ScalarIndexParams::new("example".to_string()),
            true,
        )
        .await
        .unwrap();

    let indices = dataset.load_indices().await.unwrap();
    let metadata = &indices[0];
    assert_eq!(
        metadata.index_details.as_ref().unwrap().type_url,
        ExampleIndexDetails::type_url()
    );
    assert_eq!(metadata.fragment_bitmap.as_ref().unwrap().len(), 2);
    let first = dataset
        .open_scalar_index("value", &metadata.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let second = dataset
        .open_scalar_index("value", &metadata.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    assert!(Arc::ptr_eq(&first, &second));

    let err =
        register_scalar_index_plugin::<ExampleIndexDetails, ExampleIndexPlugin>().unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }));
    assert!(err.to_string().contains("before the first plugin registry"));

    let mut future_metadata = metadata.clone();
    future_metadata.index_version += 1;
    let transaction = Transaction::new(
        dataset.version().version,
        Operation::CreateIndex {
            new_indices: vec![future_metadata],
            removed_indices: vec![metadata.clone()],
        },
        None,
    );
    let committed = CommitBuilder::new(Arc::new(dataset))
        .execute(transaction)
        .await
        .unwrap();
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version().version, committed.version().version);
    assert!(reopened.load_indices().await.unwrap().is_empty());
}

#[rstest]
#[case::empty(0)]
#[case::populated(4)]
#[tokio::test]
async fn register_only_external_index_can_be_reopened(#[case] rows: usize) {
    LazyLock::force(&REGISTRATION);
    let directory = tempdir().unwrap();
    let batch = record_batch!(("value", Int64, [1, 2, 3, 4]))
        .unwrap()
        .slice(0, rows);
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        directory.path().to_str().unwrap(),
        None,
    )
    .await
    .unwrap();
    dataset
        .create_index_builder(
            &["value"],
            IndexType::Scalar,
            &ScalarIndexParams::new("example".to_string()),
        )
        .name("example_index".to_string())
        .train(false)
        .await
        .unwrap();

    let reopened = Dataset::open(dataset.uri()).await.unwrap();
    let indices = reopened.load_indices().await.unwrap();
    assert_eq!(indices.len(), 1);
    let metadata = &indices[0];
    assert_eq!(
        metadata.index_details.as_ref().unwrap().type_url,
        ExampleIndexDetails::type_url()
    );
    assert!(metadata.fragment_bitmap.as_ref().unwrap().is_empty());
    reopened
        .open_scalar_index("value", &metadata.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
}

#[tokio::test]
async fn append_collects_seeds_from_external_plugin() {
    LazyLock::force(&REGISTRATION);
    let batch = record_batch!(("value", Int64, [Some(3), None, Some(9)])).unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.slice(0, 0))], schema.clone()),
        "memory://",
        None,
    )
    .await
    .unwrap();
    dataset
        .create_index_builder(
            &["value"],
            IndexType::Scalar,
            &ScalarIndexParams::new("example".to_string()),
        )
        .name("example_index".to_string())
        .train(false)
        .await
        .unwrap();
    dataset
        .append(RecordBatchIterator::new([Ok(batch)], schema), None)
        .await
        .unwrap();

    assert_eq!(dataset.fragments().len(), 1);
    let fragment = &dataset.fragments()[0];
    let file = &fragment.files[0];
    let path = dataset.data_dir().join(file.path.as_str());
    let storage = dataset.storage(file.base_id).await.unwrap();
    let scheduler = ScanScheduler::new(storage.clone(), SchedulerConfig::max_bandwidth(&storage));
    let file_scheduler = scheduler
        .open_file(&path, &CachedFileSize::unknown())
        .await
        .unwrap();
    let reader = FileReader::try_open(
        file_scheduler,
        None,
        Default::default(),
        dataset.session().file_metadata_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    let location = &reader.metadata().file_schema.metadata[&format!("{SEED_META_KEY_PREFIX}value")];
    let (buffer_index, rows_per_zone) = location.split_once(':').unwrap();
    assert_eq!(rows_per_zone.parse::<u64>().unwrap(), ROWS_PER_ZONE);
    let bytes = reader
        .read_global_buffer(buffer_index.parse().unwrap())
        .await
        .unwrap();
    assert!(!bytes.is_empty());
    let indices = dataset.load_indices().await.unwrap();
    assert!(indices[0].fragment_bitmap.as_ref().unwrap().is_empty());
}

#[tokio::test]
async fn commit_external_segments_replaces_only_overlapping_coverage() {
    LazyLock::force(&REGISTRATION);
    let batch = record_batch!(("value", Int64, [1, 2, 3, 4])).unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::new("example".to_string());
    let placeholder = dataset
        .create_index_builder(&["value"], IndexType::Scalar, &params)
        .name("example_index".to_string())
        .train(false)
        .await
        .unwrap();
    let first_id = dataset.fragments()[0].id as u32;
    let second_id = dataset.fragments()[1].id as u32;

    let first = dataset
        .create_index_builder(&["value"], IndexType::Scalar, &params)
        .name("example_index".to_string())
        .fragments(vec![first_id])
        .replace(true)
        .execute_uncommitted()
        .await
        .unwrap();
    dataset
        .commit_existing_index_segments("example_index", "value", vec![first.clone()])
        .await
        .unwrap();
    let indices = dataset.load_indices().await.unwrap();
    assert_eq!(indices.len(), 1);
    assert_eq!(indices[0].uuid, first.uuid);
    assert_ne!(indices[0].uuid, placeholder.uuid);

    let second = dataset
        .create_index_builder(&["value"], IndexType::Scalar, &params)
        .name("example_index".to_string())
        .fragments(vec![second_id])
        .replace(true)
        .execute_uncommitted()
        .await
        .unwrap();
    dataset
        .commit_existing_index_segments("example_index", "value", vec![second.clone()])
        .await
        .unwrap();
    let indices = dataset.load_indices().await.unwrap();
    assert_eq!(indices.len(), 2);
    assert!(indices.iter().any(|index| index.uuid == first.uuid));
    assert!(indices.iter().any(|index| index.uuid == second.uuid));

    let replacement = dataset
        .create_index_builder(&["value"], IndexType::Scalar, &params)
        .name("example_index".to_string())
        .fragments(vec![first_id])
        .replace(true)
        .execute_uncommitted()
        .await
        .unwrap();
    dataset
        .commit_existing_index_segments("example_index", "value", vec![replacement.clone()])
        .await
        .unwrap();
    let indices = dataset.load_indices().await.unwrap();
    assert_eq!(indices.len(), 2);
    assert!(!indices.iter().any(|index| index.uuid == first.uuid));
    assert!(indices.iter().any(|index| index.uuid == second.uuid));
    let replaced = indices
        .iter()
        .find(|index| index.uuid == replacement.uuid)
        .unwrap();
    assert_eq!(replaced.fragment_bitmap, replacement.fragment_bitmap);
    assert_eq!(replaced.dataset_version, replacement.dataset_version);
    assert_eq!(
        replaced.index_details.as_ref().unwrap().type_url,
        ExampleIndexDetails::type_url()
    );
    dataset
        .open_scalar_index("value", &replaced.uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
}

#[derive(Clone, PartialEq, prost::Message)]
struct TagsIndexDetails {}

impl Name for TagsIndexDetails {
    const NAME: &'static str = "TagsIndexDetails";
    const PACKAGE: &'static str = "example.index";
}

#[derive(Debug, Default)]
struct TagsPlugin;

#[async_trait]
impl BasicTrainer for TagsPlugin {
    fn new_training_request(
        &self,
        params: &str,
        field: &Field,
    ) -> Result<Box<dyn TrainingRequest>> {
        LabelListIndexPlugin.new_training_request(params, field)
    }

    async fn train_index(
        &self,
        data: SendableRecordBatchStream,
        store: &dyn IndexStore,
        request: Box<dyn TrainingRequest>,
        fragments: Option<Vec<u32>>,
        progress: Arc<dyn IndexBuildProgress>,
    ) -> Result<CreatedIndex> {
        let mut created = LabelListIndexPlugin
            .train_index(data, store, request, fragments, progress)
            .await?;
        created.index_details = prost_types::Any::from_msg(&TagsIndexDetails {})?;
        Ok(created)
    }
}

#[async_trait]
impl ScalarIndexPlugin for TagsPlugin {
    fn name(&self) -> &str {
        "Tags"
    }
    fn basic_trainer(&self) -> Option<&dyn BasicTrainer> {
        Some(self)
    }
    fn provides_exact_answer(&self) -> bool {
        false
    }
    fn version(&self) -> u32 {
        LabelListIndexPlugin.version()
    }
    fn current_minor_version(&self, _: u32, _: &prost_types::Any) -> Option<u32> {
        Some(0)
    }
    fn row_address_version(&self) -> Option<u32> {
        LabelListIndexPlugin.row_address_version()
    }
    fn row_merger(&self) -> Option<&dyn ScalarIndexMerger> {
        Some(self)
    }
    fn new_query_parser(
        &self,
        name: String,
        details: &prost_types::Any,
    ) -> Option<Box<dyn ScalarQueryParser>> {
        LabelListIndexPlugin.new_query_parser(name, details)
    }
    async fn load_index(
        &self,
        store: Arc<dyn IndexStore>,
        details: &prost_types::Any,
        version: u32,
        remapper: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Arc<dyn ScalarIndex>> {
        LabelListIndexPlugin
            .load_index(store, details, version, remapper, cache)
            .await
    }
}

#[async_trait]
impl ScalarIndexMerger for TagsPlugin {
    async fn merge_segments(
        &self,
        sources: &[Arc<dyn ScalarIndex>],
        data: Option<SendableRecordBatchStream>,
        store: &dyn IndexStore,
        filters: &[Option<OldIndexDataFilter>],
        progress: &dyn IndexBuildProgress,
    ) -> Result<CreatedIndex> {
        assert_eq!(sources.len(), 2);
        assert_eq!(filters.len(), sources.len());
        let indices = sources
            .iter()
            .map(|s| s.as_any().downcast_ref::<LabelListIndex>().unwrap())
            .collect::<Vec<_>>();
        let mut created =
            LabelListIndex::merge_segments(&indices, data, store, filters, progress).await?;
        created.index_details = prost_types::Any::from_msg(&TagsIndexDetails {})?;
        Ok(created)
    }
}

#[rstest]
#[case::postings_only(false)]
#[case::with_new_rows(true)]
#[tokio::test]
async fn merge_external_segments(#[case] append: bool) {
    LazyLock::force(&REGISTRATION);
    let tags = ListArray::from_iter_primitive::<Int32Type, _, _>([
        Some(vec![Some(1)]),
        None,
        Some(vec![Some(2), None]),
        Some(vec![]),
        Some(vec![Some(1)]),
    ]);
    let batch =
        RecordBatch::try_from_iter([("tags", Arc::new(tags) as arrow_array::ArrayRef)]).unwrap();
    let mut ds = Dataset::write(
        RecordBatchIterator::new([Ok(batch.slice(0, 4))], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 2,
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let params = ScalarIndexParams::new("tags".into());
    let mut segments = Vec::new();
    for id in [0, 1] {
        let segment = ds
            .create_index_builder(&["tags"], IndexType::Scalar, &params)
            .name("tags_idx".into())
            .fragments(vec![id])
            .execute_uncommitted()
            .await
            .unwrap();
        segments.push(segment);
    }
    if !append {
        // The staged path must not reinterpret a legacy segment's stable IDs
        // as addresses, even if it belongs to a mergeable plugin.
        let mut legacy = segments.clone();
        legacy[0].index_version =
            lance_index::scalar::label_list::LABEL_LIST_ROW_ID_DOMAIN_VERSION as i32;
        let err = ds.merge_existing_index_segments(legacy).await.unwrap_err();
        assert!(
            err.to_string().contains("same supported index type"),
            "{err}"
        );
        let merged = ds
            .merge_existing_index_segments(segments.clone())
            .await
            .unwrap();
        assert_eq!(
            merged.index_details.unwrap().type_url,
            TagsIndexDetails::type_url()
        );
    }
    ds.commit_existing_index_segments("tags_idx", "tags", segments)
        .await
        .unwrap();
    if append {
        ds.append(
            RecordBatchIterator::new([Ok(batch.slice(4, 1))], batch.schema()),
            None,
        )
        .await
        .unwrap();
    }
    ds.optimize_indices(&OptimizeOptions::merge(usize::MAX).max_rows_per_task(Some(2)))
        .await
        .unwrap();
    let indices = ds.load_indices().await.unwrap();
    assert_eq!(indices.len(), 1);
    assert_eq!(
        indices[0].index_details.as_ref().unwrap().type_url,
        TagsIndexDetails::type_url()
    );
    assert_eq!(
        indices[0].fragment_bitmap.as_ref().unwrap().len(),
        ds.fragments().len() as u64
    );
    for predicate in [
        "array_has(tags, 1)",
        "array_has(tags, 2)",
        "NOT array_has(tags, 1)",
    ] {
        let mut indexed = ds.scan();
        indexed.filter(predicate).unwrap();
        assert!(
            indexed
                .explain_plan(false)
                .await
                .unwrap()
                .contains("ScalarIndex")
        );
        let mut scan = ds.scan();
        scan.filter(predicate).unwrap().use_scalar_index(false);
        assert_eq!(
            indexed.try_into_batch().await.unwrap(),
            scan.try_into_batch().await.unwrap()
        );
    }
}
