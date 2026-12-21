// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! A downstream index type moves from minor version 0 to 1, and an upgrade
//! rewrites its segments in the new layout. Its own binary, since the plugin's
//! versions are process-global.

use std::{
    any::Any,
    sync::{
        Arc, LazyLock,
        atomic::{AtomicU32, Ordering},
    },
};

use arrow_array::{RecordBatchIterator, record_batch};
use arrow_schema::{Field, Schema};
use async_trait::async_trait;
use datafusion::execution::SendableRecordBatchStream;
use lance::{
    Dataset,
    dataset::WriteParams,
    index::{DatasetIndexExt, register_scalar_index_plugin},
};
use lance_core::{
    Result,
    cache::LanceCache,
    deepsize::{Context, DeepSizeOf},
    utils::row_addr_remap::RowAddrRemap,
};
use lance_index::{
    Index, IndexType,
    metrics::MetricsCollector,
    optimize::OptimizeOptions,
    progress::IndexBuildProgress,
    scalar::{
        AnyQuery, CreatedIndex, IndexStore, OldIndexDataFilter, RowIdRemapper, ScalarIndex,
        ScalarIndexParams, SearchResult, UpdateCriteria,
        expression::{SargableQueryParser, ScalarQueryParser},
        registry::{BasicTrainer, ScalarIndexPlugin, TrainingRequest, VALUE_COLUMN_NAME},
        zonemap::ZoneMapIndexPlugin,
    },
};
use lance_table::format::IndexMetadata;
use prost::Name;
use roaring::RoaringBitmap;
use tempfile::tempdir;

#[derive(Clone, PartialEq, prost::Message)]
struct LayoutIndexDetails {}

impl Name for LayoutIndexDetails {
    const NAME: &'static str = "LayoutIndexDetails";
    const PACKAGE: &'static str = "example.index";
}

/// The minor version the plugin writes; minor 1 adds `MARKER` to each segment.
static MINOR: AtomicU32 = AtomicU32::new(0);
const MARKER: &str = "minor_1.lance";
/// How far the plugin's index version is past ZoneMap's.
static RAISE: AtomicU32 = AtomicU32::new(0);
/// Held by each test: the plugin's versions are process-global.
static PLUGIN_STATE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

static REGISTRATION: LazyLock<()> = LazyLock::new(|| {
    register_scalar_index_plugin::<LayoutIndexDetails, LayoutPlugin>().unwrap();
});

#[derive(Debug, Default)]
struct LayoutPlugin;

#[async_trait]
impl BasicTrainer for LayoutPlugin {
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
        if MINOR.load(Ordering::SeqCst) == 1 {
            let schema = Arc::new(Schema::new(vec![Field::new(
                VALUE_COLUMN_NAME,
                arrow_schema::DataType::Int32,
                true,
            )]));
            let mut writer = index_store.new_index_file(MARKER, schema).await?;
            let file = writer.finish().await?;
            created.files.push(file);
        }
        created.index_details = prost_types::Any::from_msg(&LayoutIndexDetails {})?;
        created.index_version = self.version();
        Ok(created)
    }
}

#[async_trait]
impl ScalarIndexPlugin for LayoutPlugin {
    fn basic_trainer(&self) -> Option<&dyn BasicTrainer> {
        Some(self)
    }

    fn name(&self) -> &str {
        "Layout"
    }

    fn provides_exact_answer(&self) -> bool {
        false
    }

    fn current_minor_version(
        &self,
        index_version: u32,
        _index_details: &prost_types::Any,
    ) -> Option<u32> {
        (index_version == self.version()).then(|| MINOR.load(Ordering::SeqCst))
    }

    fn version(&self) -> u32 {
        ZoneMapIndexPlugin.version() + RAISE.load(Ordering::SeqCst)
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
        let inner = ZoneMapIndexPlugin
            .load_index(
                index_store,
                index_details,
                index_version.min(ZoneMapIndexPlugin.version()),
                frag_reuse_index,
                cache,
            )
            .await?;
        Ok(Arc::new(LayoutIndex(inner)))
    }
}

/// ZoneMap's index under this plugin's name, so a rebuild retrains through
/// the plugin.
#[derive(Debug)]
struct LayoutIndex(Arc<dyn ScalarIndex>);

impl DeepSizeOf for LayoutIndex {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        self.0.deep_size_of_children(context)
    }
}

#[async_trait]
impl Index for LayoutIndex {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_index(self: Arc<Self>) -> Arc<dyn Index> {
        self
    }
    fn statistics(&self) -> Result<serde_json::Value> {
        self.0.statistics()
    }
    async fn prewarm(&self) -> Result<()> {
        self.0.prewarm().await
    }
    fn index_type(&self) -> IndexType {
        self.0.index_type()
    }
    async fn calculate_included_frags(&self) -> Result<RoaringBitmap> {
        self.0.calculate_included_frags().await
    }
}

#[async_trait]
impl ScalarIndex for LayoutIndex {
    async fn search(
        &self,
        query: &dyn AnyQuery,
        metrics: &dyn MetricsCollector,
    ) -> Result<SearchResult> {
        self.0.search(query, metrics).await
    }
    fn results_are_row_addresses(&self) -> bool {
        self.0.results_are_row_addresses()
    }
    async fn remap(
        &self,
        mapping: &RowAddrRemap,
        dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        self.0.remap(mapping, dest_store).await
    }
    async fn update(
        &self,
        new_data: SendableRecordBatchStream,
        dest_store: &dyn IndexStore,
        old_data_filter: Option<OldIndexDataFilter>,
    ) -> Result<CreatedIndex> {
        self.0.update(new_data, dest_store, old_data_filter).await
    }
    fn update_criteria(&self) -> UpdateCriteria {
        self.0.update_criteria()
    }
    fn derive_index_params(&self) -> Result<ScalarIndexParams> {
        Ok(ScalarIndexParams::new("layout".to_string()))
    }
}

fn has_marker(segment: &IndexMetadata) -> bool {
    segment
        .files
        .as_ref()
        .unwrap()
        .iter()
        .any(|file| file.path == MARKER)
}

async fn behind(dataset: &Dataset) -> u64 {
    let stats: serde_json::Value =
        serde_json::from_str(&dataset.index_statistics("layout").await.unwrap()).unwrap();
    stats["num_segments_behind"].as_u64().unwrap()
}

async fn assert_query(dataset: &Dataset) {
    let mut scan = dataset.scan();
    scan.filter("value = 3").unwrap();
    assert!(
        scan.explain_plan(false)
            .await
            .unwrap()
            .contains("ScalarIndex")
    );
    assert_eq!(scan.try_into_batch().await.unwrap().num_rows(), 1);
}

#[tokio::test]
async fn behind_segments_are_rewritten_in_the_new_layout() {
    let _state = PLUGIN_STATE.lock().await;
    LazyLock::force(&REGISTRATION);
    MINOR.store(0, Ordering::SeqCst);
    RAISE.store(0, Ordering::SeqCst);
    let directory = tempdir().unwrap();
    let batch = record_batch!(("value", Int64, [1, 2, 3, 4])).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        directory.path().to_str().unwrap(),
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset.start_tracking_index_minor_versions().await.unwrap();
    let params = ScalarIndexParams::new("layout".to_string());
    let mut segments = Vec::new();
    for fragment in [0, 1] {
        segments.push(
            dataset
                .create_index_builder(&["value"], IndexType::Scalar, &params)
                .name("layout".to_string())
                .fragments(vec![fragment])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments("layout", "value", segments)
        .await
        .unwrap();
    let old = dataset.load_indices_by_name("layout").await.unwrap();
    assert_eq!(old.len(), 2);
    assert!(old.iter().all(|s| s.minor_version == 0 && !has_marker(s)));
    assert_eq!(behind(&dataset).await, 0);

    // A new release of the type writes minor version 1.
    MINOR.store(1, Ordering::SeqCst);
    assert_eq!(behind(&dataset).await, 2);
    assert_query(&dataset).await;

    // One fragment of rows fits the budget, so one segment is upgraded.
    dataset
        .optimize_indices(&OptimizeOptions::upgrade(2))
        .await
        .unwrap();
    let mixed = dataset.load_indices_by_name("layout").await.unwrap();
    assert_eq!(mixed.len(), 2);
    let (upgraded, kept): (Vec<_>, Vec<_>) = mixed.iter().partition(|s| s.minor_version == 1);
    assert_eq!(upgraded.len(), 1);
    assert!(has_marker(upgraded[0]));
    assert_eq!(kept.len(), 1);
    assert!(!has_marker(kept[0]) && old.iter().any(|s| s.uuid == kept[0].uuid));
    assert!(
        mixed
            .iter()
            .all(|s| s.index_version == old[0].index_version)
    );
    assert_eq!(behind(&dataset).await, 1);
    assert_query(&dataset).await;

    dataset
        .optimize_indices(&OptimizeOptions::upgrade(2))
        .await
        .unwrap();
    let new = dataset.load_indices_by_name("layout").await.unwrap();
    assert!(new.iter().all(|s| s.minor_version == 1 && has_marker(s)));
    assert_eq!(behind(&dataset).await, 0);
    assert_query(&dataset).await;
}

#[tokio::test]
async fn segments_at_an_index_version_the_writer_left_are_not_upgraded() {
    let _state = PLUGIN_STATE.lock().await;
    LazyLock::force(&REGISTRATION);
    MINOR.store(0, Ordering::SeqCst);
    RAISE.store(0, Ordering::SeqCst);
    let directory = tempdir().unwrap();
    let batch = record_batch!(("old", Int64, [1, 2, 3, 4]), ("new", Int64, [1, 2, 3, 4])).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        directory.path().to_str().unwrap(),
        None,
    )
    .await
    .unwrap();
    dataset.start_tracking_index_minor_versions().await.unwrap();
    let params = ScalarIndexParams::new("layout".to_string());
    dataset
        .create_index_builder(&["old"], IndexType::Scalar, &params)
        .name("old".to_string())
        .await
        .unwrap();
    // A release raises the index version, and a later one its minor version.
    RAISE.store(1, Ordering::SeqCst);
    dataset
        .create_index_builder(&["new"], IndexType::Scalar, &params)
        .name("new".to_string())
        .await
        .unwrap();
    MINOR.store(1, Ordering::SeqCst);
    let old = dataset.load_indices_by_name("old").await.unwrap();

    dataset
        .optimize_indices(&OptimizeOptions::upgrade(100))
        .await
        .unwrap();
    assert_eq!(dataset.load_indices_by_name("old").await.unwrap(), old);
    let new = dataset.load_indices_by_name("new").await.unwrap();
    assert_eq!(new.len(), 1);
    assert!(new[0].minor_version == 1 && has_marker(&new[0]));
    assert_eq!(
        new[0].index_version as u32,
        ZoneMapIndexPlugin.version() + 1
    );
}
