// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    collections::BTreeSet,
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use arrow_array::{
    Array, ListArray, StringArray, StructArray, UInt32Array, UInt64Array,
    types::{Int32Type, UInt8Type},
};
use arrow_buffer::OffsetBuffer;
use arrow_schema::Field;
use futures::{StreamExt, TryStreamExt, stream};
use lance::IndexBuildProcessStats;
use lance::dataset::optimize::{CompactionOptions, compact_files, remapping::remap_column_index};
use lance::index::vector::{
    PartitionArtifactBuilder, builder::IvfIndexBuilder, ivf::write_ivf_pq_file_from_existing_index,
};
use lance_core::{ROW_ID, utils::address::RowAddress};
use lance_encoding::decoder::DecoderPlugins;
use lance_file::reader::{FileReader, FileReaderOptions};
use lance_index::{
    INDEX_AUXILIARY_FILE_NAME,
    progress::noop_progress,
    registry::IndexPluginRegistry,
    scalar::{
        BatchRowIdRemapper, inverted::INVERTED_ROW_ADDR_DOMAIN_VERSION, json::JsonIndexParameters,
    },
    vector::{
        PART_ID_COLUMN, PQ_CODE_COLUMN,
        flat::index::{FlatIndex, FlatQuantizer},
        ivf::storage::IvfModel,
        pq::{PQBuildParams, ProductQuantizer},
        quantizer::Quantization,
        v3::shuffler::TwoFileShuffler,
    },
};
use lance_io::{
    scheduler::{ScanScheduler, SchedulerConfig},
    spill::SpillStore,
    stream::RecordBatchStreamAdapter as LanceRecordBatchStreamAdapter,
};
use serde_json::json;
use uuid::Uuid;

use super::*;

const CHILD: &str = "LANCE_TEST_DIRECT_MAINTENANCE";
const SOURCE: &str = "LANCE_TEST_DIRECT_MAINTENANCE_SOURCE";
const POLICY: &str = "LANCE_TEST_DIRECT_MAINTENANCE_POLICY";
const INDEX: &str = "remap_source";

fn remap_case(family: &str) -> (&str, ScalarIndexParams, &str) {
    let builtin = ScalarIndexParams::for_builtin;
    match family {
        "btree" => ("value", builtin(BuiltinIndexType::BTree), "B-tree remap"),
        "bitmap" => ("value", builtin(BuiltinIndexType::Bitmap), "Bitmap remap"),
        "label_list" => (
            "labels",
            builtin(BuiltinIndexType::LabelList),
            "LabelList remap",
        ),
        "ngram" => ("text", builtin(BuiltinIndexType::NGram), "n-gram remap"),
        "fm" => ("text", builtin(BuiltinIndexType::Fm), "FMIndex remap"),
        "minhash" => (
            "text",
            builtin(BuiltinIndexType::MinHashLsh),
            "MinHash LSH remap",
        ),
        "json" => (
            "json",
            JsonIndexParameters::new("value", builtin(BuiltinIndexType::Bitmap)).into(),
            "JSON remap",
        ),
        "list_element" => (
            "elements",
            ScalarIndexParams::new("listelement".to_owned())
                .with_params(&json!({"keys": ["label"]})),
            "ListElement remap",
        ),
        #[cfg(feature = "geo")]
        "rtree" => ("point", builtin(BuiltinIndexType::RTree), "R-tree remap"),
        "inverted" => ("text", builtin(BuiltinIndexType::Inverted), "FTS remap"),
        _ => panic!("unknown remap family {family}"),
    }
}

fn remap_fixture() -> RecordBatch {
    let primitive = record_batch!(
        ("value", Int32, [1, 2, 3, 4]),
        (
            "text",
            Utf8,
            [
                "red blue green gold",
                "blue red gold silver",
                "green red blue copper",
                "gold blue red black"
            ]
        ),
        (
            "json",
            Utf8,
            [
                r#"{"value":1}"#,
                r#"{"value":2}"#,
                r#"{"value":3}"#,
                r#"{"value":4}"#
            ]
        )
    )
    .unwrap();
    let labels = ListArray::from_iter_primitive::<Int32Type, _, _>(
        [1, 2, 3, 4].map(|value| Some([Some(value)])),
    );
    let values = StructArray::from(vec![(
        Arc::new(Field::new("label", DataType::Utf8, false)),
        Arc::new(StringArray::from(vec!["a", "b", "c", "d"])) as arrow_array::ArrayRef,
    )]);
    let elements = ListArray::new(
        Arc::new(Field::new("item", values.data_type().clone(), true)),
        OffsetBuffer::from_lengths([1; 4]),
        Arc::new(values),
        None,
    );
    let mut fields = primitive.schema().fields().to_vec();
    let mut columns = primitive.columns().to_vec();
    fields[2] = Arc::new(
        fields[2].as_ref().clone().with_metadata(
            [(
                lance_arrow::ARROW_EXT_NAME_KEY.to_owned(),
                lance_arrow::json::ARROW_JSON_EXT_NAME.to_owned(),
            )]
            .into_iter()
            .collect(),
        ),
    );
    for (name, array) in [
        ("labels", Arc::new(labels) as arrow_array::ArrayRef),
        ("elements", Arc::new(elements) as arrow_array::ArrayRef),
    ] {
        fields.push(Arc::new(Field::new(name, array.data_type().clone(), true)));
        columns.push(array);
    }
    #[cfg(feature = "geo")]
    {
        use geoarrow_array::{GeoArrowArray, builder::PointBuilder};
        use geoarrow_schema::{Dimension, PointType};

        let mut builder = PointBuilder::new(PointType::new(Dimension::XY, Default::default()));
        for coordinate in [1.0, 2.0, 3.0, 4.0] {
            builder.push_point(Some(&geo_types::Point::new(coordinate, coordinate)));
        }
        let points = builder.finish();
        fields.push(Arc::new(points.data_type().to_field("point", true)));
        columns.push(points.to_array_ref());
    }
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
}

async fn write_remap_fixture(uri: &str, family: &str) {
    let batch = remap_fixture();
    let batches = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
    let mut dataset = Dataset::write(
        batches,
        uri,
        Some(WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    let (column, params, _) = remap_case(family);
    dataset
        .create_index(
            &[column],
            IndexType::Scalar,
            Some(INDEX.to_owned()),
            &params,
            false,
        )
        .await
        .unwrap();
}

fn child_cases(case: &str, uri: &str) {
    for bounded in ["1", "0"] {
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "maintenance::direct_maintenance_child",
                "--nocapture",
            ])
            .env(CHILD, case)
            .env(SOURCE, uri)
            .env(POLICY, bounded)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{case} bounded={bounded}\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }
}

#[rstest::rstest]
#[case::btree("btree")]
#[case::bitmap("bitmap")]
#[case::label_list("label_list")]
#[case::ngram("ngram")]
#[case::fm("fm")]
#[case::minhash("minhash")]
#[case::json("json")]
#[case::list_element("list_element")]
#[case::inverted("inverted")]
#[cfg_attr(feature = "geo", case::rtree("rtree"))]
#[tokio::test]
async fn scalar_remap_admission(#[case] family: &str) {
    let directory = TempStrDir::default();
    write_remap_fixture(directory.as_ref(), family).await;
    child_cases(family, directory.as_ref());
}

#[rstest::rstest]
#[case::zonemap("zonemap", BuiltinIndexType::ZoneMap)]
#[case::bloom_filter("bloom-filter", BuiltinIndexType::BloomFilter)]
#[tokio::test]
async fn zoned_remap_refuses_before_source_reads(
    #[case] case: &str,
    #[case] index_type: BuiltinIndexType,
) {
    let directory = TempStrDir::default();
    let uri = directory.as_ref();
    let batch = record_batch!(("value", Int32, [1, 2, 3, 4])).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        uri,
        Some(WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 2,
            max_rows_per_group: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    dataset
        .create_index(
            &["value"],
            IndexType::Scalar,
            Some(INDEX.to_owned()),
            &ScalarIndexParams::for_builtin(index_type),
            false,
        )
        .await
        .unwrap();
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 4,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 1);
    let history = dataset
        .load_index_by_name(lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(history.index_version, 0);

    child_cases(case, uri);
}

async fn check_zoned_remap_read_admission(bounded: bool) {
    if bounded {
        install_policy();
    }
    let uri = std::env::var(SOURCE).unwrap();
    let probe = DatasetBuilder::from_uri(&uri).load().await.unwrap();
    let version = probe.version_id();
    let metadata = probe.load_index_by_name(INDEX).await.unwrap().unwrap();
    drop(probe);
    let source_path = format!("_indices/{}/", metadata.uuid);
    let mut dataset = DatasetBuilder::from_uri(&uri).load().await.unwrap();
    let storage = dataset.storage(None).await.unwrap();
    storage.io_stats_incremental();

    let result = remap_column_index(&mut dataset, &["value"], Some(INDEX.to_owned())).await;
    let stats = storage.io_stats_incremental();
    let touched_source = stats
        .requests
        .iter()
        .any(|request| request.path.as_ref().contains(&source_path));
    let reopened = DatasetBuilder::from_uri(&uri).load().await.unwrap();
    let published = reopened.load_index_by_name(INDEX).await.unwrap().unwrap();
    if bounded {
        assert_unsupported(result.unwrap_err(), "index remap");
        assert!(!touched_source, "read the source index before admission");
        assert_eq!(stats.write_iops, 0);
        assert_eq!(dataset.version_id(), version);
        assert_eq!(reopened.version_id(), version);
        assert_eq!(published.uuid, metadata.uuid);
    } else {
        result.unwrap();
        assert!(touched_source, "the fixture did not exercise a source read");
        assert!(reopened.version_id() > version);
        assert_ne!(published.uuid, metadata.uuid);
    }
}

#[rstest::rstest]
#[case::lazy_merge("fts-merge")]
#[case::partition_write("fts-write")]
#[tokio::test]
async fn fts_work_admission(#[case] operation: &str) {
    let directory = TempStrDir::default();
    write_remap_fixture(directory.as_ref(), "inverted").await;
    child_cases(operation, directory.as_ref());
}

#[rstest::rstest]
#[case::artifact_uri("artifact-uri")]
#[case::artifact_store("artifact-store")]
#[case::versioned_fts("fts-train")]
#[case::ivf_eager_shuffle("ivf-eager-shuffle")]
#[case::ivf_deferred_shuffle("ivf-deferred-shuffle")]
#[case::ivf_pq_shuffled_write("ivf-pq-shuffled-write")]
#[case::pq_training("pq-training")]
fn build_entry_admission(#[case] operation: &str) {
    child_cases(operation, "");
}

fn policy() -> IndexBuildCoordinatorConfig {
    IndexBuildCoordinatorConfig {
        total_memory_limit_bytes: (1 << 20) + 4096 + 512,
        default_memory_limit_bytes: 1 << 20,
        max_queued_builds: 1,
    }
}

fn install_policy() {
    configure_index_build_coordinator(policy()).unwrap();
}

async fn hold_full_grant(
    scratch: Arc<dyn SpillStore>,
) -> (Arc<IndexBuildResources>, IndexBuildProcessStats) {
    install_policy();
    let held = IndexBuildResources::acquire(IndexBuildOptions::default(), scratch)
        .await
        .unwrap();
    let before = lance::index_build_process_stats().unwrap();
    assert_eq!(before.admission.active_builds, 1);
    assert_eq!(before.admission.queued_builds, 0);
    assert_eq!(
        before.admission.granted_memory_bytes + before.admission.coordinator_overhead_bytes,
        policy().total_memory_limit_bytes
    );
    (held, before)
}

#[derive(Debug)]
struct RemapProbe {
    refuse_translation: bool,
    deleted: Option<u64>,
    seen: Mutex<BTreeSet<u64>>,
}

#[async_trait::async_trait]
impl BatchRowIdRemapper for RemapProbe {
    async fn remap_row_ids(&self, ids: &[u64]) -> lance::Result<Vec<Option<u64>>> {
        assert!(
            !self.refuse_translation,
            "translated source row addresses before admission"
        );
        self.seen.lock().unwrap().extend(ids);
        Ok(ids
            .iter()
            .map(|&id| (self.deleted != Some(id)).then_some(id))
            .collect())
    }
}

// Use the original index reader and intercept opens through the source store.
#[derive(Debug, Clone)]
struct RemapSource {
    source: Arc<dyn IndexStore>,
    armed: Arc<AtomicBool>,
}

impl DeepSizeOf for RemapSource {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        self.source.deep_size_of_children(context)
    }
}

#[async_trait::async_trait]
impl IndexStore for RemapSource {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn clone_arc(&self) -> Arc<dyn IndexStore> {
        Arc::new(self.clone())
    }
    fn io_parallelism(&self) -> usize {
        self.source.io_parallelism()
    }
    fn with_io_priority(&self, priority: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            source: self.source.with_io_priority(priority),
            armed: self.armed.clone(),
        })
    }
    fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
        Arc::new(Self {
            source: self.source.with_io_buffer_size(bytes),
            armed: self.armed.clone(),
        })
    }
    async fn new_index_file(
        &self,
        name: &str,
        schema: Arc<Schema>,
    ) -> lance::Result<Box<dyn IndexWriter>> {
        UntouchedIndexStore.new_index_file(name, schema).await
    }
    async fn open_index_file(&self, name: &str) -> lance::Result<Arc<dyn IndexReader>> {
        assert!(
            !self.armed.load(Ordering::Acquire),
            "opened source {name} before admission"
        );
        self.source.open_index_file(name).await
    }
    async fn copy_index_file(&self, name: &str, dest: &dyn IndexStore) -> lance::Result<IndexFile> {
        UntouchedIndexStore.copy_index_file(name, dest).await
    }
    async fn rename_index_file(&self, name: &str, to: &str) -> lance::Result<IndexFile> {
        UntouchedIndexStore.rename_index_file(name, to).await
    }
    async fn delete_index_file(&self, name: &str) -> lance::Result<()> {
        UntouchedIndexStore.delete_index_file(name).await
    }
    async fn list_files_with_sizes(&self) -> lance::Result<Vec<IndexFile>> {
        assert!(
            !self.armed.load(Ordering::Acquire),
            "listed source files before admission"
        );
        self.source.list_files_with_sizes().await
    }
}

#[tokio::test]
async fn direct_maintenance_child() {
    let Ok(case) = std::env::var(CHILD) else {
        return;
    };
    let bounded = std::env::var(POLICY).unwrap() == "1";
    match case.as_str() {
        "zonemap" | "bloom-filter" => {
            check_zoned_remap_read_admission(bounded).await;
            return;
        }
        "artifact-uri" | "artifact-store" => {
            check_partition_artifact(case == "artifact-uri", bounded).await;
            return;
        }
        "fts-train" => {
            check_versioned_fts_training(bounded).await;
            return;
        }
        "ivf-eager-shuffle" | "ivf-deferred-shuffle" => {
            check_ivf_shuffle(case == "ivf-eager-shuffle", bounded).await;
            return;
        }
        "ivf-pq-shuffled-write" => {
            check_ivf_pq_shuffled_write(bounded).await;
            return;
        }
        "pq-training" => {
            check_pq_training(bounded).await;
            return;
        }
        _ => {}
    }
    let uri = std::env::var(SOURCE).unwrap();
    let dataset = DatasetBuilder::from_uri(&uri).load().await.unwrap();
    let indices = dataset.load_indices().await.unwrap();
    let metadata = indices.iter().find(|index| index.name == INDEX).unwrap();
    let version = u32::try_from(metadata.index_version).unwrap();
    let original = Arc::new(local_index_store(
        &Path::new(&uri)
            .join("_indices")
            .join(metadata.uuid.to_string()),
    ));
    let cache = LanceCache::no_cache();
    if case.starts_with("fts-") {
        let index = InvertedIndex::load(original, None, &cache)
            .in_domain_of_version(version)
            .await
            .unwrap();
        check_fts_work(&case, index, bounded).await;
        return;
    }

    #[cfg(feature = "geo")]
    let registry = IndexPluginRegistry::with_default_plugins_and(|registry| {
        registry
            .add_plugin::<lance_index::pb::RTreeIndexDetails, lance_geo::rtree::RTreeIndexPlugin>();
    });
    #[cfg(not(feature = "geo"))]
    let registry = IndexPluginRegistry::with_default_plugins();
    let details = metadata.index_details.as_deref().unwrap();
    let plugin = registry.get_plugin_by_details(details).unwrap();
    let armed = Arc::new(AtomicBool::new(false));
    let source: Arc<dyn IndexStore> = if bounded {
        Arc::new(RemapSource {
            source: original,
            armed: armed.clone(),
        })
    } else {
        original
    };
    let index = plugin
        .load_index(source, details, version, None, &cache)
        .await
        .unwrap();
    let removed = u64::from(RowAddress::new_from_parts(0, 0));
    let mapping = RowAddrRemap::direct([(removed, None)].into_iter().collect());
    let probe = Arc::new(RemapProbe {
        refuse_translation: bounded,
        deleted: Some(removed),
        seen: Mutex::default(),
    });
    let translator = RowAddrTranslator::batch(probe);
    if bounded {
        install_policy();
        armed.store(true, Ordering::Release);
        for result in [
            index.remap(&mapping, &UntouchedIndexStore).await,
            index
                .remap_streaming(&translator, &UntouchedIndexStore)
                .await,
        ] {
            let Err(error) = result else {
                panic!("{case} remap bypassed admission");
            };
            assert_unsupported(error, remap_case(&case).2);
        }
        assert_eq!(
            index_build_admission_stats().unwrap().granted_memory_bytes,
            0
        );
        return;
    }

    let directory = TempDir::default();
    for (name, streaming) in [("materialized", false), ("streamed", true)] {
        let dest = Arc::new(local_index_store(&directory.std_path().join(name)));
        let written = if streaming {
            index
                .remap_streaming(&translator, dest.as_ref())
                .await
                .unwrap()
        } else {
            index.remap(&mapping, dest.as_ref()).await.unwrap()
        };
        assert!(!written.files.is_empty());
        let reopened = plugin
            .load_index(
                dest,
                &written.index_details,
                written.index_version,
                None,
                &cache,
            )
            .await
            .unwrap();
        let recorder = Arc::new(RemapProbe {
            refuse_translation: false,
            deleted: None,
            seen: Mutex::default(),
        });
        let inspected = local_index_store(&directory.std_path().join(format!("{name}-inspected")));
        reopened
            .remap_streaming(&RowAddrTranslator::batch(recorder.clone()), &inspected)
            .await
            .unwrap();
        let expected = [(0, 1), (1, 0), (1, 1)]
            .map(|(fragment, offset)| u64::from(RowAddress::new_from_parts(fragment, offset)));
        assert_eq!(*recorder.seen.lock().unwrap(), BTreeSet::from(expected));
    }
}

async fn check_fts_work(operation: &str, index: Arc<InvertedIndex>, bounded: bool) {
    if bounded {
        install_policy();
    }
    let directory = TempDir::default();
    if operation == "fts-write" {
        let mut partition = InnerBuilder::new(0, false, Default::default());
        if bounded {
            let error = partition.write(&UntouchedIndexStore).await.unwrap_err();
            assert_unsupported(error, "FTS partition write");
        } else {
            let store = local_index_store(directory.std_path());
            let files = partition.write(&store).await.unwrap();
            let names = files
                .iter()
                .map(|file| file.path.as_str())
                .collect::<BTreeSet<_>>();
            assert_eq!(
                names,
                BTreeSet::from([
                    "part_0_docs.lance",
                    "part_0_invert.lance",
                    "part_0_tokens.lance"
                ])
            );
        }
    } else {
        let batch = record_batch!(
            (VALUE_COLUMN_NAME, Utf8, Vec::<&str>::new()),
            (ROW_ADDR, UInt64, Vec::<u64>::new())
        )
        .unwrap();
        let data = Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            stream::iter([Ok(batch)]),
        ));
        if bounded {
            let lazy =
                stream::poll_fn(|_| panic!("polled an FTS merge source before admission")).boxed();
            let result = InvertedIndex::merge_source_stream(
                lazy,
                None,
                data,
                &UntouchedIndexStore,
                noop_progress(),
            )
            .await;
            let Err(error) = result else {
                panic!("FTS merge bypassed admission");
            };
            assert_unsupported(error, "inverted segment merge");
        } else {
            let store = local_index_store(directory.std_path());
            let mut consumed = 0;
            let lazy = stream::once(async {
                consumed += 1;
                Ok((index, None))
            })
            .boxed();
            let created =
                InvertedIndex::merge_source_stream(lazy, None, data, &store, noop_progress())
                    .await
                    .unwrap();
            assert_eq!(consumed, 1);
            assert!(!created.files.is_empty());
        }
    }
    if bounded {
        assert_eq!(
            index_build_admission_stats().unwrap().granted_memory_bytes,
            0
        );
    }
}

async fn check_ivf_shuffle(eager: bool, bounded: bool) {
    let scratch = TempDir::default();
    let spill = Arc::new(
        LocalSpillStore::new()
            .unwrap()
            .with_parent_dir(scratch.std_path()),
    );
    let directory = TempStrDir::default();
    write_dataset(directory.as_ref()).await;
    let dataset = DatasetBuilder::from_uri(directory.as_ref())
        .with_session(Arc::new(Session::default().with_spill_store(spill)))
        .load()
        .await
        .unwrap();
    let batch = dataset
        .scan()
        .project(&["vector"])
        .unwrap()
        .with_row_id()
        .try_into_batch()
        .await
        .unwrap();
    let scratch_path = StorePath::from_absolute_path(scratch.std_path()).unwrap();
    let index_dir = dataset.indices_dir().join("ivf-shuffle-test");
    let mut builder = IvfIndexBuilder::<FlatIndex, FlatQuantizer>::new(
        dataset.clone(),
        "vector".into(),
        index_dir.clone(),
        DistanceType::L2,
        Box::new(TwoFileShuffler::new(scratch_path, 1)),
        None,
        None,
        (),
        None,
    )
    .unwrap();
    let vectors = batch["vector"]
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .unwrap();
    builder
        .with_ivf(IvfModel::new(vectors.slice(0, 1), None))
        .with_quantizer(FlatQuantizer::new(2, DistanceType::L2));

    if bounded {
        builder
            .shuffle_data(None::<stream::Empty<lance::Result<RecordBatch>>>)
            .await
            .unwrap();
        let (_held, before) = hold_full_grant(dataset.session().shared_spill_store()).await;
        let input = stream::poll_fn(|_| panic!("polled IVF shuffle input before admission"));
        if eager {
            let Err(error) = builder.shuffle_data(Some(input)).await else {
                panic!("eager IVF shuffle bypassed admission");
            };
            assert_unsupported(error, "IVF eager shuffle");
        } else {
            builder.shuffle_data_input(Some(LanceRecordBatchStreamAdapter::new(
                batch.schema(),
                input,
            )));
            let Err(error) = builder.build().await else {
                panic!("deferred IVF build bypassed admission");
            };
            assert_unsupported(error, "IVF builder");
        }
        assert!(scratch.std_path().read_dir().unwrap().next().is_none());
        assert_eq!(lance::index_build_process_stats().unwrap(), before);
        return;
    }

    let expected_rows = batch.num_rows();
    let schema = batch.schema();
    let input = stream::iter([Ok(batch)]);
    if eager {
        builder.shuffle_data(Some(input)).await.unwrap();
        let error = configure_index_build_coordinator(policy()).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("before the first index-build operation")
        );
    } else {
        builder.shuffle_data_input(Some(LanceRecordBatchStreamAdapter::new(schema, input)));
    }
    let summary = builder.build().await.unwrap();
    assert_eq!(summary.num_vectors_shuffled, expected_rows);
    let storage = dataset.storage(None).await.unwrap();
    let scheduler = ScanScheduler::new(storage.clone(), SchedulerConfig::max_bandwidth(&storage));
    let file = scheduler
        .open_file_for_ranges(&index_dir.join(INDEX_AUXILIARY_FILE_NAME))
        .await
        .unwrap();
    let reader = FileReader::try_open(
        file,
        None,
        Arc::<DecoderPlugins>::default(),
        &LanceCache::no_cache(),
        FileReaderOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(reader.num_rows(), expected_rows as u64);
}

fn pq_training_vectors() -> FixedSizeListArray {
    FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
        (0..16).map(|row| Some([Some(row as f32), Some(-2.0 * row as f32)])),
        2,
    )
}

async fn check_ivf_pq_shuffled_write(bounded: bool) {
    let directory = TempStrDir::default();
    let dataset = write_dataset(directory.as_ref()).await;
    let index_id = Uuid::new_v4();
    let index_dir = Path::new(directory.as_ref())
        .join("_indices")
        .join(index_id.to_string());
    let vectors = pq_training_vectors();
    let ivf = IvfModel::new(vectors.slice(0, 1), None);
    let pq = ProductQuantizer::new(2, 4, 2, vectors, DistanceType::L2);

    if bounded {
        let (_held, before) = hold_full_grant(dataset.session().shared_spill_store()).await;
        let input = stream::poll_fn(|_| panic!("polled shuffled IVF-PQ input before admission"));
        let error = write_ivf_pq_file_from_existing_index(
            &dataset,
            "vector",
            "shuffled",
            index_id,
            ivf,
            pq,
            vec![input],
        )
        .await
        .unwrap_err();
        assert_unsupported(error, "IVF PQ shuffled write");
        assert!(!index_dir.try_exists().unwrap());
        assert_eq!(lance::index_build_process_stats().unwrap(), before);
    } else {
        let codes =
            FixedSizeListArray::from_iter_primitive::<UInt8Type, _, _>([Some([Some(0)])], 1);
        let batch = RecordBatch::try_from_iter([
            (
                ROW_ID,
                Arc::new(UInt64Array::from(vec![0])) as arrow_array::ArrayRef,
            ),
            (PART_ID_COLUMN, Arc::new(UInt32Array::from(vec![0]))),
            (PQ_CODE_COLUMN, Arc::new(codes)),
        ])
        .unwrap();
        write_ivf_pq_file_from_existing_index(
            &dataset,
            "vector",
            "shuffled",
            index_id,
            ivf,
            pq,
            vec![stream::iter([Ok(batch)])],
        )
        .await
        .unwrap();
        assert!(
            index_dir
                .join(lance_index::INDEX_FILE_NAME)
                .metadata()
                .unwrap()
                .len()
                > 0
        );
    }
}

async fn check_pq_training(bounded: bool) {
    let vectors = pq_training_vectors();
    let params = PQBuildParams::new(2, 4);
    let seeded = PQBuildParams::with_codebook(2, 4, Arc::new(vectors.clone()));
    let supplied = PQBuildParams::with_codebook(2, 4, vectors.values().clone());
    if bounded {
        let (_held, before) = hold_full_grant(Arc::new(LocalSpillStore::default())).await;
        let mut quantizer = ProductQuantizer::build(&vectors, DistanceType::L2, &supplied).unwrap();
        assert_eq!(&quantizer.codebook, &vectors);
        let build = ProductQuantizer::prepare_build(Arc::new(supplied)).unwrap();
        assert_eq!(
            &build(&vectors, DistanceType::L2).unwrap().codebook,
            &vectors
        );
        assert_eq!(lance::index_build_process_stats().unwrap(), before);
        for params in [&params, &seeded] {
            assert_unsupported(
                params.build(&vectors, DistanceType::L2).unwrap_err(),
                "PQ training",
            );
            assert_eq!(lance::index_build_process_stats().unwrap(), before);
        }
        assert_unsupported(
            ProductQuantizer::build(&vectors, DistanceType::L2, &params).unwrap_err(),
            "PQ training",
        );
        let error = ProductQuantizer::prepare_build(Arc::new(params))
            .err()
            .expect("preparing PQ training must enforce admission");
        assert_unsupported(error, "PQ training");
        assert_eq!(lance::index_build_process_stats().unwrap(), before);
        assert_unsupported(quantizer.retrain(&vectors).unwrap_err(), "PQ training");
        assert_eq!(&quantizer.codebook, &vectors);
        assert_eq!(lance::index_build_process_stats().unwrap(), before);
    } else {
        let mut quantizer = params.build(&vectors, DistanceType::L2).unwrap();
        let error = configure_index_build_coordinator(policy()).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        let seeded = seeded.build(&vectors, DistanceType::L2).unwrap();
        assert_eq!(seeded.codebook.values().len(), vectors.values().len());
        quantizer.retrain(&vectors).unwrap();
        assert_eq!(quantizer.codebook.values().len(), vectors.values().len());
    }
}

async fn check_partition_artifact(from_uri: bool, bounded: bool) {
    let directory = TempStrDir::default();
    let (store, root) = if from_uri {
        (
            Arc::new(Storage::local()),
            StorePath::from_absolute_path(directory.as_ref()).unwrap(),
        )
    } else {
        (
            Arc::new(Storage::memory()),
            StorePath::from("index-artifact"),
        )
    };

    if bounded {
        install_policy();
        let builder = if from_uri {
            PartitionArtifactBuilder::try_new("unregistered-artifact-test://root", 2, 1, None).await
        } else {
            PartitionArtifactBuilder::try_new_with_store(store.clone(), root.clone(), 2, 1)
        };
        let Err(error) = builder else {
            panic!("IVF partition artifact builder bypassed admission");
        };
        assert_unsupported(error, "IVF partition artifact build");
        assert!(store.list(Some(&root)).try_next().await.unwrap().is_none());
        assert_eq!(
            index_build_admission_stats().unwrap().granted_memory_bytes,
            0
        );
        return;
    }

    let mut builder = if from_uri {
        PartitionArtifactBuilder::try_new(directory.as_ref(), 2, 1, None)
            .await
            .unwrap()
    } else {
        PartitionArtifactBuilder::try_new_with_store(store.clone(), root.clone(), 2, 1).unwrap()
    };
    let error = configure_index_build_coordinator(policy()).unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }));
    assert!(
        error
            .to_string()
            .contains("before the first index-build operation"),
        "{error}"
    );

    let codes = FixedSizeListArray::from_iter_primitive::<UInt8Type, _, _>(
        [Some([Some(4)]), Some([Some(9)])],
        1,
    );
    let batch = RecordBatch::try_from_iter([
        (
            ROW_ID,
            Arc::new(UInt64Array::from(vec![10, 11])) as arrow_array::ArrayRef,
        ),
        (PART_ID_COLUMN, Arc::new(UInt32Array::from(vec![0, 1]))),
        (PQ_CODE_COLUMN, Arc::new(codes)),
    ])
    .unwrap();
    builder.append_batch(&batch).await.unwrap();
    let files = builder.finish("metadata.json", None).await.unwrap();
    assert_eq!(
        files,
        [
            "manifest.json",
            "partitions/bucket-00000.lance",
            "partitions/bucket-00001.lance"
        ]
    );
    for file in files {
        let mut path = root.clone();
        path.extend(StorePath::parse(file).unwrap().parts());
        assert!(!store.read_one_all(&path).await.unwrap().is_empty());
    }
}

async fn check_versioned_fts_training(bounded: bool) {
    let batch = record_batch!(
        (VALUE_COLUMN_NAME, Utf8, ["red blue", "green gold"]),
        (ROW_ADDR, UInt64, [0, 1])
    )
    .unwrap();
    if bounded {
        install_policy();
        for version in [u32::MAX, INVERTED_ROW_ADDR_DOMAIN_VERSION] {
            let input = Box::pin(RecordBatchStreamAdapter::new(
                batch.schema(),
                stream::poll_fn(|_| panic!("polled versioned FTS training input before admission")),
            ));
            let result = InvertedIndexPlugin::train_inverted_index_at_version(
                input,
                &UntouchedIndexStore,
                InvertedIndexParams::default(),
                noop_progress(),
                version,
            )
            .await;
            let Err(error) = result else {
                panic!("versioned FTS training bypassed admission");
            };
            assert_unsupported(error, "FTS training");
        }
        assert_eq!(
            index_build_admission_stats().unwrap().granted_memory_bytes,
            0
        );
    } else {
        let directory = TempDir::default();
        let store = local_index_store(directory.std_path());
        let schema = batch.schema();
        let input = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::iter([Ok(batch)]),
        ));
        let created = InvertedIndexPlugin::train_inverted_index_at_version(
            input,
            &store,
            InvertedIndexParams::default(),
            noop_progress(),
            INVERTED_ROW_ADDR_DOMAIN_VERSION,
        )
        .await
        .unwrap();
        assert_eq!(created.index_version, INVERTED_ROW_ADDR_DOMAIN_VERSION);
        assert!(
            created
                .files
                .iter()
                .any(|file| file.path == "metadata.lance")
        );
        assert!(
            created
                .files
                .iter()
                .any(|file| file.path.ends_with("_docs.lance"))
        );
    }
}
