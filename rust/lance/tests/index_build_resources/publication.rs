// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    collections::BTreeSet,
    path::PathBuf,
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use datafusion::execution::memory_pool::{MemoryPool, MemoryReservation};
use futures::future::BoxFuture;
use lance_core::{ROW_ID, utils::address::RowAddress};
use lance_file::format::{MAGIC, MAJOR_VERSION, MINOR_VERSION};
use lance_index::{
    progress::IndexBuildProgress,
    scalar::{
        FullTextSearchQuery, bitmap::BITMAP_ROW_ID_DOMAIN_VERSION,
        btree::BTREE_ROW_ID_DOMAIN_VERSION,
    },
};
use lance_io::{
    object_writer::{ObjectWriter, WriteResult},
    storage::{StorageParams, StorageRegistry},
    traits::{WriteExt, Writer},
};
use lance_table::{
    feature_flags::CoveringContract,
    format::{IndexMetadata, Manifest, Transaction, pb},
    io::{
        commit::{
            CommitError, CommitHandler, ConditionalPutCommitHandler, ManifestLocation,
            ManifestNamingScheme, ManifestWriter, RenameCommitHandler, VersionTagResolver,
            VersionTags, write_manifest_file_to_path,
        },
        deletion::deletion_file_path,
    },
};
use prost::Message;
use tokio::sync::Semaphore;

use super::*;

fn bounded_options() -> IndexBuildOptions {
    IndexBuildOptions {
        memory_limit_bytes: Some(64 << 20),
        spill_limit_bytes: Some(16 << 20),
    }
}

fn write_manifest_with_inflated_fts_bitmap<'a>(
    storage: &'a Storage,
    manifest: &'a mut Manifest,
    indices: Option<Vec<IndexMetadata>>,
    path: &'a StorePath,
    _transaction: Option<Transaction>,
) -> BoxFuture<'a, lance::Result<WriteResult>> {
    Box::pin(async move {
        let contract = CoveringContract::of(manifest);
        let mut section = pb::IndexSection {
            indices: indices
                .unwrap()
                .iter()
                .map(|index| index.to_manifest_proto(contract))
                .collect::<lance::Result<_>>()?,
        };
        let fts = section
            .indices
            .iter_mut()
            .find(|index| index.name == "fts")
            .unwrap();
        assert!(fts.metadata.contains_key("lance.fts.v4_indexed_fragments"));
        // Simulate an older writer expanding the advertised bitmap without
        // updating the v4 index's recorded physical fragment membership.
        let fragments: RoaringBitmap = manifest.fragments.iter().map(|f| f.id as u32).collect();
        let mut bitmap = Vec::new();
        fragments.serialize_into(&mut bitmap)?;
        fts.fragment_bitmap = bitmap;

        let mut writer = ObjectWriter::new(storage, path).await?;
        manifest.index_section = Some(writer.write_protobuf(&section).await?);
        manifest.transaction_section = None;
        let position = writer
            .write_protobuf(&pb::Manifest::from(&*manifest))
            .await?;
        writer
            .write_magics(position, MAJOR_VERSION, MINOR_VERSION, MAGIC)
            .await?;
        Writer::shutdown(&mut writer).await
    })
}

#[rstest::rstest]
#[case::ordinary(IndexBuildOptions::default())]
#[case::bounded(bounded_options())]
#[tokio::test]
async fn btree_publication_preserves_covering_fts_membership(#[case] options: IndexBuildOptions) {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let batch = |id| {
        let batch = record_batch!(("id", Int32, [id]), ("text", Utf8, ["red"])).unwrap();
        let schema = batch.schema();
        RecordBatchIterator::new([Ok(batch)], schema)
    };
    let mut dataset = Dataset::write(
        batch(0),
        uri,
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let indexed_fragment = dataset.manifest().fragments[0].id as u32;
    let fts_params = InvertedIndexParams::default().with_covering_columns(vec!["id".into()]);
    CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Inverted, &fts_params)
        .name("fts".into())
        .await
        .unwrap();
    dataset.append(batch(1), None).await.unwrap();

    let mut manifest = dataset.manifest().clone();
    manifest.version += 1;
    let indices = dataset.load_indices().await.unwrap();
    RenameCommitHandler
        .commit(
            &mut manifest,
            Some(indices.as_ref().clone()),
            &StorePath::from_absolute_path(uri).unwrap(),
            &Storage::local(),
            write_manifest_with_inflated_fts_bitmap,
            dataset.manifest_location().naming_scheme,
            None,
        )
        .await
        .unwrap();
    let mut dataset = Dataset::open(uri).await.unwrap();
    assert_eq!(dataset.version_id(), manifest.version);
    let before = dataset.load_indices().await.unwrap();
    assert_eq!(
        before[0].fragment_bitmap,
        Some(RoaringBitmap::from_iter([indexed_fragment])),
    );

    CreateIndexBuilder::new(
        &mut dataset,
        &["id"],
        IndexType::BTree,
        &ScalarIndexParams::default(),
    )
    .with_index_build_options(options)
    .await
    .unwrap();

    let dataset = Dataset::open(uri).await.unwrap();
    let matches = dataset
        .scan()
        .full_text_search(
            FullTextSearchQuery::new("red".into())
                .with_column("text".into())
                .unwrap(),
        )
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut ids = matches["id"].as_primitive::<Int32Type>().values().to_vec();
    ids.sort_unstable();
    assert_eq!(ids, [0, 1]);
}

fn read_sidecar(dataset: &Dataset, uri: &str) -> lance_table::format::pb::Transaction {
    let name = dataset.manifest().transaction_file.as_deref().unwrap();
    let bytes = std::fs::read(Path::new(uri).join("_transactions").join(name)).unwrap();
    lance_table::format::pb::Transaction::decode(bytes.as_slice()).unwrap()
}

fn files(uri: &str, directory: &str) -> BTreeSet<PathBuf> {
    fn visit(path: &Path, result: &mut BTreeSet<PathBuf>) {
        if let Ok(entries) = std::fs::read_dir(path) {
            for entry in entries {
                let entry = entry.unwrap();
                if entry.file_type().unwrap().is_dir() {
                    visit(&entry.path(), result);
                } else {
                    result.insert(entry.path());
                }
            }
        }
    }

    let mut result = BTreeSet::new();
    visit(&Path::new(uri).join(directory), &mut result);
    result
}

async fn wait_for(mut condition: impl FnMut() -> bool) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while !condition() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("condition did not become true");
}

#[rstest::rstest]
#[case::physical(false)]
#[case::deletion(true)]
#[tokio::test]
async fn incomplete_counts_refused_before_file_access(#[case] deletion: bool) {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let mut dataset = write_dataset(uri).await;
    dataset.delete("id = 0").await.unwrap();

    let subset = if deletion { 1 } else { 0 };
    let params = ScalarIndexParams::default();
    CreateIndexBuilder::new(&mut dataset, &["id"], IndexType::BTree, &params)
        .name("prior".into())
        .fragments(vec![subset])
        .await
        .unwrap();
    let mut stale = dataset.clone();
    let indices = dataset.load_indices().await.unwrap();

    let mut manifest = dataset.manifest().clone();
    manifest.version += 1;
    // The bad fragment is outside the requested training subset and its
    // missing file makes an attempted fallback read observable.
    let storage = Storage::local();
    let base = StorePath::from_absolute_path(uri).unwrap();
    let fragments = Arc::make_mut(&mut manifest.fragments);
    let missing = if deletion {
        let deleted = fragments.first_mut().unwrap();
        let file = deleted.deletion_file.as_mut().unwrap();
        file.num_deleted_rows = None;
        deletion_file_path(&base, deleted.id, file)
    } else {
        let fragment = fragments.last_mut().unwrap();
        fragment.physical_rows = None;
        fragment.files[0].path_in(dataset.data_dir(), &storage)
    };
    RenameCommitHandler
        .commit(
            &mut manifest,
            Some(indices.as_ref().clone()),
            &base,
            &storage,
            write_manifest_file_to_path,
            dataset.manifest_location().naming_scheme,
            None,
        )
        .await
        .unwrap();

    let options = bounded_options();
    let versions = files(uri, "_versions");
    let transactions = files(uri, "_transactions");
    let before = files(uri, "_indices");
    let error = CreateIndexBuilder::new(&mut stale, &["id"], IndexType::BTree, &params)
        .name("stale".into())
        .with_index_build_options(options.clone())
        .await
        .unwrap_err();
    assert_unsupported(error, "manifest fragment metadata");
    wait_for(|| files(uri, "_indices") == before).await;

    storage.delete(&missing).await.unwrap();
    let mut dataset = Dataset::open(uri).await.unwrap();
    assert_eq!(dataset.version_id(), manifest.version);
    assert!(dataset.count_rows(None).await.is_err());

    let error = CreateIndexBuilder::new(&mut dataset, &["id"], IndexType::BTree, &params)
        .fragments(vec![subset])
        .with_index_build_options(options.clone())
        .await
        .unwrap_err();
    assert_unsupported(error, "manifest fragment metadata");
    let error = dataset
        .optimize_indices(&OptimizeOptions::append().with_index_build_options(options.clone()))
        .await
        .unwrap_err();
    assert_unsupported(error, "manifest fragment metadata");
    let error = CreateIndexBuilder::new(&mut dataset, &["id"], IndexType::BTree, &params)
        .with_index_build_options(options.clone())
        .execute_uncommitted()
        .await
        .unwrap_err();
    assert_unsupported(error, "trusted manifest row counts");
    assert_eq!(dataset.latest_version_id().await.unwrap(), manifest.version);
    assert_eq!(files(uri, "_versions"), versions);
    assert_eq!(files(uri, "_transactions"), transactions);
    assert_eq!(files(uri, "_indices"), before);

    let definition = CreateIndexBuilder::new(&mut dataset, &["id"], IndexType::BTree, &params)
        .train(false)
        .with_index_build_options(options)
        .execute_uncommitted()
        .await
        .unwrap();
    assert!(definition.fragment_bitmap.unwrap().is_empty());
}

#[rstest::rstest]
#[case::legacy("lance.auto_cleanup.interval")]
#[case::retention("lance.auto_cleanup.policy_interval")]
#[tokio::test]
async fn cleanup_configuration_refused_in_all_bounded_paths(#[case] interval: &str) {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let mut dataset = write_dataset(uri).await;
    let mut stale = dataset.clone();
    let mut config = vec![(interval, Some("0"))];
    let rule = "lance.auto_cleanup.keep_one.per_interval";
    if interval.ends_with("policy_interval") {
        config.push((rule, Some("1day")));
    }
    dataset.update_config(config).await.unwrap();
    let version = dataset.version_id();
    let versions = files(uri, "_versions");
    let transactions = files(uri, "_transactions");
    let options = bounded_options();
    let params = ScalarIndexParams::default();

    let error = CreateIndexBuilder::new(&mut dataset, &["id"], IndexType::BTree, &params)
        .with_index_build_options(options.clone())
        .await
        .unwrap_err();
    assert_unsupported(error, "automatic version cleanup");
    let error = CreateIndexBuilder::new(&mut dataset, &["id"], IndexType::BTree, &params)
        .with_index_build_options(options.clone())
        .execute_uncommitted()
        .await
        .unwrap_err();
    assert_unsupported(error, "automatic version cleanup");
    let error = dataset
        .index_segment_builder(&["id"], IndexType::BTree, &params)
        .with_index_build_options(options.clone())
        .execute()
        .await
        .unwrap_err();
    assert_unsupported(error, "automatic version cleanup");
    let error = dataset
        .optimize_indices(&OptimizeOptions::append().with_index_build_options(options.clone()))
        .await
        .unwrap_err();
    assert_unsupported(error, "automatic version cleanup");
    assert!(files(uri, "_indices").is_empty());

    let error = CreateIndexBuilder::new(&mut stale, &["id"], IndexType::BTree, &params)
        .with_index_build_options(options.clone())
        .await
        .unwrap_err();
    assert_unsupported(error, "automatic version cleanup");
    wait_for(|| files(uri, "_indices").is_empty()).await;
    assert_eq!(dataset.latest_version_id().await.unwrap(), version);
    assert_eq!(files(uri, "_versions"), versions);
    assert_eq!(files(uri, "_transactions"), transactions);

    let mut remove = vec![(interval, None::<&str>)];
    if interval.ends_with("policy_interval") {
        remove.push((rule, None));
    }
    dataset.update_config(remove).await.unwrap();
    CreateIndexBuilder::new(&mut dataset, &["id"], IndexType::BTree, &params)
        .with_index_build_options(options)
        .await
        .unwrap();
    assert_eq!(dataset.version_id(), version + 2);
}

#[rstest::rstest]
#[case::btree_append(IndexType::BTree, 0, 1)]
#[case::bitmap_append(IndexType::Bitmap, 0, 1)]
#[case::btree_tail(IndexType::BTree, 1, 2)]
#[case::bitmap_tail(IndexType::Bitmap, 1, 2)]
#[tokio::test]
async fn bounded_optimize_rebuilds_legacy_row_ids(
    #[case] index_type: IndexType,
    #[case] merge_count: usize,
    #[case] legacy_fragments: usize,
) {
    let dir = TempStrDir::default();
    let rows = record_batch!(("id", Int32, [0, 1, 2])).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(rows.slice(0, legacy_fragments))], rows.schema()),
        dir.as_str(),
        Some(WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let mut scanner = dataset.scan();
    scanner.with_row_id();
    scanner.with_row_address();
    let ids = scanner.try_into_batch().await.unwrap();
    let params = ScalarIndexParams::for_builtin(index_type.try_into().unwrap());
    let mut segments = Vec::new();
    for row in 0..legacy_fragments {
        let row_id = ids[ROW_ID].as_primitive::<UInt64Type>().value(row);
        let addr = ids[ROW_ADDR].as_primitive::<UInt64Type>().value(row);
        let fragment = RowAddress::from(addr).fragment_id();
        if row > 0 {
            assert_ne!(row_id, addr);
        }
        let training = record_batch!(
            (
                VALUE_COLUMN_NAME,
                Int32,
                [ids["id"].as_primitive::<Int32Type>().value(row)]
            ),
            (ROW_ADDR, UInt64, [row_id])
        )
        .unwrap();
        let reader = RecordBatchIterator::new([Ok(training.clone())], training.schema());
        let mut segment = CreateIndexBuilder::new(&mut dataset, &["id"], index_type, &params)
            .name("legacy".into())
            .fragments(vec![fragment])
            .preprocessed_data(Box::new(reader))
            .execute_uncommitted()
            .await
            .unwrap();
        segment.index_version = match index_type {
            IndexType::BTree => BTREE_ROW_ID_DOMAIN_VERSION,
            IndexType::Bitmap => BITMAP_ROW_ID_DOMAIN_VERSION,
            _ => unreachable!(),
        } as i32;
        assert!(!segment.results_are_row_addrs());
        segments.push(segment);
    }
    dataset
        .commit_existing_index_segments("legacy", "id", segments)
        .await
        .unwrap();
    let indexed_version = dataset.version_id();
    let options = OptimizeOptions::merge(merge_count).with_index_build_options(bounded_options());
    dataset.optimize_indices(&options).await.unwrap();
    assert_eq!(dataset.version_id(), indexed_version);
    dataset
        .append(
            RecordBatchIterator::new([Ok(rows.slice(legacy_fragments, 1))], rows.schema()),
            None,
        )
        .await
        .unwrap();
    dataset
        .optimize_indices(
            &OptimizeOptions::merge(merge_count).with_index_build_options(bounded_options()),
        )
        .await
        .unwrap();

    let dataset = Dataset::open(dir.as_str()).await.unwrap();
    let segments = dataset.load_indices_by_name("legacy").await.unwrap();
    assert_eq!(segments.len(), 1);
    assert!(segments[0].results_are_row_addrs());
    assert_eq!(
        segments[0].fragment_bitmap.as_ref().unwrap().len(),
        (legacy_fragments + 1) as u64
    );
    for id in 0..=legacy_fragments {
        assert_row_found(&dataset, id as i32).await;
    }
}

async fn assert_row_found(dataset: &Dataset, id: i32) {
    let mut scan = dataset.scan();
    scan.filter(&format!("id = {id}"))
        .unwrap()
        .use_scalar_index(true);
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("ScalarIndex") || plan.contains("IndexSearch"),
        "{plan}"
    );
    let batch = scan.try_into_batch().await.unwrap();
    assert_eq!(batch["id"].as_primitive::<Int32Type>().values(), &[id]);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PublicationFault {
    CancelBeforeSubmission,
    LoseAcknowledgement,
    PropagateAcknowledgement,
    FailVerification,
    OwnWriter,
    FailBeforeFinalDispatch,
    ForeignManifest,
    HideCatalog,
}

#[derive(Debug)]
struct LocalPublicationHandler {
    fault: PublicationFault,
    armed: AtomicBool,
    submitted: AtomicBool,
    readback_resolved: AtomicBool,
    ready: Semaphore,
    resume: Semaphore,
    hidden_manifest: Mutex<Option<(PathBuf, PathBuf)>>,
}

impl LocalPublicationHandler {
    fn new(fault: PublicationFault) -> Self {
        Self {
            fault,
            armed: AtomicBool::new(false),
            submitted: AtomicBool::new(false),
            readback_resolved: AtomicBool::new(false),
            ready: Semaphore::new(0),
            resume: Semaphore::new(0),
            hidden_manifest: Mutex::new(None),
        }
    }

    async fn pause(&self) {
        self.ready.add_permits(1);
        self.resume.acquire().await.unwrap().forget();
    }

    async fn await_barrier(&self) {
        tokio::time::timeout(Duration::from_secs(10), self.ready.acquire())
            .await
            .expect("publication did not reach the barrier")
            .unwrap()
            .forget();
    }
}

#[async_trait::async_trait]
impl CommitHandler for LocalPublicationHandler {
    fn is_manifest_write_once(&self) -> bool {
        true
    }

    fn supports_bounded_local_manifest_publication(&self) -> bool {
        self.fault != PublicationFault::OwnWriter
    }

    fn is_version_not_found_definitive(&self) -> bool {
        true
    }

    fn propagate_commit_error_after_success(&self) -> bool {
        self.fault == PublicationFault::PropagateAcknowledgement
    }

    async fn resolve_latest_location(
        &self,
        base: &StorePath,
        storage: &Storage,
    ) -> lance::Result<ManifestLocation> {
        if self.fault == PublicationFault::CancelBeforeSubmission
            && self.armed.swap(false, Ordering::SeqCst)
        {
            self.pause().await;
        }
        RenameCommitHandler
            .resolve_latest_location(base, storage)
            .await
    }

    async fn resolve_version_location(
        &self,
        base: &StorePath,
        version: u64,
        storage: &Storage,
    ) -> lance::Result<ManifestLocation> {
        if self.submitted.load(Ordering::SeqCst) && self.fault == PublicationFault::FailVerification
        {
            return Err(Error::internal("injected verification read failure"));
        }
        let location = RenameCommitHandler
            .resolve_version_location(base, version, storage)
            .await?;
        if self.submitted.load(Ordering::SeqCst) {
            self.readback_resolved.store(true, Ordering::SeqCst);
        }
        Ok(location)
    }

    async fn commit(
        &self,
        manifest: &mut Manifest,
        indices: Option<Vec<IndexMetadata>>,
        base: &StorePath,
        storage: &Storage,
        writer: ManifestWriter,
        scheme: ManifestNamingScheme,
        transaction: Option<Transaction>,
    ) -> std::result::Result<ManifestLocation, CommitError> {
        self.submitted.store(true, Ordering::SeqCst);
        let mut writer = writer;
        match self.fault {
            PublicationFault::OwnWriter => writer = write_manifest_file_to_path,
            PublicationFault::FailBeforeFinalDispatch => {
                let staged = base.clone().join("_versions").join("injected-manifest.tmp");
                writer(storage, manifest, indices, &staged, transaction).await?;
                assert!(
                    lance_io::local::path_to_filesystem(&staged)
                        .unwrap()
                        .is_file()
                );
                return Err(Error::internal("injected pre-dispatch failure").into());
            }
            PublicationFault::ForeignManifest => self.pause().await,
            PublicationFault::CancelBeforeSubmission => {
                panic!("cancelled build submitted a manifest")
            }
            _ => {}
        }
        let location = RenameCommitHandler
            .commit(
                manifest,
                indices,
                base,
                storage,
                writer,
                scheme,
                transaction,
            )
            .await?;
        match self.fault {
            PublicationFault::LoseAcknowledgement
            | PublicationFault::PropagateAcknowledgement
            | PublicationFault::FailVerification => {
                self.pause().await;
                Err(Error::internal("injected lost manifest acknowledgement").into())
            }
            PublicationFault::HideCatalog => {
                let path = lance_io::local::path_to_filesystem(&location.path).unwrap();
                let hidden = path.with_extension("hidden-for-test");
                std::fs::rename(&path, &hidden).unwrap();
                *self.hidden_manifest.lock().unwrap() = Some((path, hidden));
                Ok(location)
            }
            _ => Ok(location),
        }
    }
}

async fn cache_entries(session: &Session) -> (usize, usize) {
    (
        session.metadata_cache_stats().await.num_entries,
        session.index_cache_stats().await.num_entries,
    )
}

#[rstest::rstest]
#[case::acknowledgement(PublicationFault::LoseAcknowledgement, false)]
#[case::propagated_error(PublicationFault::PropagateAcknowledgement, false)]
#[case::inconclusive(PublicationFault::FailVerification, false)]
#[case::optimize_inconclusive(PublicationFault::FailVerification, true)]
#[tokio::test]
async fn landed_manifest_keeps_queryable_files(
    #[case] fault: PublicationFault,
    #[case] optimize: bool,
) {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let mut writer = write_dataset(uri).await;
    let params = ScalarIndexParams::default();
    let options = bounded_options();
    if optimize {
        CreateIndexBuilder::new(&mut writer, &["id"], IndexType::BTree, &params)
            .with_index_build_options(options.clone())
            .await
            .unwrap();
        let mut scan = writer.scan();
        scan.limit(Some(1), None).unwrap();
        scan.project_with_transform(&[
            ("id", "CAST(42 AS INT)"),
            ("text", "text"),
            ("vector", "vector"),
        ])
        .unwrap();
        let data = scan.try_into_batch().await.unwrap();
        writer
            .append(
                RecordBatchIterator::new([Ok(data.clone())], data.schema()),
                None,
            )
            .await
            .unwrap();
    }
    let before = files(uri, "_indices");
    let version = writer.version_id();
    let handler = Arc::new(LocalPublicationHandler::new(fault));
    let mut dataset = DatasetBuilder::from_uri(uri)
        .with_commit_handler(handler.clone())
        .load()
        .await
        .unwrap();
    let session = dataset.session();
    let caches = cache_entries(&session).await;
    let operation = tokio::spawn(async move {
        if optimize {
            dataset
                .optimize_indices(&OptimizeOptions::merge(1).with_index_build_options(options))
                .await?;
        } else {
            CreateIndexBuilder::new(&mut dataset, &["id"], IndexType::BTree, &params)
                .with_index_build_options(options)
                .await?;
        }
        Ok::<_, Error>(dataset.version_id())
    });
    handler.await_barrier().await;
    let landed = files(uri, "_indices");
    let landed_transactions = files(uri, "_transactions");
    assert!(landed.len() > before.len());
    assert_eq!(Dataset::open(uri).await.unwrap().version_id(), version + 1);
    handler.resume.add_permits(1);

    let result = operation.await.unwrap();
    if matches!(
        fault,
        PublicationFault::FailVerification | PublicationFault::PropagateAcknowledgement
    ) {
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("injected lost manifest acknowledgement")
        );
    } else {
        assert_eq!(result.unwrap(), version + 1);
    }
    if fault == PublicationFault::PropagateAcknowledgement {
        assert!(handler.readback_resolved.load(Ordering::SeqCst));
    }
    assert_eq!(files(uri, "_indices"), landed);
    assert_eq!(files(uri, "_transactions"), landed_transactions);
    assert_eq!(cache_entries(&session).await, caches);

    let reopened = Dataset::open(uri).await.unwrap();
    let indices = reopened.load_indices().await.unwrap();
    assert_eq!(indices.len(), 1);
    let coverage = indices[0].fragment_bitmap.as_ref().unwrap();
    assert_eq!(coverage.len(), if optimize { 3 } else { 2 });
    assert!(
        reopened
            .read_transaction_by_version(version + 1)
            .await
            .unwrap()
            .is_some()
    );
    assert_eq!(read_sidecar(&reopened, uri).read_version, version);
    assert_row_found(&reopened, 3).await;
    if optimize {
        assert_row_found(&reopened, 42).await;
    }
}

#[tokio::test]
async fn foreign_manifest_reclaims_only_losing_files() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let mut winner = write_dataset(uri).await;
    let prior_transactions = files(uri, "_transactions");
    let handler = Arc::new(LocalPublicationHandler::new(
        PublicationFault::ForeignManifest,
    ));
    let mut loser = DatasetBuilder::from_uri(uri)
        .with_commit_handler(handler.clone())
        .load()
        .await
        .unwrap();
    let operation = tokio::spawn(async move {
        CreateIndexBuilder::new(
            &mut loser,
            &["id"],
            IndexType::BTree,
            &ScalarIndexParams::default(),
        )
        .with_index_build_options(bounded_options())
        .await
    });
    handler.await_barrier().await;
    let losing_files = files(uri, "_indices");
    let losing_transactions = &files(uri, "_transactions") - &prior_transactions;
    assert!(!losing_files.is_empty());
    assert_eq!(losing_transactions.len(), 1);
    let index = CreateIndexBuilder::new(
        &mut winner,
        &["id"],
        IndexType::Bitmap,
        &ScalarIndexParams::default(),
    )
    .name("winner".into())
    .with_index_build_options(bounded_options())
    .await
    .unwrap();
    let winning_files = &files(uri, "_indices") - &losing_files;
    let winning_versions = files(uri, "_versions");
    let kept_transactions = &files(uri, "_transactions") - &losing_transactions;
    assert!(!winning_files.is_empty());
    assert_eq!(kept_transactions.len(), prior_transactions.len() + 1);
    handler.resume.add_permits(1);
    assert!(operation.await.unwrap().is_err());
    wait_for(|| {
        files(uri, "_indices") == winning_files
            && files(uri, "_transactions") == kept_transactions
            && files(uri, "_versions") == winning_versions
    })
    .await;

    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), winner.version_id());
    assert_eq!(reopened.load_indices().await.unwrap()[0].uuid, index.uuid);
    assert_row_found(&reopened, 3).await;
}

#[tokio::test]
async fn catch_up_returns_prepared_result_without_reading_published_catalog() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let mut writer = write_dataset(uri).await;
    let handler = Arc::new(LocalPublicationHandler::new(PublicationFault::HideCatalog));
    let mut dataset = DatasetBuilder::from_uri(uri)
        .with_commit_handler(handler.clone())
        .load()
        .await
        .unwrap();
    let session = dataset.session();
    let caches = cache_entries(&session).await;
    let scanned_version = dataset.version_id();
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
    let result = CreateIndexBuilder::new(
        &mut dataset,
        &["id"],
        IndexType::BTree,
        &ScalarIndexParams::default(),
    )
    .with_index_build_options(bounded_options())
    .await;
    let (path, hidden) = handler.hidden_manifest.lock().unwrap().take().unwrap();
    std::fs::rename(hidden, path).unwrap();
    let result = result.unwrap();
    assert_eq!(result.dataset_version, scanned_version);
    assert_eq!(result.fragment_bitmap.unwrap().len(), 2);
    assert_eq!(dataset.version_id(), writer.version_id() + 1);
    assert_eq!(cache_entries(&session).await, caches);
    assert_row_found(&Dataset::open(uri).await.unwrap(), 3).await;
}

#[test]
fn cancel_before_submission_reclaims_output_and_drains_dispatched_work() {
    const CHILD: &str = "LANCE_TEST_CANCEL_BOUNDED_INDEX_PUBLICATION";
    if std::env::var_os(CHILD).is_none() {
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "publication::cancel_before_submission_reclaims_output_and_drains_dispatched_work",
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
    const GRANT: usize = 64 << 20;
    configure_index_build_coordinator(IndexBuildCoordinatorConfig {
        total_memory_limit_bytes: GRANT + 4096 + 512,
        default_memory_limit_bytes: GRANT,
        max_queued_builds: 1,
    })
    .unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let dir = TempStrDir::default();
        let uri = dir.as_str();
        let written = write_dataset(uri).await;
        let version = written.version_id();
        let handler = Arc::new(LocalPublicationHandler::new(
            PublicationFault::CancelBeforeSubmission,
        ));
        let mut dataset = DatasetBuilder::from_uri(uri)
            .with_commit_handler(handler.clone())
            .load()
            .await
            .unwrap();
        let options = bounded_options();
        let resources = dataset
            .acquire_index_build_resources(options.clone())
            .await
            .unwrap()
            .unwrap();
        let stats = resources.statistics();
        handler.armed.store(true, Ordering::SeqCst);
        let prepared = resources.clone();
        let task = tokio::spawn(async move {
            CreateIndexBuilder::new(
                &mut dataset,
                &["id"],
                IndexType::BTree,
                &ScalarIndexParams::default(),
            )
            .with_index_build_options(options)
            .with_index_build_resources(prepared)
            .await
        });
        handler.await_barrier().await;
        assert!(!files(uri, "_indices").is_empty());

        // Dispatch a bounded scratch write while the only blocking worker is
        // occupied. Dropping its await and cancelling the build must leave
        // the in-flight write's grant alive until the worker has finished.
        let (mut writer, spill) = resources.spill_store().new_spill().await.unwrap();
        let (release, proceed) = std::sync::mpsc::channel();
        let (started, entered) = tokio::sync::oneshot::channel();
        let blocker = tokio::task::spawn_blocking(move || {
            started.send(()).unwrap();
            let _ = proceed.recv();
        });
        entered.await.unwrap();
        writer
            .write_all(b"queued bounded scratch write")
            .await
            .unwrap();
        let mut flush = Box::pin(writer.flush());
        assert!(futures::poll!(&mut flush).is_pending());
        drop(flush);
        drop(writer);
        drop(spill);
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        drop(resources);
        assert!(stats.snapshot().dispatched_tasks > 0);
        assert!(stats.snapshot().accounted_memory_bytes > 0);
        assert_eq!(
            index_build_admission_stats().unwrap().granted_memory_bytes,
            GRANT
        );
        assert!(!handler.submitted.load(Ordering::SeqCst));
        release.send(()).unwrap();
        blocker.await.unwrap();
        wait_for(|| {
            let snapshot = stats.snapshot();
            snapshot.dispatched_tasks == 0
                && snapshot.accounted_memory_bytes == 0
                && index_build_admission_stats().unwrap().granted_memory_bytes == 0
                && files(uri, "_indices").is_empty()
        })
        .await;
        let reopened = Dataset::open(uri).await.unwrap();
        assert_eq!(reopened.version_id(), version);
        assert!(reopened.load_indices().await.unwrap().is_empty());
    });
}

#[derive(Debug)]
struct ExhaustTrainingPool {
    pool: Arc<dyn MemoryPool>,
    reservation: MemoryReservation,
    limit: usize,
}

#[async_trait::async_trait]
impl IndexBuildProgress for ExhaustTrainingPool {
    async fn stage_start(&self, stage: &str, _: Option<u64>, _: &str) -> lance::Result<()> {
        if stage == "load_data" {
            self.reservation
                .try_grow(self.limit - self.pool.reserved() - 4096)
                .unwrap();
        }
        Ok(())
    }

    async fn stage_progress(&self, _: &str, _: u64) -> lance::Result<()> {
        Ok(())
    }

    async fn stage_complete(&self, _: &str) -> lance::Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn bounded_btree_refuses_hard_pool_exhaustion_in_training() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let mut dataset = write_dataset(uri).await;
    dataset.delete("id = 0").await.unwrap();
    let version = dataset.version_id();
    let options = bounded_options();
    let resources = dataset
        .acquire_index_build_resources(options.clone())
        .await
        .unwrap()
        .unwrap();
    let pool = resources.memory_pool();
    let MemoryLimit::Finite(limit) = pool.memory_limit() else {
        panic!("expected a finite operator limit");
    };
    let progress = Arc::new(ExhaustTrainingPool {
        pool: pool.clone(),
        reservation: MemoryConsumer::new("test training pressure").register(pool),
        limit,
    });
    let error = CreateIndexBuilder::new(
        &mut dataset,
        &["id"],
        IndexType::BTree,
        &ScalarIndexParams::default(),
    )
    .with_index_build_options(options)
    .with_index_build_resources(resources.clone())
    .progress(progress.clone())
    .await
    .unwrap_err();
    assert!(matches!(error, Error::External { .. }), "{error}");
    assert!(
        error.to_string().contains("scalar scan controller"),
        "{error}"
    );
    assert!(progress.reservation.size() > 0);
    drop(progress);
    assert_eq!(pool.reserved(), 0);
    assert_eq!(dataset.latest_version_id().await.unwrap(), version);
    assert!(files(uri, "_indices").is_empty());
}

#[derive(Clone, Copy, Debug)]
enum FileSizeCommit {
    Create,
    CatchUp,
    Optimize,
    Ordinary,
}

/// Rewrite only the test fixture's current catalog, retaining its real transaction.
async fn omit_index_files(dataset: &Dataset, name: &str) {
    let mut manifest = dataset.manifest().clone();
    let mut indices = dataset.load_indices().await.unwrap().as_ref().clone();
    let entry = indices.iter_mut().find(|index| index.name == name).unwrap();
    assert!(entry.files.take().is_some_and(|files| !files.is_empty()));
    let transaction = dataset
        .read_transaction_by_version(manifest.version)
        .await
        .unwrap()
        .map(|transaction| Transaction::try_from(&transaction).unwrap());
    write_manifest_file_to_path(
        &Storage::local(),
        &mut manifest,
        Some(indices),
        &dataset.manifest_location().path,
        transaction,
    )
    .await
    .unwrap();
}

#[rstest::rstest]
#[case::create(FileSizeCommit::Create)]
#[case::catch_up(FileSizeCommit::CatchUp)]
#[case::optimize(FileSizeCommit::Optimize)]
#[case::ordinary(FileSizeCommit::Ordinary)]
#[tokio::test]
async fn carried_index_files_are_backfilled_only_by_ordinary_commits(
    #[case] route: FileSizeCommit,
) {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let data = record_batch!(
        ("id", Int32, [0, 1, 2, 3]),
        ("text", Utf8, ["a", "b", "c", "d"])
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(data.clone())], data.schema()),
        uri,
        Some(WriteParams {
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let old_name = "text_idx";
    let new_name = "id_idx";
    let params = ScalarIndexParams::default();
    let old = CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Bitmap, &params)
        .name(old_name.into())
        .await
        .unwrap();
    if matches!(route, FileSizeCommit::Optimize) {
        CreateIndexBuilder::new(&mut dataset, &["id"], IndexType::BTree, &params)
            .name(new_name.into())
            .await
            .unwrap();
        dataset
            .append(
                RecordBatchIterator::new([Ok(data.slice(0, 1))], data.schema()),
                None,
            )
            .await
            .unwrap();
    }
    omit_index_files(&dataset, old_name).await;
    let mut builder = DatasetBuilder::from_uri(uri);
    if matches!(route, FileSizeCommit::Create) {
        builder = builder.with_commit_handler(Arc::new(ConditionalPutCommitHandler));
    }
    let mut building = builder.load().await.unwrap();
    assert!(
        building.load_indices_by_name(old_name).await.unwrap()[0]
            .files
            .is_none()
    );
    if matches!(route, FileSizeCommit::CatchUp) {
        let mut writer = Dataset::open(uri).await.unwrap();
        writer
            .append(
                RecordBatchIterator::new([Ok(data.slice(0, 1))], data.schema()),
                None,
            )
            .await
            .unwrap();
        // The ordinary append backfilled the old index. Omit its descriptors on
        // the append head as well, so bounded catch-up must preserve that state.
        omit_index_files(&writer, old_name).await;
        assert!(
            Dataset::open(uri)
                .await
                .unwrap()
                .load_indices_by_name(old_name)
                .await
                .unwrap()[0]
                .files
                .is_none()
        );
    }
    let head_version = Dataset::open(uri).await.unwrap().version_id();
    match route {
        FileSizeCommit::Optimize => {
            building
                .optimize_indices(
                    &OptimizeOptions::merge(1)
                        .index_names(vec![new_name.into()])
                        .with_index_build_options(bounded_options()),
                )
                .await
                .unwrap();
        }
        route => {
            let builder =
                CreateIndexBuilder::new(&mut building, &["id"], IndexType::BTree, &params)
                    .name(new_name.into());
            if matches!(route, FileSizeCommit::Ordinary) {
                builder.await.unwrap();
            } else {
                builder
                    .with_index_build_options(bounded_options())
                    .await
                    .unwrap();
            }
        }
    }

    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), head_version + 1);
    let indices = reopened.load_indices_by_name(old_name).await.unwrap();
    assert_eq!(indices[0].uuid, old.uuid);
    if matches!(route, FileSizeCommit::Ordinary) {
        assert_eq!(
            indices[0].files.as_ref().unwrap().len(),
            old.files.as_ref().unwrap().len()
        );
    } else {
        assert!(indices[0].files.is_none());
    }
    let indices = reopened.load_indices_by_name(new_name).await.unwrap();
    assert_eq!(indices.len(), 1);
    assert!(
        indices[0]
            .files
            .as_ref()
            .is_some_and(|files| !files.is_empty())
    );
    assert_row_found(&reopened, 3).await;
    let mut scan = reopened.scan();
    scan.filter("text = 'c'").unwrap().use_scalar_index(true);
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("ScalarIndex") || plan.contains("IndexSearch"),
        "{plan}"
    );
    let rows = scan.try_into_batch().await.unwrap();
    assert_eq!(rows["id"].as_primitive::<Int32Type>().values(), &[2]);
}

#[test]
fn cancel_during_dispatched_publication_write_retains_grant() {
    const CHILD: &str = "LANCE_TEST_CANCEL_DISPATCHED_INDEX_PUBLICATION";
    if std::env::var_os(CHILD).is_none() {
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "publication::cancel_during_dispatched_publication_write_retains_grant",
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
    const GRANT: usize = 64 << 20;
    configure_index_build_coordinator(IndexBuildCoordinatorConfig {
        total_memory_limit_bytes: GRANT + 4096 + 512,
        default_memory_limit_bytes: GRANT,
        max_queued_builds: 1,
    })
    .unwrap();
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            cancel_dispatched_write(GRANT, "_versions").await;
            cancel_dispatched_write(GRANT, "_transactions").await;
            use lance_io::object_writer::FinalManifestPhase;
            cancel_during_final_manifest(GRANT, FinalManifestPhase::BeforeLink).await;
            cancel_during_final_manifest(GRANT, FinalManifestPhase::BeforeUnlink).await;
            #[cfg(unix)]
            {
                removed_manifest_directory_releases_grant(GRANT).await;
                post_link_sync_failure_preserves_durability_error(GRANT).await;
            }
        });
}

async fn build_index_for_publication_test(
    dataset: &mut Dataset,
    options: IndexBuildOptions,
    resources: Arc<IndexBuildResources>,
) -> lance::Result<IndexMetadata> {
    CreateIndexBuilder::new(
        dataset,
        &["id"],
        IndexType::BTree,
        &ScalarIndexParams::default(),
    )
    .with_index_build_options(options)
    .with_index_build_resources(resources)
    .await
}

async fn cancel_dispatched_write(grant: usize, directory: &'static str) {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let mut current = write_dataset(uri).await;
    let version = current.version_id();
    let versions = files(uri, "_versions");
    let transactions = files(uri, "_transactions");
    let mut building = current.clone();
    let options = IndexBuildOptions {
        memory_limit_bytes: Some(grant),
        ..bounded_options()
    };
    let resources = building
        .acquire_index_build_resources(options.clone())
        .await
        .unwrap()
        .unwrap();
    let stats = resources.statistics();

    let (release, proceed) = std::sync::mpsc::channel();
    let (started, entered) = tokio::sync::oneshot::channel();
    let gate = Mutex::new(Some((started, proceed)));
    let observer = Arc::new(move |path: &Path| {
        if path
            .parent()
            .and_then(Path::file_name)
            .is_some_and(|name| name == directory)
        {
            let gate = gate.lock().unwrap().take();
            if let Some((started, proceed)) = gate {
                started.send(()).unwrap();
                let _ = proceed.recv();
            }
        }
    });
    let prepared = resources.clone();
    let first_options = options.clone();
    let task = tokio::spawn(lance_io::object_writer::with_staged_write_observer(
        observer,
        async move { build_index_for_publication_test(&mut building, first_options, prepared).await },
    ));
    tokio::time::timeout(Duration::from_secs(10), entered)
        .await
        .unwrap()
        .unwrap();
    assert!(!files(uri, "_indices").is_empty());
    assert_eq!(current.latest_version_id().await.unwrap(), version);
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    drop(resources);

    let snapshot = stats.snapshot();
    assert!(snapshot.dispatched_tasks > 0);
    // The workspace owner is distinct from the blocking writer's small buffer
    // and job token. Both must remain charged after the caller has dropped.
    assert!(snapshot.accounted_memory_bytes >= 1 << 20);
    assert_eq!(
        index_build_admission_stats().unwrap().granted_memory_bytes,
        grant
    );
    let next = {
        let queued = current.acquire_index_build_resources(options.clone());
        tokio::pin!(queued);
        assert!(futures::poll!(&mut queued).is_pending());
        assert_eq!(index_build_admission_stats().unwrap().queued_builds, 1);
        release.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(10), &mut queued)
            .await
            .unwrap()
            .unwrap()
            .unwrap()
    };
    wait_for(|| {
        let snapshot = stats.snapshot();
        snapshot.dispatched_tasks == 0
            && snapshot.accounted_memory_bytes == 0
            && files(uri, "_indices").is_empty()
            && files(uri, "_versions") == versions
            && files(uri, "_transactions") == transactions
    })
    .await;
    {
        let reopened = Dataset::open(uri).await.unwrap();
        assert_eq!(reopened.version_id(), version);
        assert!(reopened.load_indices().await.unwrap().is_empty());
    }
    build_index_for_publication_test(&mut current, options, next)
        .await
        .unwrap();
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), version + 1);
    let transaction = reopened.manifest().transaction_file.as_deref().unwrap();
    assert!(
        Path::new(uri)
            .join("_transactions")
            .join(transaction)
            .is_file()
    );
    assert_row_found(&reopened, 3).await;
    wait_for(|| index_build_admission_stats().unwrap().granted_memory_bytes == 0).await;
}

#[tokio::test]
async fn bounded_publication_requires_handler_opt_in() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let mut writer = write_dataset(uri).await;
    let params = ScalarIndexParams::default();
    CreateIndexBuilder::new(&mut writer, &["id"], IndexType::BTree, &params)
        .await
        .unwrap();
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

    let handler = Arc::new(LocalPublicationHandler::new(PublicationFault::OwnWriter));
    let mut dataset = DatasetBuilder::from_uri(uri)
        .with_commit_handler(handler.clone())
        .load()
        .await
        .unwrap();
    let version = dataset.version_id();
    let indices = files(uri, "_indices");
    let transactions = files(uri, "_transactions");
    let versions = files(uri, "_versions");

    let error = CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Bitmap, &params)
        .with_index_build_options(bounded_options())
        .await
        .unwrap_err();
    assert_unsupported(error, "supports staged local manifest publication");
    let error = dataset
        .optimize_indices(&OptimizeOptions::merge(1).with_index_build_options(bounded_options()))
        .await
        .unwrap_err();
    assert_unsupported(error, "supports staged local manifest publication");
    assert!(!handler.submitted.load(Ordering::SeqCst));
    assert_eq!(files(uri, "_indices"), indices);
    assert_eq!(files(uri, "_transactions"), transactions);
    assert_eq!(files(uri, "_versions"), versions);
    assert_eq!(dataset.latest_version_id().await.unwrap(), version);

    CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Bitmap, &params)
        .with_index_build_options(bounded_options())
        .execute_uncommitted()
        .await
        .unwrap();
    assert!(!handler.submitted.load(Ordering::SeqCst));
    CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Bitmap, &params)
        .await
        .unwrap();
    assert!(handler.submitted.load(Ordering::SeqCst));
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), version + 1);
    let mut scan = reopened.scan();
    scan.filter("text = 'c'").unwrap().use_scalar_index(true);
    let plan = scan.explain_plan(false).await.unwrap();
    assert!(
        plan.contains("ScalarIndex") || plan.contains("IndexSearch"),
        "{plan}"
    );
    assert_eq!(
        scan.try_into_batch().await.unwrap()["id"]
            .as_primitive::<Int32Type>()
            .values(),
        &[2]
    );
}

#[tokio::test]
async fn failure_before_final_dispatch_reclaims_temporary_manifest_and_index() {
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let written = write_dataset(uri).await;
    let version = written.version_id();
    let versions = files(uri, "_versions");
    let transactions = files(uri, "_transactions");
    let resources = written
        .acquire_index_build_resources(bounded_options())
        .await
        .unwrap()
        .unwrap();
    let statistics = resources.statistics();
    let handler = Arc::new(LocalPublicationHandler::new(
        PublicationFault::FailBeforeFinalDispatch,
    ));
    let mut dataset = DatasetBuilder::from_uri(uri)
        .with_commit_handler(handler.clone())
        .load()
        .await
        .unwrap();
    let error = build_index_for_publication_test(&mut dataset, bounded_options(), resources)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::Internal { .. }), "{error}");
    assert!(
        error.to_string().contains("injected pre-dispatch failure"),
        "{error}"
    );
    assert!(handler.submitted.load(Ordering::SeqCst));
    wait_for(|| {
        files(uri, "_versions") == versions
            && files(uri, "_transactions") == transactions
            && files(uri, "_indices").is_empty()
            && statistics.snapshot().accounted_memory_bytes == 0
    })
    .await;
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), version);
    assert!(reopened.load_indices().await.unwrap().is_empty());
}

async fn cancel_during_final_manifest(
    grant: usize,
    phase: lance_io::object_writer::FinalManifestPhase,
) {
    use lance_io::object_writer::{FinalManifestPhase, with_final_manifest_observer};
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let current = write_dataset(uri).await;
    let version = current.version_id();
    let versions = files(uri, "_versions");
    let options = IndexBuildOptions {
        memory_limit_bytes: Some(grant),
        ..bounded_options()
    };
    let resources = current
        .acquire_index_build_resources(options.clone())
        .await
        .unwrap()
        .unwrap();
    let stats = resources.statistics();
    let retry_cleanup = phase == FinalManifestPhase::BeforeUnlink;

    let (release, proceed) = std::sync::mpsc::channel();
    let (started, entered) = tokio::sync::oneshot::channel();
    let (release_retry, proceed_retry) = std::sync::mpsc::channel();
    let (retry_started, retry_entered) = tokio::sync::oneshot::channel();
    let mut gates = std::collections::VecDeque::from([(started, proceed, retry_cleanup)]);
    if retry_cleanup {
        gates.push_back((retry_started, proceed_retry, false));
    }
    let gates = Mutex::new(gates);
    let observer = Arc::new(move |observed, path: &Path| {
        if observed == phase {
            let gate = gates.lock().unwrap().pop_front();
            if let Some((started, proceed, fail)) = gate {
                started.send(path.to_owned()).unwrap();
                let _ = proceed.recv();
                if fail {
                    return Err(std::io::Error::other(
                        "injected temporary manifest unlink failure",
                    ));
                }
            }
        }
        Ok(())
    });
    let prepared = resources.clone();
    let first_options = options.clone();
    let mut building = current.clone();
    let task = tokio::spawn(with_final_manifest_observer(observer, async move {
        build_index_for_publication_test(&mut building, first_options, prepared).await
    }));
    let observed_path = tokio::time::timeout(Duration::from_secs(10), entered)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        current.latest_version_id().await.unwrap(),
        version + u64::from(retry_cleanup)
    );
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    drop(resources);

    let snapshot = stats.snapshot();
    assert!(snapshot.dispatched_tasks > 0);
    assert!(snapshot.accounted_memory_bytes >= 1 << 20);
    assert_eq!(
        index_build_admission_stats().unwrap().granted_memory_bytes,
        grant
    );
    let queued = current.acquire_index_build_resources(options);
    tokio::pin!(queued);
    assert!(futures::poll!(&mut queued).is_pending());
    assert_eq!(index_build_admission_stats().unwrap().queued_builds, 1);
    release.send(()).unwrap();

    if retry_cleanup {
        let temp = tokio::time::timeout(Duration::from_secs(10), retry_entered)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(temp, observed_path);
        assert!(temp.is_file());
        wait_for(|| stats.snapshot().dispatched_tasks == 0).await;
        assert!(stats.snapshot().accounted_memory_bytes >= 1 << 20);
        assert_eq!(
            index_build_admission_stats().unwrap().granted_memory_bytes,
            grant
        );
        assert!(futures::poll!(&mut queued).is_pending());
        release_retry.send(()).unwrap();
    }
    let next = tokio::time::timeout(Duration::from_secs(10), &mut queued)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    drop(next);
    wait_for(|| {
        let snapshot = stats.snapshot();
        snapshot.dispatched_tasks == 0
            && snapshot.accounted_memory_bytes == 0
            && index_build_admission_stats().unwrap().granted_memory_bytes == 0
    })
    .await;

    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), version + 1);
    let final_manifest =
        lance_io::local::path_to_filesystem(&reopened.manifest_location().path).unwrap();
    if retry_cleanup {
        assert!(!observed_path.exists());
    } else {
        assert_eq!(observed_path, final_manifest);
    }
    let versions_after = files(uri, "_versions");
    assert_eq!(
        &versions_after - &versions,
        BTreeSet::from([final_manifest])
    );
    assert_eq!(read_sidecar(&reopened, uri).read_version, version);
    assert_row_found(&reopened, 3).await;
}

#[derive(Debug)]
struct ManagedPublicationHandler {
    base: StorePath,
    history_lists: AtomicUsize,
    manifest_resolutions: AtomicUsize,
}

#[async_trait::async_trait]
impl VersionTagResolver for ManagedPublicationHandler {
    fn table_identity(&self) -> (String, &[String], &StorePath) {
        ("local-test-catalog".into(), &[], &self.base)
    }

    fn versions_derived_from_storage(&self) -> bool {
        true
    }

    async fn resolve_version_tags(
        &self,
        _: &str,
        _: &Storage,
        _: &StorageRegistry,
        _: Option<&StorageParams>,
        _: &mut VersionTags,
    ) -> lance::Result<Vec<(String, ManifestLocation)>> {
        Ok(Vec::new())
    }
}

#[async_trait::async_trait]
impl CommitHandler for ManagedPublicationHandler {
    fn version_tag_resolver(&self) -> Option<&dyn VersionTagResolver> {
        Some(self)
    }

    fn is_manifest_write_once(&self) -> bool {
        true
    }

    fn supports_bounded_local_manifest_publication(&self) -> bool {
        true
    }

    fn list_manifest_locations_since<'a>(
        &self,
        base: &StorePath,
        storage: &'a Storage,
        since_version: u64,
    ) -> futures::stream::BoxStream<'a, lance::Result<ManifestLocation>> {
        self.history_lists.fetch_add(1, Ordering::Relaxed);
        RenameCommitHandler.list_manifest_locations_since(base, storage, since_version)
    }

    async fn resolve_latest_location(
        &self,
        base: &StorePath,
        storage: &Storage,
    ) -> lance::Result<ManifestLocation> {
        self.manifest_resolutions.fetch_add(1, Ordering::Relaxed);
        RenameCommitHandler
            .resolve_latest_location(base, storage)
            .await
    }

    async fn resolve_version_location(
        &self,
        base: &StorePath,
        version: u64,
        storage: &Storage,
    ) -> lance::Result<ManifestLocation> {
        self.manifest_resolutions.fetch_add(1, Ordering::Relaxed);
        RenameCommitHandler
            .resolve_version_location(base, version, storage)
            .await
    }

    async fn commit(
        &self,
        manifest: &mut Manifest,
        indices: Option<Vec<IndexMetadata>>,
        base: &StorePath,
        storage: &Storage,
        writer: ManifestWriter,
        scheme: ManifestNamingScheme,
        transaction: Option<Transaction>,
    ) -> std::result::Result<ManifestLocation, CommitError> {
        RenameCommitHandler
            .commit(
                manifest,
                indices,
                base,
                storage,
                writer,
                scheme,
                transaction,
            )
            .await
    }
}

#[tokio::test]
async fn bounded_publication_rejects_managed_history_before_reads_and_staging() {
    use lance_table::{
        format::ManifestBuildConfig,
        io::commit::CommitConfig,
        transaction::{Operation, TransactionBuilder},
    };
    use lance_table_runtime::commit::{CommitHooks, CommitTransactionOptions, commit_transaction};

    let dir = TempStrDir::default();
    let uri = dir.as_str();
    let mut writer = write_dataset(uri).await;
    let params = ScalarIndexParams::default();
    CreateIndexBuilder::new(&mut writer, &["id"], IndexType::BTree, &params)
        .await
        .unwrap();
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

    let handler = Arc::new(ManagedPublicationHandler {
        base: StorePath::from_absolute_path(uri).unwrap(),
        history_lists: AtomicUsize::new(0),
        manifest_resolutions: AtomicUsize::new(0),
    });
    let mut dataset = DatasetBuilder::from_uri(uri)
        .with_commit_handler(handler.clone())
        .load()
        .await
        .unwrap();
    handler.history_lists.store(0, Ordering::Relaxed);
    handler.manifest_resolutions.store(0, Ordering::Relaxed);
    let version = dataset.version_id();
    let indices = files(uri, "_indices");
    let transactions = files(uri, "_transactions");
    let versions = files(uri, "_versions");

    let error = CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Bitmap, &params)
        .with_index_build_options(bounded_options())
        .await
        .unwrap_err();
    assert_unsupported(error, "managed history");
    let error = dataset
        .optimize_indices(&OptimizeOptions::merge(1).with_index_build_options(bounded_options()))
        .await
        .unwrap_err();
    assert_unsupported(error, "managed history");

    // Exercise the runtime entry independently of the dataset's admission checks.
    let transaction = TransactionBuilder::new(
        version,
        Operation::CreateIndex {
            new_indices: vec![],
            removed_indices: vec![],
        },
    )
    .build();
    let build_config = ManifestBuildConfig::default();
    let commit_config = CommitConfig::default();
    let options = CommitTransactionOptions::new(
        &build_config,
        &commit_config,
        dataset.manifest_location().naming_scheme,
    )
    .with_checked_manifest(version);
    let error = commit_transaction(
        &dataset.table_view().to_table(),
        &Storage::local(),
        handler.as_ref(),
        &transaction,
        options,
        CommitHooks::default(),
    )
    .await
    .unwrap_err();
    assert_unsupported(error, "managed history");
    assert_eq!(handler.history_lists.load(Ordering::Relaxed), 0);
    assert_eq!(handler.manifest_resolutions.load(Ordering::Relaxed), 0);
    assert_eq!(dataset.version_id(), version);
    assert_eq!(Dataset::open(uri).await.unwrap().version_id(), version);
    assert_eq!(files(uri, "_indices"), indices);
    assert_eq!(files(uri, "_transactions"), transactions);
    assert_eq!(files(uri, "_versions"), versions);

    CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Bitmap, &params)
        .with_index_build_options(bounded_options())
        .execute_uncommitted()
        .await
        .unwrap();
    assert_eq!(handler.history_lists.load(Ordering::Relaxed), 0);

    CreateIndexBuilder::new(&mut dataset, &["text"], IndexType::Bitmap, &params)
        .await
        .unwrap();
    assert!(handler.history_lists.load(Ordering::Relaxed) > 0);
    let reopened = Dataset::open(uri).await.unwrap();
    assert_eq!(reopened.version_id(), version + 1);
    let indices = reopened.load_indices().await.unwrap();
    assert_eq!(indices.len(), 2);
    assert_row_found(&reopened, 3).await;
}

#[cfg(unix)]
async fn open_with_local_fsync(uri: &str) -> Dataset {
    DatasetBuilder::from_uri(uri)
        .with_storage_option("local_fsync", "true")
        .load()
        .await
        .unwrap()
}

#[cfg(unix)]
async fn removed_manifest_directory_releases_grant(grant: usize) {
    use lance_io::object_writer::{FinalManifestPhase, with_final_manifest_observer};
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    write_dataset(uri).await;
    let mut building = open_with_local_fsync(uri).await;
    let healthy_dir = TempStrDir::default();
    let healthy = write_dataset(healthy_dir.as_str()).await;

    let options = IndexBuildOptions {
        memory_limit_bytes: Some(grant),
        ..bounded_options()
    };
    let resources = building
        .acquire_index_build_resources(options.clone())
        .await
        .unwrap()
        .unwrap();
    let stats = resources.statistics();
    let (release, proceed) = std::sync::mpsc::channel();
    let (started, entered) = tokio::sync::oneshot::channel();
    let gate = Mutex::new(Some((started, proceed)));
    let cleanup_attempted = Arc::new(AtomicBool::new(false));
    let observed_cleanup = cleanup_attempted.clone();
    let observer = Arc::new(move |phase, path: &Path| {
        if phase == FinalManifestPhase::BeforeLink {
            let (started, proceed) = gate.lock().unwrap().take().unwrap();
            started.send(path.to_owned()).unwrap();
            let _ = proceed.recv();
        } else if phase == FinalManifestPhase::BeforeCleanupSync {
            observed_cleanup.store(true, Ordering::Release);
        }
        Ok(())
    });
    let prepared = resources.clone();
    let build_options = options.clone();
    let task = tokio::spawn(with_final_manifest_observer(observer, async move {
        build_index_for_publication_test(&mut building, build_options, prepared).await
    }));
    let manifest = tokio::time::timeout(Duration::from_secs(10), entered)
        .await
        .unwrap()
        .unwrap();
    let parent = manifest.parent().unwrap();
    std::fs::remove_dir_all(parent).unwrap();
    assert!(!parent.exists());

    let queued = healthy.acquire_index_build_resources(options);
    tokio::pin!(queued);
    assert!(futures::poll!(&mut queued).is_pending());
    assert_eq!(index_build_admission_stats().unwrap().queued_builds, 1);
    drop(resources);
    release.send(()).unwrap();
    assert!(task.await.unwrap().is_err());
    let next = tokio::time::timeout(Duration::from_secs(10), &mut queued)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(cleanup_attempted.load(Ordering::Acquire));
    assert!(!parent.exists());
    assert_eq!(stats.snapshot().accounted_memory_bytes, 0);
    drop(next);
    assert_eq!(
        index_build_admission_stats().unwrap().granted_memory_bytes,
        0
    );
}

#[cfg(unix)]
async fn post_link_sync_failure_preserves_durability_error(grant: usize) {
    use lance_io::object_writer::{
        FinalManifestPhase, manifest_durability_unconfirmed, with_final_manifest_observer,
    };
    let dir = TempStrDir::default();
    let uri = dir.as_str();
    write_dataset(uri).await;
    let mut building = open_with_local_fsync(uri).await;
    let version = building.version_id();
    let versions = files(uri, "_versions");

    let options = IndexBuildOptions {
        memory_limit_bytes: Some(grant),
        ..bounded_options()
    };
    let resources = building
        .acquire_index_build_resources(options.clone())
        .await
        .unwrap()
        .unwrap();
    let stats = resources.statistics();
    let (retry_ready, retry_entered) = tokio::sync::oneshot::channel();
    let (release_retry, retry_proceed) = std::sync::mpsc::channel();
    let retry = Mutex::new(Some((retry_ready, retry_proceed)));
    let cleanup_calls = AtomicUsize::new(0);
    let observer = Arc::new(move |phase, _: &Path| {
        match phase {
            FinalManifestPhase::BeforeFinalSync => {
                return Err(std::io::Error::other(
                    "injected final directory sync failure",
                ));
            }
            FinalManifestPhase::BeforeCleanupSync => {
                match cleanup_calls.fetch_add(1, Ordering::Relaxed) {
                    0 => {
                        return Err(std::io::Error::other(
                            "injected cleanup directory sync failure",
                        ));
                    }
                    1 => {
                        let (ready, proceed) = retry.lock().unwrap().take().unwrap();
                        ready.send(()).unwrap();
                        let _ = proceed.recv();
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        Ok(())
    });
    let error = with_final_manifest_observer(
        observer,
        build_index_for_publication_test(&mut building, options.clone(), resources),
    )
    .await
    .unwrap_err();
    assert!(manifest_durability_unconfirmed(&error), "{error}");
    assert!(
        error
            .to_string()
            .contains("injected final directory sync failure"),
        "{error}"
    );

    tokio::time::timeout(Duration::from_secs(10), retry_entered)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(stats.snapshot().dispatched_tasks, 0);
    assert!(stats.snapshot().accounted_memory_bytes > 0);
    assert_eq!(
        index_build_admission_stats().unwrap().granted_memory_bytes,
        grant
    );
    let mut reopened = open_with_local_fsync(uri).await;
    assert_eq!(reopened.version_id(), version + 1);
    let final_path =
        lance_io::local::path_to_filesystem(&reopened.manifest_location().path).unwrap();
    assert_eq!(
        &files(uri, "_versions") - &versions,
        BTreeSet::from([final_path])
    );
    assert_eq!(read_sidecar(&reopened, uri).read_version, version);
    assert_row_found(&reopened, 3).await;

    release_retry.send(()).unwrap();
    wait_for(|| {
        stats.snapshot().accounted_memory_bytes == 0
            && index_build_admission_stats().unwrap().granted_memory_bytes == 0
    })
    .await;
    assert!(!manifest_durability_unconfirmed(&error));
    let params = ScalarIndexParams::default();
    CreateIndexBuilder::new(&mut reopened, &["text"], IndexType::Bitmap, &params)
        .with_index_build_options(options)
        .await
        .unwrap();
    assert_eq!(reopened.version_id(), version + 2);
    assert_row_found(&Dataset::open(uri).await.unwrap(), 3).await;
}
