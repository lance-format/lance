// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt::{Display, Formatter};
use std::future::Future;
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Once};
use std::time::Duration;

use arrow_array::{Int32Array, RecordBatch};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt};
use lance_core::datatypes::LANCE_UNENFORCED_PRIMARY_KEY;
use lance_core::utils::address::RowAddress;
use lance_core::{Error, datatypes::Schema};
use lance_file::version::ConcreteFileVersion;
use lance_io::storage::Storage;
use lance_io::storage::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    PaginatedListOptions, PaginatedListResult, Path, PutMultipartOptions, PutOptions, PutPayload,
    PutResult, RenameOptions, Result as StorageResult, StorageBackend,
};
use lance_io::utils::testing::{DelayConfig, DelayedBackend, TestBackendWrapper};
use lance_namespace::models::{ListTableVersionsRequest, ListTableVersionsResponse, TableVersion};
use lance_table::format::{
    DETACHED_VERSION_MASK, DeletionFile, DeletionFileType, Fragment, IndexFile, IndexMetadata,
    Manifest, ManifestBuildConfig,
};
use lance_table::io::commit::external_manifest::ExternalManifestCommitHandler;
use lance_table::io::commit::{
    CommitConfig, CommitError, CommitHandler, ConditionalPutCommitHandler, ManifestLocation,
    ManifestNamingScheme, ManifestWriter, migrate_scheme_to_v2, write_manifest_file_to_path,
};
use lance_table::io::manifest::{read_manifest, read_manifest_indexes};
use lance_table::system_index::frag_reuse::{
    FragDigest, FragReuseGroup, FragReuseIndexDetails, FragReuseVersion,
};
use lance_table::transaction::action::{
    Action, AddClustering, AddField, AlterField, AssertIndexAbsent, CompositeOperation,
    ConfigUpdate, DropField, FieldRef, Ref, ReserveFragmentIds, SetDeletionFile,
    TombstoneFieldData, UserStep,
};
use lance_table::transaction::{Operation, Transaction, UpdateMap, translate_config_updates};
#[cfg(feature = "metrics")]
use metrics_util::debugging::{DebugValue, DebuggingRecorder};
use roaring::{RoaringBitmap, RoaringTreemap};
use uuid::Uuid;

use super::{CommitHooks, CommitTransactionOptions, commit_transaction, read_transaction_file};
use crate::namespace_manifest::LanceNamespaceExternalManifestStore;
use crate::test_util::{test_commit_table, write_file};
use crate::{CommitBuilder, CommitIndexHook, InsertBuilder, Table, WriteMode, WriteParams};
use publication::initial_batch;

async fn append_transaction(table: &Table, name: &str, values: &[i32]) -> Transaction {
    let a = Int32Array::from_iter_values(values.iter().copied());
    let b = Int32Array::from(vec![Some(0); values.len()]);
    let batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::from(table.schema())),
        vec![Arc::new(a), Arc::new(b)],
    )
    .unwrap();
    let file = write_file(
        &table.state.storage,
        &table.state.base,
        name,
        &batch,
        ConcreteFileVersion::V2_1,
    )
    .await;
    Transaction::new(
        table.version_id(),
        Operation::Append {
            fragments: vec![Fragment {
                files: vec![file],
                physical_rows: Some(values.len()),
                ..Fragment::new(0)
            }],
        },
        None,
    )
}

#[rstest::rstest]
#[tokio::test]
async fn test_catch_up_isolates_stores_with_matching_manifest_etags(
    #[values(false, true)] reuse_uuid: bool,
) {
    let first = test_commit_table(4, 2).await;
    let second = test_commit_table(4, 2).await;
    assert_eq!(first.state.uri, second.state.uri);
    assert!(!first.state.storage.same_backend(&second.state.storage));
    let create_index = async |table: Table, index: IndexMetadata| {
        CommitBuilder::new(Arc::new(table))
            .execute(Transaction::new(
                1,
                Operation::CreateIndex {
                    new_indices: vec![index],
                    removed_indices: vec![],
                },
                None,
            ))
            .await
            .unwrap()
    };
    let first_index = opaque_segment("idx", Some(RoaringBitmap::from_iter([0])));
    let second_index = opaque_segment("idx", Some(RoaringBitmap::from_iter([0])));
    let first = create_index(first, first_index.clone()).await;
    let mut second = create_index(second, second_index.clone()).await;
    let update_config = |key: &str| {
        Transaction::new(
            first.version_id(),
            Operation::UpdateConfig {
                config_updates: Some(translate_config_updates(
                    &HashMap::from([(key.to_owned(), "value".to_owned())]),
                    &[],
                )),
                table_metadata_updates: None,
                schema_metadata_updates: None,
                field_metadata_updates: Default::default(),
            },
            None,
        )
    };
    // The protobuf width of timestamp.nanos can change between commits.
    let clock = publication::fixed_clock();
    let first_transaction = update_config("other");
    let first_update = CommitBuilder::new(Arc::new(first.clone()))
        .execute_with_lifecycle(first_transaction.clone(), Some(&clock))
        .await
        .unwrap();
    let mut second_transaction = update_config("touch");
    if reuse_uuid {
        second_transaction.uuid.clone_from(&first_transaction.uuid);
    }
    let second_update = CommitBuilder::new(Arc::new(second.clone()))
        .execute_with_lifecycle(second_transaction.clone(), Some(&clock))
        .await
        .unwrap();
    let first_location = first_update.manifest_location();
    let second_location = second_update.manifest_location();
    assert_eq!(first_location.path, second_location.path);
    assert_eq!(first_location.size, second_location.size);
    assert_eq!(first_location.e_tag, second_location.e_tag);
    assert!(first_location.e_tag.is_some());

    // Share the caches after publication so B's catch-up starts cold against
    // the entries for A, while each handle stays bound to its own store.
    second.state.set_session(first.state.session.clone());
    let (latest, transactions) =
        super::load_and_sort_new_transactions(&second, super::TransactionReadSource::SessionCache)
            .await
            .unwrap();
    assert_eq!(transactions.len(), 1);
    assert_eq!(transactions[0].1.as_ref(), &second_transaction);
    assert_eq!(
        latest.read_transaction().await.unwrap().unwrap(),
        second_transaction
    );
    assert_eq!(
        latest.load_index_metadata().await.unwrap()[0].uuid,
        second_index.uuid
    );
    assert_eq!(
        first_update.read_transaction().await.unwrap().unwrap(),
        first_transaction
    );
    let (first_manifest, _) = first.latest_manifest().await.unwrap();
    assert_eq!(
        first_manifest.config.get("other").map(String::as_str),
        Some("value")
    );
    assert!(!first_manifest.config.contains_key("touch"));
    let first_latest = first
        .checkout_version(first_location.version)
        .await
        .unwrap();
    assert_eq!(
        first_latest.load_index_metadata().await.unwrap()[0].uuid,
        first_index.uuid
    );
    let key = crate::caches::ManifestKey {
        version: second_location.version,
        e_tag: second_location.e_tag.as_deref(),
    };
    let cached = second
        .state
        .metadata_cache
        .get_with_key(&key)
        .await
        .unwrap();
    assert!(cached.config.contains_key("other"));
    let (parent, _) =
        super::transactions::read_rebase_parent_manifest(&latest, second_location.version)
            .await
            .unwrap();
    assert_eq!(
        parent.config.get("touch").map(String::as_str),
        Some("value")
    );
    assert!(!parent.config.contains_key("other"));

    let result = super::check_versions_since_read(
        &second,
        &update_config("touch"),
        &ManifestBuildConfig::default(),
    )
    .await;
    assert!(matches!(result, Err(Error::IncompatibleTransaction { .. })));
}

#[derive(Clone, Copy, Debug)]
enum InjectedConflict {
    BeforeWrite,
    AfterWrite,
    MissingTableUuid,
    AfterWriteWithoutVerification,
    /// Report a write error and hide the manifest from verification to model
    /// a storage write that has yet to become visible.
    AfterWriteErrorHidden,
    AfterWriteConflictHidden,
}

#[derive(Debug)]
struct ConflictHandler {
    conflict: InjectedConflict,
    conflicts: u32,
    latency: Duration,
    attempts: AtomicU32,
    latest_resolutions: AtomicU32,
}

impl Default for ConflictHandler {
    fn default() -> Self {
        Self {
            conflict: InjectedConflict::BeforeWrite,
            conflicts: 1,
            latency: Duration::ZERO,
            attempts: AtomicU32::new(0),
            latest_resolutions: AtomicU32::new(0),
        }
    }
}

#[lance_derive::async_trait]
impl CommitHandler for ConflictHandler {
    fn is_version_not_found_definitive(&self) -> bool {
        true
    }

    async fn resolve_latest_location(
        &self,
        base_path: &Path,
        storage: &Storage,
    ) -> lance_core::Result<ManifestLocation> {
        self.latest_resolutions.fetch_add(1, Ordering::Relaxed);
        ConditionalPutCommitHandler
            .resolve_latest_location(base_path, storage)
            .await
    }

    async fn resolve_version_location(
        &self,
        base_path: &Path,
        version: u64,
        storage: &Storage,
    ) -> lance_core::Result<ManifestLocation> {
        if matches!(
            self.conflict,
            InjectedConflict::AfterWriteWithoutVerification
        ) && self.attempts.load(Ordering::Relaxed) > 0
        {
            return Err(Error::io("injected manifest verification read error"));
        }
        if matches!(
            self.conflict,
            InjectedConflict::AfterWriteErrorHidden | InjectedConflict::AfterWriteConflictHidden
        ) && self.attempts.load(Ordering::Relaxed) > 0
            && version & DETACHED_VERSION_MASK != 0
        {
            // Model a verification read that finishes before publication.
            return Err(Error::not_found(format!(
                "manifest for version {version} (injected)"
            )));
        }
        ConditionalPutCommitHandler
            .resolve_version_location(base_path, version, storage)
            .await
    }

    async fn commit(
        &self,
        manifest: &mut Manifest,
        indices: Option<Vec<IndexMetadata>>,
        base_path: &Path,
        storage: &Storage,
        manifest_writer: ManifestWriter,
        naming_scheme: ManifestNamingScheme,
        transaction: Option<lance_table::format::Transaction>,
    ) -> Result<ManifestLocation, CommitError> {
        let inject_conflict = self.attempts.fetch_add(1, Ordering::Relaxed) < self.conflicts;
        tokio::time::sleep(self.latency).await;
        if inject_conflict && matches!(self.conflict, InjectedConflict::BeforeWrite) {
            return Err(CommitError::CommitConflict);
        }
        if inject_conflict && matches!(self.conflict, InjectedConflict::MissingTableUuid) {
            manifest.table_uuid = None;
        }
        let location = ConditionalPutCommitHandler
            .commit(
                manifest,
                indices,
                base_path,
                storage,
                manifest_writer,
                naming_scheme,
                transaction,
            )
            .await?;
        if inject_conflict {
            return match self.conflict {
                // The write landed, but the caller saw a transport-style
                // failure whose outcome must be verified.
                InjectedConflict::AfterWriteErrorHidden => Err(CommitError::OtherError(Error::io(
                    "injected manifest write failure",
                ))),
                _ => Err(CommitError::CommitConflict),
            };
        }
        Ok(location)
    }
}

/// Publishes a rival append just before each of the first `losses` attempts, and
/// records the versions that are looked up one by one.
#[derive(Debug)]
struct OvertakenHandler {
    rival: Table,
    losses: usize,
    attempts: AtomicU32,
    looked_up: std::sync::Mutex<Vec<u64>>,
}

#[lance_derive::async_trait]
impl CommitHandler for OvertakenHandler {
    fn is_version_not_found_definitive(&self) -> bool {
        true
    }

    fn is_manifest_write_once(&self) -> bool {
        true
    }

    async fn resolve_version_location(
        &self,
        base_path: &Path,
        version: u64,
        storage: &Storage,
    ) -> lance_core::Result<ManifestLocation> {
        self.looked_up.lock().unwrap().push(version);
        ConditionalPutCommitHandler
            .resolve_version_location(base_path, version, storage)
            .await
    }

    async fn commit(
        &self,
        manifest: &mut Manifest,
        indices: Option<Vec<IndexMetadata>>,
        base_path: &Path,
        storage: &Storage,
        manifest_writer: ManifestWriter,
        naming_scheme: ManifestNamingScheme,
        transaction: Option<lance_table::format::Transaction>,
    ) -> Result<ManifestLocation, CommitError> {
        let attempt = self.attempts.fetch_add(1, Ordering::Relaxed);
        if (attempt as usize) < self.losses {
            let append = append_transaction(&self.rival, &format!("{attempt}.lance"), &[9]).await;
            CommitBuilder::new(Arc::new(self.rival.clone()))
                .execute(append)
                .await
                .unwrap();
        }
        ConditionalPutCommitHandler
            .commit(
                manifest,
                indices,
                base_path,
                storage,
                manifest_writer,
                naming_scheme,
                transaction,
            )
            .await
    }
}

/// A retry already holds the version its transaction was rebased on. Only the
/// winners of the lost races are looked up.
#[tokio::test]
async fn a_retried_row_change_does_not_reload_the_version_it_was_rebased_on() {
    let mut table = test_commit_table(4, 2).await;
    let handler = Arc::new(OvertakenHandler {
        rival: table.clone(),
        losses: 3,
        attempts: AtomicU32::new(0),
        looked_up: Default::default(),
    });
    table.state.commit_handler = handler.clone();
    let delete = Transaction::new(
        table.version_id(),
        Operation::Delete {
            updated_fragments: vec![],
            deleted_fragment_ids: vec![0],
            predicate: "true".into(),
        },
        None,
    );
    let committed = CommitBuilder::new(Arc::new(table))
        .execute(delete)
        .await
        .unwrap();
    assert_eq!(committed.version_id(), 5);
    assert_eq!(committed.count_fragments(), 4);
    assert_eq!(*handler.looked_up.lock().unwrap(), [2, 3, 4]);
}

/// Deleting the transaction file of a lost race is not part of the attempt, so a
/// slow delete does not stretch the backoff slots.
#[tokio::test(start_paused = true)]
async fn a_slow_cleanup_does_not_widen_the_backoff() {
    const DELETE: Duration = Duration::from_secs(1);
    const LOSSES: usize = 4;
    let table = test_commit_table(4, 2).await;
    let rival = table.clone();
    let mut table = table.with_backend_wrappers([Arc::new(TestBackendWrapper::new(|inner| {
        Arc::new(DelayedBackend::new(
            inner,
            DelayConfig {
                wait_delete_per_call: DELETE,
                ..Default::default()
            },
        )) as Arc<dyn StorageBackend>
    })) as _]);
    table.state.commit_handler = Arc::new(OvertakenHandler {
        rival,
        losses: LOSSES,
        attempts: AtomicU32::new(0),
        looked_up: Default::default(),
    });
    let staged = append_transaction(&table, "staged.lance", &[2]).await;
    let start = tokio::time::Instant::now();
    let committed = CommitBuilder::new(Arc::new(table))
        .execute(staged)
        .await
        .unwrap();
    // Each lost race spends DELETE on cleanup. With cleanup counted in the unit,
    // any slot other than the first would add at least another DELETE.
    assert!(start.elapsed() < DELETE * (LOSSES as u32 + 1));
    assert_eq!(committed.version_id(), LOSSES as u64 + 2);
}

const CONFLICT_LOG_CHILD: &str = "LANCE_MANIFEST_COMMIT_LOG_TEST_CHILD";
type ConflictLogs = Vec<(log::Level, String)>;

#[test]
fn manifest_commit_logs_in_isolated_process() {
    // The log facade's max level is process-wide. Even rejected targets may
    // evaluate their log arguments, so capture DEBUG in a dedicated child.
    let output = Command::new(std::env::current_exe().unwrap())
        .arg("commit::tests::standalone_manifest_")
        .env(CONFLICT_LOG_CHILD, "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stdout}\n{stderr}");
    assert!(stdout.contains("test result: ok. 6 passed;"), "{stdout}");
}

thread_local! {
    static CONFLICT_LOGS: RefCell<ConflictLogs> = const { RefCell::new(Vec::new()) };
}

struct ConflictLogger;

impl log::Log for ConflictLogger {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.target() == "lance::manifest_commit"
    }

    fn log(&self, record: &log::Record<'_>) {
        if self.enabled(record.metadata()) {
            CONFLICT_LOGS.with_borrow_mut(|logs| {
                logs.push((record.level(), record.args().to_string()));
            });
        }
    }

    fn flush(&self) {}
}

// These tests use Tokio's current-thread runtime. Logging scopes from
// parallel test cases stay on separate threads.
async fn capture_conflict_logs<T>(future: impl Future<Output = T>) -> (T, Option<ConflictLogs>) {
    if std::env::var_os(CONFLICT_LOG_CHILD).is_none() {
        return (future.await, None);
    }
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        log::set_logger(&ConflictLogger).unwrap();
        log::set_max_level(log::LevelFilter::Debug);
    });
    CONFLICT_LOGS.with_borrow_mut(Vec::clear);
    let result = future.await;
    (result, Some(CONFLICT_LOGS.take()))
}

fn assert_conflict_log(log: &(log::Level, String), level: log::Level, prefix: &str) {
    assert_eq!(log.0, level);
    let elapsed = log.1.strip_prefix(prefix).unwrap_or_else(|| {
        panic!("expected log prefix {prefix:?}, got {:?}", log.1);
    });
    assert!(
        elapsed.parse::<u128>().is_ok(),
        "invalid elapsed time: {log:?}"
    );
}

#[cfg(feature = "metrics")]
fn assert_manifest_retries(recorder: &DebuggingRecorder, expected: Option<(&str, f64)>) {
    let samples: Vec<_> = recorder
        .snapshotter()
        .snapshot()
        .into_vec()
        .into_iter()
        .filter(|(key, _, _, _)| key.key().name() == "lance_manifest_commit_retries")
        .collect();
    let Some((outcome, retries)) = expected else {
        assert!(samples.is_empty(), "{samples:?}");
        return;
    };
    let [(key, _, _, DebugValue::Histogram(values))] = samples.as_slice() else {
        panic!("expected one manifest retry histogram, got {samples:?}");
    };
    let labels: Vec<_> = key.key().labels().map(|l| (l.key(), l.value())).collect();
    assert_eq!(labels, [("outcome", outcome)]);
    assert_eq!(values.len(), 1);
    assert_eq!(values[0].into_inner(), retries);
}

/// Model a lazy backend with two keys per listing request.
#[derive(Debug)]
struct PagedManifestStore {
    inner: Arc<dyn StorageBackend>,
    pages: Arc<AtomicU32>,
}

impl Display for PagedManifestStore {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "PagedManifestStore")
    }
}

#[lance_derive::async_trait]
impl StorageBackend for PagedManifestStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> StorageResult<PutResult> {
        self.inner.put_opts(location, payload, options).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        options: PutMultipartOptions,
    ) -> StorageResult<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, options).await
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> StorageResult<GetResult> {
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[std::ops::Range<u64>],
    ) -> StorageResult<Vec<bytes::Bytes>> {
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, StorageResult<Path>>,
    ) -> BoxStream<'static, StorageResult<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, StorageResult<ObjectMeta>> {
        let pages = self.pages.clone();
        let is_manifest_listing = prefix.is_some_and(|path| path.filename() == Some("_versions"));
        self.inner
            .list(prefix)
            .chunks(2)
            .flat_map(move |page| {
                if is_manifest_listing {
                    pages.fetch_add(1, Ordering::Relaxed);
                }
                futures::stream::iter(page)
            })
            .boxed()
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, StorageResult<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        opts: PaginatedListOptions,
    ) -> StorageResult<PaginatedListResult> {
        self.inner.list_paginated(prefix, opts).await
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StorageResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> StorageResult<()> {
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(
        &self,
        from: &Path,
        to: &Path,
        options: RenameOptions,
    ) -> StorageResult<()> {
        self.inner.rename_opts(from, to, options).await
    }
}

async fn v1_manifest_history() -> Table {
    let mut table = test_commit_table(4, 2).await;
    let v1_path = ManifestNamingScheme::V1.manifest_path(&table.state.base, 1);
    table
        .state
        .storage
        .rename_if_not_exists(&table.state.manifest_location.path, &v1_path)
        .await
        .unwrap();
    table.state.manifest_location = table
        .state
        .commit_handler
        .resolve_latest_location(&table.state.base, &table.state.storage)
        .await
        .unwrap();
    for version in 2..=5 {
        let transaction = append_transaction(&table, &format!("{version}.lance"), &[1]).await;
        table = CommitBuilder::new(Arc::new(table))
            .execute(transaction)
            .await
            .unwrap();
    }
    table
}

#[rstest::rstest]
#[case::up_to_date(5, false)]
#[case::catch_up(4, false)]
#[case::conditional(5, true)]
#[tokio::test]
async fn standalone_v1_commit_lists_history_once(
    #[case] read_version: u64,
    #[case] is_conditional: bool,
) {
    let mut table = v1_manifest_history().await;
    let pages = Arc::new(AtomicU32::new(0));
    let store = Arc::make_mut(&mut table.state.storage);
    let pages_for_wrapper = pages.clone();
    store.apply_wrapper(&TestBackendWrapper::new(move |inner| {
        Arc::new(PagedManifestStore {
            inner,
            pages: pages_for_wrapper.clone(),
        })
    }));
    let table = table.checkout_version(read_version).await.unwrap();
    let transaction = append_transaction(&table, "staged.lance", &[9]).await;
    let store = &table.state.storage;
    store.io_stats_incremental();
    let build_config = ManifestBuildConfig::default();
    let commit_config = CommitConfig::default();
    let mut options =
        CommitTransactionOptions::new(&build_config, &commit_config, ManifestNamingScheme::V1);
    if is_conditional {
        options = options.with_expected_latest_version(read_version);
    }
    let (manifest, location) = commit_transaction(
        &table,
        &table.state.storage,
        table.state.commit_handler.as_ref(),
        &transaction,
        options,
        CommitHooks::default(),
    )
    .await
    .unwrap();

    assert_eq!(manifest.version, 6);
    assert_eq!(manifest.fragments.len(), 7);
    assert_eq!(location.naming_scheme, ManifestNamingScheme::V1);
    // Numbered V1 checkout lacks an ETag. Only catch-up needs a manifest read.
    let stats = store.io_stats_incremental();
    lance_io::assert_io_eq!(stats, read_iops, 1 + u64::from(read_version < 5));
    assert_eq!(
        pages.load(Ordering::Relaxed),
        3,
        "five V1 manifests need one scan of three pages"
    );
}

#[rstest::rstest]
#[case::missing_reader(false, false)]
#[case::conditional_missing_reader(true, false)]
#[case::conditional_write_override(true, true)]
#[tokio::test]
async fn standalone_managed_commit_checks_catalog_bindings(
    #[case] pinned: bool,
    #[case] managed_reader: bool,
) {
    #[derive(Debug)]
    struct Catalog(Option<TableVersion>);
    #[lance_derive::async_trait]
    impl lance_namespace::LanceNamespace for Catalog {
        fn namespace_id(&self) -> String {
            "test".into()
        }

        async fn list_table_versions(
            &self,
            _: ListTableVersionsRequest,
        ) -> lance_core::Result<ListTableVersionsResponse> {
            let version = self
                .0
                .clone()
                .ok_or_else(|| Error::io("write-side lookup failed"))?;
            Ok(ListTableVersionsResponse::new(vec![version]))
        }
    }

    let mut table = if managed_reader {
        v1_manifest_history().await
    } else {
        test_commit_table(2, 1).await
    };
    let handler = |version| ExternalManifestCommitHandler {
        external_manifest_store: Arc::new(LanceNamespaceExternalManifestStore::new(
            Arc::new(Catalog(version)),
            vec!["t".to_string()],
            table.state.base.clone(),
        )),
    };
    let writer = handler(None);
    let expected = if managed_reader {
        let head = table.manifest_location();
        table.state.commit_handler = Arc::new(handler(Some(TableVersion::new(
            head.version as i64,
            head.path.to_string(),
        ))));
        // A different writer must resolve its own V1 publication scheme.
        "write-side lookup failed"
    } else {
        "managed commit requires a catalog reader"
    };
    let transaction = append_transaction(&table, "extra.lance", &[3]).await;
    let build = ManifestBuildConfig::default();
    let config = CommitConfig::default();
    let mut options =
        CommitTransactionOptions::new(&build, &config, table.manifest_location().naming_scheme);
    options.expected_latest_version = pinned.then_some(table.version_id());
    let err = commit_transaction(
        &table,
        &table.state.storage,
        &writer,
        &transaction,
        options,
        CommitHooks::default(),
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains(expected), "{err}");
}

#[rstest::rstest]
#[case::same_bindings(true, true, 0)]
#[case::different_handler(false, true, 1)]
#[case::different_store(true, false, 1)]
#[tokio::test]
async fn standalone_migrated_commit_retains_v2_across_retries(
    #[case] same_handler: bool,
    #[case] same_store: bool,
    #[case] expected_resolutions: u32,
) {
    let mut table = v1_manifest_history().await;
    migrate_scheme_to_v2(&table.state.storage, &table.state.base)
        .await
        .unwrap();
    let handler = Arc::new(ConflictHandler::default());
    if same_handler {
        table.state.commit_handler = handler.clone();
    }
    let other_store = table.state.storage.as_ref().clone();
    let write_store = if same_store {
        table.state.storage.as_ref()
    } else {
        &other_store
    };
    let transaction = append_transaction(&table, "staged.lance", &[9]).await;
    let build_config = ManifestBuildConfig::default();
    let commit_config = CommitConfig {
        num_retries: 2,
        ..Default::default()
    };
    let (manifest, location) = commit_transaction(
        &table,
        write_store,
        handler.as_ref(),
        &transaction,
        CommitTransactionOptions::new(&build_config, &commit_config, ManifestNamingScheme::V1),
        CommitHooks::default(),
    )
    .await
    .unwrap();
    assert_eq!(manifest.version, 6);
    assert_eq!(location.naming_scheme, ManifestNamingScheme::V2);
    assert_eq!(handler.attempts.load(Ordering::Relaxed), 2);
    assert_eq!(
        handler.latest_resolutions.load(Ordering::Relaxed),
        expected_resolutions
    );
}

#[tokio::test]
async fn standalone_strict_overwrite_after_migration_with_pruned_history() {
    let latest = v1_manifest_history().await;
    let stale = latest.checkout_version(4).await.unwrap();
    migrate_scheme_to_v2(&latest.state.storage, &latest.state.base)
        .await
        .unwrap();
    latest
        .state
        .storage
        .delete(&ManifestNamingScheme::V2.manifest_path(&latest.state.base, 4))
        .await
        .unwrap();
    let transaction = Transaction::new(
        4,
        Operation::Overwrite {
            schema: stale.schema().clone(),
            fragments: stale.manifest.fragments.as_ref().clone(),
            config_upsert_values: None,
            initial_bases: None,
        },
        None,
    );
    let error = CommitBuilder::new(Arc::new(stale))
        .with_max_retries(0)
        .execute(transaction)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::CommitConflict { .. }), "{error}");
    assert!(error.to_string().contains("Failed to commit"), "{error}");
    assert!(
        !latest
            .state
            .storage
            .list(Some(&latest.state.base.clone().join("_versions")))
            .map_ok(|meta| ManifestLocation::try_from(meta).unwrap().naming_scheme)
            .try_any(|scheme| futures::future::ready(scheme == ManifestNamingScheme::V1))
            .await
            .unwrap()
    );
}

enum CommitCase {
    Append,
    Conditional,
    ConditionalUuidRemoved,
    ConditionalUuidAdded,
}

#[rstest::rstest]
#[case::same_version(1, 1, true, CommitCase::Append)]
#[case::rollback(2, 1, true, CommitCase::Append)]
#[case::rebase(1, 2, true, CommitCase::Append)]
#[case::v2_to_v1(1, 1, false, CommitCase::Append)]
#[case::conditional(1, 1, true, CommitCase::Conditional)]
#[case::uuid_removed(1, 1, true, CommitCase::ConditionalUuidRemoved)]
#[case::uuid_added(1, 1, true, CommitCase::ConditionalUuidAdded)]
#[tokio::test]
async fn stale_writer_cannot_commit_to_recreated_table(
    #[case] read_version: u64,
    #[case] replacement_version: u64,
    #[case] replacement_v2: bool,
    #[case] case: CommitCase,
) -> lance_core::Result<()> {
    let mut params = WriteParams {
        mode: WriteMode::Append,
        enable_table_uuid: !matches!(case, CommitCase::ConditionalUuidAdded),
        session: Some(Arc::default()),
        ..Default::default()
    };
    let create = async |version, params: &WriteParams| -> lance_core::Result<Table> {
        let insert = InsertBuilder::new("memory://").with_params(params);
        let mut table = insert.execute(vec![initial_batch(1)]).await?;
        if version == 2 {
            table = insert.execute(vec![initial_batch(2)]).await?;
        }
        Ok(table)
    };
    let stale = create(read_version, &params).await?;
    assert_eq!(stale.version_id(), read_version);
    let transaction = InsertBuilder::new("memory://")
        .with_params(&params)
        .execute_uncommitted(vec![initial_batch(3)])
        .await?;
    let store = &stale.state.storage;
    store.remove_dir_all(stale.state.base.clone()).await?;
    params.enable_table_uuid = !matches!(case, CommitCase::ConditionalUuidRemoved);
    params.enable_v2_manifest_paths = replacement_v2;
    let replacement = create(replacement_version, &params).await?;
    assert_ne!(stale.manifest.table_uuid, replacement.manifest.table_uuid);
    let mut commit = CommitBuilder::new(Arc::new(stale));
    if !matches!(case, CommitCase::Append) {
        commit = commit.with_expected_latest_version(read_version);
    }
    let error = commit.execute(transaction).await.unwrap_err();
    let both_enabled = matches!(case, CommitCase::Append | CommitCase::Conditional);
    if replacement_version < read_version || !replacement_v2 || !both_enabled {
        assert!(matches!(error, Error::RefConflict { .. }), "{error}");
    } else {
        assert!(
            matches!(&error, Error::DatasetNotFound { path, .. } if path == replacement.uri()),
            "{error}"
        );
    }
    assert!(error.to_string().contains("table identity"), "{error}");
    assert_eq!(replacement.latest_version_id().await?, replacement_version);
    Ok(())
}

#[rstest::rstest]
#[tokio::test]
async fn append_rereads_manifest_only_on_etag_change(
    #[values(false, true)] rewrite: bool,
) -> lance_core::Result<()> {
    let params = WriteParams {
        mode: WriteMode::Append,
        enable_table_uuid: true,
        session: Some(Arc::default()),
        ..Default::default()
    };
    let insert = InsertBuilder::new("memory://").with_params(&params);
    let table = insert.execute(vec![initial_batch(1)]).await?;
    let transaction = insert.execute_uncommitted(vec![initial_batch(2)]).await?;
    let store = table.state.storage.clone();
    if rewrite {
        let mut head = table.manifest.as_ref().clone();
        let path = &table.manifest_location().path;
        write_manifest_file_to_path(&store, &mut head, None, path, None).await?;
    }

    store.io_stats_incremental();
    let commit = CommitBuilder::new(Arc::new(table));
    commit.execute(transaction).await?;
    let stats = store.io_stats_incremental();
    let lists = stats.requests.iter().filter(|r| r.method == "list").count();
    assert_eq!(lists, 1);
    lance_io::assert_io_eq!(stats, read_iops, 1 + u64::from(rewrite));
    Ok(())
}

#[tokio::test]
async fn standalone_manifest_conflict_rebase_and_retry() {
    let initial = test_commit_table(2, 1).await;
    let staged = append_transaction(&initial, "staged.lance", &[3, 4]).await;
    let concurrent = append_transaction(&initial, "concurrent.lance", &[2]).await;
    let competing = CommitBuilder::new(Arc::new(initial.clone()))
        .execute(concurrent)
        .await
        .unwrap();
    assert_eq!(competing.version_id(), 2);

    let handler = Arc::new(ConflictHandler {
        conflicts: 2,
        ..Default::default()
    });
    #[cfg(feature = "metrics")]
    let recorder = DebuggingRecorder::new();
    #[cfg(feature = "metrics")]
    let _guard = metrics::set_default_local_recorder(&recorder);
    let (result, logs) = capture_conflict_logs(
        CommitBuilder::new(Arc::new(initial.clone()))
            .with_commit_handler(handler.clone())
            .with_max_retries(2)
            .execute(staged.clone()),
    )
    .await;
    let committed = result.unwrap();
    assert_eq!(handler.attempts.load(Ordering::Relaxed), 3);
    #[cfg(feature = "metrics")]
    assert_manifest_retries(&recorder, Some(("success", 2.0)));
    assert_eq!(committed.version_id(), 3);
    assert_eq!(initial.version_id(), 1);
    let reopened = crate::TableBuilder::from_uri(initial.uri())
        .with_session(initial.session())
        .load()
        .await
        .unwrap();
    assert_eq!(reopened.version_id(), 3);
    assert_eq!(reopened.count_fragments(), 3);
    assert_eq!(reopened.count_rows().await.unwrap(), 5);
    let stored = reopened
        .read_version_transaction(3)
        .await
        .unwrap()
        .transaction
        .unwrap();
    assert_eq!(stored.uuid, staged.uuid);
    let actual = reopened
        .take(
            &[0, 1, 2, 3, 4],
            &reopened.schema().project(&["a"]).unwrap(),
        )
        .await
        .unwrap();
    let actual = actual["a"].as_any().downcast_ref::<Int32Array>().unwrap();
    assert_eq!(actual, &Int32Array::from(vec![0, 1, 2, 3, 4]));
    if let Some(logs) = logs {
        assert_eq!(logs.len(), 2, "{logs:?}");
        assert_conflict_log(
            &logs[0],
            log::Level::Debug,
            "Manifest commit conflict retry attempts=1 versions_advanced=1 elapsed_ms=",
        );
        assert_conflict_log(
            &logs[1],
            log::Level::Debug,
            "Manifest commit conflict retry attempts=2 versions_advanced=1 elapsed_ms=",
        );
    }
}

#[rstest::rstest]
#[case::attempt_limit(false)]
#[case::timeout(true)]
#[tokio::test]
async fn standalone_manifest_conflict_retry_exhaustion(#[case] timeout: bool) {
    let initial = Arc::new(test_commit_table(2, 1).await);
    let staged = append_transaction(&initial, "staged.lance", &[2]).await;
    let handler = Arc::new(ConflictHandler {
        // Exhaust the full budget of `with_max_retries(2) + 1` attempts so the
        // resubmission still runs out of retries rather than succeeding.
        conflicts: 3,
        ..Default::default()
    });
    let builder = CommitBuilder::new(initial.clone())
        .with_commit_handler(handler.clone())
        .with_max_retries(2)
        .with_retry_timeout(if timeout {
            Duration::ZERO
        } else {
            Duration::from_secs(30)
        });
    #[cfg(feature = "metrics")]
    let recorder = DebuggingRecorder::new();
    #[cfg(feature = "metrics")]
    let _guard = metrics::set_default_local_recorder(&recorder);
    let (result, logs) = capture_conflict_logs(builder.execute(staged)).await;
    let error = result.unwrap_err();

    #[cfg(feature = "metrics")]
    assert_manifest_retries(
        &recorder,
        Some(if timeout {
            ("timeout", 0.0)
        } else {
            ("attempt_limit", 2.0)
        }),
    );
    assert_eq!(initial.latest_version_id().await.unwrap(), 1);
    assert_eq!(initial.count_rows().await.unwrap(), 2);
    if timeout {
        assert!(
            matches!(error, Error::TooMuchWriteContention { .. }),
            "{error}"
        );
        assert!(
            error
                .to_string()
                .contains("Attempted 1 times, but failed on retry_timeout of 0.000 seconds"),
            "{error}"
        );
        assert_eq!(handler.attempts.load(Ordering::Relaxed), 1);
        if let Some(logs) = logs {
            assert_eq!(logs.len(), 1, "{logs:?}");
            assert_conflict_log(
                &logs[0],
                log::Level::Info,
                "Manifest commit conflict retries exhausted reason=timeout attempts=1 versions_advanced=0 elapsed_ms=",
            );
        }
    } else {
        assert!(
            matches!(error, Error::CommitConflict { version: 2, .. }),
            "{error}"
        );
        assert!(error.to_string().contains("after 2 retries"), "{error}");
        assert_eq!(handler.attempts.load(Ordering::Relaxed), 3);
        if let Some(logs) = logs {
            assert_eq!(logs.len(), 3, "{logs:?}");
            assert_conflict_log(
                &logs[0],
                log::Level::Debug,
                "Manifest commit conflict retry attempts=1 versions_advanced=0 elapsed_ms=",
            );
            assert_conflict_log(
                &logs[1],
                log::Level::Debug,
                "Manifest commit conflict retry attempts=2 versions_advanced=0 elapsed_ms=",
            );
            assert_conflict_log(
                &logs[2],
                log::Level::Info,
                "Manifest commit conflict retries exhausted reason=attempt_limit attempts=3 versions_advanced=0 elapsed_ms=",
            );
        }
    }
}

// `num_retries` promises retries after the first attempt (the builder doc and
// the sibling `execute_with_retry_and_stages` loop both read it that way), so
// `with_max_retries(n)` buys n+1 total attempts. These tests pin that budget on
// both commit loops. They are named so they stay outside the
// `standalone_manifest_` child-process subset of
// `manifest_commit_logs_in_isolated_process`.

/// One injected conflict then `with_max_retries(1)` must leave exactly one
/// retry: the commit succeeds on the second attempt.
#[tokio::test]
async fn max_retries_buys_retries_after_the_first_attempt() {
    let initial = test_commit_table(2, 1).await;
    let staged = append_transaction(&initial, "staged.lance", &[2]).await;
    let handler = Arc::new(ConflictHandler::default());
    #[cfg(feature = "metrics")]
    let recorder = DebuggingRecorder::new();
    #[cfg(feature = "metrics")]
    let _guard = metrics::set_default_local_recorder(&recorder);
    let committed = CommitBuilder::new(Arc::new(initial.clone()))
        .with_commit_handler(handler.clone())
        .with_max_retries(1)
        .execute(staged)
        .await
        .unwrap();
    assert_eq!(handler.attempts.load(Ordering::Relaxed), 2);
    #[cfg(feature = "metrics")]
    assert_manifest_retries(&recorder, Some(("success", 1.0)));
    assert_eq!(committed.version_id(), 2);
    assert_eq!(committed.count_fragments(), 2);
}

/// On a slow store the default retries must also fit into the default time: a
/// commit that loses every race but the last one still lands.
#[tokio::test(start_paused = true)]
async fn default_retries_fit_into_the_default_timeout() {
    let initial = test_commit_table(2, 1).await;
    let staged = append_transaction(&initial, "staged.lance", &[2]).await;
    let retries = CommitConfig::default().num_retries;
    let handler = Arc::new(ConflictHandler {
        conflicts: retries,
        latency: Duration::from_millis(100),
        ..Default::default()
    });
    let committed = CommitBuilder::new(Arc::new(initial))
        .with_commit_handler(handler.clone())
        .execute(staged)
        .await
        .unwrap();
    assert_eq!(handler.attempts.load(Ordering::Relaxed), retries + 1);
    assert_eq!(committed.count_fragments(), 2);
}

/// `num_retries == 0` keeps its strict one-attempt behavior: a single attempt,
/// zero retries, and the exhaustion message reports zero retries performed.
#[rstest::rstest]
#[case::attached(false, 2)]
#[case::detached(true, 0)]
#[tokio::test]
async fn zero_retries_makes_a_single_attempt(#[case] detached: bool, #[case] version: u64) {
    let initial = test_commit_table(2, 1).await;
    let staged = append_transaction(&initial, "staged.lance", &[2]).await;
    let handler = Arc::new(ConflictHandler {
        conflicts: u32::MAX,
        ..Default::default()
    });
    #[cfg(feature = "metrics")]
    let recorder = DebuggingRecorder::new();
    #[cfg(feature = "metrics")]
    let _guard = metrics::set_default_local_recorder(&recorder);
    let error = CommitBuilder::new(Arc::new(initial.clone()))
        .with_detached(detached)
        .with_commit_handler(handler.clone())
        .with_max_retries(0)
        .with_retry_timeout(Duration::ZERO)
        .execute(staged)
        .await
        .unwrap_err();
    assert!(
        matches!(error, Error::CommitConflict { version: actual, .. } if actual == version),
        "{error}"
    );
    assert!(error.to_string().contains("after 0 retries"), "{error}");
    assert_eq!(handler.attempts.load(Ordering::Relaxed), 1);
    #[cfg(feature = "metrics")]
    assert_manifest_retries(&recorder, (!detached).then_some(("attempt_limit", 0.0)));
}

/// The detached loop's random-version collision retry shares the
/// `num_retries` knob and must buy the same n+1 attempts: one injected
/// conflict then one retry commits.
#[tokio::test]
async fn detached_num_retries_buys_retries_after_the_first_attempt() {
    let initial = test_commit_table(2, 1).await;
    let staged = append_transaction(&initial, "staged.lance", &[2]).await;
    let handler = Arc::new(ConflictHandler::default());
    let committed = CommitBuilder::new(Arc::new(initial.clone()))
        .with_detached(true)
        .with_commit_handler(handler.clone())
        .with_max_retries(1)
        .execute(staged)
        .await
        .unwrap();
    assert_eq!(handler.attempts.load(Ordering::Relaxed), 2);
    assert_eq!(committed.count_fragments(), 2);
}

/// Even with zero retries a detached commit still makes its single first
/// attempt instead of failing before trying.
#[tokio::test]
async fn detached_zero_retries_makes_a_single_attempt() {
    let initial = test_commit_table(2, 1).await;
    let staged = append_transaction(&initial, "staged.lance", &[2]).await;
    let handler = Arc::new(ConflictHandler {
        conflicts: 0,
        ..Default::default()
    });
    let committed = CommitBuilder::new(Arc::new(initial.clone()))
        .with_detached(true)
        .with_commit_handler(handler.clone())
        .with_max_retries(0)
        .execute(staged)
        .await
        .unwrap();
    assert_eq!(handler.attempts.load(Ordering::Relaxed), 1);
    assert_eq!(committed.count_fragments(), 2);
}

#[rstest::rstest]
#[case::uncontended(InjectedConflict::BeforeWrite, 0)]
#[case::verified(InjectedConflict::AfterWrite, 1)]
#[case::unverifiable(InjectedConflict::AfterWriteWithoutVerification, 1)]
#[tokio::test]
async fn standalone_manifest_commit_emits_no_conflict_retry_without_retry_decision(
    #[case] conflict: InjectedConflict,
    #[case] conflicts: u32,
) {
    let initial = test_commit_table(2, 1).await;
    let staged = append_transaction(&initial, "staged.lance", &[2]).await;
    let uuid = staged.uuid.clone();
    let handler = Arc::new(ConflictHandler {
        conflict,
        conflicts,
        ..Default::default()
    });
    #[cfg(feature = "metrics")]
    let recorder = DebuggingRecorder::new();
    #[cfg(feature = "metrics")]
    let _guard = metrics::set_default_local_recorder(&recorder);
    let (result, logs) = capture_conflict_logs(
        CommitBuilder::new(Arc::new(initial.clone()))
            .with_commit_handler(handler.clone())
            .with_max_retries(2)
            .execute(staged),
    )
    .await;

    #[cfg(feature = "metrics")]
    assert_manifest_retries(
        &recorder,
        Some((if result.is_ok() { "success" } else { "error" }, 0.0)),
    );
    if matches!(conflict, InjectedConflict::AfterWriteWithoutVerification) {
        let error = result.unwrap_err();
        assert!(error.is_commit_status_unknown(), "{error}");
        assert!(
            error
                .to_string()
                .contains("could not be read back for verification"),
            "{error}"
        );
    } else {
        assert_eq!(result.unwrap().version_id(), 2);
    }
    assert_eq!(handler.attempts.load(Ordering::Relaxed), 1);
    if let Some(logs) = logs {
        assert!(logs.is_empty(), "{logs:?}");
    }

    let reopened = crate::TableBuilder::from_uri(initial.uri())
        .with_session(initial.session())
        .load()
        .await
        .unwrap();
    assert_eq!(reopened.version_id(), 2);
    assert_eq!(reopened.count_rows().await.unwrap(), 3);
    let actual = reopened
        .take(&[0, 1, 2], &reopened.schema().project(&["a"]).unwrap())
        .await
        .unwrap();
    let actual = actual["a"].as_any().downcast_ref::<Int32Array>().unwrap();
    assert_eq!(actual, &Int32Array::from(vec![0, 1, 2]));
    let txn_file = reopened
        .transactions_dir()
        .join(reopened.manifest.transaction_file.as_deref().unwrap());
    assert!(reopened.state.storage.exists(&txn_file).await.unwrap());
    assert_eq!(
        reopened
            .read_version_transaction(2)
            .await
            .unwrap()
            .transaction
            .unwrap()
            .uuid,
        uuid
    );
}

#[tokio::test]
async fn standalone_conflicting_overwrite_leaves_winner() {
    let initial = Arc::new(test_commit_table(4, 2).await);
    let make_overwrite = || {
        Transaction::new(
            1,
            Operation::Overwrite {
                schema: initial.schema().clone(),
                fragments: Vec::new(),
                config_upsert_values: None,
                initial_bases: None,
            },
            None,
        )
    };
    let winner = make_overwrite();
    let latest = CommitBuilder::new(initial.clone())
        .execute(winner.clone())
        .await
        .unwrap();
    let error = CommitBuilder::new(initial.clone())
        .execute(make_overwrite())
        .await
        .unwrap_err();
    assert!(
        matches!(error, Error::RetryableCommitConflict { .. }),
        "{error}"
    );
    assert!(error.to_string().contains("Overwrite"), "{error}");
    assert_eq!(latest.latest_version_id().await.unwrap(), 2);
    assert_eq!(
        latest
            .read_version_transaction(2)
            .await
            .unwrap()
            .transaction
            .unwrap()
            .uuid,
        winner.uuid,
    );
}

/// A committed transaction can be submitted again, e.g. a retry after an
/// ambiguous timeout. If that attempt fails, its cleanup must not delete the
/// transaction file the committed version references.
#[tokio::test]
async fn failed_resubmission_keeps_committed_transaction_file() {
    let initial = test_commit_table(2, 1).await;
    let staged = append_transaction(&initial, "staged.lance", &[3, 4]).await;
    let committed = CommitBuilder::new(Arc::new(initial.clone()))
        .execute(staged.clone())
        .await
        .unwrap();
    let transaction_file = committed
        .transactions_dir()
        .join(committed.manifest.transaction_file.as_deref().unwrap());
    let storage = &committed.state.storage;
    assert!(storage.exists(&transaction_file).await.unwrap());

    let error = CommitBuilder::new(Arc::new(committed.clone()))
        .with_commit_handler(Arc::new(ConflictHandler {
            // Conflict on every attempt of the `with_max_retries(1) + 1`
            // budget so the resubmission still loses after its one retry.
            conflicts: 2,
            ..Default::default()
        }))
        .with_max_retries(1)
        .execute(staged)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::CommitConflict { .. }), "{error:?}");
    assert_eq!(
        committed.latest_version_id().await.unwrap(),
        committed.version_id()
    );
    assert!(storage.exists(&transaction_file).await.unwrap());
}

/// A transaction file is only written once every check on the attempt has
/// passed, so a refused commit leaves nothing in `_transactions`.
#[tokio::test]
async fn refused_commit_writes_no_transaction_file() {
    let table = test_commit_table(2, 1).await;
    let storage = &table.state.storage;
    let transactions_before = storage.read_dir(table.transactions_dir()).await.unwrap();
    let transaction = append_transaction(&table, "refused.lance", &[3]).await;

    // The table was not created with stable row ids, so the manifest build
    // refuses the commit.
    let build_config = ManifestBuildConfig::default().with_use_stable_row_ids(true);
    let commit_config = CommitConfig::default();
    let error = commit_transaction(
        &table,
        storage,
        table.state.commit_handler.as_ref(),
        &transaction,
        CommitTransactionOptions::new(
            &build_config,
            &commit_config,
            table.manifest_location().naming_scheme,
        ),
        CommitHooks::default(),
    )
    .await
    .unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");

    assert_eq!(
        storage.read_dir(table.transactions_dir()).await.unwrap(),
        transactions_before
    );
    assert_eq!(table.latest_version_id().await.unwrap(), table.version_id());
}

/// The same check against a transaction too large to inline, where the
/// committed version can only be read back through its transaction file.
/// Detached commits write one too, and a stale writer catching up reads it.
#[rstest::rstest]
#[case::attached(false)]
#[case::detached(true)]
#[tokio::test]
async fn failed_resubmission_keeps_spilled_transaction(#[case] is_detached: bool) {
    let initial = test_commit_table(4, 2).await;
    let mut staged = append_transaction(&initial, "staged.lance", &[4]).await;
    // Force reads to use the external file rather than the inline transaction.
    staged.transaction_properties = Some(Arc::new(HashMap::from([(
        "payload".into(),
        "x".repeat(super::MAX_INLINE_TRANSACTION_BYTES + 1),
    )])));
    let committed = CommitBuilder::new(Arc::new(initial.clone()))
        .with_detached(is_detached)
        .execute(staged.clone())
        .await
        .unwrap();
    assert!(committed.manifest.transaction_section.is_none());
    assert_eq!(committed.count_fragments(), 3);
    let recorded = committed
        .state
        .read_transaction_from_storage(&committed.manifest, &committed.state.manifest_location)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(recorded.uuid, staged.uuid);

    // Inject a conflict on both attempts. The earlier committed version must
    // still be readable through its spilled transaction file.
    let handler = Arc::new(ConflictHandler {
        conflicts: 2,
        ..Default::default()
    });
    let destination = if is_detached { &initial } else { &committed };
    let error = CommitBuilder::new(Arc::new(destination.clone()))
        .with_detached(is_detached)
        .with_commit_handler(handler.clone())
        .with_max_retries(1)
        .execute(staged)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::CommitConflict { .. }), "{error}");
    assert!(error.to_string().contains("after 1 retries"), "{error}");
    assert_eq!(handler.attempts.load(Ordering::Relaxed), 2);
    assert_eq!(
        initial.latest_version_id().await.unwrap(),
        if is_detached {
            initial.version_id()
        } else {
            committed.version_id()
        }
    );
    assert_eq!(
        committed
            .state
            .read_transaction_from_storage(&committed.manifest, &committed.state.manifest_location)
            .await
            .unwrap()
            .unwrap(),
        recorded
    );
    if !is_detached {
        let (latest, transactions) =
            super::load_and_sort_new_transactions(&initial, super::TransactionReadSource::Storage)
                .await
                .unwrap();
        assert_eq!(latest.version_id(), committed.version_id());
        assert_eq!(transactions.len(), 1);
        assert_eq!(transactions[0].1.as_ref(), &recorded);
    }
}

#[derive(Default)]
struct FailDetachedRetryValidation {
    validations: AtomicU32,
}

#[lance_derive::async_trait]
impl CommitIndexHook for FailDetachedRetryValidation {
    fn usability_predicate(&self) -> fn(&IndexMetadata) -> bool {
        |_| false
    }

    async fn infer_legacy_details(&self, _table: &Table, _indices: &mut [IndexMetadata]) {}

    async fn recover_coverage(
        &self,
        _table: &Table,
        _index: &IndexMetadata,
    ) -> Result<RoaringBitmap, Error> {
        unreachable!("the detached append fixture has no indices")
    }

    async fn validate_new_segments(
        &self,
        _table: &Table,
        _operation: &Operation,
        _candidate: &Manifest,
        _indices: &[IndexMetadata],
    ) -> Result<(), Error> {
        if self.validations.fetch_add(1, Ordering::Relaxed) == 0 {
            Ok(())
        } else {
            Err(Error::io("injected retry index validation failure"))
        }
    }

    async fn supports_batch_remapping(
        &self,
        _table: &Table,
        _index: &IndexMetadata,
    ) -> Result<Option<bool>, Error> {
        Ok(None)
    }
}

/// A writer may finish publishing after the caller sees a failure and a
/// verification read finds no manifest. Its transaction record must survive
/// both an immediate return and a later failure during retry preparation.
#[rstest::rstest]
#[case::write_error(
    InjectedConflict::AfterWriteErrorHidden,
    "injected manifest write failure",
    1
)]
#[case::retry_validation(
    InjectedConflict::AfterWriteConflictHidden,
    "injected retry index validation failure",
    2
)]
#[tokio::test]
async fn detached_commit_absent_verification_keeps_transaction_file(
    #[case] conflict: InjectedConflict,
    #[case] expected_message: &str,
    #[case] expected_validations: u32,
) {
    let initial = test_commit_table(4, 2).await;
    let mut staged = append_transaction(&initial, "staged.lance", &[4]).await;
    // Force reads to use the external file rather than the inline transaction.
    staged.transaction_properties = Some(Arc::new(HashMap::from([(
        "payload".into(),
        "x".repeat(super::MAX_INLINE_TRANSACTION_BYTES + 1),
    )])));

    let handler = Arc::new(ConflictHandler {
        conflict,
        ..Default::default()
    });
    let index_hook = Arc::new(FailDetachedRetryValidation::default());
    let error = CommitBuilder::new(Arc::new(initial.clone()))
        .with_detached(true)
        .with_commit_handler(handler.clone())
        .with_index_hook(index_hook.clone())
        .execute(staged.clone())
        .await
        .unwrap_err();
    assert!(matches!(error, Error::IO { .. }), "{error}");
    assert!(error.to_string().contains(expected_message), "{error}");
    assert_eq!(handler.attempts.load(Ordering::Relaxed), 1);
    assert_eq!(
        index_hook.validations.load(Ordering::Relaxed),
        expected_validations
    );

    // The manifest landed at the attempt's random detached version and
    // references the transaction file by path. Detached manifests use the
    // `d{version}.manifest` naming, which ManifestLocation cannot parse.
    let versions = initial.state.base.clone().join("_versions");
    let landed: Vec<Path> = initial
        .state
        .storage
        .list(Some(&versions))
        .filter_map(|meta| async move {
            let meta = meta.ok()?;
            let filename = meta.location.filename()?;
            ManifestNamingScheme::parse_detached_version(filename).map(|_| meta.location)
        })
        .collect()
        .await;
    assert_eq!(landed.len(), 1, "the attempt's manifest must have landed");
    let manifest = read_manifest(&initial.state.storage, &landed[0], None)
        .await
        .unwrap();
    let transaction_file = manifest
        .transaction_file
        .as_deref()
        .expect("spilled transaction must be referenced by the landed manifest");
    let transaction_path = initial.transactions_dir().join(transaction_file);
    assert!(
        initial
            .state
            .storage
            .exists(&transaction_path)
            .await
            .unwrap(),
        "the transaction file the landed manifest references must survive a non-definitive Absent outcome"
    );
    let recorded = read_transaction_file(
        &initial.state.storage,
        &initial.state.base,
        transaction_file,
    )
    .await
    .unwrap();
    assert_eq!(recorded.uuid, staged.uuid);
}

fn opaque_segment(name: &str, fragment_bitmap: Option<RoaringBitmap>) -> IndexMetadata {
    IndexMetadata {
        uuid: Uuid::new_v4(),
        name: name.to_string(),
        fields: vec![0],
        covering_fields: Vec::new(),
        dataset_version: 1,
        fragment_bitmap,
        index_details: Some(Arc::new(prost_types::Any {
            type_url: "type.example/OtherWriterIndex".into(),
            value: vec![0x91, 0xff, 1],
        })),
        index_version: 73,
        created_at: None,
        base_id: None,
        files: Some(vec![IndexFile {
            path: "opaque.bin".into(),
            size_bytes: 41,
            file_metadata_size_bytes: None,
        }]),
        clustering_id: None,
        metadata: HashMap::from([("writer".to_string(), "example".to_string())]),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    }
}

async fn read_stored_indices(table: &Table) -> Vec<IndexMetadata> {
    read_manifest_indexes(
        &table.state.storage,
        table.manifest_location(),
        table.manifest(),
    )
    .await
    .unwrap()
}

#[rstest::rstest]
#[case::without_fragment_reuse(false)]
#[case::with_v0_fragment_reuse(true)]
#[tokio::test]
async fn standalone_append_preserves_unknown_index_entries(#[case] has_v0_fri: bool) {
    let table = test_commit_table(4, 2).await;
    let indexed_fragment = if has_v0_fri { 7 } else { 0 };
    let unknown = opaque_segment(
        "opaque",
        Some(RoaringBitmap::from_iter([indexed_fragment, 1])),
    );
    let mut stored = vec![unknown.clone()];
    if has_v0_fri {
        let old_rows = RoaringTreemap::from_iter(
            (0..2).map(|offset| u64::from(RowAddress::new_from_parts(indexed_fragment, offset))),
        );
        let mut changed_row_addrs = Vec::new();
        old_rows.serialize_into(&mut changed_row_addrs).unwrap();
        let details = FragReuseIndexDetails {
            versions: vec![FragReuseVersion {
                dataset_version: 1,
                groups: vec![FragReuseGroup {
                    changed_row_addrs,
                    old_frags: vec![FragDigest {
                        id: u64::from(indexed_fragment),
                        physical_rows: 2,
                        num_deleted_rows: 0,
                    }],
                    new_frags: vec![FragDigest::from(&table.manifest().fragments[0])],
                }],
            }],
        };
        let mut fri = crate::frag_reuse::build_frag_reuse_index_metadata(
            &table,
            None,
            details,
            RoaringBitmap::from_iter([indexed_fragment, 0]),
        )
        .await
        .unwrap();
        // Manifest index timestamps have millisecond precision.
        fri.created_at = chrono::DateTime::from_timestamp_millis(1);
        stored.push(fri);
    }
    let indexed = CommitBuilder::new(Arc::new(table))
        .execute(Transaction::new(
            1,
            Operation::CreateIndex {
                new_indices: stored.clone(),
                removed_indices: vec![],
            },
            None,
        ))
        .await
        .unwrap();
    assert_eq!(read_stored_indices(&indexed).await, stored);
    let computed = super::load_all_indices(&indexed, None).await.unwrap();
    let computed = computed
        .iter()
        .find(|index| index.uuid == unknown.uuid)
        .unwrap();
    assert_eq!(
        computed.fragment_bitmap,
        Some(RoaringBitmap::from_iter([0, 1]))
    );
    assert_eq!(
        indexed.load_index_metadata().await.unwrap().as_ref(),
        &stored
    );

    let append = append_transaction(&indexed, "append.lance", &[4, 5]).await;
    let committed = CommitBuilder::new(Arc::new(indexed))
        .execute(append)
        .await
        .unwrap();
    assert_eq!(committed.version_id(), 3);
    assert_eq!(committed.count_rows().await.unwrap(), 6);
    assert_eq!(read_stored_indices(&committed).await, stored);
}

#[tokio::test]
async fn standalone_commit_does_not_cache_unreadable_index_timestamps() {
    let table = test_commit_table(4, 2).await;
    let valid = opaque_segment("valid", Some(RoaringBitmap::from_iter([0])));
    let mut invalid = opaque_segment("invalid", Some(RoaringBitmap::from_iter([1])));
    invalid.created_at = chrono::DateTime::from_timestamp_millis(-1);
    let committed = CommitBuilder::new(Arc::new(table))
        .execute(Transaction::new(
            1,
            Operation::CreateIndex {
                new_indices: vec![valid, invalid],
                removed_indices: vec![],
            },
            None,
        ))
        .await
        .unwrap();
    assert_eq!(committed.version_id(), 2);
    assert!(
        committed
            .index_cache()
            .get_with_key(&committed.index_metadata_key())
            .await
            .is_none()
    );
    let error = committed.load_index_metadata().await.unwrap_err();
    assert!(matches!(error, Error::CorruptFile { .. }));
    assert!(error.to_string().contains("invalid created_at timestamp"));
}

#[tokio::test]
async fn standalone_refuses_multisegment_vector_validation_without_index_hook() {
    let schema = ArrowSchema::new(vec![ArrowField::new(
        "vector",
        DataType::FixedSizeList(
            Arc::new(ArrowField::new("item", DataType::Float32, true)),
            2,
        ),
        true,
    )]);
    let table = CommitBuilder::new("memory://")
        .execute(Transaction::new(
            0,
            Operation::Overwrite {
                schema: Schema::try_from(&schema).unwrap(),
                fragments: vec![],
                config_upsert_values: None,
                initial_bases: None,
            },
            None,
        ))
        .await
        .unwrap();
    let version = table.version_id();
    let error = CommitBuilder::new(Arc::new(table.clone()))
        .execute(Transaction::new(
            version,
            Operation::CreateIndex {
                new_indices: vec![
                    opaque_segment("vector_index", Some(RoaringBitmap::new())),
                    opaque_segment("vector_index", Some(RoaringBitmap::new())),
                ],
                removed_indices: vec![],
            },
            None,
        ))
        .await
        .unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains("multiple segments of index 'vector_index'"),
        "{error}"
    );
    assert_eq!(table.latest_version_id().await.unwrap(), version);
}

/// What the cleaned-up version did before a stale index commit.
enum Hidden {
    CreatedIndex(&'static str),
    ProjectedTo(&'static str),
}

/// An index commit cannot see the transaction of a cleaned-up version. It is
/// refused when the index it creates changed there, or when the field it is
/// built on was dropped there, and lands otherwise.
#[rstest::rstest]
#[case::same_name_index_created(
    Hidden::CreatedIndex("by_a"),
    Some("indices it creates or removes")
)]
#[case::other_index_created(Hidden::CreatedIndex("other"), None)]
#[case::indexed_field_dropped(Hidden::ProjectedTo("b"), Some("schema changes"))]
#[case::other_field_dropped(Hidden::ProjectedTo("a"), None)]
#[tokio::test]
async fn index_commit_checks_what_a_cleaned_up_version_hides(
    #[case] hidden: Hidden,
    #[case] refusal: Option<&str>,
) {
    let read = test_commit_table(4, 2).await;
    let hidden = match hidden {
        Hidden::CreatedIndex(name) => Operation::CreateIndex {
            new_indices: vec![opaque_segment(name, Some(RoaringBitmap::from_iter([0, 1])))],
            removed_indices: vec![],
        },
        Hidden::ProjectedTo(column) => Operation::Project {
            schema: read.schema().project(&[column]).unwrap(),
            preserves_nullability: true,
        },
    };
    let hidden = CommitBuilder::new(Arc::new(read.clone()))
        .execute(Transaction::new_from_version(read.version_id(), hidden))
        .await
        .unwrap();
    let latest = CommitBuilder::new(Arc::new(hidden.clone()))
        .execute(Transaction::new_from_version(
            hidden.version_id(),
            Operation::ReserveFragments { num_fragments: 1 },
        ))
        .await
        .unwrap();
    read.state
        .storage
        .delete(&hidden.manifest_location().path)
        .await
        .unwrap();

    // The segment claims no coverage: without a commit index hook, coverage
    // cannot be verified across the missing version and is refused anyway.
    let segment = opaque_segment("by_a", None);
    let result = CommitBuilder::new(Arc::new(read.clone()))
        .execute(Transaction::new_from_version(
            read.version_id(),
            Operation::CreateIndex {
                new_indices: vec![segment.clone()],
                removed_indices: vec![],
            },
        ))
        .await;

    if let Some(reason) = refusal {
        let error = result.unwrap_err();
        assert!(
            matches!(error, Error::RetryableCommitConflict { .. }),
            "{error}"
        );
        let message = error.to_string();
        assert!(
            message.contains("were cleaned up") && message.contains(reason),
            "{message}"
        );
        assert_eq!(read.latest_version_id().await.unwrap(), latest.version_id());
    } else {
        let committed = result.unwrap();
        assert_eq!(committed.version_id(), latest.version_id() + 1);
        assert!(
            read_stored_indices(&committed)
                .await
                .iter()
                .any(|index| index.uuid == segment.uuid)
        );
    }
}

mod initial_history;
#[rstest::rstest]
#[case::attached(false)]
#[case::detached(true)]
#[tokio::test]
async fn failed_preparation_reclaims_only_its_transaction_file(#[case] detached: bool) {
    let initial = Arc::new(test_commit_table(2, 1).await);
    let transaction_files = || async {
        initial
            .state
            .storage
            .list(Some(&initial.transactions_dir()))
            .map_ok(|meta| meta.location)
            .try_collect::<std::collections::BTreeSet<_>>()
            .await
            .unwrap()
    };
    let files_before = transaction_files().await;

    // Restoring an unavailable version fails while preparing the manifest.
    // A detached commit has written its transaction file by then.
    let restore =
        Transaction::new_from_version(initial.version_id(), Operation::Restore { version: 999 });
    let error = CommitBuilder::new(initial.clone())
        .with_detached(detached)
        .execute(restore)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::NotFound { .. }), "{error}");
    assert!(error.to_string().contains("999"), "{error}");
    assert_eq!(transaction_files().await, files_before);
}

mod publication;
mod read_snapshot;

fn action_set(table: &Table, actions: Vec<Action>) -> Transaction {
    Transaction::new_from_version(
        table.version_id(),
        Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
            "step", actions,
        )])),
    )
}

#[rstest::rstest]
#[tokio::test]
async fn clustering_allocation_rejects_detached_commits(
    #[values(false, true)] is_already_active: bool,
) {
    let mut read = Arc::new(test_commit_table(4, 2).await);
    if is_already_active {
        let activate = action_set(
            &read,
            vec![Action::AddClustering(
                AddClustering::try_new(0, vec![FieldRef::Committed(0)], "provider".into(), 1)
                    .unwrap(),
            )],
        );
        read = Arc::new(
            CommitBuilder::new(read)
                .with_experimental_composite_operations(true)
                .execute(activate)
                .await
                .unwrap(),
        );
    }
    assert_eq!(
        read.manifest.uses_non_reusable_field_ids(),
        is_already_active
    );
    let pending = action_set(
        &read,
        vec![Action::AddClustering(
            AddClustering::try_new(0, vec![FieldRef::Committed(1)], "provider".into(), 1).unwrap(),
        )],
    );
    let files_before = read
        .state
        .storage
        .list(None)
        .map_ok(|object| object.location)
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let error = CommitBuilder::new(read.clone())
        .with_experimental_composite_operations(true)
        .with_detached(true)
        .execute(pending.clone())
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error
            .to_string()
            .contains("AddClustering cannot be committed detached"),
        "{error}"
    );
    assert_eq!(read.latest_version_id().await.unwrap(), read.version_id());
    let files_after = read
        .state
        .storage
        .list(None)
        .map_ok(|object| object.location)
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(files_after, files_before);

    let committed = CommitBuilder::new(read.clone())
        .with_experimental_composite_operations(true)
        .execute(pending)
        .await
        .unwrap();
    let definition = committed.manifest.clustering.last().unwrap();
    assert_eq!(definition.id, read.manifest.max_clustering_id + 1);
    assert_eq!(definition.columns, vec![1]);
}

#[rstest::rstest]
#[tokio::test]
async fn clustering_rejects_legacy_id_reuse_with_equal_endpoint_schemas(
    #[values(false, true)] named_operations: bool,
) {
    let read = Arc::new(test_commit_table(0, 0).await);
    assert!(!read.manifest.uses_non_reusable_field_ids());
    let drop_field = if named_operations {
        Transaction::new_from_version(
            read.version_id(),
            Operation::Project {
                schema: read.schema().project(&["a"]).unwrap(),
                preserves_nullability: true,
            },
        )
    } else {
        action_set(
            &read,
            vec![Action::DropField(DropField::new(FieldRef::Committed(1)))],
        )
    };
    let dropped = CommitBuilder::new(read.clone())
        .with_experimental_composite_operations(true)
        .execute(drop_field)
        .await
        .unwrap();
    let add_field = if named_operations {
        Transaction::new_from_version(
            dropped.version_id(),
            Operation::Merge {
                fragments: vec![],
                schema: read.schema().clone(),
                preserves_nullability: true,
            },
        )
    } else {
        action_set(
            &dropped,
            vec![Action::AddField(AddField::new(
                0,
                read.schema().field_by_id(1).unwrap().clone(),
            ))],
        )
    };
    let readded = CommitBuilder::new(Arc::new(dropped))
        .with_experimental_composite_operations(true)
        .execute(add_field)
        .await
        .unwrap();
    assert_eq!(read.schema(), readded.schema());
    let pending = action_set(
        &read,
        vec![Action::AddClustering(
            AddClustering::try_new(0, vec![FieldRef::Committed(1)], "provider".into(), 1).unwrap(),
        )],
    );
    let error = CommitBuilder::new(Arc::new(readded))
        .with_experimental_composite_operations(true)
        .execute(pending)
        .await
        .unwrap_err();
    assert!(
        matches!(error, Error::RetryableCommitConflict { version: 2, .. }),
        "{error:?}"
    );
    assert!(
        error.to_string().contains("across a schema change"),
        "{error}"
    );
    assert_eq!(read.latest_version_id().await.unwrap(), 3);
}

#[tokio::test]
async fn clustering_replays_legacy_keys_after_a_schema_free_commit() {
    let read = test_commit_table(0, 0).await;
    assert!(!read.manifest.uses_non_reusable_field_ids());
    let concurrent = action_set(
        &read,
        vec![Action::ReserveFragmentIds(ReserveFragmentIds::new(1))],
    );
    let pending = action_set(
        &read,
        vec![Action::AddClustering(
            AddClustering::try_new(0, vec![FieldRef::Committed(0)], "provider".into(), 1).unwrap(),
        )],
    );
    let committed = commit_after(read, concurrent, pending).await.unwrap();
    assert_eq!(committed.version_id(), 3);
    assert!(committed.manifest.uses_non_reusable_field_ids());
    assert_eq!(committed.manifest.clustering[0].columns, vec![0]);
}

/// Commit `theirs` on top of `read`, then `ours`, which read `read` too.
async fn commit_after(
    read: Table,
    theirs: Transaction,
    ours: Transaction,
) -> lance_core::Result<Table> {
    let read = Arc::new(read);
    CommitBuilder::new(read.clone())
        .with_experimental_composite_operations(true)
        .execute(theirs)
        .await
        .unwrap();
    CommitBuilder::new(read)
        .with_experimental_composite_operations(true)
        .execute(ours)
        .await
}

/// A table of `id` and a struct `s` of `children`, with no fragments, so no
/// column needs data. Field 1 is `s`; its children follow from field 2.
async fn nested_table(nullable: bool, children: &[&str]) -> Table {
    let children = children
        .iter()
        .map(|name| ArrowField::new(*name, DataType::Int32, nullable))
        .collect::<Vec<_>>();
    let arrow_schema = ArrowSchema::new(vec![
        ArrowField::new("id", DataType::Int32, false),
        ArrowField::new("s", DataType::Struct(children.into()), nullable),
    ]);
    CommitBuilder::new("memory://")
        .execute(Transaction::new(
            0,
            Operation::Overwrite {
                schema: Schema::try_from(&arrow_schema).unwrap(),
                fragments: vec![],
                config_upsert_values: None,
                initial_bases: None,
            },
            None,
        ))
        .await
        .unwrap()
}

fn declare_primary_key(field: i32) -> Action {
    Action::ConfigUpdate(ConfigUpdate::default().with_field_metadata(
        FieldRef::Committed(field),
        UpdateMap {
            update_entries: vec![(LANCE_UNENFORCED_PRIMARY_KEY, Some("true")).into()],
            replace: false,
        },
    ))
}

#[derive(Debug)]
enum RejectedBy {
    EmptiedStruct,
    NullableKeyParent,
}

/// Retryable whatever error the latest version raised: the shape check's
/// `InvalidInput` or the primary key check's `Error::Schema`.
#[rstest::rstest]
#[case::emptied_struct(RejectedBy::EmptiedStruct)]
#[case::nullable_key_parent(RejectedBy::NullableKeyParent)]
#[tokio::test]
async fn standalone_action_set_broken_by_a_concurrent_commit_is_retryable(
    #[case] rejected_by: RejectedBy,
) {
    let (read, theirs, ours, apply_error) = match rejected_by {
        RejectedBy::EmptiedStruct => {
            // Each drops one child of `s`; together they leave it with none.
            let read = nested_table(true, &["k1", "k2"]).await;
            let theirs = action_set(
                &read,
                vec![Action::DropField(DropField::new(FieldRef::Committed(2)))],
            );
            let ours = action_set(
                &read,
                vec![Action::DropField(DropField::new(FieldRef::Committed(3)))],
            );
            (read, theirs, ours, "but its type takes at least one child")
        }
        RejectedBy::NullableKeyParent => {
            // Each is valid alone: `k` keys the table, or `s` may be null.
            let read = nested_table(false, &["k"]).await;
            let theirs = action_set(
                &read,
                vec![Action::AlterField(
                    AlterField::new(FieldRef::Committed(1)).with_nullable(true),
                )],
            );
            let ours = action_set(&read, vec![declare_primary_key(2)]);
            (read, theirs, ours, "must not be nullable")
        }
    };

    let error = commit_after(read, theirs, ours).await.unwrap_err();

    assert!(
        matches!(error, Error::RetryableCommitConflict { version: 2, .. }),
        "{error:?}"
    );
    // Raised by applying the set, not by the conflict check before it.
    assert!(error.to_string().contains(apply_error), "{error}");
    assert!(
        error
            .to_string()
            .contains("with concurrent commits (version 2 step \"step\")"),
        "{error}"
    );
}

/// Ours is valid only at version 1, so replaying at version 2 or at the
/// handle's version 3 would report a rejection, not a conflict.
#[tokio::test]
async fn standalone_action_set_is_replayed_at_its_read_version_past_two_commits() {
    let read = Arc::new(nested_table(true, &["k1", "k2"]).await);
    let drop_child = |table: &Table, field| {
        action_set(
            table,
            vec![Action::DropField(DropField::new(FieldRef::Committed(
                field,
            )))],
        )
    };
    let ours = drop_child(&read, 3);
    let theirs = drop_child(&read, 2);
    let mut latest = Arc::new(
        CommitBuilder::new(read)
            .with_experimental_composite_operations(true)
            .execute(theirs)
            .await
            .unwrap(),
    );
    let unrelated = action_set(
        &latest,
        vec![Action::ConfigUpdate(ConfigUpdate::default().with_config(
            UpdateMap {
                update_entries: vec![("concurrent", Some("true")).into()],
                replace: false,
            },
        ))],
    );
    latest = Arc::new(
        CommitBuilder::new(latest)
            .with_experimental_composite_operations(true)
            .execute(unrelated)
            .await
            .unwrap(),
    );

    let error = CommitBuilder::new(latest)
        .with_experimental_composite_operations(true)
        .execute(ours)
        .await
        .unwrap_err();

    assert!(
        matches!(error, Error::RetryableCommitConflict { version: 3, .. }),
        "{error:?}"
    );
    assert!(
        error
            .to_string()
            .contains("with concurrent commits (version 2 step \"step\", version 3 step \"step\")"),
        "{error}"
    );
}

/// What a retryable conflict tells the user, without the error's wrapping.
fn conflict_message(error: &Error) -> String {
    match error {
        Error::RetryableCommitConflict { source, .. } => source.to_string(),
        other => panic!("expected a retryable conflict, got {other:?}"),
    }
}

fn deletion_file(id: u64) -> DeletionFile {
    DeletionFile {
        read_version: 1,
        id,
        file_type: DeletionFileType::Array,
        num_deleted_rows: Some(1),
        base_id: None,
        inline: None,
        path: None,
    }
}

/// A window conflict names the step that conflicts, the commit it conflicts
/// with, and what collided, in user terms.
#[tokio::test]
async fn standalone_window_conflict_names_the_step_and_the_commit() {
    let read = test_commit_table(4, 2).await;
    let mut fragment = read.manifest.fragments[0].clone();
    fragment.deletion_file = Some(deletion_file(1));
    let theirs = Transaction::new_from_version(
        read.version_id(),
        Operation::Delete {
            updated_fragments: vec![fragment],
            deleted_fragment_ids: vec![],
            predicate: "a = 0".into(),
        },
    );
    let ours = Transaction::new_from_version(
        read.version_id(),
        Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
            "delete rows where a = 1",
            vec![Action::SetDeletionFile(
                SetDeletionFile::try_new_unchecked(Ref::Committed(0), deletion_file(2), None, true)
                    .unwrap(),
            )],
        )])),
    );

    let error = commit_after(read, theirs, ours).await.unwrap_err();

    assert_eq!(
        conflict_message(&error),
        "Commit conflict with a concurrent Delete (version 2) in step \"delete rows where a = \
         1\": the deletion file of fragment 0 changed. Retry the operation."
    );
}

/// An action set the latest version rejects names the step being applied and
/// the commits since it read.
#[tokio::test]
async fn standalone_replay_conflict_names_the_step_and_the_commits() {
    let read = test_commit_table(4, 2).await;
    let add_c = || {
        Action::AddField(AddField::new(
            0,
            lance_core::datatypes::Field::try_from(ArrowField::new("c", DataType::Int32, true))
                .unwrap(),
        ))
    };
    let theirs = Transaction::new_from_version(
        read.version_id(),
        Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
            "add column 'c'",
            vec![add_c()],
        )])),
    );
    let ours = Transaction::new_from_version(
        read.version_id(),
        Operation::CompositeOperation(CompositeOperation::new(vec![
            UserStep::new(
                "tag the table",
                vec![Action::ConfigUpdate(ConfigUpdate::default().with_config(
                    UpdateMap {
                        update_entries: vec![("tag", Some("v1")).into()],
                        replace: false,
                    },
                ))],
            ),
            UserStep::new("", vec![add_c()]),
        ])),
    );

    let error = commit_after(read, theirs, ours).await.unwrap_err();

    assert_eq!(
        conflict_message(&error),
        "Commit conflict with concurrent commits (version 2 step \"add column 'c'\") in step 2: \
         AddField names a field \"c\", but field 2 already has that name at the same level; field \
         names are unique among siblings. Retry the operation."
    );
}

/// A step that became thousands of actions is still one step to the user:
/// the conflict names it, never the actions.
#[tokio::test]
async fn standalone_conflict_on_a_large_step_names_the_step_not_its_actions() {
    let read = test_commit_table(4, 2).await;
    let set_keys = |description: &str| {
        Transaction::new_from_version(
            read.version_id(),
            Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
                description,
                (0..10_000)
                    .map(|key| {
                        Action::ConfigUpdate(ConfigUpdate::default().with_config(UpdateMap {
                            update_entries: vec![(format!("key-{key}").as_str(), Some("v")).into()],
                            replace: false,
                        }))
                    })
                    .collect(),
            )])),
        )
    };
    let theirs = set_keys("import settings");
    let ours = set_keys("restore settings");

    let error = commit_after(read.clone(), theirs, ours).await.unwrap_err();

    let message = conflict_message(&error);
    assert!(
        message.starts_with(
            "Commit conflict with a concurrent step \"import settings\" (version 2) in step \
             \"restore settings\": config key 'key-"
        ),
        "{message}"
    );
    assert!(
        message.ends_with(" changed. Retry the operation."),
        "{message}"
    );
    assert!(!message.contains("ConfigUpdate"), "{message}");
    assert!(!message.contains("MapEntry"), "{message}");
    assert!(message.len() < 200, "{message}");
}

/// The cause is given only with the step it explains; steps that conflict
/// for other causes are counted.
#[tokio::test]
async fn standalone_conflict_counts_the_steps_its_cause_does_not_explain() {
    let read = test_commit_table(4, 2).await;
    let keys = ["a", "b", "c", "d", "e"];
    let set_key = |key: &str| {
        vec![Action::ConfigUpdate(ConfigUpdate::default().with_config(
            UpdateMap {
                update_entries: vec![(key, Some("v")).into()],
                replace: false,
            },
        ))]
    };
    let theirs = action_set(&read, keys.iter().flat_map(|key| set_key(key)).collect());
    let ours = Transaction::new_from_version(
        read.version_id(),
        Operation::CompositeOperation(CompositeOperation::new(
            keys.iter()
                .map(|key| UserStep::new(format!("set {key}"), set_key(key)))
                .collect(),
        )),
    );

    let error = commit_after(read, theirs, ours).await.unwrap_err();

    assert_eq!(
        conflict_message(&error),
        "Commit conflict with a concurrent step \"step\" (version 2) in step \"set a\": config \
         key 'a' changed. 4 other steps also conflict. Retry the operation."
    );
}

/// A named operation that loses to an action set names the action set's
/// step, not `CompositeOperation`.
#[tokio::test]
async fn standalone_named_operation_conflict_names_the_concurrent_step() {
    let read = test_commit_table(4, 2).await;
    let theirs = Transaction::new_from_version(
        read.version_id(),
        Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
            "add column 'c'",
            vec![Action::AddField(AddField::new(
                0,
                lance_core::datatypes::Field::try_from(ArrowField::new("c", DataType::Int32, true))
                    .unwrap(),
            ))],
        )])),
    );
    let ours = Transaction::new_from_version(
        read.version_id(),
        Operation::Project {
            schema: read.manifest.schema.clone(),
            preserves_nullability: true,
        },
    );

    let error = commit_after(read, theirs, ours).await.unwrap_err();

    assert_eq!(
        conflict_message(&error),
        "Commit conflict with a concurrent step \"add column 'c'\" (version 2) in this Project: \
         the schema changed. Retry the operation."
    );
}

/// A named operation is checked against an action set over the whole window,
/// so a key a later named commit changed is not blamed on the action set, and
/// a key nobody else changed lands.
#[rstest::rstest]
#[case::changed_by_the_named_commit(
    "k",
    Some(
        "Commit conflict with concurrent commits (versions 2–3) in this UpdateConfig: config key 'k' changed. Retry the operation."
    )
)]
#[case::changed_by_nobody("j", None)]
#[tokio::test]
async fn standalone_named_operation_over_a_mixed_window(
    #[case] named_key: &str,
    #[case] expected: Option<&str>,
) {
    let update_config = |table: &Table, key: &str| {
        Transaction::new_from_version(
            table.version_id(),
            Operation::UpdateConfig {
                config_updates: Some(translate_config_updates(
                    &HashMap::from([(key.to_owned(), "value".to_owned())]),
                    &[],
                )),
                table_metadata_updates: None,
                schema_metadata_updates: None,
                field_metadata_updates: Default::default(),
            },
        )
    };
    let read = Arc::new(test_commit_table(4, 2).await);
    let theirs = action_set(
        &read,
        vec![Action::ConfigUpdate(ConfigUpdate::default().with_config(
            UpdateMap {
                update_entries: vec![("a", Some("1")).into()],
                replace: false,
            },
        ))],
    );
    let after_theirs = CommitBuilder::new(read.clone())
        .with_experimental_composite_operations(true)
        .execute(theirs)
        .await
        .unwrap();
    CommitBuilder::new(Arc::new(after_theirs.clone()))
        .execute(update_config(&after_theirs, named_key))
        .await
        .unwrap();

    let result = CommitBuilder::new(read.clone())
        .with_experimental_composite_operations(true)
        .execute(update_config(&read, "k"))
        .await;

    match expected {
        Some(message) => {
            let error = result.unwrap_err();
            assert!(
                matches!(error, Error::RetryableCommitConflict { version: 3, .. }),
                "{error:?}"
            );
            assert_eq!(conflict_message(&error), message);
        }
        None => {
            result.unwrap();
        }
    }
}

/// A set that fails at the version it read too was malformed to begin with: a
/// concurrent commit does not turn its error into a conflict.
#[tokio::test]
async fn standalone_malformed_action_set_keeps_its_error_after_a_concurrent_commit() {
    let read = test_commit_table(4, 2).await;
    let theirs = action_set(
        &read,
        vec![Action::ConfigUpdate(ConfigUpdate::default().with_config(
            UpdateMap {
                update_entries: vec![("concurrent", Some("true")).into()],
                replace: false,
            },
        ))],
    );
    // Field 0 is the fixture's required column, which cannot be tombstoned.
    let ours = action_set(
        &read,
        vec![Action::TombstoneFieldData(TombstoneFieldData::new(
            Ref::Committed(0),
            vec![FieldRef::Committed(0)],
        ))],
    );

    let error = commit_after(read, theirs, ours).await.unwrap_err();

    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error
            .to_string()
            .contains("does not contain non-nullable field"),
        "{error}"
    );
}

/// Read version 0 names no version, so an action set cannot use it.
#[rstest::rstest]
#[tokio::test]
async fn standalone_action_set_without_a_read_version_is_rejected(
    #[values(false, true)] detached: bool,
) {
    let table = Arc::new(nested_table(true, &["k1", "k2"]).await);
    let mut transaction = action_set(
        &table,
        vec![Action::DropField(DropField::new(FieldRef::Committed(3)))],
    );
    transaction.read_version = 0;

    let error = CommitBuilder::new(table.clone())
        .with_experimental_composite_operations(true)
        .with_detached(detached)
        .execute(transaction)
        .await
        .unwrap_err();

    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(
        error
            .to_string()
            .contains("an action set must name the version it read"),
        "{error}"
    );
    assert_eq!(table.latest_version_id().await.unwrap(), 1);
}

/// Overwrite keeps the legacy convention: read version 0 commits onto the
/// latest version.
#[tokio::test]
async fn standalone_overwrite_without_a_read_version_commits() {
    let table = Arc::new(nested_table(true, &["k1", "k2"]).await);
    let overwrite = Transaction::new(
        0,
        Operation::Overwrite {
            schema: table.schema().clone(),
            fragments: vec![],
            config_upsert_values: None,
            initial_bases: None,
        },
        None,
    );

    let committed = CommitBuilder::new(table).execute(overwrite).await.unwrap();

    assert_eq!(committed.version_id(), 2);
}

#[tokio::test]
async fn test_commit_builder_rejects_staged_version_in_batch_and_create() {
    let table = test_commit_table(4, 1).await;
    let ordinary = append_transaction(&table, "ordinary.lance", &[1, 2]).await;
    let mut staged = append_transaction(&table, "staged.lance", &[3, 4]).await;
    staged.read_version = u64::MAX;

    let err = CommitBuilder::new(Arc::new(table.clone()))
        .execute_batch(vec![ordinary, staged])
        .await
        .err()
        .expect("staged batch commit should fail");
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(err.to_string().contains("staged"), "{err}");

    let schema = ArrowSchema::new(vec![ArrowField::new("id", DataType::Int32, false)]);
    let err = CommitBuilder::new("memory://staged-new")
        .execute(Transaction::new(
            u64::MAX,
            Operation::Overwrite {
                schema: Schema::try_from(&schema).unwrap(),
                fragments: vec![],
                config_upsert_values: None,
                initial_bases: None,
            },
            None,
        ))
        .await
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    assert!(err.to_string().contains("staged"), "{err}");
}

#[tokio::test]
async fn standalone_composite_local_index_segment_rejects_rebase_without_expected_version() {
    use lance_table::format::DataFile;
    use lance_table::transaction::action::{
        AddDataFile, AddFragment, AddFragmentParts, AddIndexSegment, AddIndexSegmentParts,
    };

    let read = test_commit_table(4, 1).await;
    let theirs = append_transaction(&read, "concurrent.lance", &[10, 11]).await;
    let data_file = DataFile::new(
        "staged-indexed.lance",
        vec![],
        vec![0],
        lance_file::version::ConcreteFileVersion::V2_1,
        None,
        None,
    );
    let add_fragment = Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
        id: Ref::Local(0),
        physical_rows: 2,
        row_id_meta: None,
        last_updated_at_version_meta: None,
        created_at_version_meta: None,
        clustering_id: None,
        metadata: Default::default(),
        data_change: true,
    }));
    let add_file = Action::AddDataFile(
        AddDataFile::try_new_unchecked(
            Ref::Local(0),
            data_file,
            vec![FieldRef::Committed(0)],
            None,
            true,
        )
        .unwrap(),
    );
    let add_index = Action::AddIndexSegment(
        AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
            uuid: Uuid::new_v4(),
            name: "a_idx".into(),
            fields: vec![FieldRef::Committed(0)],
            covering_fields: Vec::new(),
            index_details: None,
            index_version: 1,
            covered_fragments: Some(vec![Ref::Local(0)]),
            files: vec![lance_table::format::IndexFile {
                path: "index.idx".into(),
                size_bytes: 1,
                file_metadata_size_bytes: None,
            }],
            base: None,
            created_at: None,
            dataset_version: None,
            data_change: false,
            minor_version: 0,
            clustering_id: None,
            metadata: Default::default(),
        })
        .unwrap(),
    );
    let ours = Transaction::new_from_version(
        read.version_id(),
        Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
            "append and index",
            vec![add_fragment, add_file, add_index],
        )])),
    );

    let err = commit_after(read, theirs, ours).await.unwrap_err();
    assert!(
        matches!(err, Error::RetryableCommitConflict { .. }),
        "{err}"
    );
    assert!(
        err.to_string().contains("pins read version"),
        "expected rebase pinning message, got: {err}"
    );
}

#[tokio::test]
async fn commit_window_fails_fast_if_custom_handler_returns_detached_latest() {
    #[derive(Debug)]
    struct DetachedLatestHandler(ManifestLocation);

    #[lance_derive::async_trait]
    impl CommitHandler for DetachedLatestHandler {
        async fn resolve_latest_location(
            &self,
            base_path: &Path,
            storage: &Storage,
        ) -> lance_core::Result<ManifestLocation> {
            ConditionalPutCommitHandler
                .resolve_latest_location(base_path, storage)
                .await
        }

        async fn resolve_version_location(
            &self,
            base_path: &Path,
            version: u64,
            storage: &Storage,
        ) -> lance_core::Result<ManifestLocation> {
            ConditionalPutCommitHandler
                .resolve_version_location(base_path, version, storage)
                .await
        }

        fn list_manifest_locations_since<'a>(
            &self,
            _base_path: &Path,
            _storage: &'a Storage,
            _since_version: u64,
        ) -> BoxStream<'a, lance_core::Result<ManifestLocation>> {
            let loc = self.0.clone();
            futures::stream::once(async move { Ok(loc) }).boxed()
        }

        async fn commit(
            &self,
            manifest: &mut Manifest,
            indices: Option<Vec<IndexMetadata>>,
            base_path: &Path,
            storage: &Storage,
            manifest_writer: ManifestWriter,
            naming_scheme: ManifestNamingScheme,
            transaction: Option<lance_table::format::Transaction>,
        ) -> Result<ManifestLocation, CommitError> {
            ConditionalPutCommitHandler
                .commit(
                    manifest,
                    indices,
                    base_path,
                    storage,
                    manifest_writer,
                    naming_scheme,
                    transaction,
                )
                .await
        }
    }

    let mut initial = test_commit_table(2, 1).await;
    let det_tx = append_transaction(&initial, "det.lance", &[10]).await;
    let detached = CommitBuilder::new(Arc::new(initial.clone()))
        .with_detached(true)
        .execute(det_tx)
        .await
        .unwrap();
    let handler = Arc::new(DetachedLatestHandler(detached.manifest_location().clone()));
    let append = append_transaction(&initial, "normal.lance", &[20]).await;
    initial.state.commit_handler = handler.clone();
    let err = CommitBuilder::new(Arc::new(initial))
        .with_commit_handler(handler)
        .execute(append)
        .await
        .unwrap_err();
    assert!(matches!(err, Error::Internal { .. }), "{err}");
    assert!(err.to_string().contains("detached version"), "{err}");
}

#[tokio::test]
async fn external_store_detached_commit_does_not_hijack_head_or_break_rebase() {
    use lance_table::format::is_detached_version;
    use lance_table::io::commit::external_manifest::ExternalManifestStore;
    use std::sync::Mutex;

    #[derive(Debug, Default)]
    struct ListingStore {
        rows: Mutex<HashMap<u64, (String, u64)>>,
    }

    #[lance_derive::async_trait]
    impl ExternalManifestStore for ListingStore {
        async fn get(&self, _: &str, version: u64) -> lance_core::Result<String> {
            self.rows
                .lock()
                .unwrap()
                .get(&version)
                .map(|(path, _)| path.clone())
                .ok_or_else(|| Error::not_found(format!("@{version}")))
        }

        async fn get_manifest_location(
            &self,
            _: &str,
            version: u64,
        ) -> lance_core::Result<ManifestLocation> {
            let (path, size) = self
                .rows
                .lock()
                .unwrap()
                .get(&version)
                .cloned()
                .ok_or_else(|| Error::not_found(format!("@{version}")))?;
            let mut loc = ManifestLocation::from_external_path(version, &path)?;
            loc.size = Some(size);
            Ok(loc)
        }

        async fn get_latest_version(&self, _: &str) -> lance_core::Result<Option<(u64, String)>> {
            Ok(self
                .rows
                .lock()
                .unwrap()
                .iter()
                .filter(|(version, _)| !is_detached_version(**version))
                .max_by_key(|(version, _)| **version)
                .map(|(version, (path, _))| (*version, path.clone())))
        }

        async fn put_if_not_exists(
            &self,
            _: &str,
            version: u64,
            path: &str,
            size: u64,
            _: Option<String>,
        ) -> lance_core::Result<()> {
            let mut rows = self.rows.lock().unwrap();
            if rows.contains_key(&version) {
                return Err(Error::commit_conflict_source(version, "exists".into()));
            }
            rows.insert(version, (path.to_string(), size));
            Ok(())
        }

        async fn put_if_exists(
            &self,
            _: &str,
            version: u64,
            path: &str,
            size: u64,
            _: Option<String>,
        ) -> lance_core::Result<()> {
            let mut rows = self.rows.lock().unwrap();
            let entry = rows
                .get_mut(&version)
                .ok_or_else(|| Error::not_found(format!("@{version}")))?;
            *entry = (path.to_string(), size);
            Ok(())
        }

        async fn list_versions(
            &self,
            base_uri: &str,
            since: Option<u64>,
        ) -> lance_core::Result<Option<Vec<ManifestLocation>>> {
            let versions: Vec<u64> = self
                .rows
                .lock()
                .unwrap()
                .keys()
                .copied()
                .filter(|v| since.is_none_or(|s| *v > s))
                .collect();
            let mut out = Vec::with_capacity(versions.len());
            for v in versions {
                out.push(self.get_manifest_location(base_uri, v).await?);
            }
            Ok(Some(out))
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().to_str().unwrap().to_string();
    let store = Arc::new(ListingStore::default());
    let handler: Arc<dyn CommitHandler> = Arc::new(ExternalManifestCommitHandler {
        external_manifest_store: store,
    });
    let schema = Schema::try_from(&ArrowSchema::new(vec![
        ArrowField::new("a", DataType::Int32, false),
        ArrowField::new("b", DataType::Int32, true),
    ]))
    .unwrap();
    let v1 = CommitBuilder::new(uri.as_str())
        .with_commit_handler(handler.clone())
        .execute(Transaction::new(
            0,
            Operation::Overwrite {
                schema: schema.clone(),
                fragments: vec![],
                config_upsert_values: None,
                initial_bases: None,
            },
            None,
        ))
        .await
        .unwrap();
    let tx2 = append_transaction(&v1, "v2.lance", &[1, 2]).await;
    let v2 = CommitBuilder::new(Arc::new(v1))
        .with_commit_handler(handler.clone())
        .execute(tx2)
        .await
        .unwrap();
    let stale_v2 = Arc::new(v2.clone());
    let det_tx = append_transaction(&v2, "det.lance", &[3]).await;
    let detached = CommitBuilder::new(Arc::new(v2))
        .with_detached(true)
        .with_commit_handler(handler.clone())
        .execute(det_tx)
        .await
        .unwrap();
    let v_det = detached.version_id();
    assert!(is_detached_version(v_det));

    let reopened = crate::TableBuilder::from_uri(&uri)
        .with_commit_handler(handler.clone())
        .load()
        .await
        .unwrap();
    assert_eq!(reopened.version_id(), 2);

    let tx3 = append_transaction(&stale_v2, "v3.lance", &[4]).await;
    let v3 = CommitBuilder::new(stale_v2)
        .with_commit_handler(handler.clone())
        .execute(tx3)
        .await
        .unwrap();
    assert_eq!(v3.version_id(), 3);

    let v4 = CommitBuilder::new(Arc::new(v3))
        .with_commit_handler(handler.clone())
        .execute(Transaction::new(
            0,
            Operation::Overwrite {
                schema,
                fragments: vec![],
                config_upsert_values: None,
                initial_bases: None,
            },
            None,
        ))
        .await
        .unwrap();
    assert_eq!(v4.version_id(), 4);

    let checked_out = v4.checkout_version(v_det).await.unwrap();
    assert_eq!(checked_out.version_id(), v_det);
    assert_eq!(
        checked_out.manifest_location().naming_scheme,
        ManifestNamingScheme::V2
    );
}

#[tokio::test]
async fn external_handler_rejects_detached_latest_and_filters_catchup_window() {
    use lance_table::io::commit::external_manifest::ExternalManifestStore;

    fn v2_path(v: u64) -> String {
        ManifestNamingScheme::V2
            .manifest_path(&Path::from("dataset"), v)
            .to_string()
    }
    #[derive(Debug)]
    struct LeakyStore(u64);
    #[lance_derive::async_trait]
    impl ExternalManifestStore for LeakyStore {
        async fn get(&self, _: &str, v: u64) -> lance_core::Result<String> {
            Ok(v2_path(v))
        }
        async fn get_latest_version(&self, _: &str) -> lance_core::Result<Option<(u64, String)>> {
            Ok(Some((self.0, v2_path(self.0))))
        }
        async fn put_if_not_exists(
            &self,
            _: &str,
            _: u64,
            _: &str,
            _: u64,
            _: Option<String>,
        ) -> lance_core::Result<()> {
            Ok(())
        }
        async fn put_if_exists(
            &self,
            _: &str,
            _: u64,
            _: &str,
            _: u64,
            _: Option<String>,
        ) -> lance_core::Result<()> {
            Ok(())
        }
        async fn list_versions(
            &self,
            _: &str,
            since: Option<u64>,
        ) -> lance_core::Result<Option<Vec<ManifestLocation>>> {
            let mut rows = vec![self.0, 2];
            rows.retain(|v| since.is_none_or(|s| *v > s));
            Ok(Some(
                rows.into_iter()
                    .map(|v| ManifestLocation {
                        identity: Some(format!("id-{v}")),
                        ..ManifestLocation::from_external_path(v, &v2_path(v)).unwrap()
                    })
                    .collect(),
            ))
        }
    }
    let handler = ExternalManifestCommitHandler {
        external_manifest_store: Arc::new(LeakyStore(10_000_000_000_000_000_007)),
    };
    let (objects, base) = (Storage::memory(), Path::from("dataset"));
    assert!(matches!(
        handler.resolve_latest_location(&base, &objects).await,
        Err(Error::InvalidInput { .. })
    ));
    assert!(matches!(
        handler.resolve_latest_identity(&base, &objects).await,
        Err(Error::InvalidInput { .. })
    ));
    let since: Vec<u64> = handler
        .list_manifest_locations_since(&base, &objects, 1)
        .map_ok(|loc| loc.version)
        .try_collect()
        .await
        .unwrap();
    assert_eq!(since, vec![2]);
}

/// A delete whose count was corrected by a rebase must keep that count if the
/// commit has to retry: the retry can find the deletion vectors already merged
/// and report no count of its own.
#[tokio::test]
async fn rebased_delete_count_survives_a_commit_retry() {
    use crate::write::apply_deletions;
    use lance_select::RowAddrTreeMap;

    let read = Arc::new(test_commit_table(10, 1).await);
    let stage = |end: u64| {
        let read = read.clone();
        async move {
            let deleted = apply_deletions((&*read).into(), &(0..end).collect::<RoaringTreemap>())
                .await
                .unwrap();
            Transaction::new_from_version(
                read.version_id(),
                Operation::Delete {
                    updated_fragments: deleted.updated_fragments,
                    deleted_fragment_ids: deleted.removed_fragment_ids,
                    predicate: format!("a < {end}"),
                },
            )
        }
    };

    let theirs = stage(3).await;
    let mut affected = RowAddrTreeMap::new();
    affected.insert_bitmap(0, (0..3).collect());
    CommitBuilder::new(read.clone())
        .with_affected_rows(affected)
        .execute(theirs)
        .await
        .unwrap();

    let ours = stage(5).await;
    let mut affected = RowAddrTreeMap::new();
    affected.insert_bitmap(0, (0..5).collect());
    let (committed, stats) = CommitBuilder::new(read)
        .with_affected_rows(affected)
        // Makes the first attempt lose publication, so the count has to survive
        // the retry that follows it.
        .with_commit_handler(Arc::new(ConflictHandler::default()))
        .execute_with_stats(ours)
        .await
        .unwrap();

    assert_eq!(committed.count_rows().await.unwrap(), 5);
    assert_eq!(
        stats.newly_deleted_rows,
        Some(2),
        "the retry cleared the count the first attempt computed"
    );
}

/// A delete count has to exclude rows removed by concurrent deletes on every
/// fragment it touched, even when a retry rewrites only one of them.
#[tokio::test]
async fn delete_count_keeps_all_fragment_adjustments() {
    use crate::commit::conflict_resolver::TransactionRebase;

    let read = Arc::new(test_commit_table(10, 2).await);
    let stage = |table: Arc<Table>, rows: RoaringTreemap| async move {
        let deleted = crate::write::apply_deletions((&*table).into(), &rows)
            .await
            .unwrap();
        let mut affected = lance_select::RowAddrTreeMap::new();
        for row in rows {
            affected.insert(row);
        }
        (
            Transaction::new_from_version(
                table.version_id(),
                Operation::Delete {
                    updated_fragments: deleted.updated_fragments,
                    deleted_fragment_ids: deleted.removed_fragment_ids,
                    predicate: "gate probe".into(),
                },
            ),
            affected,
        )
    };

    let fragment_one = 1_u64 << 32;
    let (ours, affected) = stage(
        read.clone(),
        RoaringTreemap::from_iter([0, 1, 2, fragment_one, fragment_one + 1, fragment_one + 2]),
    )
    .await;

    let (first, first_rows) = stage(read.clone(), RoaringTreemap::from_iter([0, 1])).await;
    let first_table = Arc::new(
        CommitBuilder::new(read.clone())
            .with_affected_rows(first_rows)
            .execute(first.clone())
            .await
            .unwrap(),
    );
    let mut rebase = TransactionRebase::try_new(&read, ours, Some(&affected))
        .await
        .unwrap();
    rebase.check_txn(&first, 2).unwrap();
    let (ours, _, count) = rebase.finish_with_stats(&first_table, None).await.unwrap();
    assert_eq!(count, Some(4));

    let (second, second_rows) = stage(
        first_table.clone(),
        RoaringTreemap::from_iter([fragment_one]),
    )
    .await;
    let second_table = Arc::new(
        CommitBuilder::new(first_table.clone())
            .with_affected_rows(second_rows)
            .execute(second.clone())
            .await
            .unwrap(),
    );
    let mut rebase = TransactionRebase::try_new(&first_table, ours, Some(&affected))
        .await
        .unwrap();
    rebase.check_txn(&second, 3).unwrap();
    let (ours, _, count) = rebase.finish_with_stats(&second_table, None).await.unwrap();
    let committed = CommitBuilder::new(second_table)
        .with_affected_rows(affected)
        .execute(ours)
        .await
        .unwrap();

    assert_eq!(committed.count_rows().await.unwrap(), 4);
    assert_eq!(
        count,
        Some(3),
        "the retry must keep the first fragment's overlap too"
    );
}

#[tokio::test]
async fn standalone_assert_index_absent_end_to_end() {
    use lance_table::format::{DataFile, pb};
    use lance_table::transaction::action::{
        AddDataFile, AddFragment, AddFragmentParts, AddIndexSegment, AddIndexSegmentParts,
        RemoveIndexSegment,
    };
    use prost::Message;

    fn add_seg(uuid: Uuid, name: &str, covered: Ref) -> Action {
        Action::AddIndexSegment(
            AddIndexSegment::try_new_unchecked(AddIndexSegmentParts {
                uuid,
                name: name.into(),
                fields: vec![FieldRef::Committed(0)],
                covering_fields: Vec::new(),
                index_details: Some(Arc::new(prost_types::Any {
                    type_url: "type.googleapis.com/lance.table.BTreeIndexDetails".to_string(),
                    value: Vec::new(),
                })),
                index_version: 1,
                covered_fragments: Some(vec![covered]),
                files: vec![IndexFile {
                    path: "index.idx".into(),
                    size_bytes: 1,
                    file_metadata_size_bytes: None,
                }],
                base: None,
                created_at: None,
                dataset_version: None,
                data_change: false,
                minor_version: 0,
                clustering_id: None,
                metadata: Default::default(),
            })
            .unwrap(),
        )
    }

    fn assert_absent(name: &str) -> Action {
        Action::AssertIndexAbsent(AssertIndexAbsent::try_new(name).unwrap())
    }

    fn tx(read_version: u64, desc: &str, actions: Vec<Action>) -> Transaction {
        Transaction::new_from_version(
            read_version,
            Operation::CompositeOperation(CompositeOperation::new(vec![UserStep::new(
                desc, actions,
            )])),
        )
    }

    fn create_v2(read_version: u64, name: &str, covered: Ref) -> Transaction {
        tx(
            read_version,
            "create_index",
            vec![assert_absent(name), add_seg(Uuid::new_v4(), name, covered)],
        )
    }

    fn create_local_v2(read_version: u64, name: &str) -> Transaction {
        tx(
            read_version,
            "append_and_create",
            vec![
                Action::AddFragment(AddFragment::new_unchecked(AddFragmentParts {
                    id: Ref::Local(0),
                    physical_rows: 2,
                    row_id_meta: None,
                    last_updated_at_version_meta: None,
                    created_at_version_meta: None,
                    clustering_id: None,
                    metadata: Default::default(),
                    data_change: true,
                })),
                Action::AddDataFile(
                    AddDataFile::try_new_unchecked(
                        Ref::Local(0),
                        DataFile::new(
                            "local.lance",
                            vec![],
                            vec![0],
                            ConcreteFileVersion::V2_1,
                            std::num::NonZero::new(1),
                            None,
                        ),
                        vec![FieldRef::Committed(0)],
                        None,
                        true,
                    )
                    .unwrap(),
                ),
                assert_absent(name),
                add_seg(Uuid::new_v4(), name, Ref::Local(0)),
            ],
        )
    }

    fn roundtrip(t: &Transaction) -> Transaction {
        let bytes = pb::Transaction::try_from(t).unwrap().encode_to_vec();
        Transaction::try_from(pb::Transaction::decode(bytes.as_slice()).unwrap()).unwrap()
    }

    async fn commit_one(base: &Table, transaction: Transaction) -> lance_core::Result<Table> {
        CommitBuilder::new(Arc::new(base.clone()))
            .with_experimental_composite_operations(true)
            .execute(transaction)
            .await
    }

    async fn run_after(
        base: &Table,
        intervening: Vec<Transaction>,
        pending: Transaction,
    ) -> lance_core::Result<Table> {
        let mut cur = base.clone();
        for step in intervening {
            cur = commit_one(&cur, step).await.unwrap();
        }
        commit_one(base, pending).await
    }

    fn assert_already_exists_conflict(err: Error, name: &str) {
        assert!(
            matches!(err, Error::RetryableCommitConflict { .. }),
            "expected RetryableCommitConflict, got {err:?}"
        );
        assert!(
            err.to_string()
                .contains(&format!("index '{name}' already exists")),
            "{err}"
        );
    }

    // Serialization preserves conflict for concurrent creation over committed and local fragments.
    let base = test_commit_table(4, 2).await;
    let rv = base.version_id();
    assert_already_exists_conflict(
        run_after(
            &base,
            vec![create_v2(rv, "a_idx", Ref::Committed(0))],
            roundtrip(&create_v2(rv, "a_idx", Ref::Committed(1))),
        )
        .await
        .unwrap_err(),
        "a_idx",
    );
    let base = test_commit_table(4, 2).await;
    assert_already_exists_conflict(
        run_after(
            &base,
            vec![create_local_v2(rv, "a_idx")],
            roundtrip(&create_local_v2(rv, "a_idx")),
        )
        .await
        .unwrap_err(),
        "a_idx",
    );

    // Compatible disjoint extensions commute; serialized creation rebases over append.
    let base = test_commit_table(4, 2).await;
    let extended = run_after(
        &base,
        vec![tx(
            rv,
            "c1",
            vec![add_seg(Uuid::new_v4(), "a_idx", Ref::Committed(0))],
        )],
        tx(
            rv,
            "c2",
            vec![add_seg(Uuid::new_v4(), "a_idx", Ref::Committed(1))],
        ),
    )
    .await
    .unwrap();
    let ext_indices = read_manifest_indexes(
        extended.state.storage.as_ref(),
        extended.manifest_location(),
        &extended.manifest,
    )
    .await
    .unwrap();
    assert_eq!(ext_indices.len(), 2);
    let base = test_commit_table(4, 2).await;
    let append_tx = append_transaction(&base, "append.lance", &[10, 11]).await;
    assert_eq!(
        run_after(
            &base,
            vec![append_tx],
            roundtrip(&create_v2(rv, "a_idx", Ref::Committed(0)))
        )
        .await
        .unwrap()
        .version_id(),
        rv + 2
    );

    // One assertion guards multiple initial segments.
    let multi = tx(
        rv,
        "create_multi",
        vec![
            assert_absent("a_idx"),
            add_seg(Uuid::new_v4(), "a_idx", Ref::Committed(0)),
            add_seg(Uuid::new_v4(), "a_idx", Ref::Committed(1)),
        ],
    );
    let base = test_commit_table(4, 2).await;
    let ok = run_after(&base, vec![], multi.clone()).await.unwrap();
    let ok_indices = read_manifest_indexes(
        ok.state.storage.as_ref(),
        ok.manifest_location(),
        &ok.manifest,
    )
    .await
    .unwrap();
    assert_eq!(ok_indices.len(), 2);
    let base = test_commit_table(4, 2).await;
    assert_already_exists_conflict(
        run_after(&base, vec![create_local_v2(rv, "a_idx")], multi)
            .await
            .unwrap_err(),
        "a_idx",
    );

    // Create followed by RemoveIndexSegment leaves the name absent at apply time.
    let base = test_commit_table(4, 2).await;
    let u1 = Uuid::new_v4();
    let landed = run_after(
        &base,
        vec![
            tx(rv, "create", vec![add_seg(u1, "a_idx", Ref::Committed(0))]),
            tx(
                rv + 1,
                "remove",
                vec![Action::RemoveIndexSegment(
                    RemoveIndexSegment::try_new(u1, "a_idx").unwrap(),
                )],
            ),
        ],
        create_v2(rv, "a_idx", Ref::Committed(1)),
    )
    .await
    .unwrap();
    assert_eq!(landed.version_id(), rv + 3);

    // An index already present at read_version is rejected as InvalidInput, not a conflict.
    let base = test_commit_table(4, 2).await;
    let with_idx = commit_one(&base, create_v2(rv, "a_idx", Ref::Committed(0)))
        .await
        .unwrap();
    let err = commit_one(
        &with_idx,
        tx(
            with_idx.version_id(),
            "assert",
            vec![assert_absent("a_idx")],
        ),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
}
