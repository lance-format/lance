// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};
use std::time::Duration;

use arrow_array::cast::AsArray;
use arrow_array::types::Int32Type;
use arrow_array::{RecordBatchIterator, record_batch};

use lance_io::storage::StorageParams;
use lance_io::storage::{
    BackendWrapper, Metadata, Path, ReadOptions, ReadResponse, Result as OSResult, StatOptions,
    StorageBackend, StorageWriter, WriteCondition, WritePayload,
};
use lance_table::io::deletion::{DELETIONS_DIR, relative_deletion_file_path};
use rstest::rstest;

use super::dataset_io::file_object_store_uri;
use crate::dataset::builder::DatasetBuilder;
use crate::dataset::write::WriteParams;
use crate::session::Session;
use crate::{Dataset, Error};

/// Counts and delays reads of deletion files. The delay keeps concurrent
/// cold-cache loads of the same file open long enough that they overlap.
/// `ThrottledStore` cannot be used instead: it does not support the local file
/// store's `GetResultPayload::File`.
#[derive(Clone, Debug)]
pub(super) struct DelayedDeletionReads {
    delay: Duration,
    dir: &'static str,
    only_path: Option<String>,
    gate: Option<tokio::sync::watch::Receiver<bool>>,
    stats: Arc<DeletionReadStats>,
}

#[derive(Debug, Default)]
struct DeletionReadStats {
    paths: Mutex<Vec<Path>>,
    in_flight: AtomicUsize,
    peak: AtomicUsize,
}

impl DelayedDeletionReads {
    pub(super) fn new(delay: Duration) -> Self {
        Self {
            delay,
            dir: DELETIONS_DIR,
            only_path: None,
            gate: None,
            stats: Arc::new(DeletionReadStats::default()),
        }
    }

    pub(super) fn new_for_data(delay: Duration) -> Self {
        Self {
            delay,
            dir: "data",
            only_path: None,
            gate: None,
            stats: Arc::new(DeletionReadStats::default()),
        }
    }

    pub(super) fn new_for_file_gated(
        path: String,
        gate: tokio::sync::watch::Receiver<bool>,
    ) -> Self {
        Self {
            delay: Duration::ZERO,
            dir: "data",
            only_path: Some(path),
            gate: Some(gate),
            stats: Arc::new(DeletionReadStats::default()),
        }
    }

    pub(super) fn reads(&self) -> usize {
        self.stats.paths.lock().unwrap().len()
    }

    pub(super) fn peak(&self) -> usize {
        self.stats.peak.load(Ordering::SeqCst)
    }
}

impl BackendWrapper for DelayedDeletionReads {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
        Arc::new(DelayedDeletionReadStore {
            target: original,
            probe: self.clone(),
        })
    }
}

#[derive(Debug)]
struct DelayedDeletionReadStore {
    target: Arc<dyn StorageBackend>,
    probe: DelayedDeletionReads,
}

impl DelayedDeletionReadStore {
    async fn count_and_delay(&self, location: &Path) {
        let matches_dir = location.parts().any(|part| part.as_ref() == self.probe.dir);
        let matches_file = self
            .probe
            .only_path
            .as_deref()
            .is_none_or(|path| location.filename() == Some(path));
        if matches_dir && matches_file {
            let stats = &self.probe.stats;
            stats.paths.lock().unwrap().push(location.clone());
            let in_flight = stats.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            stats.peak.fetch_max(in_flight, Ordering::SeqCst);
            if let Some(gate) = &self.probe.gate {
                let mut rx = gate.clone();
                let _ = rx.wait_for(|&open| open).await;
            } else {
                tokio::time::sleep(self.probe.delay).await;
            }
            stats.in_flight.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

impl std::fmt::Display for DelayedDeletionReadStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DelayedDeletionReadStore")
    }
}

#[lance_derive::async_trait]
impl StorageBackend for DelayedDeletionReadStore {
    fn capabilities(&self) -> lance_io::storage::Capabilities {
        self.target.capabilities()
    }
    async fn write(
        &self,
        location: &Path,
        payload: WritePayload,
        opts: WriteCondition,
    ) -> OSResult<Option<String>> {
        self.target.write(location, payload, opts).await
    }
    async fn writer(
        &self,
        location: &Path,
        opts: WriteCondition,
    ) -> OSResult<Box<dyn StorageWriter>> {
        self.target.writer(location, opts).await
    }
    async fn stat(&self, location: &Path, options: StatOptions) -> OSResult<Metadata> {
        self.count_and_delay(location).await;
        self.target.stat(location, options).await
    }
    async fn read(&self, location: &Path, options: ReadOptions) -> OSResult<ReadResponse> {
        self.count_and_delay(location).await;
        self.target.read(location, options).await
    }
    async fn delete(
        &self,
        targets: &[lance_io::storage::DeleteTarget],
    ) -> lance_io::storage::Result<lance_io::storage::DeleteReport> {
        self.target.delete(targets).await
    }
    fn list(
        &self,
        req: lance_io::storage::ListRequest,
    ) -> futures::stream::BoxStream<'static, lance_io::storage::Result<lance_io::storage::ListPage>>
    {
        self.target.list(req)
    }
    async fn copy(&self, from: &Path, to: &Path, opts: WriteCondition) -> OSResult<()> {
        self.target.copy(from, to, opts).await
    }
    async fn rename(&self, from: &Path, to: &Path, opts: WriteCondition) -> OSResult<()> {
        self.target.rename(from, to, opts).await
    }
}

pub(super) async fn write_dataset(uri: &str, num_fragments: i32) {
    let batch = record_batch!(("id", Int32, (0..num_fragments * 4).collect::<Vec<_>>())).unwrap();
    let schema = batch.schema();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        uri,
        Some(WriteParams {
            max_rows_per_file: 4,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), num_fragments as usize);
    dataset.delete("id % 4 = 0").await.unwrap();
}

pub(super) async fn open_dataset(
    uri: &str,
    parallelism: usize,
    reads: Arc<DelayedDeletionReads>,
) -> Dataset {
    DatasetBuilder::from_uri(uri)
        .with_store_params(StorageParams {
            io_parallelism: Some(parallelism),
            backend_wrappers: vec![reads],
            ..Default::default()
        })
        .with_session(Arc::new(Session::default()))
        .load()
        .await
        .unwrap()
}

#[rstest]
#[case::store_default(None, false, 2)]
#[case::explicit_cap(Some(1), false, 1)]
#[case::explicit_cap_above_store(Some(4), false, 2)]
#[case::explicit_cap_with_missing_count(Some(1), true, 1)]
#[tokio::test]
async fn test_take_selected_deletions(
    #[case] cap: Option<u32>,
    #[case] has_missing_count: bool,
    #[case] peak: usize,
) {
    let dir = tempfile::tempdir().unwrap();
    let uri = file_object_store_uri(dir.path());
    write_dataset(&uri, 8).await;
    let reads = Arc::new(DelayedDeletionReads::new(Duration::from_millis(10)));
    let mut dataset = open_dataset(&uri, 2, reads.clone()).await;
    if has_missing_count {
        let manifest = Arc::make_mut(&mut dataset.manifest);
        let fragment = &mut Arc::make_mut(&mut manifest.fragments)[1];
        fragment.deletion_file.as_mut().unwrap().num_deleted_rows = None;
    }
    let projection = dataset.schema().clone();

    let empty = dataset.take(&[], projection.clone()).await.unwrap();
    assert_eq!(empty.num_rows(), 0);
    assert_eq!(reads.reads(), 0);

    let offsets = &[23, 0, 22, 3, 23];
    let batch = match cap {
        Some(cap) => {
            dataset
                .take_with_io_parallelism(offsets, projection.clone(), cap)
                .await
        }
        None => dataset.take(offsets, projection.clone()).await,
    }
    .unwrap();
    assert_eq!(
        batch["id"].as_primitive::<Int32Type>().values().as_ref(),
        [31, 1, 30, 5, 31]
    );

    let fragments = dataset.get_fragments();
    let mut expected_paths = [0, 1, 7].map(|index| {
        let fragment = fragments[index].metadata();
        let path =
            relative_deletion_file_path(fragment.id, fragment.deletion_file.as_ref().unwrap());
        Path::from(path).filename().unwrap().to_owned()
    });
    expected_paths.sort_unstable();
    let mut paths = reads.stats.paths.lock().unwrap().clone();
    paths.sort_unstable();
    let actual_paths: Vec<_> = paths.iter().map(|path| path.filename().unwrap()).collect();
    assert_eq!(actual_paths, expected_paths);
    assert_eq!(reads.peak(), peak, "peak concurrent deletion reads");

    let error = dataset.take(&[29, 0, 24], projection).await.unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
    assert!(
        error
            .to_string()
            .contains("take index 29 is out of bounds for a table with 24 rows"),
        "{error}"
    );
}

#[tokio::test]
async fn test_take_stops_at_first_fragment_deletion_error() {
    let dir = tempfile::tempdir().unwrap();
    let uri = file_object_store_uri(dir.path());
    write_dataset(&uri, 8).await;
    let reads = Arc::new(DelayedDeletionReads::new(Duration::from_millis(10)));
    let mut dataset = open_dataset(&uri, 2, reads.clone()).await;
    let manifest = Arc::make_mut(&mut dataset.manifest);
    let fragments = Arc::make_mut(&mut manifest.fragments);
    for (index, fragment) in fragments[..2].iter_mut().enumerate() {
        fragment.deletion_file.as_mut().unwrap().path =
            Some(format!("{DELETIONS_DIR}/missing-{index}.arrow"));
    }

    let error = dataset
        .take(&[21, 3, 0, 6], dataset.schema().clone())
        .await
        .unwrap_err();
    assert!(matches!(error, Error::NotFound { .. }), "{error}");
    assert!(error.to_string().contains("missing-0.arrow"), "{error}");
    let paths = reads.stats.paths.lock().unwrap();
    assert!(
        paths
            .iter()
            .all(|path| matches!(path.filename(), Some("missing-0.arrow" | "missing-1.arrow"))),
        "read beyond the failing fragments: {paths:?}"
    );
}
