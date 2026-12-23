// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::super::IVFIndex;
use super::native_storage_tests::*;
use super::*;
use crate::session::{ResidentColumnsSetting, Session};
use lance_core::cache::QuickCacheBackend;
use lance_index::vector::bq::builder::RabitQuantizer;
use lance_io::scheduler::IoStats;

pub(super) async fn open_with_session(uri: &str, session: Session) -> Dataset {
    crate::DatasetBuilder::from_uri(uri)
        .with_session(Arc::new(session))
        .load()
        .await
        .unwrap()
}

#[tokio::test]
async fn native_resident_store_is_ready_after_open_and_reconstruction() {
    let dir = TempStrDir::default();
    let (dataset, _) = native_fixture(dir.as_str()).await;
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;
    let backend = Arc::new(QuickCacheBackend::with_capacity(4 * 1024 * 1024));
    for _ in 0..2 {
        let session =
            Session::with_index_cache_backend(backend.clone(), 4 * 1024 * 1024, Arc::default())
                .with_index_resident_columns(ResidentColumnsSetting::On);
        let opened = open_with_session(dir.as_str(), session).await;
        let index = opened
            .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
            .await
            .unwrap();
        let index = index
            .as_any()
            .downcast_ref::<IVFIndex<FlatIndex, RabitQuantizer>>()
            .unwrap();
        assert!(index.resident_columns_enabled());
        assert!(index.resident_columns_bytes() > 0);
        assert_eq!(
            index.storage.resident_columns().loaded_bytes(),
            Some(index.resident_columns_bytes()),
            "fresh opens and cached-state reconstruction must finish loading before returning"
        );
    }
}

/// What an open of the fixture's index at `uri` did, in a session with an
/// index cache and `setting`.
struct ResidentOpen {
    resident: bool,
    colocated: bool,
    loaded_bytes: Option<u64>,
    open_requests: u64,
    /// Every partition's rows and the requests its read made.
    partitions: Vec<(RecordBatch, u64)>,
}

async fn open_and_read_partitions(uri: &str, setting: ResidentColumnsSetting) -> ResidentOpen {
    let backend = Arc::new(QuickCacheBackend::with_capacity(4 * 1024 * 1024));
    let session = Session::with_index_cache_backend(backend, 4 * 1024 * 1024, Arc::default())
        .with_index_resident_columns(setting);
    let dataset = open_with_session(uri, session).await;
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;
    let store = &dataset.table_state.object_store;
    store.io_stats_incremental();
    let index = dataset
        .open_vector_index("vector", &uuid, &NoOpMetricsCollector)
        .await
        .unwrap();
    let open_requests = store.io_stats_incremental().read_iops;
    let index = index
        .as_any()
        .downcast_ref::<IVFIndex<FlatIndex, RabitQuantizer>>()
        .unwrap();
    let mut partitions = Vec::new();
    for part_id in 0..index.storage.num_partitions() {
        let stats = IoStats::new();
        let batch = index
            .storage
            .read_partition_batch(part_id, Some(&stats))
            .await
            .unwrap();
        partitions.push((batch, stats.snapshot().iops));
    }
    ResidentOpen {
        resident: index.resident_columns_enabled(),
        colocated: index.storage.resident_columns_colocated().unwrap(),
        loaded_bytes: index.storage.resident_columns().loaded_bytes(),
        open_requests,
        partitions,
    }
}

/// A file the index writer colocates writes each partition's small columns
/// next to its codes, so `auto` loads no resident store: the open skips the
/// store's per-partition pages, and each partition read still fetches its
/// rows, small columns included, in one request, equal to the rows `on`
/// reads with the store.
#[tokio::test]
async fn auto_keeps_small_columns_of_a_colocated_file_in_the_file() {
    let dir = TempStrDir::default();
    native_fixture(dir.as_str()).await;
    let auto = open_and_read_partitions(dir.as_str(), ResidentColumnsSetting::Auto).await;
    let on = open_and_read_partitions(dir.as_str(), ResidentColumnsSetting::On).await;

    assert!(auto.colocated);
    assert!(!auto.resident);
    assert_eq!(auto.loaded_bytes, None);
    assert!(on.resident);
    assert!(on.loaded_bytes.is_some());
    assert!(
        auto.open_requests < on.open_requests,
        "auto open made {} requests, on made {}",
        auto.open_requests,
        on.open_requests
    );
    assert_eq!(auto.partitions.len(), on.partitions.len());
    for (part_id, ((auto_rows, auto_reads), (on_rows, _))) in
        auto.partitions.iter().zip(&on.partitions).enumerate()
    {
        assert_eq!(auto_rows, on_rows, "partition {part_id}");
        if auto_rows.num_rows() > 0 {
            assert_eq!(*auto_reads, 1, "partition {part_id}");
        }
    }
}

/// A file written by size keeps its small columns apart from the codes, so
/// `auto` still keeps them resident.
#[tokio::test]
#[serial_test::serial]
async fn auto_keeps_small_columns_of_a_file_written_by_size_resident() {
    let dir = TempStrDir::default();
    // SAFETY: Serialized via #[serial_test::serial].
    unsafe {
        std::env::set_var("LANCE_IVF_COLOCATE_PARTITION_PAGES", "0");
    }
    native_fixture(dir.as_str()).await;
    // SAFETY: Serialized via #[serial_test::serial].
    unsafe {
        std::env::remove_var("LANCE_IVF_COLOCATE_PARTITION_PAGES");
    }
    let auto = open_and_read_partitions(dir.as_str(), ResidentColumnsSetting::Auto).await;
    assert!(!auto.colocated);
    assert!(auto.resident);
    assert!(auto.loaded_bytes.is_some());
}
