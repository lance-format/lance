// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use super::super::IVFIndex;
use super::native_storage_tests::*;
use super::*;
use crate::session::{ResidentColumnsSetting, Session};
use lance_core::cache::QuickCacheBackend;
use lance_core::utils::io_stats::IoStatsRecorder;
use lance_index::metrics::MetricsCollector;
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

/// Counts the reads that report their timings.
#[derive(Debug, Default)]
struct TimedReads(AtomicU64);

impl IoStatsRecorder for TimedReads {
    fn record_request(&self, _ranges: &[Range<u64>]) {}

    fn records_cloud_reader_attempts(&self) -> bool {
        true
    }

    fn record_cloud_read_timing(&self, _: Duration, _: Duration, _: Duration) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

struct OpeningQuery(IoStats);

impl MetricsCollector for OpeningQuery {
    fn record_parts_loaded(&self, _: usize) {}
    fn record_index_loads(&self, _: usize) {}
    fn record_comparisons(&self, _: usize) {}
    fn io_stats(&self) -> Option<IoStats> {
        Some(self.0.clone())
    }
}

/// The opening query times every read it counts, and none that the cached
/// index serves later.
#[rstest]
#[case::resident_store(ResidentColumnsSetting::On)]
#[case::no_resident_store(ResidentColumnsSetting::Off)]
#[tokio::test]
async fn cold_open_times_every_read_it_counts(#[case] resident: ResidentColumnsSetting) {
    let dir = TempStrDir::default();
    let (dataset, _) = native_fixture(dir.as_str()).await;
    let uuid = dataset.load_indices().await.unwrap()[0].uuid;
    // Reads files through the cloud reader, which times its downloads.
    let uri = format!("file-object-store://{}", dir.as_str().replace('\\', "/"));
    let session = Session::default().with_index_resident_columns(resident);
    let opened = open_with_session(&uri, session).await;
    let timed = Arc::new(TimedReads::default());
    let query = OpeningQuery(IoStats::with_recorder(timed.clone()));

    let index = opened
        .open_vector_index("vector", &uuid, &query)
        .await
        .unwrap();

    let index = index
        .as_any()
        .downcast_ref::<IVFIndex<FlatIndex, RabitQuantizer>>()
        .unwrap();
    assert_eq!(
        index.storage.resident_columns().loaded_bytes().is_some(),
        resident == ResidentColumnsSetting::On
    );
    let counted = query.0.snapshot().iops;
    assert!(counted > 0);
    assert_eq!(timed.0.load(Ordering::Relaxed), counted);

    let later = IoStats::new();
    index.storage.load_partition(0, None).await.unwrap();
    index
        .storage
        .load_partition(0, Some(later.clone()))
        .await
        .unwrap();
    assert!(later.snapshot().iops > 0, "the partition should be read");
    assert_eq!(timed.0.load(Ordering::Relaxed), counted);
}
