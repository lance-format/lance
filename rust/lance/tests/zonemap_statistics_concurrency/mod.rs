// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use arrow_array::{
    ArrayRef, Int64Array, RecordBatch, RecordBatchIterator, UInt64Array, record_batch,
};
use arrow_schema::{DataType, Field, Schema};
use datafusion::scalar::ScalarValue;
use futures::stream::BoxStream;
use lance::Dataset;
use lance::dataset::WriteParams;
use lance::dataset::builder::DatasetBuilder;
use lance::dataset::transaction::Operation;
use lance::index::DatasetIndexExt;
use lance::session::Session;
use lance_core::datatypes::FieldId;
use lance_core::utils::tempfile::TempStrDir;
use lance_derive::async_trait;
use lance_index::IndexType;
use lance_index::scalar::zonemap::ZONEMAP_INDEX_FILENAME;
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
use lance_io::storage::StorageParams;
use lance_io::storage::{
    BackendWrapper, CopyOptions, Error as StorageError, GetOptions, GetResult, ListResult,
    MultipartUpload, ObjectMeta, PaginatedListOptions, PaginatedListResult, Path,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions, Result as StoreResult,
    StorageBackend,
};
use lance_table::format::IndexMetadata;
use lance_table::io::commit::ManifestNamingScheme;
use rstest::rstest;
use serde_json::json;
use tokio::sync::watch;
use uuid::Uuid;

const INDEX_NAME: &str = "x_zonemap";

#[derive(Debug)]
struct OutOfOrderIndexReads {
    first: Path,
    second: Path,
    second_failed: watch::Sender<bool>,
}

/// Counts non-HEAD GETs and records peak in-flight concurrency using a bounded
/// overlap barrier so assertions do not depend on scheduler luck.
#[derive(Debug, Default)]
struct ZoneMapReadProbe {
    in_flight: AtomicUsize,
    peak: AtomicUsize,
    index_reads: AtomicUsize,
    manifest_reads: AtomicUsize,
    hold_until: usize,
    track_manifests: bool,
    out_of_order_reads: Option<OutOfOrderIndexReads>,
}

impl ZoneMapReadProbe {
    fn new(hold_until: usize, track_manifests: bool) -> Self {
        Self {
            hold_until,
            track_manifests,
            ..Default::default()
        }
    }

    fn reset(&self) {
        self.in_flight.store(0, Ordering::SeqCst);
        self.peak.store(0, Ordering::SeqCst);
        self.index_reads.store(0, Ordering::SeqCst);
        self.manifest_reads.store(0, Ordering::SeqCst);
    }
}

#[derive(Debug)]
struct ZoneMapReadWrapper(Arc<ZoneMapReadProbe>);

impl BackendWrapper for ZoneMapReadWrapper {
    fn wrap(&self, _store_prefix: &str, store: Arc<dyn StorageBackend>) -> Arc<dyn StorageBackend> {
        Arc::new(ObservedZoneMapStore {
            store,
            probe: self.0.clone(),
        })
    }
}

#[derive(Debug)]
struct ObservedZoneMapStore {
    store: Arc<dyn StorageBackend>,
    probe: Arc<ZoneMapReadProbe>,
}

impl fmt::Display for ObservedZoneMapStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ObservedZoneMapStore({})", self.store)
    }
}

#[async_trait]
impl StorageBackend for ObservedZoneMapStore {
    async fn get_opts(&self, path: &Path, options: GetOptions) -> StoreResult<GetResult> {
        let is_manifest = path
            .filename()
            .is_some_and(|name| name.ends_with(".manifest"));
        let is_zonemap = path.filename() == Some(ZONEMAP_INDEX_FILENAME);
        let counter = if is_zonemap {
            &self.probe.index_reads
        } else if is_manifest && self.probe.track_manifests {
            &self.probe.manifest_reads
        } else {
            if is_manifest && !options.head {
                self.probe.manifest_reads.fetch_add(1, Ordering::SeqCst);
            }
            return self.store.get_opts(path, options).await;
        };

        if let Some(reads) = &self.probe.out_of_order_reads {
            if path == &reads.second {
                reads.second_failed.send_replace(true);
                return Err(StorageError::NotFound {
                    path: path.to_string(),
                    source: "injected missing index file".into(),
                });
            }
            if path == &reads.first {
                // Bounded wait so serial execution does not hang on RED proof.
                let mut rx = reads.second_failed.subscribe();
                let _ =
                    tokio::time::timeout(Duration::from_millis(250), rx.wait_for(|failed| *failed))
                        .await;
            }
            return self.store.get_opts(path, options).await;
        }

        if options.head {
            return self.store.get_opts(path, options).await;
        }

        counter.fetch_add(1, Ordering::SeqCst);
        let in_flight = self.probe.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.probe.peak.fetch_max(in_flight, Ordering::SeqCst);
        if is_zonemap && self.probe.hold_until > 1 {
            let _ = tokio::time::timeout(Duration::from_millis(300), async {
                while self.probe.peak.load(Ordering::SeqCst) < self.probe.hold_until {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await;
        }
        let result = self.store.get_opts(path, options).await;
        self.probe.in_flight.fetch_sub(1, Ordering::SeqCst);
        result
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[std::ops::Range<u64>],
    ) -> StoreResult<Vec<bytes::Bytes>> {
        self.store.get_ranges(location, ranges).await
    }

    async fn put_opts(
        &self,
        path: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> StoreResult<PutResult> {
        self.store.put_opts(path, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        path: &Path,
        opts: PutMultipartOptions,
    ) -> StoreResult<Box<dyn MultipartUpload>> {
        self.store.put_multipart_opts(path, opts).await
    }

    fn delete_stream(
        &self,
        paths: BoxStream<'static, StoreResult<Path>>,
    ) -> BoxStream<'static, StoreResult<Path>> {
        self.store.delete_stream(paths)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, StoreResult<ObjectMeta>> {
        self.store.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, StoreResult<ObjectMeta>> {
        self.store.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StoreResult<ListResult> {
        self.store.list_with_delimiter(prefix).await
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: PaginatedListOptions,
    ) -> StoreResult<PaginatedListResult> {
        self.store.list_paginated(prefix, options).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> StoreResult<()> {
        self.store.copy_opts(from, to, options).await
    }

    async fn rename_opts(&self, from: &Path, to: &Path, options: RenameOptions) -> StoreResult<()> {
        self.store.rename_opts(from, to, options).await
    }
}

async fn write_zonemap_fixture(
    uri: &str,
    num_fragments: usize,
    rows_per_fragment: usize,
    rows_per_zone_by_segment: &[u64],
    params: WriteParams,
) -> Dataset {
    assert_eq!(rows_per_zone_by_segment.len(), num_fragments);
    let total_rows = (num_fragments * rows_per_fragment) as i64;
    let base_schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));
    let batch = RecordBatch::try_new(
        base_schema.clone(),
        vec![Arc::new(Int64Array::from_iter_values(0..total_rows)) as ArrayRef],
    )
    .unwrap();
    let batch = if params.enable_v2_manifest_paths {
        batch
    } else {
        // Keep the index section outside the manifest tail read during checkout.
        let schema = base_schema.as_ref().clone().with_metadata(HashMap::from([(
            "padding".to_owned(),
            "x".repeat(8 * 1024),
        )]));
        batch.with_schema(Arc::new(schema)).unwrap()
    };
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        uri,
        Some(WriteParams {
            max_rows_per_file: rows_per_fragment,
            ..params
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.fragments().len(), num_fragments);

    let mut segments = Vec::with_capacity(num_fragments);
    for (frag_id, &rows_per_zone) in rows_per_zone_by_segment.iter().enumerate() {
        let index_params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap)
            .with_params(&json!({"rows_per_zone": rows_per_zone}));
        segments.push(
            dataset
                .create_index_builder(&["x"], IndexType::Scalar, &index_params)
                .name(INDEX_NAME.to_string())
                .fragments(vec![frag_id as u32])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    dataset
        .commit_existing_index_segments(INDEX_NAME, "x", segments)
        .await
        .unwrap();
    dataset
}

async fn load_cold(
    uri: &str,
    version: u64,
    io_parallelism: usize,
    probe: Arc<ZoneMapReadProbe>,
    block_size: Option<usize>,
) -> Dataset {
    DatasetBuilder::from_uri(uri)
        .with_session(Arc::new(Session::default()))
        .with_version(version)
        .with_store_params(StorageParams {
            block_size,
            io_parallelism: Some(io_parallelism),
            backend_wrappers: vec![Arc::new(ZoneMapReadWrapper(probe))],
            ..Default::default()
        })
        .load()
        .await
        .unwrap()
}

#[rstest]
#[case::limited(1, 1, 1)]
#[case::pair(2, 2, 2)]
#[case::overlapping(4, 2, 4)]
#[tokio::test]
async fn test_zonemap_statistics_opens_segments_concurrently_within_primary_cap(
    #[case] io_parallelism: usize,
    #[case] expected_min: usize,
    #[case] expected_max: usize,
) {
    const SEGMENTS: usize = 8;
    let dir = TempStrDir::default();
    let rows_per_zone = vec![2u64; SEGMENTS];
    let dataset = write_zonemap_fixture(
        dir.as_str(),
        SEGMENTS,
        4,
        &rows_per_zone,
        WriteParams::default(),
    )
    .await;
    let version = dataset.version_id();

    let baseline_probe = Arc::new(ZoneMapReadProbe::new(1, false));
    let baseline = load_cold(dir.as_str(), version, 1, baseline_probe, None).await;
    let expected_range = baseline.statistics().column_value_range("x").await.unwrap();
    let expected_zones = baseline
        .statistics()
        .zone_statistics(INDEX_NAME)
        .await
        .unwrap();

    // Check column_value_range on a fresh cold session.
    let range_probe = Arc::new(ZoneMapReadProbe::new(io_parallelism, false));
    let range_ds = load_cold(
        dir.as_str(),
        version,
        io_parallelism,
        range_probe.clone(),
        None,
    )
    .await;
    range_probe.reset();
    let actual_range = range_ds.statistics().column_value_range("x").await.unwrap();
    let range_peak = range_probe.peak.load(Ordering::SeqCst);
    assert_eq!(actual_range, expected_range);
    assert!(
        (expected_min..=expected_max).contains(&range_peak),
        "column_value_range peak {range_peak} not in {expected_min}..={expected_max}"
    );

    // Check zone_statistics on a fresh cold session.
    let zones_probe = Arc::new(ZoneMapReadProbe::new(io_parallelism, false));
    let zones_ds = load_cold(
        dir.as_str(),
        version,
        io_parallelism,
        zones_probe.clone(),
        None,
    )
    .await;
    zones_probe.reset();
    let actual_zones = zones_ds
        .statistics()
        .zone_statistics(INDEX_NAME)
        .await
        .unwrap();
    let zones_peak = zones_probe.peak.load(Ordering::SeqCst);
    assert_eq!(actual_zones, expected_zones);
    assert!(
        (expected_min..=expected_max).contains(&zones_peak),
        "zone_statistics peak {zones_peak} not in {expected_min}..={expected_max}"
    );
}

#[tokio::test]
async fn test_zonemap_statistics_respects_registered_remote_base_cap() {
    const SEGMENTS: usize = 6;
    let base_uri = format!("shared-memory://zonemap-base-{}/table", Uuid::new_v4());
    let clone_dir = TempStrDir::default();
    let rows_per_zone = vec![2u64; SEGMENTS];
    let mut source = write_zonemap_fixture(
        &base_uri,
        SEGMENTS,
        4,
        &rows_per_zone,
        WriteParams::default(),
    )
    .await;
    let source_version = source.version_id();
    let expected_range = source.statistics().column_value_range("x").await.unwrap();
    let expected_zones = source
        .statistics()
        .zone_statistics(INDEX_NAME)
        .await
        .unwrap();

    source
        .shallow_clone(clone_dir.as_str(), source_version, None)
        .await
        .unwrap();

    let load_clone = |probe: Arc<ZoneMapReadProbe>| {
        let clone_uri = clone_dir.as_str();
        let base_uri = base_uri.as_str();
        async move {
            DatasetBuilder::from_uri(clone_uri)
                .with_session(Arc::new(Session::default()))
                .with_store_params(StorageParams {
                    io_parallelism: Some(8),
                    ..Default::default()
                })
                .with_base_store_params(
                    base_uri,
                    StorageParams {
                        io_parallelism: Some(2),
                        backend_wrappers: vec![Arc::new(ZoneMapReadWrapper(probe))],
                        ..Default::default()
                    },
                )
                .load()
                .await
                .unwrap()
        }
    };

    let range_probe = Arc::new(ZoneMapReadProbe::new(2, false));
    let range_ds = load_clone(range_probe.clone()).await;
    let segments = range_ds.load_indices_by_name(INDEX_NAME).await.unwrap();
    assert_eq!(segments.len(), SEGMENTS);
    assert!(segments.iter().all(|segment| segment.base_id.is_some()));

    range_probe.reset();
    let actual_range = range_ds.statistics().column_value_range("x").await.unwrap();
    let range_peak = range_probe.peak.load(Ordering::SeqCst);
    assert_eq!(actual_range, expected_range);
    assert_eq!(
        range_peak, 2,
        "column_value_range must respect registered base cap of 2"
    );

    let zones_probe = Arc::new(ZoneMapReadProbe::new(2, false));
    let zones_ds = load_clone(zones_probe.clone()).await;
    zones_probe.reset();
    let actual_zones = zones_ds
        .statistics()
        .zone_statistics(INDEX_NAME)
        .await
        .unwrap();
    let zones_peak = zones_probe.peak.load(Ordering::SeqCst);
    assert_eq!(actual_zones, expected_zones);
    assert_eq!(
        zones_peak, 2,
        "zone_statistics must respect registered base cap of 2"
    );
}

#[tokio::test]
async fn test_zonemap_statistics_first_error_order_is_deterministic() {
    let dir = TempStrDir::default();
    let dataset = write_zonemap_fixture(dir.as_str(), 2, 2, &[1, 1], WriteParams::default()).await;
    let segments = dataset.load_indices_by_name(INDEX_NAME).await.unwrap();
    assert_eq!(segments.len(), 2);
    let path = |segment: &IndexMetadata| {
        dataset
            .indices_dir()
            .join(segment.uuid.to_string())
            .join(ZONEMAP_INDEX_FILENAME)
    };
    let [first, second] = [path(&segments[0]), path(&segments[1])];
    let store = dataset.storage(None).await.unwrap();
    store.delete(&first).await.unwrap();
    store.delete(&second).await.unwrap();

    let make_probe = || {
        let (second_failed, second_failed_rx) = watch::channel(false);
        let probe = Arc::new(ZoneMapReadProbe {
            out_of_order_reads: Some(OutOfOrderIndexReads {
                first: first.clone(),
                second: second.clone(),
                second_failed,
            }),
            ..Default::default()
        });
        (probe, second_failed_rx)
    };

    let (range_probe, range_second_failed) = make_probe();
    let range_ds = load_cold(dir.as_str(), dataset.version_id(), 2, range_probe, None).await;
    let range_err = tokio::time::timeout(
        Duration::from_secs(2),
        range_ds.statistics().column_value_range("x"),
    )
    .await
    .expect("column_value_range did not finish")
    .unwrap_err();
    assert!(range_err.is_not_found(), "{range_err}");
    assert!(
        range_err.to_string().contains(first.as_ref()),
        "expected segment 0 error, got: {range_err}"
    );
    assert!(
        *range_second_failed.borrow(),
        "expected segment 1 to fail before column_value_range returned segment 0 error"
    );

    let (zones_probe, zones_second_failed) = make_probe();
    let zones_ds = load_cold(dir.as_str(), dataset.version_id(), 2, zones_probe, None).await;
    let zones_err = tokio::time::timeout(
        Duration::from_secs(2),
        zones_ds.statistics().zone_statistics(INDEX_NAME),
    )
    .await
    .expect("zone_statistics did not finish")
    .unwrap_err();
    assert!(zones_err.is_not_found(), "{zones_err}");
    assert!(
        zones_err.to_string().contains(first.as_ref()),
        "expected segment 0 error, got: {zones_err}"
    );
    assert!(
        *zones_second_failed.borrow(),
        "expected segment 1 to fail before zone_statistics returned segment 0 error"
    );
}

#[tokio::test]
async fn test_zonemap_statistics_mixed_rows_per_zone_metadata_and_ordering() {
    // Mixed rows_per_zone across segments omits metadata and preserves segment order.
    let mixed_dir = TempStrDir::default();
    let mixed_ds =
        write_zonemap_fixture(mixed_dir.as_str(), 3, 4, &[2, 4, 2], WriteParams::default()).await;
    let mixed_cold = load_cold(
        mixed_dir.as_str(),
        mixed_ds.version_id(),
        3,
        Arc::new(ZoneMapReadProbe::new(1, false)),
        None,
    )
    .await;
    let mixed_zones = mixed_cold
        .statistics()
        .zone_statistics(INDEX_NAME)
        .await
        .unwrap();
    assert_eq!(mixed_zones.num_columns(), 8);
    assert!(
        mixed_zones
            .schema()
            .metadata()
            .get("rows_per_zone")
            .is_none(),
        "mixed rows_per_zone must omit rows_per_zone schema metadata"
    );
    let mixed_fragment_ids = mixed_zones
        .column_by_name("fragment_id")
        .unwrap()
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap();
    let expected_mixed: &[u64] = &[0, 0, 1, 2, 2];
    assert_eq!(mixed_fragment_ids.values().as_ref(), expected_mixed);
    assert_eq!(
        mixed_cold
            .statistics()
            .column_value_range("x")
            .await
            .unwrap(),
        Some((ScalarValue::Int64(Some(0)), ScalarValue::Int64(Some(11))))
    );
}

#[tokio::test]
async fn test_zonemap_statistics_early_exit_skips_index_reads() {
    {
        // Uncovered appended fragment yields None without opening ZoneMap files.
        let dir = TempStrDir::default();
        let mut dataset =
            write_zonemap_fixture(dir.as_str(), 2, 2, &[2, 2], WriteParams::default()).await;
        let extra_schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));
        let extra_batch = RecordBatch::try_new(
            extra_schema.clone(),
            vec![Arc::new(Int64Array::from_iter_values([100])) as ArrayRef],
        )
        .unwrap();
        dataset
            .append(
                RecordBatchIterator::new([Ok(extra_batch)], extra_schema),
                None,
            )
            .await
            .unwrap();
        let version = dataset.version_id();
        drop(dataset);
        let probe = Arc::new(ZoneMapReadProbe::new(1, false));
        let cold = load_cold(dir.as_str(), version, 2, probe.clone(), None).await;
        probe.reset();
        assert_eq!(
            cold.statistics().column_value_range("x").await.unwrap(),
            None
        );
        assert_eq!(probe.index_reads.load(Ordering::SeqCst), 0);
    }

    {
        // Overlay staleness yields None without opening ZoneMap files.
        let dir = TempStrDir::default();
        let base = write_zonemap_fixture(dir.as_str(), 2, 2, &[2, 2], WriteParams::default()).await;
        let mut overlay = base
            .get_fragment(0)
            .unwrap()
            .write_overlay(&base.schema().project_by_ids(&[FieldId::from(0)], true))
            .await
            .unwrap();
        let values = record_batch!(("_rowaddr", UInt64, [0]), ("x", Int64, [999])).unwrap();
        overlay.write_batch(&values).await.unwrap();
        let group = overlay.finish().await.unwrap().unwrap();
        let read_version = base.version().version;
        let overlaid = Dataset::commit(
            Arc::new(base),
            Operation::DataOverlay {
                groups: vec![group],
            },
            Some(read_version),
            None,
            None,
            Arc::new(Session::default()),
            false,
        )
        .await
        .unwrap();
        let version = overlaid.version_id();
        drop(overlaid);
        let probe = Arc::new(ZoneMapReadProbe::new(1, false));
        let cold = load_cold(dir.as_str(), version, 2, probe.clone(), None).await;
        probe.reset();
        assert_eq!(
            cold.statistics().column_value_range("x").await.unwrap(),
            None
        );
        assert_eq!(probe.index_reads.load(Ordering::SeqCst), 0);
    }
}

#[rstest]
#[case::limited(1, 1, 1)]
#[case::overlapping(4, 2, 4)]
#[tokio::test]
async fn test_zonemap_statistics_v1_manifest_no_etag_respects_io_cap(
    #[case] io_parallelism: usize,
    #[case] expected_min: usize,
    #[case] expected_max: usize,
) {
    const BLOCK_SIZE: usize = 4 * 1024;
    const SEGMENTS: usize = 8;
    let dir = TempStrDir::default();
    let rows_per_zone = vec![2u64; SEGMENTS];
    let dataset = write_zonemap_fixture(
        dir.as_str(),
        SEGMENTS,
        4,
        &rows_per_zone,
        WriteParams {
            enable_v2_manifest_paths: false,
            ..Default::default()
        },
    )
    .await;
    let version = dataset.version_id();

    let probe = Arc::new(ZoneMapReadProbe::new(io_parallelism, true));
    let reopened = load_cold(
        dir.as_str(),
        version,
        io_parallelism,
        probe.clone(),
        Some(BLOCK_SIZE),
    )
    .await;
    let location = reopened.manifest_location();
    assert_eq!(location.naming_scheme, ManifestNamingScheme::V1);
    assert!(location.e_tag.is_none());
    let manifest_size = dataset
        .storage(None)
        .await
        .unwrap()
        .size(&location.path)
        .await
        .unwrap();
    let index_section = reopened.manifest().index_section.unwrap() as u64;
    assert!(index_section < manifest_size.saturating_sub(BLOCK_SIZE as u64));

    probe.reset();
    let range = reopened.statistics().column_value_range("x").await.unwrap();
    assert_eq!(
        range,
        Some((ScalarValue::Int64(Some(0)), ScalarValue::Int64(Some(31))))
    );
    let range_peak = probe.peak.load(Ordering::SeqCst);
    let range_manifests = probe.manifest_reads.load(Ordering::SeqCst);
    assert!(range_manifests > 0);
    assert!(
        range_manifests < SEGMENTS,
        "expected O(1) manifest reads, got {range_manifests}"
    );
    assert!(
        (expected_min..=expected_max).contains(&range_peak),
        "combined peak {range_peak} not in {expected_min}..={expected_max}"
    );

    let zones_probe = Arc::new(ZoneMapReadProbe::new(io_parallelism, true));
    let zones_ds = load_cold(
        dir.as_str(),
        version,
        io_parallelism,
        zones_probe.clone(),
        Some(BLOCK_SIZE),
    )
    .await;
    zones_probe.reset();
    let zones = zones_ds
        .statistics()
        .zone_statistics(INDEX_NAME)
        .await
        .unwrap();
    assert_eq!(zones.num_rows(), SEGMENTS * 2);
    let zones_peak = zones_probe.peak.load(Ordering::SeqCst);
    let zones_manifests = zones_probe.manifest_reads.load(Ordering::SeqCst);
    assert!(zones_manifests > 0);
    assert!(
        zones_manifests < SEGMENTS,
        "expected O(1) manifest reads, got {zones_manifests}"
    );
    assert!(
        (expected_min..=expected_max).contains(&zones_peak),
        "combined peak {zones_peak} not in {expected_min}..={expected_max}"
    );
}
