// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Offline concurrency and parity tests for cleanup FRI resolution and
//! distributed cleanup planning.

use std::fmt;
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator};
use arrow_schema::{DataType, Field, Schema};
use chrono::{DateTime, TimeDelta, Utc};
use futures::stream::{self};
use futures::{StreamExt, TryStreamExt};
use lance::Dataset;
use lance::dataset::builder::DatasetBuilder;
use lance::dataset::cleanup::distributed::{
    CleanupMergeOutput, CleanupPlanHeader, CleanupRecord, CleanupWork, DistributedCleanupPlan,
    merge_partition, scan_partition,
};
use lance::dataset::cleanup::{CleanupPolicy, CleanupPolicyBuilder, PayloadMergeConfig};
use lance::dataset::{WriteMode, WriteParams};
use lance_core::utils::tempfile::TempStrDir;
use lance_derive::async_trait;
use lance_io::storage::{
    BackendWrapper, Error as StorageError, Metadata, Path, ReadOptions, ReadResponse,
    Result as OSResult, StatOptions, StorageBackend, StorageWriter, WriteCondition, WritePayload,
};
use lance_io::storage::{Storage, StorageParams, StorageRegistry};
use lance_table::feature_flags::FLAG_FRAGMENT_REUSE_INDEX;
use lance_table::format::pb::{ExternalFile, fragment_reuse_index_details as pb_fri};
use lance_table::format::{BasePath, DETACHED_VERSION_MASK, IndexMetadata, is_detached_version};
use lance_table::io::commit::{
    ManifestNamingScheme, write_manifest_file_to_path, write_version_hint,
};
use lance_table::system_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use lance_table_runtime::frag_reuse::encode_length_delimited_field;
use prost::Message;
use tracing::instrument::WithSubscriber;
use tracing_subscriber::layer::SubscriberExt;
use uuid::Uuid;

#[derive(Clone, Default)]
struct CapturedCleanupWarns(Arc<Mutex<Vec<String>>>);

impl CapturedCleanupWarns {
    fn entry_uuids(&self) -> Vec<String> {
        self.0.lock().unwrap().clone()
    }
}

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for CapturedCleanupWarns {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        if *event.metadata().level() != tracing::Level::WARN
            || event.metadata().target() != "lance::dataset::cleanup"
        {
            return;
        }
        let mut entry_uuid = None;
        event.record(
            &mut |field: &tracing::field::Field, value: &dyn fmt::Debug| {
                if field.name() == "entry_uuid" {
                    entry_uuid = Some(format!("{value:?}"));
                }
            },
        );
        if let Some(uuid) = entry_uuid {
            self.0.lock().unwrap().push(uuid);
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum FailureKind {
    Generic,
}

#[derive(Clone, Debug)]
struct InjectRule {
    substr: String,
    delay: Duration,
    fail: Option<FailureKind>,
}

/// Records peak concurrent non-HEAD `get_opts` calls matching `match_substr`,
/// optionally holding calls until `hold_until` overlap or injecting errors.
#[derive(Debug)]
struct ConcurrencyProbe {
    match_substr: &'static str,
    hold_until: usize,
    hold_timeout: Duration,
    sort_versions_v2: bool,
    rules: Vec<InjectRule>,
    in_flight: AtomicUsize,
    peak: AtomicUsize,
    seen_paths: Mutex<Vec<String>>,
}

impl ConcurrencyProbe {
    fn new(match_substr: &'static str, hold_until: usize) -> Arc<Self> {
        Arc::new(Self {
            match_substr,
            hold_until,
            hold_timeout: Duration::from_millis(150),
            sort_versions_v2: false,
            rules: Vec::new(),
            in_flight: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            seen_paths: Mutex::new(Vec::new()),
        })
    }

    fn with_sort_versions_v2(match_substr: &'static str, hold_until: usize) -> Arc<Self> {
        Arc::new(Self {
            match_substr,
            hold_until,
            hold_timeout: Duration::from_millis(150),
            sort_versions_v2: true,
            rules: Vec::new(),
            in_flight: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            seen_paths: Mutex::new(Vec::new()),
        })
    }

    fn with_rules(match_substr: &'static str, rules: Vec<InjectRule>) -> Arc<Self> {
        Arc::new(Self {
            match_substr,
            hold_until: 1,
            hold_timeout: Duration::from_millis(150),
            sort_versions_v2: true,
            rules,
            in_flight: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            seen_paths: Mutex::new(Vec::new()),
        })
    }

    fn peak(&self) -> usize {
        self.peak.load(Ordering::SeqCst)
    }

    fn seen_paths(&self) -> Vec<String> {
        self.seen_paths.lock().unwrap().clone()
    }

    fn clear_seen_paths(&self) {
        self.seen_paths.lock().unwrap().clear();
    }
}

struct InFlightGuard<'a>(&'a AtomicUsize);

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Thin wrapper so `Arc<ConcurrencyProbe>` shares atomics across clones.
#[derive(Debug)]
struct SharedProbe(Arc<ConcurrencyProbe>);

impl BackendWrapper for SharedProbe {
    fn wrap(&self, _store_prefix: &str, inner: Arc<dyn StorageBackend>) -> Arc<dyn StorageBackend> {
        Arc::new(ConcurrencyProbeStore {
            inner,
            probe: Arc::clone(&self.0),
        })
    }
}

#[derive(Debug)]
struct ConcurrencyProbeStore {
    inner: Arc<dyn StorageBackend>,
    probe: Arc<ConcurrencyProbe>,
}

impl fmt::Display for ConcurrencyProbeStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ConcurrencyProbeStore")
    }
}

#[async_trait]
impl StorageBackend for ConcurrencyProbeStore {
    fn capabilities(&self) -> lance_io::storage::Capabilities {
        self.inner.capabilities()
    }
    async fn write(
        &self,
        location: &Path,
        payload: WritePayload,
        options: WriteCondition,
    ) -> OSResult<Option<String>> {
        self.inner.write(location, payload, options).await
    }
    async fn writer(
        &self,
        location: &Path,
        options: WriteCondition,
    ) -> OSResult<Box<dyn StorageWriter>> {
        self.inner.writer(location, options).await
    }
    async fn stat(&self, location: &Path, options: StatOptions) -> OSResult<Metadata> {
        self.inner.stat(location, options).await
    }
    async fn read(&self, location: &Path, options: ReadOptions) -> OSResult<ReadResponse> {
        let probe = &self.probe;
        if !location.as_ref().contains(probe.match_substr) {
            return self.inner.read(location, options).await;
        }
        let path_str = location.to_string();
        {
            let mut seen = probe.seen_paths.lock().unwrap();
            seen.push(path_str.clone());
        }
        let matched = probe
            .rules
            .iter()
            .find(|rule| path_str.contains(&rule.substr))
            .cloned();
        if let Some(rule) = matched {
            if rule.delay > Duration::ZERO {
                tokio::time::sleep(rule.delay).await;
            }
            if let Some(FailureKind::Generic) = rule.fail {
                return Err(StorageError::Io {
                    status: None,
                    retryable: true,
                    source: format!("injected failure for {path_str}").into(),
                });
            }
        }
        let current = probe.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        let _guard = InFlightGuard(&probe.in_flight);
        probe.peak.fetch_max(current, Ordering::SeqCst);
        if probe.hold_until > 1 {
            // Serial runs never reach `hold_until` and time out cleanly.
            let _ = tokio::time::timeout(probe.hold_timeout, async {
                while probe.peak.load(Ordering::SeqCst) < probe.hold_until {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await;
        }
        self.inner.read(location, options).await
    }
    async fn delete(
        &self,
        targets: &[lance_io::storage::DeleteTarget],
    ) -> lance_io::storage::Result<lance_io::storage::DeleteReport> {
        self.inner.delete(targets).await
    }
    fn list(
        &self,
        req: lance_io::storage::ListRequest,
    ) -> futures::stream::BoxStream<'static, lance_io::storage::Result<lance_io::storage::ListPage>>
    {
        let prefix = req
            .prefix
            .as_deref()
            .and_then(|p| lance_io::storage::Path::parse(p).ok());
        let prefix = prefix.as_ref();
        let listing = self.inner.list(req);
        if !self.probe.sort_versions_v2 || prefix.is_none_or(|p| !p.as_ref().ends_with("_versions"))
        {
            return listing;
        }
        stream::once(async move {
            let mut items: Vec<Metadata> = listing
                .try_fold(Vec::new(), |mut items, page| async move {
                    items.extend(
                        lance_io::storage::PaginatedListResult::from(page)
                            .result
                            .objects,
                    );
                    Ok(items)
                })
                .await?;
            // V2 filenames invert version numbers, so ascending order is newest-first.
            items.sort_by(|a, b| a.location.as_ref().cmp(b.location.as_ref()));
            Ok::<_, StorageError>(lance_io::storage::ListPage {
                entries: items
                    .into_iter()
                    .map(|meta| lance_io::storage::ListEntry::Object {
                        meta,
                        raw_key: None,
                    })
                    .collect(),
                next_token: None,
            })
        })
        .boxed()
    }
    async fn copy(&self, from: &Path, to: &Path, options: WriteCondition) -> OSResult<()> {
        self.inner.copy(from, to, options).await
    }
    async fn rename(&self, from: &Path, to: &Path, options: WriteCondition) -> OSResult<()> {
        self.inner.rename(from, to, options).await
    }
}

fn id_batch(start: i32, len: usize) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let values = Int32Array::from_iter_values(start..start + len as i32);
    RecordBatch::try_new(schema, vec![Arc::new(values)]).unwrap()
}

async fn write_base_dataset(uri: &str, initial_bases: Option<Vec<BasePath>>) -> Dataset {
    let batch = id_batch(0, 4);
    let reader = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
    Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            enable_v2_manifest_paths: true,
            initial_bases,
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

async fn overwrite_dataset(dataset: Dataset, start: i32) -> Dataset {
    let batch = id_batch(start, 4);
    let reader = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
    Dataset::write(
        reader,
        Arc::new(dataset),
        Some(WriteParams {
            mode: WriteMode::Overwrite,
            enable_v2_manifest_paths: true,
            skip_auto_cleanup: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap()
}

fn build_fri_transition_bytes(map_id: &str, src_id: u64, dst_id: u64) -> Vec<u8> {
    let digest = |id: u64| pb_fri::FragmentDigest {
        id,
        physical_rows: 4,
        num_deleted_rows: 0,
    };
    let transition = pb_fri::Transition {
        sources: vec![digest(src_id)],
        destinations: vec![digest(dst_id)],
        mapping: Some(pb_fri::transition::Mapping::StablePartition(
            pb_fri::StablePartition {
                map_id: map_id.to_string(),
                map_size_bytes: 1,
                base_id: None,
            },
        )),
    };
    encode_length_delimited_field(2, &transition.encode_to_vec())
}

fn tagged_fri_metadata(
    uuid: Uuid,
    version: u64,
    index_version: i32,
    base_id: Option<u32>,
    value: Vec<u8>,
) -> IndexMetadata {
    IndexMetadata {
        uuid,
        fields: vec![],
        covering_fields: vec![],
        name: FRAG_REUSE_INDEX_NAME.to_string(),
        dataset_version: version,
        fragment_bitmap: None,
        index_details: Some(Arc::new(prost_types::Any {
            type_url: "/lance.table.FragmentReuseIndexDetails".to_string(),
            value,
        })),
        index_version,
        created_at: None,
        base_id,
        files: None,
        clustering_id: None,
        local_fragment_aliases: Default::default(),
        metadata: Default::default(),
        minor_version: 0,
    }
}

fn external_fri_metadata(
    uuid: Uuid,
    version: u64,
    index_version: i32,
    base_id: Option<u32>,
    content_len: usize,
) -> IndexMetadata {
    let value = encode_length_delimited_field(
        2,
        &ExternalFile {
            path: "frag_reuse_details.binpb".to_string(),
            offset: 0,
            size: content_len as u64,
        }
        .encode_to_vec(),
    );
    tagged_fri_metadata(uuid, version, index_version, base_id, value)
}

fn inline_fri_metadata(
    uuid: Uuid,
    version: u64,
    base_id: Option<u32>,
    content: &[u8],
) -> IndexMetadata {
    let value = encode_length_delimited_field(1, content);
    tagged_fri_metadata(uuid, version, 1, base_id, value)
}

async fn write_version_manifest(
    store: &Storage,
    base: &Path,
    template: &lance_table::format::Manifest,
    version: u64,
    ts: DateTime<Utc>,
    indices: Option<Vec<IndexMetadata>>,
) {
    let mut manifest = template.clone();
    manifest.version = version;
    manifest.index_section = None;
    manifest.set_timestamp(ts.timestamp_nanos_opt().unwrap() as u128);
    if indices.is_some() {
        manifest.reader_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
        manifest.writer_feature_flags |= FLAG_FRAGMENT_REUSE_INDEX;
    }
    let path = ManifestNamingScheme::V2.manifest_path(base, version);
    write_manifest_file_to_path(store, &mut manifest, indices, &path, None)
        .await
        .unwrap();
    if !is_detached_version(version) {
        write_version_hint(store, base, version).await;
    }
}

async fn store_and_base(uri: &str) -> (Arc<Storage>, Path) {
    Storage::from_uri_and_params(
        Arc::new(StorageRegistry::default()),
        uri,
        &StorageParams::default(),
    )
    .await
    .unwrap()
}

async fn put_fri_details(store: &Storage, base: &Path, uuid: Uuid, content: &[u8]) {
    let path = base
        .clone()
        .join("_indices")
        .join(uuid.to_string())
        .join("frag_reuse_details.binpb");
    store.put(&path, content).await.unwrap();
}

async fn put_fri_map(store: &Storage, base: &Path, map_id: &str, bytes: &[u8]) {
    let path = base.clone().join("_fri").join(map_id).join("map.bin");
    store.put(&path, bytes).await.unwrap();
}

async fn open_with_probe(
    uri: &str,
    io_parallelism: usize,
    probe: Arc<ConcurrencyProbe>,
) -> Dataset {
    DatasetBuilder::from_uri(uri)
        .with_store_params(StorageParams {
            io_parallelism: Some(io_parallelism),
            backend_wrappers: vec![Arc::new(SharedProbe(probe))],
            ..Default::default()
        })
        .load()
        .await
        .unwrap()
}

async fn run_distributed_deletes(
    dataset: &Dataset,
    plan: &DistributedCleanupPlan,
) -> Vec<(String, String)> {
    let header = CleanupPlanHeader::decode(&plan.header().encode().unwrap()).unwrap();
    let partitions = header.partitions().get();
    let mut controls = Vec::new();
    let mut groups: Vec<Vec<CleanupRecord>> = vec![vec![]; partitions as usize];
    let mut work_stream = plan.work();
    while let Some(work) = work_stream.try_next().await.unwrap() {
        let work = CleanupWork::decode(&header, &work.encode().unwrap()).unwrap();
        let records: Vec<CleanupRecord> = scan_partition(dataset, &header, work, None)
            .try_collect()
            .await
            .unwrap();
        for record in records {
            let part = record.partition(&header).unwrap();
            let decoded = CleanupRecord::decode(&header, part, &record.encode().unwrap()).unwrap();
            match part {
                None => controls.push(decoded),
                Some(p) => groups[p as usize].push(decoded),
            }
        }
    }
    let summary = plan
        .finish_scan(stream::iter(controls.into_iter().map(Ok)).boxed())
        .await
        .unwrap();
    let mut deletes = Vec::new();
    for (partition, group) in groups.into_iter().enumerate() {
        let mut merged = merge_partition(
            &header,
            &summary,
            partition as u32,
            PayloadMergeConfig::default(),
            stream::iter(group.into_iter().map(Ok)).boxed(),
        );
        while let Some(output) = merged.try_next().await.unwrap() {
            if let CleanupMergeOutput::Delete(record) = output {
                deletes.push((format!("{:?}", record.stage()), record.path().to_string()));
            }
        }
    }
    deletes.sort();
    deletes
}

fn fri_candidates(
    explanation: &lance::dataset::cleanup::CleanupExplanation,
) -> Vec<(String, bool)> {
    let mut entries: Vec<(String, bool)> = explanation
        .candidate_files
        .iter()
        .filter(|file| file.path.contains("_fri/"))
        .map(|file| (file.path.clone(), file.unverified))
        .collect();
    entries.sort();
    entries
}

#[tokio::test]
async fn test_resolve_frag_reuse_map_ids_runs_concurrently_within_primary_cap() {
    let dir = TempStrDir::default();
    let base_ds = write_base_dataset(dir.as_str(), None).await;
    let (store, base_path) = store_and_base(dir.as_str()).await;
    let template = base_ds.manifest().clone();
    let now = Utc::now();

    // 4 expiring versions (2..=5) and 4 retained versions (6..=9), each with its
    // own externalized tagged FRI entry.
    let map_id = |i: u64| Uuid::from_u128(0x1000 + u128::from(i)).to_string();
    for i in 0..8u64 {
        let version = 2 + i;
        let uuid = Uuid::from_u128(u128::from(i) + 1);
        let id = map_id(i);
        let content = build_fri_transition_bytes(&id, 100 + i, 200 + i);
        put_fri_details(&store, &base_path, uuid, &content).await;
        put_fri_map(&store, &base_path, &id, b"map").await;

        let ts = if i < 4 {
            now - TimeDelta::try_days(10).unwrap()
        } else {
            now - TimeDelta::try_days(1).unwrap()
        };
        let entry = external_fri_metadata(uuid, version, 1, None, content.len());
        write_version_manifest(
            &store,
            &base_path,
            &template,
            version,
            ts,
            Some(vec![entry]),
        )
        .await;
    }
    put_fri_map(&store, &base_path, "orphan-map", b"orphan").await;

    // Use `before_timestamp` (not `before_version`) so expiring manifests are
    // still read and all 8 FRI entries enter `resolve_frag_reuse_map_ids`.
    let policy = CleanupPolicyBuilder::default()
        .before_timestamp(now - TimeDelta::try_days(5).unwrap())
        .delete_unverified(true)
        .build();

    let mut expected_fri = None;
    for cap in [1usize, 2, 4] {
        let probe = ConcurrencyProbe::new("frag_reuse_details.binpb", cap);
        let ds = open_with_probe(dir.as_str(), cap, Arc::clone(&probe)).await;
        let explanation = ds.cleanup(policy.clone()).explain().await.unwrap();
        let peak = probe.peak();
        match cap {
            1 => assert_eq!(peak, 1, "cap=1 must stay serial"),
            2 => assert_eq!(peak, 2, "cap=2 must resolve two FRI entries concurrently"),
            4 => assert!(
                (2..=4).contains(&peak),
                "cap=4 must run concurrently within cap, got {peak}"
            ),
            _ => unreachable!(),
        }
        let fri = fri_candidates(&explanation);
        assert!(
            fri.iter()
                .any(|(path, unverified)| path.ends_with("orphan-map/map.bin") && *unverified),
            "expected orphan row map in {fri:?}"
        );
        for i in 0..4 {
            assert!(
                fri.iter().any(|(path, unverified)| {
                    path.ends_with(&format!("{}/map.bin", map_id(i))) && !*unverified
                }),
                "expected expiring map-{i:02} as verified candidate in {fri:?}"
            );
        }
        for i in 4..8 {
            assert!(
                fri.iter()
                    .all(|(path, _)| !path.ends_with(&format!("{}/map.bin", map_id(i)))),
                "retained map-{i:02} must not be deleted: {fri:?}"
            );
        }
        match &expected_fri {
            None => expected_fri = Some(fri),
            Some(expected) => assert_eq!(&fri, expected),
        }
    }
}

#[tokio::test]
async fn test_resolve_frag_reuse_map_ids_respects_tighter_remote_base_cap() {
    let primary_dir = TempStrDir::default();
    let base_dir = TempStrDir::default();
    let base_ds = write_base_dataset(
        primary_dir.as_str(),
        Some(vec![BasePath::new(1, base_dir.to_string(), None, true)]),
    )
    .await;
    let (primary_store, primary_path) = store_and_base(primary_dir.as_str()).await;
    let (remote_store, remote_path) = store_and_base(base_dir.as_str()).await;
    let template = base_ds.manifest().clone();
    let now = Utc::now();

    for i in 0..6u64 {
        let version = 2 + i;
        let uuid = Uuid::from_u128(0x100 + u128::from(i));
        let map_id = Uuid::from_u128(0x2000 + u128::from(i)).to_string();
        let content = build_fri_transition_bytes(&map_id, 10 + i, 20 + i);
        put_fri_details(&remote_store, &remote_path, uuid, &content).await;
        let entry = external_fri_metadata(uuid, version, 1, Some(1), content.len());
        write_version_manifest(
            &primary_store,
            &primary_path,
            &template,
            version,
            now,
            Some(vec![entry]),
        )
        .await;
    }

    let base_probe = ConcurrencyProbe::new("frag_reuse_details.binpb", 2);
    let ds = DatasetBuilder::from_uri(primary_dir.as_str())
        .with_store_params(StorageParams {
            io_parallelism: Some(8),
            ..Default::default()
        })
        .with_base_store_params(
            base_dir.as_str(),
            StorageParams {
                io_parallelism: Some(2),
                backend_wrappers: vec![Arc::new(SharedProbe(Arc::clone(&base_probe)))],
                ..Default::default()
            },
        )
        .load()
        .await
        .unwrap();

    let policy = CleanupPolicyBuilder::default()
        .delete_unverified(true)
        .build();
    ds.cleanup(policy).explain().await.unwrap();
    let peak = base_probe.peak();
    assert!(
        peak > 1 && peak <= 2,
        "remote base peak must obey tighter cap=2 while running concurrently, got {peak}"
    );
    assert_eq!(
        base_probe.seen_paths().len(),
        6,
        "all 6 remote FRI details must be read"
    );
}

#[tokio::test]
async fn test_resolve_frag_reuse_map_ids_fail_closed_detached_skip_and_inline_fallback() {
    let policy = CleanupPolicyBuilder::default()
        .delete_unverified(true)
        .build();

    // Case A: both UUIDs fail fatally; `uuid_small` is delayed 40 ms while
    // `uuid_large` fails immediately. Error handling must stay deterministic in
    // UUID order and log only `uuid_small`.
    {
        let dir = TempStrDir::default();
        let base_ds = write_base_dataset(dir.as_str(), None).await;
        let (store, base_path) = store_and_base(dir.as_str()).await;
        let template = base_ds.manifest().clone();
        let now = Utc::now();

        let uuid_small = Uuid::from_u128(1);
        let uuid_large = Uuid::from_u128(2);
        let content_small = build_fri_transition_bytes(&Uuid::from_u128(0x3001).to_string(), 1, 2);
        let content_large = build_fri_transition_bytes(&Uuid::from_u128(0x3002).to_string(), 3, 4);
        put_fri_details(&store, &base_path, uuid_small, &content_small).await;
        put_fri_details(&store, &base_path, uuid_large, &content_large).await;
        put_fri_map(&store, &base_path, "orphan-a", b"orphan").await;

        let entry_small = external_fri_metadata(uuid_small, 2, 1, None, content_small.len());
        let entry_large = external_fri_metadata(uuid_large, 3, 1, None, content_large.len());
        write_version_manifest(
            &store,
            &base_path,
            &template,
            2,
            now,
            Some(vec![entry_small]),
        )
        .await;
        write_version_manifest(
            &store,
            &base_path,
            &template,
            3,
            now,
            Some(vec![entry_large]),
        )
        .await;

        let probe = ConcurrencyProbe::with_rules(
            "frag_reuse_details.binpb",
            vec![
                InjectRule {
                    substr: uuid_small.to_string(),
                    delay: Duration::from_millis(40),
                    fail: Some(FailureKind::Generic),
                },
                InjectRule {
                    substr: uuid_large.to_string(),
                    delay: Duration::ZERO,
                    fail: Some(FailureKind::Generic),
                },
            ],
        );
        let ds = open_with_probe(dir.as_str(), 4, Arc::clone(&probe)).await;
        let warns = CapturedCleanupWarns::default();
        let subscriber = tracing_subscriber::registry().with(warns.clone());
        let explanation = ds
            .cleanup(policy.clone())
            .explain()
            .with_subscriber(subscriber)
            .await
            .unwrap();
        assert!(
            fri_candidates(&explanation).is_empty(),
            "fatal FRI failure must skip _fri/ GC"
        );
        let seen = probe.seen_paths();
        assert!(
            seen.iter()
                .any(|path| path.contains(&uuid_small.to_string())),
            "smallest UUID entry must have been read: {seen:?}"
        );
        assert!(
            seen.iter()
                .any(|path| path.contains(&uuid_large.to_string())),
            "larger UUID entry must have been attempted concurrently: {seen:?}"
        );
        assert_eq!(
            warns.entry_uuids(),
            vec![uuid_small.to_string()],
            "expected warn! to report only smallest UUID"
        );
    }

    // Case B: detached-only entry with missing details is skipped; attached
    // entries still resolve and allow `_fri/` GC.
    {
        let dir = TempStrDir::default();
        let base_ds = write_base_dataset(dir.as_str(), None).await;
        let (store, base_path) = store_and_base(dir.as_str()).await;
        let template = base_ds.manifest().clone();
        let now = Utc::now();

        let uuid_attached = Uuid::from_u128(10);
        let map_kept = Uuid::from_u128(0x3100).to_string();
        let content_attached = build_fri_transition_bytes(&map_kept, 1, 2);
        put_fri_details(&store, &base_path, uuid_attached, &content_attached).await;
        put_fri_map(&store, &base_path, &map_kept, b"kept").await;
        put_fri_map(&store, &base_path, "orphan-b", b"orphan").await;

        let attached_entry =
            external_fri_metadata(uuid_attached, 2, 1, None, content_attached.len());
        write_version_manifest(
            &store,
            &base_path,
            &template,
            2,
            now,
            Some(vec![attached_entry]),
        )
        .await;

        let detached_version = DETACHED_VERSION_MASK | 1;
        let detached_uuid = Uuid::from_u128(11);
        let missing_entry = external_fri_metadata(detached_uuid, detached_version, 1, None, 16);
        write_version_manifest(
            &store,
            &base_path,
            &template,
            detached_version,
            now,
            Some(vec![missing_entry]),
        )
        .await;

        let probe = ConcurrencyProbe::new("frag_reuse_details.binpb", 1);
        let ds = open_with_probe(dir.as_str(), 4, Arc::clone(&probe)).await;
        let explanation = ds.cleanup(policy.clone()).explain().await.unwrap();
        let seen = probe.seen_paths();
        assert!(
            seen.iter()
                .any(|path| path.contains(&detached_uuid.to_string())),
            "detached FRI entry must have been attempted and skipped: {seen:?}"
        );
        let fri = fri_candidates(&explanation);
        assert!(
            fri.iter()
                .any(|(path, unverified)| path.ends_with("orphan-b/map.bin") && *unverified),
            "detached NotFound must not disable _fri/ GC: {fri:?}"
        );
        assert!(
            fri.iter()
                .all(|(path, _)| !path.ends_with(&format!("{map_kept}/map.bin"))),
            "attached FRI map must stay protected: {fri:?}"
        );
    }

    // Case C: inline entry with an unresolvable `base_id` falls back to cap=1
    // in the pre-pass and still succeeds.
    {
        let dir = TempStrDir::default();
        let base_ds = write_base_dataset(dir.as_str(), None).await;
        let (store, base_path) = store_and_base(dir.as_str()).await;
        let template = base_ds.manifest().clone();
        let now = Utc::now();

        for i in 0..3u64 {
            let version = 2 + i;
            let uuid = Uuid::from_u128(20 + u128::from(i));
            let content = build_fri_transition_bytes(
                &Uuid::from_u128(0x3200 + u128::from(i)).to_string(),
                1 + i,
                2 + i,
            );
            put_fri_details(&store, &base_path, uuid, &content).await;
            let entry = external_fri_metadata(uuid, version, 1, None, content.len());
            write_version_manifest(
                &store,
                &base_path,
                &template,
                version,
                now,
                Some(vec![entry]),
            )
            .await;
        }
        let inline_kept = Uuid::from_u128(0x3300).to_string();
        let inline_content = build_fri_transition_bytes(&inline_kept, 50, 51);
        let inline_entry = inline_fri_metadata(Uuid::from_u128(23), 5, Some(999), &inline_content);
        write_version_manifest(
            &store,
            &base_path,
            &template,
            5,
            now,
            Some(vec![inline_entry]),
        )
        .await;
        put_fri_map(&store, &base_path, &inline_kept, b"inline").await;
        put_fri_map(&store, &base_path, "orphan-c", b"orphan").await;

        let probe = ConcurrencyProbe::new("frag_reuse_details.binpb", 2);
        let ds = open_with_probe(dir.as_str(), 4, Arc::clone(&probe)).await;
        let explanation = ds.cleanup(policy).explain().await.unwrap();
        let fri = fri_candidates(&explanation);
        assert!(
            fri.iter()
                .any(|(path, unverified)| path.ends_with("orphan-c/map.bin") && *unverified),
            "inline entry with unresolvable base_id must still allow _fri/ GC: {fri:?}"
        );
        assert!(
            fri.iter()
                .all(|(path, _)| !path.ends_with(&format!("{inline_kept}/map.bin"))),
            "inline FRI map must stay protected: {fri:?}"
        );
        assert_eq!(
            probe.peak(),
            1,
            "unresolvable base_id must fall back to cap=1"
        );
    }
}

#[tokio::test]
async fn test_plan_distributed_thinning_reads_manifests_concurrently_within_cap() {
    let dir = TempStrDir::default();
    let base_ds = write_base_dataset(dir.as_str(), None).await;
    let (store, base_path) = store_and_base(dir.as_str()).await;
    let template = base_ds.manifest().clone();

    let now = Utc::now();
    let hour_secs = (now.timestamp() / 3600) * 3600;
    let bucket_ts = |days_ago: i64, mins: i64| -> DateTime<Utc> {
        DateTime::<Utc>::from_timestamp(hour_secs - days_ago * 86_400 + mins * 60, 0).unwrap()
    };

    // Versions 2..=10 span three hourly buckets (survivors: 4, 7, 10; expired: 2, 3, 5, 6, 8, 9).
    let schedule = [
        (2u64, bucket_ts(10, 0)),
        (3, bucket_ts(10, 10)),
        (4, bucket_ts(10, 20)),
        (5, bucket_ts(9, 0)),
        (6, bucket_ts(9, 10)),
        (7, bucket_ts(9, 20)),
        (8, bucket_ts(8, 0)),
        (9, bucket_ts(8, 10)),
        (10, bucket_ts(8, 20)),
        (11, now - TimeDelta::try_hours(1).unwrap()),
        (12, now),
    ];
    for (version, ts) in schedule {
        write_version_manifest(&store, &base_path, &template, version, ts, None).await;
    }

    let mut expected_deletes = None;
    for cap in [1usize, 2, 4] {
        let probe = ConcurrencyProbe::new(".manifest", cap);
        let ds = open_with_probe(dir.as_str(), cap, Arc::clone(&probe)).await;
        let plan = ds
            .cleanup(CleanupPolicy::default())
            .with_keep_one(Duration::from_secs(3600), Duration::from_secs(2 * 86_400))
            .unwrap()
            .plan_distributed(NonZeroU32::new(4).unwrap(), None)
            .await
            .unwrap();
        let peak = probe.peak();
        match cap {
            1 => assert_eq!(peak, 1, "cap=1 must stay serial"),
            2 => assert_eq!(peak, 2, "cap=2 must read two manifests concurrently"),
            4 => assert!(
                (2..=4).contains(&peak),
                "cap=4 must read manifests concurrently within cap, got {peak}"
            ),
            _ => unreachable!(),
        }
        let deletes = run_distributed_deletes(&ds, &plan).await;
        for expired_ver in [2u64, 3, 5, 6, 8, 9] {
            let suffix = ManifestNamingScheme::V2
                .manifest_path(&Path::from(""), expired_ver)
                .to_string();
            assert!(
                deletes
                    .iter()
                    .any(|(stage, path)| stage == "Manifests" && path.ends_with(&suffix)),
                "expected expired version {expired_ver} in deletes: {deletes:?}"
            );
        }
        for kept_ver in [1u64, 4, 7, 10, 11, 12] {
            let suffix = ManifestNamingScheme::V2
                .manifest_path(&Path::from(""), kept_ver)
                .to_string();
            assert!(
                deletes.iter().all(|(_, path)| !path.ends_with(&suffix)),
                "retained/survivor version {kept_ver} must not be deleted: {deletes:?}"
            );
        }
        match &expected_deletes {
            None => expected_deletes = Some(deletes),
            Some(expected) => assert_eq!(&deletes, expected),
        }
    }
}

#[tokio::test]
async fn test_plan_distributed_thinning_error_ordering_is_deterministic() {
    let dir = TempStrDir::default();
    let base_ds = write_base_dataset(dir.as_str(), None).await;
    let (store, base_path) = store_and_base(dir.as_str()).await;
    let template = base_ds.manifest().clone();
    let now = Utc::now();
    for version in 2..=6u64 {
        let ts = now - TimeDelta::try_days(10 - version as i64).unwrap();
        write_version_manifest(&store, &base_path, &template, version, ts, None).await;
    }

    // Capture the exact filesystem listing order using a serial baseline pass,
    // clearing the head manifest (version 6) read by `open_with_probe`.
    let order_probe = ConcurrencyProbe::with_sort_versions_v2(".manifest", 1);
    let ds = open_with_probe(dir.as_str(), 1, Arc::clone(&order_probe)).await;
    order_probe.clear_seen_paths();
    ds.cleanup(CleanupPolicy::default())
        .with_keep_one(Duration::from_secs(3600), Duration::from_secs(2 * 86_400))
        .unwrap()
        .plan_distributed(NonZeroU32::new(4).unwrap(), None)
        .await
        .unwrap();
    let head_suffix = ManifestNamingScheme::V2
        .manifest_path(&Path::from(""), 6)
        .to_string();
    let historical: Vec<String> = order_probe
        .seen_paths()
        .into_iter()
        .filter(|path| !path.ends_with(&head_suffix))
        .collect();
    assert!(
        historical.len() >= 2,
        "expected at least two historical manifests: {historical:?}"
    );
    let earlier = historical[0].clone();
    let later = historical[1].clone();

    let err_probe = ConcurrencyProbe::with_rules(
        ".manifest",
        vec![
            InjectRule {
                substr: earlier.clone(),
                delay: Duration::from_millis(40),
                fail: Some(FailureKind::Generic),
            },
            InjectRule {
                substr: later.clone(),
                delay: Duration::ZERO,
                fail: Some(FailureKind::Generic),
            },
        ],
    );
    let ds = open_with_probe(dir.as_str(), 4, err_probe).await;
    let err = ds
        .cleanup(CleanupPolicy::default())
        .with_keep_one(Duration::from_secs(3600), Duration::from_secs(2 * 86_400))
        .unwrap()
        .plan_distributed(NonZeroU32::new(4).unwrap(), None)
        .await
        .err()
        .expect("expected manifest read failure");
    let msg = err.to_string();
    assert!(
        msg.contains(&earlier),
        "expected error from earlier listed manifest {earlier}, got {msg}"
    );
    assert!(
        !msg.contains(&later),
        "later fast-failing manifest {later} must not mask earlier error: {msg}"
    );
}

#[tokio::test]
async fn test_plan_distributed_branch_cascade_and_lineage_concurrency() {
    let dir = TempStrDir::default();
    let mut parent = write_base_dataset(dir.as_str(), None).await;
    let mut child = parent
        .create_branch("child", (None, None), None)
        .await
        .unwrap();
    child
        .update_config([
            ("lance.auto_cleanup.interval", "1"),
            ("lance.auto_cleanup.retain_versions", "7"),
        ])
        .await
        .unwrap();
    for i in 0..8i32 {
        child = overwrite_dataset(child, 100 + i * 10).await;
    }
    parent = overwrite_dataset(parent, 1000).await;

    let parent_version = parent.version().version;
    let child_v1_suffix = ManifestNamingScheme::V2
        .manifest_path(&Path::from(""), 1)
        .to_string();

    // Lineage-only pass (`clean_referenced_branches: false`): child cascade is
    // skipped, so every manifest read comes from the branch lineage wave loop
    // (`distributed/plan.rs`). Versions 10..=2 are inspected newest-first and
    // wave 3 (version 1) must be skipped once version 2 marks parent v1 held.
    let lineage_policy = CleanupPolicy {
        before_version: Some(parent_version),
        clean_referenced_branches: false,
        ..Default::default()
    };
    let lineage_serial_probe = ConcurrencyProbe::with_sort_versions_v2(".manifest", 1);
    let parent_serial = open_with_probe(dir.as_str(), 1, Arc::clone(&lineage_serial_probe)).await;
    lineage_serial_probe.clear_seen_paths();
    let plan_serial = parent_serial
        .cleanup(lineage_policy.clone())
        .plan_distributed(NonZeroU32::new(4).unwrap(), None)
        .await
        .unwrap();
    assert_eq!(lineage_serial_probe.peak(), 1);
    let lineage_deletes_serial = run_distributed_deletes(&parent_serial, &plan_serial).await;

    let lineage_parallel_probe = ConcurrencyProbe::with_sort_versions_v2(".manifest", 4);
    let parent_parallel =
        open_with_probe(dir.as_str(), 4, Arc::clone(&lineage_parallel_probe)).await;
    lineage_parallel_probe.clear_seen_paths();
    let plan_parallel = parent_parallel
        .cleanup(lineage_policy)
        .plan_distributed(NonZeroU32::new(4).unwrap(), None)
        .await
        .unwrap();
    let lineage_peak = lineage_parallel_probe.peak();
    assert!(
        lineage_peak > 1 && lineage_peak <= 4,
        "branch lineage waves must run concurrently within cap=4, got {lineage_peak}"
    );
    let lineage_seen = lineage_parallel_probe.seen_paths();
    assert!(
        lineage_seen.len() > 2,
        "expected multiple child manifests inspected in lineage waves: {lineage_seen:?}"
    );
    assert!(
        lineage_seen
            .iter()
            .all(|path| !path.ends_with(&child_v1_suffix)),
        "branch lineage loop must exit before wave 3 (child v1): {lineage_seen:?}"
    );
    let lineage_deletes_parallel = run_distributed_deletes(&parent_parallel, &plan_parallel).await;
    assert_eq!(lineage_deletes_parallel, lineage_deletes_serial);

    // Cascade + lineage pass (`clean_referenced_branches: true`): retaining 7
    // child versions expires only v1..=v3, leaving v4..=v10 (7 manifests) for
    // parent's lineage waves after child cascade runs.
    let cascade_policy = CleanupPolicy {
        before_version: Some(parent_version),
        clean_referenced_branches: true,
        ..Default::default()
    };

    let probe_serial = ConcurrencyProbe::with_sort_versions_v2(".manifest", 1);
    let parent_serial = open_with_probe(dir.as_str(), 1, Arc::clone(&probe_serial)).await;
    let plan_serial = parent_serial
        .cleanup(cascade_policy.clone())
        .plan_distributed(NonZeroU32::new(4).unwrap(), None)
        .await
        .unwrap();
    assert_eq!(probe_serial.peak(), 1);
    let deletes_serial = run_distributed_deletes(&parent_serial, &plan_serial).await;

    let probe_parallel = ConcurrencyProbe::with_sort_versions_v2(".manifest", 4);
    let parent_parallel = open_with_probe(dir.as_str(), 4, Arc::clone(&probe_parallel)).await;
    let plan_parallel = parent_parallel
        .cleanup(cascade_policy)
        .plan_distributed(NonZeroU32::new(4).unwrap(), None)
        .await
        .unwrap();
    let peak = probe_parallel.peak();
    assert!(
        peak > 1 && peak <= 4,
        "branch cascade and lineage reads must run concurrently within cap=4, got {peak}"
    );
    let deletes_parallel = run_distributed_deletes(&parent_parallel, &plan_parallel).await;
    assert_eq!(deletes_parallel, deletes_serial);
}

mod budget;
