// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::fmt;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use arrow_array::{RecordBatch, RecordBatchIterator};
use arrow_schema::Schema;
use futures::stream::BoxStream;
use lance::dataset::WriteParams;
use lance::dataset::builder::DatasetBuilder;
use lance::session::Session;
use lance::{
    BlobArrayBuilder, BlobDescriptor, BlobDescriptorArrayBuilder, BlobFieldOptions, Dataset, Error,
    blob_field_with_options,
};
use lance_core::utils::tempfile::TempStrDir;
use lance_derive::async_trait;
use lance_file::version::LanceFileVersion;
use lance_io::storage::providers::shared_memory::SharedMemoryStoreProvider;
use lance_io::storage::{
    BackendConfig, StorageOptionsAccessor, StorageParams, StorageProvider, StorageRegistry,
};
use lance_io::storage::{
    BackendWrapper, CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    PaginatedListOptions, PaginatedListResult, Path, PutMultipartOptions, PutOptions, PutPayload,
    PutResult, RenameOptions, Result as OSResult, StorageBackend,
};
use lance_table::feature_flags::MANAGED_BLOBS_META_KEY;
use lance_table::format::BasePath;
use rstest::rstest;
use url::Url;
use uuid::Uuid;

/// Records the peak number of `.blob` reads in flight. Each read waits for
/// `hold_until` reads to have overlapped, so the peak does not depend on scheduling.
#[derive(Debug)]
struct BlobReadProbe {
    in_flight: Arc<AtomicUsize>,
    peak: Arc<AtomicUsize>,
    hold_until: usize,
}

impl BlobReadProbe {
    fn new(hold_until: usize) -> Self {
        Self {
            in_flight: Default::default(),
            peak: Default::default(),
            hold_until,
        }
    }
}

impl BackendWrapper for BlobReadProbe {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
        Arc::new(BlobReadProbeStore {
            inner: original,
            in_flight: self.in_flight.clone(),
            peak: self.peak.clone(),
            hold_until: self.hold_until,
        })
    }
}

#[derive(Debug)]
struct BlobReadProbeStore {
    inner: Arc<dyn StorageBackend>,
    in_flight: Arc<AtomicUsize>,
    peak: Arc<AtomicUsize>,
    hold_until: usize,
}

impl fmt::Display for BlobReadProbeStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BlobReadProbeStore")
    }
}

#[async_trait]
impl StorageBackend for BlobReadProbeStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> OSResult<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> OSResult<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> OSResult<GetResult> {
        if options.head || location.extension() != Some("blob") {
            return self.inner.get_opts(location, options).await;
        }
        let in_flight = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(in_flight, Ordering::SeqCst);
        // Bounded copies never reach `hold_until` and time out.
        let _ = tokio::time::timeout(Duration::from_millis(300), async {
            while self.peak.load(Ordering::SeqCst) < self.hold_until {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await;
        let result = self.inner.get_opts(location, options).await;
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        result
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[std::ops::Range<u64>],
    ) -> OSResult<Vec<bytes::Bytes>> {
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, OSResult<Path>>,
    ) -> BoxStream<'static, OSResult<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, OSResult<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, OSResult<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> OSResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: PaginatedListOptions,
    ) -> OSResult<PaginatedListResult> {
        self.inner.list_paginated(prefix, options).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> OSResult<()> {
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(&self, from: &Path, to: &Path, options: RenameOptions) -> OSResult<()> {
        self.inner.rename_opts(from, to, options).await
    }
}

const BLOBS: usize = 8;

/// Write `BLOBS` dedicated Managed Blobs and return their payloads.
async fn write_managed_blobs(uri: &str, params: WriteParams) -> Vec<Vec<u8>> {
    let payloads: Vec<Vec<u8>> = (0..BLOBS).map(|i| vec![i as u8; 32]).collect();
    let mut blobs = BlobArrayBuilder::new(BLOBS);
    for payload in &payloads {
        blobs.push_bytes(payload).unwrap();
    }
    let field = blob_field_with_options(
        "blob",
        false,
        BlobFieldOptions::default()
            .with_inline_size_threshold(0)
            .with_dedicated_size_threshold(NonZeroUsize::new(1).unwrap()),
    );
    let schema = Arc::new(Schema::new_with_metadata(
        vec![field],
        HashMap::from([(MANAGED_BLOBS_META_KEY.to_string(), "true".to_string())]),
    ));
    let batch = RecordBatch::try_new(schema.clone(), vec![blobs.finish().unwrap()]).unwrap();
    let params = WriteParams {
        data_storage_version: Some(LanceFileVersion::V2_2),
        ..params
    };
    Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        uri,
        Some(params),
    )
    .await
    .unwrap();
    payloads
}

async fn assert_blobs(dataset: Dataset, payloads: &[Vec<u8>]) {
    let indices = (0..BLOBS as u64).collect::<Vec<_>>();
    let values = Arc::new(dataset)
        .take_blobs_by_indices(&indices, "blob")
        .await
        .unwrap();
    for (value, payload) in values.iter().zip(payloads) {
        let blob = value.as_ref().unwrap();
        assert_eq!(blob.read().await.unwrap().as_ref(), payload.as_slice());
    }
}

#[rstest]
#[case::missing_primary([None, Some(7)], [0, 0], Some(7))]
#[case::missing_registered([None, Some(7)], [0, 0], None)]
#[case::empty_first([None, None], [0, 3], None)]
#[case::empty_last([Some(7), Some(7)], [3, 0], Some(7))]
#[case::missing_empty_first([None, None], [0, 3], Some(7))]
#[case::missing_empty_last([Some(7), Some(7)], [3, 0], None)]
#[tokio::test]
async fn deep_clone_empty_managed_ranges(
    #[case] bases: [Option<u32>; 2],
    #[case] sizes: [u64; 2],
    #[case] present: Option<u32>,
) {
    let source = TempStrDir::default();
    let registered = TempStrDir::default();
    let target = TempStrDir::default();
    let uri = "_blobs/shared.blob";
    let mut blobs = BlobDescriptorArrayBuilder::new("blob");
    for (base_id, size) in bases.into_iter().zip(sizes) {
        blobs
            .push(BlobDescriptor::Managed {
                base_id,
                uri: uri.to_string(),
                offset: 1,
                size,
            })
            .unwrap();
    }
    let (field, values) = blobs.finish().unwrap().into_parts();
    let schema = Arc::new(Schema::new_with_metadata(
        vec![field],
        HashMap::from([(MANAGED_BLOBS_META_KEY.to_string(), "true".to_string())]),
    ));
    let batch = RecordBatch::try_new(schema.clone(), vec![values]).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        source.as_ref(),
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            initial_bases: Some(vec![BasePath::new(7, registered.to_string(), None, true)]),
            max_rows_per_file: 1,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);
    let root = if present.is_some() {
        &registered
    } else {
        &source
    };
    let path = std::path::Path::new(root.as_ref()).join(uri);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, b"abcd").unwrap();

    let result = dataset
        .deep_clone(&target, dataset.version().version, None)
        .await;
    if bases
        .into_iter()
        .zip(sizes)
        .any(|(id, size)| id != present && size > 0)
    {
        let error = result.unwrap_err();
        assert!(
            matches!(&error, Error::NotFound { uri: path, .. } if path.ends_with(uri)),
            "{error}"
        );
        assert!(matches!(
            Dataset::open(&target).await,
            Err(Error::DatasetNotFound { .. })
        ));
        return;
    }
    drop(result.unwrap());
    drop((dataset, source, registered));
    let cloned = Arc::new(Dataset::open(&target).await.unwrap());
    let values = cloned.take_blobs_by_indices(&[0, 1], "blob").await.unwrap();
    for (row, value) in values.iter().enumerate() {
        let blob = value.as_ref().unwrap();
        assert_eq!(blob.base_id(), None);
        assert_eq!(
            blob.read().await.unwrap().as_ref(),
            &b"bcd"[..sizes[row] as usize]
        );
        let path = std::path::Path::new(target.as_ref()).join(blob.uri().unwrap());
        if bases[row] == present {
            assert_eq!(std::fs::read(path).unwrap(), b"abcd");
        } else {
            assert!(!path.exists());
        }
    }
}

/// Deep clone copies Managed Blob objects within the same bounded window as
/// the clone's data files, not one at a time.
#[tokio::test]
async fn deep_clone_copies_managed_blobs_concurrently() {
    let source_dir = TempStrDir::default();
    let source_uri: &str = source_dir.as_ref();
    let target = format!("shared-memory://managed-clone-{}/table", Uuid::new_v4());
    let payloads = write_managed_blobs(source_uri, WriteParams::default()).await;

    let probe = Arc::new(BlobReadProbe::new(2));
    let mut source = DatasetBuilder::from_uri(source_uri)
        .with_store_params(StorageParams {
            backend_wrappers: vec![probe.clone()],
            ..Default::default()
        })
        .load()
        .await
        .unwrap();
    assert!(source.manifest.has_managed_blobs());

    let version = source.version().version;
    let cloned = source.deep_clone(&target, version, None).await.unwrap();
    let peak = probe.peak.load(Ordering::SeqCst);
    assert!(peak > 1, "peak blob copies in flight: {peak}");
    assert_blobs(cloned, &payloads).await;
}

/// Payloads on a registered remote base stay within the streaming copy bound
/// even when the primary store and the clone target are both local.
#[tokio::test]
async fn deep_clone_bounds_managed_blobs_on_remote_base() {
    let source_dir = TempStrDir::default();
    let source_uri: &str = source_dir.as_ref();
    let target_dir = TempStrDir::default();
    let target_uri: &str = target_dir.as_ref();
    let base_uri = format!("shared-memory://managed-base-{}/base", Uuid::new_v4());
    let base_id = 7;
    let payloads = write_managed_blobs(
        source_uri,
        WriteParams {
            initial_bases: Some(vec![BasePath::new(base_id, base_uri.clone(), None, false)]),
            target_bases: Some(vec![base_id]),
            ..Default::default()
        },
    )
    .await;

    let probe = Arc::new(BlobReadProbe::new(BLOBS));
    let mut source = DatasetBuilder::from_uri(source_uri)
        .with_base_store_params(
            &base_uri,
            StorageParams {
                backend_wrappers: vec![probe.clone()],
                ..Default::default()
            },
        )
        .load()
        .await
        .unwrap();
    assert_eq!(source.manifest.fragments[0].files[0].base_id, Some(base_id));

    let version = source.version().version;
    let cloned = source.deep_clone(target_uri, version, None).await.unwrap();
    let peak = probe.peak.load(Ordering::SeqCst);
    // The default streaming bound is four; local I/O parallelism is higher.
    assert!(
        (2..=4).contains(&peak),
        "peak blob copies in flight: {peak}"
    );
    assert_blobs(cloned, &payloads).await;
}

const TOKEN_KEY: &str = "test_token";

/// Shared memory that, like a private bucket, only opens with its own options.
#[derive(Debug, Default)]
struct TokenProvider(SharedMemoryStoreProvider);

#[async_trait]
impl StorageProvider for TokenProvider {
    async fn new_backend(
        &self,
        base_path: Url,
        params: &StorageParams,
    ) -> lance::Result<BackendConfig> {
        if !params
            .storage_options()
            .is_some_and(|options| options.contains_key(TOKEN_KEY))
        {
            return Err(Error::invalid_input(format!(
                "{base_path} opened without {TOKEN_KEY}"
            )));
        }
        self.0.new_backend(base_path, params).await
    }

    fn extract_path(&self, url: &Url) -> lance::Result<Path> {
        self.0.extract_path(url)
    }

    fn calculate_storage_prefix(
        &self,
        url: &Url,
        storage_options: Option<&HashMap<String, String>>,
    ) -> lance::Result<String> {
        self.0.calculate_storage_prefix(url, storage_options)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum SourceKind {
    Branch,
    ShallowClone,
    RegisteredBase,
}

/// Every payload is copied, so the clone must not depend on the source's bases,
/// neither while its descriptors are rewritten nor when it is opened again.
#[rstest]
#[tokio::test]
async fn deep_clone_to_other_store_drops_source_bases(
    #[values(
        SourceKind::Branch,
        SourceKind::ShallowClone,
        SourceKind::RegisteredBase
    )]
    kind: SourceKind,
) {
    let id = Uuid::new_v4();
    let source_uri = format!("shared-memory://clone-source-{id}/table");
    let target_uri = format!("shared-memory://clone-target-{id}/table");
    let registry = Arc::new(StorageRegistry::default());
    registry.insert("shared-memory", Arc::new(TokenProvider::default()));
    let session = Arc::new(Session::new(0, 0, registry));
    let store_params = StorageParams {
        storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
            HashMap::from([(TOKEN_KEY.to_string(), "secret".to_string())]),
        ))),
        ..Default::default()
    };
    let open = |uri: &str| {
        DatasetBuilder::from_uri(uri)
            .with_session(session.clone())
            .with_store_params(store_params.clone())
            .load()
    };

    let mut params = WriteParams {
        session: Some(session.clone()),
        store_params: Some(store_params.clone()),
        ..Default::default()
    };
    if kind == SourceKind::RegisteredBase {
        let base_uri = format!("shared-memory://clone-source-{id}/base");
        params.initial_bases = Some(vec![BasePath::new(7, base_uri, None, false)]);
        params.target_bases = Some(vec![7]);
    }
    let payloads = write_managed_blobs(&source_uri, params).await;
    let mut source = open(&source_uri).await.unwrap();
    let version = source.version().version;
    match kind {
        SourceKind::Branch => {
            source = source
                .create_branch("dev", version, Some(store_params.clone()))
                .await
                .unwrap();
        }
        SourceKind::ShallowClone => {
            let shallow_uri = format!("shared-memory://clone-source-{id}/shallow");
            source = source
                .shallow_clone(&shallow_uri, version, Some(store_params.clone()))
                .await
                .unwrap();
        }
        SourceKind::RegisteredBase => {}
    }
    assert_eq!(source.manifest.base_paths.len(), 1);

    let version = source.version().version;
    let cloned = source
        .deep_clone(&target_uri, version, Some(store_params.clone()))
        .await
        .unwrap();
    assert!(cloned.manifest.base_paths.is_empty());
    assert_blobs(cloned, &payloads).await;
    assert_blobs(open(&target_uri).await.unwrap(), &payloads).await;
}
