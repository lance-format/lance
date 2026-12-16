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
use lance::{BlobArrayBuilder, BlobFieldOptions, Dataset, blob_field_with_options};
use lance_core::utils::tempfile::TempStrDir;
use lance_derive::async_trait;
use lance_file::version::LanceFileVersion;
use lance_io::object_store::{ObjectStoreParams, WrappingObjectStore};
use lance_table::feature_flags::MANAGED_BLOBS_META_KEY;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, Result as OSResult,
};
use uuid::Uuid;

/// Records the peak number of `.blob` reads in flight.
#[derive(Debug, Default)]
struct BlobReadProbe {
    in_flight: Arc<AtomicUsize>,
    peak: Arc<AtomicUsize>,
}

impl WrappingObjectStore for BlobReadProbe {
    fn wrap(&self, _store_prefix: &str, original: Arc<dyn ObjectStore>) -> Arc<dyn ObjectStore> {
        Arc::new(BlobReadProbeStore {
            inner: original,
            in_flight: self.in_flight.clone(),
            peak: self.peak.clone(),
        })
    }

    fn wrap_paginated(
        &self,
        _store_prefix: &str,
        _original: Arc<dyn object_store::list::PaginatedListStore>,
    ) -> Option<Arc<dyn object_store::list::PaginatedListStore>> {
        None
    }
}

#[derive(Debug)]
struct BlobReadProbeStore {
    inner: Arc<dyn ObjectStore>,
    in_flight: Arc<AtomicUsize>,
    peak: Arc<AtomicUsize>,
}

impl fmt::Display for BlobReadProbeStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BlobReadProbeStore")
    }
}

#[async_trait]
impl ObjectStore for BlobReadProbeStore {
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
        // Wait for a second read to start, so overlap does not depend on
        // scheduling. Serial copies never get one and time out.
        let _ = tokio::time::timeout(Duration::from_secs(1), async {
            while self.peak.load(Ordering::SeqCst) < 2 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await;
        let result = self.inner.get_opts(location, options).await;
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        result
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

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> OSResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> OSResult<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

/// Deep clone copies Managed Blob objects within the same bounded window as
/// the clone's data files, not one at a time.
#[tokio::test]
async fn deep_clone_copies_managed_blobs_concurrently() {
    const BLOBS: usize = 8;
    let source_dir = TempStrDir::default();
    let source_uri: &str = source_dir.as_ref();
    let target = format!("shared-memory://managed-clone-{}/table", Uuid::new_v4());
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
    Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        source_uri,
        Some(WriteParams {
            data_storage_version: Some(LanceFileVersion::V2_2),
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let probe = Arc::new(BlobReadProbe::default());
    let mut source = DatasetBuilder::from_uri(source_uri)
        .with_store_params(ObjectStoreParams {
            object_store_wrapper: Some(probe.clone()),
            ..Default::default()
        })
        .load()
        .await
        .unwrap();
    assert!(source.manifest.has_managed_blobs());

    let version = source.version().version;
    let cloned = Arc::new(source.deep_clone(&target, version, None).await.unwrap());
    let peak = probe.peak.load(Ordering::SeqCst);
    assert!(peak > 1, "peak blob copies in flight: {peak}");

    let indices = (0..BLOBS as u64).collect::<Vec<_>>();
    let values = cloned
        .take_blobs_by_indices(&indices, "blob")
        .await
        .unwrap();
    for (value, payload) in values.iter().zip(&payloads) {
        let blob = value.as_ref().unwrap();
        assert_eq!(blob.read().await.unwrap().as_ref(), payload.as_slice());
    }
}
