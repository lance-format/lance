// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use futures::stream::BoxStream;
use lance_io::object_store::ObjectStoreProvider;
use lance_io::storage::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    PaginatedListOptions, PaginatedListResult, PutMultipartOptions, PutPayload, PutResult,
    RenameOptions, Result as OSResult,
};
use lance_namespace::models::DescribeTransactionRequest;

const IO_PARALLELISM: usize = 4;

/// Observes the manifest `HEAD` that starts each by-version transaction read.
/// Listing the versions reads manifests too, but sends no `HEAD`. Opening the
/// table sends a few, so tests compare against a request that only opens it.
#[derive(Debug, Default)]
struct LookupProbe {
    lookups: AtomicUsize,
    in_flight: AtomicUsize,
    peak_in_flight: AtomicUsize,
    /// Fail lookups of manifests with this file name.
    failing_manifest: Mutex<Option<String>>,
}

impl LookupProbe {
    /// Return the lookup count and peak concurrency since the last call.
    fn take(&self) -> (usize, usize) {
        (
            self.lookups.swap(0, Ordering::SeqCst),
            self.peak_in_flight.swap(0, Ordering::SeqCst),
        )
    }
}

struct InFlightLookup<'a>(&'a AtomicUsize);

impl Drop for InFlightLookup<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Debug)]
struct ProbeStore {
    inner: Arc<dyn StorageBackend>,
    probe: Arc<LookupProbe>,
}

impl std::fmt::Display for ProbeStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ProbeStore({})", self.inner)
    }
}

#[async_trait]
impl StorageBackend for ProbeStore {
    async fn put_opts(
        &self,
        path: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> OSResult<PutResult> {
        self.inner.put_opts(path, payload, options).await
    }

    async fn put_multipart_opts(
        &self,
        path: &Path,
        options: PutMultipartOptions,
    ) -> OSResult<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(path, options).await
    }

    async fn get_opts(&self, path: &Path, options: GetOptions) -> OSResult<GetResult> {
        if !options.head || path.extension() != Some("manifest") {
            return self.inner.get_opts(path, options).await;
        }
        self.probe.lookups.fetch_add(1, Ordering::SeqCst);
        let in_flight = self.probe.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        let _guard = InFlightLookup(&self.probe.in_flight);
        self.probe
            .peak_in_flight
            .fetch_max(in_flight, Ordering::SeqCst);
        if self.probe.failing_manifest.lock().unwrap().as_deref() == path.filename() {
            return Err(ObjectStoreError::Generic {
                store: "ProbeStore",
                source: "injected lookup failure".into(),
            });
        }
        // Let every lookup in the window start before any of them finishes.
        tokio::task::yield_now().await;
        self.inner.get_opts(path, options).await
    }

    async fn get_ranges(
        &self,
        path: &Path,
        ranges: &[std::ops::Range<u64>],
    ) -> OSResult<Vec<Bytes>> {
        self.inner.get_ranges(path, ranges).await
    }

    fn delete_stream(
        &self,
        paths: BoxStream<'static, OSResult<Path>>,
    ) -> BoxStream<'static, OSResult<Path>> {
        self.inner.delete_stream(paths)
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

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        opts: PaginatedListOptions,
    ) -> OSResult<PaginatedListResult> {
        self.inner.list_paginated(prefix, opts).await
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> OSResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> OSResult<()> {
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(&self, from: &Path, to: &Path, options: RenameOptions) -> OSResult<()> {
        self.inner.rename_opts(from, to, options).await
    }
}

#[derive(Debug)]
struct ProbeProvider(Arc<LookupProbe>);

#[async_trait]
impl ObjectStoreProvider for ProbeProvider {
    async fn new_backend(
        &self,
        base_path: Url,
        params: &ObjectStoreParams,
    ) -> Result<BackendConfig> {
        let params = ObjectStoreParams {
            io_parallelism: Some(IO_PARALLELISM),
            ..params.clone()
        };
        let mut config = FileStoreProvider.new_backend(base_path, &params).await?;
        config.backend = Arc::new(ProbeStore {
            inner: config.backend,
            probe: self.0.clone(),
        });
        config.io_parallelism = IO_PARALLELISM;
        Ok(config)
    }

    fn extract_path(&self, url: &Url) -> Result<Path> {
        FileStoreProvider.extract_path(url)
    }

    fn calculate_object_store_prefix(
        &self,
        url: &Url,
        storage_options: Option<&HashMap<String, String>>,
    ) -> Result<String> {
        FileStoreProvider.calculate_object_store_prefix(url, storage_options)
    }
}

fn describe_request(id: &str) -> DescribeTransactionRequest {
    DescribeTransactionRequest {
        id: Some(vec!["items".to_owned(), id.to_owned()]),
        ..Default::default()
    }
}

#[tokio::test]
async fn test_describe_transaction_reads_older_versions_concurrently() {
    // Enough versions for the search rounds (1, 1, 2, 4, 4, 1) to reach the cap.
    const NUM_VERSIONS: u64 = 13;

    let (writer, temp_dir) = create_test_namespace().await;
    create_scalar_table(&writer, "items").await;
    let mut dataset = open_dataset(&writer, "items").await;
    for seed in 1..NUM_VERSIONS {
        append_scalar_version(&mut dataset, seed as i32).await;
    }
    assert_eq!(dataset.version().version, NUM_VERSIONS);

    let probe = Arc::new(LookupProbe::default());
    let registry = Arc::new(ObjectStoreRegistry::default());
    registry.insert("file", Arc::new(ProbeProvider(probe.clone())));
    let reader = DirectoryNamespaceBuilder::new(temp_dir.to_str().unwrap())
        .session(Arc::new(Session::new(0, 0, registry)))
        .build()
        .await
        .unwrap();
    let describe = async |version: u64| {
        let transaction = dataset
            .read_transaction_by_version(version)
            .await
            .unwrap()
            .unwrap();
        let properties = reader
            .describe_transaction(describe_request(&transaction.uuid))
            .await
            .unwrap()
            .properties
            .unwrap();
        assert_eq!(properties["uuid"], transaction.uuid);
        assert_eq!(properties["version"], version.to_string());
    };

    // Looking up the newest version by number opens the table and searches nothing.
    probe.take();
    reader
        .describe_transaction(describe_request(&NUM_VERSIONS.to_string()))
        .await
        .unwrap();
    let (open_lookups, _) = probe.take();

    // A recent match starts few lookups: the newest version needs no search, the
    // next takes one lookup, and the fourth takes three (rounds of 1, 1 and 2).
    for (version, searched) in [
        (NUM_VERSIONS, 0),
        (NUM_VERSIONS - 1, 1),
        (NUM_VERSIONS - 3, 3),
    ] {
        describe(version).await;
        let (lookups, _) = probe.take();
        assert_eq!(lookups, open_lookups + searched, "version {version}");
    }

    let error = reader
        .describe_transaction(describe_request("missing"))
        .await
        .unwrap_err();
    assert!(
        matches!(mutation_error_code(error), ErrorCode::TransactionNotFound),
        "every version was searched"
    );
    assert_eq!(
        probe.take(),
        (open_lookups + NUM_VERSIONS as usize - 1, IO_PARALLELISM),
        "missing (lookups, peak in flight)"
    );

    // Versions 5 to 2 are read in one round. A failure on version 2 does not
    // hide the match on version 3, and is reported when the search reaches it.
    let failing_path = ManifestNamingScheme::V2.manifest_path(&Path::from("items.lance"), 2);
    *probe.failing_manifest.lock().unwrap() = failing_path.filename().map(str::to_owned);
    describe(3).await;
    let error = reader
        .describe_transaction(describe_request("missing"))
        .await
        .unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("Failed to read transaction for version 2 while resolving 'missing'")
            && message.contains("injected lookup failure"),
        "{message}"
    );
    assert!(matches!(mutation_error_code(error), ErrorCode::Internal));
}
