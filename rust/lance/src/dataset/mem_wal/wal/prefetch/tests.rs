// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;

#[tokio::test]
async fn rejects_short_and_oversized_bodies() {
    let path = Path::from("wal/entry.arrow");
    for len in [3, 5] {
        let body = futures::stream::iter([Ok(Bytes::from(vec![0u8; len]))]).boxed();
        assert!(collect_entry(body, 4, &path, Uuid::nil()).await.is_err());
    }
}

#[test]
fn classifies_ordinary_compressed_dictionary_and_malformed_ipc() {
    use arrow_array::builder::StringDictionaryBuilder;
    use arrow_array::{ArrayRef, Int32Array, RecordBatch, types::Int8Type};
    use arrow_ipc::{
        CompressionType,
        writer::{IpcWriteOptions, StreamWriter},
    };

    let encode = |batch: &RecordBatch, compression| {
        let options = IpcWriteOptions::default()
            .try_with_compression(compression)
            .unwrap();
        let mut bytes = Vec::new();
        let mut writer =
            StreamWriter::try_new_with_options(&mut bytes, batch.schema_ref(), options).unwrap();
        writer.write(batch).unwrap();
        writer.finish().unwrap();
        drop(writer);
        bytes
    };
    let classify = |bytes: &[u8]| classify_ipc(Cursor::new(bytes), bytes.len(), usize::MAX);
    let batch = RecordBatch::try_from_iter([(
        "value",
        Arc::new(Int32Array::from(vec![7; 64])) as ArrayRef,
    )])
    .unwrap();
    let plain = encode(&batch, None);
    assert_eq!(classify(&plain), Some(IpcMemory::Bounded));
    assert_eq!(
        classify_ipc(Cursor::new(&plain), plain.len(), 1),
        Some(IpcMemory::Compatibility)
    );
    let compressed = encode(&batch, Some(CompressionType::ZSTD));
    assert_eq!(classify(&compressed), Some(IpcMemory::Compatibility));
    // Corruption after a compressed message is still an error.
    assert_eq!(classify(&compressed[..compressed.len() - 3]), None);
    let mut dictionary = StringDictionaryBuilder::<Int8Type>::new();
    dictionary.append("wal").unwrap();
    let batch =
        RecordBatch::try_from_iter([("value", Arc::new(dictionary.finish()) as ArrayRef)]).unwrap();
    assert_eq!(
        classify(&encode(&batch, None)),
        Some(IpcMemory::Compatibility)
    );
    assert_eq!(classify(&i32::MAX.to_le_bytes()), None);
}

#[cfg(feature = "aws")]
mod s3 {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use arrow_array::{ArrayRef, Int32Array, RecordBatch, StringArray};
    use futures::TryStreamExt;
    use lance_io::storage::BackendConfig;
    use lance_io::storage::{
        Storage, StorageOptionsAccessor, StorageParams, StorageProvider, StorageRegistry,
        providers::aws::AwsStoreProvider,
    };
    use lance_io::utils::testing::memory_backend;
    use rstest::rstest;
    use serial_test::serial;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::task::JoinHandle;
    use url::Url;
    use wiremock::matchers::{header, header_exists, method, path, query_param};
    use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

    use super::*;
    use crate::dataset::mem_wal::wal::{serialize_appender_batches, serialize_fence_sentinel};

    const ETAG: &str = "\"valid-etag\"";
    const OTHER_ETAG: &str = "\"other-etag\"";

    struct MockWal {
        server: MockServer,
        tailer: WalTailer,
    }

    impl MockWal {
        async fn new() -> Self {
            Self::with_retries(0, 0).await
        }

        async fn with_retries(client_retries: usize, download_retries: usize) -> Self {
            let server = MockServer::start().await;
            let tailer = tailer_for_endpoint(&server.uri(), client_retries, download_retries).await;
            Self { server, tailer }
        }

        fn key(&self, position: u64) -> String {
            format!(
                "/wal-prefetch-test/{}",
                self.tailer
                    .wal_dir
                    .clone()
                    .join(wal_entry_filename(position))
            )
        }

        async fn get_full(&self, position: u64, bytes: Vec<u8>, delay: Duration) {
            Mock::given(method("GET"))
                .and(path(self.key(position)))
                .respond_with(metadata(200, ETAG).set_body_bytes(bytes).set_delay(delay))
                .mount(&self.server)
                .await;
        }

        async fn get_range_prefix(
            &self,
            position: u64,
            bytes: Vec<u8>,
            max_entry_bytes: u64,
            delay: Duration,
        ) {
            let total_len = bytes.len();
            let prefix_len = total_len.min(max_entry_bytes as usize);
            let prefix = bytes[..prefix_len].to_vec();
            Mock::given(method("GET"))
                .and(path(self.key(position)))
                .and(header(
                    "range",
                    format!("bytes=0-{}", max_entry_bytes - 1).as_str(),
                ))
                .respond_with(
                    metadata(206, ETAG)
                        .insert_header(
                            "content-range",
                            format!("bytes 0-{}/{total_len}", prefix_len - 1).as_str(),
                        )
                        .set_body_bytes(prefix)
                        .set_delay(delay),
                )
                .mount(&self.server)
                .await;
        }

        async fn get_range_tail(
            &self,
            position: u64,
            bytes: Vec<u8>,
            prefix_end: u64,
            delay: Duration,
        ) {
            let total_len = bytes.len();
            let start = prefix_end as usize;
            let tail = bytes[start..].to_vec();
            Mock::given(method("GET"))
                .and(path(self.key(position)))
                .and(header("if-match", ETAG))
                .and(header(
                    "range",
                    format!("bytes={start}-{}", total_len - 1).as_str(),
                ))
                .respond_with(
                    metadata(206, ETAG)
                        .insert_header(
                            "content-range",
                            format!("bytes {start}-{}/{total_len}", total_len - 1).as_str(),
                        )
                        .set_body_bytes(tail)
                        .set_delay(delay),
                )
                .mount(&self.server)
                .await;
        }

        async fn mount_object(
            &self,
            position: u64,
            bytes: Vec<u8>,
            max_entry_bytes: u64,
            delay: Duration,
        ) {
            self.get_range_prefix(position, bytes.clone(), max_entry_bytes, delay)
                .await;
            if bytes.len() as u64 > max_entry_bytes {
                self.get_range_tail(position, bytes.clone(), max_entry_bytes, Duration::ZERO)
                    .await;
            }
            self.get_full(position, bytes, Duration::ZERO).await;
        }

        async fn requests(&self) -> Vec<Request> {
            self.server.received_requests().await.unwrap()
        }

        async fn head_requests(&self) -> usize {
            self.requests()
                .await
                .iter()
                .filter(|request| request.method.as_str() == "HEAD")
                .count()
        }

        async fn range_requests(&self) -> usize {
            self.requests()
                .await
                .iter()
                .filter(|request| request.headers.contains_key("range"))
                .count()
        }

        async fn range_requests_for(&self, position: u64) -> usize {
            let target = self.key(position);
            self.requests()
                .await
                .iter()
                .filter(|request| {
                    request.url.path() == target && request.headers.contains_key("range")
                })
                .count()
        }

        async fn full_get_requests_for(&self, position: u64) -> usize {
            let target = self.key(position);
            self.requests()
                .await
                .iter()
                .filter(|request| {
                    request.url.path() == target
                        && request.method.as_str() == "GET"
                        && !request.headers.contains_key("range")
                })
                .count()
        }
    }

    async fn tailer_for_endpoint(
        endpoint: &str,
        client_retries: usize,
        download_retries: usize,
    ) -> WalTailer {
        tailer_for_endpoint_with_shard(endpoint, client_retries, download_retries, Uuid::new_v4())
            .await
    }

    async fn tailer_for_endpoint_with_shard(
        endpoint: &str,
        client_retries: usize,
        download_retries: usize,
        shard_id: Uuid,
    ) -> WalTailer {
        let options = HashMap::from([
            ("endpoint".into(), endpoint.to_string()),
            ("region".into(), "us-east-1".into()),
            ("access_key_id".into(), "test-key".into()),
            ("secret_access_key".into(), "test-secret".into()),
            ("allow_http".into(), "true".into()),
            ("use_opendal".into(), "false".into()),
            ("client_max_retries".into(), client_retries.to_string()),
            ("download_retry_count".into(), download_retries.to_string()),
            ("lance_aimd_max_retries".into(), "0".into()),
        ]);
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                options,
            ))),
            ..Default::default()
        };
        let (store, base) = Storage::from_uri_and_params_for_authorized_read(
            Arc::new(StorageRegistry::default()),
            "s3://wal-prefetch-test/table",
            &params,
        )
        .await
        .unwrap();
        let tailer = WalTailer::new(store, base, "", shard_id);
        assert!(can_prefetch(&tailer, None));
        tailer
    }

    fn metadata(status: u16, etag: &str) -> ResponseTemplate {
        ResponseTemplate::new(status)
            .insert_header("last-modified", "Tue, 01 Dec 2026 00:00:00 GMT")
            .insert_header("etag", etag)
    }

    fn entry(position: u64) -> Vec<u8> {
        entry_with_payload(position, 0)
    }

    fn entry_with_payload(position: u64, payload_bytes: usize) -> Vec<u8> {
        let ids = Arc::new(Int32Array::from(vec![position as i32])) as ArrayRef;
        if payload_bytes == 0 {
            let batch = RecordBatch::try_from_iter([("id", ids)]).unwrap();
            return serialize_appender_batches(&[batch], 1, None, None).unwrap();
        }
        let text = Arc::new(StringArray::from(vec!["x".repeat(payload_bytes)])) as ArrayRef;
        let batch = RecordBatch::try_from_iter([("id", ids), ("text", text)]).unwrap();
        serialize_appender_batches(&[batch], 1, None, None).unwrap()
    }

    fn id(entry: &WalReadEntry) -> i32 {
        entry.batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .value(0)
    }

    #[derive(Debug)]
    struct MemoryS3Provider(Option<String>);

    #[lance_derive::async_trait]
    impl StorageProvider for MemoryS3Provider {
        async fn new_backend(&self, location: Url, _: &StorageParams) -> Result<BackendConfig> {
            let memory = memory_backend();
            if let Some(endpoint) = &self.0 {
                // Build a real native S3 BackendConfig and replace the backend.
                // Registry instrumentation must not restore the native proof.
                let native_params = StorageParams {
                    storage_options_accessor: Some(Arc::new(
                        StorageOptionsAccessor::with_static_options(HashMap::from([
                            ("aws_region".to_string(), "us-east-1".to_string()),
                            ("aws_endpoint".to_string(), endpoint.clone()),
                            ("aws_allow_http".to_string(), "true".to_string()),
                            ("aws_skip_signature".to_string(), "true".to_string()),
                        ])),
                    )),
                    ..Default::default()
                };
                let mut config = AwsStoreProvider
                    .new_backend(location, &native_params)
                    .await?;
                config.backend = memory;
                Ok(config)
            } else {
                let mut config = BackendConfig::new(memory, "s3");
                config.list_is_lexically_ordered = true;
                config.io_parallelism = 1;

                Ok(config)
            }
        }
    }

    struct ConcurrentRangeServer {
        endpoint: String,
        active: Arc<AtomicUsize>,
        max_active: Arc<AtomicUsize>,
        pos5_started: Arc<AtomicBool>,
        pos1_tail_done: Arc<AtomicBool>,
        pos5_started_before_pos1_tail_done: Arc<AtomicBool>,
        task: JoinHandle<()>,
    }

    impl ConcurrentRangeServer {
        async fn start(
            objects: HashMap<String, Vec<u8>>,
            pos1_key: String,
            pos5_key: String,
            prefix_len: usize,
        ) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let endpoint = format!("http://{}", listener.local_addr().unwrap());
            let active = Arc::new(AtomicUsize::new(0));
            let max_active = Arc::new(AtomicUsize::new(0));
            let pos5_started = Arc::new(AtomicBool::new(false));
            let pos1_tail_done = Arc::new(AtomicBool::new(false));
            let pos5_started_before_pos1_tail_done = Arc::new(AtomicBool::new(false));

            let objects = Arc::new(objects);
            let active_c = active.clone();
            let max_active_c = max_active.clone();
            let pos5_started_c = pos5_started.clone();
            let pos1_tail_done_c = pos1_tail_done.clone();
            let pos5_race_c = pos5_started_before_pos1_tail_done.clone();

            let task = tokio::spawn(async move {
                loop {
                    let Ok((mut socket, _)) = listener.accept().await else {
                        break;
                    };
                    let objects = objects.clone();
                    let active = active_c.clone();
                    let max_active = max_active_c.clone();
                    let pos1_key = pos1_key.clone();
                    let pos5_key = pos5_key.clone();
                    let pos5_started = pos5_started_c.clone();
                    let pos1_tail_done = pos1_tail_done_c.clone();
                    let pos5_race = pos5_race_c.clone();
                    tokio::spawn(async move {
                        let mut buf = Vec::new();
                        let mut chunk = [0u8; 2048];
                        while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
                            let Ok(n) = socket.read(&mut chunk).await else {
                                return;
                            };
                            if n == 0 {
                                return;
                            }
                            buf.extend_from_slice(&chunk[..n]);
                        }
                        let req = String::from_utf8_lossy(&buf);
                        let first_line = req.lines().next().unwrap_or("");
                        let path = first_line.split_whitespace().nth(1).unwrap_or("");
                        let range_header = req.lines().find_map(|line| {
                            let (k, v) = line.split_once(':')?;
                            k.eq_ignore_ascii_case("range")
                                .then(|| v.trim().to_string())
                        });

                        let current = active.fetch_add(1, Ordering::SeqCst) + 1;
                        max_active.fetch_max(current, Ordering::SeqCst);

                        let is_pos1_tail = path == pos1_key
                            && range_header
                                .as_deref()
                                .is_some_and(|r| r.starts_with(&format!("bytes={prefix_len}-")));
                        if path == pos5_key {
                            pos5_started.store(true, Ordering::SeqCst);
                            if !pos1_tail_done.load(Ordering::SeqCst) {
                                pos5_race.store(true, Ordering::SeqCst);
                            }
                        }

                        // Hold pos1 tail and pos2..4 prefixes briefly so they overlap cleanly.
                        if is_pos1_tail {
                            tokio::time::sleep(Duration::from_millis(80)).await;
                        } else if path != pos1_key && range_header.is_some() {
                            tokio::time::sleep(Duration::from_millis(50)).await;
                        }

                        if let Some(body) = objects.get(path) {
                            let (status, content_range, slice) = if let Some(range) = range_header {
                                let (start, end) = parse_bytes_range(&range, body.len());
                                (
                                    "206 Partial Content",
                                    Some(format!(
                                        "Content-Range: bytes {start}-{}/{}\r\n",
                                        end - 1,
                                        body.len()
                                    )),
                                    &body[start..end],
                                )
                            } else {
                                ("200 OK", None, body.as_slice())
                            };
                            let mut head = format!(
                                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nETag: {ETAG}\r\n\
                                 Last-Modified: Tue, 01 Dec 2026 00:00:00 GMT\r\n",
                                slice.len()
                            );
                            if let Some(cr) = content_range {
                                head.push_str(&cr);
                            }
                            head.push_str("Connection: close\r\n\r\n");
                            let _ = socket.write_all(head.as_bytes()).await;
                            let _ = socket.write_all(slice).await;
                        } else {
                            let _ = socket
                                .write_all(
                                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                )
                                .await;
                        }
                        let _ = socket.shutdown().await;
                        if is_pos1_tail {
                            pos1_tail_done.store(true, Ordering::SeqCst);
                        }
                        active.fetch_sub(1, Ordering::SeqCst);
                    });
                }
            });

            Self {
                endpoint,
                active,
                max_active,
                pos5_started,
                pos1_tail_done,
                pos5_started_before_pos1_tail_done,
                task,
            }
        }
    }

    impl Drop for ConcurrentRangeServer {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    fn parse_bytes_range(header: &str, total_len: usize) -> (usize, usize) {
        let spec = header.strip_prefix("bytes=").unwrap();
        let (start, end) = spec.split_once('-').unwrap();
        let start: usize = start.parse().unwrap();
        let end: usize = end.parse().unwrap();
        (start, (end + 1).min(total_len))
    }

    struct PartialBodyServer {
        endpoint: String,
        requests: Arc<Mutex<Vec<String>>>,
        task: JoinHandle<()>,
    }

    impl PartialBodyServer {
        async fn start(target_path: String, responses: Vec<(String, Vec<u8>)>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let endpoint = format!("http://{}", listener.local_addr().unwrap());
            let requests = Arc::new(Mutex::new(Vec::new()));
            let requests_c = requests.clone();

            let task = tokio::spawn(async move {
                let mut iter = responses.into_iter();
                loop {
                    let Ok((mut socket, _)) = listener.accept().await else {
                        break;
                    };
                    let mut req = Vec::new();
                    let mut buf = [0u8; 2048];
                    while !req.windows(4).any(|w| w == b"\r\n\r\n") {
                        let Ok(n) = socket.read(&mut buf).await else {
                            break;
                        };
                        if n == 0 {
                            break;
                        }
                        req.extend_from_slice(&buf[..n]);
                    }
                    let req_str = String::from_utf8_lossy(&req);
                    let path = req_str
                        .lines()
                        .next()
                        .and_then(|line| line.split_whitespace().nth(1))
                        .unwrap_or("");
                    if path == target_path {
                        requests_c
                            .lock()
                            .unwrap()
                            .push(req_str.to_ascii_lowercase());
                        if let Some((head, body)) = iter.next() {
                            let _ = socket.write_all(head.as_bytes()).await;
                            let _ = socket.write_all(&body).await;
                            let _ = socket.shutdown().await;
                            continue;
                        }
                    }
                    let _ = socket
                        .write_all(
                            b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        )
                        .await;
                }
            });

            Self {
                endpoint,
                requests,
                task,
            }
        }
    }

    impl Drop for PartialBodyServer {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    fn partial_http_response(
        total_len: usize,
        start: usize,
        end: usize,
        etag: &str,
        body: &[u8],
    ) -> (String, Vec<u8>) {
        let declared_len = end - start;
        let head = format!(
            "HTTP/1.1 206 Partial Content\r\n\
             Content-Length: {declared_len}\r\n\
             Content-Range: bytes {start}-{}/{total_len}\r\n\
             ETag: {etag}\r\n\
             Last-Modified: Tue, 01 Dec 2026 00:00:00 GMT\r\n\
             Connection: close\r\n\r\n",
            end - 1
        );
        (head, body.to_vec())
    }

    #[rstest]
    #[case::registered_provider(false)]
    #[case::replaced_native_backend(true)]
    #[tokio::test]
    #[serial(wal_prefetch)]
    async fn registered_custom_s3_reads_serially(#[case] replace_native: bool) {
        let native = if replace_native {
            Some(MockWal::new().await)
        } else {
            None
        };
        let registry = Arc::new(StorageRegistry::default());
        registry.insert(
            "s3",
            Arc::new(MemoryS3Provider(
                native.as_ref().map(|wal| wal.server.uri()),
            )),
        );
        let (store, base) = Storage::from_uri_and_params_for_authorized_read(
            registry,
            "s3://wal-prefetch-test/table",
            &StorageParams::default(),
        )
        .await
        .unwrap();
        assert!(store.commit_handler_type().is_some());
        assert!(store.list_is_lexically_ordered);
        let tailer = WalTailer::new(store.clone(), base, "", Uuid::new_v4());
        assert!(
            store
                .try_list_with_first_page_limit(tailer.wal_dir.clone(), NonZeroUsize::MIN)
                .is_none()
        );
        for position in 1..=5 {
            let path = tailer.wal_dir.clone().join(wal_entry_filename(position));
            let body = if position == 5 {
                serialize_fence_sentinel(2).unwrap()
            } else {
                entry(position)
            };
            store.put(&path, &body).await.unwrap();
        }
        store.io_stats_incremental();
        let used = AtomicBool::new(false);
        let mut reader = WalReplayReader::new(&tailer, 1, Some(5), &used);
        for position in 1..5 {
            assert_eq!(
                id(&reader.read_entry(position).await.unwrap().unwrap()),
                position as i32
            );
        }
        assert!(
            reader
                .read_entry(5)
                .await
                .unwrap()
                .unwrap()
                .batches
                .is_empty()
        );
        assert!(reader.read_entry(6).await.unwrap().is_none());
        assert!(!used.load(Ordering::Relaxed));
        let requests = store.io_stats_incremental().requests;
        assert!(requests.iter().all(|request| request.method == "get_opts"));
        // Both the provider and the registry can track the same request.
        let mut paths: Vec<_> = requests.into_iter().map(|request| request.path).collect();
        paths.dedup();
        let expected: Vec<_> = (1..=5)
            .map(|position| tailer.wal_dir.clone().join(wal_entry_filename(position)))
            .collect();
        assert_eq!(paths, expected);
    }

    #[tokio::test]
    async fn authorized_native_s3_listing_limits_only_the_first_page() {
        let wal = MockWal::new().await;
        let dir = &wal.tailer.wal_dir;
        let expected = [
            dir.clone().join("first.arrow"),
            dir.clone().join("second.arrow"),
        ];
        let list_request = || {
            Mock::given(method("GET"))
                .and(query_param("list-type", "2"))
                .and(query_param("prefix", format!("{dir}/")))
        };
        let list_page = |key: &Path, truncated, next_token: &str| {
            ResponseTemplate::new(200).set_body_raw(
                format!(
                    "<ListBucketResult><IsTruncated>{truncated}</IsTruncated>{next_token}\
                     <Contents><Key>{key}</Key><LastModified>2026-12-01T00:00:00Z</LastModified>\
                     <ETag>{ETAG}</ETag><Size>1</Size></Contents></ListBucketResult>"
                ),
                "application/xml",
            )
        };
        list_request()
            .and(query_param("max-keys", "1"))
            .and(|request: &Request| {
                !request
                    .url
                    .query_pairs()
                    .any(|(key, _)| key == "continuation-token")
            })
            .respond_with(list_page(
                &expected[0],
                true,
                "<NextContinuationToken>next-page</NextContinuationToken>",
            ))
            .expect(1)
            .mount(&wal.server)
            .await;
        list_request()
            .and(query_param("continuation-token", "next-page"))
            .and(|request: &Request| !request.url.query_pairs().any(|(key, _)| key == "max-keys"))
            .respond_with(list_page(&expected[1], false, ""))
            .expect(1)
            .mount(&wal.server)
            .await;

        let listed: Vec<_> = wal
            .tailer
            .storage
            .try_list_with_first_page_limit(dir.clone(), NonZeroUsize::MIN)
            .unwrap()
            .map_ok(|meta| meta.location)
            .try_collect()
            .await
            .unwrap();
        assert_eq!(listed, expected);
    }

    #[tokio::test]
    #[serial(wal_prefetch)]
    async fn verified_backend_enables_wrapped_native_replay() {
        use lance_io::storage::{BackendWrapper, StorageBackend};

        #[derive(Debug)]
        struct Passthrough;

        impl BackendWrapper for Passthrough {
            fn wrap(
                &self,
                _store_prefix: &str,
                original: Arc<dyn StorageBackend>,
            ) -> Arc<dyn StorageBackend> {
                original
            }
        }

        let mut wal = MockWal::new().await;
        let mut storage = wal.tailer.storage.as_ref().clone();
        storage.apply_wrapper(&Passthrough);
        wal.tailer.storage = Arc::new(storage);
        let allowance = 16 * MIN_BUDGETED_PREFIX_BYTES as usize;
        let verified = VerifiedReplayPrefetch::new(&wal.tailer.storage, allowance);
        let wrong_store = MockWal::new().await;
        let wrong = VerifiedReplayPrefetch::new(&wrong_store.tailer.storage, allowance);
        assert!(!can_prefetch(&wal.tailer, None));
        assert!(!can_prefetch(&wal.tailer, Some(&wrong)));
        assert!(can_prefetch(&wal.tailer, Some(&verified)));
        for position in 1..5 {
            wal.get_range_prefix(
                position,
                entry(position),
                MIN_BUDGETED_PREFIX_BYTES,
                Duration::ZERO,
            )
            .await;
        }
        let used = AtomicBool::new(false);
        let mut reader =
            WalReplayReader::with_verified_prefetch(&wal.tailer, 1, Some(5), &used, Some(verified));
        for position in 1..5 {
            assert_eq!(
                id(&reader.read_entry(position).await.unwrap().unwrap()),
                position as i32
            );
        }
        assert!(used.load(Ordering::Relaxed));
        assert_eq!(wal.range_requests().await, 4);
        assert_eq!(wal.head_requests().await, 0);
    }

    #[rstest]
    #[case::ranged(false)]
    #[case::point_fallback(true)]
    #[tokio::test]
    #[serial(wal_prefetch)]
    async fn verified_replay_rejects_invalid_ipc_before_decode(#[case] fallback: bool) {
        let wal = MockWal::new().await;
        let bytes = i32::MAX.to_le_bytes().to_vec();
        if !fallback {
            wal.get_range_prefix(1, bytes.clone(), MIN_BUDGETED_PREFIX_BYTES, Duration::ZERO)
                .await;
        }
        Mock::given(method("GET"))
            .and(path(wal.key(1)))
            .and(|request: &Request| !request.headers.contains_key("range"))
            .respond_with(metadata(200, ETAG).set_body_bytes(bytes))
            .mount(&wal.server)
            .await;
        let used = AtomicBool::new(false);
        let verified = VerifiedReplayPrefetch::new(
            &wal.tailer.storage,
            16 * MIN_BUDGETED_PREFIX_BYTES as usize,
        );
        let mut reader =
            WalReplayReader::with_verified_prefetch(&wal.tailer, 1, Some(5), &used, Some(verified));
        let error = reader.read_entry(1).await.unwrap_err();
        assert!(error.to_string().contains("invalid IPC framing"));
        assert_eq!(wal.full_get_requests_for(1).await, usize::from(fallback));
        assert_eq!(PREFETCH_SLOTS.available_permits(), PREFETCH_WIDTH);
    }

    #[tokio::test]
    #[serial(wal_prefetch)]
    async fn verified_replay_decodes_a_split_entry_with_a_pinned_tail() {
        let wal = MockWal::new().await;
        let prefix = MIN_BUDGETED_PREFIX_BYTES;
        let bytes = entry_with_payload(1, prefix as usize + 128);
        wal.mount_object(1, bytes, prefix, Duration::ZERO).await;
        let used = AtomicBool::new(false);
        let verified = VerifiedReplayPrefetch::new(&wal.tailer.storage, 16 * prefix as usize);
        let mut reader =
            WalReplayReader::with_verified_prefetch(&wal.tailer, 1, Some(5), &used, Some(verified));
        let entry = reader.read_entry(1).await.unwrap().unwrap();
        assert_eq!(id(&entry), 1);
        // The mock allows the tail only with the prefix ETag in If-Match.
        assert_eq!(wal.range_requests_for(1).await, 2);
        assert_eq!(wal.full_get_requests_for(1).await, 0);
    }

    #[tokio::test]
    #[serial(wal_prefetch)]
    async fn overlaps_real_keys_with_zero_heads_and_default_16mib_range() {
        let wal = MockWal::new().await;
        for position in 1..5 {
            let delay = if position == 1 {
                Duration::from_millis(120)
            } else {
                Duration::ZERO
            };
            wal.get_range_prefix(position, entry(position), MAX_ENTRY_BYTES, delay)
                .await;
        }
        wal.get_full(5, serialize_fence_sentinel(2).unwrap(), Duration::ZERO)
            .await;
        let used = AtomicBool::new(false);
        let mut reader = WalReplayReader::new(&wal.tailer, 1, Some(5), &used);

        assert_eq!(id(&reader.read_entry(1).await.unwrap().unwrap()), 1);
        assert_eq!(wal.head_requests().await, 0);
        assert_eq!(
            wal.range_requests().await,
            4,
            "clamped 16 MiB range GETs must overlap the delayed first response"
        );
        for position in 2..5 {
            assert_eq!(
                id(&reader.read_entry(position).await.unwrap().unwrap()),
                position as i32
            );
        }
        let sentinel = reader.read_entry(5).await.unwrap().unwrap();
        assert_eq!(sentinel.writer_epoch, 2);
        assert!(sentinel.batches.is_empty());
        assert!(reader.read_entry(6).await.unwrap().is_none());
        assert!(used.load(Ordering::Relaxed));
        assert_eq!(wal.head_requests().await, 0);
        assert_eq!(PREFETCH_SLOTS.available_permits(), PREFETCH_WIDTH);
    }

    #[rstest]
    #[case::gap(false)]
    #[case::entry_visible_by_point_read(true)]
    #[tokio::test]
    #[serial(wal_prefetch)]
    async fn a_range_miss_is_rechecked_in_order(#[case] present: bool) {
        let wal = MockWal::new().await;
        wal.get_range_prefix(1, entry(1), MAX_ENTRY_BYTES, Duration::from_millis(60))
            .await;
        // Position 2 has no ranged response (404). Position 3 is corrupt,
        // and decoding it before the point read would fail recovery.
        wal.get_range_prefix(3, vec![1, 2, 3, 4], MAX_ENTRY_BYTES, Duration::ZERO)
            .await;
        if present {
            wal.get_full(2, entry(2), Duration::ZERO).await;
        }
        let used = AtomicBool::new(false);
        let mut reader = WalReplayReader::new(&wal.tailer, 1, Some(5), &used);
        assert_eq!(id(&reader.read_entry(1).await.unwrap().unwrap()), 1);
        let slot = reader.read_entry(2).await.unwrap();
        assert_eq!(slot.as_ref().map(id), present.then_some(2));
        assert!(reader.window.is_none());
        assert_eq!(
            PREFETCH_SLOTS.available_permits(),
            if present { 0 } else { PREFETCH_WIDTH }
        );
        drop(reader);
        assert_eq!(PREFETCH_SLOTS.available_permits(), PREFETCH_WIDTH);
        assert!(used.load(Ordering::Relaxed));
    }

    #[rstest]
    #[case::non_partial_200(200, Some(ETAG))]
    #[case::range_not_satisfiable_416(416, Some(ETAG))]
    #[case::weak_etag(206, Some("W/\"weak\""))]
    #[case::missing_etag(206, None)]
    #[tokio::test]
    #[serial(wal_prefetch)]
    async fn non_compliant_or_weak_responses_fall_back_to_serial(
        #[case] status: u16,
        #[case] etag: Option<&str>,
    ) {
        let wal = MockWal::new().await;
        let bytes = entry(1);
        let mut response = ResponseTemplate::new(status)
            .insert_header("last-modified", "Tue, 01 Dec 2026 00:00:00 GMT");
        if let Some(etag) = etag {
            response = response.insert_header("etag", etag);
        }
        if status == 206 {
            response = response
                .insert_header(
                    "content-range",
                    format!("bytes 0-{}/{}", bytes.len() - 1, bytes.len()).as_str(),
                )
                .set_body_bytes(bytes.clone());
        } else if status == 200 {
            response = response.set_body_bytes(bytes.clone());
        }
        Mock::given(method("GET"))
            .and(path(wal.key(1)))
            .and(header_exists("range"))
            .respond_with(response)
            .mount(&wal.server)
            .await;
        wal.get_full(1, bytes, Duration::ZERO).await;

        let used = AtomicBool::new(false);
        let mut reader = WalReplayReader::new(&wal.tailer, 1, Some(5), &used);
        assert_eq!(id(&reader.read_entry(1).await.unwrap().unwrap()), 1);
        assert!(reader.window.is_none());
        assert_eq!(wal.full_get_requests_for(1).await, 1);
        let competing_reader = WalReplayReader::new(&wal.tailer, 1, Some(5), &used);
        assert!(competing_reader.window.is_none());
        drop(reader);
        assert_eq!(PREFETCH_SLOTS.available_permits(), PREFETCH_WIDTH);
    }

    #[tokio::test]
    #[serial(wal_prefetch)]
    async fn exact_boundary_entries_around_max_entry_bytes() {
        let wal = MockWal::new().await;
        let base = entry_with_payload(1, 512);
        let base_len = base.len() as u64;
        // Exercise exact max - 1, max, and max + 1 boundaries against one fixed limit.
        let max_bytes = base_len;
        let below = entry_with_payload(1, 512 - 128);
        let exact = entry_with_payload(2, 512);
        let above = entry_with_payload(3, 512 + 128);
        assert!((below.len() as u64) < max_bytes);
        assert_eq!(exact.len() as u64, max_bytes);
        assert!((above.len() as u64) > max_bytes);

        let entries = [below, exact, above, entry_with_payload(4, 256)];
        for (idx, body) in entries.into_iter().enumerate() {
            let pos = (idx + 1) as u64;
            wal.mount_object(pos, body, max_bytes, Duration::ZERO).await;
        }
        // Also test exact `max_bytes + 1` with a second reader configured to `above.len() - 1`.
        let used = AtomicBool::new(false);
        let mut reader =
            WalReplayReader::with_max_entry_bytes(&wal.tailer, 1, Some(5), &used, max_bytes);
        for pos in 1..=4 {
            assert_eq!(
                id(&reader.read_entry(pos).await.unwrap().unwrap()),
                pos as i32
            );
        }
        assert_eq!(wal.head_requests().await, 0);
        assert_eq!(wal.range_requests_for(1).await, 1);
        assert_eq!(wal.range_requests_for(2).await, 1);
        assert_eq!(wal.range_requests_for(3).await, 2, "prefix + If-Match tail");
        assert_eq!(wal.range_requests_for(4).await, 1);
        assert_eq!(wal.full_get_requests_for(3).await, 0);
        drop(reader);

        let wal2 = MockWal::new().await;
        let e1 = entry_with_payload(1, 400);
        let limit = (e1.len() - 1) as u64; // e1 is exact limit + 1!
        wal2.mount_object(1, e1, limit, Duration::ZERO).await;
        for pos in 2..=4 {
            wal2.mount_object(pos, entry(pos), limit, Duration::ZERO)
                .await;
        }
        let used2 = AtomicBool::new(false);
        let mut reader2 =
            WalReplayReader::with_max_entry_bytes(&wal2.tailer, 1, Some(5), &used2, limit);
        for pos in 1..=4 {
            assert_eq!(
                id(&reader2.read_entry(pos).await.unwrap().unwrap()),
                pos as i32
            );
        }
        assert_eq!(wal2.range_requests_for(1).await, 2);
        assert_eq!(wal2.full_get_requests_for(1).await, 0);
        drop(reader2);
        assert_eq!(PREFETCH_SLOTS.available_permits(), PREFETCH_WIDTH);
    }

    #[rstest]
    #[case::oversized_first(&[1])]
    #[case::oversized_middle(&[4])]
    #[case::oversized_scattered(&[2, 5, 7])]
    #[tokio::test]
    #[serial(wal_prefetch)]
    async fn mixed_windows_preserve_prefetch_across_oversized_entries(
        #[case] large_positions: &[u64],
    ) {
        let wal = MockWal::new().await;
        let small_sample = entry(1);
        let max_bytes = (small_sample.len() + 64) as u64;
        for pos in 1..=8 {
            let body = if large_positions.contains(&pos) {
                let b = entry_with_payload(pos, small_sample.len() + 256);
                assert!(b.len() as u64 > max_bytes);
                assert!(b.len() as u64 <= max_bytes * PREFETCH_WIDTH as u64);
                b
            } else {
                let b = entry(pos);
                assert!(b.len() as u64 <= max_bytes);
                b
            };
            wal.mount_object(pos, body, max_bytes, Duration::ZERO).await;
        }
        wal.get_full(9, serialize_fence_sentinel(2).unwrap(), Duration::ZERO)
            .await;

        let used = AtomicBool::new(false);
        let mut reader =
            WalReplayReader::with_max_entry_bytes(&wal.tailer, 1, Some(9), &used, max_bytes);
        for pos in 1..=8 {
            assert_eq!(
                id(&reader.read_entry(pos).await.unwrap().unwrap()),
                pos as i32
            );
        }
        assert!(
            reader
                .read_entry(9)
                .await
                .unwrap()
                .unwrap()
                .batches
                .is_empty()
        );
        assert_eq!(wal.head_requests().await, 0);
        for pos in 1..=8 {
            let expected_ranges = if large_positions.contains(&pos) { 2 } else { 1 };
            assert_eq!(wal.range_requests_for(pos).await, expected_ranges);
            assert_eq!(wal.full_get_requests_for(pos).await, 0);
        }
        assert_eq!(PREFETCH_SLOTS.available_permits(), PREFETCH_WIDTH);
    }

    #[tokio::test]
    #[serial(wal_prefetch)]
    async fn all_oversized_entries_overlap_within_four_in_flight_requests() {
        let small_len = entry(1).len();
        let max_bytes = (small_len + 64) as u64;
        let shard_id = Uuid::new_v4();
        let wal_dir =
            crate::dataset::mem_wal::util::shard_wal_path(&Path::from("table"), "", &shard_id);
        let mut objects = HashMap::new();
        let mut keys = Vec::new();
        for pos in 1..=6 {
            let body = entry_with_payload(pos, small_len + 256);
            assert!(body.len() as u64 > max_bytes);
            assert!(body.len() as u64 <= max_bytes * PREFETCH_WIDTH as u64);
            let k = format!(
                "/wal-prefetch-test/{}",
                wal_dir.clone().join(wal_entry_filename(pos))
            );
            keys.push(k.clone());
            objects.insert(k, body);
        }
        objects.insert(
            format!(
                "/wal-prefetch-test/{}",
                wal_dir.clone().join(wal_entry_filename(7))
            ),
            serialize_fence_sentinel(2).unwrap(),
        );

        let server = ConcurrentRangeServer::start(
            objects,
            keys[0].clone(),
            keys[4].clone(),
            max_bytes as usize,
        )
        .await;
        let tailer = tailer_for_endpoint_with_shard(&server.endpoint, 0, 0, shard_id).await;
        let used = AtomicBool::new(false);
        let mut reader =
            WalReplayReader::with_max_entry_bytes(&tailer, 1, Some(7), &used, max_bytes);
        for pos in 1..=6 {
            assert_eq!(
                id(&reader.read_entry(pos).await.unwrap().unwrap()),
                pos as i32
            );
        }
        assert!(
            reader
                .read_entry(7)
                .await
                .unwrap()
                .unwrap()
                .batches
                .is_empty()
        );
        assert!(server.max_active.load(Ordering::SeqCst) <= PREFETCH_WIDTH);
        assert!(
            server.max_active.load(Ordering::SeqCst) >= 2,
            "oversized entries must overlap in flight"
        );
        assert!(server.pos1_tail_done.load(Ordering::SeqCst));
        assert!(server.pos5_started.load(Ordering::SeqCst));
        assert!(
            !server
                .pos5_started_before_pos1_tail_done
                .load(Ordering::SeqCst),
            "pos 5 must not start while pos 1 tail + pos 2..4 prefixes hold all 4 slots"
        );
        assert_eq!(server.active.load(Ordering::SeqCst), 0);
        assert_eq!(PREFETCH_SLOTS.available_permits(), PREFETCH_WIDTH);
    }

    #[rstest]
    #[case::tail_412_replaces_object(412, true)]
    #[case::tail_404_gap(404, false)]
    #[tokio::test]
    #[serial(wal_prefetch)]
    async fn tail_precondition_or_not_found_falls_back_to_serial(
        #[case] tail_status: u16,
        #[case] replacement_present: bool,
    ) {
        let wal = MockWal::new().await;
        let large = entry_with_payload(1, 512);
        let max_bytes = (large.len() / 2) as u64;
        wal.get_range_prefix(1, large.clone(), max_bytes, Duration::ZERO)
            .await;
        Mock::given(method("GET"))
            .and(path(wal.key(1)))
            .and(header("if-match", ETAG))
            .and(header(
                "range",
                format!("bytes={max_bytes}-{}", large.len() - 1).as_str(),
            ))
            .respond_with(ResponseTemplate::new(tail_status))
            .mount(&wal.server)
            .await;
        if replacement_present {
            wal.get_full(1, entry(101), Duration::ZERO).await;
        }
        for pos in 2..=4 {
            wal.mount_object(pos, entry(pos), max_bytes, Duration::ZERO)
                .await;
        }

        let used = AtomicBool::new(false);
        let mut reader =
            WalReplayReader::with_max_entry_bytes(&wal.tailer, 1, Some(5), &used, max_bytes);
        let result = reader.read_entry(1).await.unwrap();
        assert_eq!(result.as_ref().map(id), replacement_present.then_some(101));
        assert!(reader.window.is_none());
        assert!(used.load(Ordering::Relaxed));
        assert_eq!(
            PREFETCH_SLOTS.available_permits(),
            if replacement_present {
                0
            } else {
                PREFETCH_WIDTH
            }
        );
        drop(reader);
        assert_eq!(PREFETCH_SLOTS.available_permits(), PREFETCH_WIDTH);
    }

    #[rstest]
    #[case::prefix_retry_same_etag(false, false, true)]
    #[case::prefix_retry_changed_etag(false, true, false)]
    #[case::tail_retry_same_etag(true, false, true)]
    #[case::tail_retry_changed_etag(true, true, false)]
    #[tokio::test]
    #[serial(wal_prefetch)]
    async fn interrupted_prefix_and_tail_retries_verify_etag_and_range(
        #[case] interrupt_tail: bool,
        #[case] change_etag: bool,
        #[case] should_succeed: bool,
    ) {
        let body = entry_with_payload(1, 512);
        let total = body.len();
        let max_bytes = (total / 2) as u64;
        let split = max_bytes as usize;
        let retry_etag = if change_etag { OTHER_ETAG } else { ETAG };

        let responses = if !interrupt_tail {
            let cut = split / 2;
            let mut list = vec![
                // Truncated prefix response triggers retry on cut..split.
                partial_http_response(total, 0, split, ETAG, &body[..cut]),
                partial_http_response(total, cut, split, retry_etag, &body[cut..split]),
            ];
            if should_succeed {
                list.push(partial_http_response(
                    total,
                    split,
                    total,
                    ETAG,
                    &body[split..],
                ));
            }
            list
        } else {
            let tail_cut = split + (total - split) / 2;
            vec![
                partial_http_response(total, 0, split, ETAG, &body[..split]),
                // Truncated tail response triggers retry on tail_cut..total.
                partial_http_response(total, split, total, ETAG, &body[split..tail_cut]),
                partial_http_response(total, tail_cut, total, retry_etag, &body[tail_cut..]),
            ]
        };

        let shard_id = Uuid::new_v4();
        let target_path = format!(
            "/wal-prefetch-test/{}",
            crate::dataset::mem_wal::util::shard_wal_path(&Path::from("table"), "", &shard_id)
                .join(wal_entry_filename(1))
        );
        let server = PartialBodyServer::start(target_path, responses).await;
        let tailer = tailer_for_endpoint_with_shard(&server.endpoint, 2, 1, shard_id).await;
        let used = AtomicBool::new(false);
        let mut reader =
            WalReplayReader::with_max_entry_bytes(&tailer, 1, Some(5), &used, max_bytes);

        let result = reader.read_entry(1).await;
        if should_succeed {
            assert_eq!(id(&result.unwrap().unwrap()), 1);
            assert!(reader.window.is_some());
            let reqs = server.requests.lock().unwrap();
            assert!(
                reqs.len() >= 3,
                "expected prefix + retry + tail requests, got {}",
                reqs.len()
            );
            if interrupt_tail {
                assert!(reqs.iter().any(|r| r.contains("if-match:")));
            }
            drop(reader);
        } else {
            assert!(
                result.is_err(),
                "changed ETag mid-body must reject without splicing"
            );
            assert!(reader.window.is_none());
        }
        assert_eq!(PREFETCH_SLOTS.available_permits(), PREFETCH_WIDTH);
    }

    struct PermitCheckingResponder {
        response: ResponseTemplate,
        observed_permits: Arc<AtomicUsize>,
    }

    impl Respond for PermitCheckingResponder {
        fn respond(&self, _request: &Request) -> ResponseTemplate {
            self.observed_permits
                .store(PREFETCH_SLOTS.available_permits(), Ordering::SeqCst);
            self.response.clone()
        }
    }

    #[tokio::test]
    #[serial(wal_prefetch)]
    async fn giant_entry_drops_window_before_tail_and_recovers_after_outlier() {
        let wal = MockWal::new().await;
        let small = entry(2);
        let max_bytes = small.len() as u64;
        // Giant threshold = 4 * max_bytes.
        let giant = entry_with_payload(1, (max_bytes as usize) * PREFETCH_WIDTH + 256);
        assert!(giant.len() as u64 > max_bytes * PREFETCH_WIDTH as u64);

        wal.get_range_prefix(1, giant.clone(), max_bytes, Duration::ZERO)
            .await;
        let observed_permits = Arc::new(AtomicUsize::new(usize::MAX));
        let tail_start = max_bytes as usize;
        Mock::given(method("GET"))
            .and(path(wal.key(1)))
            .and(header("if-match", ETAG))
            .and(header(
                "range",
                format!("bytes={tail_start}-{}", giant.len() - 1).as_str(),
            ))
            .respond_with(PermitCheckingResponder {
                response: metadata(206, ETAG)
                    .insert_header(
                        "content-range",
                        format!("bytes {tail_start}-{}/{}", giant.len() - 1, giant.len()).as_str(),
                    )
                    .set_body_bytes(giant[tail_start..].to_vec()),
                observed_permits: observed_permits.clone(),
            })
            .mount(&wal.server)
            .await;

        for pos in 2..=7 {
            wal.mount_object(pos, entry(pos), max_bytes, Duration::ZERO)
                .await;
        }
        wal.get_full(8, serialize_fence_sentinel(2).unwrap(), Duration::ZERO)
            .await;

        let used = AtomicBool::new(false);
        let mut reader =
            WalReplayReader::with_max_entry_bytes(&wal.tailer, 1, Some(8), &used, max_bytes);

        assert_eq!(id(&reader.read_entry(1).await.unwrap().unwrap()), 1);
        assert_eq!(
            observed_permits.load(Ordering::SeqCst),
            0,
            "process admission must stay held while fetching a giant tail"
        );
        assert!(reader.window.is_none());
        // The returned giant is still held by the consumer until its
        // generation flush and insertion complete.
        let competing_reader = WalReplayReader::new(&wal.tailer, 1, Some(8), &used);
        assert!(competing_reader.window.is_none());

        // Position 2 is read serially via whole-object GET and satisfies cooldown (1/1).
        assert_eq!(id(&reader.read_entry(2).await.unwrap().unwrap()), 2);
        assert_eq!(wal.full_get_requests_for(2).await, 1);

        // Positions 3..=7 reopen 4-way prefetching (5 entries remain >= 4).
        for pos in 3..=7 {
            assert_eq!(
                id(&reader.read_entry(pos).await.unwrap().unwrap()),
                pos as i32
            );
        }
        assert!(
            reader
                .read_entry(8)
                .await
                .unwrap()
                .unwrap()
                .batches
                .is_empty()
        );
        for pos in 3..=7 {
            assert!(
                wal.range_requests_for(pos).await >= 1,
                "position {pos} should use reopened ranged prefetch"
            );
            assert_eq!(wal.full_get_requests_for(pos).await, 0);
        }
        assert_eq!(PREFETCH_SLOTS.available_permits(), PREFETCH_WIDTH);
    }

    #[tokio::test]
    #[serial(wal_prefetch)]
    async fn giant_entry_keeps_admission_while_consumption_is_pending() {
        let wal = MockWal::new().await;
        let allowance = 16 * MIN_BUDGETED_PREFIX_BYTES as usize;
        let bytes = entry_with_payload(1, 4 * MIN_BUDGETED_PREFIX_BYTES as usize);
        wal.mount_object(1, bytes, MIN_BUDGETED_PREFIX_BYTES, Duration::ZERO)
            .await;
        let used = AtomicBool::new(false);
        let config = VerifiedReplayPrefetch::new(&wal.tailer.storage, allowance);
        let mut reader =
            WalReplayReader::with_verified_prefetch(&wal.tailer, 1, Some(5), &used, Some(config));
        let consumer_stalled = tokio::sync::Notify::new();
        let stalled = &consumer_stalled;
        let mut consumption = Box::pin(async move {
            let entry = reader.read_entry(1).await.unwrap().unwrap();
            stalled.notify_one();
            // Model a generation flush retaining this decoded entry before
            // insertion, then cancel the recovery future.
            std::future::pending::<()>().await;
            drop(entry);
        });
        tokio::select! {
            _ = &mut consumption => panic!("consumer completed while stalled"),
            _ = consumer_stalled.notified() => {}
        }
        assert_eq!(wal.full_get_requests_for(1).await, 1);
        let competing_reader = WalReplayReader::new(&wal.tailer, 1, Some(5), &used);
        assert!(competing_reader.window.is_none());
        drop(consumption);
        assert_eq!(PREFETCH_SLOTS.available_permits(), PREFETCH_WIDTH);
    }

    #[tokio::test]
    #[serial(wal_prefetch)]
    async fn consecutive_giants_never_reopen_after_initial_drop() {
        let wal = MockWal::new().await;
        let max_bytes = entry(1).len() as u64;
        for pos in 1..=8 {
            let giant = entry_with_payload(pos, (max_bytes as usize) * PREFETCH_WIDTH + 256);
            assert!(giant.len() as u64 > max_bytes * PREFETCH_WIDTH as u64);
            wal.mount_object(pos, giant, max_bytes, Duration::ZERO)
                .await;
        }
        wal.get_full(9, serialize_fence_sentinel(2).unwrap(), Duration::ZERO)
            .await;

        let used = AtomicBool::new(false);
        let mut reader =
            WalReplayReader::with_max_entry_bytes(&wal.tailer, 1, Some(9), &used, max_bytes);
        for pos in 1..=8 {
            assert_eq!(
                id(&reader.read_entry(pos).await.unwrap().unwrap()),
                pos as i32
            );
        }
        assert!(
            reader
                .read_entry(9)
                .await
                .unwrap()
                .unwrap()
                .batches
                .is_empty()
        );
        assert_eq!(wal.head_requests().await, 0);
        // Only the initial window (pos 1..4) issued ranged requests; pos 5..8 had 0 ranged requests.
        assert_eq!(wal.range_requests_for(1).await, 2, "prefix + tail");
        for pos in 5..=8 {
            assert_eq!(
                wal.range_requests_for(pos).await,
                0,
                "consecutive giant at pos {pos} must not reopen prefetch"
            );
        }
        for pos in 2..=8 {
            assert_eq!(wal.full_get_requests_for(pos).await, 1);
        }
        assert_eq!(PREFETCH_SLOTS.available_permits(), PREFETCH_WIDTH);
    }

    #[tokio::test]
    #[serial(wal_prefetch)]
    async fn alternating_giant_and_small_suppresses_reopen_thrashing() {
        let wal = MockWal::new().await;
        let max_bytes = entry(1).len() as u64;
        // 12 alternating entries (G, S, G, S, ...) so pos 3 has 10 entries remaining (>= 4)
        // and exercises one reopen followed by exponential suppression for pos 4..12.
        for pos in 1..=12 {
            let body = if pos % 2 == 1 {
                let giant = entry_with_payload(pos, (max_bytes as usize) * PREFETCH_WIDTH + 256);
                assert!(giant.len() as u64 > max_bytes * PREFETCH_WIDTH as u64);
                giant
            } else {
                entry(pos)
            };
            wal.mount_object(pos, body, max_bytes, Duration::ZERO).await;
        }
        wal.get_full(13, serialize_fence_sentinel(2).unwrap(), Duration::ZERO)
            .await;

        let used = AtomicBool::new(false);
        let mut reader =
            WalReplayReader::with_max_entry_bytes(&wal.tailer, 1, Some(13), &used, max_bytes);
        for pos in 1..=12 {
            assert_eq!(
                id(&reader.read_entry(pos).await.unwrap().unwrap()),
                pos as i32
            );
        }
        assert!(
            reader
                .read_entry(13)
                .await
                .unwrap()
                .unwrap()
                .batches
                .is_empty()
        );
        // Initial drop at pos 1; pos 2 serial S satisfies target=1 -> reopens at pos 3;
        // second giant drop at pos 3 doubles target=2 -> alternating S/G never reaches streak 2!
        assert_eq!(wal.range_requests_for(1).await, 2);
        assert_eq!(wal.full_get_requests_for(2).await, 1);
        assert!(wal.range_requests_for(3).await >= 2);
        for pos in 7..=12 {
            assert_eq!(
                wal.range_requests_for(pos).await,
                0,
                "exponential cooldown must suppress reopening at pos {pos}"
            );
            assert_eq!(wal.full_get_requests_for(pos).await, 1);
        }
        assert_eq!(PREFETCH_SLOTS.available_permits(), PREFETCH_WIDTH);
    }

    #[tokio::test]
    #[serial(wal_prefetch)]
    async fn corrupt_entry_fails_when_consumed() {
        let wal = MockWal::new().await;
        wal.get_range_prefix(1, entry(1), MAX_ENTRY_BYTES, Duration::from_millis(60))
            .await;
        wal.get_range_prefix(2, vec![1, 2, 3, 4], MAX_ENTRY_BYTES, Duration::ZERO)
            .await;
        let used = AtomicBool::new(false);
        let mut reader = WalReplayReader::new(&wal.tailer, 1, Some(5), &used);
        assert_eq!(id(&reader.read_entry(1).await.unwrap().unwrap()), 1);
        assert!(reader.read_entry(2).await.is_err());
        assert_eq!(PREFETCH_SLOTS.available_permits(), PREFETCH_WIDTH);
    }

    #[rstest]
    #[case::during_prefix(false)]
    #[case::during_oversized_tail(true)]
    #[tokio::test]
    #[serial(wal_prefetch)]
    async fn cancellation_releases_process_slots(#[case] cancel_on_tail: bool) {
        let wal = MockWal::new().await;
        let max_bytes = if cancel_on_tail {
            (entry(1).len() + 64) as u64
        } else {
            MAX_ENTRY_BYTES
        };
        if cancel_on_tail {
            let large = entry_with_payload(1, entry(1).len() + 256);
            wal.get_range_prefix(1, large.clone(), max_bytes, Duration::ZERO)
                .await;
            wal.get_range_tail(1, large, max_bytes, Duration::from_secs(10))
                .await;
            for position in 2..5 {
                wal.get_range_prefix(position, entry(position), max_bytes, Duration::ZERO)
                    .await;
            }
        } else {
            for position in 1..5 {
                wal.get_range_prefix(
                    position,
                    entry(position),
                    max_bytes,
                    Duration::from_secs(10),
                )
                .await;
            }
        }
        let used = AtomicBool::new(false);
        let mut reader =
            WalReplayReader::with_max_entry_bytes(&wal.tailer, 1, Some(5), &used, max_bytes);
        let target_ranges = if cancel_on_tail {
            PREFETCH_WIDTH + 1
        } else {
            PREFETCH_WIDTH
        };
        {
            let reading = reader.read_entry(1);
            tokio::select! {
                _ = reading => panic!("the delayed response completed before cancellation"),
                result = tokio::time::timeout(Duration::from_secs(2), async {
                    while wal.range_requests().await < target_ranges {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                }) => result.unwrap(),
            }
        }
        assert_eq!(PREFETCH_SLOTS.available_permits(), 0);
        drop(reader);
        assert_eq!(PREFETCH_SLOTS.available_permits(), PREFETCH_WIDTH);
    }

    #[tokio::test]
    async fn startup_discovery_retained_history_stays_bounded_by_live_tail() {
        use crate::dataset::mem_wal::wal::{
            DiscoveryMode, MAX_CURSOR_PROBE, MAX_STARTUP_LIST_ENTRIES, discover_gap_from_hint,
            probe_forward_from,
        };

        let tail_len = 10u64;
        let mut observed_capped_lists = Vec::new();
        for history in [500u64, 10_000u64, 100_000u64] {
            let wal = MockWal::new().await;
            let dir = &wal.tailer.wal_dir;
            let keys: std::collections::HashSet<_> =
                (history..=history + tail_len).map(|p| wal.key(p)).collect();
            Mock::given(method("HEAD"))
                .respond_with(move |request: &Request| {
                    if keys.contains(request.url.path()) {
                        metadata(200, ETAG).insert_header("content-length", "1")
                    } else {
                        ResponseTemplate::new(404)
                    }
                })
                .mount(&wal.server)
                .await;

            let mut all_keys: Vec<_> = (1..=history + tail_len)
                .map(|p| dir.clone().join(wal_entry_filename(p)).to_string())
                .collect();
            all_keys.sort_unstable();
            let page_count = all_keys.len().div_ceil(1000);
            let pages: Vec<_> = all_keys
                .chunks(1000)
                .enumerate()
                .map(|(i, keys)| {
                    let mut xml = format!(
                        "<ListBucketResult><IsTruncated>{}</IsTruncated>",
                        i + 1 < page_count
                    );
                    if i + 1 < page_count {
                        xml.push_str(&format!(
                            "<NextContinuationToken>{}</NextContinuationToken>",
                            i + 1
                        ));
                    }
                    for key in keys {
                        xml.push_str(&format!(
                            "<Contents><Key>{key}</Key><LastModified>2026-12-01T00:00:00Z</LastModified><ETag>{ETAG}</ETag><Size>1</Size></Contents>"
                        ));
                    }
                    xml.push_str("</ListBucketResult>");
                    xml
                })
                .collect();
            Mock::given(method("GET"))
                .and(query_param("list-type", "2"))
                .and(query_param("prefix", format!("{dir}/")))
                .respond_with(move |request: &Request| {
                    let page = request
                        .url
                        .query_pairs()
                        .find(|(k, _)| k == "continuation-token")
                        .map_or(0, |(_, v)| v.parse::<usize>().unwrap());
                    ResponseTemplate::new(200).set_body_raw(pages[page].clone(), "application/xml")
                })
                .mount(&wal.server)
                .await;

            let store = wal.tailer.storage.as_ref();
            let shard = wal.tailer.shard_id;
            assert_eq!(
                probe_forward_from(store, dir, shard, history, MAX_CURSOR_PROBE)
                    .await
                    .unwrap(),
                Some(history + tail_len + 1)
            );
            let baseline_heads = wal.head_requests().await;
            assert_eq!(baseline_heads, (tail_len + 2) as usize);

            let (gap, listed, list_capped) = discover_gap_from_hint(
                store,
                dir,
                shard,
                history,
                history + 1,
                DiscoveryMode::StartupCappedList {
                    max_list_entries: MAX_STARTUP_LIST_ENTRIES,
                },
            )
            .await
            .unwrap();
            assert_eq!(gap, history + tail_len + 1);

            let requests = wal.requests().await;
            let list_requests = requests
                .iter()
                .filter(|r| {
                    r.url
                        .query_pairs()
                        .any(|(k, v)| k == "list-type" && v == "2")
                })
                .count();
            let startup_heads = wal.head_requests().await - baseline_heads;
            if (history + tail_len) as usize <= MAX_STARTUP_LIST_ENTRIES {
                assert_eq!(listed.unwrap().len(), tail_len as usize);
                assert!(!list_capped);
                assert_eq!(list_requests, 1);
                assert_eq!(startup_heads, 4);
            } else {
                assert!(listed.is_none());
                assert!(list_capped);
                assert!(
                    list_requests <= 3,
                    "expected O(1) capped LIST requests over {history} retained entries, got {list_requests}"
                );
                assert_eq!(startup_heads, baseline_heads);
                observed_capped_lists.push(list_requests);

                // Conflict retry after hitting the cap uses probing only (0 extra LISTs).
                let (retry_gap, retry_listed, retry_capped) = discover_gap_from_hint(
                    store,
                    dir,
                    shard,
                    history,
                    history + 1,
                    DiscoveryMode::StartupProbingOnly,
                )
                .await
                .unwrap();
                assert_eq!(retry_gap, history + tail_len + 1);
                assert!(retry_listed.is_none());
                assert!(!retry_capped);
                let retry_list_requests = wal
                    .requests()
                    .await
                    .iter()
                    .filter(|r| {
                        r.url
                            .query_pairs()
                            .any(|(k, v)| k == "list-type" && v == "2")
                    })
                    .count();
                assert_eq!(retry_list_requests, list_requests);
            }
        }
        assert_eq!(
            observed_capped_lists[0], observed_capped_lists[1],
            "LIST cost must remain constant as retained pre-watermark history grows 10x"
        );
    }
}
