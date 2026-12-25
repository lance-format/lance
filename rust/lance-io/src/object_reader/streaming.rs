// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::ops::Range;
use std::sync::Arc;

use crate::storage::backend::collect_body;
use bytes::Bytes;
use futures::{StreamExt, stream};
use lance_core::Error;

use super::GetRequest;

use crate::storage::{
    Error as StorageError, Metadata, Path, ReadOptions, ReadResponse, Result as StorageResult,
    StorageBackend,
};
use crate::storage::{ReadGuard, ReadSpan};
use crate::traits::ByteStream;

// One budget bounds the entire download, including requests to reopen a failed body.
async fn request_with_retry(
    request: &GetRequest,
    retries: &mut usize,
) -> StorageResult<ReadResponse> {
    loop {
        match request
            .storage
            .read(&request.path, request.options.clone())
            .await
        {
            Ok(result) => return Ok(result),
            Err(error) => {
                // OpenDAL already owns retries for handled Hugging Face rate limits.
                if *retries == 0 || !error.is_retryable_read() {
                    return Err(error);
                }
                *retries -= 1;
            }
        }
    }
}

pub(super) async fn get_stream(
    mut request: GetRequest,
    retries: usize,
) -> StorageResult<ByteStream> {
    let limit = match &request.options.span {
        ReadSpan::Range(range) if range.end.saturating_sub(range.start) > usize::MAX as u64 => {
            let end = range.end;
            request.options.span = ReadSpan::Range(range.start..u64::MAX);
            Some(end)
        }
        _ => None,
    };
    let download = open_download(request, retries).await?;
    let Some(end) = limit.filter(|end| *end < download.remaining.end) else {
        return Ok(download.into_stream());
    };
    let remaining = end - download.remaining.start;
    Ok(
        stream::try_unfold((download, remaining), |(download, remaining)| async move {
            if remaining == 0 {
                return Ok(None);
            }
            let Some((mut bytes, download)) = download.next().await? else {
                return Err(StorageError::Io {
                    status: None,
                    retryable: true,
                    source: format!("byte stream ended with {remaining} bytes left to read").into(),
                });
            };
            let len = remaining.min(bytes.len() as u64);
            bytes.truncate(len as usize);
            Ok(Some((bytes, (download, remaining - len))))
        })
        .boxed(),
    )
}

pub async fn read_with_meta(
    storage: Arc<dyn StorageBackend>,
    path: &Path,
    options: ReadOptions,
    retries: usize,
) -> StorageResult<(Bytes, Metadata)> {
    let (meta, range, body) = read_stream_with_meta(storage, path, options, retries).await?;
    let bytes = collect_body(range, body, &mut 0)
        .await
        .map_err(|error| match error {
            StorageError::NotFound { path, source } => StorageError::Precondition { path, source },
            error => error,
        })?;
    Ok((bytes, meta))
}

pub async fn read_stream_with_meta(
    storage: Arc<dyn StorageBackend>,
    path: &Path,
    options: ReadOptions,
    retries: usize,
) -> StorageResult<(Metadata, Range<u64>, ByteStream)> {
    let request = GetRequest {
        storage,
        path: path.clone(),
        options,
    };
    let download = open_download(request, retries).await?;
    Ok((
        download.meta.clone(),
        download.remaining.clone(),
        download.into_stream(),
    ))
}

async fn open_download(
    request: GetRequest,
    mut retries: usize,
) -> StorageResult<StreamingDownload> {
    let result = request_with_retry(&request, &mut retries).await?;
    if request.options.snapshot
        && let Some(ReadGuard::IfMatch(etag)) = &result.resume
        && (!crate::storage::strong_etag(etag)
            || result
                .meta
                .e_tag
                .as_deref()
                .is_none_or(|v| !crate::storage::strong_etag(v)))
    {
        return Err(StorageError::Precondition {
            path: request.path.to_string(),
            source: "cannot resume snapshot with weak ETag".into(),
        });
    }
    let expected_range = match &request.options.span {
        ReadSpan::Range(range) => {
            if range.start >= range.end || range.start >= result.meta.size {
                return Err(Error::invalid_input(format!(
                    "invalid range {range:?} for '{}' with {} bytes",
                    request.path, result.meta.size
                ))
                .into());
            }
            range.start..range.end.min(result.meta.size)
        }
        ReadSpan::Suffix(suffix) => result.meta.size.saturating_sub(*suffix)..result.meta.size,
        ReadSpan::Full => 0..result.meta.size,
    };
    if result.range != expected_range {
        return Err(StorageError::Io {
            status: None,
            retryable: true,
            source: format!(
                "object at '{}' returned range {:?}, expected {:?}",
                request.path, result.range, expected_range
            )
            .into(),
        });
    }
    Ok(StreamingDownload {
        request,
        remaining: expected_range,
        meta: result.meta.clone(),
        resume: result.resume,
        body: result.body,
        retries,
    })
}

struct StreamingDownload {
    request: GetRequest,
    remaining: Range<u64>,
    meta: Metadata,
    resume: Option<ReadGuard>,
    body: ByteStream,
    retries: usize,
}

impl StreamingDownload {
    fn into_stream(self) -> ByteStream {
        stream::try_unfold(self, |download| download.next()).boxed()
    }

    async fn next(mut self) -> StorageResult<Option<(Bytes, Self)>> {
        loop {
            let error = match self.body.next().await {
                Some(Ok(bytes)) => {
                    if bytes.len() as u64 > self.remaining.end - self.remaining.start {
                        return Err(StorageError::Io {
                            status: None,
                            retryable: false,
                            source: format!(
                                "object body at '{}' exceeds remaining range {:?}: chunk length {}",
                                self.request.path,
                                self.remaining,
                                bytes.len()
                            )
                            .into(),
                        });
                    }
                    // The length check above bounds this addition by the range end.
                    self.remaining.start += bytes.len() as u64;
                    return Ok(Some((bytes, self)));
                }
                None if self.remaining.is_empty() => return Ok(None),
                None => StorageError::Io {
                    status: None,
                    retryable: true,
                    source: format!(
                        "object body at '{}' ended before remaining range {:?}",
                        self.request.path, self.remaining
                    )
                    .into(),
                },
                Some(Err(error)) => error,
            };
            if self.remaining.is_empty() || self.retries == 0 || !error.is_retryable_read() {
                return Err(error);
            }
            let Some(guard) = self.resume.take() else {
                return Err(error);
            };
            self.request.options.guard = Some(guard);
            self.retries -= 1;
            self.request.options.span = ReadSpan::Range(self.remaining.clone());
            // Release the failed response before opening another connection.
            self.body = stream::empty().boxed();
            let result = match request_with_retry(&self.request, &mut self.retries).await {
                // Custom stores may reject conditions without advertising capabilities.
                Err(StorageError::NotSupported { .. }) => return Err(error),
                result => result?,
            };
            // Also verify metadata: custom stores may ignore conditional GET options.
            if result.meta.e_tag != self.meta.e_tag
                || result.meta.version != self.meta.version
                || result.meta.size != self.meta.size
            {
                return Err(StorageError::Precondition {
                    path: self.request.path.to_string(),
                    source: format!(
                        "object changed while resuming a streaming download: \
                         ETag {:?} -> {:?}, version {:?} -> {:?}, size {} -> {}",
                        self.meta.e_tag,
                        result.meta.e_tag,
                        self.meta.version,
                        result.meta.version,
                        self.meta.size,
                        result.meta.size
                    )
                    .into(),
                });
            }
            if result.range != self.remaining {
                return Err(StorageError::Io {
                    status: None,
                    retryable: true,
                    source: format!(
                        "object at '{}' returned range {:?}, expected remaining range {:?}",
                        self.request.path, result.range, self.remaining
                    )
                    .into(),
                });
            }
            self.resume = result.resume;
            self.body = result.body;
        }
    }
}

#[cfg(all(test, any(feature = "aws", feature = "gcp")))]
mod tests {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    use crate::storage::Path;
    #[cfg(any(feature = "gcp", feature = "huggingface"))]
    use rstest::rstest;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::sync::Notify;
    use tokio::task::JoinHandle;
    use url::Url;

    use super::*;
    #[cfg(feature = "gcp")]
    use crate::storage::Storage;
    use crate::storage::{StorageOptionsAccessor, StorageParams, StorageRegistry};

    #[cfg(any(feature = "gcp", feature = "huggingface"))]
    const DATA: &str = "abcdefghijklmnop";
    const UNAVAILABLE: &str =
        "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";

    /// A real HTTP body whose connection closes only after the test consumes its
    /// first chunk. This ensures an actual mid-body failure, without a sleep.
    struct PartialBodyServer {
        endpoint: String,
        requests: Arc<Mutex<Vec<String>>>,
        close_body: Arc<Notify>,
        task: JoinHandle<()>,
    }

    impl PartialBodyServer {
        async fn start(responses: Vec<String>, partial_response: usize) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let endpoint = format!("http://{}", listener.local_addr().unwrap());
            let requests = Arc::new(Mutex::new(Vec::new()));
            let close_body = Arc::new(Notify::new());
            let recorded = requests.clone();
            let closed = close_body.clone();
            let task = tokio::spawn(async move {
                let mut responses = responses.into_iter();
                let mut index = 0;
                loop {
                    let (mut socket, _) = listener.accept().await.unwrap();
                    let mut request = Vec::new();
                    let mut buffer = [0; 1024];
                    while !request.ends_with(b"\r\n\r\n") {
                        let count = socket.read(&mut buffer).await.unwrap();
                        assert_ne!(count, 0);
                        request.extend_from_slice(&buffer[..count]);
                    }
                    recorded
                        .lock()
                        .unwrap()
                        .push(String::from_utf8(request).unwrap().to_ascii_lowercase());
                    let response = responses.next().unwrap_or_else(|| UNAVAILABLE.into());
                    socket.write_all(response.as_bytes()).await.unwrap();
                    if index == partial_response {
                        closed.notified().await;
                    }
                    socket.shutdown().await.unwrap();
                    index += 1;
                }
            });
            Self {
                endpoint,
                requests,
                close_body,
                task,
            }
        }
    }

    impl Drop for PartialBodyServer {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    #[cfg(any(feature = "gcp", feature = "huggingface"))]
    fn response(range: Range<usize>, is_partial: bool, etag: &str) -> String {
        let status = if range == (0..16) {
            "200 OK"
        } else {
            "206 Partial Content"
        };
        let body_end = if is_partial {
            range.start + 4
        } else {
            range.end
        };
        format!(
            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/16\r\n\
             ETag: \"{etag}\"\r\nx-goog-generation: 123\r\nConnection: close\r\n\r\n{}",
            range.len(),
            range.start,
            range.end - 1,
            &DATA[range.start..body_end]
        )
    }

    #[cfg(feature = "gcp")]
    async fn gcs_store(
        server: &PartialBodyServer,
        client_retries: usize,
        retries: usize,
    ) -> Arc<Storage> {
        let options = HashMap::from([
            ("use_opendal".into(), "true".into()),
            ("endpoint".into(), server.endpoint.clone()),
            ("skip_signature".into(), "true".into()),
            ("disable_config_load".into(), "true".into()),
            ("disable_vm_metadata".into(), "true".into()),
            ("client_max_retries".into(), client_retries.to_string()),
            ("download_retry_count".into(), retries.to_string()),
        ]);
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                options,
            ))),
            ..Default::default()
        };
        StorageRegistry::default()
            .new_store(Url::parse("gs://test-bucket").unwrap(), &params)
            .await
            .unwrap()
    }

    #[cfg(feature = "gcp")]
    #[rstest]
    #[case::resume(1, false, false)]
    #[case::changed_object(1, true, false)]
    #[case::shared_budget_exhausted(2, false, true)]
    #[case::shared_budget_recovered(3, false, true)]
    #[tokio::test]
    async fn streaming_opendal_gcs_resume(
        #[case] retry_count: usize,
        #[case] is_replaced: bool,
        #[case] has_request_errors: bool,
        #[values(false, true)] is_range: bool,
        #[values(false, true)] snapshot: bool,
    ) {
        let range = if is_range { 3..13 } else { 0..16 };
        let mut responses = Vec::new();
        if has_request_errors {
            responses.push(UNAVAILABLE.into());
        }
        let partial_response = responses.len();
        responses.push(response(range.clone(), true, "original"));
        if has_request_errors {
            responses.push(UNAVAILABLE.into());
        }
        responses.push(response(
            range.start + 4..range.end,
            false,
            if is_replaced {
                "replacement"
            } else {
                "original"
            },
        ));
        let server = PartialBodyServer::start(responses, partial_response).await;
        let store = gcs_store(&server, if snapshot { 3 } else { 0 }, retry_count).await;
        let path = Path::from("data.lance");
        let mut stream = if snapshot {
            let options = ReadOptions {
                span: if is_range {
                    crate::storage::ReadSpan::Range(range.start as u64..range.end as u64)
                } else {
                    Default::default()
                },
                ..Default::default()
            };
            store.read_snapshot_stream(&path, options).await.unwrap().2
        } else if is_range {
            store
                .open(&path)
                .await
                .unwrap()
                .get_range_stream_u64(range.start as u64..range.end as u64)
                .await
                .unwrap()
        } else {
            store.open(&path).await.unwrap().get_stream().await.unwrap()
        };
        assert_eq!(
            stream.next().await.unwrap().unwrap(),
            &DATA[range.start..range.start + 4]
        );
        server.close_body.notify_one();
        let next = stream.next().await.unwrap();
        if is_replaced {
            let error = next.unwrap_err();
            assert!(matches!(error, StorageError::Precondition { .. }));
            let message = if snapshot {
                "did not match its requested ETag"
            } else {
                "object changed"
            };
            assert!(error.to_string().contains(message), "{error}");
        } else if retry_count == 2 {
            let error = next.unwrap_err();
            assert!(error.is_retryable_read());
            assert!(error.to_string().contains("503"), "{error}");
        } else {
            assert_eq!(next.unwrap(), &DATA[range.start + 4..range.end]);
        }
        assert!(stream.next().await.is_none());
        let requests = server.requests.lock().unwrap();
        assert_eq!(requests.len(), retry_count + 1);
        for request in &requests[partial_response + 1..] {
            assert!(
                request.starts_with("get /storage/v1/b/test-bucket/o/data.lance?"),
                "{request}"
            );
            assert!(request.contains("if-match: \"original\"\r\n"), "{request}");
            assert!(
                request.contains(&format!(
                    "range: bytes={}-{}\r\n",
                    range.start + 4,
                    range.end - 1
                )),
                "{request}"
            );
        }
    }

    #[cfg(feature = "aws")]
    #[tokio::test]
    async fn weak_etag_snapshot_never_accepts_mixed_representations() {
        let first = r#"{"a":1,"b":2}"#;
        let second = r#"{"b":2,"a":1}"#;
        let responses = [
            ("200 OK", "13", "0-12", &first[..4]),
            ("206 Partial Content", "9", "4-12", &second[4..]),
        ]
        .map(|(status, size, range, body)| {
            format!(
                "HTTP/1.1 {status}\r\nContent-Length: {size}\r\nContent-Range: bytes {range}/13\r\n\
                 ETag: W/\"same\"\r\nLast-Modified: Wed, 01 Jul 2026 00:00:00 GMT\r\n\
                 Connection: close\r\n\r\n{body}"
            )
        });
        let server = PartialBodyServer::start(responses.into(), 0).await;
        let options = HashMap::from([
            ("use_opendal".into(), "false".into()),
            ("aws_endpoint".into(), server.endpoint.clone()),
            ("aws_region".into(), "us-east-1".into()),
            ("aws_access_key_id".into(), "test".into()),
            ("aws_secret_access_key".into(), "test".into()),
            ("allow_http".into(), "true".into()),
            ("client_max_retries".into(), "1".into()),
            ("download_retry_count".into(), "0".into()),
        ]);
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                options,
            ))),
            ..Default::default()
        };
        let store = StorageRegistry::default()
            .new_store(Url::parse("s3://bucket").unwrap(), &params)
            .await
            .unwrap();
        match store
            .read_snapshot_stream(&Path::from("data.lance"), Default::default())
            .await
        {
            Err(error) => {
                assert!(
                    matches!(error, StorageError::Precondition { .. }),
                    "{error}"
                );
                assert!(error.to_string().contains("weak ETag"), "{error}");
                assert_eq!(server.requests.lock().unwrap().len(), 1);
            }
            Ok((_, _, mut body)) => {
                let mut bytes = body.next().await.unwrap().unwrap().to_vec();
                server.close_body.notify_one();
                while let Some(chunk) = body.next().await {
                    match chunk {
                        Ok(chunk) => bytes.extend_from_slice(&chunk),
                        Err(_) => return,
                    }
                }
                assert!(
                    bytes == first.as_bytes() || bytes == second.as_bytes(),
                    "snapshot accepted mixed bytes: {}",
                    String::from_utf8_lossy(&bytes)
                );
            }
        }
    }

    #[cfg(feature = "gcp")]
    #[tokio::test]
    async fn snapshot_resume_rejects_shifted_response_range() {
        let server = PartialBodyServer::start(
            vec![
                response(0..16, true, "original"),
                response(0..12, false, "original"),
            ],
            0,
        )
        .await;
        let store = gcs_store(&server, 3, 1).await;
        let (_, _, mut body) = store
            .read_snapshot_stream(&Path::from("data.lance"), Default::default())
            .await
            .unwrap();
        assert_eq!(body.next().await.unwrap().unwrap(), &DATA[..4]);
        server.close_body.notify_one();
        let error = body.next().await.unwrap().unwrap_err();
        assert!(matches!(error, StorageError::Precondition { .. }));
        assert!(error.to_string().contains("Content-Range"), "{error}");
        assert!(body.next().await.is_none());
        let requests = server.requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert!(requests[1].contains("range: bytes=4-15\r\n"));
    }

    #[cfg(feature = "gcp")]
    #[tokio::test]
    async fn snapshot_full_get_rejects_partial_content_range() {
        let shifted =
            response(4..16, false, "original").replacen("206 Partial Content", "200 OK", 1);
        let server = PartialBodyServer::start(vec![shifted], usize::MAX).await;
        let store = gcs_store(&server, 3, 1).await;
        let error = store
            .read_snapshot_stream(&Path::from("data.lance"), Default::default())
            .await
            .err()
            .unwrap();
        assert!(matches!(error, StorageError::Precondition { .. }));
        assert!(error.to_string().contains("Content-Range"), "{error}");
        assert_eq!(server.requests.lock().unwrap().len(), 1);
    }

    #[cfg(feature = "gcp")]
    #[tokio::test]
    async fn expected_generation_does_not_resume_inside_opendal() {
        let server = PartialBodyServer::start(
            vec![
                response(3..13, true, "original"),
                response(3..13, false, "replacement"),
            ],
            0,
        )
        .await;
        let store = gcs_store(&server, 3, 1).await;
        let reader = store
            .open_with_expected_generation(&Path::from("data.lance"), 16, "\"original\"")
            .await
            .unwrap();
        server.close_body.notify_one();
        let error = reader.get_range_u64(3..13).await.unwrap_err();
        assert!(matches!(error, StorageError::Precondition { .. }));
        let requests = server.requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        for request in requests.iter() {
            assert!(request.contains("range: bytes=3-12\r\n"), "{request}");
            assert!(request.contains("if-match: \"original\"\r\n"), "{request}");
        }
    }

    #[cfg(feature = "huggingface")]
    #[rstest]
    #[case::temporary(0, true)]
    #[case::above_retry_bound(301, false)]
    #[tokio::test]
    async fn snapshot_huggingface_respects_retry_after(
        #[case] retry_after: u32,
        #[case] retryable: bool,
        #[values(0, 3)] client_retries: usize,
    ) {
        let throttled = format!(
            "HTTP/1.1 429 Too Many Requests\r\nRetry-After: {retry_after}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        let server = PartialBodyServer::start(
            vec![throttled, response(0..16, false, "original")],
            usize::MAX,
        )
        .await;
        let options = HashMap::from([
            ("client_max_retries".into(), client_retries.to_string()),
            ("download_retry_count".into(), "1".into()),
            ("download_mode".into(), "http".into()),
        ]);
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                options,
            ))),
            ..Default::default()
        };
        let store = crate::storage::providers::huggingface::HuggingfaceStoreProvider
            .new_store_with_test_endpoint(
                Url::parse("hf://datasets/acme/repo").unwrap(),
                &params,
                &server.endpoint,
            )
            .await
            .unwrap();
        let result = store
            .read_snapshot_stream(&Path::from("data.lance"), Default::default())
            .await;
        if retryable {
            let (_, _, body) = result.unwrap();
            assert_eq!(collect_body(0..16, body, &mut 0).await.unwrap(), DATA);
        } else {
            let error = result.err().unwrap();
            assert!(error.to_string().contains("exceeds"), "{error}");
        }
        assert_eq!(
            server.requests.lock().unwrap().len(),
            usize::from(retryable) + 1
        );
    }

    #[cfg(feature = "huggingface")]
    #[rstest]
    #[tokio::test]
    async fn streaming_opendal_huggingface_preserves_body_error(
        #[values(false, true)] is_range: bool,
    ) {
        let range = if is_range { 3..13 } else { 0..16 };
        let server =
            PartialBodyServer::start(vec![response(range.clone(), true, "original")], 0).await;
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                HashMap::from([
                    ("client_max_retries".into(), "0".into()),
                    ("download_retry_count".into(), "3".into()),
                    ("download_mode".into(), "http".into()),
                ]),
            ))),
            ..Default::default()
        };
        let store = crate::storage::providers::huggingface::HuggingfaceStoreProvider
            .new_store_with_test_endpoint(
                Url::parse("hf://datasets/acme/repo").unwrap(),
                &params,
                &server.endpoint,
            )
            .await
            .unwrap();
        let reader = store.open(&Path::from("data.lance")).await.unwrap();
        let mut stream = if is_range {
            reader
                .get_range_stream_u64(range.start as u64..range.end as u64)
                .await
        } else {
            reader.get_stream().await
        }
        .unwrap();
        assert_eq!(
            stream.next().await.unwrap().unwrap(),
            &DATA[range.start..range.start + 4]
        );
        server.close_body.notify_one();
        let error = stream.next().await.unwrap().unwrap_err();
        assert!(matches!(error, StorageError::Io { .. }));
        assert!(error.to_string().contains("body"), "{error}");
        assert!(stream.next().await.is_none());
        assert_eq!(server.requests.lock().unwrap().len(), 1);
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod local_tests {
    use super::*;
    use crate::object_reader::CloudObjectReader;
    use crate::traits::Reader;
    use object_store::local::LocalFileSystem;

    #[tokio::test]
    async fn local_file_streaming_reads_small_large_and_ranged_payloads() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = dir.path().join("blob.bin");
        // > LOCAL_STREAM_CHUNK_SIZE (4 MiB) to exercise multi-chunk local streaming.
        let total_len = 4 * 1024 * 1024 + 123_456;
        let payload: Vec<u8> = (0..total_len).map(|i| (i % 251) as u8).collect();
        std::fs::write(&file_path, &payload).unwrap();

        let store: Arc<dyn StorageBackend> =
            crate::storage::backend::object_store::from_object_store(Arc::new(
                LocalFileSystem::new_with_prefix(dir.path()).unwrap(),
            ));
        let path = Path::from("blob.bin");

        // Sub-chunk range starting at a non-zero offset.
        let range = 17..4096 + 33;
        let (bytes, meta) = read_with_meta(
            store.clone(),
            &path,
            ReadOptions {
                span: crate::storage::ReadSpan::Range(range.start as u64..range.end as u64),
                ..Default::default()
            },
            0,
        )
        .await
        .unwrap();
        assert_eq!(meta.size, total_len as u64);
        assert_eq!(bytes.as_ref(), &payload[range]);

        // Full > 4 MiB file streams across multiple chunks cleanly.
        let (full, _) = read_with_meta(store.clone(), &path, ReadOptions::default(), 0)
            .await
            .unwrap();
        assert_eq!(full.as_ref(), payload.as_slice());
    }

    #[test]
    fn local_file_streaming_works_outside_tokio_runtime() {
        let dir = tempfile::tempdir().unwrap();
        let payload: Vec<u8> = (0..100_000).map(|i| (i % 241) as u8).collect();
        std::fs::write(dir.path().join("outside.bin"), &payload).unwrap();

        let store: Arc<dyn StorageBackend> =
            crate::storage::backend::object_store::from_object_store(Arc::new(
                LocalFileSystem::new_with_prefix(dir.path()).unwrap(),
            ));
        let reader = CloudObjectReader::new(
            store,
            Path::from("outside.bin"),
            4096,
            Some(payload.len()),
            0,
        )
        .unwrap();

        let range = 1337..65_432;
        let collected = futures::executor::block_on(async {
            let mut stream = reader
                .get_range_stream_u64(range.start as u64..range.end as u64)
                .await
                .unwrap();
            let mut out = Vec::new();
            while let Some(chunk) = stream.next().await {
                out.extend_from_slice(&chunk.unwrap());
            }
            out
        });
        assert_eq!(collected, &payload[range]);
    }
}
