// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::ops::Range;
use std::sync::Arc;

use bytes::{Bytes, BytesMut};
use futures::{StreamExt, TryStreamExt, stream};
use lance_core::Error;

use super::{ConditionalGetSupport, GetRequest};
use crate::storage::hf_throttle::is_storage_huggingface_rate_limited;
use crate::storage::{
    Error as StorageError, GetOptions, GetResult, GetResultPayload, ObjectMeta, Path,
    Result as StorageResult, StorageBackend,
};
use crate::storage::{SnapshotGet, strong_etag};
use crate::traits::ByteStream;

// One budget bounds the entire download, including requests to reopen a failed body.
async fn request_with_retry(
    request: &GetRequest,
    retries: &mut usize,
    exact: bool,
) -> StorageResult<GetResult> {
    loop {
        if exact {
            tracing::debug!("requesting admitted copy range");
        }
        match request
            .storage
            .get_opts(&request.path, request.options.clone())
            .await
        {
            Ok(result) => return Ok(result),
            Err(error) => {
                // OpenDAL already owns retries for handled Hugging Face rate limits.
                if *retries == 0
                    || !matches!(error, StorageError::Generic { .. })
                    || is_storage_huggingface_rate_limited(&error)
                {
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
    let limit = match &request.options.range {
        Some(range) if range.end.saturating_sub(range.start) > usize::MAX as u64 => {
            let end = range.end;
            request.options.range = Some(range.start..u64::MAX);
            Some(end)
        }
        _ => None,
    };
    let download = open_download(request, retries, None).await?;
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
                return Err(StorageError::Generic {
                    store: "lance",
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

async fn collect_stream_bytes(
    mut stream: ByteStream,
    size_hint: Option<u64>,
) -> StorageResult<Bytes> {
    let first = stream.try_next().await?.unwrap_or_default();
    match stream.try_next().await? {
        None => Ok(first),
        Some(second) => {
            let mut buffer = BytesMut::with_capacity(
                size_hint
                    .and_then(|s| usize::try_from(s).ok())
                    .unwrap_or_else(|| first.len() + second.len()),
            );
            buffer.extend_from_slice(&first);
            buffer.extend_from_slice(&second);
            drop((first, second));
            while let Some(chunk) = stream.try_next().await? {
                buffer.extend_from_slice(&chunk);
            }
            Ok(buffer.freeze())
        }
    }
}

pub async fn read_with_meta(
    storage: Arc<dyn StorageBackend>,
    path: &Path,
    options: GetOptions,
    retries: usize,
) -> StorageResult<(Bytes, ObjectMeta)> {
    let (meta, range, body) = read_stream_with_meta(storage, path, options, retries).await?;
    let bytes = collect_stream_bytes(body, Some(range.end - range.start))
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
    options: GetOptions,
    retries: usize,
) -> StorageResult<(ObjectMeta, Range<u64>, ByteStream)> {
    let request = GetRequest {
        storage,
        path: path.clone(),
        options,
    };
    let download = open_download(request, retries, None).await?;
    Ok((
        download.meta.clone(),
        download.remaining.clone(),
        download.into_stream(),
    ))
}

/// Stream one admitted immutable object's exact range. Resume only using the
/// same usable condition selected from its independent HEAD.
pub async fn read_exact_range_stream(
    storage: Arc<dyn StorageBackend>,
    path: &Path,
    options: GetOptions,
    size: u64,
    retries: usize,
) -> StorageResult<ByteStream> {
    let request = GetRequest {
        storage,
        path: path.clone(),
        options,
    };
    let download = open_download(request, retries, Some(size)).await?;
    Ok(download.into_stream())
}

#[cfg(not(target_arch = "wasm32"))]
const LOCAL_STREAM_CHUNK_SIZE: usize = 4 * 1024 * 1024;

#[cfg(not(target_arch = "wasm32"))]
async fn maybe_spawn_blocking_io<F, T>(f: F) -> StorageResult<T>
where
    F: FnOnce() -> StorageResult<T> + Send + 'static,
    T: Send + 'static,
{
    match tokio::runtime::Handle::try_current() {
        Ok(handle) => handle
            .spawn_blocking(f)
            .await
            .map_err(|err| StorageError::Generic {
                store: "LocalFileSystem",
                source: Box::new(err),
            })?,
        Err(_) => f(),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn stream_local_file_range(file: std::fs::File, range: Range<u64>) -> ByteStream {
    use std::io::{Read, Seek, SeekFrom};

    let remaining = range.end.saturating_sub(range.start);
    let seek_to = Some(range.start);
    stream::try_unfold(
        (file, seek_to, remaining),
        |(mut file, seek_to, remaining)| async move {
            if remaining == 0 {
                return Ok(None);
            }
            let to_read = remaining.min(LOCAL_STREAM_CHUNK_SIZE as u64);
            let cap = usize::try_from(to_read).map_err(|err| StorageError::Generic {
                store: "LocalFileSystem",
                source: Box::new(err),
            })?;
            maybe_spawn_blocking_io(move || {
                if let Some(offset) = seek_to {
                    file.seek(SeekFrom::Start(offset))
                        .map_err(|err| StorageError::Generic {
                            store: "LocalFileSystem",
                            source: Box::new(err),
                        })?;
                }
                let mut buf = Vec::with_capacity(cap);
                let read = (&mut file)
                    .take(to_read)
                    .read_to_end(&mut buf)
                    .map_err(|err| StorageError::Generic {
                        store: "LocalFileSystem",
                        source: Box::new(err),
                    })?;
                if read == 0 {
                    // End the inner stream on premature EOF so StreamingDownload::next
                    // preserves its exact truncation error / retry semantics.
                    return Ok(None);
                }
                Ok(Some((
                    Bytes::from(buf),
                    (file, None, remaining - read as u64),
                )))
            })
            .await
        },
    )
    .boxed()
}

fn get_result_into_stream(result: GetResult) -> ByteStream {
    #[cfg(not(target_arch = "wasm32"))]
    if let GetResultPayload::File(file, _path) = result.payload {
        return stream_local_file_range(file, result.range);
    }
    result.into_stream()
}

async fn open_download(
    request: GetRequest,
    mut retries: usize,
    exact_size: Option<u64>,
) -> StorageResult<StreamingDownload> {
    let result = request_with_retry(&request, &mut retries, exact_size.is_some()).await?;
    if let Some(size) = exact_size {
        validate_exact_response(&request, &result, size)?;
    }
    if request.options.extensions.get::<SnapshotGet>().is_some()
        && result.extensions.get::<SnapshotGet>().is_none()
        && result
            .meta
            .e_tag
            .as_deref()
            .is_some_and(|etag| !strong_etag(etag))
    {
        // A native client can resume internally using a weak validator.
        return Err(StorageError::Precondition {
            path: request.path.to_string(),
            source: "cannot verify a snapshot download with a weak ETag".into(),
        });
    }
    let expected_range = match (&request.options.range, request.options.suffix) {
        (Some(range), _) => {
            if range.start >= range.end || range.start >= result.meta.size {
                return Err(Error::invalid_input(format!(
                    "invalid range {range:?} for '{}' with {} bytes",
                    request.path, result.meta.size
                ))
                .into());
            }
            range.start..range.end.min(result.meta.size)
        }
        (None, Some(suffix)) => result.meta.size.saturating_sub(suffix)..result.meta.size,
        (None, None) => 0..result.meta.size,
    };
    if result.range != expected_range {
        return Err(StorageError::Generic {
            store: "lance",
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
        conditions: result.extensions.get::<ConditionalGetSupport>().copied(),
        body: get_result_into_stream(result),
        retries,
        exact_size,
    })
}

fn validate_exact_response(
    request: &GetRequest,
    result: &GetResult,
    size: u64,
) -> StorageResult<()> {
    let support = result.extensions.get::<ConditionalGetSupport>();
    let matches_etag = request.options.if_match.as_deref().is_none_or(|etag| {
        strong_etag(etag)
            && result.meta.e_tag.as_deref() == Some(etag)
            && support.is_none_or(|cap| cap.has_if_match)
    });
    let matches_version = request.options.version.as_deref().is_none_or(|version| {
        !version.is_empty()
            && version != "null"
            && result.meta.version.as_deref() == Some(version)
            && support.is_none_or(|cap| cap.has_version)
    });
    if result.meta.size != size
        || request.options.range.as_ref() != Some(&result.range)
        || !matches_etag
        || !matches_version
    {
        return Err(StorageError::Precondition {
            path: request.path.to_string(),
            source: "response does not match the admitted size, range or generation".into(),
        });
    }
    Ok(())
}

struct StreamingDownload {
    request: GetRequest,
    remaining: Range<u64>,
    meta: ObjectMeta,
    conditions: Option<ConditionalGetSupport>,
    body: ByteStream,
    retries: usize,
    exact_size: Option<u64>,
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
                        return Err(StorageError::Generic {
                            store: "lance",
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
                None => StorageError::Generic {
                    store: "lance",
                    source: format!(
                        "object body at '{}' ended before remaining range {:?}",
                        self.request.path, self.remaining
                    )
                    .into(),
                },
                Some(Err(error)) => error,
            };
            if self.remaining.is_empty()
                || self.retries == 0
                || !matches!(error, StorageError::Generic { .. })
            {
                return Err(error);
            }
            // Prefer one supported guard: some adapters return versions in metadata
            // but cannot use them as request conditions (e.g. OpenDAL GCS).
            if self.exact_size.is_none() {
                self.request.options.if_match = self.meta.e_tag.clone().filter(|etag| {
                    self.conditions.is_none_or(|support| support.has_if_match)
                        && (self
                            .request
                            .options
                            .extensions
                            .get::<SnapshotGet>()
                            .is_none()
                            || strong_etag(etag))
                });
                self.request.options.version = self.meta.version.clone().filter(|_| {
                    self.request.options.if_match.is_none()
                        && self.conditions.is_none_or(|support| support.has_version)
                });
            }
            if self.request.options.if_match.is_none() && self.request.options.version.is_none() {
                // Preserve the body failure when no condition can prevent mixing objects.
                return Err(error);
            }
            self.retries -= 1;
            self.request.options.suffix = None;
            self.request.options.range = Some(
                if self.remaining.end - self.remaining.start > usize::MAX as u64 {
                    self.remaining.start..u64::MAX
                } else {
                    self.remaining.clone()
                },
            );
            // Release the failed response before opening another connection.
            self.body = stream::empty().boxed();
            let result = match request_with_retry(
                &self.request,
                &mut self.retries,
                self.exact_size.is_some(),
            )
            .await
            {
                // Custom stores may reject conditions without advertising capabilities.
                Err(StorageError::NotSupported { .. }) => return Err(error),
                result => result?,
            };
            if let Some(size) = self.exact_size {
                validate_exact_response(&self.request, &result, size)?;
            }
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
                return Err(StorageError::Generic {
                    store: "lance",
                    source: format!(
                        "object at '{}' returned range {:?}, expected remaining range {:?}",
                        self.request.path, result.range, self.remaining
                    )
                    .into(),
                });
            }
            self.body = get_result_into_stream(result);
        }
    }
}

#[cfg(all(test, feature = "gcp"))]
mod tests {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    use crate::storage::Path;
    use rstest::rstest;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::sync::Notify;
    use tokio::task::JoinHandle;
    use url::Url;

    use super::*;
    use crate::storage::{Storage, StorageOptionsAccessor, StorageParams, StorageRegistry};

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
             ETag: {etag}\r\nx-goog-generation: 123\r\nConnection: close\r\n\r\n{}",
            range.len(),
            range.start,
            range.end - 1,
            &DATA[range.start..body_end]
        )
    }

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
            let options = GetOptions {
                range: is_range.then_some(range.start as u64..range.end as u64),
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
            assert!(matches!(error, StorageError::Generic { .. }));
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
            assert!(request.contains("if-match: original\r\n"), "{request}");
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

    #[tokio::test]
    async fn snapshot_resume_accepts_quoted_emulator_etag() {
        let server = PartialBodyServer::start(
            vec![
                response(0..16, true, "\"original\""),
                response(4..16, false, "\"original\""),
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
        assert_eq!(body.next().await.unwrap().unwrap(), &DATA[4..]);
        assert!(body.next().await.is_none());
        let requests = server.requests.lock().unwrap();
        assert!(
            requests[1].contains("if-match: original\r\n"),
            "{}",
            requests[1]
        );
    }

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
            .open_with_expected_generation(&Path::from("data.lance"), 16, "original")
            .await
            .unwrap();
        server.close_body.notify_one();
        let error = reader.get_range_u64(3..13).await.unwrap_err();
        assert!(matches!(error, StorageError::Precondition { .. }));
        let requests = server.requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        for request in requests.iter() {
            assert!(request.contains("range: bytes=3-12\r\n"), "{request}");
            assert!(request.contains("if-match: original\r\n"), "{request}");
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
            assert_eq!(collect_stream_bytes(body, Some(16)).await.unwrap(), DATA);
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
        assert!(matches!(
            error,
            StorageError::Generic {
                store: "IoError",
                ..
            }
        ));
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
        let total_len = LOCAL_STREAM_CHUNK_SIZE + 123_456;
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
            GetOptions {
                range: Some(range.start as u64..range.end as u64),
                ..Default::default()
            },
            0,
        )
        .await
        .unwrap();
        assert_eq!(meta.size, total_len as u64);
        assert_eq!(bytes.as_ref(), &payload[range]);

        // Full > 4 MiB file streams across multiple chunks cleanly.
        let (full, _) = read_with_meta(store.clone(), &path, GetOptions::default(), 0)
            .await
            .unwrap();
        assert_eq!(full.as_ref(), payload.as_slice());

        // Premature EOF terminates the local file stream cleanly so
        // StreamingDownload::next can surface its truncation error.
        let file = std::fs::File::open(&file_path).unwrap();
        let mut truncated = stream_local_file_range(file, 0..(total_len as u64 + 64));
        let mut received = 0usize;
        while let Some(chunk) = truncated.next().await {
            received += chunk.unwrap().len();
        }
        assert_eq!(received, total_len);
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
