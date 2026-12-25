// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use futures::future::BoxFuture;
use object_store::path::Path;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use tokio::task::JoinHandle;

/// Retry individual upload parts without replaying publication. The service
/// writer must stay available for abort when a caller cancels a pending part.
pub(in crate::storage) fn conditional_operator(
    operator: &opendal::Operator,
    part_retries: usize,
) -> opendal::Operator {
    let context = operator.base_context();
    let transport = ConditionalTransport {
        inner: context.http_transport().clone(),
        part_retries,
    };
    operator
        .clone()
        .with_context(context.with_http_transport(opendal::HttpTransporter::new(transport)))
}

#[derive(Debug)]
struct ConditionalTransport {
    inner: opendal::HttpTransporter,
    part_retries: usize,
}

impl ConditionalTransport {
    async fn part_attempt(
        &self,
        req: http::Request<opendal::Buffer>,
    ) -> opendal::Result<http::Response<opendal::HttpBody>> {
        let response = self.inner.fetch(req).await?;
        if response.status().is_success() {
            return Ok(response);
        }
        let (parts, mut body) = response.into_parts();
        let body = body.to_buffer().await?;
        let code = crate::storage::throttle::error_document_code(&String::from_utf8_lossy(
            &body.to_bytes(),
        ));
        // S3 reports RequestTimeout as 400 and OperationAborted as 409.
        // Keep permanent S3 errors intact for the service's normal error mapping.
        let retry = match code.as_deref() {
            Some(
                "RequestTimeout"
                | "OperationAborted"
                | "InternalError"
                | "SlowDown"
                | "ServiceUnavailable"
                | "TooManyRequests"
                | "ExceedAccountQPSLimit"
                | "ExceedAccountRateLimit"
                | "ExceedBucketQPSLimit"
                | "ExceedBucketRateLimit",
            ) => true,
            Some("NoSuchBucket" | "NoSuchKey" | "InvalidRange" | "ConditionalRequestConflict") => {
                false
            }
            _ => matches!(
                parts.status.as_u16(),
                408 | 429 | 499 | 500 | 502 | 503 | 504
            ),
        };
        if retry {
            return Err(opendal::Error::new(
                opendal::ErrorKind::Unexpected,
                format!(
                    "S3 UploadPart returned {} ({})",
                    parts.status,
                    code.as_deref().unwrap_or("unknown error")
                ),
            )
            .set_temporary());
        }
        let length = body.len() as u64;
        Ok(http::Response::from_parts(
            parts,
            opendal::HttpBody::new(futures::stream::iter([Ok(body)]), Some(length)),
        ))
    }
}

impl opendal::HttpTransport for ConditionalTransport {
    async fn fetch(
        &self,
        req: http::Request<opendal::Buffer>,
    ) -> opendal::Result<http::Response<opendal::HttpBody>> {
        use opendal::{Error, ErrorKind};
        if req.method() == http::Method::PUT
            && req.uri().query().is_some_and(|q| {
                url::form_urlencoded::parse(q.as_bytes()).any(|(key, _)| key == "partNumber")
            })
        {
            // Reusing the upload ID, part number and bytes replaces the same
            // staged part. Dropping this future leaves the writer free to abort.
            let mut backoff = lance_core::utils::backoff::Backoff::default()
                .with_unit(100)
                .with_max(15_000);
            for _ in 0..self.part_retries {
                match self.part_attempt(req.clone()).await {
                    Err(error) if error.is_temporary() => {
                        tokio::time::sleep(backoff.next_backoff()).await
                    }
                    result => return result,
                }
            }
            return self.inner.fetch(req).await;
        }
        let completion = req.method() == http::Method::POST;
        if !(req.headers().contains_key(http::header::IF_MATCH)
            || req.headers().contains_key(http::header::IF_NONE_MATCH))
            || !(completion || req.method() == http::Method::PUT)
        {
            return self.inner.fetch(req).await;
        }
        let mut response = self.inner.fetch(req).await.map_err(Error::set_permanent)?;
        let status = response.status();
        // The service adapter loses the S3 error code on conditional multipart
        // 404s. A missing upload is distinct from a deleted destination.
        if status.is_server_error()
            || (completion && status == http::StatusCode::NOT_FOUND)
            || status == http::StatusCode::CONFLICT
        {
            let body = response
                .body_mut()
                .to_buffer()
                .await
                .map_err(Error::set_permanent)?
                .to_bytes();
            let code =
                crate::storage::throttle::error_document_code(&String::from_utf8_lossy(&body));
            let kind = match (status, code.as_deref()) {
                (http::StatusCode::NOT_FOUND, Some("NoSuchKey")) => ErrorKind::ConditionNotMatch,
                (
                    http::StatusCode::CONFLICT,
                    Some("ConditionalRequestConflict" | "OperationAborted"),
                ) => ErrorKind::Conflict,
                _ => ErrorKind::Unexpected,
            };
            return Err(Error::new(
                kind,
                format!(
                    "S3 conditional write returned {status} ({})",
                    code.as_deref().unwrap_or("unknown error")
                ),
            ));
        }
        Ok(response)
    }
}

// OpenDAL flushes queued parts during close. Cancellation can still abort
// until the completion request is handed to the transport.
#[derive(Debug)]
struct CompletionTransport {
    inner: opendal::HttpTransporter,
    publishing: Arc<AtomicBool>,
}

impl opendal::HttpTransport for CompletionTransport {
    async fn fetch(
        &self,
        req: http::Request<opendal::Buffer>,
    ) -> opendal::Result<http::Response<opendal::HttpBody>> {
        if req.method() == http::Method::POST
            && req.uri().query().is_some_and(|query| {
                url::form_urlencoded::parse(query.as_bytes()).any(|(key, _)| key == "uploadId")
            })
        {
            self.publishing.store(true, Ordering::Release);
        }
        self.inner.fetch(req).await
    }
}

#[derive(Clone)]
pub(in crate::storage) struct MultipartUpdate {
    pub(super) etag: String,
    pub(super) part_size: usize,
    pub(super) concurrency: usize,
}

impl MultipartUpdate {
    pub(in crate::storage) fn for_payload(
        etag: Option<&str>,
        size: usize,
    ) -> object_store::Result<Option<Self>> {
        let initial = crate::object_writer::initial_upload_size();
        let Some(etag) = etag.filter(|_| size > initial) else {
            return Ok(None);
        };
        let concurrency = crate::object_writer::max_upload_parallelism();
        if concurrency == 0 {
            return Err(object_store::Error::Generic {
                store: "S3 conditional update",
                source: "LANCE_UPLOAD_CONCURRENCY must be greater than zero".into(),
            });
        }
        Ok(Some(Self {
            etag: etag.to_owned(),
            part_size: initial.max(size.div_ceil(10_000)),
            concurrency,
        }))
    }

    pub(in crate::storage) async fn write_opendal(
        &self,
        operator: &opendal::Operator,
        location: &Path,
        payload: object_store::PutPayload,
    ) -> object_store::Result<object_store::PutResult> {
        use opendal::ErrorKind;

        let path = decode_multipart_path(location)?;
        let map_error = |error: opendal::Error| match error.kind() {
            ErrorKind::ConditionNotMatch => object_store::Error::Precondition {
                path: location.to_string(),
                source: Box::new(error),
            },
            ErrorKind::AlreadyExists => object_store::Error::AlreadyExists {
                path: location.to_string(),
                source: Box::new(error),
            },
            _ => object_store::Error::Generic {
                store: "S3",
                source: Box::new(error),
            },
        };
        // The bridge sends one write. Exact chunks carry If-Match through
        // OpenDAL's multipart writer to the final completion request.
        let publishing = Arc::new(AtomicBool::new(false));
        let context = operator.base_context();
        let transport = CompletionTransport {
            inner: context.http_transport().clone(),
            publishing: publishing.clone(),
        };
        let operator = operator
            .clone()
            .with_context(context.with_http_transport(opendal::HttpTransporter::new(transport)));
        let writer = operator
            .writer_with(&path)
            .if_match(&self.etag)
            .chunk(self.part_size)
            .concurrent(self.concurrency)
            .await
            .map_err(map_error)?;
        let mut pending = PendingUpload::new((writer, publishing), |(mut writer, publishing)| {
            Box::pin(async move {
                if publishing.load(Ordering::Acquire) {
                    return;
                }
                if let Err(error) = writer.abort().await {
                    log::warn!("Failed to abort conditional S3 upload: {error}");
                }
            })
        });
        let writer = &mut pending.resource.as_mut().expect("upload is active").0;
        let result = async {
            writer.write(opendal::Buffer::from_iter(payload)).await?;
            writer.close().await
        }
        .await;
        let meta = pending.staged(result).await.map_err(map_error)?;
        Ok(object_store::PutResult {
            e_tag: meta.etag().map(str::to_owned),
            version: meta.version().map(str::to_owned),
            extensions: Default::default(),
        })
    }
}

fn decode_multipart_path(location: &Path) -> object_store::Result<String> {
    let path = location.as_ref();
    // Match the OpenDAL adapter: decoding a slash within a part would
    // address a different object. A literal percent escape is encoded as %25.
    if path.contains("%2F") || path.contains("%2f") {
        return Err(object_store::Error::NotSupported {
            source: format!("path {location} contains an encoded slash within a path part").into(),
        });
    }
    Ok(opendal::raw::percent_decode_path(path))
}

// A cancelled caller must release staged parts even when no result is returned.
pub(super) struct PendingUpload<T: Send + 'static> {
    resource: Option<T>,
    abort: fn(T) -> BoxFuture<'static, ()>,
    runtime: Option<tokio::runtime::Handle>,
}

impl<T: Send + 'static> PendingUpload<T> {
    pub(super) fn new(resource: T, abort: fn(T) -> BoxFuture<'static, ()>) -> Self {
        Self {
            resource: Some(resource),
            abort,
            runtime: tokio::runtime::Handle::try_current().ok(),
        }
    }

    fn abort_task(&mut self) -> Option<JoinHandle<()>> {
        let resource = self.resource.take()?;
        Some(self.runtime.as_ref()?.spawn((self.abort)(resource)))
    }

    // Disarm before sending completion. A cancelled completion can have landed.
    pub(super) async fn staged<R, E>(mut self, result: Result<R, E>) -> Result<R, E> {
        match result {
            Ok(value) => {
                self.resource = None;
                Ok(value)
            }
            Err(error) => {
                if let Some(abort) = self.abort_task() {
                    let _ = abort.await;
                }
                Err(error)
            }
        }
    }
}

impl<T: Send + 'static> Drop for PendingUpload<T> {
    fn drop(&mut self) {
        self.abort_task();
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::upper_case("data/a%2Fb")]
    #[case::lower_case("data/a%2fb")]
    fn multipart_path_rejects_encoded_slash(#[case] path: &str) {
        let path = Path::parse(path).unwrap();
        let error = decode_multipart_path(&path).unwrap_err();
        assert!(matches!(error, object_store::Error::NotSupported { .. }));
        assert!(error.to_string().contains("encoded slash"));
    }

    #[rstest]
    #[case::nested("data/a/b", "data/a/b")]
    #[case::literal_percent("data/a%252Fb", "data/a%2Fb")]
    #[case::reserved("data/a%23b", "data/a#b")]
    #[case::invalid_utf8("data/a%FF", "data/a%FF")]
    fn multipart_path_decodes_supported_keys(#[case] path: &str, #[case] expected: &str) {
        assert_eq!(
            decode_multipart_path(&Path::parse(path).unwrap()).unwrap(),
            expected
        );
    }

    #[test]
    fn drop_outside_runtime_still_aborts_upload() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (sent, aborted) = tokio::sync::oneshot::channel();
        let pending = runtime.block_on(async {
            PendingUpload::new(sent, |sent| Box::pin(async move { sent.send(()).unwrap() }))
        });
        drop(pending);
        runtime.block_on(aborted).unwrap();
    }

    #[test]
    fn multipart_update_fits_large_objects_within_s3_part_limit() {
        let options = Some("original");
        let initial = crate::object_writer::initial_upload_size();
        assert!(
            MultipartUpdate::for_payload(options, initial)
                .unwrap()
                .is_none()
        );
        for bytes in [6_usize << 30, 5_usize << 40] {
            let update = MultipartUpdate::for_payload(options, bytes)
                .unwrap()
                .unwrap();
            assert!(bytes.div_ceil(update.part_size) <= 10_000);
            assert!((initial..=(5_usize << 30)).contains(&update.part_size));
        }
        assert!(
            MultipartUpdate::for_payload(None, 6_usize << 30)
                .unwrap()
                .is_none()
        );
    }
}
