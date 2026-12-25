// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::storage::{Error as StorageError, Result as StorageResult};
use futures::future::BoxFuture;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use tokio::task::JoinHandle;

/// Retry individual upload parts without replaying publication. The service
/// writer must stay available for abort when a caller cancels a pending part.
pub(in crate::storage) fn publication_operator(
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
        let copy_part = req.headers().contains_key("x-amz-copy-source");
        let response = self.inner.fetch(req).await?;
        if response.status().is_success() && !copy_part {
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
            if req.headers().contains_key("x-amz-copy-source") {
                // MultipartCopier reschedules temporary part errors indefinitely.
                // Enforce our retry budget even for embedded HTTP 200 errors.
                return self.part_attempt(req).await.map_err(Error::set_permanent);
            }
            return self.inner.fetch(req).await;
        }
        let completion = req.method() == http::Method::POST
            && req.uri().query().is_some_and(|q| {
                url::form_urlencoded::parse(q.as_bytes()).any(|(k, _)| k == "uploadId")
            });
        if !completion && req.method() != http::Method::PUT {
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
                    Some(code @ ("ConditionalRequestConflict" | "OperationAborted")),
                ) => {
                    return Err(Error::new(
                        ErrorKind::Conflict,
                        format!("S3 write returned {status} ({code})"),
                    )
                    .set_source(S3Contention));
                }
                _ => ErrorKind::Unexpected,
            };
            return Err(Error::new(
                kind,
                format!(
                    "S3 write returned {status} ({})",
                    code.as_deref().unwrap_or("unknown error")
                ),
            ));
        }
        Ok(response)
    }
}

#[derive(Debug, thiserror::Error)]
#[error("S3 conditional write lost a race")]
pub(in crate::storage) struct S3Contention;

pub(in crate::storage) fn track_completion(
    operator: &opendal::Operator,
    publishing: Arc<AtomicBool>,
) -> opendal::Operator {
    let context = operator.base_context();
    let transport = CompletionTransport {
        inner: context.http_transport().clone(),
        publishing,
    };
    operator
        .clone()
        .with_context(context.with_http_transport(opendal::HttpTransporter::new(transport)))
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
        let upload_id = req.uri().query().is_some_and(|query| {
            url::form_urlencoded::parse(query.as_bytes()).any(|(key, _)| key == "uploadId")
        });
        if (req.method() == http::Method::POST && upload_id)
            || (req.method() == http::Method::PUT && !upload_id)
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
    ) -> StorageResult<Option<Self>> {
        let initial = crate::object_writer::initial_upload_size();
        let Some(etag) = etag.filter(|_| size > initial) else {
            return Ok(None);
        };
        let concurrency = crate::object_writer::max_upload_parallelism();
        if concurrency == 0 {
            return Err(StorageError::InvalidInput {
                source: "LANCE_UPLOAD_CONCURRENCY must be greater than zero".into(),
            });
        }
        Ok(Some(Self {
            etag: etag.to_owned(),
            part_size: initial.max(size.div_ceil(10_000)),
            concurrency,
        }))
    }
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

    use super::*;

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
