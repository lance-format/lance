// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Conditional S3 multipart completion using the published object_store API.

use std::fmt;
use std::sync::Arc;

use futures::{
    StreamExt, TryStreamExt,
    stream::{self, BoxStream},
};
use http::{
    HeaderName, HeaderValue,
    header::{IF_MATCH, IF_NONE_MATCH},
};
use lance_derive::async_trait;
use object_store::ClientOptions;
use object_store::aws::{
    AmazonS3, AmazonS3Builder, AmazonS3ConfigKey, AwsAuthorizer, AwsCredentialProvider,
};
use object_store::client::{
    HttpClient, HttpConnector, HttpError, HttpErrorKind, HttpRequest, HttpRequestBody,
    HttpResponse, HttpService,
};
use object_store::multipart::{MultipartStore, PartId};
use object_store::path::Path;
use object_store::{
    CopyMode, CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore, ObjectStoreExt, PutMode, PutMultipartOptions, PutOptions, PutPayload, PutResult,
    RenameOptions, Result,
};
use percent_encoding::{NON_ALPHANUMERIC, utf8_percent_encode};
use serde::Deserialize;

/// Maximum size of an S3 CopyObject or UploadPartCopy request.
pub(super) const MAX_COPY_PART_SIZE: u64 = 5 * 1024 * 1024 * 1024;

// Match object_store's STRICT_PATH_ENCODE_SET, including literal '%' in keys.
const S3_COMPONENT: percent_encoding::AsciiSet = NON_ALPHANUMERIC
    .remove(b'-')
    .remove(b'.')
    .remove(b'_')
    .remove(b'~');
const S3_PATH: percent_encoding::AsciiSet = S3_COMPONENT.remove(b'/');

#[derive(Debug)]
struct SharedClient(HttpClient);

impl HttpConnector for SharedClient {
    fn connect(&self, _: &ClientOptions) -> Result<HttpClient> {
        Ok(self.0.clone())
    }
}

// object_store exposes UploadPart but keeps UploadPartCopy private. Adapt only
// staged copy parts, sharing the upload client's endpoint, pool, retry policy
// and PartId handling (including checksums) with ordinary multipart uploads.
#[derive(Debug)]
struct CopyPart {
    client: HttpClient,
    credentials: Option<AwsCredentialProvider>,
    region: String,
    sign_payload: bool,
    request_payer: bool,
}

#[derive(Deserialize)]
enum CopyResponse {
    CopyPartResult {
        #[serde(rename = "ETag")]
        etag: String,
        #[serde(rename = "ChecksumSHA256")]
        sha256: Option<String>,
        #[serde(rename = "ChecksumCRC64NVME")]
        crc64nvme: Option<String>,
    },
    Error {
        #[serde(rename = "Code")]
        code: String,
        #[serde(rename = "Message", default)]
        message: String,
    },
}

fn copy_error(error: impl std::error::Error + Send + Sync + 'static) -> HttpError {
    HttpError::new(HttpErrorKind::Decode, error)
}

#[async_trait]
impl HttpService for CopyPart {
    async fn call(&self, mut request: HttpRequest) -> std::result::Result<HttpResponse, HttpError> {
        // UploadPart calculated these over an empty payload. S3 calculates the
        // checksums over the actual copied bytes and returns them in the XML.
        let headers = request.headers_mut();
        headers.remove("x-amz-checksum-sha256");
        headers.remove("x-amz-checksum-crc64nvme");
        for suffix in ["algorithm", "key", "key-md5"] {
            if let Some(value) = headers
                .get(format!("x-amz-server-side-encryption-customer-{suffix}"))
                .cloned()
            {
                let name = HeaderName::try_from(format!(
                    "x-amz-copy-source-server-side-encryption-customer-{suffix}"
                ))
                .map_err(copy_error)?;
                headers.insert(name, value);
            }
        }
        // UploadPart supplies a streaming PutPayload, even for zero bytes.
        // UploadPartCopy has no body and must not advertise SigV4 chunk signing.
        *request.body_mut() = HttpRequestBody::empty();
        // UploadPartCopy uses IAM credentials even for S3 Express.
        if let Some(credentials) = &self.credentials {
            let credential = credentials.get_credential().await.map_err(copy_error)?;
            AwsAuthorizer::new(&credential, "s3", &self.region)
                .with_request_payer(self.request_payer)
                .with_sign_payload(self.sign_payload)
                .try_authorize(&mut request, None)
                .map_err(copy_error)?;
        }
        let response = self.client.execute(request).await?;
        if !response.status().is_success() {
            return Ok(response);
        }
        let (mut parts, body) = response.into_parts();
        let body = body.bytes().await?;
        let result: CopyResponse = quick_xml::de::from_reader(body.as_ref()).map_err(copy_error)?;
        let (etag, sha256, crc64nvme) = match result {
            CopyResponse::CopyPartResult {
                etag,
                sha256,
                crc64nvme,
            } if !etag.is_empty() => (etag, sha256, crc64nvme),
            CopyResponse::CopyPartResult { .. } => {
                return Err(copy_error(std::io::Error::other(
                    "UploadPartCopy returned an empty ETag",
                )));
            }
            CopyResponse::Error { code, message } => {
                return Err(copy_error(std::io::Error::other(format!(
                    "UploadPartCopy returned {code}: {message}"
                ))));
            }
        };
        for (name, value) in [
            ("etag", Some(etag)),
            ("x-amz-checksum-sha256", sha256),
            ("x-amz-checksum-crc64nvme", crc64nvme),
        ] {
            if let Some(value) = value {
                parts
                    .headers
                    .insert(name, HeaderValue::from_str(&value).map_err(copy_error)?);
            }
        }
        Ok(HttpResponse::from_parts(parts, body.into()))
    }
}

pub(super) struct ConditionalS3Store {
    inner: Arc<AmazonS3>,
    builder: AmazonS3Builder,
    client_options: ClientOptions,
    multipart_copy: bool,
    bucket: String,
    copy_part: HttpClient,
    copy_completion: tokio::sync::OnceCell<AmazonS3>,
    publication: tokio::sync::OnceCell<AmazonS3>,
}

/// Use the ordinary client's retries for staging, but never replay completion.
/// Each slot belongs to one part even if the upload futures finish out of order.
#[derive(Debug)]
struct S3Upload {
    staging: Arc<AmazonS3>,
    publication: AmazonS3,
    path: Path,
    id: String,
    parts: Vec<tokio::sync::oneshot::Receiver<PartId>>,
}

#[async_trait]
impl MultipartUpload for S3Upload {
    fn put_part(&mut self, data: PutPayload) -> object_store::UploadPart {
        let (sender, receiver) = tokio::sync::oneshot::channel();
        let index = self.parts.len();
        self.parts.push(receiver);
        let store = self.staging.clone();
        let path = self.path.clone();
        let id = self.id.clone();
        Box::pin(async move {
            let part = store.put_part(&path, &id, index, data).await?;
            let _ = sender.send(part);
            Ok(())
        })
    }

    async fn complete(&mut self) -> Result<PutResult> {
        let parts = self
            .parts
            .iter_mut()
            .map(|part| {
                part.try_recv()
                    .map_err(|error| object_store::Error::Generic {
                        store: "S3 multipart upload",
                        source: Box::new(error),
                    })
            })
            .collect::<Result<_>>()?;
        self.publication
            .complete_multipart(&self.path, &self.id, parts)
            .await
    }

    async fn abort(&mut self) -> Result<()> {
        self.staging.abort_multipart(&self.path, &self.id).await
    }
}

impl fmt::Debug for ConditionalS3Store {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // The builder can contain static credentials.
        f.debug_struct("ConditionalS3Store")
            .field("inner", &self.inner)
            .finish_non_exhaustive()
    }
}

impl fmt::Display for ConditionalS3Store {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.inner.fmt(f)
    }
}

impl ConditionalS3Store {
    pub(super) fn new(
        builder: AmazonS3Builder,
        client_options: ClientOptions,
        bucket: &str,
        connector: impl HttpConnector,
    ) -> Result<Self> {
        let client = connector.connect(&client_options)?;
        let inner = Arc::new(
            builder
                .clone()
                .with_http_connector(SharedClient(client.clone()))
                .build()?,
        );
        let enabled = |key| {
            builder
                .get_config_value(&key)
                .as_deref()
                .is_some_and(super::str_is_truthy)
        };
        let copy_part = HttpClient::new(CopyPart {
            client,
            credentials: (!enabled(AmazonS3ConfigKey::SkipSignature))
                .then(|| inner.credentials().clone()),
            region: builder
                .get_config_value(&AmazonS3ConfigKey::Region)
                .unwrap_or_else(|| "us-east-1".into()),
            sign_payload: !enabled(AmazonS3ConfigKey::UnsignedPayload),
            request_payer: enabled(AmazonS3ConfigKey::RequestPayer)
                || builder
                    .get_config_value(&AmazonS3ConfigKey::RequestPayer)
                    .is_some_and(|v| v.eq_ignore_ascii_case("requester")),
        });
        let multipart_copy = builder
            .get_config_value(&AmazonS3ConfigKey::CopyIfNotExists)
            .is_some_and(|mode| mode.trim() == "multipart");
        Ok(Self {
            inner,
            builder: builder.with_http_connector(connector),
            client_options,
            multipart_copy,
            bucket: bucket.into(),
            copy_part,
            copy_completion: Default::default(),
            publication: Default::default(),
        })
    }

    // A replay after a lost acknowledgement would look like a conflict.
    async fn publication_client(&self) -> Result<&AmazonS3> {
        self.publication
            .get_or_try_init(|| async {
                self.builder
                    .clone()
                    .with_retry(object_store::RetryConfig {
                        max_retries: 0,
                        ..Default::default()
                    })
                    .build()
            })
            .await
    }

    async fn copy_completion_client(&self) -> Result<&AmazonS3> {
        self.copy_completion
            .get_or_try_init(|| async {
                self.completion_builder(IF_NONE_MATCH, HeaderValue::from_static("*"))
                    .build()
            })
            .await
    }

    // Only completion uses this client. Upload creation, individual parts and
    // ordinary overwrites must never inherit the destination precondition.
    fn completion_builder(&self, name: HeaderName, value: HeaderValue) -> AmazonS3Builder {
        let mut headers = self
            .client_options
            .get_default_headers()
            .cloned()
            .unwrap_or_default();
        headers.insert(name, value);
        self.builder
            .clone()
            .with_client_options(self.client_options.clone().with_default_headers(headers))
            .with_retry(object_store::RetryConfig {
                max_retries: 0,
                ..Default::default()
            })
    }

    async fn copy_multipart(
        &self,
        completion: &AmazonS3,
        source: &ObjectMeta,
        to: &Path,
    ) -> Result<()> {
        let size = source.size;
        let part_count = size.div_ceil(MAX_COPY_PART_SIZE);
        if part_count > 10_000 {
            return Err(object_store::Error::NotSupported {
                source: format!("S3 copy of {size} bytes requires {part_count} parts, exceeding the 10,000-part limit").into(),
            });
        }
        let key = utf8_percent_encode(source.location.as_ref(), &S3_PATH);
        let mut from = format!("{}/{key}", self.bucket);
        if let Some(version) = &source.version {
            from.push_str(&format!(
                "?versionId={}",
                utf8_percent_encode(version, &S3_COMPONENT)
            ));
        }
        let mut headers = self
            .client_options
            .get_default_headers()
            .cloned()
            .unwrap_or_default();
        let header = |value: &str| {
            HeaderValue::from_str(value).map_err(|source| object_store::Error::Generic {
                store: "S3 conditional copy source",
                source: Box::new(source),
            })
        };
        headers.insert("x-amz-copy-source", header(&from)?);
        if let Some(etag) = &source.e_tag {
            headers.insert("x-amz-copy-source-if-match", header(etag)?);
        }
        let upload_id = self.inner.create_multipart(to).await?;
        let pending = super::multipart_update::PendingUpload::new(
            (self.inner.clone(), to.clone(), upload_id.clone()),
            |(store, path, id)| {
                Box::pin(async move {
                    if let Err(error) = store.abort_multipart(&path, &id).await {
                        log::warn!("Failed to abort conditional copy to {path}: {error}");
                    }
                })
            },
        );
        let result = async {
            let mut parts = Vec::with_capacity(part_count as usize);
            for index in 0..part_count {
                if part_count > 1 {
                    let start = index * MAX_COPY_PART_SIZE;
                    let end = (start + MAX_COPY_PART_SIZE).min(size) - 1;
                    headers.insert(
                        "x-amz-copy-source-range",
                        header(&format!("bytes={start}-{end}"))?,
                    );
                }
                let staging = self
                    .builder
                    .clone()
                    .with_http_connector(SharedClient(self.copy_part.clone()))
                    // CopyPart signs after applying the copy-specific headers.
                    .with_skip_signature(true)
                    .with_client_options(
                        self.client_options
                            .clone()
                            .with_default_headers(headers.clone()),
                    )
                    .build()?;
                let part = staging
                    .put_part(to, &upload_id, index as usize, PutPayload::default())
                    .await
                    .map_err(|error| match error {
                        // A changed source is not a destination-create conflict.
                        object_store::Error::Precondition { .. } => object_store::Error::Generic {
                            store: "S3 conditional copy source",
                            source: Box::new(error),
                        },
                        other => other,
                    })?;
                parts.push(part);
            }
            Ok::<_, object_store::Error>(parts)
        }
        .await;
        let (_, parts) = pending.staged(result).await?;
        completion
            .complete_multipart(to, &upload_id, parts)
            .await
            .map(|_| ())
    }

    async fn update_large(
        &self,
        path: &Path,
        payload: PutPayload,
        options: &PutOptions,
        update: &super::MultipartUpdate,
    ) -> Result<PutResult> {
        let header =
            HeaderValue::from_str(&update.etag).map_err(|source| object_store::Error::Generic {
                store: "S3 conditional update",
                source: Box::new(source),
            })?;
        // A lost success response makes the outcome unknown. Replaying completion
        // may return NoSuchUpload or a mismatch against our own published ETag.
        // The SDK accepts the signed header on a separate client. Large tag
        // updates pay for another pool and, on S3 Express, a session.
        let completion = self.completion_builder(IF_MATCH, header).build()?;
        let upload_id = self
            .inner
            .create_multipart_opts(
                path,
                PutMultipartOptions {
                    tags: options.tags.clone(),
                    attributes: options.attributes.clone(),
                    ..Default::default()
                },
            )
            .await?;
        let pending = super::multipart_update::PendingUpload::new(
            (self.inner.clone(), path.clone(), upload_id.clone()),
            |(store, path, id)| {
                Box::pin(async move {
                    if let Err(error) = store.abort_multipart(&path, &id).await {
                        log::warn!("Failed to abort conditional update to {path}: {error}");
                    }
                })
            },
        );
        let chunks =
            opendal::Buffer::chunks(&opendal::Buffer::from_iter(payload), update.part_size);
        let parts = stream::iter(chunks.enumerate())
            .map(|(index, chunk)| {
                self.inner
                    .put_part(path, &upload_id, index, PutPayload::from_iter(chunk))
            })
            .buffered(update.concurrency)
            .try_collect()
            .await;
        let (_, parts) = pending.staged(parts).await?;
        completion.complete_multipart(path, &upload_id, parts).await
    }
}

#[async_trait]
impl object_store::list::PaginatedListStore for ConditionalS3Store {
    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: object_store::list::PaginatedListOptions,
    ) -> Result<object_store::list::PaginatedListResult> {
        self.inner.list_paginated(prefix, options).await
    }
}

#[lance_derive::async_trait]
impl ObjectStore for ConditionalS3Store {
    async fn put_opts(
        &self,
        path: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> Result<PutResult> {
        if matches!(options.mode, object_store::PutMode::Create) {
            return self
                .publication_client()
                .await?
                .put_opts(path, payload, options)
                .await;
        }
        if let object_store::PutMode::Update(version) = &options.mode {
            let Some(update) = super::MultipartUpdate::for_payload(
                version.e_tag.as_deref(),
                payload.content_length(),
            )
            .map_err(|error| object_store::Error::Generic {
                store: "S3 conditional update",
                source: Box::new(error),
            })?
            else {
                // Share one client across small conditional updates. Generic puts
                // keep the ordinary client's configured retry and encryption policy.
                let client = self.publication_client().await?;
                return client.put_opts(path, payload, options).await;
            };
            return self
                .update_large(path, payload, &options, &update)
                .await
                .map_err(|error| match error {
                    // The missing resource could be an upload ID, not the tag.
                    object_store::Error::NotFound { ref source, .. } => {
                        // The SDK's typed service response error is private.
                        let response = source.source().map(ToString::to_string);
                        let code = response
                            .as_deref()
                            .and_then(|s| {
                                s.strip_prefix(
                                    "Server returned non-2xx status code: 404 Not Found: ",
                                )
                            })
                            .and_then(crate::storage::throttle::error_document_code);
                        if code.as_deref() == Some("NoSuchKey") {
                            object_store::Error::Precondition {
                                path: path.to_string(),
                                source: Box::new(error),
                            }
                        } else {
                            object_store::Error::Generic {
                                store: "S3 multipart update",
                                source: Box::new(error),
                            }
                        }
                    }
                    error => error,
                });
        }
        self.inner.put_opts(path, payload, options).await
    }

    async fn put_multipart_opts(
        &self,
        path: &Path,
        options: PutMultipartOptions,
    ) -> Result<Box<dyn MultipartUpload>> {
        let publication = self.publication_client().await?.clone();
        let id = self.inner.create_multipart_opts(path, options).await?;
        Ok(Box::new(S3Upload {
            staging: self.inner.clone(),
            publication,
            path: path.clone(),
            id,
            parts: Vec::new(),
        }))
    }

    async fn get_opts(&self, path: &Path, options: GetOptions) -> Result<GetResult> {
        self.inner.get_opts(path, options).await
    }

    fn delete_stream(
        &self,
        paths: BoxStream<'static, Result<Path>>,
    ) -> BoxStream<'static, Result<Path>> {
        self.inner.delete_stream(paths)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, Result<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> Result<()> {
        if options.mode == CopyMode::Create && self.multipart_copy {
            let source = self.inner.head(from).await?;
            let size = source.size;
            if size == 0 {
                self.publication_client()
                    .await?
                    .put_opts(
                        to,
                        PutPayload::default(),
                        PutOptions {
                            mode: PutMode::Create,
                            ..Default::default()
                        },
                    )
                    .await?;
                return Ok(());
            }
            // The SDK's multipart copy aborts even after an ambiguous completion.
            // Own staging and disarm the abort guard before sending completion.
            let completion = self.copy_completion_client().await?;
            return self.copy_multipart(completion, &source, to).await;
        }
        if options.mode == CopyMode::Create {
            self.publication_client()
                .await?
                .copy_opts(from, to, options)
                .await
        } else {
            self.inner.copy_opts(from, to, options).await
        }
    }

    async fn rename_opts(&self, from: &Path, to: &Path, options: RenameOptions) -> Result<()> {
        self.inner.rename_opts(from, to, options).await
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use object_store::{RetryConfig, aws::S3CopyIfNotExists};
    use rstest::rstest;
    use wiremock::matchers::{header, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;
    use crate::storage::{
        Error as StorageError, Path as StoragePath, WriteCondition,
        WritePayload as StoragePutPayload,
    };
    use crate::storage::{Storage, StorageOptionsAccessor, StorageParams, StorageRegistry};

    async fn provider_store(
        server: &MockServer,
        mode: Option<&str>,
        opendal: bool,
    ) -> Arc<Storage> {
        let mut options = HashMap::from([
            ("endpoint".into(), server.uri()),
            ("region".into(), "us-east-1".into()),
            ("access_key_id".into(), "test".into()),
            ("secret_access_key".into(), "test".into()),
            ("allow_http".into(), "true".into()),
            ("use_opendal".into(), opendal.to_string()),
            ("client_max_retries".into(), "2".into()),
            ("lance_aimd_max_retries".into(), "2".into()),
        ]);
        if let Some(mode) = mode {
            options.insert("aws_copy_if_not_exists".into(), mode.into());
        }
        StorageRegistry::default()
            .new_store(
                "s3://bucket".parse().unwrap(),
                &StorageParams {
                    storage_options_accessor: Some(Arc::new(
                        StorageOptionsAccessor::with_static_options(options),
                    )),
                    ..Default::default()
                },
            )
            .await
            .unwrap()
    }

    #[rstest]
    #[case::aborted(409, "OperationAborted")]
    #[case::conflict(409, "ConditionalRequestConflict")]
    #[case::ambiguous(503, "SlowDown")]
    #[tokio::test]
    async fn conditional_create_classifies_one_attempt(
        #[values(false, true)] opendal: bool,
        #[case] status: u16,
        #[case] code: &str,
    ) {
        let server = MockServer::start().await;
        Mock::given(method("PUT"))
            .and(header("if-none-match", "*"))
            .respond_with(ResponseTemplate::new(status).set_body_string(format!(
                "<Error><Code>{code}</Code><Message>write failed</Message></Error>"
            )))
            .expect(1)
            .mount(&server)
            .await;
        let store = provider_store(&server, None, opendal).await;
        let path = StoragePath::from("wal");
        let error = store
            .put_if_absent(&path, "entry".into())
            .await
            .unwrap_err();
        match status {
            409 => assert!(
                matches!(&error,StorageError::RetryableContention{path,..} if path=="wal"),
                "{error}"
            ),
            _ => assert!(
                matches!(&error,StorageError::OutcomeUnknown{path,..} if path=="wal"),
                "{error}"
            ),
        }
    }

    async fn source_metadata(server: &MockServer, size: u64) {
        Mock::given(method("HEAD"))
            .and(path("/bucket/source"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-length", size.to_string())
                    .insert_header("last-modified", "Tue, 27 Oct 2026 00:00:00 GMT")
                    .insert_header("etag", "\"source\""),
            )
            .mount(server)
            .await;
    }

    async fn initiate(server: &MockServer) {
        Mock::given(method("POST"))
            .and(path("/bucket/destination"))
            .and(query_param("uploads", ""))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                "<InitiateMultipartUploadResult><UploadId>upload-1</UploadId></InitiateMultipartUploadResult>"))
            .expect(1)
            .mount(server).await;
    }

    fn completed() -> ResponseTemplate {
        ResponseTemplate::new(200).set_body_string(
            "<CompleteMultipartUploadResult><ETag>\"destination\"</ETag></CompleteMultipartUploadResult>")
    }

    fn multipart_fixture_options() -> WriteCondition {
        WriteCondition::IfMatch("\"original\"".into())
    }

    #[rstest]
    #[case::applied(200, "", false)]
    #[case::stale(412, "PreconditionFailed", true)]
    #[case::concurrent(409, "ConditionalRequestConflict", true)]
    #[case::locked(409, "BucketAlreadyOwnedByYou", false)]
    #[case::denied(403, "AccessDenied", false)]
    #[case::expired_upload(404, "NoSuchUpload", false)]
    #[case::deleted_destination(404, "NoSuchKey", true)]
    #[case::ambiguous_completion(503, "SlowDown", false)]
    #[tokio::test]
    async fn multipart_update_checks_etag_at_completion(
        #[case] status: u16,
        #[case] code: &str,
        #[case] conflict: bool,
        #[values(false, true)] opendal: bool,
    ) {
        let server = MockServer::start().await;
        initiate(&server).await;
        let retry_first_part = std::sync::atomic::AtomicBool::new(status == 200);
        Mock::given(method("PUT"))
            .and(query_param("uploadId", "upload-1"))
            .respond_with(move |request: &wiremock::Request| {
                if request
                    .url
                    .query_pairs()
                    .any(|(k, v)| k == "partNumber" && v == "1")
                    && retry_first_part.swap(false, std::sync::atomic::Ordering::Relaxed)
                {
                    ResponseTemplate::new(503)
                        .set_body_string("<Error><Code>SlowDown</Code></Error>")
                } else {
                    ResponseTemplate::new(200).insert_header("etag", "\"part\"")
                }
            })
            .expect(if status == 200 { 3 } else { 2 })
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(query_param("uploadId", "upload-1"))
            .and(header("if-match", "\"original\""))
            .respond_with(if status == 200 {
                completed()
            } else {
                ResponseTemplate::new(status).set_body_string(format!(
                    "<Error><Code>{code}</Code><Message>write rejected</Message></Error>"
                ))
            })
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("DELETE"))
            .and(query_param("uploadId", "upload-1"))
            .respond_with(ResponseTemplate::new(204))
            .expect(0)
            .mount(&server)
            .await;
        // A custom copy policy must not disable conditional update completion.
        let store = provider_store(
            &server,
            Some("header:cf-copy-destination-if-none-match:*"),
            opendal,
        )
        .await;
        let first = bytes::Bytes::from(vec![b'a'; 5 * 1024 * 1024]);
        let payload =
            StoragePutPayload::from_iter([first.clone(), bytes::Bytes::from_static(b"b")]);
        let result = store
            .put_payload_opts(
                &StoragePath::from("destination"),
                payload,
                multipart_fixture_options(),
            )
            .await;
        if status == 200 {
            assert_eq!(result.unwrap().size, first.len() + 1);
        } else {
            let error = result.unwrap_err();
            assert_eq!(
                matches!(error, StorageError::Precondition { .. })
                    || matches!(error, StorageError::RetryableContention { .. }),
                conflict,
                "{error}"
            );
            if status == 503 {
                assert!(
                    matches!(error, StorageError::OutcomeUnknown { .. }),
                    "{error}"
                );
            }
            if code == "ConditionalRequestConflict" {
                assert!(
                    matches!(error, StorageError::RetryableContention { .. }),
                    "{error}"
                );
            }
            assert!(!matches!(error, StorageError::NotFound { .. }), "{error}");
        }
        let requests = server.received_requests().await.unwrap();
        for request in requests {
            let part = request
                .url
                .query_pairs()
                .find(|(name, _)| name == "partNumber");
            if let Some((_, number)) = part {
                assert_eq!(
                    request.body.as_slice(),
                    if number == "1" { first.as_ref() } else { b"b" }
                );
            }
            let completion = request.method == http::Method::POST
                && request.url.query_pairs().any(|(key, _)| key == "uploadId");
            assert_eq!(request.headers.contains_key(IF_MATCH), completion);
            if completion && !opendal {
                let signature = request.headers[http::header::AUTHORIZATION]
                    .to_str()
                    .unwrap();
                assert!(signature.contains("if-match"), "{signature}");
            }
        }
    }

    #[rstest]
    #[case::timeout(400, "RequestTimeout", true)]
    #[case::in_progress(409, "OperationAborted", true)]
    #[case::invalid(400, "InvalidRequest", false)]
    #[case::locked(409, "ObjectLockedByBucketPolicy", false)]
    #[tokio::test]
    async fn opendal_retries_only_temporary_multipart_update_parts(
        #[case] status: u16,
        #[case] code: &'static str,
        #[case] retry: bool,
    ) {
        let server = MockServer::start().await;
        initiate(&server).await;
        let attempts = std::sync::atomic::AtomicUsize::new(0);
        Mock::given(method("PUT"))
            .and(query_param("partNumber", "1"))
            .respond_with(move |_: &wiremock::Request| {
                if attempts.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
                    ResponseTemplate::new(status)
                        .set_body_string(format!("<Error><Code>{code}</Code></Error>"))
                } else {
                    ResponseTemplate::new(200).insert_header("etag", "\"part\"")
                }
            })
            .expect(if retry { 2 } else { 1 })
            .mount(&server)
            .await;
        Mock::given(method("PUT"))
            .and(query_param("partNumber", "2"))
            .respond_with(ResponseTemplate::new(200).insert_header("etag", "\"tail\""))
            .expect(if retry { 1..=1 } else { 0..=1 })
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(query_param("uploadId", "upload-1"))
            .and(header("if-match", "\"original\""))
            .respond_with(completed())
            .expect(u64::from(retry))
            .mount(&server)
            .await;
        Mock::given(method("DELETE"))
            .and(query_param("uploadId", "upload-1"))
            .respond_with(ResponseTemplate::new(204))
            .expect(u64::from(!retry))
            .mount(&server)
            .await;
        let store = provider_store(&server, None, true).await;
        let result = store
            .put_payload_opts(
                &StoragePath::from("destination"),
                vec![0; 5 * 1024 * 1024 + 1].into(),
                multipart_fixture_options(),
            )
            .await;
        if retry {
            result.unwrap();
        } else {
            let error = result.unwrap_err();
            assert!(error.to_string().contains(code), "{error}");
            assert!(!matches!(error, StorageError::Precondition { .. }));
        }
    }

    #[rstest]
    #[tokio::test]
    async fn cancelled_multipart_update_aborts(#[values(false, true)] opendal: bool) {
        use std::time::Duration;
        // An already dispatched part may arrive after cancellation. Give it an
        // exclusive server so it cannot reach another test's pooled endpoint.
        let server = MockServer::builder().start().await;
        initiate(&server).await;
        let part = Mock::given(method("PUT"))
            .and(query_param("uploadId", "upload-1"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(Duration::from_secs(30))
                    .insert_header("etag", "\"part\""),
            )
            .expect(1..=2)
            .mount_as_scoped(&server)
            .await;
        let abort = Mock::given(method("DELETE"))
            .and(query_param("uploadId", "upload-1"))
            .respond_with(ResponseTemplate::new(204))
            .expect(1)
            .mount_as_scoped(&server)
            .await;
        let store = provider_store(&server, None, opendal).await;
        let write = tokio::spawn(async move {
            store
                .put_payload_opts(
                    &StoragePath::from("destination"),
                    vec![0; 5 * 1024 * 1024 + 1].into(),
                    multipart_fixture_options(),
                )
                .await
        });
        tokio::time::timeout(Duration::from_secs(4), part.wait_until_satisfied())
            .await
            .unwrap();
        write.abort();
        assert!(write.await.unwrap_err().is_cancelled());
        tokio::time::timeout(Duration::from_secs(4), abort.wait_until_satisfied())
            .await
            .unwrap();
    }

    #[rstest]
    #[tokio::test]
    async fn conditional_put_at_threshold_remains_single_request(
        #[values(false, true)] opendal: bool,
    ) {
        let server = MockServer::start().await;
        Mock::given(method("PUT"))
            .and(path("/bucket/destination"))
            .and(header("if-match", "\"original\""))
            .respond_with(ResponseTemplate::new(200).insert_header("etag", "\"next\""))
            .expect(2)
            .mount(&server)
            .await;
        let store = provider_store(&server, None, opendal).await;
        let path = StoragePath::from("destination");
        let mode = multipart_fixture_options();
        let payload = StoragePutPayload::from(vec![0; crate::object_writer::initial_upload_size()]);
        store
            .put_payload_opts(&path, payload.clone(), mode.clone())
            .await
            .unwrap();
        store.inner.write(&path, payload, mode).await.unwrap();
        assert!(
            server
                .received_requests()
                .await
                .unwrap()
                .iter()
                .all(|r| r.url.query().is_none())
        );
    }

    fn copied_part(etag: &str) -> ResponseTemplate {
        ResponseTemplate::new(200).set_body_string(format!(
            "<CopyPartResult xmlns=\"http://s3.amazonaws.com/doc/2006-03-01/\"><ETag>&quot;{etag}&quot;</ETag><ChecksumSHA256>checksum-{etag}</ChecksumSHA256></CopyPartResult>"
        ))
    }

    #[rstest]
    #[case::default(None, "ok", 3)]
    #[case::multipart(Some("multipart"), "ok", 5 * 1024 * 1024 * 1024)]
    #[case::unavailable(None, "503", 3)]
    #[case::lost_response(None, "reset", 3)]
    #[case::embedded(None, "embedded", 3)]
    #[tokio::test]
    async fn default_s3_conditional_promotion(
        #[case] mode: Option<&str>,
        #[case] outcome: &str,
        #[case] size: u64,
    ) {
        let server = MockServer::start().await;
        source_metadata(&server, size).await;
        initiate(&server).await;
        Mock::given(method("PUT"))
            .and(path("/bucket/destination"))
            .and(query_param("partNumber", "1"))
            .and(query_param("uploadId", "upload-1"))
            .and(header("x-amz-copy-source", "bucket/source"))
            .and(header("x-amz-copy-source-if-match", "\"source\""))
            .respond_with(copied_part("copied"))
            .expect(1)
            .mount(&server)
            .await;
        let complete = Mock::given(method("POST"))
            .and(query_param("uploadId", "upload-1"))
            .and(header("if-none-match", "*"));
        match outcome {
            "ok" => complete.respond_with(completed()),
            "503" => complete.respond_with(ResponseTemplate::new(503)),
            "reset" => complete.respond_with_err(|_: &wiremock::Request| {
                std::io::Error::from(std::io::ErrorKind::ConnectionReset)
            }),
            "embedded" => complete.respond_with(ResponseTemplate::new(200).set_body_string(
                "<Error><Code>InternalError</Code><Message>failed</Message></Error>",
            )),
            _ => unreachable!(),
        }
        .expect(1)
        .mount(&server)
        .await;
        Mock::given(method("DELETE"))
            .respond_with(ResponseTemplate::new(204))
            .expect(0)
            .mount(&server)
            .await;
        let store = provider_store(&server, mode, false).await;
        let result = store
            .copy_if_not_exists_or_same_size(
                &StoragePath::from("source"),
                &StoragePath::from("destination"),
            )
            .await;
        let requests = server.received_requests().await.unwrap();
        assert!(!requests.iter().any(|r| r.method == http::Method::GET));
        let part = requests
            .iter()
            .find(|r| r.method == http::Method::PUT)
            .unwrap();
        assert!(part.body.is_empty());
        assert_eq!(
            part.headers["x-amz-content-sha256"],
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "UploadPartCopy must sign an empty body without streaming chunks"
        );
        assert!(!part.headers.contains_key("x-amz-copy-source-range"));
        let signature = part.headers[http::header::AUTHORIZATION].to_str().unwrap();
        assert!(
            signature.contains("x-amz-copy-source;x-amz-copy-source-if-match"),
            "{signature}"
        );
        let completions = requests
            .iter()
            .filter(|r| {
                r.method == http::Method::POST && r.url.query_pairs().any(|(k, _)| k == "uploadId")
            })
            .collect::<Vec<_>>();
        assert_eq!(completions.len(), 1);
        let body = String::from_utf8_lossy(&completions[0].body);
        assert!(body.contains(r#"<ETag>"copied"</ETag>"#), "{body}");
        if outcome == "ok" {
            assert_eq!(result.unwrap().size as u64, size);
        } else {
            assert!(
                matches!(result, Err(StorageError::OutcomeUnknown { .. })),
                "{result:?}"
            );
        }
    }

    #[tokio::test]
    async fn explicit_conditional_copy_header_is_preserved() {
        let server = MockServer::start().await;
        source_metadata(&server, 3).await;
        Mock::given(method("PUT"))
            .and(path("/bucket/destination"))
            .and(header("cf-copy-destination-if-none-match", "*"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                "<CopyObjectResult><ETag>\"destination\"</ETag></CopyObjectResult>",
            ))
            .expect(1)
            .mount(&server)
            .await;
        provider_store(
            &server,
            Some("header:cf-copy-destination-if-none-match:*"),
            false,
        )
        .await
        .copy_if_not_exists_or_same_size(
            &StoragePath::from("source"),
            &StoragePath::from("destination"),
        )
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn empty_s3_conditional_promotion() {
        let server = MockServer::start().await;
        source_metadata(&server, 0).await;
        Mock::given(method("PUT"))
            .and(path("/bucket/destination"))
            .and(header("if-none-match", "*"))
            .respond_with(ResponseTemplate::new(200).insert_header("etag", "\"empty\""))
            .expect(1)
            .mount(&server)
            .await;
        let result = provider_store(&server, None, false)
            .await
            .copy_if_not_exists_or_same_size(
                &StoragePath::from("source"),
                &StoragePath::from("destination"),
            )
            .await
            .unwrap();
        assert_eq!(result.size, 0);
    }

    #[rstest]
    #[case::denied(403, "AccessDenied")]
    #[case::changed(412, "PreconditionFailed")]
    #[case::embedded(200, "InternalError")]
    #[tokio::test]
    async fn failed_copy_part_aborts_before_completion(#[case] status: u16, #[case] code: &str) {
        let server = MockServer::start().await;
        source_metadata(&server, 3).await;
        initiate(&server).await;
        Mock::given(method("PUT"))
            .and(header("x-amz-copy-source", "bucket/source"))
            .and(query_param("partNumber", "1"))
            .respond_with(ResponseTemplate::new(status).set_body_string(format!(
                "<Error><Code>{code}</Code><Message>copy failed</Message></Error>"
            )))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("DELETE"))
            .and(query_param("uploadId", "upload-1"))
            .respond_with(ResponseTemplate::new(204))
            .expect(1)
            .mount(&server)
            .await;
        let error = provider_store(&server, None, false)
            .await
            .copy_if_not_exists_or_same_size(
                &StoragePath::from("source"),
                &StoragePath::from("destination"),
            )
            .await
            .unwrap_err();
        if status == 403 {
            assert!(
                matches!(error, StorageError::PermissionDenied { .. }),
                "{error}"
            );
        }
        assert!(error.to_string().contains(code), "{error}");
        assert_no_publication(&server).await;
    }

    async fn assert_no_publication(server: &MockServer) {
        let requests = server.received_requests().await.unwrap();
        assert!(!requests.iter().any(|r| r.method == http::Method::GET
            || (r.method == http::Method::POST
                && r.url.query_pairs().any(|(k, _)| k == "uploadId"))));
    }

    #[tokio::test]
    async fn cancelled_copy_part_aborts_before_completion() {
        use std::time::Duration;
        let server = MockServer::builder().start().await;
        source_metadata(&server, 3).await;
        initiate(&server).await;
        let part = Mock::given(method("PUT"))
            .and(header("x-amz-copy-source", "bucket/source"))
            .and(query_param("partNumber", "1"))
            .respond_with(copied_part("part").set_delay(Duration::from_secs(30)))
            .expect(1)
            .mount_as_scoped(&server)
            .await;
        let abort = Mock::given(method("DELETE"))
            .and(query_param("uploadId", "upload-1"))
            .respond_with(ResponseTemplate::new(204))
            .expect(1)
            .mount_as_scoped(&server)
            .await;
        let store = provider_store(&server, None, false).await;
        let copy = tokio::spawn(async move {
            store
                .copy_if_not_exists_or_same_size(
                    &StoragePath::from("source"),
                    &StoragePath::from("destination"),
                )
                .await
        });
        tokio::time::timeout(Duration::from_secs(4), part.wait_until_satisfied())
            .await
            .unwrap();
        copy.abort();
        assert!(copy.await.unwrap_err().is_cancelled());
        tokio::time::timeout(Duration::from_secs(4), abort.wait_until_satisfied())
            .await
            .unwrap();
        assert_no_publication(&server).await;
    }

    #[tokio::test]
    async fn ordinary_upload_retries_parts_but_never_replays_completion() {
        let server = MockServer::start().await;
        initiate(&server).await;
        Mock::given(method("PUT"))
            .and(query_param("partNumber", "1"))
            .respond_with(ResponseTemplate::new(503))
            .up_to_n_times(1)
            .with_priority(1)
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("PUT"))
            .and(query_param("partNumber", "1"))
            .respond_with(ResponseTemplate::new(200).insert_header("etag", "\"part\""))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(query_param("uploadId", "upload-1"))
            .respond_with(ResponseTemplate::new(503))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("DELETE"))
            .respond_with(ResponseTemplate::new(204))
            .expect(0)
            .mount(&server)
            .await;
        let store = provider_store(&server, None, false).await;
        let mut writer = store
            .backend()
            .writer(&StoragePath::from("destination"), WriteCondition::Overwrite)
            .await
            .unwrap();
        writer
            .write(bytes::Bytes::from_static(b"payload"))
            .await
            .unwrap();
        let error = writer.finish().await.unwrap_err();
        assert!(
            matches!(error, StorageError::OutcomeUnknown { .. }),
            "{error}"
        );
    }

    #[tokio::test]
    async fn ordinary_s3_writes_remain_unconditional() {
        let server = MockServer::start().await;
        Mock::given(method("PUT"))
            .and(path("/bucket/destination"))
            .respond_with(ResponseTemplate::new(200).insert_header("etag", "\"overwrite\""))
            .expect(1)
            .mount(&server)
            .await;
        provider_store(&server, None, false)
            .await
            .put(&StoragePath::from("destination"), b"overwrite")
            .await
            .unwrap();
        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests[0].body, b"overwrite");
        assert!(!requests[0].headers.contains_key("if-none-match"));
    }

    #[rstest]
    #[case::success(200, false)]
    #[case::existing_destination(412, false)]
    #[case::part_failure(403, false)]
    #[case::completion_failure(409, false)]
    #[case::embedded_completion_error(200, true)]
    #[tokio::test]
    async fn multipart_copy_preserves_conditional_completion(
        #[case] outcome: u16,
        #[case] is_embedded_error: bool,
    ) {
        let server = MockServer::start().await;
        initiate(&server).await;
        let source = Path::parse("dir/# %23 雪!*").unwrap();
        Mock::given(method("HEAD"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-length", "5368709121")
                    .insert_header("last-modified", "Tue, 27 Oct 2026 00:00:00 GMT")
                    .insert_header("etag", "\"source\"")
                    .insert_header("x-amz-version-id", "v+/="),
            )
            .mount(&server)
            .await;
        for (number, range) in [
            ("1", "bytes=0-5368709119"),
            ("2", "bytes=5368709120-5368709120"),
        ] {
            Mock::given(method("PUT"))
                .and(query_param("uploadId", "upload-1"))
                .and(query_param("partNumber", number))
                .and(header(
                    "x-amz-copy-source",
                    "bucket/dir/%23%20%2523%20%E9%9B%AA%21%2A?versionId=v%2B%2F%3D",
                ))
                .and(header("x-amz-copy-source-if-match", "\"source\""))
                .and(header("x-amz-copy-source-range", range))
                .respond_with(if outcome == 403 && number == "2" {
                    ResponseTemplate::new(403)
                } else {
                    copied_part(number)
                })
                .expect(1)
                .mount(&server)
                .await;
        }
        Mock::given(method("POST"))
            .and(query_param("uploadId", "upload-1"))
            .and(header("if-none-match", "*"))
            .respond_with(match (outcome, is_embedded_error) {
                (200, false) => completed(),
                (_, true) => ResponseTemplate::new(200).set_body_string(
                    "<Error><Code>AccessDenied</Code><Message>denied</Message></Error>",
                ),
                (code, false) => ResponseTemplate::new(code),
            })
            .expect(if outcome == 403 { 0 } else { 1 })
            .mount(&server)
            .await;
        Mock::given(method("DELETE"))
            .and(query_param("uploadId", "upload-1"))
            .respond_with(ResponseTemplate::new(204))
            .expect(u64::from(outcome == 403))
            .mount(&server)
            .await;
        let options = ClientOptions::new().with_allow_http(true);
        let builder = AmazonS3Builder::new()
            .with_bucket_name("bucket")
            .with_region("us-east-1")
            .with_access_key_id("test")
            .with_secret_access_key("test")
            .with_token("session")
            .with_request_payer(true)
            .with_checksum_algorithm(object_store::aws::Checksum::SHA256)
            .with_endpoint(server.uri())
            .with_client_options(options.clone())
            .with_copy_if_not_exists(S3CopyIfNotExists::Multipart)
            .with_retry(RetryConfig {
                max_retries: 0,
                ..Default::default()
            });
        let store = ConditionalS3Store::new(
            builder,
            options,
            "bucket",
            object_store::client::ReqwestConnector::default(),
        )
        .unwrap();
        assert!(
            !store.copy_completion.initialized(),
            "copy_completion client should be built lazily"
        );
        let result = store
            .copy_if_not_exists(&source, &Path::from("destination"))
            .await;
        assert!(store.copy_completion.initialized());
        if outcome == 200 && !is_embedded_error {
            result.unwrap();
        } else {
            let error = result.unwrap_err();
            if outcome == 412 {
                assert!(
                    matches!(error, object_store::Error::Precondition { .. }),
                    "{error}"
                );
            }
        }
        let requests = server.received_requests().await.unwrap();
        for request in &requests {
            if request.method.as_str() == "PUT"
                || request.method.as_str() == "GET"
                || request.url.query() == Some("uploads=")
            {
                assert!(
                    !request.headers.contains_key("if-none-match"),
                    "{request:?}"
                );
            }
        }
        let parts: Vec<_> = requests
            .iter()
            .filter(|request| request.method.as_str() == "PUT")
            .collect();
        assert_eq!(parts.len(), 2);
        for part in parts {
            assert!(part.body.is_empty());
            assert_eq!(part.headers["x-amz-security-token"], "session");
            assert_eq!(part.headers["x-amz-request-payer"], "requester");
            assert!(!part.headers.contains_key("x-amz-checksum-sha256"));
        }
        assert!(!requests.iter().any(|r| r.method == http::Method::GET));
        if outcome != 403 {
            let completion = requests
                .iter()
                .find(|request| {
                    request.method.as_str() == "POST"
                        && request.headers.contains_key("if-none-match")
                })
                .unwrap();
            let body = String::from_utf8_lossy(&completion.body);
            for number in [1, 2] {
                assert!(
                    body.contains(&format!(
                        r#"<ETag>"{number}"</ETag><PartNumber>{number}</PartNumber>"#
                    )),
                    "{body}"
                );
                assert!(
                    body.contains(&format!(
                        "<ChecksumSHA256>checksum-{number}</ChecksumSHA256>"
                    )),
                    "{body}"
                );
            }
        }
    }
}
