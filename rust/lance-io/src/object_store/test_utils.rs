// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;

use lance_derive::async_trait;

use super::StorageOptionsProvider;

#[cfg(any(feature = "tos", all(feature = "aws", feature = "gcp")))]
pub mod prefix {
    use crate::storage::{BackendWrapper, Path, StorageBackend};
    use std::sync::Arc;

    #[derive(Debug)]
    struct PrefixBackend {
        inner: Arc<dyn StorageBackend>,
        prefix: Path,
    }

    impl std::fmt::Display for PrefixBackend {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "PrefixBackend({}, {})", self.prefix, self.inner)
        }
    }

    impl PrefixBackend {
        fn prefixed(&self, path: &Path) -> Path {
            self.prefix.parts().chain(path.parts()).collect()
        }

        fn strip(&self, path: &Path) -> Path {
            path.prefix_match(&self.prefix)
                .map(|parts| parts.collect())
                .unwrap_or_else(|| path.clone())
        }
    }

    #[lance_derive::async_trait]
    impl StorageBackend for PrefixBackend {
        async fn put_opts(
            &self,
            location: &Path,
            payload: crate::storage::PutPayload,
            opts: crate::storage::PutOptions,
        ) -> crate::storage::Result<crate::storage::PutResult> {
            self.inner
                .put_opts(&self.prefixed(location), payload, opts)
                .await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: crate::storage::PutMultipartOptions,
        ) -> crate::storage::Result<Box<dyn crate::storage::MultipartUpload>> {
            self.inner
                .put_multipart_opts(&self.prefixed(location), opts)
                .await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: crate::storage::GetOptions,
        ) -> crate::storage::Result<crate::storage::GetResult> {
            let mut result = self
                .inner
                .get_opts(&self.prefixed(location), options)
                .await?;
            result.meta.location = self.strip(&result.meta.location);
            Ok(result)
        }

        async fn get_ranges(
            &self,
            location: &Path,
            ranges: &[std::ops::Range<u64>],
        ) -> crate::storage::Result<Vec<bytes::Bytes>> {
            self.inner
                .get_ranges(&self.prefixed(location), ranges)
                .await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, crate::storage::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, crate::storage::Result<Path>> {
            use futures::StreamExt;
            let prefix = self.prefix.clone();
            let strip_prefix = self.prefix.clone();
            let prefixed = locations
                .map(move |item| item.map(|path| prefix.parts().chain(path.parts()).collect()))
                .boxed();
            self.inner
                .delete_stream(prefixed)
                .map(move |item| {
                    item.map(|path| {
                        path.prefix_match(&strip_prefix)
                            .map(|parts| parts.collect())
                            .unwrap_or(path)
                    })
                })
                .boxed()
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, crate::storage::Result<crate::storage::ObjectMeta>>
        {
            use futures::StreamExt;
            let full = prefix
                .map(|p| self.prefixed(p))
                .unwrap_or_else(|| self.prefix.clone());
            let strip_prefix = self.prefix.clone();
            self.inner
                .list(Some(&full))
                .map(move |item| {
                    item.map(|mut meta| {
                        meta.location = meta
                            .location
                            .prefix_match(&strip_prefix)
                            .map(|parts| parts.collect())
                            .unwrap_or(meta.location);
                        meta
                    })
                })
                .boxed()
        }

        fn list_with_offset(
            &self,
            prefix: Option<&Path>,
            offset: &Path,
        ) -> futures::stream::BoxStream<'static, crate::storage::Result<crate::storage::ObjectMeta>>
        {
            use futures::StreamExt;
            let full = prefix
                .map(|p| self.prefixed(p))
                .unwrap_or_else(|| self.prefix.clone());
            let full_offset = self.prefixed(offset);
            let strip_prefix = self.prefix.clone();
            self.inner
                .list_with_offset(Some(&full), &full_offset)
                .map(move |item| {
                    item.map(|mut meta| {
                        meta.location = meta
                            .location
                            .prefix_match(&strip_prefix)
                            .map(|parts| parts.collect())
                            .unwrap_or(meta.location);
                        meta
                    })
                })
                .boxed()
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> crate::storage::Result<crate::storage::ListResult> {
            let full = prefix
                .map(|p| self.prefixed(p))
                .unwrap_or_else(|| self.prefix.clone());
            let mut result = self.inner.list_with_delimiter(Some(&full)).await?;
            for meta in &mut result.objects {
                meta.location = self.strip(&meta.location);
            }
            for common in &mut result.common_prefixes {
                *common = self.strip(common);
            }
            Ok(result)
        }

        async fn list_paginated(
            &self,
            _prefix: Option<&str>,
            _options: crate::storage::PaginatedListOptions,
        ) -> crate::storage::Result<crate::storage::PaginatedListResult> {
            Err(crate::storage::Error::NotSupported {
                source: "PrefixBackend does not implement list_paginated".into(),
            })
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: crate::storage::CopyOptions,
        ) -> crate::storage::Result<()> {
            self.inner
                .copy_opts(&self.prefixed(from), &self.prefixed(to), opts)
                .await
        }

        async fn rename_opts(
            &self,
            from: &Path,
            to: &Path,
            opts: crate::storage::RenameOptions,
        ) -> crate::storage::Result<()> {
            self.inner
                .rename_opts(&self.prefixed(from), &self.prefixed(to), opts)
                .await
        }
    }

    #[derive(Debug)]
    pub struct PrefixWrapper;

    impl BackendWrapper for PrefixWrapper {
        fn wrap(&self, _: &str, backend: Arc<dyn StorageBackend>) -> Arc<dyn StorageBackend> {
            Arc::new(PrefixBackend {
                inner: backend,
                prefix: Path::from("tenant"),
            })
        }
    }
}
use lance_core::Result;

#[derive(Debug)]
pub struct StaticMockStorageOptionsProvider {
    pub options: HashMap<String, String>,
}

#[async_trait]
impl StorageOptionsProvider for StaticMockStorageOptionsProvider {
    async fn fetch_storage_options(&self) -> Result<Option<HashMap<String, String>>> {
        Ok(Some(self.options.clone()))
    }

    fn provider_id(&self) -> String {
        "StaticMockStorageOptionsProvider".to_string()
    }
}

/// Answers every request with 404 and records what reached it.
#[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
#[derive(Debug, Default)]
pub struct RecordingConnector {
    pub connects: std::sync::atomic::AtomicUsize,
    pub requests: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
}

#[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
#[derive(Debug)]
struct NotFound(std::sync::Arc<std::sync::Mutex<Vec<String>>>);

#[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
#[async_trait]
impl crate::storage::transport::HttpClient for NotFound {
    async fn execute(
        &self,
        req: crate::storage::transport::HttpRequest,
    ) -> std::result::Result<
        crate::storage::transport::HttpResponse,
        crate::storage::transport::HttpError,
    > {
        use http_body_util::BodyExt;
        self.0.lock().unwrap().push(req.uri().to_string());
        let body = http_body_util::Empty::<bytes::Bytes>::new()
            .map_err(|never| match never {})
            .boxed();
        let mut response = http::Response::new(body);
        *response.status_mut() = http::StatusCode::NOT_FOUND;
        Ok(response)
    }
}

#[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
impl crate::storage::transport::HttpClientWrapper for RecordingConnector {
    fn wrap(
        &self,
        _client: std::sync::Arc<dyn crate::storage::transport::HttpClient>,
    ) -> Result<std::sync::Arc<dyn crate::storage::transport::HttpClient>> {
        self.connects
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(std::sync::Arc::new(NotFound(self.requests.clone())))
    }
}
