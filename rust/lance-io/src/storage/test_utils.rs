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
        fn capabilities(&self) -> crate::storage::Capabilities {
            self.inner.capabilities()
        }
        async fn write(
            &self,
            location: &Path,
            payload: crate::storage::WritePayload,
            opts: crate::storage::WriteCondition,
        ) -> crate::storage::Result<Option<String>> {
            self.inner
                .write(&self.prefixed(location), payload, opts)
                .await
        }
        async fn writer(
            &self,
            location: &Path,
            opts: crate::storage::WriteCondition,
        ) -> crate::storage::Result<Box<dyn crate::storage::StorageWriter>> {
            self.inner.writer(&self.prefixed(location), opts).await
        }
        async fn stat(
            &self,
            location: &Path,
            options: crate::storage::StatOptions,
        ) -> crate::storage::Result<crate::storage::Metadata> {
            let mut result = self.inner.stat(&self.prefixed(location), options).await?;
            result.location = self.strip(&result.location);
            Ok(result)
        }
        async fn read(
            &self,
            location: &Path,
            options: crate::storage::ReadOptions,
        ) -> crate::storage::Result<crate::storage::ReadResponse> {
            let mut result = self.inner.read(&self.prefixed(location), options).await?;
            result.meta.location = self.strip(&result.meta.location);
            Ok(result)
        }
        async fn delete(
            &self,
            targets: &[crate::storage::DeleteTarget],
        ) -> crate::storage::Result<crate::storage::DeleteReport> {
            use crate::storage::DeleteTarget;
            let targets = targets
                .iter()
                .map(|t| match t {
                    DeleteTarget::Object(p) => DeleteTarget::Object(self.prefixed(p)),
                    DeleteTarget::DirectoryMarker(p) => {
                        DeleteTarget::DirectoryMarker(self.prefixed(p))
                    }
                })
                .collect::<Vec<_>>();
            self.inner.delete(&targets).await
        }
        fn list(
            &self,
            req: crate::storage::ListRequest,
        ) -> futures::stream::BoxStream<'static, crate::storage::Result<crate::storage::ListPage>>
        {
            use futures::StreamExt;
            let mut req = req;
            req.prefix = Some(
                req.prefix
                    .as_ref()
                    .map(|p| self.prefixed(&Path::parse(p).unwrap()))
                    .unwrap_or_else(|| self.prefix.clone())
                    .to_string(),
            );
            req.offset = req
                .offset
                .map(|p| self.prefixed(&Path::parse(p).unwrap()).to_string());
            let prefix = self.prefix.clone();
            self.inner
                .list(req)
                .map(move |result| {
                    result.map(|mut page| {
                        for entry in &mut page.entries {
                            let location = match entry {
                                crate::storage::ListEntry::Object { meta, .. } => {
                                    &mut meta.location
                                }
                                crate::storage::ListEntry::Prefix { location, .. } => location,
                            };
                            *location = location.prefix_match(&prefix).unwrap().collect();
                        }
                        page
                    })
                })
                .boxed()
        }
        async fn copy(
            &self,
            from: &Path,
            to: &Path,
            opts: crate::storage::WriteCondition,
        ) -> crate::storage::Result<()> {
            self.inner
                .copy(&self.prefixed(from), &self.prefixed(to), opts)
                .await
        }
        async fn rename(
            &self,
            from: &Path,
            to: &Path,
            opts: crate::storage::WriteCondition,
        ) -> crate::storage::Result<()> {
            self.inner
                .rename(&self.prefixed(from), &self.prefixed(to), opts)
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
        self.0.lock().unwrap().push(req.uri.to_string());
        let body = http_body_util::Empty::<bytes::Bytes>::new()
            .map_err(|never| match never {})
            .boxed();
        Ok(crate::storage::transport::HttpResponse {
            status: http::StatusCode::NOT_FOUND,
            version: Default::default(),
            headers: Default::default(),
            body,
        })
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
