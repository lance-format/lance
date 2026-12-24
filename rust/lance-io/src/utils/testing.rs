// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Testing utilities

use crate::storage::backend::{StorageBackend, StorageWriter};
use crate::storage::{
    Error as OSError, Metadata, ReadOptions, ReadResponse, Result as OSResult, StatOptions,
    WriteCondition, WritePayload,
};
use async_trait::async_trait;
use futures::{StreamExt, TryStreamExt};
use lance_core::Result;
use lance_core::storage::path::Path;
use std::collections::HashMap;
use std::fmt::Debug;
use std::future;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

// A policy function takes in the name of the operation (e.g. "put") and the location
// that is being accessed / modified and returns an optional error.
pub trait PolicyFnT: Fn(&str, &Path) -> Result<()> + Send + Sync {}
impl<F> PolicyFnT for F where F: Fn(&str, &Path) -> Result<()> + Send + Sync {}
impl Debug for dyn PolicyFnT {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PolicyFn")
    }
}
type PolicyFn = Arc<dyn PolicyFnT>;

// These policy functions receive (and optionally transform) an Metadata
// They apply to functions that list file info
pub trait ObjectMetaPolicyFnT: Fn(&str, Metadata) -> Result<Metadata> + Send + Sync {}
impl<F> ObjectMetaPolicyFnT for F where F: Fn(&str, Metadata) -> Result<Metadata> + Send + Sync {}
impl Debug for dyn ObjectMetaPolicyFnT {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PolicyFn")
    }
}
type ObjectMetaPolicyFn = Arc<dyn ObjectMetaPolicyFnT>;

/// A policy container, meant to be shared between test code and the proxy object store.
///
/// This container allows you to configure policies that should apply to the proxied calls.
///
/// Typically, you would use this to simulate I/O errors or mock out data.
///
/// Currently, for simplicity, we only proxy calls that involve some kind of path.  Calls
/// to copy functions, which have a src and dst, will provide the source to the policy
#[derive(Debug, Default)]
pub struct ProxyBackendPolicy {
    /// Policies which run before a method is invoked.  If the policy returns
    /// an error then the target method will not be invoked and the error will
    /// be returned instead.
    before_policies: HashMap<String, PolicyFn>,
    /// Policies which run after calls that return Metadata.  The policy can
    /// transform the returned Metadata to mock out file listing results.
    object_meta_policies: HashMap<String, ObjectMetaPolicyFn>,
}

impl ProxyBackendPolicy {
    pub fn new() -> Self {
        Default::default()
    }

    /// Set a new policy with the given name
    ///
    /// The name can be used to later remove this policy
    pub fn set_before_policy(&mut self, name: &str, policy: PolicyFn) {
        self.before_policies.insert(name.to_string(), policy);
    }

    pub fn clear_before_policy(&mut self, name: &str) {
        self.before_policies.remove(name);
    }

    pub fn set_obj_meta_policy(&mut self, name: &str, policy: ObjectMetaPolicyFn) {
        self.object_meta_policies.insert(name.to_string(), policy);
    }
}

/// A proxy object store
///
/// This store wraps another object store and applies the given policy to all calls
/// made to the underlying store.  This can be used to simulate failures or, perhaps
/// in the future, to mock out results or provide other fine-grained control.
#[derive(Debug)]
pub struct ProxyBackend {
    target: Arc<dyn StorageBackend>,
    policy: Arc<Mutex<ProxyBackendPolicy>>,
    unordered: bool,
}

/// Simulate a wrapper that cannot guarantee lexical ordering, as on S3 Express.
pub fn disable_ordered_listing(store: &mut crate::storage::Storage) {
    store.apply_wrapper(&TestBackendWrapper::new(|target| {
        Arc::new(ProxyBackend {
            target,
            policy: Default::default(),
            unordered: true,
        })
    }));
}

impl ProxyBackend {
    pub fn new(target: Arc<dyn StorageBackend>, policy: Arc<Mutex<ProxyBackendPolicy>>) -> Self {
        Self {
            target,
            policy,
            unordered: false,
        }
    }

    fn before_method(&self, method: &str, location: &Path) -> OSResult<()> {
        let policy = self.policy.lock().unwrap();
        for policy in policy.before_policies.values() {
            policy(method, location).map_err(OSError::from)?;
        }
        Ok(())
    }

    fn transform_meta(&self, method: &str, meta: Metadata) -> OSResult<Metadata> {
        let policy = self.policy.lock().unwrap();
        let mut meta = meta;
        for policy in policy.object_meta_policies.values() {
            meta = policy(method, meta).map_err(OSError::from)?;
        }
        Ok(meta)
    }
}

impl std::fmt::Display for ProxyBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ProxyBackend({})", self.target)
    }
}

/// An object store wrapper that counts listing operations.
///
/// Counts listing requests for directory and version discovery, including continuations.
#[derive(Debug)]
pub struct CountingBackend {
    target: Arc<dyn StorageBackend>,
    listing_count: Arc<AtomicUsize>,
}

impl CountingBackend {
    pub fn new(target: Arc<dyn StorageBackend>, listing_count: Arc<AtomicUsize>) -> Self {
        Self {
            target,
            listing_count,
        }
    }

    fn record_listing(&self) {
        self.listing_count.fetch_add(1, Ordering::SeqCst);
    }
}

impl std::fmt::Display for CountingBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CountingBackend({})", self.target)
    }
}

#[async_trait]
impl StorageBackend for ProxyBackend {
    fn capabilities(&self) -> crate::storage::Capabilities {
        let mut caps = self.target.capabilities();
        caps.ordered_list &= !self.unordered;
        caps
    }
    async fn write(
        &self,
        location: &Path,
        bytes: WritePayload,
        opts: WriteCondition,
    ) -> OSResult<Option<String>> {
        self.before_method("put", location)?;
        self.target.write(location, bytes, opts).await
    }
    async fn writer(
        &self,
        location: &Path,
        opts: WriteCondition,
    ) -> OSResult<Box<dyn StorageWriter>> {
        self.before_method("put_multipart", location)?;
        self.target.writer(location, opts).await
    }
    async fn stat(&self, location: &Path, options: StatOptions) -> OSResult<Metadata> {
        self.before_method("get_opts", location)?;
        self.transform_meta("head", self.target.stat(location, options).await?)
    }
    async fn read(&self, location: &Path, options: ReadOptions) -> OSResult<ReadResponse> {
        self.before_method("get_opts", location)?;

        self.target.read(location, options).await
    }
    async fn delete(
        &self,
        targets: &[crate::storage::DeleteTarget],
    ) -> crate::storage::Result<crate::storage::DeleteReport> {
        for target in targets {
            let (crate::storage::DeleteTarget::Object(path)
            | crate::storage::DeleteTarget::DirectoryMarker(path)) = target;
            self.before_method("delete", path)?;
        }
        self.target.delete(targets).await
    }
    fn list(
        &self,
        req: crate::storage::ListRequest,
    ) -> futures::stream::BoxStream<'static, crate::storage::Result<crate::storage::ListPage>> {
        let path = req
            .prefix
            .as_deref()
            .and_then(|p| Path::parse(p).ok())
            .unwrap_or_default();
        if let Err(error) = self.before_method("list", &path) {
            return futures::stream::once(async move { Err(error) }).boxed();
        }
        let policy = self.policy.clone();
        self.target
            .list(req)
            .and_then(move |mut page| {
                let policy = policy.lock().unwrap();
                let result = page.entries.iter_mut().try_for_each(|entry| {
                    if let crate::storage::ListEntry::Object { meta, .. } = entry {
                        for transform in policy.object_meta_policies.values() {
                            *meta = transform("list", meta.clone()).map_err(OSError::from)?;
                        }
                    }
                    Ok(())
                });
                future::ready(result.map(|_| page))
            })
            .boxed()
    }
    async fn copy(&self, from: &Path, to: &Path, opts: WriteCondition) -> OSResult<()> {
        self.before_method("copy", from)?;
        self.target.copy(from, to, opts).await
    }
    async fn rename(&self, from: &Path, to: &Path, opts: WriteCondition) -> OSResult<()> {
        self.before_method("rename", from)?;
        self.target.rename(from, to, opts).await
    }
}

#[async_trait]
impl StorageBackend for CountingBackend {
    fn capabilities(&self) -> crate::storage::Capabilities {
        self.target.capabilities()
    }
    async fn write(
        &self,
        location: &Path,
        bytes: WritePayload,
        opts: WriteCondition,
    ) -> OSResult<Option<String>> {
        self.target.write(location, bytes, opts).await
    }
    async fn writer(
        &self,
        location: &Path,
        opts: WriteCondition,
    ) -> OSResult<Box<dyn StorageWriter>> {
        self.target.writer(location, opts).await
    }
    async fn stat(&self, location: &Path, options: StatOptions) -> OSResult<Metadata> {
        self.target.stat(location, options).await
    }
    async fn read(&self, location: &Path, options: ReadOptions) -> OSResult<ReadResponse> {
        self.target.read(location, options).await
    }
    async fn delete(
        &self,
        targets: &[crate::storage::DeleteTarget],
    ) -> crate::storage::Result<crate::storage::DeleteReport> {
        self.target.delete(targets).await
    }
    fn list(
        &self,
        req: crate::storage::ListRequest,
    ) -> futures::stream::BoxStream<'static, crate::storage::Result<crate::storage::ListPage>> {
        self.record_listing();
        self.target.list(req)
    }
    async fn copy(&self, from: &Path, to: &Path, opts: WriteCondition) -> OSResult<()> {
        self.target.copy(from, to, opts).await
    }
    async fn rename(&self, from: &Path, to: &Path, opts: WriteCondition) -> OSResult<()> {
        self.target.rename(from, to, opts).await
    }
}

mod delay;
pub use delay::{DelayConfig, DelayedBackend};

/// Install a test backend transformation through Storage's wrapper policy.
///
pub struct TestBackendWrapper<F> {
    transform: F,
}

impl<F> TestBackendWrapper<F>
where
    F: Fn(
            Arc<dyn crate::storage::backend::StorageBackend>,
        ) -> Arc<dyn crate::storage::backend::StorageBackend>
        + Send
        + Sync,
{
    pub fn new(transform: F) -> Self {
        Self { transform }
    }
}

impl<F> Debug for TestBackendWrapper<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TestBackendWrapper")
    }
}

impl<F> crate::storage::BackendWrapper for TestBackendWrapper<F>
where
    F: Fn(
            Arc<dyn crate::storage::backend::StorageBackend>,
        ) -> Arc<dyn crate::storage::backend::StorageBackend>
        + Send
        + Sync,
{
    fn wrap(
        &self,
        _store_prefix: &str,
        backend: Arc<dyn crate::storage::backend::StorageBackend>,
    ) -> Arc<dyn crate::storage::backend::StorageBackend> {
        (self.transform)(backend)
    }
}

/// A test-only [`StorageProvider`](crate::storage::StorageProvider) returning a
/// fixed [`BackendConfig`](crate::storage::BackendConfig).
#[derive(Debug, Clone)]
pub struct TestStorageProvider(pub crate::storage::BackendConfig);

#[async_trait]
impl crate::storage::StorageProvider for TestStorageProvider {
    async fn new_backend(
        &self,
        _url: url::Url,
        _params: &crate::storage::StorageParams,
    ) -> Result<crate::storage::BackendConfig> {
        Ok(self.0.clone())
    }

    fn calculate_storage_prefix(
        &self,
        url: &url::Url,
        options: Option<&HashMap<String, String>>,
    ) -> Result<String> {
        match crate::storage::StorageRegistry::default().get_provider(url.scheme()) {
            Some(provider) => provider.calculate_storage_prefix(url, options),
            None => Ok(format!("{}${}", url.scheme(), url.authority())),
        }
    }
}

impl TestStorageProvider {
    /// Register the fixture under its scheme in an isolated registry.
    pub fn registry(&self) -> Arc<crate::storage::StorageRegistry> {
        let registry = Arc::new(crate::storage::StorageRegistry::default());
        registry.insert(&self.0.scheme, Arc::new(self.clone()));
        registry
    }

    /// Build a fresh fixture with production parameter validation and wrappers.
    pub fn build(
        &self,
        url: url::Url,
        params: &crate::storage::StorageParams,
    ) -> crate::storage::Storage {
        use futures::FutureExt;
        self.registry()
            .new_store(url, params)
            .now_or_never()
            .expect("static test provider is synchronous")
            .expect("valid test storage configuration")
            .as_ref()
            .clone()
    }
}

/// Construct a fresh in-memory [`StorageBackend`] for tests.
pub fn memory_backend() -> Arc<dyn StorageBackend> {
    crate::storage::backend::object_store::ObjectStoreBackend::memory(Arc::new(
        object_store::memory::InMemory::new(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;

    #[tokio::test]
    async fn offset_precedes_metadata_policy_and_policy_errors_propagate() {
        let backend = crate::storage::backend::object_store::from_object_store(Arc::new(
            object_store::memory::InMemory::new(),
        ));
        for name in ["a", "b", "c"] {
            backend
                .write(
                    &name.into(),
                    Bytes::from_static(b"value").into(),
                    Default::default(),
                )
                .await
                .unwrap();
        }
        let policy = Arc::new(Mutex::new(ProxyBackendPolicy::new()));
        policy.lock().unwrap().set_obj_meta_policy(
            "rewrite",
            Arc::new(|_, mut meta| {
                meta.location = Path::from(format!("0/{}", meta.location));
                Ok(meta)
            }),
        );
        let proxy = ProxyBackend::new(backend, policy.clone());
        let objects = crate::storage::operations::objects(&proxy, None, Some(&Path::from("b")))
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(objects.len(), 1);
        assert_eq!(objects[0].location, Path::from("0/c"));

        policy.lock().unwrap().set_obj_meta_policy(
            "rewrite",
            Arc::new(|_, _| Err(lance_core::Error::invalid_input("rejected metadata"))),
        );
        for stream in [
            crate::storage::operations::objects(&proxy, None, None),
            crate::storage::operations::objects(&proxy, None, Some(&Path::from("b"))),
        ] {
            let error = stream.try_collect::<Vec<_>>().await.unwrap_err();
            assert!(error.to_string().contains("rejected metadata"));
        }
    }
}
