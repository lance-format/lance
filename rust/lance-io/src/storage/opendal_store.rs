// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::fmt;
use std::ops::Range;

use bytes::Bytes;
use chrono::{DateTime, Utc};
use futures::{StreamExt, TryStreamExt, future, stream::BoxStream};
use lance_derive::async_trait;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore as OSObjectStore, PutMultipartOptions, PutOptions, PutPayload, PutResult,
    RenameOptions,
};
use object_store_opendal::OpendalStore as InnerOpendalStore;
use opendal::{ErrorKind, Operator};

use super::backend::object_store::Bridge;
#[cfg(any(test, feature = "test-util"))]
use crate::utils::testing::{ProxyBackend, ProxyBackendPolicy};
#[cfg(any(test, feature = "test-util"))]
use std::sync::{Arc, Mutex};

/// Adapts OpenDAL listing paths to the spelling used by the request.
///
/// The upstream bridge percent-encodes listed locations with [`Path::from`].
/// Lance builds dataset base paths with [`Path::from_url_path`], so the
/// request and the listing can spell the same directory differently.
#[derive(Debug, Clone)]
pub(super) struct OpendalStore {
    inner: InnerOpendalStore,
    operator: Operator,
    snapshot_reads: Option<Operator>,
    #[cfg(feature = "aws")]
    s3: Option<Operator>,
    is_huggingface: bool,
}

impl OpendalStore {
    pub(super) fn new(operator: Operator) -> Self {
        Self {
            inner: InnerOpendalStore::new(operator.clone()),
            operator,
            snapshot_reads: None,
            is_huggingface: false,
            #[cfg(feature = "aws")]
            s3: None,
        }
    }

    fn require_atomic_publication(&self, create: bool) -> object_store::Result<()> {
        if create && self.operator.info().scheme() == "cos" {
            return Err(object_store::Error::NotSupported {
                source: "Tencent COS can ignore conditional create after bucket versioning has been enabled".into(),
            });
        }
        if self.operator.info().scheme() == "azdls" {
            return Err(object_store::Error::NotSupported {
                source: "AzDLS does not yet support privately staged atomic publication".into(),
            });
        }
        Ok(())
    }

    fn list_files(
        &self,
        prefix: Option<&Path>,
        offset: Option<&Path>,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        let path = prefix.map_or_else(String::new, |prefix| {
            format!("{}/", opendal::raw::percent_decode_path(prefix.as_ref()))
        });
        let operator = self.operator.clone();
        let offset = offset.map(|path| opendal::raw::percent_decode_path(path.as_ref()));
        let listed_offset = offset.clone();
        let listed = futures::stream::once(async move {
            let needs_stat =
                listed_offset.is_some() && operator.info().capability().list_with_start_after;
            let mut listing = operator.lister_with(&path).recursive(true);
            if let Some(offset) = listed_offset
                .as_ref()
                .filter(|_| operator.info().capability().list_with_start_after)
            {
                listing = listing.start_after(offset.as_str());
            }
            let listed = listing.await.map_err(|error| opendal_error(error, &path))?;
            Ok::<_, object_store::Error>(
                listed
                    .try_filter_map(move |entry| {
                        let operator = operator.clone();
                        async move {
                            let metadata = entry.metadata();
                            if metadata.is_dir() {
                                return Ok(None);
                            }
                            let stat = if needs_stat && metadata.last_modified().is_none() {
                                Some(operator.stat(entry.path()).await?)
                            } else {
                                None
                            };
                            let metadata = stat.as_ref().unwrap_or(metadata);
                            Ok(Some(object_meta(Path::from(entry.path()), metadata)))
                        }
                    })
                    .map_err(|error| opendal_error(error, "")),
            )
        })
        .try_flatten();
        let prefix = prefix.and_then(RecursiveListingPrefix::new);
        let is_huggingface = self.is_huggingface;
        listed
            .map(move |result| {
                result.and_then(|meta| normalize_object_meta(meta, prefix.as_ref(), is_huggingface))
            })
            .try_filter(move |meta| {
                future::ready(offset.as_ref().is_none_or(|offset| {
                    opendal::raw::percent_decode_path(meta.location.as_ref()).as_str()
                        > offset.as_str()
                }))
            })
            .boxed()
    }

    pub(super) fn with_snapshot_reads(mut self, operator: Operator) -> Self {
        self.snapshot_reads = Some(operator);
        self
    }

    #[cfg(feature = "aws")]
    pub(super) fn with_s3_conditionals(mut self, conditional: Operator) -> Self {
        self.s3 = Some(conditional);
        self
    }

    #[cfg(feature = "huggingface")]
    pub(super) fn with_huggingface_metadata(mut self) -> Self {
        self.is_huggingface = true;
        self
    }
}

fn object_meta(location: Path, metadata: &opendal::Metadata) -> ObjectMeta {
    ObjectMeta {
        location,
        last_modified: metadata
            .last_modified()
            .and_then(|timestamp| {
                let timestamp = timestamp.into_inner();
                DateTime::<Utc>::from_timestamp(
                    timestamp.as_second(),
                    timestamp.subsec_nanosecond() as u32,
                )
            })
            .unwrap_or_default(),
        size: metadata.content_length(),
        e_tag: metadata.etag().map(str::to_owned),
        version: metadata.version().map(str::to_owned),
    }
}

fn opendal_error(error: opendal::Error, path: &str) -> object_store::Error {
    match error.kind() {
        ErrorKind::NotFound => object_store::Error::NotFound {
            path: path.to_owned(),
            source: Box::new(error),
        },
        ErrorKind::ConditionNotMatch => object_store::Error::Precondition {
            path: path.to_owned(),
            source: Box::new(error),
        },
        ErrorKind::Unsupported => object_store::Error::NotSupported {
            source: Box::new(error),
        },
        _ => object_store::Error::Generic {
            store: "OpendalStore",
            source: Box::new(error),
        },
    }
}

fn normalize_huggingface_etag(meta: &mut ObjectMeta) {
    // The tree API returns an unquoted OID. The download supplies an HTTP ETag.
    if let Some(etag) = &mut meta.e_tag
        && let Some(oid) = etag
            .strip_prefix('"')
            .and_then(|etag| etag.strip_suffix('"'))
    {
        *etag = oid.to_owned();
    }
}

impl fmt::Display for OpendalStore {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.inner.fmt(formatter)
    }
}

fn normalize_delimited_location(
    location: &Path,
    prefix: Option<&Path>,
) -> object_store::Result<Path> {
    if prefix.is_none_or(|prefix| location.prefix_matches(prefix)) {
        return Ok(location.clone());
    }

    Path::from_url_path(location.as_ref()).map_err(|source| object_store::Error::Generic {
        store: "OpendalStore",
        source: Box::new(source),
    })
}

fn has_invalid_utf8_escape(path: &Path) -> bool {
    matches!(
        Path::from_url_path(path),
        Err(object_store::path::Error::NonUnicode { .. })
    )
}

struct RecursiveListingPrefix {
    requested: Path,
    listed: Path,
    decode_suffix: bool,
}

impl RecursiveListingPrefix {
    fn new(requested: &Path) -> Option<Self> {
        let listed = Path::from(opendal::raw::percent_decode_path(requested.as_ref()));
        (requested != &listed).then(|| Self {
            requested: requested.clone(),
            listed,
            decode_suffix: has_invalid_utf8_escape(requested),
        })
    }

    fn restore(&self, location: &Path) -> object_store::Result<Option<Path>> {
        let Some(suffix) = location.prefix_match(&self.listed) else {
            return Ok(None);
        };
        let mut location = self.requested.clone();
        if self.decode_suffix {
            // Invalid UTF-8 in the prefix makes OpenDAL use the literal spelling
            // of the whole path. Undo the listing's extra escaping of the suffix.
            let suffix = Path::from_iter(suffix);
            let suffix =
                Path::from_url_path(suffix).map_err(|source| object_store::Error::Generic {
                    store: "OpendalStore",
                    source: Box::new(source),
                })?;
            location.extend(suffix.parts());
        } else {
            location.extend(suffix);
        }
        Ok(Some(location))
    }
}

fn normalize_object_meta(
    mut meta: ObjectMeta,
    prefix: Option<&RecursiveListingPrefix>,
    is_huggingface: bool,
) -> object_store::Result<ObjectMeta> {
    if let Some(prefix) = prefix
        && let Some(location) = prefix.restore(&meta.location)?
    {
        meta.location = location;
    }
    if is_huggingface {
        normalize_huggingface_etag(&mut meta);
    }
    Ok(meta)
}

#[async_trait]
impl Bridge for OpendalStore {
    async fn delete_marker(&self, location: &Path) -> object_store::Result<()> {
        let path = format!("{}/", opendal::raw::percent_decode_path(location.as_ref()));
        self.operator
            .delete(&path)
            .await
            .map_err(|error| opendal_error(error, &path))
    }
    async fn read_bound(
        &self,
        location: &Path,
        options: GetOptions,
        snapshot: bool,
    ) -> object_store::Result<(GetResult, bool, bool)> {
        // RetryLayer can reopen a response without disclosing its identity.
        let operator = if snapshot {
            self.snapshot_reads.as_ref().unwrap_or(&self.operator)
        } else {
            &self.operator
        };
        let capability = operator.info().capability();
        let etag = capability.read_with_if_match && capability.stat_with_if_match;
        let version = capability.read_with_version && capability.stat_with_version;
        if (options.if_match.is_some() && !etag) || (options.version.is_some() && !version) {
            return Err(object_store::Error::NotSupported {
                source: "unsupported read guard".into(),
            });
        }
        let mut result = if snapshot
            && let Some(object_store::GetRange::Bounded(range)) = &options.range
        {
            // object_store_opendal reopens a shorter range on EOF without
            // binding the second GET to the first response's metadata.
            let raw = opendal::raw::percent_decode_path(location.as_ref());
            let read_error = |e| opendal_error(e, location.as_ref());
            let reader = operator
                .reader_options(
                    &raw,
                    opendal::options::ReaderOptions {
                        if_match: options.if_match,
                        version: options.version,
                        ..Default::default()
                    },
                )
                .await
                .map_err(read_error)?;
            let mut stream = reader
                .into_bytes_stream(range.clone())
                .await
                .map_err(read_error)?;
            let metadata = stream.metadata().await.map_err(read_error)?;
            let meta = object_meta(location.clone(), &metadata);
            let served = range.start..range.end.min(meta.size);
            // OpenDAL checks the requested length on the final poll, even
            // when Content-Range proves the object ended sooner. Stop at
            // the advertised EOF, never by swallowing a body error.
            let remaining = served.end.saturating_sub(served.start);
            let body = futures::stream::try_unfold(
                (stream, remaining),
                |(mut stream, remaining)| async move {
                    if remaining == 0 {
                        return Ok(None);
                    }
                    let bytes = stream
                        .try_next()
                        .await
                        .map_err(|error| object_store::Error::Generic {
                            store: "OpendalStore",
                            source: Box::new(error),
                        })?
                        .ok_or_else(|| object_store::Error::Generic {
                            store: "OpendalStore",
                            source: format!("snapshot body ended {remaining} bytes early").into(),
                        })?;
                    let remaining = remaining.checked_sub(bytes.len() as u64).ok_or_else(|| {
                        object_store::Error::Generic {
                            store: "OpendalStore",
                            source: "snapshot body exceeded its advertised range".into(),
                        }
                    })?;
                    Ok::<_, object_store::Error>(Some((bytes, (stream, remaining))))
                },
            );
            GetResult {
                payload: object_store::GetResultPayload::Stream(body.boxed()),
                meta,
                range: served,
                attributes: Default::default(),
                extensions: Default::default(),
            }
        } else if snapshot {
            InnerOpendalStore::new(operator.clone())
                .get_opts(location, options)
                .await?
        } else {
            self.inner.get_opts(location, options).await?
        };
        if self.is_huggingface {
            normalize_huggingface_etag(&mut result.meta);
        }
        Ok((result, etag, version))
    }
}

#[async_trait]
impl OSObjectStore for OpendalStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.require_atomic_publication(options.mode == object_store::PutMode::Create)?;
        #[cfg(feature = "aws")]
        if let Some(operator) = &self.s3
            && options.mode == object_store::PutMode::Create
        {
            return InnerOpendalStore::new(operator.clone())
                .put_opts(location, payload, options)
                .await;
        }
        #[cfg(feature = "aws")]
        if let Some(operator) = &self.s3
            && let object_store::PutMode::Update(version) = &options.mode
        {
            if let Some(update) = super::providers::aws::MultipartUpdate::for_payload(
                version.e_tag.as_deref(),
                payload.content_length(),
            )? {
                return update.write_opendal(operator, location, payload).await;
            }
            return InnerOpendalStore::new(operator.clone())
                .put_opts(location, payload, options)
                .await;
        }
        self.inner.put_opts(location, payload, options).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        options: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.require_atomic_publication(false)?;
        self.inner.put_multipart_opts(location, options).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.read_bound(location, options, false)
            .await
            .map(|(response, _, _)| response)
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.list_files(prefix, None)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.list_files(prefix, Some(offset))
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        let mut result = self.inner.list_with_delimiter(prefix).await?;
        for object in &mut result.objects {
            if let Some(parent) = prefix
                && !object.location.prefix_matches(parent)
            {
                let restored = normalize_delimited_location(&object.location, prefix)?;
                if let Some(name) = restored.parts().next_back() {
                    object.location = if has_invalid_utf8_escape(parent) {
                        parent.clone().join(name)
                    } else {
                        parent.clone().join(name.as_ref())
                    };
                }
            }
            if self.is_huggingface {
                normalize_huggingface_etag(object);
            }
        }
        // Directory paths go directly to subsequent list/delete calls. Restore
        // only the requested prefix so those calls do not decode literal escapes
        // in descendants twice.
        if let Some(prefix) = prefix.and_then(RecursiveListingPrefix::new) {
            for common_prefix in &mut result.common_prefixes {
                if let Some(location) = prefix.restore(common_prefix)? {
                    *common_prefix = location;
                }
            }
        }
        Ok(result)
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.require_atomic_publication(options.mode == object_store::CopyMode::Create)?;
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(
        &self,
        from: &Path,
        to: &Path,
        options: RenameOptions,
    ) -> object_store::Result<()> {
        self.inner.rename_opts(from, to, options).await
    }
}

#[cfg(any(test, feature = "test-util"))]
impl super::Storage {
    /// Create a backend config backed by OpenDAL memory with strict path parts.
    #[doc(hidden)]
    pub fn opendal_memory_backend_for_test() -> crate::storage::BackendConfig {
        let operator = Operator::new(opendal::services::Memory::default())
            .expect("in-memory OpenDAL operator");
        // Exercise the next adapter version's path restriction while running
        // against the current version, which silently decodes encoded slashes.
        let mut policy = ProxyBackendPolicy::new();
        policy.set_before_policy(
            "reject encoded slash",
            Arc::new(|_, path| {
                if path.as_ref().contains("%2F") || path.as_ref().contains("%2f") {
                    return Err(lance_core::Error::not_supported(format!(
                        "path {path} contains an encoded slash"
                    )));
                }
                Ok(())
            }),
        );
        let backend = crate::storage::backend::object_store::ObjectStoreBackend::bridge(Arc::new(
            OpendalStore::new(operator),
        ))
        .configured(
            Default::default(),
            true,
            super::Pagination::Stream,
            1,
            false,
        );
        let mut config = crate::storage::BackendConfig::new(
            Arc::new(ProxyBackend::new(backend, Arc::new(Mutex::new(policy)))),
            "memory",
        );
        config.opendal_path_encoding = true;
        config.prefers_lite_scheduler = true;
        config
    }

    /// Create a Lance store backed by OpenDAL memory with strict path parts.
    #[doc(hidden)]
    pub fn opendal_memory_for_test() -> Self {
        let mut store = Self::memory();
        let config = Self::opendal_memory_backend_for_test();
        store.inner = config.backend;
        store.opendal_path_encoding = config.opendal_path_encoding;
        store
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use bytes::Bytes;
    use futures::TryStreamExt;
    use object_store::ObjectStoreExt;
    use object_store::prefix::PrefixStore;
    use opendal::services::Memory;
    use rstest::rstest;

    use super::*;
    use crate::storage::Storage;

    #[rstest]
    #[case::escaped("db%23x", "db#x")]
    #[case::literal_percent("db%2523x", "db%23x")]
    #[tokio::test]
    async fn explicit_offset_uses_the_physical_key(#[case] prefix: &str, #[case] raw: &str) {
        let storage = Storage::opendal_memory_for_test();
        let dir = crate::storage::Path::parse(prefix)
            .unwrap()
            .join("_versions");
        let offset = dir.clone().join("d");
        let manifest = dir.clone().join("d1.manifest");
        for key in [&offset, &manifest] {
            storage
                .put_payload(key, Bytes::from_static(b"x").into())
                .await
                .unwrap();
        }
        assert_eq!(storage.object_key(&offset), format!("{raw}/_versions/d"));
        let files = storage
            .list_with_options(
                Some(&dir),
                crate::storage::ListOptions::default().with_offset(offset),
            )
            .map_ok(|meta| meta.location)
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(files, [manifest]);
    }

    #[cfg(feature = "aws")]
    #[tokio::test]
    async fn bounded_snapshot_crossing_eof_uses_one_response() {
        let server = wiremock::MockServer::start().await;
        for (index, &value) in b"AB".iter().enumerate() {
            wiremock::Mock::given(wiremock::matchers::method("GET"))
                .respond_with(
                    wiremock::ResponseTemplate::new(206)
                        .insert_header("content-range", "bytes 0-99/100")
                        .insert_header("etag", format!("\"{}\"", value as char))
                        .set_body_bytes(vec![value; 100]),
                )
                .with_priority(index as u8 + 1)
                .up_to_n_times(1)
                .mount(&server)
                .await;
        }
        let service = opendal::services::S3::default()
            .bucket("test-bucket")
            .region("us-east-1")
            .endpoint(&server.uri())
            .disable_config_load()
            .disable_ec2_metadata()
            .skip_signature();
        let store = crate::storage::providers::opendal::finish_opendal_store(
            Operator::new(service).unwrap(),
            3,
        );
        let backend =
            crate::storage::backend::object_store::ObjectStoreBackend::bridge(Arc::new(store))
                .configured(
                    Default::default(),
                    true,
                    crate::storage::Pagination::Stream,
                    1,
                    false,
                );
        let response = backend
            .read(
                &crate::storage::Path::from("key"),
                crate::storage::ReadOptions {
                    span: crate::storage::ReadSpan::Range(0..1024),
                    snapshot: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(response.range, 0..100);
        assert_eq!(response.meta.e_tag.as_deref(), Some("\"A\""));
        assert_eq!(response.bytes().await.unwrap().as_ref(), &[b'A'; 100]);
        assert_eq!(server.received_requests().await.unwrap().len(), 1);
    }

    #[cfg(feature = "aws")]
    #[rstest]
    #[case::persistent(403, "AccessDenied", 3)]
    #[case::permanent(403, "AccessDenied", 0)]
    #[case::temporary(503, "ServiceUnavailable", 0)]
    #[tokio::test]
    async fn opendal_delete_preserves_denied_key(
        #[case] status: u16,
        #[case] code: &str,
        #[case] max_retries: usize,
    ) {
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("DELETE"))
            .respond_with(
                wiremock::ResponseTemplate::new(status).set_body_string(format!(
                    "<Error><Code>{code}</Code><Message>{code}</Message></Error>"
                )),
            )
            .expect(1)
            .mount(&server)
            .await;
        let backend = opendal::services::S3::default()
            .bucket("test-bucket")
            .region("us-east-1")
            .endpoint(&server.uri())
            .disable_config_load()
            .disable_ec2_metadata()
            .skip_signature();
        let store = crate::storage::providers::opendal::finish_opendal_store(
            Operator::new(backend).unwrap(),
            max_retries,
        );
        let key = Path::parse("data/a%20b.blob").unwrap();
        let error = crate::storage::backend::object_store::from_error(
            store.delete(&key).await.unwrap_err(),
        );
        if status == 403 {
            assert!(
                matches!(&error, crate::storage::Error::PermissionDenied { .. }),
                "{error:?}"
            );
        } else {
            assert!(
                matches!(&error, crate::storage::Error::Io { source, .. }
                    if source.downcast_ref::<opendal::Error>().is_some_and(|err|
                        err.kind() == ErrorKind::Unexpected && err.is_temporary())),
                "{error:?}"
            );
        }
    }

    #[rstest]
    #[case::plain("tables/plain")]
    #[case::reserved("tables/run~1")]
    #[case::mixed("tables/run~1/hash%2523/t.lance")]
    #[case::encoded_separator("tables/run%252F%252Fone/t.lance")]
    #[case::invalid_utf8_escape("tables/%25FF")]
    #[case::root("")]
    #[tokio::test]
    async fn test_delimited_location_reopens_listed_key(
        #[case] base_url: &str,
        #[values(false, true)] native: bool,
        #[values(0, 1, 2)] mounts: u8,
    ) {
        let mut store: Arc<dyn OSObjectStore> = if native {
            Arc::new(object_store::memory::InMemory::new())
        } else {
            Arc::new(OpendalStore::new(Operator::new(Memory::default()).unwrap()))
        };
        for mount in ["mount~1", "part%23one"].into_iter().take(mounts.into()) {
            store = Arc::new(PrefixStore::new(store, Path::parse(mount).unwrap()));
        }
        let store = Storage {
            inner: crate::storage::backend::object_store::from_object_store(store),
            ..Storage::memory()
        };
        let base = crate::storage::Path::from_url_path(base_url).unwrap();
        let report = base.clone().join("July%20report.json");
        store.put(&report, b"monthly totals").await.unwrap();

        let prefix = (!base.as_ref().is_empty()).then_some(&base);
        let listed = store.list_with_delimiter(prefix).await.unwrap();
        assert_eq!(listed.objects.len(), 1);
        let selected = &listed.objects[0].location;

        assert_eq!(selected, &report, "listed location must reopen the report");
        assert_eq!(
            store
                .inner
                .read(selected, Default::default())
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap(),
            &b"monthly totals"[..]
        );
    }

    #[tokio::test]
    async fn raw_listing_offset_preserves_physical_key_order() {
        use crate::storage::{
            ListEntry, ListRequest, StorageBackend, backend::object_store::ObjectStoreBackend,
        };
        let operator = Operator::new(Memory::default()).unwrap();
        for key in ["db/#x", "db/$"] {
            operator.write(key, key.to_owned()).await.unwrap();
        }
        let backend = ObjectStoreBackend::bridge(Arc::new(OpendalStore::new(operator)));
        let mut pages = backend.list(ListRequest {
            prefix: Some("db".into()),
            offset: Some("db/#x".into()),
            ..Default::default()
        });
        let page = pages.try_next().await.unwrap().unwrap();
        let [ListEntry::Object { meta, raw_key }] = page.entries.as_slice() else {
            panic!("expected one object")
        };
        assert_eq!(raw_key.as_deref(), Some("db/$"));
        assert_eq!(
            backend
                .read(&meta.location, Default::default())
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap(),
            "db/$"
        );
        assert!(pages.try_next().await.unwrap().is_none());
    }

    #[rstest]
    #[case::raw_reserved_character("tables/run~1/t.lance")]
    #[case::literal_percent_escape("tables/run%25231/t.lance")]
    #[case::invalid_utf8_escape("tables/%25FF")]
    #[tokio::test]
    async fn test_list_preserves_request_path_spelling(#[case] base_url: &str) {
        let operator = Operator::new(Memory::default()).unwrap();
        let store = OpendalStore::new(operator);
        let base = Path::from_url_path(base_url).unwrap();
        let direct_location = base.clone().join("manifest.lance");
        let nested_location = base.clone().join("data").join("a%2Fb");
        for location in [&direct_location, &nested_location] {
            store
                .put(location, Bytes::from_static(b"data").into())
                .await
                .unwrap();
        }

        let listed = store
            .list(Some(&base))
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let mut listed_locations = listed
            .into_iter()
            .map(|meta| meta.location)
            .collect::<Vec<_>>();
        listed_locations.sort();
        let mut expected_locations = vec![direct_location.clone(), nested_location.clone()];
        expected_locations.sort();
        assert_eq!(listed_locations, expected_locations);
        for location in &listed_locations {
            assert_eq!(
                store.get(location).await.unwrap().bytes().await.unwrap(),
                Bytes::from_static(b"data")
            );
        }

        let listed_after_nested = store
            .list_with_offset(Some(&base), &nested_location)
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(listed_after_nested.len(), 1);
        assert_eq!(listed_after_nested[0].location, direct_location);

        let delimited = store.list_with_delimiter(Some(&base)).await.unwrap();
        assert_eq!(delimited.objects.len(), 1);
        assert_eq!(delimited.objects[0].location, direct_location);
        assert_eq!(delimited.common_prefixes, vec![base.clone().join("data")]);
    }
}
