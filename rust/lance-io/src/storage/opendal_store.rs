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

use crate::object_reader::ConditionalGetSupport;
use crate::storage::SnapshotGet;
use crate::storage::hf_throttle::mark_huggingface_rate_limited;

#[cfg(any(test, feature = "test-util"))]
use std::sync::Arc;

/// Adapts OpenDAL listing paths to the spelling used by the request.
///
/// The upstream bridge percent-encodes listed locations with [`Path::from`].
/// Lance builds dataset base paths with [`Path::from_url_path`], so the
/// request and the listing can spell the same directory differently.
#[derive(Debug, Clone)]
pub(super) struct OpendalStore {
    inner: InnerOpendalStore,
    operator: Operator,
    is_directory_view: bool,
    snapshot_reads: Option<InnerOpendalStore>,
    #[cfg(feature = "aws")]
    s3: Option<Operator>,
    is_huggingface: bool,
}

impl OpendalStore {
    pub(super) fn new(operator: Operator) -> Self {
        Self {
            inner: InnerOpendalStore::new(operator.clone()),
            operator,
            is_directory_view: false,
            snapshot_reads: None,
            is_huggingface: false,
            #[cfg(feature = "aws")]
            s3: None,
        }
    }

    fn list_files(
        &self,
        prefix: Option<&Path>,
        offset: Option<&Path>,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        let path = prefix.map_or_else(|| Ok(String::new()), directory_key);
        let operator = self.operator.clone();
        let offset = offset.cloned();
        // The backend orders raw keys, but Path::from escapes some bytes. For
        // example, "#x" sorts before "$" while "%23x" sorts after it. If an
        // escape could move an earlier key past the offset, filter locally.
        let listed_offset = offset
            .as_ref()
            .filter(|key| key.as_ref().bytes().all(|byte| byte > b'%'))
            .cloned();
        let listed = futures::stream::once(async move {
            let path = path?;
            let needs_stat =
                listed_offset.is_some() && operator.info().capability().list_with_start_after();
            let mut listing = operator.lister_with(&path).recursive(true);
            if let Some(offset) = listed_offset
                .as_ref()
                .filter(|_| operator.info().capability().list_with_start_after())
            {
                listing = listing.start_after(offset.as_ref());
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
                            Ok(Some(ObjectMeta {
                                location: Path::from(entry.path()),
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
                            }))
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
                result
                    .map_err(|error| maybe_mark_huggingface_rate_limit(is_huggingface, error))
                    .and_then(|meta| normalize_object_meta(meta, prefix.as_ref(), is_huggingface))
            })
            .try_filter(move |meta| {
                future::ready(offset.as_ref().is_none_or(|offset| meta.location > *offset))
            })
            .boxed()
    }

    pub(super) fn directory_view(&self) -> Self {
        Self {
            is_directory_view: true,
            ..self.clone()
        }
    }

    pub(super) fn with_snapshot_reads(mut self, operator: Operator) -> Self {
        self.snapshot_reads = Some(InnerOpendalStore::new(operator));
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

/// Return the OpenDAL key of a directory, with its trailing slash.
///
/// Like the adapter, refuse an encoded slash within a path part: decoding it
/// would address a different directory.
fn directory_key(path: &Path) -> object_store::Result<String> {
    if path.as_ref().contains("%2F") || path.as_ref().contains("%2f") {
        return Err(object_store::Error::NotSupported {
            source: format!("path {path} contains an encoded slash within a path part").into(),
        });
    }
    Ok(format!(
        "{}/",
        opendal::raw::percent_decode_path(path.as_ref())
    ))
}

fn opendal_error(error: opendal::Error, path: &str) -> object_store::Error {
    match error.kind() {
        ErrorKind::NotFound => object_store::Error::NotFound {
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

fn maybe_mark_huggingface_rate_limit(
    mark: bool,
    error: object_store::Error,
) -> object_store::Error {
    if mark && is_opendal_rate_limited(&error) {
        mark_huggingface_rate_limited(error)
    } else {
        error
    }
}

fn is_opendal_rate_limited(error: &object_store::Error) -> bool {
    let object_store::Error::Generic { source, .. } = error else {
        return false;
    };
    source
        .downcast_ref::<opendal::Error>()
        .is_some_and(|error| error.kind() == ErrorKind::RateLimited)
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
impl OSObjectStore for OpendalStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> object_store::Result<PutResult> {
        #[cfg(feature = "aws")]
        if let Some(operator) = &self.s3
            && let Some(update) = options
                .extensions
                .get::<super::providers::aws::ConditionalUpdate>()
        {
            use super::providers::aws::ConditionalUpdate;
            return match update {
                ConditionalUpdate::Single => {
                    InnerOpendalStore::new(operator.clone())
                        .put_opts(location, payload, options)
                        .await
                }
                ConditionalUpdate::Multipart(update) => {
                    update.write_opendal(operator, location, payload).await
                }
            };
        }
        self.inner.put_opts(location, payload, options).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        options: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, options).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        // OpenDAL's RetryLayer can resume a body without exposing the new
        // response's identity. Leave snapshot retries to Lance's reader.
        let snapshot = options.extensions.get::<SnapshotGet>().is_some();
        let inner = if snapshot {
            self.snapshot_reads.as_ref().unwrap_or(&self.inner)
        } else {
            &self.inner
        };
        let mut result = inner.get_opts(location, options).await.map_err(|error| {
            if snapshot
                && let object_store::Error::Generic { source, .. } = &error
                && source
                    .downcast_ref::<opendal::Error>()
                    .is_some_and(opendal::Error::is_temporary)
            {
                return error;
            }
            maybe_mark_huggingface_rate_limit(self.is_huggingface, error)
        })?;
        if self.is_huggingface {
            normalize_huggingface_etag(&mut result.meta);
        }
        // The bridge can fall back to stat, passing the same conditions to both
        // operations. Require support on both before using a guard to resume.
        let capability = inner.info().capability();
        result.extensions.insert(ConditionalGetSupport {
            has_if_match: capability.read_with_if_match() && capability.stat_with_if_match(),
            has_version: capability.read_with_version() && capability.stat_with_version(),
        });
        if snapshot && self.snapshot_reads.is_some() {
            result.extensions.insert(SnapshotGet);
        }
        Ok(result)
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        self.inner
            .get_ranges(location, ranges)
            .await
            .map_err(|error| maybe_mark_huggingface_rate_limit(self.is_huggingface, error))
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        if !self.is_directory_view {
            // The bridge deletes one key at a time. Mark a final denial so
            // cleanup can tell that it applies to this key alone.
            let inner = self.inner.clone();
            return locations
                .and_then(move |location| {
                    let inner = inner.clone();
                    async move {
                        object_store::ObjectStoreExt::delete(&inner, &location)
                            .await
                            .map_err(|error| {
                                if let object_store::Error::PermissionDenied { source, .. } =
                                    &error
                                    && let Some(denial) = source.downcast_ref::<opendal::Error>()
                                    // RetryLayer marks final denials as persistent.
                                    && !denial.is_temporary()
                                {
                                    return super::delete_permission_denied_os(&location, error);
                                }
                                error
                            })?;
                        Ok(location)
                    }
                })
                .boxed();
        }
        let operator = self.operator.clone();
        locations
            .and_then(move |location| {
                let operator = operator.clone();
                async move {
                    let path = directory_key(&location)?;
                    operator
                        .delete(&path)
                        .await
                        .map_err(|error| opendal_error(error, &path))?;
                    Ok(location)
                }
            })
            .boxed()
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
        let mut result = self
            .inner
            .list_with_delimiter(prefix)
            .await
            .map_err(|error| maybe_mark_huggingface_rate_limit(self.is_huggingface, error))?;
        if let Some(prefix) = prefix
            && let Some(first) = result.objects.first()
            && !first.location.prefix_matches(prefix)
        {
            // OpenDAL falls back to the literal request path on invalid UTF-8.
            let encode_for_read = !has_invalid_utf8_escape(prefix);
            result
                .extensions
                .insert(super::DecodedFileNames { encode_for_read });
        }
        for object in &mut result.objects {
            object.location = normalize_delimited_location(&object.location, prefix)?;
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
        let backend = crate::storage::backend::object_store::from_object_store(Arc::new(
            OpendalStore::new(operator),
        ));
        let mut config = crate::storage::BackendConfig::new(backend, "memory");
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
        let error = store.delete(&key).await.unwrap_err();
        if status == 403 {
            assert!(
                matches!(&error, object_store::Error::PermissionDenied { path, source }
                    if path == key.as_ref() && source.is::<crate::storage::DeletePermissionDenied>()),
                "{error:?}"
            );
        } else {
            assert!(
                matches!(&error, object_store::Error::Generic { source, .. }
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
        if !native && base.as_ref().contains("%2F") {
            // OpenDAL would decode the separator into a different key, so it refuses.
            let error = store.put(&report, b"monthly totals").await.unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("path parts containing `/` cannot be mapped"),
                "{error}"
            );
            return;
        }
        store.put(&report, b"monthly totals").await.unwrap();

        let prefix = (!base.as_ref().is_empty()).then_some(&base);
        let listed = store.list_with_delimiter(prefix).await.unwrap();
        assert_eq!(listed.objects.len(), 1);
        let selected = &listed.objects[0].location;

        assert_eq!(selected, &report, "listed location must reopen the report");
        assert_eq!(
            store
                .inner
                .get(selected)
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap(),
            &b"monthly totals"[..]
        );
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

    #[rstest]
    #[case::upper_case("tables/a%2Fb")]
    #[case::lower_case("tables/a%2fb")]
    #[tokio::test]
    async fn test_directory_operations_reject_encoded_slash(#[case] directory: &str) {
        let operator = Operator::new(Memory::default()).unwrap();
        operator.create_dir("tables/a/b/").await.unwrap();
        operator.write("tables/a/b/file", "data").await.unwrap();
        let store = OpendalStore::new(operator.clone());
        let directory = Path::parse(directory).unwrap();

        // Decoding the slash would list or delete the unrelated `tables/a/b/`.
        for error in [
            store.list(Some(&directory)).try_next().await.unwrap_err(),
            store
                .list_with_offset(Some(&directory), &directory)
                .try_next()
                .await
                .unwrap_err(),
            store.directory_view().delete(&directory).await.unwrap_err(),
        ] {
            assert!(
                matches!(error, object_store::Error::NotSupported { .. }),
                "{error:?}"
            );
            assert!(error.to_string().contains("encoded slash"), "{error}");
        }
        assert!(operator.exists("tables/a/b/").await.unwrap());
    }

    #[tokio::test]
    async fn test_recursive_list_returns_files_only() {
        let operator = Operator::new(Memory::default()).unwrap();
        operator.create_dir("dataset/empty/").await.unwrap();
        operator
            .write("dataset/data/part.lance", "data")
            .await
            .unwrap();
        let store = Storage {
            inner: crate::storage::backend::object_store::from_object_store(Arc::new(
                OpendalStore::new(operator),
            )),
            ..Storage::memory()
        };
        let dataset = crate::storage::Path::from("dataset");

        let listed = store
            .list(Some(&dataset))
            .map_ok(|meta| meta.location)
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(
            listed,
            [crate::storage::Path::from("dataset/data/part.lance")]
        );

        let delimited = store.list_with_delimiter(Some(&dataset)).await.unwrap();
        assert!(delimited.objects.is_empty());
        let mut prefixes = delimited.common_prefixes;
        prefixes.sort();
        assert_eq!(
            prefixes,
            [
                crate::storage::Path::from("dataset/data"),
                crate::storage::Path::from("dataset/empty")
            ]
        );
    }
}
