// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

#![cfg(feature = "aws")]

use std::collections::HashMap;
use std::sync::Arc;

use futures::StreamExt;
use lance_io::object_store::{
    ObjectStore, ObjectStoreParams, ReadDirOptions, StorageOptionsAccessor,
};
use lance_io::storage::{
    BackendWrapper, CopyOptions, Error as StorageError, GetOptions, GetResult, ListResult,
    MultipartUpload, ObjectMeta, PaginatedListOptions, PaginatedListResult, Path,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions, Result as StorageResult,
    StorageBackend,
};
use rstest::rstest;
use wiremock::matchers::{method, path, path_regex, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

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
        payload: PutPayload,
        opts: PutOptions,
    ) -> StorageResult<PutResult> {
        self.inner
            .put_opts(&self.prefixed(location), payload, opts)
            .await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> StorageResult<Box<dyn MultipartUpload>> {
        self.inner
            .put_multipart_opts(&self.prefixed(location), opts)
            .await
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> StorageResult<GetResult> {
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
    ) -> StorageResult<Vec<bytes::Bytes>> {
        self.inner
            .get_ranges(&self.prefixed(location), ranges)
            .await
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<'static, StorageResult<Path>>,
    ) -> futures::stream::BoxStream<'static, StorageResult<Path>> {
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
    ) -> futures::stream::BoxStream<'static, StorageResult<ObjectMeta>> {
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
    ) -> futures::stream::BoxStream<'static, StorageResult<ObjectMeta>> {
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

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StorageResult<ListResult> {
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
        _options: PaginatedListOptions,
    ) -> StorageResult<PaginatedListResult> {
        Err(StorageError::NotSupported {
            source: "PrefixBackend does not implement list_paginated".into(),
        })
    }

    async fn copy_opts(&self, from: &Path, to: &Path, opts: CopyOptions) -> StorageResult<()> {
        self.inner
            .copy_opts(&self.prefixed(from), &self.prefixed(to), opts)
            .await
    }

    async fn rename_opts(&self, from: &Path, to: &Path, opts: RenameOptions) -> StorageResult<()> {
        self.inner
            .rename_opts(&self.prefixed(from), &self.prefixed(to), opts)
            .await
    }
}

#[derive(Debug)]
struct PrefixWrapper(String);

impl BackendWrapper for PrefixWrapper {
    fn wrap(
        &self,
        _store_prefix: &str,
        original: Arc<dyn StorageBackend>,
    ) -> Arc<dyn StorageBackend> {
        Arc::new(PrefixBackend {
            inner: original,
            prefix: Path::parse(&self.0).unwrap(),
        })
    }
}

#[tokio::test]
async fn test_delimited_location_reopens_listed_key() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(query_param("prefix", "run~1/"))
        .and(query_param("delimiter", "/"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "<ListBucketResult><IsTruncated>false</IsTruncated>\
             <Contents><Key>run~1/July%20report.json</Key>\
             <LastModified>2026-07-01T00:00:00Z</LastModified><Size>1</Size>\
             </Contents></ListBucketResult>",
        ))
        .up_to_n_times(1)
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/bucket/run~1/July%2520report.json"))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(b"1".to_vec()))
        .expect(1)
        .mount(&server)
        .await;
    let (store, dir) = opendal_s3(&server).await;
    let listed = store.list_with_delimiter(Some(&dir)).await.unwrap();
    assert_eq!(listed.objects.len(), 1);
    assert_eq!(
        listed.objects[0].location,
        dir.join("July%20report.json"),
        "listed location must reopen the report"
    );
    let contents = store
        .read_one_all(&listed.objects[0].location)
        .await
        .unwrap();
    assert_eq!(contents.as_ref(), b"1");
}

#[rstest]
#[case::single(&["mount~1/part%23one"], "mount~1/part#one/")]
#[case::nested(&["mount~1", "part%23one"], "part#one/")]
#[tokio::test]
async fn test_mounted_page_resumes_after_directory_marker(
    #[case] mounts: &[&str],
    #[case] marker_token: &str,
) {
    let server = MockServer::start().await;
    let mut xml = String::from("<ListBucketResult><IsTruncated>false</IsTruncated>");
    for name in ["", "a", "b"] {
        xml.push_str(&format!(
            "<Contents><Key>mount~1/part#one/{name}</Key>\
             <LastModified>2026-07-01T00:00:00Z</LastModified><Size>0</Size></Contents>"
        ));
    }
    xml.push_str("</ListBucketResult>");
    Mock::given(method("GET"))
        .and(query_param("prefix", "mount~1/part#one/"))
        .and(query_param("delimiter", "/"))
        .respond_with(ResponseTemplate::new(200).set_body_string(xml))
        .expect(2)
        .mount(&server)
        .await;
    let (mounted, _) = opendal_s3_with_mounts(&server, mounts).await;
    let mut token = Some(marker_token.into());
    for expected in ["a", "b"] {
        let page = mounted
            .read_dir_page(
                Path::default(),
                ReadDirOptions {
                    page_token: token,
                    limit: Some(1),
                },
            )
            .await
            .unwrap();
        assert_eq!(page.result.objects.len(), 1);
        assert_eq!(page.result.objects[0].location.filename(), Some(expected));
        assert!(page.result.common_prefixes.is_empty());
        token = page.page_token;
    }
    assert!(token.is_none());
}

#[rstest]
#[case::single(&["mount~1/part%23one"])]
#[case::nested(&["mount~1", "part%23one"])]
#[tokio::test]
async fn test_mounted_pages_return_reopenable_locations(#[case] mounts: &[&str]) {
    let server = MockServer::start().await;
    let mut xml = String::from("<ListBucketResult><IsTruncated>false</IsTruncated>");
    for name in ["July%20report.json", "b.json"] {
        xml.push_str(&format!(
            "<Contents><Key>mount~1/part#one/{name}</Key>\
             <LastModified>2026-07-01T00:00:00Z</LastModified><Size>1</Size></Contents>"
        ));
    }
    xml.push_str("</ListBucketResult>");
    Mock::given(method("GET"))
        .and(query_param("prefix", "mount~1/part#one/"))
        .and(query_param("delimiter", "/"))
        .respond_with(ResponseTemplate::new(200).set_body_string(xml))
        .expect(2)
        .mount(&server)
        .await;
    let files = [
        ("July%20report.json", "July%2520report.json", "july"),
        ("b.json", "b.json", "b"),
    ];
    for (_, encoded, body) in files {
        Mock::given(method("GET"))
            .and(path_regex(format!("/{}$", encoded.replace('.', "\\."))))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(body.as_bytes().to_vec()))
            .expect(1)
            .mount(&server)
            .await;
    }
    let (mounted, _) = opendal_s3_with_mounts(&server, mounts).await;
    let mut token = None;
    for (name, _, body) in files {
        let page = mounted
            .read_dir_page(
                Path::default(),
                ReadDirOptions {
                    page_token: token,
                    limit: Some(1),
                },
            )
            .await
            .unwrap();
        assert_eq!(page.result.objects.len(), 1);
        let location = &page.result.objects[0].location;
        assert_eq!(location, &Path::default().join(name));
        let bytes = mounted.read_one_all(location).await.unwrap();
        assert_eq!(bytes.as_ref(), body.as_bytes());
        token = page.page_token;
    }
    assert!(token.is_none());
}

async fn opendal_s3(server: &MockServer) -> (Arc<ObjectStore>, Path) {
    opendal_s3_with_mounts(server, &[]).await
}

async fn opendal_s3_with_mounts(server: &MockServer, mounts: &[&str]) -> (Arc<ObjectStore>, Path) {
    let options = HashMap::from([
        ("use_opendal".into(), "true".into()),
        ("aws_endpoint".into(), server.uri()),
        ("aws_region".into(), "us-east-1".into()),
        ("aws_access_key_id".into(), "test".into()),
        ("aws_secret_access_key".into(), "test".into()),
        ("allow_http".into(), "true".into()),
    ]);
    let params = ObjectStoreParams {
        storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
            options,
        ))),
        backend_wrappers: mounts
            .iter()
            .map(|mount| Arc::new(PrefixWrapper((*mount).to_string())) as Arc<dyn BackendWrapper>)
            .collect(),
        ..Default::default()
    };
    ObjectStore::from_uri_and_params(Default::default(), "s3://bucket/run~1", &params)
        .await
        .unwrap()
}
