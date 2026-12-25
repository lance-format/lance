// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

#![cfg(feature = "aws")]

use std::collections::HashMap;
use std::sync::Arc;

use futures::StreamExt;
use lance_io::storage::{
    BackendWrapper, Metadata, Path, ReadOptions, ReadResponse, Result as StorageResult,
    StatOptions, StorageBackend, StorageWriter, WriteCondition, WritePayload,
};
use lance_io::storage::{ReadDirOptions, Storage, StorageOptionsAccessor, StorageParams};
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
    fn capabilities(&self) -> lance_io::storage::Capabilities {
        self.inner.capabilities()
    }
    async fn write(
        &self,
        location: &Path,
        payload: WritePayload,
        opts: WriteCondition,
    ) -> StorageResult<Option<String>> {
        self.inner
            .write(&self.prefixed(location), payload, opts)
            .await
    }
    async fn writer(
        &self,
        location: &Path,
        opts: WriteCondition,
    ) -> StorageResult<Box<dyn StorageWriter>> {
        self.inner.writer(&self.prefixed(location), opts).await
    }
    async fn stat(&self, location: &Path, options: StatOptions) -> StorageResult<Metadata> {
        let mut result = self.inner.stat(&self.prefixed(location), options).await?;
        result.location = self.strip(&result.location);
        Ok(result)
    }
    async fn read(&self, location: &Path, options: ReadOptions) -> StorageResult<ReadResponse> {
        let mut result = self.inner.read(&self.prefixed(location), options).await?;
        result.meta.location = self.strip(&result.meta.location);
        Ok(result)
    }
    async fn delete(
        &self,
        targets: &[lance_io::storage::DeleteTarget],
    ) -> lance_io::storage::Result<lance_io::storage::DeleteReport> {
        use lance_io::storage::DeleteTarget;
        let targets = targets
            .iter()
            .map(|t| match t {
                DeleteTarget::Object(p) => DeleteTarget::Object(self.prefixed(p)),
                DeleteTarget::DirectoryMarker(p) => DeleteTarget::DirectoryMarker(self.prefixed(p)),
            })
            .collect::<Vec<_>>();
        self.inner.delete(&targets).await
    }
    fn list(
        &self,
        req: lance_io::storage::ListRequest,
    ) -> futures::stream::BoxStream<'static, lance_io::storage::Result<lance_io::storage::ListPage>>
    {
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
                            lance_io::storage::ListEntry::Object { meta, .. } => &mut meta.location,
                            lance_io::storage::ListEntry::Prefix { location, .. } => location,
                        };
                        *location = location.prefix_match(&prefix).unwrap().collect();
                    }
                    page
                })
            })
            .boxed()
    }
    async fn copy(&self, from: &Path, to: &Path, opts: WriteCondition) -> StorageResult<()> {
        self.inner
            .copy(&self.prefixed(from), &self.prefixed(to), opts)
            .await
    }
    async fn rename(&self, from: &Path, to: &Path, opts: WriteCondition) -> StorageResult<()> {
        self.inner
            .rename(&self.prefixed(from), &self.prefixed(to), opts)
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

#[tokio::test]
async fn directory_child_token_must_advance_past_same_named_parent() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(query_param("prefix", "run~1/a/"))
        .and(query_param("delimiter", "/"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "<ListBucketResult><IsTruncated>false</IsTruncated>\
             <Contents><Key>run~1/a/</Key>\
             <LastModified>2026-07-01T00:00:00Z</LastModified><Size>0</Size></Contents>\
             <CommonPrefixes><Prefix>run~1/a/a/</Prefix></CommonPrefixes>\
             <CommonPrefixes><Prefix>run~1/a/b/</Prefix></CommonPrefixes></ListBucketResult>",
        ))
        .mount(&server)
        .await;
    let (store, root) = opendal_s3(&server).await;
    let dir = root.join("a");
    let mut page_token = None;
    for (name, next) in [("a", Some("a/")), ("b", None)] {
        let page = store
            .read_dir_page(
                dir.clone(),
                ReadDirOptions {
                    limit: Some(1),
                    page_token,
                },
            )
            .await
            .unwrap();
        assert_eq!(page.result.common_prefixes, [dir.clone().join(name)]);
        assert!(page.result.objects.is_empty());
        assert_eq!(page.page_token.as_deref(), next);
        page_token = page.page_token;
    }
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

async fn opendal_s3(server: &MockServer) -> (Arc<Storage>, Path) {
    opendal_s3_with_mounts(server, &[]).await
}

async fn opendal_s3_with_mounts(server: &MockServer, mounts: &[&str]) -> (Arc<Storage>, Path) {
    let options = HashMap::from([
        ("use_opendal".into(), "true".into()),
        ("aws_endpoint".into(), server.uri()),
        ("aws_region".into(), "us-east-1".into()),
        ("aws_access_key_id".into(), "test".into()),
        ("aws_secret_access_key".into(), "test".into()),
        ("allow_http".into(), "true".into()),
    ]);
    let params = StorageParams {
        storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
            options,
        ))),
        backend_wrappers: mounts
            .iter()
            .map(|mount| Arc::new(PrefixWrapper((*mount).to_string())) as Arc<dyn BackendWrapper>)
            .collect(),
        ..Default::default()
    };
    Storage::from_uri_and_params(Default::default(), "s3://bucket/run~1", &params)
        .await
        .unwrap()
}
