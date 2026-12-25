// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::fmt::{Display, Formatter};
use std::sync::{Arc, Mutex};

use lance_core::Error;
use lance_io::storage::Storage;
use lance_io::storage::{
    Error as StorageError, Metadata, Path, PathPart, ReadOptions, ReadResponse,
    Result as StorageResult, StatOptions, StorageBackend, StorageWriter, WriteCondition,
    WritePayload,
};
use lance_io::utils::testing::TestBackendWrapper;
use lance_table::io::commit::ConditionalPutCommitHandler;
use rstest::rstest;

use super::{BranchLocation, Refs, base_tags_path, tag_path};

type RequestLog = Arc<Mutex<Vec<(&'static str, Path)>>>;

const ALL_THREE_SPELLINGS: &[(&str, u64)] =
    &[("é.json", 1), ("%C3%A9.json", 2), ("%25C3%25A9.json", 3)];
const DOUBLE_ESCAPED_ONLY: &[(&str, u64)] = &[("%25C3%25A9.json", 3)];
const RAW_AND_DOUBLE_ESCAPED: &[(&str, u64)] = &[("é.json", 1), ("%25C3%25A9.json", 3)];

/// Records attempted listing and read calls before forwarding them to storage.
#[derive(Debug)]
struct RecordingStore {
    inner: Arc<dyn StorageBackend>,
    deny_list: bool,
    log: RequestLog,
}

impl RecordingStore {
    fn record(&self, method: &'static str, path: &Path) {
        self.log.lock().unwrap().push((method, path.clone()));
    }
}

impl Display for RecordingStore {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "RecordingStore")
    }
}

#[lance_derive::async_trait]
impl StorageBackend for RecordingStore {
    fn capabilities(&self) -> lance_io::storage::Capabilities {
        lance_io::storage::Capabilities {
            cas: lance_io::storage::Cas::ContentETag,
            ..self.inner.capabilities()
        }
    }
    async fn write(
        &self,
        location: &Path,
        payload: WritePayload,
        options: WriteCondition,
    ) -> StorageResult<Option<String>> {
        self.inner.write(location, payload, options).await
    }
    async fn writer(
        &self,
        location: &Path,
        options: WriteCondition,
    ) -> StorageResult<Box<dyn StorageWriter>> {
        self.inner.writer(location, options).await
    }
    async fn stat(&self, location: &Path, options: StatOptions) -> StorageResult<Metadata> {
        let method = "head";
        self.record(method, location);
        self.inner.stat(location, options).await
    }
    async fn read(&self, location: &Path, options: ReadOptions) -> StorageResult<ReadResponse> {
        let method = "get_opts";
        self.record(method, location);
        self.inner.read(location, options).await
    }
    async fn delete(
        &self,
        targets: &[lance_io::storage::DeleteTarget],
    ) -> lance_io::storage::Result<lance_io::storage::DeleteReport> {
        self.inner.delete(targets).await
    }
    fn list(
        &self,
        req: lance_io::storage::ListRequest,
    ) -> futures::stream::BoxStream<'static, lance_io::storage::Result<lance_io::storage::ListPage>>
    {
        let prefix = req
            .prefix
            .as_deref()
            .and_then(|p| lance_io::storage::Path::parse(p).ok());
        let prefix = prefix.as_ref();
        let recorded = prefix.cloned().unwrap_or_default();
        let children = req.mode == lance_io::storage::ListMode::Children;
        self.record(
            if children {
                "list_with_delimiter"
            } else {
                "list"
            },
            &recorded,
        );
        if children && self.deny_list {
            return Box::pin(futures::stream::iter([Err(
                StorageError::PermissionDenied {
                    path: recorded.to_string(),
                    source: "tag LIST denied".into(),
                },
            )]));
        }
        self.inner.list(req)
    }
    async fn copy(&self, from: &Path, to: &Path, options: WriteCondition) -> StorageResult<()> {
        self.inner.copy(from, to, options).await
    }
    async fn rename(&self, from: &Path, to: &Path, options: WriteCondition) -> StorageResult<()> {
        self.inner.rename(from, to, options).await
    }
}

async fn fixture(deny_list: bool) -> (Arc<Storage>, Refs, Path, RequestLog) {
    let (seed_store, base) = Storage::from_uri("memory:///table").await.unwrap();
    let log: RequestLog = Arc::new(Mutex::new(Vec::new()));
    let mut wrapped = seed_store.as_ref().clone();
    let log_for_wrapper = log.clone();
    wrapped.apply_wrapper(&TestBackendWrapper::new(move |inner| {
        Arc::new(RecordingStore {
            inner,
            deny_list,
            log: log_for_wrapper.clone(),
        })
    }));
    let root = BranchLocation {
        path: base.clone(),
        uri: "memory:///table".into(),
        branch: None,
    };
    let refs = Refs::new(
        Arc::new(wrapped),
        Arc::new(ConditionalPutCommitHandler),
        root,
    );
    (seed_store, refs, base, log)
}

fn drain_log(log: &RequestLog) -> Vec<(&'static str, Path)> {
    std::mem::take(&mut *log.lock().unwrap())
}

async fn put_raw_tag(store: &Storage, base: &Path, filename: &str, version: u64) -> Path {
    let path = base_tags_path(base).join(PathPart::parse(filename).unwrap());
    let json = format!(r#"{{"version":{version},"manifestSize":12}}"#);
    store.put(&path, json.as_bytes()).await.unwrap();
    path
}

async fn seed_standard_tags(store: &Storage, base: &Path) -> Path {
    let dir = base_tags_path(base);
    put_raw_tag(store, base, "alpha.json", 1).await;
    let release_path = tag_path(base, "release");
    store
        .put(
            &release_path,
            br#"{"branch":"main","version":2,"manifestSize":12}"#,
        )
        .await
        .unwrap();
    put_raw_tag(store, base, "release2.json", 3).await;
    store
        .put(&dir.join(PathPart::parse("notes.txt").unwrap()), b"ignore")
        .await
        .unwrap();
    release_path
}

#[tokio::test]
async fn exact_hit_reads_only_matching_tag_body() {
    let (store, refs, base, log) = fixture(false).await;
    let release_path = seed_standard_tags(&store, &base).await;
    let dir = base_tags_path(&base);

    let result = refs.tags().list_by_name("release").await.unwrap();
    assert_eq!(result.len(), 1);
    let contents = &result["release"];
    assert_eq!(contents.version, 2);
    assert_eq!(contents.branch, None);
    assert_eq!(contents.manifest_size, 12);

    assert_eq!(
        drain_log(&log),
        vec![("list_with_delimiter", dir), ("get_opts", release_path),]
    );
}

#[rstest]
#[case::absent("absent")]
#[case::empty("")]
#[case::invalid_ref("bad/name")]
#[case::invalid_utf8_escape("%FF")]
#[case::unnecessary_escape("caf%65")]
#[case::wrong_case("Release")]
#[tokio::test]
async fn exact_miss_lists_without_reading_bodies(#[case] wanted: &str) {
    let (store, refs, base, log) = fixture(false).await;
    seed_standard_tags(&store, &base).await;
    let dir = base_tags_path(&base);

    let result = refs.tags().list_by_name(wanted).await.unwrap();
    assert!(result.is_empty());
    assert_eq!(drain_log(&log), vec![("list_with_delimiter", dir)]);
}

#[tokio::test]
async fn content_etag_cannot_protect_a_tag_snapshot() {
    let (store, refs, base, _) = fixture(false).await;
    seed_standard_tags(&store, &base).await;
    assert!(refs.tags().get("release").await.is_ok());
    assert!(matches!(
        refs.tags().observe("release").await,
        Err(Error::NotSupported { .. })
    ));
}

#[tokio::test]
async fn list_error_propagates_even_for_invalid_name() {
    let (_store, refs, base, log) = fixture(true).await;
    let dir = base_tags_path(&base);

    let err = refs.tags().list_by_name("bad/name").await.unwrap_err();
    assert!(matches!(&err, Error::IO { .. }), "{err}");
    assert!(err.to_string().contains("tag LIST denied"), "{err}");
    assert_eq!(drain_log(&log), vec![("list_with_delimiter", dir)]);
}

#[tokio::test]
async fn zero_limit_fetch_page_skips_storage() {
    let (_store, refs, _base, log) = fixture(true).await;

    let (page, next) = refs.tags().fetch_page(None, Some(0)).await.unwrap();
    assert!(page.is_empty());
    assert!(next.is_none());
    assert!(drain_log(&log).is_empty());
}

#[rstest]
#[case::canonical_wins_decoded_key(ALL_THREE_SPELLINGS, "é", Some(("%C3%A9.json", 2)))]
#[case::raw_keeps_once_escaped_alias(ALL_THREE_SPELLINGS, "%C3%A9", Some(("é.json", 1)))]
#[case::double_escaped_keeps_alias(ALL_THREE_SPELLINGS, "%25C3%25A9", Some(("%25C3%25A9.json", 3)))]
#[case::sole_raw_uses_decoded_key(&[("é.json", 1)], "é", Some(("é.json", 1)))]
#[case::sole_double_escaped_uses_decoded_key(DOUBLE_ESCAPED_ONLY, "é", Some(("%25C3%25A9.json", 3)))]
#[case::sole_double_escaped_misses_raw_stem(DOUBLE_ESCAPED_ONLY, "%25C3%25A9", None)]
#[case::no_canonical_keeps_both_aliases(RAW_AND_DOUBLE_ESCAPED, "é", None)]
#[tokio::test]
async fn collision_aliases_match_full_listing_and_read_selected_location(
    #[case] records: &[(&str, u64)],
    #[case] wanted: &str,
    #[case] expected: Option<(&str, u64)>,
) {
    let (store, refs, base, log) = fixture(false).await;
    let dir = base_tags_path(&base);
    for &(filename, version) in records {
        put_raw_tag(&store, &base, filename, version).await;
    }

    let tags = refs.tags();
    let full = tags.list().await.unwrap();
    drain_log(&log);

    let result = tags.list_by_name(wanted).await.unwrap();
    match expected {
        Some((filename, version)) => {
            assert_eq!(result.len(), 1);
            assert_eq!(result[wanted].version, version);
            assert_eq!(
                serde_json::to_value(&result[wanted]).unwrap(),
                serde_json::to_value(&full[wanted]).unwrap()
            );
            let expected_path = dir.clone().join(PathPart::parse(filename).unwrap());
            assert_eq!(
                drain_log(&log),
                vec![("list_with_delimiter", dir), ("get_opts", expected_path),]
            );
        }
        None => {
            assert!(!full.contains_key(wanted));
            assert!(result.is_empty());
            assert_eq!(drain_log(&log), vec![("list_with_delimiter", dir)]);
        }
    }
}

#[tokio::test]
async fn unrelated_corrupt_body_is_ignored_but_exact_request_fails() {
    let (store, refs, base, log) = fixture(false).await;
    let dir = base_tags_path(&base);
    let release_path = put_raw_tag(&store, &base, "release.json", 1).await;
    let broken_path = dir.clone().join(PathPart::parse("broken.json").unwrap());
    store.put(&broken_path, b"\xff").await.unwrap();

    let tags = refs.tags();
    assert!(tags.list().await.is_err());
    drain_log(&log);

    let hit = tags.list_by_name("release").await.unwrap();
    assert_eq!(hit.len(), 1);
    assert_eq!(hit["release"].version, 1);
    assert_eq!(
        drain_log(&log),
        vec![
            ("list_with_delimiter", dir.clone()),
            ("get_opts", release_path),
        ]
    );

    let err = tags.list_by_name("broken").await.unwrap_err();
    assert!(
        matches!(&err, Error::CorruptFile { path, .. } if path == broken_path.as_ref()),
        "{err}"
    );
    assert!(err.to_string().contains(broken_path.as_ref()), "{err}");
    assert_eq!(
        drain_log(&log),
        vec![("list_with_delimiter", dir), ("get_opts", broken_path),]
    );
}

#[tokio::test]
async fn malformed_listed_filename_still_fails_filtered_list() {
    let (store, refs, base, log) = fixture(false).await;
    let dir = base_tags_path(&base);
    put_raw_tag(&store, &base, "release.json", 1).await;
    put_raw_tag(&store, &base, "caf%65.json", 2).await;

    let err = refs.tags().list_by_name("release").await.unwrap_err();
    assert!(matches!(&err, Error::InvalidRef { .. }), "{err}");
    assert!(err.to_string().contains("caf%65.json"), "{err}");
    assert_eq!(drain_log(&log), vec![("list_with_delimiter", dir)]);
}
