// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use ::object_store::memory::InMemory;
use bytes::Bytes;

#[tokio::test]
async fn encoded_keys_guards_and_conditional_writes() {
    let store = from_object_store(Arc::new(InMemory::new()));
    let path = Path::parse("data/literal%2Fkey").unwrap();
    let tag = store
        .write(
            &path,
            [Bytes::from_static(b"ab"), Bytes::from_static(b"cd")]
                .into_iter()
                .collect(),
            WriteCondition::Create,
        )
        .await
        .unwrap()
        .unwrap();
    let result = store
        .read(
            &path,
            ReadOptions {
                span: ReadSpan::Range(1..3),
                guard: Some(ReadGuard::IfMatch(tag)),
                snapshot: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(result.meta.location, path);
    assert_eq!(result.range, 1..3);
    assert_eq!(result.bytes().await.unwrap().as_ref(), b"bc");
    assert!(matches!(
        store
            .stat(&Path::from("data/literal/key"), Default::default())
            .await,
        Err(Error::NotFound { .. })
    ));
    assert!(matches!(
        store.write(&path, "".into(), WriteCondition::Create).await,
        Err(Error::AlreadyExists { .. })
    ));
    assert!(matches!(
        store.writer(&path, WriteCondition::Create).await,
        Err(Error::NotSupported { .. })
    ));
    assert!(matches!(
        store
            .rename(&path, &Path::from("other"), WriteCondition::Overwrite)
            .await,
        Err(Error::NotSupported { .. })
    ));
    assert!(matches!(
        store
            .read(
                &path,
                ReadOptions {
                    guard: Some(ReadGuard::IfMatch("wrong".into())),
                    ..Default::default()
                }
            )
            .await,
        Err(Error::Precondition { .. })
    ));
}

#[tokio::test]
async fn local_conditional_publication_is_distinct_from_rename() {
    let directory = tempfile::tempdir().unwrap();
    let store = crate::storage::Storage::local();
    let from = Path::from_absolute_path(directory.path().join("stage")).unwrap();
    let to = Path::from_absolute_path(directory.path().join("target")).unwrap();
    store.put(&from, b"one").await.unwrap();
    assert!(matches!(
        store.rename_if_not_exists(&from, &to).await,
        Err(Error::NotSupported { .. })
    ));
    store.publish_staged_if_absent(&from, &to).await.unwrap();
    assert!(!store.exists(&from).await.unwrap());
    store.put(&from, b"two").await.unwrap();
    assert!(matches!(
        store.publish_staged_if_absent(&from, &to).await,
        Err(Error::AlreadyExists { .. })
    ));
    assert_eq!(store.read_one_all(&to).await.unwrap().as_ref(), b"one");
    store.rename(&from, &to).await.unwrap();
    assert_eq!(store.read_one_all(&to).await.unwrap().as_ref(), b"two");
}

#[rstest::rstest]
#[case::bounded(2, 7, Some(b"23456".as_slice()))]
#[case::short_read(8, 20, Some(b"89".as_slice()))]
#[case::empty(2, 2, None)]
#[case::reversed(7, 2, None)]
#[case::past_eof(10, 12, None)]
#[tokio::test]
async fn local_ranges(#[case] start: u64, #[case] end: u64, #[case] expected: Option<&[u8]>) {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(directory.path().join("file"), b"0123456789").unwrap();
    let backend = from_object_store(Arc::new(
        ::object_store::local::LocalFileSystem::new_with_prefix(directory.path()).unwrap(),
    ));
    let response = backend
        .read(
            &"file".into(),
            ReadOptions {
                span: ReadSpan::Range(start..end),
                ..Default::default()
            },
        )
        .await;
    let Some(expected) = expected else {
        assert!(
            matches!(response, Err(Error::InvalidRange { .. })),
            "{response:?}"
        );
        return;
    };
    let response = response.unwrap();
    assert_eq!(response.range, start..end.min(10));
    assert_eq!(response.bytes().await.unwrap().as_ref(), expected);
}

#[cfg(feature = "aws")]
fn s3(server: &wiremock::MockServer) -> ::object_store::aws::AmazonS3 {
    ::object_store::aws::AmazonS3Builder::new()
        .with_bucket_name("bucket")
        .with_region("us-east-1")
        .with_endpoint(server.uri())
        .with_allow_http(true)
        .with_skip_signature(true)
        .with_http_connector(crate::storage::directory_markers::MarkerConnector::files(
            ::object_store::client::ReqwestConnector::default(),
        ))
        .build()
        .unwrap()
}

#[cfg(feature = "aws")]
#[tokio::test]
async fn pagination_preserves_opaque_tokens_and_paths() {
    use crate::storage::{ListEntry, ListMode};
    use wiremock::{
        Mock, MockServer, ResponseTemplate,
        matchers::{method, query_param},
    };
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(query_param("prefix", "keys/%2F"))
        .and(query_param("continuation-token", "opaque+/=%2F"))
        .and(query_param("start-after", "keys/%2Fa"))
        .and(query_param("delimiter", "/"))
        .and(query_param("max-keys", "7"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "<ListBucketResult><IsTruncated>true</IsTruncated>\
             <CommonPrefixes><Prefix>keys/%2Fb/</Prefix></CommonPrefixes>\
             <NextContinuationToken>next+/=%2F</NextContinuationToken></ListBucketResult>",
        ))
        .expect(1)
        .mount(&server)
        .await;
    let backend = from_object_store_with_pagination(Arc::new(s3(&server)));
    let page = backend
        .list(ListRequest {
            prefix: Some("keys/%2F".into()),
            mode: ListMode::Children,
            offset: Some("keys/%2Fa".into()),
            page_token: Some("opaque+/=%2F".into()),
            limit: std::num::NonZeroU64::new(7),
        })
        .try_next()
        .await
        .unwrap()
        .unwrap();
    assert_eq!(page.next_token.as_deref(), Some("next+/=%2F"));
    assert!(
        matches!(page.entries.as_slice(), [ListEntry::Prefix { location, .. }] if location.as_ref()=="keys/%2Fb")
    );
}

#[cfg(feature = "aws")]
#[tokio::test]
async fn duplicate_deletes_keep_independent_outcomes() {
    use wiremock::{Mock, MockServer, ResponseTemplate, matchers::method};
    let server = MockServer::start().await;
    for (index, body) in [
        "<DeleteResult><Error><Key>x</Key><Code>AccessDenied</Code><Message>denied</Message></Error><Deleted><Key>y</Key></Deleted></DeleteResult>",
        "<DeleteResult><Deleted><Key>x</Key></Deleted></DeleteResult>",
    ]
    .into_iter()
    .enumerate()
    {
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_string(body))
            .with_priority(index as u8 + 1)
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;
    }
    let store = from_object_store(Arc::new(s3(&server)));
    let x = DeleteTarget::Object(Path::from("x"));
    let report = store
        .delete(&[x.clone(), DeleteTarget::Object(Path::from("y")), x])
        .await
        .unwrap();
    assert!(report.request_error.is_none(), "{report:?}");
    assert!(
        matches!(report.outcomes.as_slice(), [Err(Error::PermissionDenied{path,..}),Ok(()),Ok(())] if path=="x"),
        "{report:?}"
    );
}

#[cfg(feature = "aws")]
#[tokio::test]
async fn missing_delete_acknowledgement_fails_the_batch() {
    use wiremock::{Mock, MockServer, ResponseTemplate, matchers::method};
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_string("<DeleteResult><Deleted><Key>x</Key></Deleted></DeleteResult>"),
        )
        .expect(1)
        .mount(&server)
        .await;
    let store = from_object_store(Arc::new(s3(&server)));
    let report = store
        .delete(&["x", "y"].map(|key| DeleteTarget::Object(Path::from(key))))
        .await
        .unwrap();
    assert!(
        matches!(report.request_error, Some(Error::Io { .. })),
        "{report:?}"
    );
    assert!(
        matches!(report.outcomes.as_slice(),
            [Err(Error::OutcomeUnknown { path: x, .. }), Err(Error::OutcomeUnknown { path: y, .. })]
                if x == "x" && y == "y"),
        "{report:?}"
    );
}

#[tokio::test]
async fn writer_preserves_chunk_order_and_tail() {
    let store = from_object_store(Arc::new(InMemory::new()));
    let path = Path::from("multipart");
    let mut writer = store
        .writer(&path, WriteCondition::Overwrite)
        .await
        .unwrap();
    writer.write(Bytes::from_static(b"head")).await.unwrap();
    let size = crate::object_writer::initial_upload_size();
    writer.write(Bytes::from(vec![7; size])).await.unwrap();
    writer.write(Bytes::from_static(b"tail")).await.unwrap();
    writer.finish().await.unwrap();
    let bytes = store
        .read(&path, Default::default())
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    assert_eq!(&bytes[..4], b"head");
    assert_eq!(&bytes[size + 4..], b"tail");
    assert!(bytes[4..size + 4].iter().all(|v| *v == 7));
}
