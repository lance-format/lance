// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use bytes::Bytes;
use futures::TryStreamExt;
#[cfg(feature = "aws")]
use opendal::ErrorKind;
use opendal::services::Memory;
use rstest::rstest;
#[cfg(feature = "aws")]
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{header, method, path, query_param},
};

use super::*;
use crate::storage::{Error, ListEntry, ReadSpan, Storage};

#[rstest]
#[case::upper_case("data/a%2Fb")]
#[case::lower_case("data/a%2fb")]
fn opendal_path_rejects_encoded_slash(#[case] path: &str) {
    let path = Path::parse(path).unwrap();
    let error = key(&path).unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }));
    assert!(error.to_string().contains("encoded slash"));
}

#[rstest]
#[case::nested("data/a/b", "data/a/b")]
#[case::literal_percent("data/a%252Fb", "data/a%2Fb")]
#[case::reserved("data/a%23b", "data/a#b")]
#[case::invalid_utf8("data/a%FF", "data/a%FF")]
fn opendal_path_decodes_supported_keys(#[case] path: &str, #[case] expected: &str) {
    assert_eq!(key(&Path::parse(path).unwrap()).unwrap(), expected);
}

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
fn s3(server: &MockServer, retries: usize) -> OpendalBackend {
    let service = opendal::services::S3::default()
        .bucket("test-bucket")
        .region("us-east-1")
        .endpoint(&server.uri())
        .disable_config_load()
        .disable_ec2_metadata()
        .skip_signature();
    crate::storage::providers::opendal::finish_opendal_store(
        Operator::new(service).unwrap(),
        retries,
    )
}

#[cfg(feature = "aws")]
#[rstest]
#[case::unchanged("\"A\"", true)]
#[case::changed("\"B\"", false)]
#[tokio::test]
async fn guarded_snapshot_validates_the_returned_etag(
    #[case] response_tag: &'static str,
    #[case] unchanged: bool,
) {
    let server = MockServer::start().await;
    for verb in ["GET", "HEAD"] {
        Mock::given(method(verb))
            .and(header("if-match", "\"A\""))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("etag", response_tag)
                    .set_body_string("data"),
            )
            .expect(1)
            .mount(&server)
            .await;
    }
    let backend = s3(&server, 2);
    let key = Path::from("guarded");
    let guard = Some(crate::storage::ReadGuard::IfMatch("\"A\"".into()));
    let stat = backend
        .stat(
            &key,
            StatOptions {
                guard: guard.clone(),
                ..Default::default()
            },
        )
        .await;
    let read = backend
        .read(
            &key,
            ReadOptions {
                guard: guard.clone(),
                snapshot: true,
                ..Default::default()
            },
        )
        .await;
    if unchanged {
        assert_eq!(stat.unwrap().e_tag.as_deref(), Some("\"A\""));
        let read = read.unwrap();
        assert_eq!(read.resume, guard);
        assert_eq!(read.bytes().await.unwrap(), "data");
    } else {
        assert!(matches!(stat, Err(Error::Precondition { .. })), "{stat:?}");
        assert!(matches!(read, Err(Error::Precondition { .. })), "{read:?}");
    }
}

#[cfg(feature = "aws")]
#[tokio::test]
async fn snapshot_rejects_weak_etag_before_streaming() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("etag", "W/\"same\"")
                .set_body_string("data"),
        )
        .expect(1)
        .mount(&server)
        .await;
    let options = ReadOptions {
        snapshot: true,
        ..Default::default()
    };
    let error = s3(&server, 1)
        .read(&Path::from("file"), options)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::Precondition { .. }), "{error}");
    assert!(error.to_string().contains("weak ETag"));
}

#[cfg(feature = "aws")]
#[tokio::test]
async fn mixed_delete_keeps_marker_and_duplicate_indices() {
    let server = MockServer::start().await;
    Mock::given(method("DELETE"))
        .and(path("/test-bucket/data"))
        .respond_with(ResponseTemplate::new(204))
        .expect(2)
        .mount(&server)
        .await;
    Mock::given(method("DELETE"))
        .and(path("/test-bucket/data/"))
        .respond_with(
            ResponseTemplate::new(403).set_body_string("<Error><Code>AccessDenied</Code></Error>"),
        )
        .expect(1)
        .mount(&server)
        .await;
    let key = Path::from("data");
    let report = s3(&server, 3)
        .delete(&[
            DeleteTarget::Object(key.clone()),
            DeleteTarget::DirectoryMarker(key.clone()),
            DeleteTarget::Object(key),
        ])
        .await
        .unwrap();
    assert!(report.request_error.is_none());
    assert!(
        matches!(
            report.outcomes.as_slice(),
            [Ok(()), Err(Error::PermissionDenied { .. }), Ok(())]
        ),
        "{:?}",
        report.outcomes
    );
}

#[cfg(any(
    feature = "aws",
    feature = "oss",
    feature = "tencent",
    feature = "tos",
    feature = "gcp",
    feature = "azure"
))]
#[rstest]
#[cfg_attr(feature = "aws", case::s3(Operator::new(
    opendal::services::S3::default().bucket("test-bucket")
        .region("us-east-1")
        .skip_signature()
        .disable_config_load()
        .disable_ec2_metadata()
).unwrap()))]
#[cfg_attr(feature = "oss", case::oss(Operator::new(
    opendal::services::Oss::default().bucket("test-bucket")
        .endpoint("https://oss-cn-hangzhou.aliyuncs.com")
        .skip_signature()
).unwrap()))]
#[cfg_attr(feature = "tencent", case::cos(Operator::new(
    opendal::services::Cos::default().bucket("test-bucket")
        .endpoint("https://cos.ap-beijing.myqcloud.com")
        .disable_config_load()
        .secret_id("dummy")
        .secret_key("dummy")
).unwrap()))]
#[cfg_attr(feature = "tos", case::tos(Operator::new(
    opendal::services::Tos::default().bucket("test-bucket")
        .endpoint("https://tos-cn-beijing.volces.com")
        .region("cn-beijing")
        .skip_signature()
).unwrap()))]
#[cfg_attr(feature = "gcp", case::gcs(Operator::new(
    opendal::services::Gcs::default().bucket("test-bucket")
        .disable_config_load()
        .disable_vm_metadata()
        .skip_signature()
).unwrap()))]
#[cfg_attr(feature = "azure", case::azblob(Operator::new(
    opendal::services::Azblob::default().container("test")
        .account_name("test")
        .endpoint("https://example.com")
        .skip_signature()
).unwrap()))]
#[tokio::test]
async fn streaming_part_sizes(#[case] op: Operator, #[values(false, true)] constant: bool) {
    use crate::object_writer::{
        INITIAL_UPLOAD_STEP, max_upload_parallelism, upload_memory_bound_bytes,
    };
    use opendal::{Buffer, HttpBody, HttpTransport, HttpTransporter};
    use std::sync::Mutex;

    #[derive(Clone, Debug)]
    struct CountParts {
        sizes: Arc<Mutex<Vec<usize>>>,
        tos: bool,
    }

    impl HttpTransport for CountParts {
        async fn fetch(
            &self,
            req: http::Request<Buffer>,
        ) -> opendal::Result<http::Response<HttpBody>> {
            let query = req.uri().query().unwrap_or_default();
            let body = match *req.method() {
                http::Method::POST if query.contains("uploads") => {
                    if self.tos {
                        r#"{"UploadId":"id"}"#
                    } else {
                        "<InitiateMultipartUploadResult><UploadId>id</UploadId></InitiateMultipartUploadResult>"
                    }
                }
                http::Method::PUT if query.contains("comp=blocklist") => "",
                http::Method::PUT => {
                    self.sizes.lock().unwrap().push(req.body().len());
                    ""
                }
                http::Method::POST if self.tos => r#"{"ETag":"final"}"#,
                http::Method::POST => {
                    "<CompleteMultipartUploadResult><ETag>final</ETag></CompleteMultipartUploadResult>"
                }
                _ => panic!("unexpected request: {}", req.uri()),
            };
            Ok(http::Response::builder()
                .header("etag", "\"part\"")
                .body(HttpBody::new(
                    futures::stream::iter([Ok(Buffer::from(body))]),
                    Some(body.len() as u64),
                ))
                .unwrap())
        }
    }

    let scheme = op.info().scheme();
    let counter = CountParts {
        sizes: Default::default(),
        tos: scheme == "tos",
    };
    let ctx = op
        .base_context()
        .with_http_transport(HttpTransporter::new(counter.clone()));
    let backend = OpendalBackend::new(op.with_context(ctx)).with_constant_parts(constant);
    // GCS conditional uploads use resumable writes instead of XML multipart.
    let condition = match scheme {
        "cos" | "gcs" => WriteCondition::Overwrite,
        _ => WriteCondition::Create,
    };
    let mut writer = backend
        .writer(&Path::from("file"), condition)
        .await
        .unwrap();
    // Reuse one allocation. Count actual HTTP bodies without sending them.
    let chunk = Bytes::from(vec![0; INITIAL_UPLOAD_STEP]);
    let total = if constant {
        104 * INITIAL_UPLOAD_STEP as u64 + 4
    } else {
        52_u64 << 30
    };
    for _ in 0..total / chunk.len() as u64 {
        writer.write(chunk.clone()).await.unwrap();
    }
    let tail = (total % chunk.len() as u64) as usize;
    writer.write(chunk.slice(..tail)).await.unwrap();
    writer.finish().await.unwrap();
    let sizes = counter.sizes.lock().unwrap();
    assert_eq!(sizes.iter().map(|&n| n as u64).sum::<u64>(), total);
    let largest = *sizes.iter().max().unwrap() as u64;
    assert_eq!(
        upload_memory_bound_bytes(total, constant),
        largest * (max_upload_parallelism() as u64 + 2)
    );
    if constant {
        assert_eq!(
            sizes.iter().filter(|&&n| n == INITIAL_UPLOAD_STEP).count(),
            104
        );
        assert!(sizes.contains(&4));
    } else {
        assert!(sizes.len() < 2_000, "{} parts", sizes.len());
        assert!(sizes.iter().any(|&n| n > INITIAL_UPLOAD_STEP));
    }
}

#[test]
fn streaming_schedule_covers_five_tib() {
    use crate::object_writer::streaming_part_size;
    assert!(
        (0..100)
            .map(|tier| 100 * streaming_part_size(tier) as u64)
            .sum::<u64>()
            > 5 << 40
    );
}

#[cfg(feature = "aws")]
#[rstest]
#[case::part_failed(true)]
#[case::completion_unknown(false)]
#[tokio::test]
async fn multipart_copy_aborts_only_before_completion(#[case] fail_part: bool) {
    let server = MockServer::start().await;
    Mock::given(method("HEAD"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-length", "5368709121")
                .insert_header("etag", "\"src\""),
        )
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(query_param("uploads", ""))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "<InitiateMultipartUploadResult><UploadId>id</UploadId></InitiateMultipartUploadResult>"))
        .expect(1)
        .mount(&server).await;
    Mock::given(method("PUT"))
        .and(query_param("uploadId", "id"))
        .respond_with(if fail_part {
            ResponseTemplate::new(503)
        } else {
            ResponseTemplate::new(200)
                .set_body_string("<CopyPartResult><ETag>&quot;part&quot;</ETag></CopyPartResult>")
        })
        .expect(if fail_part { 1 } else { 2 })
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(query_param("uploadId", "id"))
        .respond_with(
            ResponseTemplate::new(503)
                .set_body_string("<Error><Code>ServiceUnavailable</Code></Error>"),
        )
        .expect(u64::from(!fail_part))
        .mount(&server)
        .await;
    Mock::given(method("DELETE"))
        .respond_with(ResponseTemplate::new(204))
        .expect(u64::from(fail_part))
        .mount(&server)
        .await;

    let error = s3(&server, 0)
        .copy(
            &Path::from("src"),
            &Path::from("dst"),
            WriteCondition::Create,
        )
        .await
        .unwrap_err();
    if fail_part {
        assert!(matches!(error, Error::Io { .. }), "{error:?}");
    } else {
        assert!(matches!(error, Error::OutcomeUnknown { .. }), "{error:?}");
    }
}

#[cfg(feature = "aws")]
#[rstest]
#[case::empty_segment("db/a//b")]
#[case::trailing_space("db/a/b ")]
#[tokio::test]
async fn listing_rejects_keys_that_alias_another_object(#[case] raw: &str) {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(ResponseTemplate::new(200).set_body_string(format!(
            "<ListBucketResult><IsTruncated>false</IsTruncated>\
             <Contents><Key>{raw}</Key><LastModified>2026-07-01T00:00:00Z</LastModified><Size>1</Size></Contents>\
             <Contents><Key>db/a/b</Key><LastModified>2026-07-01T00:00:00Z</LastModified><Size>2</Size></Contents>\
             </ListBucketResult>"
        )))
        .expect(1)
        .mount(&server).await;
    let mut pages = s3(&server, 0).list(ListRequest {
        prefix: Some("db".into()),
        ..Default::default()
    });
    let error = pages.try_next().await.unwrap_err();
    assert!(matches!(error, Error::InvalidPath { .. }), "{error:?}");
    assert!(error.to_string().contains(raw), "{error}");
    assert_eq!(server.received_requests().await.unwrap().len(), 1);
}

#[cfg(feature = "aws")]
#[tokio::test]
async fn copy_create_checks_destination_and_never_emulates_rename() {
    let server = MockServer::start().await;
    Mock::given(method("HEAD"))
        .and(path("/test-bucket/src"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-length", "4")
                .insert_header("etag", "\"src\""),
        )
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("PUT"))
        .and(path("/test-bucket/dst"))
        .and(header("if-none-match", "*"))
        .respond_with(
            ResponseTemplate::new(412)
                .set_body_string("<Error><Code>PreconditionFailed</Code></Error>"),
        )
        .expect(1)
        .mount(&server)
        .await;
    let backend = s3(&server, 2);
    let from = Path::from("src");
    let to = Path::from("dst");
    let result = backend.copy(&from, &to, WriteCondition::Create).await;
    assert!(
        matches!(result, Err(Error::AlreadyExists { .. })),
        "{result:?}"
    );
    assert!(matches!(
        backend.rename(&from, &to, WriteCondition::Overwrite).await,
        Err(Error::NotSupported { .. })
    ));
    assert_eq!(server.received_requests().await.unwrap().len(), 2);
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
    let backend = s3(&server, 3);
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
    assert_eq!(
        response.resume,
        Some(crate::storage::ReadGuard::IfMatch("\"A\"".into()))
    );
    assert_eq!(response.meta.e_tag.as_deref(), Some("\"A\""));
    assert_eq!(response.bytes().await.unwrap().as_ref(), &[b'A'; 100]);
    assert_eq!(server.received_requests().await.unwrap().len(), 1);
}

#[cfg(feature = "aws")]
#[rstest]
#[case::persistent(403, "AccessDenied", 3)]
#[case::permanent(403, "AccessDenied", 0)]
#[case::missing(404, "NoSuchKey", 0)]
#[case::temporary(503, "ServiceUnavailable", 0)]
#[tokio::test]
async fn opendal_delete_preserves_service_errors(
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
    let store = s3(&server, max_retries);
    let key = Path::parse("data/a%20b.blob").unwrap();
    let report = store.delete(&[DeleteTarget::Object(key)]).await.unwrap();
    let error = report.outcomes.into_iter().next().unwrap().unwrap_err();
    assert_eq!(server.received_requests().await.unwrap().len(), 1);
    if status == 404 {
        assert!(matches!(error, Error::NotFound { .. }), "{error:?}");
    } else if status == 403 {
        assert!(
            matches!(&error, crate::storage::Error::PermissionDenied { .. }),
            "{error:?}"
        );
    } else {
        assert!(
            matches!(&error, crate::storage::Error::OutcomeUnknown { source, .. }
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
#[case::literal_separator("tables/run%25252F%25252Fone/t.lance")]
#[case::invalid_utf8_escape("tables/%25FF")]
#[case::root("")]
#[tokio::test]
async fn test_delimited_location_reopens_listed_key(#[case] base_url: &str) {
    let store = Storage::opendal_memory_for_test();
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

#[rstest]
#[case::punctuation("db/#x", "db/$")]
#[case::unicode("db/z", "db/é")]
#[tokio::test]
async fn raw_listing_offset_preserves_physical_key_order(#[case] offset: &str, #[case] next: &str) {
    let operator = Operator::new(Memory::default()).unwrap();
    for key in [offset, next] {
        operator.write(key, key.to_owned()).await.unwrap();
    }
    let backend = OpendalBackend::new(operator);
    let mut pages = backend.list(ListRequest {
        prefix: Some("db".into()),
        offset: Some(offset.into()),
        ..Default::default()
    });
    let page = pages.try_next().await.unwrap().unwrap();
    let [ListEntry::Object { meta, raw_key }] = page.entries.as_slice() else {
        panic!("expected one object")
    };
    assert_eq!(raw_key.as_deref(), Some(next));
    assert_eq!(
        backend
            .read(&meta.location, Default::default())
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap(),
        next
    );
    assert!(pages.try_next().await.unwrap().is_none());
}

#[rstest]
#[case::raw_reserved_character("tables/run~1/t.lance")]
#[case::literal_percent_escape("tables/run%25231/t.lance")]
#[case::invalid_utf8_escape("tables/%25FF")]
#[tokio::test]
async fn test_list_preserves_request_path_spelling(#[case] base_url: &str) {
    let store = Storage::opendal_memory_for_test();
    let base = Path::from_url_path(base_url).unwrap();
    let direct_location = base.clone().join("manifest.lance");
    let nested_location = base.clone().join("data").join("a%2Fb");
    for location in [&direct_location, &nested_location] {
        store.put(location, b"data").await.unwrap();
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
            store.read_one_all(location).await.unwrap(),
            Bytes::from_static(b"data")
        );
    }

    let listed_after_nested = store
        .list_with_options(
            Some(&base),
            crate::storage::ListOptions::default().with_offset(nested_location),
        )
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

#[tokio::test]
async fn writer_stages_in_order_and_checks_create_on_close() {
    let backend = OpendalBackend::new(Operator::new(Memory::default()).unwrap());
    let path = Path::from("staged");
    let mut first = backend.writer(&path, WriteCondition::Create).await.unwrap();
    let mut second = backend.writer(&path, WriteCondition::Create).await.unwrap();
    first.write(Bytes::from_static(b"abc")).await.unwrap();
    second.write(Bytes::from_static(b"loser")).await.unwrap();
    first.write(Bytes::from_static(b"def")).await.unwrap();
    assert!(matches!(
        backend.stat(&path, Default::default()).await,
        Err(Error::NotFound { .. })
    ));
    first.finish().await.unwrap();
    assert!(matches!(
        second.finish().await,
        Err(Error::AlreadyExists { .. })
    ));
    let mut aborted = backend
        .writer(&path, WriteCondition::Overwrite)
        .await
        .unwrap();
    aborted.write(Bytes::from_static(b"discard")).await.unwrap();
    aborted.abort().await.unwrap();
    assert_eq!(
        backend
            .read(&path, Default::default())
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap(),
        "abcdef"
    );
}

#[rstest]
#[case::crossing(ReadSpan::Range(2..10), Some("cd"))]
#[case::bounded(ReadSpan::Range(1..3), Some("bc"))]
#[case::suffix(ReadSpan::Suffix(2), Some("cd"))]
#[case::long_suffix(ReadSpan::Suffix(9), Some("abcd"))]
#[case::zero_suffix(ReadSpan::Suffix(0), None)]
#[case::empty(ReadSpan::Range(1..1), None)]
#[case::inverted(ReadSpan::Range(std::ops::Range{start:2,end:1}), None)]
#[case::eof(ReadSpan::Range(4..9), None)]
#[case::past(ReadSpan::Range(5..u64::MAX), None)]
#[tokio::test]
async fn read_spans(#[case] span: ReadSpan, #[case] expected: Option<&str>) {
    let op = Operator::new(Memory::default()).unwrap();
    op.write("file", "abcd").await.unwrap();
    let result = OpendalBackend::new(op)
        .read(
            &Path::from("file"),
            ReadOptions {
                span,
                snapshot: true,
                ..Default::default()
            },
        )
        .await;
    if let Some(expected) = expected {
        let response = result.unwrap();
        assert_eq!(response.meta.size, 4);
        assert_eq!(response.resume, None);
        assert_eq!(response.bytes().await.unwrap(), expected);
    } else {
        assert!(
            matches!(result, Err(Error::InvalidRange { .. })),
            "{result:?}"
        );
    }
}
