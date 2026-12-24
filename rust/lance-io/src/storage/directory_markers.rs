// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Adapt the native clients' files-only listings and directory-delete views.
//!
//! `object_store::Path` cannot retain a trailing slash. A separate store view
//! lets the ordinary store wrappers authorize and rewrite a directory path
//! before the transport restores its slash (and, on S3, signs the final key).

use std::fmt;

use http::Method;
#[cfg(feature = "aws")]
use http::header::AUTHORIZATION;
use lance_derive::async_trait;
use object_store::ClientOptions;
use object_store::client::{
    HttpClient, HttpConnector, HttpError, HttpErrorKind, HttpRequest, HttpResponse, HttpService,
};
use quick_xml::{Reader, Writer, events::Event};
use url::Url;

#[derive(Clone, Default)]
enum View {
    #[default]
    Files,
    Directories {
        #[cfg(feature = "aws")]
        credentials: Option<object_store::aws::AwsCredentialProvider>,
    },
}

impl fmt::Debug for View {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Files => "Files",
            Self::Directories { .. } => "Directories",
        })
    }
}

#[derive(Debug)]
pub(super) struct MarkerConnector<C> {
    inner: C,
    view: View,
}

impl<C> MarkerConnector<C> {
    pub(super) fn files(inner: C) -> Self {
        Self {
            inner,
            view: View::Files,
        }
    }

    #[cfg(feature = "aws")]
    pub(super) fn s3_directories(
        inner: C,
        credentials: object_store::aws::AwsCredentialProvider,
    ) -> Self {
        Self {
            inner,
            view: View::Directories {
                credentials: Some(credentials),
            },
        }
    }

    #[cfg(feature = "gcp")]
    pub(super) fn gcs_directories(inner: C) -> Self {
        Self {
            inner,
            view: View::Directories {
                #[cfg(feature = "aws")]
                credentials: None,
            },
        }
    }
}

impl<C: HttpConnector> HttpConnector for MarkerConnector<C> {
    fn connect(&self, options: &ClientOptions) -> object_store::Result<HttpClient> {
        Ok(HttpClient::new(MarkerService {
            inner: self.inner.connect(options)?,
            view: self.view.clone(),
        }))
    }
}

#[derive(Debug)]
struct MarkerService {
    inner: HttpClient,
    view: View,
}

fn http_error(error: impl std::error::Error + Send + Sync + 'static) -> HttpError {
    HttpError::new(HttpErrorKind::Unknown, error)
}

#[async_trait]
impl HttpService for MarkerService {
    async fn call(&self, mut request: HttpRequest) -> Result<HttpResponse, HttpError> {
        let mut url = Url::parse(&request.uri().to_string()).map_err(http_error)?;
        if let View::Directories { .. } = &self.view {
            // Directory views only expose deletion internally. In particular,
            // never rewrite uploads, object reads, or a bulk-delete body.
            if request.method() != Method::DELETE {
                return Err(http_error(std::io::Error::other(
                    "directory marker view requires a single-object DELETE",
                )));
            }
            url.set_path(&format!("{}/", url.path()));
            *request.uri_mut() = url.as_str().parse().map_err(http_error)?;
            #[cfg(feature = "aws")]
            if let View::Directories {
                credentials: Some(credentials),
            } = &self.view
                && let Some(authorization) = request.headers().get(AUTHORIZATION).cloned()
            {
                // Keep the native client's endpoint, region, signing service,
                // requester-pays headers, and refreshable credential provider.
                let authorization = authorization.to_str().map_err(http_error)?;
                let scope = authorization
                    .split("Credential=")
                    .nth(1)
                    .and_then(|value| value.split(',').next())
                    .ok_or_else(|| {
                        http_error(std::io::Error::other("missing S3 credential scope"))
                    })?;
                let parts: Vec<_> = scope.split('/').collect();
                let [_, _, region, service, _] = parts.as_slice() else {
                    return Err(http_error(std::io::Error::other(
                        "invalid S3 credential scope",
                    )));
                };
                let credential = credentials.get_credential().await.map_err(http_error)?;
                let authorizer =
                    object_store::aws::AwsAuthorizer::new(&credential, service, region);
                authorizer
                    .try_authorize(&mut request, None)
                    .map_err(http_error)?;
            }
        }
        let is_listing = matches!(self.view, View::Files)
            && request.method() == Method::GET
            && url
                .query_pairs()
                .any(|(key, value)| key == "list-type" && value == "2");
        let delete_body = if request.method() == Method::POST && url.query() == Some("delete") {
            Some(request.body().as_bytes().cloned().ok_or_else(|| {
                http_error(std::io::Error::other(
                    "expected a buffered DeleteObjects request",
                ))
            })?)
        } else {
            None
        };
        let response = self.inner.execute(request).await?;
        if let Some(request) = delete_body
            && response.status().is_success()
        {
            let (mut parts, body) = response.into_parts();
            let mut bytes = body.bytes().await?;
            if let Some(expanded) = validate_delete_result(&request, &bytes)
                .map_err(|error| HttpError::new_boxed(HttpErrorKind::Decode, error))?
            {
                parts.headers.remove(http::header::CONTENT_LENGTH);
                bytes = expanded.into();
            }
            return Ok(HttpResponse::from_parts(parts, bytes.into()));
        }
        if !is_listing || !response.status().is_success() {
            return Ok(response);
        }
        let (mut parts, body) = response.into_parts();
        let body = body.bytes().await?;
        let filtered = files_only_listing(&body)
            .map_err(|error| HttpError::new_boxed(HttpErrorKind::Unknown, error))?;
        parts.headers.remove(http::header::CONTENT_LENGTH);
        Ok(HttpResponse::from_parts(parts, filtered.into()))
    }
}

// The SDK infers success for keys omitted from a quiet response. Validate
// the entire document and its keys before letting it take that complement.
fn validate_delete_result(
    request: &[u8],
    body: &[u8],
) -> Result<Option<String>, Box<dyn std::error::Error + Send + Sync>> {
    #[derive(serde::Deserialize, serde::Serialize)]
    struct Key {
        #[serde(rename = "Key")]
        key: String,
    }
    #[derive(serde::Deserialize)]
    struct Delete {
        #[serde(rename = "Object")]
        objects: Vec<Key>,
        #[serde(rename = "Quiet", default)]
        quiet: bool,
    }
    #[derive(serde::Deserialize, serde::Serialize)]
    struct Failed {
        #[serde(rename = "Key")]
        key: String,
        #[serde(rename = "Code")]
        code: String,
        #[serde(rename = "Message", default)]
        message: String,
    }
    #[derive(serde::Deserialize, serde::Serialize)]
    enum Outcome {
        Deleted(Key),
        Error(Failed),
    }
    #[derive(serde::Deserialize, serde::Serialize)]
    #[serde(rename = "DeleteResult")]
    struct Response {
        #[serde(rename = "$value", default)]
        outcomes: Vec<Outcome>,
    }
    let request: Delete = quick_xml::de::from_reader(request)?;
    let mut remaining = std::collections::HashMap::new();
    for object in request.objects {
        *remaining.entry(object.key).or_insert(0usize) += 1;
    }
    let mut reader = Reader::from_reader(body);
    reader.config_mut().expand_empty_elements = true;
    let mut root = false;
    let mut depth = 0usize;
    loop {
        match reader.read_event()? {
            Event::Start(tag) => {
                if depth == 0 {
                    if root || tag.local_name().as_ref() != b"DeleteResult" {
                        return Err("invalid DeleteObjects response root".into());
                    }
                    root = true;
                }
                depth += 1;
            }
            Event::End(_) => depth = depth.checked_sub(1).ok_or("unexpected closing tag")?,
            Event::Text(text) if text.iter().all(u8::is_ascii_whitespace) => {}
            Event::Decl(_) if !root => {}
            Event::Comment(_) => {}
            Event::Eof if root && depth == 0 => break,
            Event::Eof => return Err("incomplete DeleteObjects response".into()),
            _ if depth <= 1 => return Err("unexpected DeleteObjects response content".into()),
            _ => {}
        }
    }
    let mut response: Response = quick_xml::de::from_reader(body)?;
    // Arrow requires at least one child in DeleteResult. A validated empty
    // quiet response acknowledges every requested key.
    if request.quiet && response.outcomes.is_empty() {
        let mut xml = String::from("<DeleteResult>");
        for key in remaining.keys() {
            xml.push_str("<Deleted><Key>");
            xml.push_str(&quick_xml::escape::escape(key.as_str()));
            xml.push_str("</Key></Deleted>");
        }
        xml.push_str("</DeleteResult>");
        return Ok(Some(xml));
    }
    for outcome in &response.outcomes {
        let key = match outcome {
            Outcome::Deleted(object) => &object.key,
            Outcome::Error(error) if !error.code.is_empty() => &error.key,
            Outcome::Error(_) => return Err("missing DeleteObjects error code".into()),
        };
        let count = remaining
            .get_mut(key)
            .ok_or("unrequested DeleteObjects key")?;
        *count = count
            .checked_sub(1)
            .ok_or("duplicate DeleteObjects outcome")?;
    }
    // Arrow assumes omitted keys succeeded. Preserve confirmed outcomes and
    // carry every missing acknowledgement through its per-key error channel.
    if !request.quiet && remaining.values().any(|count| *count != 0) {
        for (key, count) in remaining {
            for _ in 0..count {
                response.outcomes.push(Outcome::Error(Failed {
                    key: key.clone(),
                    code: "LanceMissingDeleteOutcome".into(),
                    message: "Missing DeleteObjects acknowledgement".into(),
                }));
            }
        }
        return Ok(Some(quick_xml::se::to_string(&response)?));
    }
    Ok(None)
}

/// Remove marker entries before the upstream parser erases their trailing slash.
/// Leave pagination tokens and common prefixes untouched, including empty pages.
fn files_only_listing(body: &[u8]) -> Result<Vec<u8>, Box<dyn std::error::Error + Send + Sync>> {
    #[derive(serde::Deserialize)]
    struct ListedKey {
        #[serde(rename = "Key")]
        key: String,
    }
    let mut reader = Reader::from_reader(body);
    let mut writer = Writer::new(Vec::with_capacity(body.len()));
    loop {
        match reader.read_event()? {
            Event::Start(start) if start.local_name().as_ref() == b"Contents" => {
                let mut contents = Writer::new(Vec::new());
                contents.write_event(Event::Start(start))?;
                loop {
                    let event = reader.read_event()?;
                    if matches!(event, Event::Eof) {
                        return Err("unterminated Contents in object listing".into());
                    }
                    let is_end = matches!(&event, Event::End(end) if end.local_name().as_ref() == b"Contents");
                    contents.write_event(event)?;
                    if is_end {
                        break;
                    }
                }
                let contents = contents.into_inner();
                let listed: ListedKey = quick_xml::de::from_reader(contents.as_slice())?;
                if !listed.key.ends_with('/') {
                    writer.get_mut().extend(contents);
                }
            }
            Event::Eof => return Ok(writer.into_inner()),
            event => writer.write_event(event)?,
        }
    }
}

#[cfg(all(test, feature = "aws", feature = "gcp"))]
mod tests {
    use std::collections::{BTreeSet, HashMap};
    use std::sync::{Arc, Mutex};

    use futures::TryStreamExt;
    use rstest::rstest;
    use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate, matchers::any};

    use super::*;
    use crate::storage::{BackendWrapper, ListOptions, Path, StorageBackend};
    use crate::storage::{Storage, StorageOptionsAccessor, StorageParams, StorageRegistry};
    use crate::utils::tracking_store::{IoStats, IoTrackingBackend};

    #[derive(Clone, Default)]
    struct MarkerBucket {
        keys: Arc<Mutex<BTreeSet<String>>>,
        deleted: Arc<Mutex<Vec<String>>>,
        gcs: bool,
    }

    impl Respond for MarkerBucket {
        fn respond(&self, request: &Request) -> ResponseTemplate {
            let mut keys = self.keys.lock().unwrap();
            if request.method == Method::GET {
                let query: HashMap<_, _> = request.url.query_pairs().into_owned().collect();
                let prefix = query.get("prefix").map_or("", String::as_str);
                let delimiter = query.get("delimiter").is_some_and(|value| value == "/");
                let mut entries = BTreeSet::new();
                for key in keys.iter().filter(|key| key.starts_with(prefix)) {
                    if delimiter && let Some((child, _)) = key[prefix.len()..].split_once('/') {
                        entries.insert((format!("{prefix}{child}/"), true));
                    } else {
                        entries.insert((key.clone(), false));
                    }
                }
                // Exercise pages containing only a marker and token preservation.
                let mut remaining = entries.into_iter().filter(|(key, _)| {
                    query
                        .get("continuation-token")
                        .or_else(|| query.get("marker"))
                        .or_else(|| query.get("pageToken"))
                        .or_else(|| query.get("start-after"))
                        .or_else(|| query.get("startOffset"))
                        .is_none_or(|token| key > token)
                });
                let page: Vec<_> = remaining.by_ref().take(2).collect();
                let truncated = remaining.next().is_some();
                if request.url.path().starts_with("/storage/v1/") {
                    let items: Vec<_> = page.iter().filter(|(_, directory)| !directory).map(|(key, _)| serde_json::json!({
                        "name": key, "size": "0", "etag": "test", "generation": "1", "updated": "2026-10-09T00:00:00Z"
                    })).collect();
                    let prefixes: Vec<_> = page
                        .iter()
                        .filter(|(_, directory)| *directory)
                        .map(|(key, _)| key)
                        .collect();
                    let mut response = serde_json::json!({"items": items, "prefixes": prefixes});
                    if truncated {
                        response["nextPageToken"] = serde_json::json!(page.last().unwrap().0);
                    }
                    return ResponseTemplate::new(200).set_body_json(response);
                }
                let mut xml = format!("<ListBucketResult><IsTruncated>{truncated}</IsTruncated>");
                for (key, directory) in &page {
                    let key = quick_xml::escape::escape(key);
                    if *directory {
                        xml.push_str(&format!(
                            "<CommonPrefixes><Prefix>{key}</Prefix></CommonPrefixes>"
                        ));
                    } else {
                        xml.push_str(&format!("<Contents><Key>{key}</Key><Size>0</Size><LastModified>2026-10-09T00:00:00Z</LastModified><ETag>\"test\"</ETag></Contents>"));
                    }
                }
                if truncated {
                    xml.push_str(&format!(
                        "<NextContinuationToken>{0}</NextContinuationToken><NextMarker>{0}</NextMarker>",
                        quick_xml::escape::escape(&page.last().unwrap().0)
                    ));
                }
                xml.push_str("</ListBucketResult>");
                return ResponseTemplate::new(200).set_body_string(xml);
            }
            if request.method == Method::DELETE {
                let path = opendal::raw::percent_decode_path(request.url.path());
                let key = path
                    .strip_prefix("/bucket/")
                    .or_else(|| path.strip_prefix("/storage/v1/b/bucket/o/"))
                    .unwrap()
                    .to_owned();
                self.deleted.lock().unwrap().push(key.clone());
                if !keys.remove(&key) && self.gcs {
                    return if request.url.path().starts_with("/storage/v1/") {
                        ResponseTemplate::new(404).set_body_json(
                            serde_json::json!({"error": {"code": 404, "message": "NoSuchKey"}}),
                        )
                    } else {
                        ResponseTemplate::new(404)
                            .set_body_string("<Error><Code>NoSuchKey</Code></Error>")
                    };
                }
                return ResponseTemplate::new(204);
            }
            panic!(
                "unexpected marker bucket request: {} {}",
                request.method, request.url
            );
        }
    }

    use crate::storage::test_utils::prefix::PrefixWrapper;
    #[derive(Debug, Default)]
    struct DirectoryRemovalTracker {
        stats: Arc<Mutex<IoStats>>,
    }

    impl BackendWrapper for DirectoryRemovalTracker {
        fn wrap(&self, _: &str, backend: Arc<dyn StorageBackend>) -> Arc<dyn StorageBackend> {
            Arc::new(IoTrackingBackend::new(backend, self.stats.clone()))
        }
    }

    #[rstest]
    #[case::s3("s3", false)]
    #[case::gcs("gs", true)]
    #[tokio::test]
    async fn test_cloud_directory_markers(
        #[case] scheme: &str,
        #[case] gcs: bool,
        #[values(false, true)] wrapped: bool,
        #[values(false, true)] use_opendal: bool,
    ) {
        let prefix = if wrapped { "tenant/" } else { "" };
        let bucket = MarkerBucket {
            keys: Arc::new(Mutex::new(
                [
                    "dataset/",
                    "dataset/data/",
                    "dataset/data/empty",
                    "dataset/empty/",
                    "dataset/empty/nested/",
                    "dataset/run & 1/",
                    "dataset/run & 1/empty",
                    "dataset-other/keep",
                    "dataset", // a distinct object sharing the root's name
                ]
                .map(|key| format!("{prefix}{key}"))
                .into(),
            )),
            gcs,
            ..Default::default()
        };
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(bucket.clone())
            .mount(&server)
            .await;
        let options = HashMap::from([
            ("use_opendal".to_owned(), use_opendal.to_string()),
            ("endpoint".to_owned(), server.uri()),
            ("access_key_id".to_owned(), "test-key".to_owned()),
            ("secret_access_key".to_owned(), "test-secret".to_owned()),
            ("region".to_owned(), "us-east-1".to_owned()),
            ("disable_config_load".to_owned(), "true".to_owned()),
            (
                "skip_signature".to_owned(),
                (gcs && use_opendal).to_string(),
            ),
            ("aws_disable_bulk_delete".to_owned(), "true".to_owned()),
            ("google_base_url".to_owned(), server.uri()),
            ("google_disable_bulk_delete".to_owned(), "true".to_owned()),
            ("google_storage_token".to_owned(), "test-token".to_owned()),
            ("allow_http".to_owned(), "true".to_owned()),
            ("client_max_retries".to_owned(), "0".to_owned()),
        ]);
        let directory_tracker = Arc::new(DirectoryRemovalTracker::default());
        let params = StorageParams {
            storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
                options,
            ))),
            backend_wrappers: if wrapped {
                vec![Arc::new(PrefixWrapper), directory_tracker.clone()]
            } else {
                Vec::new()
            },
            ..Default::default()
        };
        let (store, _) = Storage::from_uri_and_params(
            Arc::new(StorageRegistry::default()),
            &format!("{scheme}://bucket"),
            &params,
        )
        .await
        .unwrap();
        let files: Vec<_> = store
            .list(Some(&Path::from("dataset")))
            .map_ok(|meta| meta.location)
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            files,
            [
                Path::from("dataset/data/empty"),
                Path::parse("dataset/run & 1/empty").unwrap()
            ]
        );
        let files: Vec<_> = store
            .list_with_options(
                Some(&Path::from("dataset")),
                ListOptions::default().with_offset(Path::from("dataset/data/empty")),
            )
            .map_ok(|meta| meta.location)
            .try_collect()
            .await
            .unwrap();
        assert_eq!(files, [Path::parse("dataset/run & 1/empty").unwrap()]);
        store.remove_dir_all("dataset").await.unwrap();
        assert_eq!(
            *bucket.keys.lock().unwrap(),
            BTreeSet::from([
                format!("{prefix}dataset-other/keep"),
                format!("{prefix}dataset")
            ])
        );
        assert_eq!(
            bucket.deleted.lock().unwrap().last().unwrap(),
            &format!("{prefix}dataset/")
        );
        if wrapped {
            // Both the prefix rewrite and the directory-only tracking must run.
            assert_eq!(
                directory_tracker.stats.lock().unwrap().write_iops,
                bucket.deleted.lock().unwrap().len() as u64
            );
        }
        store.remove_dir_all("dataset").await.unwrap();
    }

    #[rstest]
    #[case::quiet("<DeleteResult/>", true)]
    #[case::failure(
        "<DeleteResult><Error><Key>a&amp;b</Key><Code>AccessDenied</Code></Error></DeleteResult>",
        true
    )]
    #[case::unexpected(
        "<DeleteResult><Deleted><Key>other</Key></Deleted></DeleteResult>",
        false
    )]
    #[case::unknown("<DeleteResult><Other/></DeleteResult>", false)]
    #[case::partial("<DeleteResult><Deleted><Key>a&amp;b</Key></Deleted>", false)]
    #[case::extra("<DeleteResult/><DeleteResult/>", false)]
    #[case::wrong_root("<Error/>", false)]
    fn quiet_delete_requires_a_complete_response(#[case] response: &str, #[case] valid: bool) {
        let request = b"<Delete><Object><Key>a&amp;b</Key></Object><Quiet>true</Quiet></Delete>";
        assert_eq!(
            validate_delete_result(request, response.as_bytes()).is_ok(),
            valid
        );
    }

    #[rstest]
    #[case::literal_slash("dir/")]
    #[case::character_reference("dir&#47;")]
    #[case::cdata("<![CDATA[dir/]]>")]
    fn test_marker_xml_keys(#[case] key: &str) {
        let xml = format!(
            "<ListBucketResult><Contents><Key>{key}</Key></Contents><Contents><Key>dir</Key></Contents><NextContinuationToken>dir/</NextContinuationToken></ListBucketResult>"
        );
        assert_eq!(
            String::from_utf8(files_only_listing(xml.as_bytes()).unwrap()).unwrap(),
            "<ListBucketResult><Contents><Key>dir</Key></Contents><NextContinuationToken>dir/</NextContinuationToken></ListBucketResult>"
        );
    }
}
