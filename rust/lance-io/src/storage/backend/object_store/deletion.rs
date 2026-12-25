// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use futures::stream;

impl ObjectStoreBackend {
    pub(super) async fn remove(&self, targets: &[DeleteTarget]) -> Result<DeleteReport> {
        let mut outcomes = Vec::with_capacity(targets.len());
        let mut objects = Vec::with_capacity(targets.len());
        let mut request_error = None;
        for (index, target) in targets.iter().enumerate() {
            match target {
                DeleteTarget::DirectoryMarker(path) => {
                    let key = to_path(path)?;
                    let result = match &self.client {
                        #[cfg(any(
                            feature = "aws",
                            feature = "azure",
                            feature = "gcp",
                            feature = "huggingface",
                            feature = "oss",
                            feature = "goosefs",
                            feature = "tos",
                            feature = "tencent"
                        ))]
                        Client::Bridge(store) => store.delete_marker(&key).await,
                        _ => match &self.marker_client {
                            Some(client) => {
                                sdk::ObjectStoreExt::delete(client.as_ref(), &key).await
                            }
                            None => return Err(unsupported("directory marker deletion")),
                        },
                    };
                    outcomes.push(result.map_err(|e| publication(e, path)));
                }
                DeleteTarget::Object(path) => {
                    objects.push((index, path));
                    outcomes.push(Err(Error::OutcomeUnknown {
                        path: path.to_string(),
                        source: "no deletion result returned".into(),
                    }));
                }
            }
        }
        // The SDK identifies per-key errors by the first matching path.
        // Separate repeated keys so one outcome cannot mask another.
        let mut unsubmitted = objects.as_slice();
        while !unsubmitted.is_empty() {
            let mut seen = std::collections::HashSet::new();
            let mut keys = Vec::new();
            for &(_, path) in unsubmitted {
                if !seen.insert(path) {
                    break;
                }
                keys.push(Ok(to_path(path)?));
            }
            let (objects, rest) = unsubmitted.split_at(keys.len());
            unsubmitted = rest;
            let mut results = self.store().delete_stream(stream::iter(keys).boxed());
            // Results are ordered, but one error may cover an entire SDK batch.
            // After such an error the remaining positions are unknown.
            let mut expected = objects.iter();
            while let Some(result) = results.next().await {
                let Some(&(index, key)) = expected.next() else {
                    request_error.get_or_insert(Error::Io {
                        status: None,
                        retryable: false,
                        source: "unexpected extra deletion result".into(),
                    });
                    break;
                };
                let key = key.as_ref();
                outcomes[index] = match result {
                    Ok(path) if path.as_ref() == key => Ok(()),
                    Ok(path) => {
                        request_error.get_or_insert(Error::Io {
                            status: None,
                            retryable: false,
                            source: format!("expected deletion result for {key}, got {path}")
                                .into(),
                        });
                        break;
                    }
                    // LocalFileSystem reports absolute paths for missing files.
                    Err(error) if matches!(self.client, Client::Local(_)) => {
                        let mut error = at_path(error, key);
                        if let Error::NotFound { path, .. } = &mut error {
                            *path = key.to_owned();
                        }
                        Err(error)
                    }
                    Err(error) => {
                        if let sdk::Error::Generic { source, .. } = &error
                            && let Some(code) = delete_code(&source.to_string(), key)
                        {
                            outcomes[index] = Err(per_key_error(key, code, error));
                            continue;
                        }

                        // HTTP errors can name the joined keys, even for a single key.
                        let response = conversions::response(&error);
                        let request_failed = response.is_some();
                        let path = if objects.len() == 1 { key } else { "" };
                        let error = conversions::with_response(error, path, response);
                        if !request_failed
                            && let Error::NotFound { path, .. }
                            | Error::PermissionDenied { path, .. } = &error
                            && path == key
                        {
                            Err(error)
                        } else {
                            request_error.get_or_insert(error);
                            break;
                        }
                    }
                };
            }
        }
        Ok(DeleteReport {
            outcomes,
            request_error,
        })
    }
}

fn per_key_error(key: &str, code: &str, error: sdk::Error) -> Error {
    let source = Box::new(error);
    match code {
        "AccessDenied" | "403" => Error::PermissionDenied {
            path: key.into(),
            source,
        },
        "NoSuchKey" | "404" => Error::NotFound {
            path: key.into(),
            source,
        },
        "429" | "SlowDown" | "slowdown" => Error::RateLimited {
            retryable: true,
            retry_after: None,
            source,
        },
        _ => Error::Io {
            retryable: code == "503",
            status: code.parse().ok(),
            source,
        },
    }
}

// Arrow 0.14 keeps the S3 and Azure per-key error types private. Only
// accept their complete display format for the expected input position.
fn delete_code<'a>(message: &'a str, key: &str) -> Option<&'a str> {
    let detail = message
        .strip_prefix("DeleteObjects request failed for key ")
        .or_else(|| message.strip_prefix("Bulk delete request failed for key "))?;
    let (_, code) = detail
        .strip_prefix(key)?
        .strip_prefix(": ")?
        .rsplit_once(" (code: ")?;
    code.strip_suffix(')')
}
