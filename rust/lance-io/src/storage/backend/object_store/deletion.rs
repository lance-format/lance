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
                    objects.push((index, to_path(path)?));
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
            let mut pending = std::collections::HashMap::new();
            for (index, key) in unsubmitted {
                let std::collections::hash_map::Entry::Vacant(slot) = pending.entry(key.as_ref())
                else {
                    break;
                };
                slot.insert(*index);
            }
            let (objects, rest) = unsubmitted.split_at(pending.len());
            unsubmitted = rest;
            let keys = objects
                .iter()
                .map(|(_, p)| Ok(p.clone()))
                .collect::<Vec<_>>();
            let mut results = self.store().delete_stream(stream::iter(keys).boxed());
            // Some providers reorder results and some return just one error
            // for an entire request. Never infer success from a missing item.
            let mut position = 0;
            while let Some(result) = results.next().await {
                let expected = objects.get(position).map(|(_, key)| key.as_ref());
                position += 1;
                let (key, outcome) = match result {
                    Ok(key) => (key.to_string(), Ok(())),
                    Err(e) => {
                        // LocalFileSystem returns one result per input, in order.
                        // Its errors contain absolute OS paths, not object keys.
                        if matches!(self.client, Client::Local(_))
                            && let Some(key) = expected
                            && let Some(index) = pending.remove(key)
                        {
                            let mut error = at_path(e, key);
                            if let Error::NotFound { path, .. } = &mut error {
                                *path = key.to_owned();
                            }
                            outcomes[index] = Err(error);
                            continue;
                        }
                        // The SDK keeps batch order, but its private per-key
                        // error types only expose the key and code via Display.
                        if let Some(key) = expected
                            && let sdk::Error::Generic { source, .. } = &e
                            && let Some(code) = delete_code(&source.to_string(), key)
                            && let Some(index) = pending.remove(key)
                        {
                            let path = key.to_owned();
                            let source = Box::new(e);
                            let error = match code.as_str() {
                                "LanceMissingDeleteOutcome" => {
                                    Error::OutcomeUnknown { path, source }
                                }
                                "AccessDenied" | "403" => Error::PermissionDenied {
                                    path: path.clone(),
                                    source,
                                },
                                "NoSuchKey" | "404" => Error::NotFound {
                                    path: path.clone(),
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
                            };
                            outcomes[index] = Err(error);
                            continue;
                        }
                        // A failed DeleteObjects request carries the joined keys
                        // as its path, even for a one-key batch. Only a decoded
                        // per-key outcome can confirm that an object is absent.
                        let request_failed = conversions::response(&e).is_some();
                        let err = at_path(
                            e,
                            if objects.len() == 1 {
                                objects[0].1.as_ref()
                            } else {
                                ""
                            },
                        );
                        match &err {
                            Error::NotFound { path, .. } | Error::PermissionDenied { path, .. }
                                if !request_failed && pending.contains_key(path.as_str()) =>
                            {
                                (path.clone(), Err(err))
                            }
                            _ => {
                                request_error.get_or_insert(err);
                                continue;
                            }
                        }
                    }
                };
                if let Some(index) = pending.remove(key.as_str()) {
                    outcomes[index] = outcome;
                } else {
                    request_error.get_or_insert(Error::Io {
                        status: None,
                        retryable: false,
                        source: format!("unexpected deletion result for {key}").into(),
                    });
                }
            }
        }
        Ok(DeleteReport {
            outcomes,
            request_error,
        })
    }
}

// Arrow 0.14 keeps the S3 and Azure per-key error types private. Only
// accept their complete display format for the expected input position.
fn delete_code(message: &str, key: &str) -> Option<String> {
    let detail = message
        .strip_prefix("DeleteObjects request failed for key ")
        .or_else(|| message.strip_prefix("Bulk delete request failed for key "))?;
    let (_, code) = detail
        .strip_prefix(key)?
        .strip_prefix(": ")?
        .rsplit_once(" (code: ")?;
    Some(code.strip_suffix(')')?.to_owned())
}
