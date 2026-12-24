// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::storage::{ListEntry, ListMode};
use futures::stream;

pub(in crate::storage) fn page(
    result: sdk::ListResult,
    next_token: Option<String>,
) -> Result<ListPage> {
    let mut entries = Vec::with_capacity(result.objects.len() + result.common_prefixes.len());
    for object in result.objects {
        entries.push(ListEntry::Object {
            meta: metadata(object)?,
            raw_key: None,
        });
    }
    for prefix in result.common_prefixes {
        entries.push(ListEntry::Prefix {
            location: Path::parse(prefix.as_ref())?,
            raw_key: None,
        });
    }
    Ok(ListPage {
        entries,
        next_token,
    })
}

impl ObjectStoreBackend {
    pub(super) fn pages(&self, req: ListRequest) -> BoxStream<'static, Result<ListPage>> {
        if let Client::Paged(store) = &self.client
            && (req.limit.is_some() || req.page_token.is_some())
        {
            let store = store.clone();
            return stream::once(async move {
                let options = sdk::list::PaginatedListOptions {
                    offset: req.offset,
                    delimiter: (req.mode == ListMode::Children).then(|| "/".into()),
                    max_keys: req
                        .limit
                        .map(|n| usize::try_from(n.get()))
                        .transpose()
                        .map_err(|e| Error::InvalidInput {
                            source: Box::new(e),
                        })?,
                    page_token: req.page_token,
                    ..Default::default()
                };
                let result = store
                    .list_paginated(req.prefix.as_deref(), options)
                    .await
                    .map_err(from_error)?;
                page(result.result, result.page_token)
            })
            .boxed();
        }
        if req.page_token.is_some() || req.limit.is_some() {
            return stream::once(async { Err(unsupported("pagination")) }).boxed();
        }
        let prefix = match req
            .prefix
            .as_deref()
            .map(sdk::path::Path::parse)
            .transpose()
        {
            Ok(p) => p,
            Err(e) => {
                return stream::once(async move {
                    Err(Error::InvalidPath {
                        source: Box::new(e),
                    })
                })
                .boxed();
            }
        };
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
        let bridge = matches!(self.client, Client::Bridge(_));
        #[allow(unused_variables)]
        let raw_key = move |location: &Path| -> Option<String> {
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
            if bridge {
                return Some(opendal::raw::percent_decode_path(location.as_ref()));
            }
            None
        };
        if req.mode == ListMode::Children {
            let client: Arc<dyn ObjectStore> = match &self.client {
                Client::Plain(s) => s.clone(),
                Client::Local(s) => s.clone(),
                Client::Paged(s) => s.clone(),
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
                Client::Bridge(s) => s.clone(),
            };
            return stream::once(async move {
                let result = client
                    .list_with_delimiter(prefix.as_ref())
                    .await
                    .map_err(from_error)?;
                let mut page = page(result, None)?;
                for entry in &mut page.entries {
                    match entry {
                        ListEntry::Object { meta, raw_key: key } => *key = raw_key(&meta.location),
                        ListEntry::Prefix {
                            location,
                            raw_key: key,
                        } => *key = raw_key(location),
                    }
                }
                if let Some(offset) = req.offset {
                    page.entries.retain(|e| match e {
                        ListEntry::Object { meta, raw_key } => {
                            raw_key.as_deref().unwrap_or(meta.location.as_ref()) > offset.as_str()
                        }
                        ListEntry::Prefix { location, raw_key } => {
                            raw_key.as_deref().unwrap_or(location.as_ref()) > offset.as_str()
                        }
                    });
                }
                Ok(page)
            })
            .boxed();
        }
        let objects = match req.offset {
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
            // The offset is already a physical key. Encode it once for the
            // bridge's Path interface, which decodes even literal '%' escapes.
            Some(offset) if bridge => self
                .store()
                .list_with_offset(prefix.as_ref(), &sdk::path::Path::from(offset)),
            Some(offset) => match sdk::path::Path::parse(offset) {
                Ok(offset) => self.store().list_with_offset(prefix.as_ref(), &offset),
                Err(e) => {
                    return stream::once(async move {
                        Err(Error::InvalidPath {
                            source: Box::new(e),
                        })
                    })
                    .boxed();
                }
            },
            None => self.store().list(prefix.as_ref()),
        };
        objects
            .map(move |r| {
                let meta = metadata(r.map_err(from_error)?)?;
                let raw_key = raw_key(&meta.location);
                Ok(ListPage {
                    entries: vec![ListEntry::Object { meta, raw_key }],
                    next_token: None,
                })
            })
            .boxed()
    }
}
