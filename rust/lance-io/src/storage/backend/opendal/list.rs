// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use futures::{
    StreamExt, TryStreamExt,
    stream::{self, BoxStream},
};
use opendal::Lister;

use super::{
    OpendalBackend,
    errors::{from_error, unsupported},
    key,
};
use crate::storage::{Error, ListEntry, ListMode, ListPage, ListRequest, Path, Result};

struct Listing {
    backend: OpendalBackend,
    lister: Lister,
    requested: Path,
    prefix: String,
    literal: bool,
    recursive: bool,
    offset: Option<String>,
}

impl OpendalBackend {
    pub(super) fn list_entries(&self, req: ListRequest) -> BoxStream<'static, Result<ListPage>> {
        stream::once(Listing::open(self.clone(), req))
            .map_ok(|listing| stream::try_unfold(listing, Listing::next_page))
            .try_flatten()
            .boxed()
    }
}

impl Listing {
    async fn open(backend: OpendalBackend, req: ListRequest) -> Result<Self> {
        if req.page_token.is_some() || req.limit.is_some() {
            return Err(unsupported(
                "OpenDAL does not support explicit listing pages",
            ));
        }
        let requested = Path::parse(req.prefix.as_deref().unwrap_or_default())?;
        let mut prefix = key(&requested)?;
        if !prefix.is_empty() {
            prefix.push('/');
        }
        let recursive = req.mode == ListMode::Recursive;
        let mut listing = backend.reader.lister_with(&prefix).recursive(recursive);
        // The offset already has the service's spelling. A delimited
        // start-after can discard the common prefix containing the cursor.
        if recursive
            && backend.caps.ordered_list
            && backend.reader.info().capability().list_with_start_after
            && let Some(offset) = &req.offset
            && offset.starts_with(&prefix)
        {
            listing = listing.start_after(offset);
        }
        let lister = listing.await.map_err(|e| from_error(e, &requested))?;
        let literal = matches!(
            Path::from_url_path(&requested),
            Err(crate::storage::path::Error::NonUnicode { .. })
        );
        Ok(Self {
            backend,
            lister,
            requested,
            prefix,
            literal,
            recursive,
            offset: req.offset,
        })
    }

    async fn next_page(mut self) -> Result<Option<(ListPage, Self)>> {
        while let Some(entry) = self
            .lister
            .try_next()
            .await
            .map_err(|e| from_error(e, &self.requested))?
        {
            let raw = entry.path();
            let Some(suffix) = raw.strip_prefix(&self.prefix) else {
                continue;
            };
            if (self.recursive && entry.metadata().is_dir())
                || self.offset.as_deref().is_some_and(|offset| raw <= offset)
            {
                continue;
            }
            // A non-UTF8 escape makes OpenDAL treat the entire path
            // literally, including the listed suffix.
            let suffix = if self.literal {
                Path::parse(suffix)?
            } else {
                Path::from(suffix)
            };
            let mut location = self.requested.clone();
            location.extend(suffix.parts());
            // Reopening a listed location must target the same physical key,
            // even after OpenDAL trims whitespace and collapses repeated '/'.
            let mut encoded = key(&location)?;
            if entry.metadata().is_dir() {
                encoded.push('/');
            }
            if opendal::raw::normalize_path(&encoded) != raw {
                return Err(Error::InvalidPath {
                    source: format!("OpenDAL cannot represent listed key {raw:?} losslessly")
                        .into(),
                });
            }
            // ListRetryStream requires an explicit physical cursor even
            // when the logical and physical key happen to match.
            let raw_key = (self.recursive || raw != location.as_ref()).then(|| raw.to_owned());
            let entry = if entry.metadata().is_dir() {
                ListEntry::Prefix { location, raw_key }
            } else {
                // HF tree and stat both request expanded PathInfo. Stat cannot
                // supply a missing commit date and may see a different revision.
                let operator = &self.backend.reader;
                let stat;
                let metadata = if entry.metadata().last_modified().is_none()
                    && !matches!(operator.info().scheme(), "hf" | "huggingface")
                {
                    stat = operator
                        .stat(raw)
                        .await
                        .map_err(|e| from_error(e, &location))?;
                    &stat
                } else {
                    entry.metadata()
                };
                ListEntry::Object {
                    meta: self.backend.metadata(location, metadata),
                    raw_key,
                }
            };
            return Ok(Some((
                ListPage {
                    entries: vec![entry],
                    next_token: None,
                },
                self,
            )));
        }
        Ok(None)
    }
}
