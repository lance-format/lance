// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use futures::{StreamExt, TryStreamExt, stream, stream::BoxStream};

/// Immediate children collected for directory-oriented callers.
#[derive(Debug, Default)]
pub struct ListResult {
    pub objects: Vec<Metadata>,
    pub common_prefixes: Vec<Path>,
}

/// Directory page with an opaque continuation token.
#[derive(Debug)]
pub struct PaginatedListResult {
    pub result: ListResult,
    pub page_token: Option<String>,
}

impl From<ListPage> for PaginatedListResult {
    fn from(page: ListPage) -> Self {
        let mut result = ListResult::default();
        for entry in page.entries {
            match entry {
                ListEntry::Object { meta, .. } => result.objects.push(meta),
                ListEntry::Prefix { location, .. } => result.common_prefixes.push(location),
            }
        }
        Self {
            result,
            page_token: page.next_token,
        }
    }
}

#[cfg(test)]
pub fn objects(
    store: &(impl StorageBackend + ?Sized),
    prefix: Option<&Path>,
    offset: Option<&Path>,
) -> BoxStream<'static, Result<Metadata>> {
    keyed_objects(store, prefix, offset.map(ToString::to_string))
        .map_ok(|(meta, _)| meta)
        .boxed()
}

pub(super) type KeyedObjects = BoxStream<'static, Result<(Metadata, Option<String>)>>;

pub(super) fn keyed_objects(
    store: &(impl StorageBackend + ?Sized),
    prefix: Option<&Path>,
    offset: Option<String>,
) -> KeyedObjects {
    store
        .list(ListRequest {
            prefix: prefix.map(ToString::to_string),
            offset,
            ..Default::default()
        })
        .map_ok(|page| {
            stream::iter(page.entries.into_iter().filter_map(|entry| match entry {
                ListEntry::Object { meta, raw_key } => Some(Ok((meta, raw_key))),
                ListEntry::Prefix { .. } => None,
            }))
        })
        .try_flatten()
        .boxed()
}

pub(super) async fn children(
    store: &dyn StorageBackend,
    prefix: Option<&Path>,
) -> Result<ListResult> {
    let mut stream = store.list(ListRequest {
        prefix: prefix.map(ToString::to_string),
        mode: ListMode::Children,
        ..Default::default()
    });
    let mut result = ListResult::default();
    while let Some(page) = stream.try_next().await? {
        let page = PaginatedListResult::from(page);
        result.objects.extend(page.result.objects);
        result.common_prefixes.extend(page.result.common_prefixes);
    }
    Ok(result)
}

pub(super) async fn delete_one(store: &dyn StorageBackend, target: DeleteTarget) -> Result<()> {
    let report = store.delete(&[target]).await?;
    if let Some(error) = report.request_error {
        return Err(error);
    }
    if report.outcomes.len() != 1 {
        return Err(invalid_input("expected exactly one deletion result"));
    }
    report
        .outcomes
        .into_iter()
        .next()
        .ok_or_else(|| invalid_input("missing deletion result"))?
}

pub(super) fn delete_objects(
    store: Arc<dyn StorageBackend>,
    locations: BoxStream<'static, Result<Path>>,
) -> BoxStream<'static, Result<Path>> {
    let batch = store.capabilities().max_delete_batch.map_or(1, |n| n.get());
    locations
        .ready_chunks(batch)
        .map(move |items| {
            let store = store.clone();
            async move {
                let mut targets = Vec::with_capacity(items.len());
                let mut output = Vec::with_capacity(items.len());
                for item in items {
                    match item {
                        Ok(path) => targets.push(DeleteTarget::Object(path)),
                        Err(e) => output.push(Err(e)),
                    }
                }
                if !targets.is_empty() {
                    match store.delete(&targets).await {
                        Ok(report) => {
                            if let Some(error) = report.request_error {
                                output.push(Err(error))
                            }
                            if report.outcomes.len() != targets.len() {
                                output.push(Err(invalid_input(
                                    "incorrect number of deletion results",
                                )));
                            } else {
                                for (target, outcome) in targets.into_iter().zip(report.outcomes) {
                                    if let DeleteTarget::Object(path) = target {
                                        output.push(outcome.map(|_| path));
                                    }
                                }
                            }
                        }
                        Err(e) => output.push(Err(e)),
                    }
                }
                stream::iter(output)
            }
        })
        .buffered(20)
        .flatten()
        .boxed()
}
