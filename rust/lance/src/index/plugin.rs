// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Runs indices that implement the [`lance_index_api`] traits.
//!
//! Prototype. A plugin answers for the rows one segment covers. Everything else
//! stays here, once for all index types: which segments and fragments a query
//! reads, deleted and stale rows, the scan of unindexed rows, and the merge.
//!
//! Plugins are off unless a [`Session`](crate::session::Session) carries them,
//! see [`Session::with_index_plugins`](crate::session::Session::with_index_plugins).

use std::collections::HashMap;
use std::sync::Arc;

use lance_core::{Error, Result};
use lance_index_api::{
    Error as PluginError, IndexPlugin, IndexSegment, OpenContext, QueryIndex, RowMask, RowSet,
    SegmentMeta,
};
use lance_select::{RowAddrMask, RowAddrSelection, RowAddrTreeMap, RowSetOps};
use lance_table::format::IndexMetadata;

use crate::Dataset;
use crate::index::DatasetIndexExt;
use crate::index::scalar::fetch_index_details;

pub mod build;
mod files;
mod filter;
mod fts;
#[doc(hidden)]
pub mod ivf_rq;
mod rank;

use files::{DatasetFiles, OpenSegment, OpenSegmentKey, SessionCache};
pub(crate) use filter::{PluginQueryParser, PluginScalarIndex, push_down};
pub(crate) use rank::PluginRankExec;

/// The index plugins a session may use, by the type URL of the segments they
/// read.
///
/// ```
/// # use std::sync::Arc;
/// # use lance::index::plugin::IndexPluginRegistry;
/// # use lance_index_api::IndexPlugin;
/// # fn example(plugin: Arc<dyn IndexPlugin>) -> lance::Result<()> {
/// let registry = IndexPluginRegistry::default().with_plugin(plugin)?;
/// let session = lance::session::Session::default().with_index_plugins(Arc::new(registry));
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Default)]
pub struct IndexPluginRegistry {
    plugins: HashMap<String, Arc<dyn IndexPlugin>>,
}

impl std::fmt::Debug for IndexPluginRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_set().entries(self.plugins.keys()).finish()
    }
}

impl IndexPluginRegistry {
    /// Add a plugin. Two plugins for one type URL is an error, because which one
    /// answers a query would depend on the order they were added in.
    pub fn with_plugin(mut self, plugin: Arc<dyn IndexPlugin>) -> Result<Self> {
        let descriptor = plugin.descriptor();
        for format in &descriptor.formats {
            let previous = self.plugins.insert(format.type_url.clone(), plugin.clone());
            if let Some(previous) = previous {
                return Err(Error::invalid_input(format!(
                    "index plugins '{}' and '{}' both read segments of type {}",
                    previous.descriptor().name,
                    descriptor.name,
                    format.type_url
                )));
            }
        }
        Ok(self)
    }

    /// The plugin that reads `type_url`, if there is one.
    pub fn get(&self, type_url: &str) -> Option<&Arc<dyn IndexPlugin>> {
        self.plugins.get(type_url)
    }

    /// The plugin with this name, if there is one.
    pub fn get_by_name(&self, name: &str) -> Option<&Arc<dyn IndexPlugin>> {
        self.plugins
            .values()
            .find(|plugin| plugin.descriptor().name == name)
    }
}

/// A plugin that can read every segment of one logical index.
#[derive(Clone)]
pub(crate) struct PluginIndex {
    pub plugin: Arc<dyn IndexPlugin>,
    /// The segments, in listing order.
    pub segments: Vec<(IndexMetadata, SegmentMeta)>,
}

impl PluginIndex {
    /// Find the plugin for the logical index named `name`.
    ///
    /// The whole name is decided at once: a query is planned once and then sent
    /// to every segment, so a plugin that reads only some of them reads none.
    pub async fn resolve(dataset: &Dataset, column: &str, name: &str) -> Result<Option<Self>> {
        let Some(registry) = dataset.session.index_plugins() else {
            return Ok(None);
        };
        // Translating the rows of compacted fragments is left to Lance's own
        // readers, which do it while they load.
        if crate::index::loading::frag_reuse_cache_scope(dataset)
            .await
            .is_some()
        {
            return Ok(None);
        }
        let mut plugin: Option<&Arc<dyn IndexPlugin>> = None;
        let mut segments = Vec::new();
        for index in dataset.load_indices_by_name(name).await? {
            if !index.local_fragment_aliases.is_empty() {
                return Ok(None);
            }
            let details = fetch_index_details(dataset, column, &index).await?;
            let Ok(version) = u32::try_from(index.index_version) else {
                return Ok(None);
            };
            let segment = SegmentMeta {
                type_url: details.type_url.clone(),
                details: details.value.clone().into(),
                version,
            };
            let Some(candidate) = registry.get(&segment.type_url) else {
                return Ok(None);
            };
            if plugin.is_some_and(|plugin| !Arc::ptr_eq(plugin, candidate))
                || !candidate.descriptor().can_read(&segment)
            {
                return Ok(None);
            }
            // One type URL can cover several kinds of index, as it does for all
            // vector indices. A plugin has no functions for the others.
            let Some(query) = candidate.as_query() else {
                return Ok(None);
            };
            if query.functions(&segment).map_err(plugin_error)?.is_empty() {
                return Ok(None);
            }
            plugin = Some(candidate);
            segments.push((index, segment));
        }
        Ok(plugin.map(|plugin| Self {
            plugin: plugin.clone(),
            segments,
        }))
    }

    pub fn query(&self) -> Result<&dyn QueryIndex> {
        self.plugin.as_query().ok_or_else(|| {
            Error::internal(format!(
                "index plugin '{}' stopped supporting queries",
                self.plugin.descriptor().name
            ))
        })
    }

    /// Open one segment, or return it from the session's index cache.
    pub async fn open(
        &self,
        dataset: &Dataset,
        index: &IndexMetadata,
        meta: &SegmentMeta,
    ) -> Result<Arc<dyn IndexSegment>> {
        let cache = dataset.index_cache.for_index(&index.uuid, None);
        let key = OpenSegmentKey(&self.plugin.descriptor().name);
        let opened = cache
            .get_or_insert_with_key(key, || async {
                let context = open_context(dataset, index).await?;
                let segment = self
                    .query()?
                    .open(meta, context)
                    .await
                    .map_err(plugin_error)?;
                Ok(OpenSegment(segment))
            })
            .await?;
        Ok(opened.0.clone())
    }
}

/// What a plugin gets to open a segment with, or its part of a group.
async fn open_context(dataset: &Dataset, index: &IndexMetadata) -> Result<OpenContext> {
    let cache = dataset.index_cache.for_index(&index.uuid, None);
    Ok(OpenContext {
        files: Arc::new(DatasetFiles::for_segment(dataset, index).await?),
        cache: Arc::new(SessionCache::new(&cache)),
    })
}

pub(crate) fn plugin_error(error: PluginError) -> Error {
    match error {
        PluginError::NotSupported(message) => Error::not_supported(message),
        PluginError::Invalid(message) => Error::invalid_input(message),
        PluginError::NotFound(message) => Error::not_found(message),
        other => Error::index(other.to_string()),
    }
}

pub(crate) fn host_error(error: impl std::fmt::Display) -> PluginError {
    PluginError::Internal(error.to_string())
}

fn to_row_set(rows: &RowAddrTreeMap) -> RowSet {
    let mut set = RowSet::default();
    let mut partial = Vec::new();
    for (fragment, selection) in rows.iter() {
        match selection {
            RowAddrSelection::Full => {
                set.blocks.insert(*fragment);
            }
            RowAddrSelection::Partial(offsets) => partial.push((*fragment, offsets.clone())),
        }
    }
    set.rows = roaring::RoaringTreemap::from_bitmaps(partial);
    set
}

pub(crate) fn to_row_mask(mask: &RowAddrMask) -> RowMask {
    match mask {
        RowAddrMask::AllowList(rows) => RowMask::Allow(Arc::new(to_row_set(rows))),
        RowAddrMask::BlockList(rows) if rows.is_empty() => RowMask::All,
        RowAddrMask::BlockList(rows) => RowMask::Block(Arc::new(to_row_set(rows))),
    }
}

fn from_row_set(set: RowSet) -> RowAddrTreeMap {
    let mut rows = RowAddrTreeMap::from(set.rows);
    for block in set.blocks {
        rows.insert_fragment(block);
    }
    rows
}
