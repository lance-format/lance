// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The contract between Lance and an index, as plain data and small traits.
//!
//! Lance owns the table: it decides which rows an index can answer for, scans
//! the rest and combines the two. An index owns its segments. It sees the
//! constant parts of a query, a row mask, and files; it never sees a manifest,
//! a DataFusion type, or a row it did not index.
//!
//! ```text
//! IndexStorage          identity and supported format versions
//! └── IndexPlugin
//!     ├── QueryIndex    plan (no I/O), then open a segment, or several to rank as one
//!     │   └── IndexSegment    filter | ordered | rank
//!     └── BuildIndex    next_stage, then run_task on any machine
//! ```
//!
//! This is a prototype. Merging segments, moving rows and the C ABI are in the
//! design document but not here.

mod build;
mod error;
mod expr;
mod literal;
mod plan;
mod read;
mod rows;

pub mod bm25;

use std::ops::RangeInclusive;
use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use serde::{Deserialize, Serialize};

pub use build::{
    BuildIndex, BuildJob, FileWriter, Finished, InputSpec, Order, Rows, SegmentWriter, Split,
    Stage, Task, TaskInput, Writes,
};
pub use error::{Error, Result};
pub use expr::{Arg, Call, Predicate, RankQuery, Score, function};
pub use literal::Literal;
pub use plan::{FilterPlan, Guarantee, Hints, RankPlan, hint};
pub use read::{
    BatchStream, FilterResult, IndexSegment, OpenContext, OrderedRequest, RankRequest,
    SegmentCache, SegmentReader,
};
pub use rows::{RowMask, RowSet};

/// The column that carries row identities, in the domain the segment stored.
pub const ROW: &str = "_row";
/// The column that carries scores.
pub const SCORE: &str = "_score";
/// The column that carries the indexed value.
pub const VALUE: &str = "value";

/// What a plugin is, and which segments it can read and write.
///
/// ```
/// use lance_index_api::{FormatSupport, IndexDescriptor, SegmentMeta};
///
/// let descriptor = IndexDescriptor {
///     name: "BTREE".to_string(),
///     plugin_version: "1.0.0".to_string(),
///     formats: vec![FormatSupport {
///         type_url: "/lance.index.pb.BTreeIndexDetails".to_string(),
///         read_versions: 0..=1,
///         write_version: 1,
///     }],
/// };
/// let mut segment = SegmentMeta {
///     type_url: "/lance.index.pb.BTreeIndexDetails".to_string(),
///     details: Default::default(),
///     version: 1,
/// };
/// assert!(descriptor.can_read(&segment));
/// segment.version = 2;
/// assert!(!descriptor.can_read(&segment));
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexDescriptor {
    pub name: String,
    /// Workers of one build must agree on this.
    pub plugin_version: String,
    pub formats: Vec<FormatSupport>,
}

impl IndexDescriptor {
    /// Whether this plugin can read a segment. Compares the whole type URL.
    pub fn can_read(&self, segment: &SegmentMeta) -> bool {
        self.formats.iter().any(|format| {
            format.type_url == segment.type_url && format.read_versions.contains(&segment.version)
        })
    }
}

/// The versions of one segment format that a plugin supports.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormatSupport {
    pub type_url: String,
    pub read_versions: RangeInclusive<u32>,
    pub write_version: u32,
}

/// What the manifest records about one segment. Enough to plan with.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentMeta {
    pub type_url: String,
    pub details: Bytes,
    pub version: u32,
}

/// What table management needs from every index.
pub trait IndexStorage: Send + Sync {
    /// Name, plugin version and supported formats.
    fn descriptor(&self) -> IndexDescriptor;
}

/// What an index crate implements and an application registers.
///
/// ```
/// use lance_index_api::{IndexDescriptor, IndexPlugin, IndexStorage};
///
/// /// An index this build can recognise but neither query nor build.
/// struct StorageOnly;
///
/// impl IndexStorage for StorageOnly {
///     fn descriptor(&self) -> IndexDescriptor {
///         IndexDescriptor {
///             name: "STORAGE_ONLY".to_string(),
///             plugin_version: "1.0.0".to_string(),
///             formats: vec![],
///         }
///     }
/// }
///
/// impl IndexPlugin for StorageOnly {}
///
/// assert!(StorageOnly.as_query().is_none());
/// ```
pub trait IndexPlugin: IndexStorage {
    /// The query half, if this plugin has one.
    fn as_query(&self) -> Option<&dyn QueryIndex> {
        None
    }

    /// The build half, if this plugin has one.
    fn as_build(&self) -> Option<&dyn BuildIndex> {
        None
    }
}

/// One segment of a search, and the position of its column in the query.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColumnSegment {
    pub column: usize,
    pub segment: SegmentMeta,
}

/// The query half of a plugin.
///
/// Planning is synchronous and does no I/O. A plan answers all it was offered.
/// Returning `None` declines, and Lance then answers another way.
///
/// Lance offers the largest piece first: everything in a query that this
/// plugin's indices have a function for, `AND`, `OR` and `NOT` included. If that
/// is declined it offers the parts and combines their answers itself. So a
/// plugin that plans only single calls is correct, and one that plans more is
/// faster.
#[async_trait]
pub trait QueryIndex: Send + Sync {
    /// The functions worth offering to [`Self::plan_filter`] or [`Self::plan_rank`].
    fn functions(&self, segment: &SegmentMeta) -> Result<Vec<String>>;

    /// Plan a filter on the indexed column.
    fn plan_filter(
        &self,
        _segment: &SegmentMeta,
        _predicate: &Predicate,
    ) -> Result<Option<FilterPlan>> {
        Ok(None)
    }

    /// Whether the segment can return its rows in key order.
    fn plan_ordered(&self, _segment: &SegmentMeta) -> Result<bool> {
        Ok(false)
    }

    /// Plan a top-k search of some segments as one.
    ///
    /// With more than one segment this promises [`Self::open_group`]. A plugin
    /// that declines is asked again for each segment, or for each column.
    fn plan_rank(
        &self,
        _segments: &[ColumnSegment],
        _query: &RankQuery,
        _hints: &Hints,
    ) -> Result<Option<RankPlan>> {
        Ok(None)
    }

    /// Open a segment. The context is only borrowed from the host: the files
    /// are already scoped to this segment, and so is the cache.
    ///
    /// Lance keeps the open segment to use it again. It cannot tell how large
    /// one is, so anything sizeable belongs in the cache.
    async fn open(
        &self,
        segment: &SegmentMeta,
        context: OpenContext,
    ) -> Result<Arc<dyn IndexSegment>>;

    /// Open several segments to rank them as one, with a context for each.
    ///
    /// A score over several columns needs this, because no single index can
    /// tell which rows are best. Every row the search may return is covered in
    /// every column.
    async fn open_group(
        &self,
        segments: &[ColumnSegment],
        _contexts: Vec<OpenContext>,
    ) -> Result<Arc<dyn IndexSegment>> {
        Err(Error::NotSupported(format!(
            "ranking {} segments as one",
            segments.len()
        )))
    }
}
