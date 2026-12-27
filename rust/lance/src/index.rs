// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Secondary index APIs, lifecycle coordination, loading, and maintenance.
//!
//! Index algorithms and storage remain in `lance-index`. This module coordinates
//! Dataset metadata: `lifecycle` publishes and maintains logical index
//! segments, `provenance` decides whether stored coverage is still fresh,
//! `loading` opens index implementations and owns their cache identity, and
//! `statistics` reports persisted metadata, including the existing legacy
//! auto-migration needed to recompute incomplete fragment statistics.

use lance_index::{IndexType, scalar::registry::ScalarIndexPlugin};

mod api;
pub(crate) mod append;
pub mod artifacts;
mod create;
pub(crate) mod field_dependencies;
pub mod frag_reuse;
pub mod frag_reuse_reader;
mod frag_reuse_remapping;
mod frag_reuse_v0_cache;
pub(crate) mod frag_reuse_with_stable_row_ids;
pub(crate) mod fts_covering;
mod lifecycle;
pub(crate) mod loading;
pub(crate) mod local_fragment_aliases;
pub mod mem_wal;
pub(crate) mod memory_progress;
pub(crate) mod merge;
pub mod optimize;
pub mod prefilter;
mod prewarm;
pub(crate) mod provenance;
pub(crate) mod remap;
pub mod scalar;
pub(crate) mod scalar_logical;
mod scan_statistics;
pub(crate) mod segment;
pub(crate) mod segment_coverage;
pub(crate) mod segment_merge;
mod statistics;
pub mod vector;
pub(crate) mod visibility;

pub use crate::index::api::{
    DatasetIndexExt, IndexSegment, IndexSegmentStatistics, IntoIndexSegment,
};
pub use crate::index::artifacts::{
    AddedArtifact, ArtifactWarning, ArtifactWarningCode, BaseArtifact, ChangeKind, ChangedArtifact,
    CoverageArtifact, DatasetArtifact, DatasetCacheIdentity, FileArtifact, FileCacheKey,
    GroupArtifact, GroupChangeArtifact, GroupChangeKind, IndexArtifactDiff, IndexArtifacts,
    LayoutArtifact, LogicalIndexArtifact, ManifestFlagsArtifact, OwnerArtifact, PlacementBlock,
    PrewarmAction, PrewarmPlan, RebuiltArtifact, RemovedArtifact, SegmentArtifact,
    SegmentCoverageArtifact, SystemIndexArtifact, UnchangedArtifact, diff_index_artifacts,
    normalize_root_uri,
};
pub use crate::index::loading::DatasetIndexInternalExt;
pub use crate::index::prefilter::{FilterLoader, PreFilter};
pub use crate::index::segment_merge::{
    INDEX_MERGE_CONTRACT_VERSION, IndexMergeFile, IndexMergeFingerprint, IndexMergeOutput,
    IndexMergePlan, IndexMergeResult, IndexMergeSource, IndexMergeTask,
};
pub use crate::index::vector::{LogicalIvfView, LogicalVectorIndex};
pub use create::{CreateIndexBuilder, IndexSegmentBuilder};
pub use lance_index::IndexDescription;
pub use lance_index::IndexParams;
pub use lance_index::progress::{IndexBuildProgress, NoopIndexBuildProgress};
pub use scan_statistics::{
    IndexLabelStatistics, IndexNGramStatistics, IndexScanCoverage, IndexScanEntryCount,
    IndexScanEntryUnit, IndexScanFtsStatistics, IndexScanIvfStatistics, IndexScanScalarStatistics,
    IndexScanSegmentStatistics, IndexScanStatistics, IndexScanStatisticsOptions,
    IndexTermStatistics,
};
pub use segment::{current_minor_version, segment_is_behind};
pub use vector::hnsw_statistics::{IndexScanHnswPartitionStatistics, IndexScanHnswStatistics};

/// Register a statically linked scalar index plugin before using any datasets.
///
/// See [`lance_index::registry::register_scalar_index_plugin`] for the startup
/// registration and collision rules.
///
/// ```
/// # use lance_index::scalar::registry::ScalarIndexPlugin;
/// # fn register<D, P>() -> lance::Result<()>
/// # where D: prost::Message + prost::Name,
/// #       P: ScalarIndexPlugin + Default + 'static,
/// # {
/// lance::index::register_scalar_index_plugin::<D, P>()?;
/// # Ok(())
/// # }
/// ```
pub fn register_scalar_index_plugin<
    DetailsType: prost::Message + prost::Name,
    PluginType: ScalarIndexPlugin + Default + 'static,
>() -> crate::Result<()> {
    lance_index::registry::register_scalar_index_plugin_with_registry::<DetailsType, PluginType>(
        Some(|| &scalar::SCALAR_INDEX_PLUGIN_REGISTRY),
    )
}

/// Builds an index.
#[lance_derive::async_trait]
pub trait IndexBuilder {
    /// Return the concrete index type.
    fn index_type() -> IndexType;

    /// Build the index.
    async fn build(&self) -> crate::Result<()>;
}

#[cfg(test)]
mod tests;
