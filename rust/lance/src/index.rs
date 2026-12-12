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

use lance_core::datatypes::FieldId;
use lance_index::{IndexType, scalar::registry::ScalarIndexPlugin};

mod api;
pub(crate) mod append;
mod create;
pub(crate) mod field_dependencies;
pub mod frag_reuse;
pub mod frag_reuse_reader;
mod frag_reuse_remapping;
mod frag_reuse_v0_cache;
pub(crate) mod frag_reuse_with_stable_row_ids;
pub(crate) mod fts_covering;
pub(crate) mod lifecycle;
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
    MergeIndexSegmentsOptions,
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
pub(crate) use lifecycle::validate_tagged_repair_coverage;
pub use scan_statistics::{
    IndexLabelStatistics, IndexNGramStatistics, IndexScanCoverage, IndexScanEntryCount,
    IndexScanEntryUnit, IndexScanFtsStatistics, IndexScanIvfStatistics, IndexScanScalarStatistics,
    IndexScanSegmentStatistics, IndexScanStatistics, IndexScanStatisticsOptions,
    IndexTermStatistics,
};
pub use segment::{current_minor_version, segment_is_behind};
pub use vector::hnsw_statistics::{IndexScanHnswPartitionStatistics, IndexScanHnswStatistics};

#[doc(hidden)]
pub use append::is_definition_only_segment;
#[doc(hidden)]
pub use segment::{
    index_details_have_reader, index_type_is_known, segment_has_vector_details,
    segment_may_be_vector,
};

/// Renders field IDs as the plain numbers error and log messages report.
pub(crate) fn numeric_field_ids(ids: &[FieldId]) -> Vec<i32> {
    ids.iter().map(|id| id.get()).collect()
}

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
