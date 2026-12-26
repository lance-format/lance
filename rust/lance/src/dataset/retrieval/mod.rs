// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Snapshot-bound retrieval kernel primitives for direct vector, FTS, scalar-filter,
//! and physical materialization execution without constructing DataFusion plans.
//!
//! # Coordinate & Score Domains
//!
//! Candidate arrays emitted by retrieval kernels carry logical row IDs
//! ([`MaskDomain::RowId`]). An index whose segments store row addresses ranks
//! and reports those, so each kernel translates its own surviving hits back
//! before returning them, and the masks it pushes into that index's search are
//! built in the segment's domain to match. Physical overlay selections and
//! exact scalar-index masks operate in physical row-address space
//! ([`MaskDomain::RowAddress`]). Keep the domain explicit whenever passing
//! masks between stages on a dataset with stable row IDs enabled.
//!
//! Vector kernels tag every result with a [`ScoreDomain`] distinguishing exact
//! metric distances from index-scaled approximate distances, while FTS kernels
//! tag results with [`ScoreDomain::Score`].

mod bm25_import;
mod fts;
mod materialize;
mod scalar;
mod snapshot;
mod vector;

use lance_linalg::distance::DistanceType;

use crate::{Error, Result};

pub use crate::dataset::SnapshotIdentity;
pub use crate::index::prefilter::DatasetPreFilter;
pub use crate::index::vector::ivf::VectorQueryContract;
pub use crate::io::exec::fts::FtsFilterDocumentBinding;
pub use crate::io::exec::knn::adaptive_probe::{
    AutoProbeGeometry, AutoProbePrefilterContext, compute_auto_probe_nprobes,
    compute_auto_probe_nprobes_with_geometry,
};
pub use crate::io::exec::knn::{
    apply_auto_probe_policy, find_partitions_on_cpu, normalize_batch_query_for_index,
    normalize_query_for_index,
};
pub use lance_core::utils::io_stats::IoStatsRecorder;
pub use lance_select::MaskDomain;
pub use lance_table_runtime::{MissingRowPolicy, TakeOptions, TakeSelection};

pub use bm25_import::CheckedIndexedBm25;
pub use fts::{
    FtsCandidates, ResolvedFtsSegment, ResolvedFtsTarget, resolve_fts_target, search_fts_segments,
    search_prepared_fts_segments,
};
pub use materialize::{backfill_batch_candidates, can_take_physical, take_physical};
pub use scalar::{
    ExactScalarEval, can_evaluate_exact_scalar_filter, evaluate_assigned_scalar_filter,
    evaluate_exact_scalar_filter, evaluate_scoped_exact_scalar_filter,
};
pub use snapshot::{
    QueryCoverageScope, ResolvedVectorSegment, ResolvedVectorTarget, VectorPreFilter,
    VectorTargetRequest, intersect_segment_ownership,
};
pub use vector::{
    VectorCandidates, VectorScoringMode, classify_vector_scoring, flat_search_fragments,
    merge_vector_candidates, refine_vector_candidates, search_vector_segment,
};

/// Row identifier mode of a resolved dataset snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RowIdMode {
    /// Row IDs are physical `(fragment_id << 32) | row_offset` addresses.
    PhysicalRowAddr,
    /// Row IDs are stable logical identifiers independent of physical placement.
    StableRowId,
}

impl RowIdMode {
    /// Determine the row-ID mode of `dataset`.
    pub fn of_dataset(dataset: &crate::Dataset) -> Self {
        if dataset.manifest.uses_stable_row_ids() {
            Self::StableRowId
        } else {
            Self::PhysicalRowAddr
        }
    }
}

/// Scale and ordering semantics of scores produced by a local retrieval kernel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScoreDomain {
    /// Exact distance in the metric's native units (smaller is closer).
    ExactDistance { metric: DistanceType },
    /// Approximate or index-scaled distance (smaller is closer).
    ///
    /// Multiply an exact metric distance by `scale` to compare in this domain
    /// (for example, `2.0` for quantized cosine indices scored as squared L2 on
    /// unit vectors).
    IndexScaledDistance { metric: DistanceType, scale: f32 },
    /// Higher-is-better relevance score (such as BM25 full-text search scores).
    Score,
}

impl ScoreDomain {
    /// Convert exact metric distance bounds `[lower, upper)` into this score domain.
    ///
    /// Returns an error if `scale` is non-positive/non-finite or if a bound is `NaN`.
    pub fn scale_metric_bounds(
        scale: f32,
        lower_bound: Option<f32>,
        upper_bound: Option<f32>,
    ) -> Result<(Option<f32>, Option<f32>)> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(Error::invalid_input(format!(
                "distance scale must be finite and positive, got {scale}"
            )));
        }
        let scale_bound = |name: &str, bound: Option<f32>| -> Result<Option<f32>> {
            let Some(value) = bound else {
                return Ok(None);
            };
            if value.is_nan() {
                return Err(Error::invalid_input(format!(
                    "distance {name} cannot be NaN"
                )));
            }
            Ok(Some(value * scale))
        };
        Ok((
            scale_bound("lower_bound", lower_bound)?,
            scale_bound("upper_bound", upper_bound)?,
        ))
    }
}

#[cfg(test)]
mod tests;
