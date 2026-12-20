// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Fast HNSW primitives for MemWAL's in-memory vector index.
//!
//! The graph takes the hnswlib layout as the performance baseline while
//! keeping MemWAL-specific constraints explicit: vector data is borrowed from
//! Arrow batches, graph publication follows a multi-reader / single-writer
//! lifecycle, and flush snapshots emit Lance's HNSW sub-index batch format.

#![allow(dead_code, unused_imports)]

mod graph;
mod storage;

pub use graph::{BuildParams, HnswGraph, SearchParams};
pub use storage::{
    ArrowFixedSizeListVectorStore, VectorSource, all_f32_slice_finite, count_f32_fsl_eligible_rows,
    is_f32_cosine_row_fast_eligible, is_f32_fsl_row_eligible, is_f32_slice_eligible,
    validate_f32_fsl_batch,
};

#[cfg(test)]
pub use graph::{LanceHnswMetadata, ScoredPoint, SearchResult};
#[cfg(test)]
pub use storage::{VectorStoreSnapshot, compute_f32_distance};
