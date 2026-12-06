// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Progress reporting for index building.
//!
//! `lance` drives index builds and passes a progress callback in, so the
//! callback trait is part of the contract it manages tables through.

use async_trait::async_trait;
use lance_core::Result;
use lance_core::memory::MemorySnapshot;
use std::sync::Arc;

/// Progress callback for index building and distributed index finalization.
///
/// Called at stage boundaries during index construction. For a single logical stream, stages are
/// sequential: `stage_complete` is always called before the next `stage_start`, so only one stage
/// is active at a time. Callers that orchestrate independent sub-builds in parallel may prefix
/// stage names (for example `segment_plan[0]/merge_partitions`) to represent separate logical
/// streams. Stage names are index-type-specific (e.g. "train_ivf", "shuffle", "merge_partitions"
/// for vector indices; "load_data", "sort_values" for scalar indices; merge/finalization stages
/// for distributed index construction).
///
/// Methods take `&self` to allow concurrent calls from within a single stage. Implementations
/// must be thread-safe.
#[async_trait]
pub trait IndexBuildProgress: std::fmt::Debug + Sync + Send {
    /// Optional per-file observer for bulk copies. File identities distinguish
    /// concurrent copies within this build.
    fn copy_observer(&self) -> Option<&dyn lance_io::object_store::CopyObserver> {
        None
    }

    /// Whether the observer should attach process memory to progress events.
    /// Defaults to false so existing implementations do not request extra reads.
    fn wants_memory_snapshots(&self) -> bool {
        false
    }

    /// A named stage has started.
    ///
    /// `total` is the number of work units if known, and `unit` describes
    /// what is being counted (e.g. "partitions", "batches", "rows").
    async fn stage_start(&self, stage: &str, total: Option<u64>, unit: &str) -> Result<()>;

    /// Progress within the current stage.
    async fn stage_progress(&self, stage: &str, completed: u64) -> Result<()>;

    /// A named stage has completed.
    async fn stage_complete(&self, stage: &str) -> Result<()>;

    /// A stage started, with fresh memory when observation is enabled on Linux.
    /// The default forwards to [`Self::stage_start`].
    async fn stage_start_with_memory(
        &self,
        stage: &str,
        total: Option<u64>,
        unit: &str,
        _memory: Option<MemorySnapshot>,
    ) -> Result<()> {
        self.stage_start(stage, total, unit).await
    }

    /// Stage progress with current memory cached for up to 100 ms. The default
    /// forwards to [`Self::stage_progress`]. No stage peak is attached.
    async fn stage_progress_with_memory(
        &self,
        stage: &str,
        completed: u64,
        _memory: Option<MemorySnapshot>,
    ) -> Result<()> {
        self.stage_progress(stage, completed).await
    }

    /// A stage completed, with fresh current memory and its peak RSS. The
    /// default forwards to [`Self::stage_complete`].
    async fn stage_complete_with_memory(
        &self,
        stage: &str,
        _memory: Option<MemorySnapshot>,
    ) -> Result<()> {
        self.stage_complete(stage).await
    }
}

#[derive(Debug, Clone, Default)]
pub struct NoopIndexBuildProgress;

#[async_trait]
impl IndexBuildProgress for NoopIndexBuildProgress {
    async fn stage_start(&self, _: &str, _: Option<u64>, _: &str) -> Result<()> {
        Ok(())
    }
    async fn stage_progress(&self, _: &str, _: u64) -> Result<()> {
        Ok(())
    }
    async fn stage_complete(&self, _: &str) -> Result<()> {
        Ok(())
    }
}

/// Helper to create a default noop progress instance.
pub fn noop_progress() -> Arc<dyn IndexBuildProgress> {
    Arc::new(NoopIndexBuildProgress)
}
