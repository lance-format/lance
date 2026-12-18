// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Experimental resource ownership for the opt-in strict local scan.
//!
//! The scan and `StrictBatchSizeExec` share a DataFusion pool for local I/O,
//! retained Arrow backing, and batch concatenation. Reservations follow the
//! allocations through dispatched work and downstream slices.

use crate::Result;

/// Reserve memory before allocating a buffer or retaining operation-owned data.
///
/// The returned owner releases its charge on drop. Keep it with the backing
/// allocation, including detached tasks and every retained slice, until that
/// allocation is freed. Existing caller-owned inputs have a separate boundary;
/// retaining or copying them during an operation must follow that operation's
/// accounting contract. Implementations return contextual resource errors when
/// an allocation cannot fit, without waiting for another stage to release data.
///
/// This interface does not prescribe a pool implementation. Its reservations can
/// share the same pool as DataFusion without making encoding depend on DataFusion.
///
/// ```
/// # use lance_core::{Result, utils::memory::MemoryReserver};
/// fn allocate(pool: &dyn MemoryReserver) -> Result<()> {
///     let owner = pool.reserve("decoded output", 1024)?;
///     let bytes = vec![0_u8; 1024];
///     drop(bytes);
///     drop(owner);
///     Ok(())
/// }
/// ```
#[doc(hidden)]
pub trait MemoryReserver: std::fmt::Debug + Send + Sync + 'static {
    /// Completion tracking shared by this operation's CPU and I/O tasks.
    /// Existing implementations retain their original untracked behavior.
    fn task_group(&self) -> Option<std::sync::Arc<super::tasks::ResourceTaskGroup>> {
        None
    }

    /// Charge `bytes` to `stage`, returning an owner that releases the charge.
    fn reserve(&self, stage: &str, bytes: usize) -> Result<Box<dyn Send + Sync>>;
}
