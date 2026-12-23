// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Configuration for fragment update joins.

use std::sync::Arc;

use datafusion::execution::memory_pool::MemoryLimit;
use datafusion::execution::runtime_env::RuntimeEnv;

use crate::{Error, Result};

const DEFAULT_MAX_HASH_ROWS: usize = 250_000;
const DEFAULT_MAX_HASH_BYTES: usize = 1024 * 1024 * 1024;

/// Selects the algorithm used to join fragment rows with an update stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UpdateJoinStrategy {
    /// Switch from hash to sort-merge when the input exceeds either threshold or a
    /// caller-supplied pool refuses a hash reservation.
    #[default]
    Auto,
    /// Always use the in-memory hash join.
    ///
    /// With [`UpdateJoinOptions::with_runtime_env`], a refused hash reservation fails the update.
    /// Without it, the hash table and update batches can exceed the external memory budget.
    /// The budget still applies to fragment decoding in both cases.
    Hash,
    /// Always use the spillable external sort-merge join for non-empty updates.
    SortMerge,
}

/// Controls algorithm selection, external resources, and null handling for a fragment update join.
///
/// The existing fragment update methods use [`Default`] values. Use
/// [`FileFragment::update_columns_with_options`](crate::dataset::fragment::FileFragment::update_columns_with_options)
/// to configure one operation without changing the process-wide Lance environment.
/// Auto defaults to 250,000 update rows and a 1 GiB allocation estimate. A finite cgroup
/// memory limit can lower the default byte threshold to a quarter of that limit.
///
/// ```
/// use lance::dataset::{UpdateJoinOptions, UpdateJoinStrategy};
///
/// let options = UpdateJoinOptions::default()
///     .with_strategy(UpdateJoinStrategy::Auto)
///     .with_hash_thresholds(500_000, 1024 * 1024 * 1024)
///     .with_external_memory_pool_bytes(256 * 1024 * 1024)
///     .with_max_temp_directory_bytes(20 * 1024 * 1024 * 1024)
///     .with_skip_null(true);
///
/// assert_eq!(options.strategy(), UpdateJoinStrategy::Auto);
/// assert!(options.skip_null());
/// ```
#[derive(Clone, Debug)]
pub struct UpdateJoinOptions {
    strategy: UpdateJoinStrategy,
    max_hash_rows: usize,
    max_hash_bytes: usize,
    has_explicit_hash_thresholds: bool,
    external_memory_pool_bytes: Option<u64>,
    max_temp_directory_bytes: Option<u64>,
    runtime_env: Option<Arc<RuntimeEnv>>,
    skip_null: bool,
}

impl PartialEq for UpdateJoinOptions {
    fn eq(&self, other: &Self) -> bool {
        self.strategy == other.strategy
            && self.max_hash_rows == other.max_hash_rows
            && self.max_hash_bytes == other.max_hash_bytes
            && self.external_memory_pool_bytes == other.external_memory_pool_bytes
            && self.max_temp_directory_bytes == other.max_temp_directory_bytes
            && match (&self.runtime_env, &other.runtime_env) {
                (Some(left), Some(right)) => Arc::ptr_eq(left, right),
                (None, None) => true,
                _ => false,
            }
            && self.skip_null == other.skip_null
    }
}

impl Eq for UpdateJoinOptions {}

impl Default for UpdateJoinOptions {
    fn default() -> Self {
        Self {
            strategy: UpdateJoinStrategy::Auto,
            max_hash_rows: DEFAULT_MAX_HASH_ROWS,
            max_hash_bytes: DEFAULT_MAX_HASH_BYTES,
            has_explicit_hash_thresholds: false,
            external_memory_pool_bytes: None,
            max_temp_directory_bytes: None,
            runtime_env: None,
            skip_null: false,
        }
    }
}

impl UpdateJoinOptions {
    /// Uses `strategy` for this update join.
    pub fn with_strategy(mut self, strategy: UpdateJoinStrategy) -> Self {
        self.strategy = strategy;
        self
    }

    /// Sets the largest RHS row count and estimated allocation eligible for [`UpdateJoinStrategy::Hash`]
    /// when [`UpdateJoinStrategy::Auto`] is selected.
    ///
    /// Auto switches to sort-merge if either limit is exceeded. The hash reservation
    /// also includes batch structures, column references and optional null masks, so
    /// a caller's pool can refuse it even below these thresholds.
    pub fn with_hash_thresholds(mut self, max_rows: usize, max_bytes: usize) -> Self {
        self.max_hash_rows = max_rows;
        self.max_hash_bytes = max_bytes;
        self.has_explicit_hash_thresholds = true;
        self
    }

    /// Sets the memory pool budget for the update join, in bytes.
    ///
    /// By default, this sets the size of the private sort-merge pool. With
    /// [`Self::with_runtime_env`], it caps this update's fallible reservations, including
    /// hash reservations. The budget must fit within any finite limit reported by the
    /// caller's pool. Total process memory can be higher.
    ///
    /// Both strategies use this budget to size fragment reads. A Lance V1 row group or
    /// a V2.0 row or retained page that cannot fit can trigger [`Error::NotSupported`]
    /// before decoding the payload. Callers can increase the budget or rewrite legacy
    /// fragments in Lance V2.1+ format.
    ///
    /// If unset, Lance sizes batches and decoding from the caller's finite pool limit.
    /// With no reported limit, it uses `LANCE_MEM_POOL_SIZE` or a container-aware default
    /// of up to 256 MiB. This fallback leaves the caller's pool unchanged.
    pub fn with_external_memory_pool_bytes(mut self, bytes: u64) -> Self {
        self.external_memory_pool_bytes = Some(bytes);
        self
    }

    /// Sets the maximum temporary spill-directory usage for the external plan, in bytes.
    ///
    /// The default is `LANCE_MAX_TEMP_DIRECTORY_SIZE` or 100 GiB. When using
    /// [`Self::with_runtime_env`], configure the runtime's disk manager instead.
    /// Setting both options fails validation.
    pub fn with_max_temp_directory_bytes(mut self, bytes: u64) -> Self {
        self.max_temp_directory_bytes = Some(bytes);
        self
    }

    /// Runs the update join with the caller's DataFusion runtime.
    ///
    /// Sort-merge requires the runtime to allow temporary files and `LANCE_BYPASS_SPILLING`
    /// to be unset. Sorts and buffered stages use the runtime's pool and disk manager.
    /// The join reserves the estimated cost of buffering its two largest deduplicated
    /// key batches in the caller's pool, then runs in a private pool of that size.
    /// A refused join reservation or a failed spill stops the update.
    ///
    /// On a refused batch reservation, materialized streams spill to disk. When assembling
    /// output rows, Lance flushes the current chunk and can use one source batch without
    /// a grant to make progress.
    ///
    /// Hash reserves an estimate for the update batches and hash table as input arrives.
    /// On refusal, [`UpdateJoinStrategy::Hash`] fails and [`UpdateJoinStrategy::Auto`] switches
    /// to sort-merge. Auto tries to reserve the prefetched batches for replay. If that request
    /// also fails, it keeps only the bytes already granted and releases them as replay proceeds.
    ///
    /// By default, each update plans for the full finite pool. DataFusion's `FairSpillPool`
    /// divides the capacity left after non-spillable reservations among all registered
    /// spillable consumers. Use
    /// [`Self::with_external_memory_pool_bytes`] to plan for the share available to this update.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use datafusion::execution::runtime_env::RuntimeEnv;
    /// # use lance::dataset::{UpdateJoinOptions, UpdateJoinStrategy};
    /// # fn options(runtime: Arc<RuntimeEnv>) -> UpdateJoinOptions {
    /// UpdateJoinOptions::default()
    ///     .with_strategy(UpdateJoinStrategy::SortMerge)
    ///     .with_runtime_env(runtime)
    /// # }
    /// ```
    pub fn with_runtime_env(mut self, runtime: Arc<RuntimeEnv>) -> Self {
        self.runtime_env = Some(runtime);
        self
    }

    /// Keeps the existing value of a matched row wherever the update stream has a null.
    ///
    /// Only top-level nulls are skipped: a non-null struct still replaces the old struct as a
    /// whole, including its null children. An update row whose columns other than the join key
    /// are all null changes nothing, so it is treated as unmatched and is excluded from
    /// [`FragmentUpdateColumnsResult::matched_offsets`](crate::dataset::fragment::FragmentUpdateColumnsResult::matched_offsets).
    pub fn with_skip_null(mut self, skip_null: bool) -> Self {
        self.skip_null = skip_null;
        self
    }

    /// Returns the configured algorithm-selection strategy.
    pub fn strategy(&self) -> UpdateJoinStrategy {
        self.strategy
    }

    /// Returns the maximum RHS row count eligible for Auto's hash path.
    pub fn max_hash_rows(&self) -> usize {
        self.max_hash_rows
    }

    /// Returns the configured byte threshold before any default adjustment for a cgroup limit.
    pub fn max_hash_bytes(&self) -> usize {
        self.max_hash_bytes
    }

    /// Returns the explicit per-update budget, or `None` to use the pool limit or Lance default.
    pub fn external_memory_pool_bytes(&self) -> Option<u64> {
        self.external_memory_pool_bytes
    }

    /// Returns the explicit spill limit, or `None` to use the runtime's limit or Lance default.
    pub fn max_temp_directory_bytes(&self) -> Option<u64> {
        self.max_temp_directory_bytes
    }

    /// Returns the caller's runtime, or `None` when Lance creates the external plan's resources.
    pub fn runtime_env(&self) -> Option<&Arc<RuntimeEnv>> {
        self.runtime_env.as_ref()
    }

    /// Returns whether nulls in the update stream keep the existing values.
    pub fn skip_null(&self) -> bool {
        self.skip_null
    }

    pub(crate) fn has_explicit_hash_thresholds(&self) -> bool {
        self.has_explicit_hash_thresholds
    }

    pub(crate) fn validate(&self) -> Result<()> {
        if self.external_memory_pool_bytes == Some(0) {
            return Err(Error::invalid_input(
                "UpdateJoinOptions.external_memory_pool_bytes must be greater than zero, got 0"
                    .to_string(),
            ));
        }
        if self.max_temp_directory_bytes == Some(0) {
            return Err(Error::invalid_input(
                "UpdateJoinOptions.max_temp_directory_bytes must be greater than zero, got 0"
                    .to_string(),
            ));
        }
        if let Some(runtime) = &self.runtime_env {
            if let MemoryLimit::Finite(0) = runtime.memory_pool.memory_limit() {
                return Err(Error::invalid_input(
                    "UpdateJoinOptions.runtime_env memory pool limit must be greater than zero, got 0"
                        .to_string(),
                ));
            }
            if let Some(bytes) = self.external_memory_pool_bytes
                && let MemoryLimit::Finite(limit) = runtime.memory_pool.memory_limit()
                && bytes > limit as u64
            {
                return Err(Error::invalid_input(format!(
                    "UpdateJoinOptions.external_memory_pool_bytes ({bytes}) exceeds the \
                     runtime_env memory pool limit ({limit})"
                )));
            }
            if let Some(bytes) = self.max_temp_directory_bytes {
                return Err(Error::invalid_input(format!(
                    "UpdateJoinOptions.max_temp_directory_bytes ({bytes}) cannot be combined \
                     with a runtime_env; limit the runtime's disk manager instead"
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use datafusion::execution::memory_pool::GreedyMemoryPool;
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;

    use super::*;

    #[test]
    fn test_defaults_and_builders() {
        let defaults = UpdateJoinOptions::default();
        assert_eq!(defaults.strategy(), UpdateJoinStrategy::Auto);
        assert_eq!(defaults.max_hash_rows(), 250_000);
        assert_eq!(defaults.max_hash_bytes(), 1024 * 1024 * 1024);
        assert_eq!(defaults.external_memory_pool_bytes(), None);
        assert_eq!(defaults.max_temp_directory_bytes(), None);
        assert!(defaults.runtime_env().is_none());
        assert!(!defaults.skip_null());

        let configured = defaults
            .with_strategy(UpdateJoinStrategy::SortMerge)
            .with_hash_thresholds(10, 20)
            .with_external_memory_pool_bytes(30)
            .with_max_temp_directory_bytes(40)
            .with_skip_null(true);
        assert_eq!(configured.strategy(), UpdateJoinStrategy::SortMerge);
        assert_eq!(configured.max_hash_rows(), 10);
        assert_eq!(configured.max_hash_bytes(), 20);
        assert_eq!(configured.external_memory_pool_bytes(), Some(30));
        assert_eq!(configured.max_temp_directory_bytes(), Some(40));
        assert!(configured.skip_null());
        configured.validate().unwrap();
    }

    #[test]
    fn test_rejects_zero_external_limits() {
        let error = UpdateJoinOptions::default()
            .with_external_memory_pool_bytes(0)
            .validate()
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("external_memory_pool_bytes"));

        let error = UpdateJoinOptions::default()
            .with_max_temp_directory_bytes(0)
            .validate()
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("max_temp_directory_bytes"));
    }

    #[test]
    fn test_runtime_identity_and_resource_limits() {
        let runtime = Arc::new(RuntimeEnv::default());
        let options = UpdateJoinOptions::default().with_runtime_env(runtime.clone());
        options.validate().unwrap();
        assert!(Arc::ptr_eq(options.runtime_env().unwrap(), &runtime));
        assert_eq!(
            options,
            UpdateJoinOptions::default().with_runtime_env(runtime)
        );
        assert_ne!(
            options,
            UpdateJoinOptions::default().with_runtime_env(Arc::new(RuntimeEnv::default()))
        );
        assert_ne!(options, UpdateJoinOptions::default());

        let empty_pool = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::new(GreedyMemoryPool::new(0)))
            .build_arc()
            .unwrap();
        let error = UpdateJoinOptions::default()
            .with_runtime_env(empty_pool)
            .validate()
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("runtime_env memory pool limit must be greater than zero")
        );

        let bounded = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::new(GreedyMemoryPool::new(1024)))
            .build_arc()
            .unwrap();
        let budgeted = UpdateJoinOptions::default().with_runtime_env(bounded);
        budgeted
            .clone()
            .with_external_memory_pool_bytes(1024)
            .validate()
            .unwrap();
        let error = budgeted
            .with_external_memory_pool_bytes(1025)
            .validate()
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(
            "external_memory_pool_bytes (1025) exceeds the runtime_env memory pool limit (1024)"
        ));

        let error = options
            .with_max_temp_directory_bytes(2048)
            .validate()
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("max_temp_directory_bytes (2048) cannot be combined with a runtime_env")
        );
    }
}
