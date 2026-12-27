// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use lance_core::utils::tracing::{DATASET_COMMITTED_EVENT, TRACE_DATASET_EVENTS};
use lance_core::{Error, Result};
use lance_file::version::{ConcreteFileVersion, LanceFileVersion};
use lance_io::storage::Path;
use lance_io::storage::{Storage, StorageParams};
use lance_select::RowAddrTreeMap;
use lance_table::format::{
    ClusteringDefinition, DataStorageFormat, IndexMetadata, ManifestBuildConfig,
    is_detached_version,
};
use lance_table::io::commit::{
    CommitConfig, CommitHandler, ManifestNamingScheme, commit_handler_from_url,
    commit_handler_from_url_and_store,
};
use lance_table::transaction::{Operation, Transaction};
use tracing::info;
use url::Url;

use crate::branch_location::BranchLocation;
use crate::refs::Refs;
use crate::{Table, TableBuilder, TableSession, TableState, WriteMode};

use super::artifacts::ArtifactBaseTargets;
use super::conflict_resolver::AppendIdempotencyKey;
use super::create::commit_new_dataset_with_publication;
use super::detached::commit_detached_transaction;
use super::retry::default_commit_retry_timeout;
use super::transaction::{
    ConcurrentVersion, check_versions_since_read, commit_attempt_budget,
    ensure_branch_exists_after_publish, ensure_prepared_on_published,
    map_branch_error_after_publish,
};
use super::{
    CommitArtifacts, CommitHooks, CommitIndexHook, CommitLifecycleHook, CommitStats,
    CommitTransactionOptions, ManifestPublication, ReadSnapshot, ReclaimOnLoss,
    commit_transaction_with_stats,
};

/// The table snapshot or URI to commit to.
#[derive(Debug, Clone)]
pub enum CommitDestination<'a> {
    /// An existing dataset to write to.
    Table(Arc<Table>),
    /// A URI to write to.
    Uri(&'a str),
}

impl CommitDestination<'_> {
    pub(crate) fn table(&self) -> Option<&Table> {
        match self {
            CommitDestination::Table(dataset) => Some(dataset.as_ref()),
            CommitDestination::Uri(_) => None,
        }
    }

    pub(crate) fn uri(&self) -> String {
        match self {
            CommitDestination::Table(dataset) => dataset.state.uri.clone(),
            CommitDestination::Uri(uri) => uri.to_string(),
        }
    }
}

impl From<Table> for CommitDestination<'_> {
    fn from(table: Table) -> Self {
        Self::Table(Arc::new(table))
    }
}

impl From<&Table> for CommitDestination<'_> {
    fn from(table: &Table) -> Self {
        Self::from(table.clone())
    }
}

impl From<Arc<Table>> for CommitDestination<'_> {
    fn from(dataset: Arc<Table>) -> Self {
        CommitDestination::Table(dataset)
    }
}

impl<'a> From<&'a str> for CommitDestination<'a> {
    fn from(uri: &'a str) -> Self {
        CommitDestination::Uri(uri)
    }
}

impl<'a> From<&'a String> for CommitDestination<'a> {
    fn from(uri: &'a String) -> Self {
        CommitDestination::Uri(uri.as_str())
    }
}

impl<'a> From<&'a Path> for CommitDestination<'a> {
    fn from(path: &'a Path) -> Self {
        CommitDestination::Uri(path.as_ref())
    }
}

/// Base ids referenced by artifacts that carry a base scope.
fn artifact_base_ids(artifacts: &CommitArtifacts) -> HashSet<u32> {
    artifacts
        .base_minted_index_dirs
        .iter()
        .chain(artifacts.written_group_objects.iter())
        .filter_map(|artifact| artifact.base_id)
        .collect()
}

/// Base stores the write path already resolved for its target bases.
fn artifact_base_targets(artifacts: &CommitArtifacts) -> ArtifactBaseTargets {
    artifacts
        .target_bases
        .iter()
        .flatten()
        .map(|target| {
            (
                target.base_id,
                (target.storage.clone(), target.base_dir.clone()),
            )
        })
        .collect()
}

/// Resolve the authorized store for each base-scoped artifact a failed commit
/// must reclaim. Unresolvable bases stay for the per-base GC, as in
/// [`CommitArtifacts::reclaim`]; they are never reclaimed through the root
/// store.
async fn populate_base_cleanup_targets(
    table: Option<&Table>,
    base_ids: &HashSet<u32>,
    targets: &mut ArtifactBaseTargets,
) {
    let Some(table) = table else {
        return;
    };
    for &base_id in base_ids {
        if targets.contains_key(&base_id) {
            continue;
        }
        let resolved = async {
            let store = table.storage(Some(base_id)).await?;
            let dir = table.view().data_file_dir_for_base(Some(base_id))?;
            Ok::<_, Error>((store, dir))
        }
        .await;
        match resolved {
            Ok(target) => {
                targets.insert(base_id, target);
            }
            Err(error) => {
                log::warn!(
                    "cannot resolve base {base_id} store to reclaim uncommitted commit artifacts; \
                     leaving them for per-base GC: {error}"
                );
            }
        }
    }
}

/// A transaction and its uncommitted storage artifacts for a commit attempt.
#[derive(Debug, Clone)]
pub struct PreparedCommit {
    pub transaction: Transaction,
    pub artifacts: CommitArtifacts,
}

impl PreparedCommit {
    pub fn new(transaction: Transaction) -> Self {
        Self {
            transaction,
            artifacts: CommitArtifacts::default(),
        }
    }

    pub fn with_artifacts(mut self, artifacts: CommitArtifacts) -> Self {
        self.artifacts = artifacts;
        self
    }
}

/// Outcome of deciding a commit against a table version.
#[derive(Debug, Clone)]
pub enum CommitDecision {
    /// No commit is needed; return the current table as-is.
    NoOp,
    /// Commit with normal rebase/retry over concurrent commits.
    Rebaseable(PreparedCommit),
    /// Commit only if the read version is still latest; on a concurrent
    /// version conflict, advance the table and re-run within the retry budget.
    PinnedToReadVersion(PreparedCommit),
}

/// Create a new commit from a [`Transaction`].
///
/// The transaction describes changes to a table, including any prewritten fragments.
#[derive(Clone)]
pub struct CommitBuilder<'a> {
    dest: CommitDestination<'a>,
    reclaim_on_loss: ReclaimOnLoss,
    artifacts: Option<CommitArtifacts>,
    index_hook: Option<Arc<dyn CommitIndexHook>>,
    use_stable_row_ids: Option<bool>,
    enable_table_uuid: bool,
    use_non_reusable_field_ids: bool,
    enable_v2_manifest_paths: bool,
    manifest_config: ManifestBuildConfig,
    commit_handler: Option<Arc<dyn CommitHandler>>,
    initial_insert_mode: Option<WriteMode>,
    store_params: Option<StorageParams>,
    base_store_params: Option<Arc<HashMap<String, StorageParams>>>,
    storage: Option<Arc<Storage>>,
    source_store: Option<Arc<Storage>>,
    session: Option<Arc<TableSession>>,
    detached: bool,
    commit_config: CommitConfig,
    allow_overwrite_rebase: bool,
    retry_timeout: Duration,
    affected_rows: Option<RowAddrTreeMap>,
    inserted_row_count: Option<u64>,
    transaction_properties: Option<Arc<HashMap<String, String>>>,
    append_idempotency_property: Option<String>,
    timeout: Option<Duration>,
    /// Set only by `Dataset::deep_clone`, after it has copied the source files.
    deep_clone_files_copied: bool,
    deep_clone_indices: Option<&'a [IndexMetadata]>,
    inherited_field_ids: bool,
    /// Whether the caller has opted in to committing a composite operation.
    allow_composite_operations: bool,
    expected_latest_version: Option<u64>,
    read_snapshot: Option<ReadSnapshot>,
    pending_data_uploads: Option<lance_io::object_writer::PendingSinglePutCollector>,
}

/// Default timeout applied to [`CommitBuilder::execute`] when none is set.
pub const DEFAULT_COMMIT_TIMEOUT: Duration = Duration::from_secs(1800);

impl<'a> CommitBuilder<'a> {
    /// Build a commit for a table snapshot or a table URI.
    pub fn new(dest: impl Into<CommitDestination<'a>>) -> Self {
        Self {
            dest: dest.into(),
            reclaim_on_loss: Default::default(),
            artifacts: None,
            index_hook: None,
            use_stable_row_ids: None,
            enable_table_uuid: false,
            use_non_reusable_field_ids: false,
            enable_v2_manifest_paths: true,
            manifest_config: ManifestBuildConfig::default(),
            commit_handler: None,
            initial_insert_mode: None,
            store_params: None,
            base_store_params: None,
            storage: None,
            source_store: None,
            session: None,
            detached: false,
            commit_config: Default::default(),
            allow_overwrite_rebase: false,
            retry_timeout: default_commit_retry_timeout(),
            affected_rows: None,
            inserted_row_count: None,
            transaction_properties: None,
            append_idempotency_property: None,
            timeout: Some(DEFAULT_COMMIT_TIMEOUT),
            deep_clone_files_copied: false,
            deep_clone_indices: None,
            inherited_field_ids: false,
            allow_composite_operations: false,
            expected_latest_version: None,
            read_snapshot: None,
            pending_data_uploads: None,
        }
    }

    #[doc(hidden)]
    pub fn with_pending_data_uploads(
        mut self,
        pending: Option<lance_io::object_writer::PendingSinglePutCollector>,
    ) -> Self {
        self.pending_data_uploads = pending;
        self
    }

    pub(crate) fn with_initial_insert_mode(mut self, mode: WriteMode) -> Self {
        self.initial_insert_mode = Some(mode);
        self
    }

    /// Whether to use stable row ids. A row then keeps the same `_rowid` for
    /// its lifetime, even when compaction, an update or a merge insert
    /// rewrites it.
    ///
    /// This is only used for new datasets. Existing datasets will use their
    /// existing setting.
    ///
    /// **Default is false.**
    pub fn use_stable_row_ids(mut self, use_stable_row_ids: bool) -> Self {
        self.use_stable_row_ids = Some(use_stable_row_ids);
        self
    }

    /// Assign a persistent UUID on creation. Existing tables and clones keep
    /// their current or source setting. Defaults to false.
    ///
    /// ```rust
    /// use lance_table_runtime::commit::CommitBuilder;
    /// let _builder = CommitBuilder::new("memory://dataset").enable_table_uuid(true);
    /// ```
    pub fn enable_table_uuid(mut self, enabled: bool) -> Self {
        self.enable_table_uuid = enabled;
        self
    }

    /// Whether a dataset this commit creates uses non-reusable field IDs: a
    /// field added after another is dropped gets an ID above every ID the
    /// dataset has used.
    ///
    /// This is only used for new datasets, which have no older writers that
    /// could discard the high-water mark. Existing datasets keep their setting;
    /// to enable it later, use `migrate_to_non_reusable_field_ids`. A clone
    /// keeps its source's setting, so setting this on a clone is an error.
    ///
    /// **Default is false.**
    pub fn use_non_reusable_field_ids(mut self, use_non_reusable_field_ids: bool) -> Self {
        self.use_non_reusable_field_ids = use_non_reusable_field_ids;
        self
    }

    /// Pass the storage format to use for the dataset.
    ///
    /// On creation, this sets the default storage version. If omitted, the version
    /// is inferred from homogeneous data files, or uses the stable version for an
    /// empty table. Creating from mixed prewritten files requires an explicit default.
    ///
    /// For an existing dataset, this only sets the manifest default on overwrite;
    /// other operations preserve the existing default. If
    /// prewritten fragments introduce another exact V2 version, the commit
    /// derives the required mixed-version capability from the final manifest.
    pub fn with_storage_format(mut self, storage_format: LanceFileVersion) -> Self {
        self.manifest_config = self
            .manifest_config
            .with_storage_format(DataStorageFormat::new(storage_format.resolve()));

        self
    }

    pub fn with_exact_storage_format(mut self, storage_format: ConcreteFileVersion) -> Self {
        self.manifest_config = self
            .manifest_config
            .with_storage_format(DataStorageFormat::new(storage_format));
        self
    }

    /// Pass an object store to use.
    pub fn with_storage(mut self, storage: Arc<Storage>) -> Self {
        self.storage = Some(storage);
        self
    }

    /// Pass the object store of the dataset being cloned from.
    ///
    /// Only used by `Operation::Clone`: the source manifest is read through this store
    /// while the new dataset is written through the destination store. This lets a clone
    /// cross object stores/accounts (e.g. between two Azure accounts), where the source
    /// is not reachable with the destination's credentials. Without a source
    /// store, the source URI is opened with its own provider defaults. Supply
    /// the source store whenever it needs custom configuration, even when both
    /// URIs share an authority.
    pub fn with_source_store(mut self, source_store: Arc<Storage>) -> Self {
        self.source_store = Some(source_store);
        self
    }

    /// Pass a commit handler to use for the dataset.
    ///
    /// An override must preserve a managed destination's catalog. If not
    /// set, a `Dataset` destination commits through its own handler and a
    /// `Uri` destination resolves one using the selected store and URI.
    pub fn with_commit_handler(mut self, commit_handler: Arc<dyn CommitHandler>) -> Self {
        self.commit_handler = Some(commit_handler);
        self
    }

    /// Commit the complete list of clustering definitions this writer wants
    /// the table to hold, planned against the manifest it read. Only an
    /// `UpdateConfig` may carry it: the list rides alongside the metadata it
    /// publishes and the commit stays a plain `UpdateConfig`; the manifest is
    /// the durable record of the definitions. Any other operation refuses this
    /// input, and so does a detached commit.
    ///
    /// The list is applied against the landing manifest on every attempt: a
    /// definition allocated or removed underneath it, or one whose identity
    /// changed, refuses the commit so the writer plans again. Every definition
    /// the list allocates (each id above the read manifest's allocation mark,
    /// not only the highest) is checked against the landing schema from the
    /// schema the writer read: every key field must still be the same typed
    /// field by id (same logical type along its path and in its subtree, a
    /// timestamp's unit and timezone included). A same-id rename keeps a key;
    /// a retype, a drop or a cast under a new id refuses the commit, and with
    /// it every other allocation in the list. Retained definitions are not
    /// checked.
    ///
    /// Definitions key on schema field ids, so allocating the first one on a
    /// table with reusable field ids activates non-reusable field ids in the
    /// same commit (see the non-reusable field ID contract): a
    /// dropped key field's id is never handed to a later column, and an
    /// overwrite assigns ids above the mark. Until that activation lands, a
    /// stricter fence in the conflict resolver refuses concurrent schema
    /// replacements that could reassign a key's id; it compares names too and
    /// is deliberately separate from the typed check above. Activation is
    /// permanent: clearing the definitions does not undo it, and under that
    /// contract the versions from before the activating commit can no longer
    /// be restored (they stay readable). A table already under the contract is
    /// unaffected.
    pub fn with_clustering_definitions(mut self, definitions: Vec<ClusteringDefinition>) -> Self {
        self.manifest_config = self
            .manifest_config
            .with_clustering_definitions(definitions);
        self
    }

    /// Pass store parameters to use for the dataset.
    ///
    /// If an object store is passed, these parameters will be ignored.
    pub fn with_store_params(mut self, store_params: StorageParams) -> Self {
        self.store_params = Some(store_params);
        self
    }

    /// Supply explicit per-base store parameters when opening a URI destination
    /// and retain them on the committed handle.
    pub fn with_base_store_params(
        mut self,
        base_store_params: Option<HashMap<String, StorageParams>>,
    ) -> Self {
        self.base_store_params = base_store_params
            .filter(|params| !params.is_empty())
            .map(Arc::new);
        self
    }

    /// Pass a session to use for the dataset.
    ///
    /// If a session is not passed, but a dataset is used as the destination,
    /// then the dataset's session will be used.
    ///
    /// By passing a session or re-using a dataset, you can re-use the
    /// file metadata and index caches, which can significantly improve
    /// performance.
    pub fn with_session(mut self, session: Arc<TableSession>) -> Self {
        self.session = Some(session);
        self
    }

    ///  If set to true, and this is a new dataset, uses the new v2 manifest
    ///  paths. These allow constant-time lookups for the latest manifest on object storage.
    ///  This parameter has no effect on existing datasets. To migrate an existing
    ///  dataset, use the manifest path migration. **Default is True.**
    ///
    /// <div class="warning">
    ///  WARNING: turning this on will make the dataset unreadable for older
    ///  versions of Lance (prior to 0.17.0).
    /// </div>
    pub fn enable_v2_manifest_paths(mut self, enable: bool) -> Self {
        self.enable_v2_manifest_paths = enable;
        self
    }

    /// Commit a version that is not part of the mainline history.
    ///
    /// This commit will never show up in the dataset's history.
    ///
    /// This can be used to stage changes or to handle "secondary" datasets
    /// whose lineage is tracked elsewhere.
    pub fn with_detached(mut self, detached: bool) -> Self {
        self.detached = detached;
        self
    }

    /// Set the maximum number of retries for commit operations.
    ///
    /// If a commit operation fails, it will be retried up to `max_retries` times.
    pub fn with_max_retries(mut self, max_retries: u32) -> Self {
        self.commit_config.num_retries = max_retries;
        self.allow_overwrite_rebase = false;
        self
    }

    /// Narrow the retry budget to the attempts remaining after earlier
    /// decision attempts, preserving whether the caller configured non-strict
    /// overwrite semantics.
    #[doc(hidden)]
    pub fn with_remaining_retries(mut self, remaining_retries: u32) -> Self {
        self.allow_overwrite_rebase |= self.commit_config.num_retries > 0;
        self.commit_config.num_retries = remaining_retries;
        self
    }

    #[doc(hidden)]
    pub fn attempt_budget(&self) -> u32 {
        commit_attempt_budget(&self.commit_config)
    }

    /// Set the wall-clock budget used by commit conflict backoff.
    ///
    /// The first commit attempt is always allowed to complete. If it conflicts,
    /// each backoff sleep is bounded by the time remaining in this budget. The
    /// default is 30 seconds.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    /// use lance_table_runtime::CommitBuilder;
    ///
    /// let _builder = CommitBuilder::new("memory://dataset")
    ///     .with_retry_timeout(Duration::from_secs(10));
    /// ```
    pub fn with_retry_timeout(mut self, retry_timeout: Duration) -> Self {
        self.retry_timeout = retry_timeout;
        self
    }

    pub fn with_skip_auto_cleanup(mut self, skip_auto_cleanup: bool) -> Self {
        self.commit_config.skip_auto_cleanup = skip_auto_cleanup;
        self
    }

    /// Whether to store the transaction only inline in the manifest, skipping the
    /// separate file under `_transactions/` and saving one object write. The
    /// transaction is inlined regardless of its size, up to `u32::MAX` bytes.
    ///
    /// The new manifest gets a writer feature flag, so Lance releases older than
    /// v1.0.0 refuse to write to that version. Later commits that do not set this
    /// write the transaction file again and drop the flag.
    ///
    /// Readers older than Lance 14.0 return no transaction for such a version
    /// and cannot rebase a concurrent commit across it. Keep the transaction
    /// file when clients older than 14.0 read transaction history or commit
    /// concurrently.
    ///
    /// **Default is false.**
    ///
    /// ```
    /// use lance_table_runtime::CommitBuilder;
    ///
    /// let _builder = CommitBuilder::new("memory://dataset").with_disable_transaction_file(true);
    /// ```
    pub fn with_disable_transaction_file(mut self, disable_transaction_file: bool) -> Self {
        self.manifest_config = self
            .manifest_config
            .with_disable_transaction_file(disable_transaction_file);
        self
    }

    /// Provide the set of row addresses that were deleted or updated. This is
    /// used to perform fast conflict resolution.
    pub fn with_affected_rows(mut self, affected_rows: RowAddrTreeMap) -> Self {
        self.affected_rows = Some(affected_rows);
        self
    }

    /// Supply the number of rows newly inserted by the staged write. A pure
    /// UPDATE relocates rows but inserts zero new logical rows.
    ///
    /// ```
    /// use lance_table_runtime::CommitBuilder;
    /// # fn stage(count: u64) {
    /// let builder = CommitBuilder::new("memory://dataset").with_inserted_row_count(count);
    /// # }
    /// ```
    pub fn with_inserted_row_count(mut self, count: u64) -> Self {
        self.inserted_row_count = Some(count);
        self
    }

    /// Set a timeout for the commit operation.
    ///
    /// The timeout bounds the *entire* [`Self::execute`] / [`Self::execute_batch`]
    /// call, including all conflict retries — it is not applied per attempt.
    /// Pass `None` to disable the timeout entirely.
    ///
    /// The default is 30 minutes (see [`DEFAULT_COMMIT_TIMEOUT`]).
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidInput`] if `timeout` is `Some(Duration::ZERO)` (raised
    ///   when [`Self::execute`] is called, not here).
    /// - [`Error::Timeout`] if the operation does not complete within the
    ///   timeout.
    pub fn with_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.timeout = timeout;
        self
    }

    /// provide Configuration key-value pairs associated with this transaction.
    /// This is used to store metadata about the transaction, such as commit messages, engine information, etc.
    /// this properties map will be persisted as a part of the transaction object
    pub fn with_transaction_properties(
        mut self,
        transaction_properties: HashMap<String, String>,
    ) -> Self {
        self.transaction_properties = Some(Arc::new(transaction_properties));
        self
    }

    /// Deduplicate an [`Operation::Append`] by a property in
    /// [`Transaction::transaction_properties`]. The property value must be nonempty.
    ///
    /// Use the same property name, value and original `read_version` on every
    /// submission of a logical append. If an append with the same property value
    /// has already committed on this branch after `read_version`, the call returns
    /// an error with [`Error::append_already_committed_version`] and publishes no
    /// version. The first append wins even when the staged fragments differ. It
    /// may also reference the same staged files. Use distinct values for distinct
    /// appends, and retain the base version and intervening history for as long
    /// as the append can be retried. If there is a gap and no known match, the
    /// commit fails.
    ///
    /// A committed append is matched by its stored property, including appends
    /// written before this option was introduced. Every writer submitting the
    /// logical append concurrently must use the option. This is for individual
    /// and batched, non-detached appends to an existing dataset. A batch
    /// commit merges its transactions into one keyed append, so every
    /// transaction in the batch must carry the property with the same value,
    /// identifying the whole batch as one logical append.
    ///
    /// ```
    /// # use lance_table_runtime::CommitBuilder;
    /// let builder = CommitBuilder::new("memory://").with_append_idempotency_property("job_id");
    /// ```
    pub fn with_append_idempotency_property(mut self, property: impl Into<String>) -> Self {
        self.append_idempotency_property = Some(property.into());
        self
    }

    /// Configure this commit as the second step of a stable row ID migration.
    ///
    /// Sets `use_stable_row_ids = true` and supplies the `next_row_id` that was
    /// computed during the first migration commit. This bypasses the normal
    /// "cannot enable stable row IDs on an existing dataset" check so that the
    /// flag can be activated without creating the dataset from scratch.
    pub fn with_stable_row_id_migration_activation(mut self, next_row_id: u64) -> Self {
        self.manifest_config = self.manifest_config.with_migration_next_row_id(next_row_id);
        self
    }

    pub fn with_non_reusable_field_id_migration_activation(mut self) -> Self {
        self.manifest_config = self
            .manifest_config
            .with_activate_non_reusable_field_ids(true);
        self
    }

    /// Mark this commit as the last step of the host's deep clone, which has
    /// already copied the source's data, deletion and index files to the
    /// destination.
    ///
    /// A deep `Operation::Clone` points every file at the destination but the
    /// commit itself copies nothing, so it is rejected unless this is set.
    pub fn with_deep_clone_files_copied(mut self) -> Self {
        self.deep_clone_files_copied = true;
        self
    }

    /// Pin the raw index entries used to plan the deep clone's file copies.
    #[doc(hidden)]
    pub fn with_deep_clone_indices(mut self, indices: &'a [IndexMetadata]) -> Self {
        self.deep_clone_indices = Some(indices);
        self
    }

    /// Create the table keeping an existing table's field IDs.
    pub fn with_inherited_field_ids(mut self) -> Self {
        self.inherited_field_ids = true;
        self
    }

    /// Opt in to committing an action-based transaction.
    ///
    /// Transaction V2 -- a [`Transaction`] whose operation is a
    /// [`CompositeOperation`](lance_table::transaction::action::CompositeOperation)
    /// -- is experimental for now: this API may change, and not every
    /// operation can be expressed as actions yet.
    /// The format it writes is not experimental.
    ///
    /// Without this opt-in, [`Self::execute`] rejects such a transaction with
    /// [`Error::NotSupported`]. The opt-in has no effect on any other operation.
    ///
    /// # Compatibility
    ///
    /// Any reader can open and scan a dataset version committed this way: the
    /// inline transaction lives in a manifest field older readers ignore
    /// ([#9482]). Lance before v14.0.0 fails only when it decodes the
    /// transaction itself, to read the transaction history or to check a
    /// concurrent commit for conflicts. For conflict checking, that failure
    /// aborts the older writer's commit, which is the safe outcome.
    ///
    /// [#9482]: https://github.com/lance-format/lance/pull/9482
    ///
    /// ```
    /// # use lance_table_runtime::CommitBuilder;
    /// # use lance_table_runtime::Table;
    /// # use lance_core::Result;
    /// # use lance_table::transaction::Transaction;
    /// # use std::sync::Arc;
    /// # async fn commit(dataset: Arc<Table>, transaction: Transaction) -> Result<Table> {
    /// CommitBuilder::new(dataset)
    ///     .with_experimental_composite_operations(true)
    ///     .execute(transaction)
    ///     .await
    /// # }
    /// ```
    pub fn with_experimental_composite_operations(mut self, allow: bool) -> Self {
        self.allow_composite_operations = allow;
        self
    }

    /// Publish only if `version` is still the latest version, with no rebase or retry.
    ///
    /// `version` must equal the transaction's read version. Detached commits and
    /// new datasets ignore it.
    pub fn with_expected_latest_version(mut self, version: u64) -> Self {
        self.expected_latest_version = Some(version);
        self
    }

    /// Commit only to the table and branch that `snapshot` was read from.
    ///
    /// A transaction names the version it read by number. If the table or branch
    /// was deleted and recreated since, that number can name a version the writer
    /// never saw. With a snapshot, the commit then fails. Versions committed since
    /// the snapshot are handled as in any other commit.
    ///
    /// # Errors
    ///
    /// - [`Error::DatasetNotFound`] if the table was deleted or recreated, or
    ///   [`Error::RefConflict`] if only one of the two tables has a table UUID.
    /// - [`Error::RefNotFound`] if the branch was deleted or recreated. This includes
    ///   a branch that was deleted with its table.
    /// - [`Error::VersionNotFound`] if the version that was read was removed. If the
    ///   table has no table UUID, this can also mean that it was recreated.
    /// - [`Error::InvalidInput`] if the transaction read another version, or the
    ///   destination is another branch.
    /// - [`Error::NotSupported`] for [`Self::with_detached`], [`Self::execute_batch`]
    ///   and [`Self::execute_with_decision`].
    ///
    /// Storage cannot check the history and write the manifest in one step. If the
    /// branch is recreated between the two, the version can be written although the
    /// commit returns [`Error::RefNotFound`]. If the table is recreated between
    /// the two, a commit to the main branch can succeed.
    ///
    /// See [`Table::read_snapshot`] for an example.
    pub fn with_read_snapshot(mut self, snapshot: ReadSnapshot) -> Self {
        self.read_snapshot = Some(snapshot);
        self
    }

    fn refuse_read_snapshot(&self, commit: &str) -> Result<()> {
        if self.read_snapshot.is_some() {
            return Err(Error::not_supported(format!(
                "{commit} does not support a read snapshot"
            )));
        }
        Ok(())
    }

    /// Use the supplied user index implementation during this commit.
    pub fn with_index_hook(mut self, hook: Arc<dyn CommitIndexHook>) -> Self {
        self.index_hook = Some(hook);
        self
    }

    pub(crate) fn with_reclaim_on_loss(mut self, reclaim_on_loss: ReclaimOnLoss) -> Self {
        self.reclaim_on_loss = reclaim_on_loss;
        self
    }

    /// Attach uncommitted storage artifacts to reclaim best-effort if the commit
    /// is confirmed not to have published.
    ///
    /// Artifacts are not reclaimed when [`Self::with_append_idempotency_property`]
    /// is set, because a replay may reference files already published by an
    /// earlier attempt.
    pub fn with_artifacts(mut self, artifacts: CommitArtifacts) -> Self {
        if artifacts.reclaim_minted_index_dirs {
            self.reclaim_on_loss = ReclaimOnLoss::MintedIndexDirs;
        }
        if !artifacts.is_empty() {
            self.artifacts = Some(artifacts);
        }
        self
    }

    #[doc(hidden)]
    pub fn for_table(&self, table: Arc<Table>) -> Self {
        let mut cloned = self.clone();
        cloned.dest = CommitDestination::Table(table);
        cloned.artifacts = None;
        cloned
    }

    async fn bind_catalog(
        table: &Arc<Table>,
        handler: &Arc<dyn CommitHandler>,
        read_version: u64,
    ) -> Result<Arc<Table>> {
        let mut table = table.clone();
        // A one-commit decorator may delegate only publication and tag
        // resolution. Keep the existing catalog responsible for reads.
        if table.state.commit_handler.version_tag_resolver().is_none()
            && handler.version_tag_resolver().is_some()
        {
            let table = Arc::make_mut(&mut table);
            // A staged operation may have read another version through the
            // original handler. Resolve that snapshot before switching catalogs
            // so prepare_managed_history can compare it with the registered one.
            if read_version != 0 && read_version != table.manifest.version {
                table.view().ensure_branch_exists().await?;
                let (manifest, location) =
                    super::transactions::read_rebase_parent_manifest(table, read_version).await?;
                table.set_manifest(Arc::new(manifest), location);
            }
            table.state.commit_handler = handler.clone();
            table.state.clear_loaded_index_metadata();
            table
                .refs
                .rebind(table.state.storage.clone(), handler.clone());
        }
        Ok(table)
    }

    /// Bind the starting snapshot for both decision loops, including a callback
    /// that returns without submitting a transaction.
    #[doc(hidden)]
    pub async fn decision_table(&self) -> Result<Table> {
        self.refuse_read_snapshot("execute_with_decision")?;
        let CommitDestination::Table(table) = &self.dest else {
            return Err(Error::invalid_input(
                "execute_with_decision requires a Table destination",
            ));
        };
        let handler = table
            .state
            .resolve_commit_handler(self.commit_handler.as_ref())?;
        let mut table = Arc::unwrap_or_clone(
            Self::bind_catalog(table, &handler, table.manifest.version).await?,
        );
        super::transactions::prepare_managed_history(&mut table).await?;
        Ok(table)
    }

    /// Publish a transaction decided against the current table, re-running the
    /// callback on the advanced version when a pinned decision hits a
    /// concurrent commit within the attempt budget.
    pub async fn execute_with_decision<F, Fut>(self, decide: F) -> Result<Table>
    where
        F: FnMut(Table) -> Fut,
        Fut: std::future::Future<Output = Result<CommitDecision>>,
    {
        let table = self.decision_table().await?;
        let manifest_config = self.manifest_config.clone();
        run_decision_loop(
            commit_attempt_budget(&self.commit_config),
            table,
            |table| table.manifest.version,
            decide,
            |table, prepared, max_retries, expected_latest_version| {
                let mut builder = self.for_table(Arc::new(table));
                if let Some(max_retries) = max_retries {
                    builder = builder.with_remaining_retries(max_retries);
                }
                if !prepared.artifacts.is_empty() {
                    builder = builder.with_artifacts(prepared.artifacts);
                }
                if let Some(expected) = expected_latest_version {
                    builder = builder.with_expected_latest_version(expected);
                }
                builder.execute(prepared.transaction)
            },
            |table, tx| {
                let manifest_config = manifest_config.clone();
                async move { check_versions_since_read(&table, &tx, &manifest_config).await }
            },
        )
        .await
    }

    /// Publish the transaction and return the committed snapshot.
    pub async fn execute(self, transaction: Transaction) -> Result<Table> {
        self.execute_with_lifecycle(transaction, None).await
    }

    /// [`Self::execute`], also returning what the conflict resolver counted for
    /// this commit.
    pub async fn execute_with_stats(
        self,
        transaction: Transaction,
    ) -> Result<(Table, CommitStats)> {
        self.execute_commit(transaction, None, None, None).await
    }

    #[doc(hidden)]
    pub async fn execute_with_lifecycle(
        self,
        transaction: Transaction,
        lifecycle: Option<&dyn CommitLifecycleHook>,
    ) -> Result<Table> {
        self.execute_with_publication(transaction, lifecycle, None)
            .await
    }

    /// [`Self::execute_with_lifecycle`], also returning what the conflict
    /// resolver counted for this commit.
    #[doc(hidden)]
    pub async fn execute_with_lifecycle_and_stats(
        self,
        transaction: Transaction,
        lifecycle: Option<&dyn CommitLifecycleHook>,
    ) -> Result<(Table, CommitStats)> {
        self.execute_commit(transaction, lifecycle, None, None)
            .await
    }

    /// Publish a clone using the opened source snapshot named by the transaction.
    #[doc(hidden)]
    pub async fn execute_with_clone_source(
        self,
        transaction: Transaction,
        lifecycle: &dyn CommitLifecycleHook,
        source: &Table,
    ) -> Result<Table> {
        self.execute_commit(transaction, Some(lifecycle), None, Some(source))
            .await
            .map(|(table, _)| table)
    }

    pub(crate) async fn execute_with_publication(
        self,
        transaction: Transaction,
        lifecycle: Option<&dyn CommitLifecycleHook>,
        publication: Option<&mut ManifestPublication>,
    ) -> Result<Table> {
        self.execute_commit(transaction, lifecycle, publication, None)
            .await
            .map(|(table, _)| table)
    }

    pub(crate) async fn execute_commit(
        mut self,
        transaction: Transaction,
        lifecycle: Option<&dyn CommitLifecycleHook>,
        mut publication: Option<&mut ManifestPublication>,
        source_table: Option<&Table>,
    ) -> Result<(Table, CommitStats)> {
        let timeout = self.timeout;
        if let Some(t) = timeout
            && t.is_zero()
        {
            if let Some(pending) = &self.pending_data_uploads {
                let _ = pending.wait_all().await;
            }
            if self.append_idempotency_property.is_none()
                && let Some(artifacts) = self.artifacts.take()
                && let Some((store, base)) = self.resolve_early_cleanup_target().await
            {
                let base_ids = artifact_base_ids(&artifacts);
                let mut base_targets = artifact_base_targets(&artifacts);
                populate_base_cleanup_targets(self.dest.table(), &base_ids, &mut base_targets)
                    .await;
                artifacts
                    .reclaim_with_base_targets(store.as_ref(), &base, &base_targets)
                    .await;
            }
            return Err(Error::invalid_input(
                "CommitBuilder timeout must be non-zero; pass `None` to disable",
            ));
        }
        // Box the inner future so wrapping it in `tokio::time::Timeout` does
        // not deepen the future type — downstream `async fn`s that await
        // `execute` otherwise hit the compiler's layout-query depth limit.
        let mut fallback_publication = ManifestPublication::NotPublished;
        let timed_out = {
            let pub_ref = match publication.as_deref_mut() {
                Some(p) => p,
                None => &mut fallback_publication,
            };
            *pub_ref = ManifestPublication::NotPublished;
            let fut = Box::pin(self.execute_inner(transaction, lifecycle, pub_ref, source_table));
            match timeout {
                Some(t) => tokio::time::timeout(t, fut).await.map_err(|_| ()),
                None => Ok(fut.await),
            }
        };
        match timed_out {
            Ok(res) => res,
            Err(()) => {
                // The timeout drops the commit wherever it was, including
                // after the manifest landed. Report that as unknown rather
                // than leaving the caller's previous verdict standing.
                if let Some(publication) = publication {
                    *publication = ManifestPublication::Unknown;
                }
                Err(Error::timeout(format!(
                    "Commit timed out after {:?}. Increase the timeout via \
                     CommitBuilder::with_timeout or pass `None` to disable.",
                    timeout.unwrap()
                )))
            }
        }
    }

    async fn resolve_early_cleanup_target(&self) -> Option<(Arc<Storage>, Path)> {
        if let Some(table) = self.dest.table() {
            return Some((table.state.storage.clone(), table.state.base.clone()));
        }
        if let (CommitDestination::Uri(uri), Some(store)) = (&self.dest, &self.storage) {
            let session = self.session.clone().unwrap_or_default();
            if let Ok(base) = Storage::extract_path_from_uri(session.store_registry(), uri) {
                return Some((store.clone(), base));
            }
        }
        None
    }

    async fn execute_inner(
        mut self,
        transaction: Transaction,
        lifecycle: Option<&dyn CommitLifecycleHook>,
        publication: &mut ManifestPublication,
        source_table: Option<&Table>,
    ) -> Result<(Table, CommitStats)> {
        // Keyed idempotent appends may replay files already published by an
        // earlier attempt, so `NotPublished` on this call never proves those
        // files are unreferenced.
        let artifacts = self
            .append_idempotency_property
            .is_none()
            .then(|| self.artifacts.take())
            .flatten();
        let artifact_base_ids = artifacts
            .as_ref()
            .map(artifact_base_ids)
            .unwrap_or_default();
        let early_target = if artifacts.is_some() {
            self.resolve_early_cleanup_target().await
        } else {
            None
        };
        let mut base_targets = artifacts
            .as_ref()
            .map(artifact_base_targets)
            .unwrap_or_default();
        populate_base_cleanup_targets(self.dest.table(), &artifact_base_ids, &mut base_targets)
            .await;
        let pending_for_cleanup = self.pending_data_uploads.clone();
        let mut resolved_target: Option<(Arc<Storage>, Path)> = None;
        let result = Box::pin(self.execute_attempt(
            transaction,
            lifecycle,
            publication,
            source_table,
            &mut resolved_target,
            &artifact_base_ids,
            &mut base_targets,
        ))
        .await;
        if result.is_err()
            && *publication == ManifestPublication::NotPublished
            && let Some(artifacts) = artifacts
            && let Some((store, base)) = resolved_target.or(early_target)
        {
            if let Some(pending) = &pending_for_cleanup {
                let _ = pending.wait_all().await;
            }
            artifacts
                .reclaim_with_base_targets(store.as_ref(), &base, &base_targets)
                .await;
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_attempt(
        mut self,
        transaction: Transaction,
        lifecycle: Option<&dyn CommitLifecycleHook>,
        publication: &mut ManifestPublication,
        source_table: Option<&Table>,
        resolved_target: &mut Option<(Arc<Storage>, Path)>,
        artifact_base_ids: &HashSet<u32>,
        resolved_base_targets: &mut ArtifactBaseTargets,
    ) -> Result<(Table, CommitStats)> {
        if matches!(transaction.operation, Operation::CompositeOperation(_))
            && !self.allow_composite_operations
        {
            return Err(Error::not_supported_source(
                "Transaction V2 is experimental; a CompositeOperation can only be \
                 committed after opting in with \
                 CommitBuilder::with_experimental_composite_operations"
                    .into(),
            ));
        }
        // Read version 0 makes the commit substitute the handle's version, so an
        // action set on an existing dataset would be judged against a version it
        // never read. For a new dataset (destination is a URI, not a table) read
        // version 0 is the create: the action set is applied onto an empty seed
        // manifest. The destination is resolved below; a URI that turns out to
        // name an existing table is rejected there.
        if matches!(transaction.operation, Operation::CompositeOperation(_))
            && transaction.read_version == 0
            && self.dest.table().is_some()
        {
            return Err(Error::invalid_input(
                "an action set must name the version it read: a CompositeOperation \
                 transaction cannot have read version 0",
            ));
        }
        ensure_prepared_on_published(&transaction)?;
        if self.detached {
            self.refuse_read_snapshot("a detached commit")?;
        }
        if let Some(snapshot) = &self.read_snapshot
            && snapshot.version() != transaction.read_version
        {
            return Err(Error::invalid_input(format!(
                "the read snapshot is of version {}, but the transaction read version {}",
                snapshot.version(),
                transaction.read_version
            )));
        }
        let hooks = CommitHooks {
            index: self.index_hook.as_deref(),
            lifecycle,
        };
        let append_idempotency_key = if let Some(property) =
            self.append_idempotency_property.as_deref()
        {
            if self.detached
                || transaction.read_version == 0
                || is_detached_version(transaction.read_version)
                || !matches!(transaction.operation, Operation::Append { .. })
            {
                return Err(Error::invalid_input(
                    "append idempotency requires a non-detached Append based on an existing version",
                ));
            }
            let value = transaction
                .transaction_properties
                .as_deref()
                .and_then(|properties| properties.get(property))
                .filter(|value| !value.is_empty())
                .ok_or_else(|| {
                    Error::invalid_input(format!(
                        "append idempotency requires a nonempty transaction property {property:?}"
                    ))
                })?;
            Some(AppendIdempotencyKey { property, value })
        } else {
            None
        };

        // A definitions list is a commit-time input for UpdateConfig alone. Every
        // other operation is refused here, before any path is chosen: the
        // new-dataset paths never reach the manifest builder's own check.
        if self.manifest_config.clustering_definitions().is_some()
            && !matches!(transaction.operation, Operation::UpdateConfig { .. })
        {
            return Err(Error::invalid_input(
                "a complete clustering definitions list can only be committed with UpdateConfig",
            ));
        }
        if matches!(
            transaction.operation,
            Operation::Clone {
                is_shallow: false,
                ..
            }
        ) && !self.deep_clone_files_copied
        {
            return Err(Error::invalid_input(
                "A deep Clone cannot be committed directly: the commit does not copy the \
                 source files, so the new dataset would reference files that do not exist. \
                 Use deep_clone instead.",
            ));
        }
        // Also reached by Clone transactions built outside `shallow_clone`,
        // `deep_clone` and `create_branch`, which check their source earlier.
        if let Operation::Clone { ref_version, .. } = &transaction.operation {
            crate::refs::ensure_clone_source_attached(*ref_version)?;
        }

        let session = self
            .session
            .or_else(|| self.dest.table().map(|ds| ds.session()))
            .unwrap_or_default();

        // Store used to read the source manifest for a clone (see with_source_store).
        let source_store = self.source_store.clone();

        let (storage, base_path, commit_handler) = match &self.dest {
            CommitDestination::Table(dataset) => (
                dataset.state.storage.clone(),
                dataset.state.base.clone(),
                dataset
                    .state
                    .resolve_commit_handler(self.commit_handler.as_ref())?,
            ),
            CommitDestination::Uri(uri) => {
                let commit_handler = match (&self.storage, &self.commit_handler) {
                    // Insert supplies a store and its already resolved handler.
                    (Some(_), Some(handler)) => Some(handler.clone()),
                    (_, handler) => {
                        let handler = validate_commit_handler_override(
                            uri,
                            handler.clone(),
                            &self.store_params,
                        )?;
                        if handler.is_none()
                            && Url::parse(uri).is_ok_and(|url| url.scheme() == "s3+ddb")
                        {
                            // Preserve the URI's coordinator and its validation before
                            // looking up a data store, even without the AWS provider.
                            Some(commit_handler_from_url(uri, &self.store_params).await?)
                        } else {
                            handler
                        }
                    }
                };
                let (storage, base_path) = if let Some(passed_store) = self.storage {
                    (
                        passed_store,
                        Storage::extract_path_from_uri(session.store_registry(), uri)?,
                    )
                } else {
                    Storage::from_uri_and_params(
                        session.store_registry(),
                        uri,
                        &self.store_params.clone().unwrap_or_default(),
                    )
                    .await?
                };
                let commit_handler = match commit_handler {
                    Some(handler) => handler,
                    None => {
                        commit_handler_from_url_and_store(uri, &self.store_params, &storage).await?
                    }
                };
                (storage, base_path, commit_handler)
            }
        };
        *resolved_target = Some((storage.clone(), base_path.clone()));

        // Validation must see the same per-base bindings as the returned table.
        if let CommitDestination::Table(dataset) = &mut self.dest
            && let Some(extra) = &self.base_store_params
        {
            let state = &mut Arc::make_mut(dataset).state;
            let params = state.base_store_params.get_or_insert_with(Default::default);
            Arc::make_mut(params).extend(extra.iter().map(|(k, v)| (k.clone(), v.clone())));
            state.clear_base_stores();
        }
        let dest = match &self.dest {
            CommitDestination::Table(dataset) => {
                let version = if self.detached {
                    dataset.manifest.version
                } else {
                    transaction.read_version
                };
                let mut bound = Self::bind_catalog(dataset, &commit_handler, version).await?;
                if !Arc::ptr_eq(&bound.state.session, &session) {
                    Arc::make_mut(&mut bound).state.set_session(session.clone());
                }
                CommitDestination::Table(bound)
            }
            CommitDestination::Uri(uri) => {
                // Check if it already exists.
                let mut builder = TableBuilder::from_uri(uri)
                    .with_store_params(self.store_params.clone().unwrap_or_default())
                    .with_session(session.clone());
                if let Some(handler) = &self.commit_handler {
                    builder = builder.with_commit_handler(handler.clone());
                }
                if let Some(base_store_params) = &self.base_store_params {
                    for (base_path, store_params) in base_store_params.iter() {
                        builder = builder.with_base_store_params(base_path, store_params.clone());
                    }
                }

                // If we are using a detached version, we need to load the dataset.
                // Otherwise, we are writing to the main history, and need to check
                // out the latest version.
                if is_detached_version(transaction.read_version) {
                    builder = builder.with_version(transaction.read_version)
                }

                match builder.load().await {
                    Ok(dataset) => CommitDestination::Table(Arc::new(dataset)),
                    Err(Error::DatasetNotFound { .. } | Error::NotFound { .. }) => {
                        CommitDestination::Uri(uri)
                    }
                    Err(e) => return Err(e),
                }
            }
        };
        // A destination that was just loaded from a URI now has its base
        // bindings; remember them so a failure later in this attempt can
        // reclaim base-scoped artifacts through the right stores.
        populate_base_cleanup_targets(dest.table(), artifact_base_ids, resolved_base_targets).await;

        let dest = match (&self.read_snapshot, dest) {
            (Some(snapshot), CommitDestination::Table(table)) => {
                let table = snapshot.checkout(&table, storage.clone()).await?;
                CommitDestination::Table(Arc::new(table))
            }
            (Some(snapshot), CommitDestination::Uri(uri)) => {
                return Err(snapshot.missing_destination(uri));
            }
            (None, dest) => dest,
        };

        // Insert stages an Overwrite transaction when the destination is missing.
        // Another writer can create the table before this second lookup.
        if let Some(dataset) = dest.table() {
            match self.initial_insert_mode {
                Some(WriteMode::Create) => return Err(Error::dataset_already_exists(dest.uri())),
                Some(WriteMode::Append) => {
                    return Err(Error::retryable_commit_conflict_source(
                        dataset.version_id(),
                        "The table was created while preparing an append. Retry against the new table.".into(),
                    ));
                }
                Some(WriteMode::Overwrite) | None => {}
            }
        }

        // A clone creates a new dataset. The destination may have appeared
        // after the caller's preflight; never rebase a clone onto its winner.
        if dest.table().is_some() && matches!(transaction.operation, Operation::Clone { .. }) {
            return Err(Error::dataset_already_exists(dest.uri()));
        }

        // A clone copies its source's manifest instead of building one, so the
        // activation below would never reach it. Refuse rather than create a
        // clone that silently reuses field IDs.
        if self.use_non_reusable_field_ids
            && matches!(transaction.operation, Operation::Clone { .. })
        {
            return Err(Error::invalid_input(
                "use_non_reusable_field_ids does not apply to a clone, which keeps its \
                 source's field ID setting; call migrate_to_non_reusable_field_ids on the \
                 clone instead",
            ));
        }

        if matches!(transaction.operation, Operation::CompositeOperation(_))
            && transaction.read_version == 0
            && dest.table().is_some()
        {
            return Err(Error::invalid_input(
                "an action set must name the version it read: a CompositeOperation \
                 transaction cannot have read version 0",
            ));
        }

        // A create may be expressed as a V2 action set (read version 0); every
        // other action set, like every other operation besides Overwrite and
        // Clone, needs an existing dataset.
        let creates_dataset =
            matches!(
                transaction.operation,
                Operation::Overwrite { .. } | Operation::Clone { .. }
            ) || (matches!(transaction.operation, Operation::CompositeOperation(_))
                && transaction.read_version == 0);
        if dest.table().is_none() && !creates_dataset {
            return Err(Error::dataset_not_found(
                base_path.to_string(),
                "The dataset must already exist unless the operation is Overwrite".into(),
            ));
        }

        let metadata_cache = match &dest {
            CommitDestination::Table(table) => table.state.metadata_cache.clone(),
            CommitDestination::Uri(uri) => Arc::new(session.metadata_cache().for_dataset(uri)),
        };

        let manifest_naming_scheme = if let Some(ds) = dest.table() {
            ds.state.manifest_location.naming_scheme
        } else if self.enable_v2_manifest_paths {
            ManifestNamingScheme::V2
        } else {
            ManifestNamingScheme::V1
        };

        let manifest_config = if self.manifest_config.migration_next_row_id().is_some() {
            // Migration activation always enables stable row IDs regardless of
            // the current dataset state (already implied by `with_migration_next_row_id`).
            self.manifest_config
        } else {
            let use_stable_row_ids = match dest.table() {
                Some(ds) => ds.manifest.uses_stable_row_ids(),
                None => self.use_stable_row_ids.unwrap_or(false),
            };
            self.manifest_config
                .with_use_stable_row_ids(use_stable_row_ids)
        };
        let manifest_config = if self.use_non_reusable_field_ids && dest.table().is_none() {
            manifest_config.with_activate_non_reusable_field_ids(true)
        } else {
            manifest_config
        };

        let mut commit_stats = CommitStats::default();
        let (manifest, manifest_location) = if let Some(dataset) = dest.table() {
            if self.detached {
                if matches!(manifest_naming_scheme, ManifestNamingScheme::V1) {
                    return Err(Error::not_supported_source(
                        "detached commits cannot be used with v1 manifest paths".into(),
                    ));
                }
                if let Some(pending) = &self.pending_data_uploads {
                    pending.wait_all().await?;
                }
                let mut options = CommitTransactionOptions::new(
                    &manifest_config,
                    &self.commit_config,
                    manifest_naming_scheme,
                )
                .with_retry_timeout(self.retry_timeout)
                .with_reclaim_on_loss(self.reclaim_on_loss);
                options.publication = Some(publication);
                commit_detached_transaction(
                    dataset,
                    storage.as_ref(),
                    commit_handler.as_ref(),
                    &transaction,
                    options,
                    hooks,
                )
                .await?
            } else {
                let mut options = CommitTransactionOptions::new(
                    &manifest_config,
                    &self.commit_config,
                    manifest_naming_scheme,
                )
                .with_retry_timeout(self.retry_timeout)
                .with_reclaim_on_loss(self.reclaim_on_loss)
                .with_allow_overwrite_rebase(self.allow_overwrite_rebase)
                .with_pending_data_uploads(self.pending_data_uploads.clone())
                .with_affected_rows(self.affected_rows.as_ref())
                .with_inserted_row_count(self.inserted_row_count)
                .with_append_idempotency_key(append_idempotency_key)
                .with_read_snapshot(self.read_snapshot.as_ref());
                options.publication = Some(publication);
                // Catalog binding and read-snapshot checkout can replace the
                // caller's handle with the predecessor of the new commit.
                if matches!(transaction.operation, Operation::Restore { .. }) {
                    options.restore_source = self.dest.table();
                }
                if let Some(version) = self.expected_latest_version {
                    options = options.with_expected_latest_version(version);
                }
                let (manifest, location, stats) = commit_transaction_with_stats(
                    dataset,
                    storage.as_ref(),
                    commit_handler.as_ref(),
                    &transaction,
                    options,
                    hooks,
                )
                .await?;
                commit_stats = stats;
                (manifest, location)
            }
        } else if self.detached {
            // I think we may eventually want this, and we can probably handle it, but leaving a TODO for now
            return Err(Error::not_supported_source(
                "detached commits cannot currently be used to create new datasets".into(),
            ));
        } else {
            if let Some(pending) = &self.pending_data_uploads {
                pending.wait_all().await?;
            }
            commit_new_dataset_with_publication(
                storage.as_ref(),
                source_store.as_deref(),
                &commit_handler,
                &base_path,
                &dest.uri(),
                &transaction,
                &manifest_config,
                manifest_naming_scheme,
                metadata_cache.as_ref(),
                session.clone(),
                self.inherited_field_ids,
                self.enable_table_uuid,
                hooks,
                Some(publication),
                source_table,
                self.deep_clone_indices,
                self.store_params.as_ref(),
                self.base_store_params.as_deref(),
            )
            .await?
        };

        info!(
            target: TRACE_DATASET_EVENTS,
            event=DATASET_COMMITTED_EVENT,
            uri=dest.uri(),
            read_version=transaction.read_version,
            committed_version=manifest.version,
            detached=self.detached,
            operation=&transaction.operation.name()
        );

        match &self.dest {
            CommitDestination::Table(dataset) => {
                let mut committed = dataset.as_ref().clone();
                committed.set_manifest(Arc::new(manifest), manifest_location);
                if !Arc::ptr_eq(&committed.state.session, &session) {
                    committed.state.set_session(session);
                }
                Ok((committed, commit_stats))
            }
            CommitDestination::Uri(uri) => {
                let refs = Refs::new(
                    storage.clone(),
                    commit_handler.clone(),
                    BranchLocation {
                        path: base_path.clone(),
                        uri: uri.to_string(),
                        branch: manifest.branch.clone(),
                    },
                );
                let branch_identifier = if let Some(dataset) = dest.table() {
                    ensure_branch_exists_after_publish(dataset, manifest.version).await?;
                    dataset.state.branch_identifier.clone()
                } else {
                    Arc::new(
                        refs.branches()
                            .get_identifier(manifest.branch.as_deref())
                            .await
                            .map_err(|error| {
                                map_branch_error_after_publish(manifest.version, error)
                            })?,
                    )
                };
                let table_state = TableState::new(
                    storage,
                    base_path,
                    uri.to_string(),
                    &manifest,
                    manifest_location,
                    session,
                    metadata_cache,
                    commit_handler,
                    branch_identifier,
                    None,
                    self.store_params.clone(),
                    self.base_store_params.clone(),
                );
                Ok((
                    Table::from_parts(table_state, Arc::new(manifest), refs),
                    commit_stats,
                ))
            }
        }
    }

    /// Commit a set of transactions as a single new version.
    ///
    /// <div class="warning">
    ///   Only works for append transactions right now. Other kinds of transactions
    ///   will be supported in the future.
    /// </div>
    ///
    /// Without [`Self::with_append_idempotency_property`], a re-submission of
    /// the same transactions after an ambiguous outcome (a lost response or a
    /// timeout that fired after the manifest landed) appends every fragment a
    /// second time. With the property set, the merged append is keyed like an
    /// individual append: every transaction in the batch must carry the
    /// property with the same nonempty value identifying the batch, and a
    /// re-submission reports the winning version with
    /// [`Error::append_already_committed_version`] instead of duplicating.
    pub async fn execute_batch(self, transactions: Vec<Transaction>) -> Result<BatchCommitResult> {
        self.execute_batch_with_lifecycle(transactions, None).await
    }

    #[doc(hidden)]
    pub async fn execute_batch_with_lifecycle(
        self,
        transactions: Vec<Transaction>,
        lifecycle: Option<&dyn CommitLifecycleHook>,
    ) -> Result<BatchCommitResult> {
        self.refuse_read_snapshot("execute_batch")?;
        if transactions.is_empty() {
            return Err(Error::invalid_input_source(
                "No transactions to commit".into(),
            ));
        }
        if transactions
            .iter()
            .any(|t| !matches!(t.operation, Operation::Append { .. }))
        {
            return Err(Error::not_supported_source(
                "Only append transactions are supported in batch commits".into(),
            ));
        }

        for tx in &transactions {
            ensure_prepared_on_published(tx)?;
        }

        // A keyed batch extends the keyed-append mechanism to the merged
        // transaction: a retry after an ambiguous outcome re-submits the same
        // logical batch, and the commit loop recognizes it by the forwarded
        // property instead of appending every fragment a second time.
        let mut batch_key: Option<(&str, &str)> = None;
        if let Some(property) = self.append_idempotency_property.as_deref() {
            if self.detached
                || transactions
                    .iter()
                    .any(|t| t.read_version == 0 || is_detached_version(t.read_version))
            {
                return Err(Error::invalid_input(
                    "append idempotency requires a non-detached Append based on an existing version",
                ));
            }
            for transaction in &transactions {
                let submitted = transaction
                    .transaction_properties
                    .as_deref()
                    .and_then(|properties| properties.get(property))
                    .filter(|value| !value.is_empty())
                    .ok_or_else(|| {
                        Error::invalid_input(format!(
                            "append idempotency requires a nonempty transaction property \
                             {property:?} on every transaction in the batch"
                        ))
                    })?;
                match batch_key {
                    None => batch_key = Some((property, submitted)),
                    Some((_, value)) if value != submitted => {
                        return Err(Error::invalid_input(format!(
                            "append idempotency keys one logical batch, but transactions \
                             carry conflicting values {value:?} and {submitted:?} for \
                             property {property:?}"
                        )));
                    }
                    Some(_) => {}
                }
            }
        }

        let read_version = transactions.iter().map(|t| t.read_version).min().unwrap();

        let transaction_properties = batch_key.map(|(property, value)| {
            Arc::new(HashMap::from([(property.to_string(), value.to_string())]))
        });
        let merged = Transaction {
            uuid: uuid::Uuid::new_v4().hyphenated().to_string(),
            operation: Operation::Append {
                fragments: transactions
                    .iter()
                    .flat_map(|t| match &t.operation {
                        Operation::Append { fragments } => fragments.clone(),
                        _ => unreachable!(),
                    })
                    .collect(),
            },
            read_version,
            tag: None,
            transaction_properties,
        };
        let dataset = self
            .execute_with_lifecycle(merged.clone(), lifecycle)
            .await?;
        Ok(BatchCommitResult {
            table: dataset,
            merged,
        })
    }
}

/// The snapshot published by a batch commit and its combined transaction.
pub struct BatchCommitResult {
    pub table: Table,
    /// The final transaction that was committed.
    pub merged: Transaction,
    // TODO: Reject conflicts that need to be retried.
    // /// Transactions that were rejected due to conflicts.
    // pub rejected: Vec<Transaction>,
}

impl std::fmt::Debug for CommitBuilder<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CommitBuilder")
            .field("dest", &self.dest)
            .field("detached", &self.detached)
            .field("commit_config", &self.commit_config)
            .field("retry_timeout", &self.retry_timeout)
            .field("timeout", &self.timeout)
            .finish_non_exhaustive()
    }
}

/// Whether a pinned commit decision should re-run on the latest version
/// after attempt `attempt` (1-based) of `budget` returned `outcome`.
#[doc(hidden)]
pub fn can_retry_on_conflict<T>(outcome: &Result<T>, attempt: u32, budget: u32) -> bool {
    attempt < budget && matches!(outcome, Err(error) if ConcurrentVersion::caused(error))
}

/// Shared retry loop for [`CommitBuilder::execute_with_decision`] across `Table`
/// and `Dataset` commits.
#[doc(hidden)]
pub async fn run_decision_loop<S, Decide, DecideFut, Commit, CommitFut, Advance, AdvanceFut>(
    budget: u32,
    mut current: S,
    version_of: impl Fn(&S) -> u64,
    mut decide: Decide,
    mut commit_one: Commit,
    mut advance: Advance,
) -> Result<S>
where
    S: Clone,
    Decide: FnMut(S) -> DecideFut,
    DecideFut: std::future::Future<Output = Result<CommitDecision>>,
    Commit: FnMut(S, PreparedCommit, Option<u32>, Option<u64>) -> CommitFut,
    CommitFut: std::future::Future<Output = Result<S>>,
    Advance: FnMut(S, Transaction) -> AdvanceFut,
    AdvanceFut: std::future::Future<Output = Result<S>>,
{
    let mut attempt = 1;
    loop {
        match decide(current.clone()).await? {
            CommitDecision::NoOp => return Ok(current),
            CommitDecision::Rebaseable(prepared) => {
                // This decision still gets its first attempt. Only the
                // remaining attempts after that one count as retries.
                let remaining_retries = (attempt > 1).then(|| budget - attempt);
                return commit_one(current, prepared, remaining_retries, None).await;
            }
            CommitDecision::PinnedToReadVersion(prepared) => {
                let read_version = version_of(&current);
                let check_tx = prepared.transaction.clone();
                let outcome = commit_one(current.clone(), prepared, None, Some(read_version)).await;
                if can_retry_on_conflict(&outcome, attempt, budget) {
                    attempt += 1;
                    current = advance(current, check_tx).await?;
                    continue;
                }
                return outcome;
            }
        }
    }
}

/// Resolve the commit handler for a table URI, checking explicit store settings.
pub async fn resolve_commit_handler(
    uri: &str,
    commit_handler: Option<Arc<dyn CommitHandler>>,
    store_params: &Option<StorageParams>,
) -> Result<Arc<dyn CommitHandler>> {
    match validate_commit_handler_override(uri, commit_handler, store_params)? {
        Some(handler) => Ok(handler),
        None => commit_handler_from_url(uri, store_params).await,
    }
}

pub fn validate_commit_handler_override(
    uri: &str,
    commit_handler: Option<Arc<dyn CommitHandler>>,
    _store_params: &Option<StorageParams>,
) -> Result<Option<Arc<dyn CommitHandler>>> {
    match commit_handler {
        None => Ok(None),
        Some(commit_handler) => {
            if uri.starts_with("s3+ddb") {
                Err(Error::invalid_input(
                    "`s3+ddb://` scheme and custom commit handler are mutually exclusive",
                ))
            } else {
                Ok(Some(commit_handler))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::record_batch;
    use rstest::rstest;

    use crate::{InsertBuilder, WriteMode, WriteParams};

    use super::*;

    #[test]
    fn test_commit_timeout_default_is_thirty_minutes() {
        let builder = CommitBuilder::new("memory://default-timeout");
        assert_eq!(builder.timeout, Some(DEFAULT_COMMIT_TIMEOUT));
        assert_eq!(DEFAULT_COMMIT_TIMEOUT, Duration::from_secs(1800));
    }

    #[test]
    fn test_commit_retry_timeout_default_is_thirty_seconds() {
        let builder = CommitBuilder::new("memory://default-retry-timeout");
        assert_eq!(builder.retry_timeout, default_commit_retry_timeout());
        assert_eq!(
            super::super::retry::DEFAULT_COMMIT_RETRY_TIMEOUT,
            Duration::from_secs(30)
        );
    }

    async fn stage_append_batch(keys: [Option<&str>; 2]) -> (Table, Vec<Transaction>) {
        let table = InsertBuilder::new("memory://")
            .execute(vec![record_batch!(("id", Int32, [0])).unwrap()])
            .await
            .unwrap();
        let mut transactions = Vec::with_capacity(keys.len());
        for (key, value) in keys.into_iter().zip([1, 2]) {
            let params = WriteParams {
                mode: WriteMode::Append,
                transaction_properties: key
                    .map(|key| Arc::new(HashMap::from([("job".to_string(), key.to_string())]))),
                ..Default::default()
            };
            let rows = record_batch!(("id", Int32, [value])).unwrap();
            let transaction = InsertBuilder::new(table.clone())
                .with_params(&params)
                .execute_uncommitted(vec![rows])
                .await
                .unwrap();
            transactions.push(transaction);
        }
        (table, transactions)
    }

    #[tokio::test]
    async fn test_execute_batch_retry_with_idempotency_key_is_deduplicated() {
        let (table, batch) = stage_append_batch([Some("batch-1"); 2]).await;
        let first = CommitBuilder::new(table.clone())
            .with_append_idempotency_property("job")
            .execute_batch(batch.clone())
            .await
            .expect("first submission commits");
        assert_eq!(first.table.manifest.version, 2);
        assert_eq!(first.table.fragments().len(), 3);
        assert_eq!(first.table.count_rows().await.unwrap(), 3);
        assert_eq!(
            first.merged.transaction_properties.as_ref().unwrap()["job"],
            "batch-1"
        );

        let batch_fragments: Vec<_> = batch
            .iter()
            .flat_map(|tx| match &tx.operation {
                Operation::Append { fragments } => fragments.clone(),
                _ => unreachable!(),
            })
            .collect();
        let Err(error) = CommitBuilder::new(table)
            .with_append_idempotency_property("job")
            .with_artifacts(CommitArtifacts::new().with_data_fragments(batch_fragments))
            .execute_batch(batch)
            .await
        else {
            panic!("replaying a keyed batch must report the existing commit");
        };
        assert_eq!(error.append_already_committed_version(), Some(2), "{error}");

        let mut latest = first.table;
        latest.checkout_latest().await.unwrap();
        assert_eq!(latest.manifest.version, 2);
        assert_eq!(latest.fragments().len(), 3);
        assert_eq!(latest.count_rows().await.unwrap(), 3);
        let taken = latest.take(&[0, 1, 2], latest.schema()).await.unwrap();
        assert_eq!(taken, record_batch!(("id", Int32, [0, 1, 2])).unwrap());
    }

    #[rstest]
    #[case::missing(None, "nonempty transaction property")]
    #[case::empty(Some(""), "nonempty transaction property")]
    #[case::conflicting(Some("batch-2"), "conflicting values")]
    #[tokio::test]
    async fn test_execute_batch_rejects_invalid_later_idempotency_key(
        #[case] key: Option<&str>,
        #[case] message: &str,
    ) {
        let (mut table, batch) = stage_append_batch([Some("batch-1"), key]).await;
        let Err(error) = CommitBuilder::new(table.clone())
            .with_append_idempotency_property("job")
            .execute_batch(batch)
            .await
        else {
            panic!("a batch with incompatible keys must fail");
        };
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
        assert!(error.to_string().contains(message), "{error}");

        table.checkout_latest().await.unwrap();
        assert_eq!(table.manifest.version, 1);
    }
}
