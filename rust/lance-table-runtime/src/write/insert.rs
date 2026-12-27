// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{RecordBatch, RecordBatchIterator};
use futures::future::join_all;
use humantime::format_duration;
use lance_core::datatypes::{NullabilityComparison, Schema};
use lance_core::memory::{ObservedOperation, OperationScope, StageReporter};
use lance_core::utils::tracing::{DATASET_WRITING_EVENT, TRACE_DATASET_EVENTS};
use lance_core::{Error, Result};
use lance_file::version::ConcreteFileVersion;
use lance_io::storage::Path;
use lance_io::storage::Storage;
use lance_io::stream::{SendableRecordBatchStream, StreamingWriteSource};
use lance_table::feature_flags::ensure_supported_writer_flags;
use lance_table::format::Fragment;
use lance_table::format::column_manifest::{
    COLUMN_GROUPS_PACK_SIZE_KEY, default_column_group_pack_size,
};
use lance_table::io::commit::{CommitHandler, commit_handler_from_url_and_store};
use lance_table::transaction::{Operation, Transaction, TransactionBuilder};
use tracing::info;

use crate::blob::{BlobPayloadInventory, prepared_to_logical_blob_schema};
use crate::commit::{
    CommitArtifacts, CommitDestination, CommitIndexHook, CommitLifecycleHook,
    validate_commit_handler_override,
};
use crate::{CommitBuilder, Table, TableBuilder, TableSession};

use super::bases::{inherit_table_bindings, resolve_registered_base_targets};
use super::create_groups::{
    build_create_actions, build_overwrite_actions, create_operation, is_v2_create, is_v2_overwrite,
    overwrite_operation, plan_create_groups, plan_group_base_ids, plan_overwrite_groups,
};
use super::schema::{
    check_write_schema_compatible, convert_stream_to_table_representation,
    resolve_effective_write_version, schema_compare_options, validate_v1_v2_append_compatibility,
    validate_write_input_schema,
};
use super::{
    ColumnGroupMode, FragmentWriteOptions, TargetBaseInfo, WriteMode, WriteParams, WriteProgressFn,
    WriteSeedHook, WriteStats,
};
use super::{
    resolve_initial_base_targets, validate_and_resolve_target_bases_with_primary, write_fragments,
};

/// Physical fragments and schema written by [`InsertBuilder`] without
/// wrapping them in a [`Transaction`].
#[derive(Debug, Clone)]
pub struct WrittenFragments {
    /// Newly written data fragments.
    pub fragments: Vec<Fragment>,
    /// Resolved write schema (including assigned field IDs and any blob promotion).
    pub schema: Schema,
    /// Effective file format version used to write the fragments.
    pub storage_version: ConcreteFileVersion,
    /// Effective write mode resolved against the destination.
    pub mode: WriteMode,
}

/// Insert or create a new dataset.
///
/// There are different variants of `execute()` methods. Those with the `_stream`
/// suffix take an iterator of data so that larger than memory data can be written
/// out. However, this eliminates optimizations that can be made when the full
/// data is known up-front.
///
/// Those with the `_uncommitted` suffix write the data files but do not commit
/// the transactions. These changes to the dataset will not be visible until
/// they are passed to the [`CommitBuilder`].
#[derive(Clone)]
pub struct InsertBuilder<'a> {
    dest: CommitDestination<'a>,
    // TODO: make these parameters a part of the builder, and add specific methods.
    params: Option<&'a WriteParams>,
    write_progress: Option<WriteProgressFn>,
    preassigned_data_file_name: Option<Arc<String>>,
    inherited_field_ids: bool,
    disable_dictionary_split: bool,
    observed: bool,
    default_session: Option<Arc<TableSession>>,
    seed_hook: Option<Arc<dyn WriteSeedHook>>,
    index_hook: Option<Arc<dyn CommitIndexHook>>,
    lifecycle_hook: Option<Arc<dyn CommitLifecycleHook>>,
}

impl<'a> InsertBuilder<'a> {
    /// Insert into an existing snapshot or open a destination by URI.
    pub fn new(dest: impl Into<CommitDestination<'a>>) -> Self {
        Self {
            dest: dest.into(),
            params: None,
            write_progress: None,
            preassigned_data_file_name: None,
            inherited_field_ids: false,
            disable_dictionary_split: false,
            observed: true,
            default_session: None,
            seed_hook: None,
            index_hook: None,
            lifecycle_hook: None,
        }
    }

    /// Set the options for fragment writing and publication.
    pub fn with_params(mut self, params: &'a WriteParams) -> Self {
        self.params = Some(params);
        self
    }

    #[doc(hidden)]
    pub fn with_preassigned_data_file_name(
        mut self,
        preassigned_data_file_name: impl Into<String>,
    ) -> Self {
        self.preassigned_data_file_name = Some(Arc::new(preassigned_data_file_name.into()));
        self
    }

    /// The input's field IDs are an existing table's, so a new table keeps them
    /// even past the limit for caller-supplied IDs. For a MemWAL generation.
    #[doc(hidden)]
    pub fn with_inherited_field_ids(mut self) -> Self {
        self.inherited_field_ids = true;
        self
    }

    /// Never starts another data file because a dictionary column outgrows its key
    /// type; the encoder's own key-type check applies instead. For a MemWAL generation,
    /// whose deletion vector and indexes address a single fragment.
    #[doc(hidden)]
    pub fn with_dictionary_split_disabled(mut self) -> Self {
        self.disable_dictionary_split = true;
        self
    }

    /// Use this session when the write options and destination supply none.
    #[doc(hidden)]
    pub fn with_default_session(mut self, session: Arc<TableSession>) -> Self {
        self.default_session = Some(session);
        self
    }

    /// Use the host's registry to collect write seeds when appending.
    pub fn with_seed_hook(mut self, hook: Arc<dyn WriteSeedHook>) -> Self {
        self.seed_hook = Some(hook);
        self
    }

    /// Use index support during manifest publication.
    pub fn with_index_hook(mut self, hook: Arc<dyn CommitIndexHook>) -> Self {
        self.index_hook = Some(hook);
        self
    }

    /// Register publication callbacks supplied by the host.
    pub fn with_lifecycle_hook(mut self, hook: Arc<dyn CommitLifecycleHook>) -> Self {
        self.lifecycle_hook = Some(hook);
        self
    }

    /// Observes no write of its own, for a write that is only one step of
    /// another operation, which reports it in a stage of its own.
    #[doc(hidden)]
    pub fn without_memory_observation(mut self) -> Self {
        self.observed = false;
        self
    }

    /// Observes the memory of the write, unless the caller opted out.
    fn observe(&self) -> Result<OperationScope> {
        if self.observed {
            OperationScope::start(ObservedOperation::Write, || None)
        } else {
            Ok(OperationScope::unobserved())
        }
    }

    /// Register a callback that is invoked after each batch of rows is written.
    ///
    /// The callback receives cumulative [`WriteStats`] and can be used to drive
    /// a progress bar or compute throughput. It must be cheap and non-blocking;
    /// spawn a task if you need async work.
    ///
    /// This overrides any `write_progress` set in [`WriteParams`].
    pub fn progress(mut self, callback: impl Fn(WriteStats) + Send + Sync + 'static) -> Self {
        self.write_progress = Some(WriteProgressFn::new(callback));
        self
    }

    fn should_overlap_data_manifest(&self, schema: Option<&lance_core::datatypes::Schema>) -> bool {
        let has_blob = schema.is_some_and(|s| {
            s.fields_pre_order()
                .any(|field| field.is_blob() || field.is_blob_v2())
        });
        self.params.is_some_and(|p| {
            p.overlap_data_manifest_write
                && matches!(p.mode, WriteMode::Append)
                && p.target_bases.is_none()
                && p.target_base_names_or_paths.is_none()
                && p.target_all_bases.is_none()
        }) && self.dest.table().is_some()
            && self.preassigned_data_file_name.is_none()
            && !has_blob
    }

    /// Execute the insert operation with the given data.
    ///
    /// This writes the data fragments and commits them into the dataset.
    pub async fn execute(&self, data: Vec<RecordBatch>) -> Result<Table> {
        let scope = self.observe()?;
        let stages = scope.stages();
        let write_stage = stages.start("write_fragments");
        let schema_hint = data
            .first()
            .and_then(|b| lance_core::datatypes::Schema::try_from(b.schema().as_ref()).ok());
        let pending = self
            .should_overlap_data_manifest(schema_hint.as_ref())
            .then(lance_io::object_writer::PendingSinglePutCollector::new);
        let write_res = self
            .write_uncommitted_fragments_impl(data, false, true, pending.clone())
            .await;
        let (written, context) = match write_res {
            Ok(ok) => ok,
            Err(err) => {
                if let Some(collector) = pending {
                    let _ = collector.wait_all().await;
                }
                return Err(err);
            }
        };
        let transaction = match Self::build_transaction(written, &context) {
            Ok(txn) => txn,
            Err(err) => {
                if let Some(collector) = pending {
                    let _ = collector.wait_all().await;
                }
                return Err(err);
            }
        };
        write_stage.complete();
        let table = self
            .do_commit_with_pending(&context, transaction, &stages, pending)
            .await?;
        scope.finish();
        Ok(table)
    }

    /// Execute the insert operation with the given stream.
    ///
    /// This writes the data fragments and commits them into the dataset.
    pub async fn execute_stream(&self, source: impl StreamingWriteSource) -> Result<Table> {
        self.execute_stream_impl(source, None).await
    }

    async fn execute_stream_impl<S: StreamingWriteSource>(
        &self,
        source: S,
        additional_sources: Option<Vec<S>>,
    ) -> Result<Table> {
        let scope = self.observe()?;
        let stages = scope.stages();
        // Started before the source is read: reading its schema reads its
        // first batch.
        let write_stage = stages.start("write_fragments");
        let (stream, schema) = source.into_stream_and_schema().await?;
        // Every partition writes with the schema inferred from the first source.
        let additional_streams = additional_sources.map(|sources| {
            sources
                .into_iter()
                .map(StreamingWriteSource::into_stream)
                .collect()
        });
        let pending = self
            .should_overlap_data_manifest(Some(&schema))
            .then(lance_io::object_writer::PendingSinglePutCollector::new);
        let write_res = self
            .write_uncommitted_fragments_stream_impl(
                stream,
                schema,
                false,
                true,
                pending.clone(),
                additional_streams,
            )
            .await;
        let (written, context) = match write_res {
            Ok(ok) => ok,
            Err(err) => {
                if let Some(collector) = pending {
                    let _ = collector.wait_all().await;
                }
                return Err(err);
            }
        };
        let transaction = match Self::build_transaction(written, &context) {
            Ok(txn) => txn,
            Err(err) => {
                if let Some(collector) = pending {
                    let _ = collector.wait_all().await;
                }
                return Err(err);
            }
        };
        write_stage.complete();
        let table = self
            .do_commit_with_pending(&context, transaction, &stages, pending)
            .await?;
        scope.finish();
        Ok(table)
    }

    /// Write contiguous partitions of one input in parallel and commit one overwrite.
    /// All partitions use the same destination snapshot and schema.
    #[doc(hidden)]
    pub async fn execute_overwrite_partitions<S: StreamingWriteSource>(
        &self,
        first: S,
        remaining: Vec<S>,
    ) -> Result<Table> {
        if !matches!(
            self.params.map(|params| params.mode),
            Some(WriteMode::Overwrite)
        ) {
            return Err(Error::invalid_input(
                "Partitioned writes require overwrite mode",
            ));
        }
        if self.preassigned_data_file_name.is_some() {
            return Err(Error::invalid_input(
                "Partitioned writes cannot share a fixed data file name",
            ));
        }
        let arrow_schema = first.arrow_schema();
        if remaining
            .iter()
            .any(|source| source.arrow_schema() != arrow_schema)
        {
            return Err(Error::invalid_input(
                "All write partitions must have the same Arrow schema",
            ));
        }

        self.execute_stream_impl(first, Some(remaining)).await
    }

    /// Write data files and return the physical [`WrittenFragments`] without
    /// wrapping them in a [`Transaction`].
    pub async fn write_uncommitted_fragments(
        &self,
        data: Vec<RecordBatch>,
    ) -> Result<WrittenFragments> {
        let scope = self.observe()?;
        let write_stage = scope.stages().start("write_fragments");
        let (written, _) = self
            .write_uncommitted_fragments_impl(data, true, false, None)
            .await?;
        write_stage.complete();
        scope.finish();
        Ok(written)
    }

    /// Write data files and return both the physical [`WrittenFragments`] and
    /// owned [`CommitArtifacts`] without wrapping them in a [`Transaction`].
    #[doc(hidden)]
    pub async fn write_uncommitted_fragments_with_artifacts(
        &self,
        data: Vec<RecordBatch>,
    ) -> Result<(WrittenFragments, CommitArtifacts)> {
        let scope = self.observe()?;
        let write_stage = scope.stages().start("write_fragments");
        let (written, context) = self
            .write_uncommitted_fragments_impl(data, true, true, None)
            .await?;
        let artifacts = Self::build_commit_artifacts(&written, &context);
        write_stage.complete();
        scope.finish();
        Ok((written, artifacts))
    }

    /// Write data files from a stream and return the physical
    /// [`WrittenFragments`] without wrapping them in a [`Transaction`].
    pub async fn write_uncommitted_fragments_stream(
        &self,
        source: impl StreamingWriteSource,
    ) -> Result<WrittenFragments> {
        let scope = self.observe()?;
        let write_stage = scope.stages().start("write_fragments");
        let (stream, schema) = source.into_stream_and_schema().await?;
        let (written, _) = self
            .write_uncommitted_fragments_stream_impl(stream, schema, true, false, None, None)
            .await?;
        write_stage.complete();
        scope.finish();
        Ok(written)
    }

    /// Write data files from a stream and return both the physical
    /// [`WrittenFragments`] and owned [`CommitArtifacts`] without wrapping
    /// them in a [`Transaction`].
    #[doc(hidden)]
    pub async fn write_uncommitted_fragments_stream_with_artifacts(
        &self,
        source: impl StreamingWriteSource,
    ) -> Result<(WrittenFragments, CommitArtifacts)> {
        let scope = self.observe()?;
        let write_stage = scope.stages().start("write_fragments");
        let (stream, schema) = source.into_stream_and_schema().await?;
        let (written, context) = self
            .write_uncommitted_fragments_stream_impl(stream, schema, true, true, None, None)
            .await?;
        let artifacts = Self::build_commit_artifacts(&written, &context);
        write_stage.complete();
        scope.finish();
        Ok((written, artifacts))
    }

    /// Write data files, but don't commit the transaction yet.
    ///
    /// Use [`CommitBuilder`] to commit the transaction.
    ///
    /// # Example: Append data to a dataset
    ///
    /// ```rust
    /// use lance_table_runtime::{CommitBuilder, InsertBuilder, WriteMode, WriteParams};
    ///
    /// # use std::sync::Arc;
    /// # use arrow_array::RecordBatch;
    /// # use lance_core::Result;
    /// # use lance_table_runtime::Table;
    /// # async fn example(dataset: Arc<Table>, data: Vec<RecordBatch>) -> Result<()> {
    /// let transaction = InsertBuilder::new(dataset.clone())
    ///     .with_params(&WriteParams { mode: WriteMode::Append, ..Default::default() })
    ///     .execute_uncommitted(data)
    ///     .await?;
    /// CommitBuilder::new(dataset)
    ///     .execute(transaction)
    ///     .await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn execute_uncommitted(&self, data: Vec<RecordBatch>) -> Result<Transaction> {
        let scope = self.observe()?;
        let write_stage = scope.stages().start("write_fragments");
        let (written, context) = self
            .write_uncommitted_fragments_impl(data, true, false, None)
            .await?;
        let transaction = Self::build_transaction(written, &context)?;
        write_stage.complete();
        scope.finish();
        Ok(transaction)
    }

    fn build_commit_artifacts(
        written: &WrittenFragments,
        context: &WriteContext<'_>,
    ) -> CommitArtifacts {
        let mut artifacts = CommitArtifacts::new()
            .with_data_fragments(written.fragments.clone())
            .with_target_bases(context.target_bases.clone());
        if let Some(payloads) = context
            .created_blob_payloads
            .as_ref()
            .filter(|payloads| !payloads.is_empty())
        {
            artifacts = artifacts.with_blob_payloads(Some(payloads.clone()));
        }
        artifacts
    }

    async fn do_commit_with_pending(
        &self,
        context: &WriteContext<'_>,
        transaction: Transaction,
        stages: &StageReporter,
        pending: Option<lance_io::object_writer::PendingSinglePutCollector>,
    ) -> Result<Table> {
        let mut commit_builder = CommitBuilder::new(context.dest.clone())
            .use_stable_row_ids(context.params.enable_stable_row_ids)
            .enable_table_uuid(context.params.enable_table_uuid)
            .with_exact_storage_format(context.storage_version)
            .enable_v2_manifest_paths(context.params.enable_v2_manifest_paths)
            .with_commit_handler(context.commit_handler.clone())
            .with_storage(context.storage.clone())
            .with_skip_auto_cleanup(context.params.skip_auto_cleanup)
            .with_disable_transaction_file(context.params.disable_transaction_file)
            .with_pending_data_uploads(pending)
            .use_non_reusable_field_ids(context.params.enable_non_reusable_field_ids);
        if matches!(transaction.operation, Operation::CompositeOperation(_)) {
            // Grouped creates (and the V2 write entries) commit an action set
            // through the same internal path; the opt-in is not exposed here.
            commit_builder = commit_builder.with_experimental_composite_operations(true);
        }

        if context.dest.table().is_none()
            && context.storage.native_initial_manifest_fsync().is_some()
        {
            let original_mode = self.params.map_or(WriteMode::Create, |params| params.mode);
            commit_builder = commit_builder.with_initial_insert_mode(original_mode);
        }

        if let Some(params) = context.params.store_params.as_ref() {
            commit_builder = commit_builder.with_store_params(params.clone());
        }
        if let Some(base_store_params) = context.params.base_store_params.as_ref() {
            commit_builder = commit_builder.with_base_store_params(Some(base_store_params.clone()));
        }

        if let Some(session) = context.params.session.as_ref() {
            commit_builder = commit_builder.with_session(session.clone());
        } else if context.dest.table().is_none()
            && let Some(session) = &self.default_session
        {
            commit_builder = commit_builder.with_session(session.clone());
        }
        if self.inherited_field_ids {
            commit_builder = commit_builder.with_inherited_field_ids();
        }

        if let Some(hook) = &self.index_hook {
            commit_builder = commit_builder.with_index_hook(hook.clone());
        }

        // A MemWAL retry may promote or reuse the same fixed name. Either
        // attempt's manifest can reference that file and its blob payloads.
        if self.preassigned_data_file_name.is_none() {
            let fragments = match &transaction.operation {
                Operation::Append { fragments } | Operation::Overwrite { fragments, .. } => {
                    fragments.clone()
                }
                // A V2 create's files live in its AddDataFile actions; the
                // writer kept the fragments so a failed commit can reclaim them.
                Operation::CompositeOperation(_) => {
                    context.written_fragments.clone().unwrap_or_default()
                }
                _ => Vec::new(),
            };
            let artifacts = CommitArtifacts::new()
                .with_data_fragments(fragments)
                .with_target_bases(context.target_bases.clone())
                .with_blob_payloads(context.created_blob_payloads.clone());
            commit_builder = commit_builder.with_artifacts(artifacts);
        }

        let stage = stages.start("commit");
        let table = Box::pin(
            commit_builder.execute_with_lifecycle(transaction, self.lifecycle_hook.as_deref()),
        )
        .await?;
        stage.complete();
        Ok(table)
    }

    async fn write_uncommitted_fragments_impl(
        &self,
        data: Vec<RecordBatch>,
        staged: bool,
        track_blob_payloads: bool,
        pending_single_puts: Option<lance_io::object_writer::PendingSinglePutCollector>,
    ) -> Result<(WrittenFragments, WriteContext<'_>)> {
        // TODO: This should be able to split the data up based on max_rows_per_file
        // and write in parallel. https://github.com/lance-format/lance/issues/1980
        if data.is_empty() {
            return Err(Error::invalid_input_source("No data to write".into()));
        }
        let schema = data[0].schema();
        for batch in data.iter().skip(1) {
            if batch.schema() != schema {
                return Err(Error::invalid_input_source(
                    "All record batches must have the same schema".into(),
                ));
            }
        }
        let reader = RecordBatchIterator::new(data.into_iter().map(Ok), schema);
        let (stream, schema) = StreamingWriteSource::into_stream_and_schema(reader).await?;
        self.write_uncommitted_fragments_stream_impl(
            stream,
            schema,
            staged,
            track_blob_payloads,
            pending_single_puts,
            None,
        )
        .await
    }

    /// Write data files, but don't commit the transaction yet.
    ///
    /// Use [`CommitBuilder`] to commit the transaction.
    pub async fn execute_uncommitted_stream(
        &self,
        source: impl StreamingWriteSource,
    ) -> Result<Transaction> {
        let scope = self.observe()?;
        let write_stage = scope.stages().start("write_fragments");
        let (stream, schema) = source.into_stream_and_schema().await?;
        let (written, context) = self
            .write_uncommitted_fragments_stream_impl(stream, schema, true, false, None, None)
            .await?;
        let transaction = Self::build_transaction(written, &context)?;
        write_stage.complete();
        scope.finish();
        Ok(transaction)
    }

    async fn write_uncommitted_fragments_stream_impl(
        &self,
        stream: SendableRecordBatchStream,
        schema: Schema,
        staged: bool,
        track_blob_payloads: bool,
        pending_single_puts: Option<lance_io::object_writer::PendingSinglePutCollector>,
        additional_streams: Option<Vec<SendableRecordBatchStream>>,
    ) -> Result<(WrittenFragments, WriteContext<'_>)> {
        // Resolve the destination once for fragment staging and final publication.
        let mut context = Box::pin(self.resolve_context()).await?;
        // An empty list of additional streams still carries the format requirement.
        if additional_streams.is_some()
            && matches!(
                context.storage_version,
                ConcreteFileVersion::V1 | ConcreteFileVersion::V2_0
            )
        {
            return Err(Error::invalid_input(format!(
                "Partitioned writes require data storage version 2.1 or later, got {}",
                context.storage_version
            )));
        }

        info!(
            target: TRACE_DATASET_EVENTS,
            event=DATASET_WRITING_EVENT,
            uri=context.dest.uri(),
            mode=?context.params.mode
        );

        let (stream, schema) = Self::convert_to_table_representation(&context, stream, schema)?;
        self.validate_write(&mut context, &schema)?;
        if staged {
            // Before any data file is written.
            reject_staged_non_reusable_create(&context)?;
        }

        let existing_base_paths = context.dest.table().map(|ds| &ds.manifest.base_paths);
        // The table's bindings only resolve the target bases. The commit still
        // sees the caller's own params.
        let caller_params = context.params.clone();
        if let Some(table) = context.dest.table() {
            inherit_table_bindings(&mut context.params, table)?;
        }
        let target_base_info = validate_and_resolve_target_bases_with_primary(
            &mut context.params,
            existing_base_paths,
            &context.storage,
            &context.base_path,
            &context.dest.uri(),
        )
        .await?;
        context.params.session = caller_params.session;
        context.params.store_params = caller_params.store_params;
        context.params.base_store_params = caller_params.base_store_params;

        if self.preassigned_data_file_name.is_some() && target_base_info.is_some() {
            return Err(Error::invalid_input(
                "a fixed data file name cannot be combined with target bases",
            ));
        }
        // A grouped write places each group's files on the base its plan names.
        // A create opens the initial bases it registers; a grouped overwrite
        // resolves the registered false bases its specs name through the
        // dataset. Both sets are also kept for failure cleanup, and the stores
        // are opened before any file is written.
        let initial_base_targets = if is_v2_create(&context.params)
            && context
                .params
                .column_group_specs
                .iter()
                .any(|spec| spec.base_id.is_some())
        {
            Some(resolve_initial_base_targets(&context.params).await?)
        } else if is_v2_overwrite(&context.params, context.dest.table()) {
            let dataset = context.dest.table().ok_or_else(|| {
                Error::internal("a grouped overwrite did not resolve its destination dataset")
            })?;
            let plan =
                plan_overwrite_groups(&context.params, &schema, &dataset.manifest.base_paths)?;
            let base_ids: Vec<u32> = plan_group_base_ids(&plan).into_iter().flatten().collect();
            let targets = resolve_registered_base_targets(dataset, &base_ids).await?;
            (!targets.is_empty()).then_some(targets)
        } else {
            None
        };
        // All partitions share one inventory for cleanup or transfer to the caller.
        let created_blob_payloads =
            if (!track_blob_payloads && staged) || self.preassigned_data_file_name.is_some() {
                None
            } else {
                Some(BlobPayloadInventory::default())
            };
        let write_partition = |stream| {
            Box::pin(write_fragments(
                context.storage_version,
                context.dest.table(),
                context.storage.clone(),
                &context.base_path,
                schema.clone(),
                stream,
                context.params.clone(),
                FragmentWriteOptions {
                    target_bases_info: target_base_info.clone(),
                    preassigned_data_file_name: self.preassigned_data_file_name.clone(),
                    inherited_field_ids: self.inherited_field_ids,
                    disable_dictionary_split: self.disable_dictionary_split,
                    created_blob_payloads: created_blob_payloads.clone(),
                    seed_hook: self.seed_hook.as_deref(),
                    pending_single_puts: pending_single_puts.clone(),
                    initial_base_targets: initial_base_targets.clone(),
                    ..Default::default()
                },
            ))
        };
        let (written_fragments, written_schema) = match additional_streams {
            None => write_partition(stream).await?,
            Some(additional_streams) => {
                let remaining_writes =
                    join_all(additional_streams.into_iter().map(&write_partition));
                // Drain every partition before reclaiming the files and payloads.
                let (first, remaining) = futures::join!(write_partition(stream), remaining_writes);
                let mut fragments = Vec::new();
                let mut write_result = first.map(|(first_fragments, written_schema)| {
                    fragments = first_fragments;
                    written_schema
                });
                // join_all returns results in input order, regardless of completion order.
                for result in remaining {
                    match result {
                        Ok((partition_fragments, _)) => fragments.extend(partition_fragments),
                        Err(error) if write_result.is_ok() => write_result = Err(error),
                        Err(_) => {}
                    }
                }
                match write_result {
                    Ok(written_schema) => (fragments, written_schema),
                    Err(error) => {
                        let mut cleanup_targets = target_base_info.clone().unwrap_or_default();
                        if let Some(initial) = initial_base_targets.as_ref() {
                            for base in initial {
                                if !cleanup_targets
                                    .iter()
                                    .any(|target| target.base_id == base.base_id)
                                {
                                    cleanup_targets.push(base.clone());
                                }
                            }
                        }
                        CommitArtifacts::new()
                            .with_data_fragments(fragments)
                            .with_target_bases(
                                (!cleanup_targets.is_empty()).then_some(cleanup_targets),
                            )
                            .with_blob_payloads(created_blob_payloads)
                            .reclaim(&context.storage, &context.base_path)
                            .await;
                        return Err(error);
                    }
                }
            }
        };

        let written = WrittenFragments {
            fragments: written_fragments,
            schema: written_schema,
            storage_version: context.storage_version,
            mode: context.params.mode,
        };

        // A grouped write may write files onto false bases; a failed commit
        // must reclaim them through their own stores.
        context.target_bases = match (target_base_info, initial_base_targets) {
            (Some(mut targets), Some(initial)) => {
                for base in initial {
                    if !targets.iter().any(|target| target.base_id == base.base_id) {
                        targets.push(base);
                    }
                }
                Some(targets)
            }
            (None, Some(initial)) => Some(initial),
            (targets, None) => targets,
        };
        context.created_blob_payloads = created_blob_payloads;
        context.written_fragments = Some(written.fragments.clone());

        Ok((written, context))
    }

    fn build_transaction(
        written: WrittenFragments,
        context: &WriteContext<'_>,
    ) -> Result<Transaction> {
        let WrittenFragments {
            fragments,
            schema,
            mode,
            ..
        } = written;
        let operation = match mode {
            WriteMode::Create if is_v2_create(&context.params) => {
                // Grouped create: one atomic V2 composite carries the bases,
                // fields, definitions and data files the writer produced.
                // The legacy initial split and the tail `regroup_columns` are
                // not used.
                let plan = plan_create_groups(&context.params, &schema)?.ok_or_else(|| {
                    Error::internal("a grouped create did not produce a column group plan")
                })?;
                let actions = build_create_actions(&schema, &fragments, &plan, &context.params)?;
                create_operation(actions)
            }
            WriteMode::Create => {
                let mut upsert_values = HashMap::new();
                if let Some(auto_cleanup_params) = context.params.auto_cleanup.as_ref() {
                    upsert_values.insert(
                        String::from("lance.auto_cleanup.interval"),
                        auto_cleanup_params.interval.to_string(),
                    );

                    let duration = auto_cleanup_params
                        .older_than
                        .to_std()
                        .map_err(|e| Error::invalid_input_source(e.into()))?;
                    upsert_values.insert(
                        String::from("lance.auto_cleanup.older_than"),
                        format_duration(duration).to_string(),
                    );
                }
                match context.params.column_groups {
                    ColumnGroupMode::Disabled => {}
                    ColumnGroupMode::Auto => {
                        upsert_values.insert(
                            COLUMN_GROUPS_PACK_SIZE_KEY.to_string(),
                            default_column_group_pack_size(&schema).to_string(),
                        );
                    }
                    ColumnGroupMode::Fixed(pack_size) => {
                        upsert_values.insert(
                            COLUMN_GROUPS_PACK_SIZE_KEY.to_string(),
                            pack_size.to_string(),
                        );
                    }
                }
                let config_upsert_values = if upsert_values.is_empty() {
                    None
                } else {
                    Some(upsert_values)
                };
                Operation::Overwrite {
                    // Use the full schema, not the written schema
                    schema,
                    fragments,
                    config_upsert_values,
                    initial_bases: context.params.initial_bases.clone(),
                }
            }
            WriteMode::Overwrite if is_v2_overwrite(&context.params, context.dest.table()) => {
                // Grouped overwrite: one atomic V2 composite resets the table
                // and rebuilds the schema, per-group files and definitions the
                // explicit specs describe. Old group definitions, refs and
                // indices are cleared by the reset, not migrated; the group-id
                // high-water mark is kept so the new definitions get new ids.
                let dataset = context.dest.table().ok_or_else(|| {
                    Error::internal("a grouped overwrite did not resolve its destination dataset")
                })?;
                let plan =
                    plan_overwrite_groups(&context.params, &schema, &dataset.manifest.base_paths)?;
                let actions = build_overwrite_actions(&schema, &fragments, &plan)?;
                overwrite_operation(actions)
            }
            WriteMode::Overwrite => Operation::Overwrite {
                schema,
                fragments,
                config_upsert_values: None,
                initial_bases: context.params.initial_bases.clone(),
            },
            WriteMode::Append => Operation::Append { fragments },
        };

        let transaction = TransactionBuilder::new(
            context
                .dest
                .table()
                .map(|ds| ds.manifest.version)
                .unwrap_or(0),
            operation,
        )
        .transaction_properties(context.params.transaction_properties.clone())
        .build();

        Ok(transaction)
    }

    /// Convert string and binary columns appended to an existing table to the
    /// representations the table stores, so the rest of the write sees the
    /// table's types.
    fn convert_to_table_representation(
        context: &WriteContext,
        stream: SendableRecordBatchStream,
        schema: Schema,
    ) -> Result<(SendableRecordBatchStream, Schema)> {
        let (WriteMode::Append, CommitDestination::Table(table)) =
            (&context.params.mode, &context.dest)
        else {
            return Ok((stream, schema));
        };
        let (stream, converted_schema) = convert_stream_to_table_representation(
            stream,
            table.schema(),
            context.storage_version,
        )?;
        Ok((stream, converted_schema.unwrap_or(schema)))
    }

    fn validate_write(&self, context: &mut WriteContext, data_schema: &Schema) -> Result<()> {
        // Write mode
        match (&context.params.mode, &context.dest) {
            (WriteMode::Create, CommitDestination::Table(ds)) => {
                return Err(Error::dataset_already_exists(ds.uri().to_string()));
            }
            (WriteMode::Append | WriteMode::Overwrite, CommitDestination::Uri(uri)) => {
                log::warn!("No existing dataset at {uri}, it will be created");
                context.params.mode = WriteMode::Create;
            }
            _ => {}
        }

        if matches!(context.params.mode, WriteMode::Create)
            && matches!(context.params.column_groups, ColumnGroupMode::Fixed(0))
        {
            return Err(Error::invalid_input(
                "column group pack size must be positive",
            ));
        }

        // Explicit group specs are valid for a create and for a grouped
        // overwrite; an append never accepts them.
        if matches!(context.params.mode, WriteMode::Append)
            && !context.params.column_group_specs.is_empty()
        {
            return Err(Error::not_supported(
                "column_group_specs are only supported when creating a dataset or when \
                 overwriting an existing column-group dataset"
                    .to_string(),
            ));
        }

        if let (WriteMode::Overwrite, CommitDestination::Table(dataset)) =
            (&context.params.mode, &context.dest)
        {
            if dataset.manifest.has_column_groups() {
                // A grouped overwrite rebuilds the whole layout from the specs:
                // ResetTable clears the old definitions, refs, data and indices,
                // so an empty spec list would silently drop the layout and
                // leave root-only data.
                if context.params.column_group_specs.is_empty() {
                    return Err(Error::invalid_input(
                        "overwriting a column-group dataset requires explicit \
                         WriteParams.column_group_specs; groups are never cleared or re-created \
                         implicitly. Pass one spec per group (the column_groups mode does not \
                         apply to overwrite)"
                            .to_string(),
                    ));
                }
                if context.params.regroup_column_groups {
                    return Err(Error::not_supported(
                        "regroup_column_groups (automatic regrouping) is not supported when \
                         overwriting a column-group dataset; pass the explicit \
                         column_group_specs layout instead"
                            .to_string(),
                    ));
                }
                // An overwrite keeps the dataset's base_paths and cannot
                // register new ones; groups live at the root or on registered
                // false bases.
                if context.params.initial_bases.is_some() {
                    return Err(Error::invalid_input(
                        "cannot register new bases while overwriting an existing column-group \
                         dataset; place groups on the dataset root or a registered \
                         is_dataset_root=false base_path"
                            .to_string(),
                    ));
                }
                // As for a grouped create, the round-robin target-base rotation
                // cannot express per-group placement.
                if context.params.target_bases.is_some()
                    || context.params.target_base_names_or_paths.is_some()
                    || context.params.target_all_bases.is_some()
                {
                    return Err(Error::invalid_input(
                        "target_bases cannot be combined with column_group_specs; place a \
                         group on a registered base with CreateColumnGroupSpec.base_id instead"
                            .to_string(),
                    ));
                }
                if self.preassigned_data_file_name.is_some() {
                    return Err(Error::not_supported(
                        "overwriting a column-group dataset with explicit column_group_specs \
                         requires generated per-group output file names; a fixed data file name \
                         cannot be split into one file per group"
                            .to_string(),
                    ));
                }
                // Validate the layout before any data file is written.
                plan_overwrite_groups(&context.params, data_schema, &dataset.manifest.base_paths)?;
            } else if !context.params.column_group_specs.is_empty() {
                // A plain (L0) overwrite keeps the upstream path: specs would
                // silently create a layout the table does not have, so they
                // are refused rather than applied or ignored.
                return Err(Error::not_supported(
                    "column_group_specs on overwrite require an existing column-group dataset; \
                     a plain dataset overwrites without groups"
                        .to_string(),
                ));
            }
        }

        if is_v2_create(&context.params) {
            // A grouped create places each group's files on the group's base;
            // the round-robin target-base rotation cannot express that and
            // would put files on bases their definitions do not name.
            if context.params.target_bases.is_some()
                || context.params.target_base_names_or_paths.is_some()
                || context.params.target_all_bases.is_some()
            {
                return Err(Error::invalid_input(
                    "target_bases cannot be combined with create-time column groups; place a \
                     group on a base with CreateColumnGroupSpec.base_id instead"
                        .to_string(),
                ));
            }
            // A fixed output name is only used by paths (MemWAL generations,
            // uncommitted creates) that cannot express a grouped layout.
            if self.preassigned_data_file_name.is_some() {
                return Err(Error::not_supported(
                    "creating a dataset with column groups requires a generated output file \
                     name; a fixed data file name cannot be split into one file per group"
                        .to_string(),
                ));
            }
            // Validate the plan before any data file is written.
            plan_create_groups(&context.params, data_schema)?;
        }

        // Validate schema
        if matches!(context.params.mode, WriteMode::Append)
            && let CommitDestination::Table(dataset) = &context.dest
        {
            // If the dataset is already using (or not using) stable row ids, we need to match
            // and ignore whatever the user provided as input
            if context.params.enable_stable_row_ids != dataset.manifest.uses_stable_row_ids() {
                log::info!(
                    "Ignoring user provided stable row ids setting of {}, dataset already has it set to {}",
                    context.params.enable_stable_row_ids,
                    dataset.manifest.uses_stable_row_ids()
                );
                context.params.enable_stable_row_ids = dataset.manifest.uses_stable_row_ids();
            }

            let version = dataset.manifest.data_storage_format.lance_file_format();
            validate_v1_v2_append_compatibility(version, context.storage_version)?;
            let mut schema_cmp_opts = schema_compare_options(version);
            schema_cmp_opts.compare_nullability = NullabilityComparison::Ignore;
            schema_cmp_opts.allow_missing_if_nullable = true;
            schema_cmp_opts.ignore_field_order = true;

            let normalized_data_schema = prepared_to_logical_blob_schema(data_schema)?;
            check_write_schema_compatible(
                &normalized_data_schema,
                dataset.schema(),
                context.storage_version,
                &schema_cmp_opts,
                false,
            )?;
        }

        validate_write_input_schema(data_schema, true)?;

        if let CommitDestination::Table(dataset) = &context.dest {
            ensure_supported_writer_flags(dataset.manifest.writer_feature_flags)?;
        }

        Ok(())
    }

    async fn resolve_context(&self) -> Result<WriteContext<'a>> {
        let mut params = self.params.cloned().unwrap_or_default();
        if let Some(cb) = self.write_progress.clone() {
            params.write_progress = Some(cb);
        }
        let (storage, base_path, commit_handler) = match &self.dest {
            CommitDestination::Table(dataset) => (
                dataset.state.storage.clone(),
                dataset.state.base.clone(),
                dataset
                    .state
                    .resolve_commit_handler(params.commit_handler.as_ref())?,
            ),
            CommitDestination::Uri(uri) => {
                // Open the store from the registry of the session the new table
                // is committed with. Its registered bases resolve through that
                // registry, and a `memory://` store holds its contents only in the
                // instance the registry caches.
                let registry = params
                    .session
                    .as_ref()
                    .or(self.default_session.as_ref())
                    .map(|s| s.store_registry())
                    .unwrap_or_else(|| Arc::new(Default::default()));
                let (storage, base_path) = Storage::from_uri_and_params(
                    registry,
                    uri,
                    &params.store_params.clone().unwrap_or_default(),
                )
                .await?;
                let commit_handler = match validate_commit_handler_override(
                    uri,
                    params.commit_handler.clone(),
                    &params.store_params,
                )? {
                    Some(handler) => handler,
                    None => {
                        commit_handler_from_url_and_store(uri, &params.store_params, &storage)
                            .await?
                    }
                };
                (storage, base_path, commit_handler)
            }
        };
        let dest = match &self.dest {
            CommitDestination::Table(dataset) => CommitDestination::Table(dataset.clone()),
            CommitDestination::Uri(uri) => {
                // Check if it already exists.
                let mut builder = TableBuilder::from_uri(uri);
                if let Some(store_params) = &params.store_params {
                    builder = builder.with_store_params(store_params.clone());
                }
                if let Some(commit_handler) = &params.commit_handler {
                    builder = builder.with_commit_handler(commit_handler.clone());
                }
                if let Some(session) = &params.session {
                    builder = builder.with_session(session.clone());
                }
                if let Some(base_store_params) = &params.base_store_params {
                    for (base_path, store_params) in base_store_params {
                        builder = builder.with_base_store_params(base_path, store_params.clone());
                    }
                }
                let table_session = params
                    .session
                    .clone()
                    .or_else(|| self.default_session.clone())
                    .unwrap_or_default();
                match builder.load_with_session(table_session).await {
                    Ok(dataset) => CommitDestination::Table(Arc::new(dataset)),
                    Err(Error::DatasetNotFound { .. } | Error::NotFound { .. }) => {
                        CommitDestination::Uri(uri)
                    }
                    Err(e) => return Err(e),
                }
            }
        };

        let storage_version = resolve_effective_write_version(dest.table(), &params);

        Ok(WriteContext {
            params,
            dest,
            storage,
            base_path,
            commit_handler,
            storage_version,
            target_bases: None,
            created_blob_payloads: None,
            written_fragments: None,
        })
    }
}

struct WriteContext<'a> {
    params: WriteParams,
    dest: CommitDestination<'a>,
    storage: Arc<Storage>,
    base_path: Path,
    commit_handler: Arc<dyn CommitHandler>,
    storage_version: ConcreteFileVersion,
    /// The bases the fragments were written into, resolved before writing so a
    /// failed commit can delete external-base files through their own stores.
    target_bases: Option<Vec<TargetBaseInfo>>,
    /// The `_blobs/` payloads this write created; no fragment lists them.
    created_blob_payloads: Option<BlobPayloadInventory>,
    /// Fragments this write produced, so a failed V2 create commit can reclaim
    /// the data files its composite references.
    written_fragments: Option<Vec<Fragment>>,
}

/// A staged create returns a transaction, which cannot carry the
/// `enable_non_reusable_field_ids` opt-in to the commit that creates the
/// dataset. Rather than create it with reusable field IDs, ask for the opt-in
/// on the commit, where it applies.
fn reject_staged_non_reusable_create(context: &WriteContext<'_>) -> Result<()> {
    if context.params.enable_non_reusable_field_ids && context.dest.table().is_none() {
        return Err(Error::invalid_input(
            "enable_non_reusable_field_ids is not carried by an uncommitted create; set it \
             with CommitBuilder::use_non_reusable_field_ids when committing the transaction",
        ));
    }
    Ok(())
}
