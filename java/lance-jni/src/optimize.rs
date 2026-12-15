// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use jni::{
    JNIEnv,
    objects::{JByteArray, JObject, JValueGen},
    sys::jlong,
};
use lance::dataset::{
    index::DatasetIndexRemapperOptions,
    optimize::{
        CompactionGroup, CompactionMetrics, CompactionMode, CompactionOptions, CompactionPlan,
        CompactionScope, CompactionTask, CompactionTaskKind, DefaultCompactionPlanner,
        IndexRemapperOptions, RepackedFiles, RewriteResult, SourceBudgetMode, TaskData,
        commit_compaction, plan_compaction,
    },
};
use lance::table::format::Fragment;

use crate::{
    block_on,
    blocking_dataset::{BlockingDataset, NATIVE_DATASET},
    traits::{
        FromJObjectWithEnv, IntoJava, export_vec, import_vec_from_method, import_vec_to_rust,
    },
    utils::{
        apply_repack_options, build_compaction_options, to_java_boolean_obj, to_java_float_obj,
        to_java_list, to_java_long_obj, to_java_optional,
    },
};

use crate::error::Result;
use crate::ffi::JNIEnvExt;

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_compaction_Compaction_nativePlanCompaction<'local>(
    mut env: JNIEnv<'local>,
    _obj: JObject,
    java_dataset: JObject,                    // Dataset
    target_rows_per_fragment: JObject,        // Optional<Long>
    max_rows_per_group: JObject,              // Optional<Long>
    max_bytes_per_file: JObject,              // Optional<Long>
    min_bytes_per_file: JObject,              // Optional<Long>
    materialize_deletions: JObject,           // Optional<Boolean>
    materialize_deletions_threshold: JObject, // Optional<Float>
    num_threads: JObject,                     // Optional<Long>
    batch_size: JObject,                      // Optional<Long>
    defer_index_remap: JObject,               // Optional<Boolean>
    compaction_mode: JObject,                 // Optional<String>
    binary_copy_read_batch_bytes: JObject,    // Optional<Long>
    max_source_fragments: JObject,            // Optional<Long>
    max_source_rows: JObject,                 // Optional<Long>
    max_source_bytes: JObject,                // Optional<Long>
    excluded_fragment_ids: JObject,           // List<Long>
    data_storage_version: JObject,            // Optional<String>
    source_budget_mode: JObject,              // Optional<String>
    max_data_files_per_fragment: JObject,     // Optional<Long>
    scope: JObject,                           // Optional<String>
    data_cache_bytes: JObject,                // Optional<Long>
    io_buffer_size: JObject,                  // Optional<Long>
    groups: JObject, // List<CompactionGroup>, null to plan the whole dataset
) -> JObject<'local> {
    ok_or_throw_with_return!(
        env,
        inner_plan_compaction(
            &mut env,
            java_dataset,
            target_rows_per_fragment,
            max_rows_per_group,
            max_bytes_per_file,
            min_bytes_per_file,
            materialize_deletions,
            materialize_deletions_threshold,
            num_threads,
            batch_size,
            defer_index_remap,
            compaction_mode,
            binary_copy_read_batch_bytes,
            max_source_fragments,
            max_source_rows,
            max_source_bytes,
            excluded_fragment_ids,
            data_storage_version,
            source_budget_mode,
            max_data_files_per_fragment,
            scope,
            data_cache_bytes,
            io_buffer_size,
            groups
        ),
        JObject::null()
    )
}

#[allow(clippy::too_many_arguments)]
fn inner_plan_compaction<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,                    // Dataset
    target_rows_per_fragment: JObject,        // Optional<Long>
    max_rows_per_group: JObject,              // Optional<Long>
    max_bytes_per_file: JObject,              // Optional<Long>
    min_bytes_per_file: JObject,              // Optional<Long>
    materialize_deletions: JObject,           // Optional<Boolean>
    materialize_deletions_threshold: JObject, // Optional<Float>
    num_threads: JObject,                     // Optional<Long>
    batch_size: JObject,                      // Optional<Long>
    defer_index_remap: JObject,               // Optional<Boolean>
    compaction_mode: JObject,                 // Optional<String>
    binary_copy_read_batch_bytes: JObject,    // Optional<Long>
    max_source_fragments: JObject,            // Optional<Long>
    max_source_rows: JObject,                 // Optional<Long>
    max_source_bytes: JObject,                // Optional<Long>
    excluded_fragment_ids: JObject,           // List<Long>
    data_storage_version: JObject,            // Optional<String>
    source_budget_mode: JObject,              // Optional<String>
    max_data_files_per_fragment: JObject,     // Optional<Long>
    scope: JObject,                           // Optional<String>
    data_cache_bytes: JObject,                // Optional<Long>
    io_buffer_size: JObject,                  // Optional<Long>
    groups: JObject, // List<CompactionGroup>, null to plan the whole dataset
) -> Result<JObject<'local>> {
    let groups = if groups.is_null() {
        None
    } else {
        Some(import_compaction_groups(env, &groups)?)
    };
    let config = {
        let dataset =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(&java_dataset, NATIVE_DATASET) }?;
        dataset.inner.manifest.config.clone()
    };
    let mut compaction_options = build_compaction_options(
        env,
        &target_rows_per_fragment,
        &max_rows_per_group,
        &max_bytes_per_file,
        &min_bytes_per_file,
        &materialize_deletions,
        &materialize_deletions_threshold,
        &num_threads,
        &batch_size,
        &defer_index_remap,
        &compaction_mode,
        &binary_copy_read_batch_bytes,
        &max_source_fragments,
        &max_source_rows,
        &max_source_bytes,
        &excluded_fragment_ids,
        &data_storage_version,
        Some(&source_budget_mode),
        &data_cache_bytes,
        &io_buffer_size,
        &config,
    )?;
    apply_repack_options(
        env,
        &mut compaction_options,
        &max_data_files_per_fragment,
        &scope,
    )?;

    let plan = {
        let dataset =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
        match groups {
            None => block_on(plan_compaction(&dataset.inner, &compaction_options))?,
            Some(groups) => block_on(
                DefaultCompactionPlanner::new(compaction_options)?
                    .plan_groups(&dataset.inner, groups),
            )?,
        }
    };
    plan.into_java(env)
}

/// The Java groups hold fragment ids. The planner reads each fragment from the
/// manifest, so an id is all a group member needs; the Java task has no fields
/// for output properties, so the groups carry none.
fn import_compaction_groups(env: &mut JNIEnv, groups: &JObject) -> Result<Vec<CompactionGroup>> {
    import_vec_to_rust(env, groups, |env, group| {
        let ids = env
            .call_method(&group, "getFragmentIds", "()Ljava/util/List;", &[])?
            .l()?;
        let fragments = env
            .get_integers(&ids)?
            .into_iter()
            .map(|id| Fragment::new(u64::from(id as u32)))
            .collect();
        Ok(CompactionGroup {
            fragments,
            output_clustering_id: None,
            output_metadata: Default::default(),
        })
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_compaction_Compaction_commitCompactionNative<'local>(
    mut env: JNIEnv<'local>,
    _obj: JObject,
    java_dataset: JObject,                    // Dataset
    rewrite_results: JObject,                 // List<RewriteResult>
    target_rows_per_fragment: JObject,        // Optional<Long>
    max_rows_per_group: JObject,              // Optional<Long>
    max_bytes_per_file: JObject,              // Optional<Long>
    materialize_deletions: JObject,           // Optional<Boolean>
    materialize_deletions_threshold: JObject, // Optional<Float>
    num_threads: JObject,                     // Optional<Long>
    batch_size: JObject,                      // Optional<Long>
    defer_index_remap: JObject,               // Optional<Boolean>
    compaction_mode: JObject,                 // Optional<String>
    binary_copy_read_batch_bytes: JObject,    // Optional<Long>
    max_source_fragments: JObject,            // Optional<Long>
    max_source_rows: JObject,                 // Optional<Long>
    max_source_bytes: JObject,                // Optional<Long>
    excluded_fragment_ids: JObject,           // List<Long>
) -> JObject<'local> {
    ok_or_throw_with_return!(
        env,
        inner_commit_compaction(
            &mut env,
            java_dataset,
            rewrite_results,
            target_rows_per_fragment,
            max_rows_per_group,
            max_bytes_per_file,
            materialize_deletions,
            materialize_deletions_threshold,
            num_threads,
            batch_size,
            defer_index_remap,
            compaction_mode,
            binary_copy_read_batch_bytes,
            max_source_fragments,
            max_source_rows,
            max_source_bytes,
            excluded_fragment_ids,
        ),
        JObject::null()
    )
}

#[allow(clippy::too_many_arguments)]
fn inner_commit_compaction<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,                    // Dataset
    rewrite_results: JObject,                 // List<RewriteResult>
    target_rows_per_fragment: JObject,        // Optional<Long>
    max_rows_per_group: JObject,              // Optional<Long>
    max_bytes_per_file: JObject,              // Optional<Long>
    materialize_deletions: JObject,           // Optional<Boolean>
    materialize_deletions_threshold: JObject, // Optional<Float>
    num_threads: JObject,                     // Optional<Long>
    batch_size: JObject,                      // Optional<Long>
    defer_index_remap: JObject,               // Optional<Boolean>
    compaction_mode: JObject,                 // Optional<String>
    binary_copy_read_batch_bytes: JObject,    // Optional<Long>
    max_source_fragments: JObject,            // Optional<Long>
    max_source_rows: JObject,                 // Optional<Long>
    max_source_bytes: JObject,                // Optional<Long>
    excluded_fragment_ids: JObject,           // List<Long>
) -> Result<JObject<'local>> {
    let config = {
        let dataset =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(&java_dataset, NATIVE_DATASET) }?;
        dataset.inner.manifest.config.clone()
    };
    let compaction_options = build_compaction_options(
        env,
        &target_rows_per_fragment,
        &max_rows_per_group,
        &max_bytes_per_file,
        &JObject::null(),
        &materialize_deletions,
        &materialize_deletions_threshold,
        &num_threads,
        &batch_size,
        &defer_index_remap,
        &compaction_mode,
        &binary_copy_read_batch_bytes,
        &max_source_fragments,
        &max_source_rows,
        &max_source_bytes,
        &excluded_fragment_ids,
        &JObject::null(),
        None,
        &JObject::null(),
        &JObject::null(),
        &config,
    )?;
    let completed_tasks = import_vec_to_rust(env, &rewrite_results, |env, rewrite_result| {
        rewrite_result.extract_object(env)
    })?;
    let remap_options: Arc<dyn IndexRemapperOptions> = Arc::new(DatasetIndexRemapperOptions {});
    let committed_metrics = {
        let mut dataset =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
        block_on(commit_compaction(
            &mut dataset.inner,
            completed_tasks,
            remap_options,
            &compaction_options,
        ))?
    };
    committed_metrics.into_java(env)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_compaction_CompactionTask_nativeExecute<'local>(
    mut env: JNIEnv<'local>,
    _obj: JObject,                            // CompactionTask itself
    java_dataset: JObject,                    // Dataset
    task_data: JObject,                       // TaskData
    read_version: jlong,                      // readVersion
    target_rows_per_fragment: JObject,        // Optional<Long>
    max_rows_per_group: JObject,              // Optional<Long>
    max_bytes_per_file: JObject,              // Optional<Long>
    min_bytes_per_file: JObject,              // Optional<Long>
    materialize_deletions: JObject,           // Optional<Boolean>
    materialize_deletions_threshold: JObject, // Optional<Float>
    num_threads: JObject,                     // Optional<Long>
    batch_size: JObject,                      // Optional<Long>
    defer_index_remap: JObject,               // Optional<Boolean>
    compaction_mode: JObject,                 // Optional<String>
    binary_copy_read_batch_bytes: JObject,    // Optional<Long>
    max_source_fragments: JObject,            // Optional<Long>
    max_source_rows: JObject,                 // Optional<Long>
    max_source_bytes: JObject,                // Optional<Long>
    excluded_fragment_ids: JObject,           // List<Long>
    data_storage_version: JObject,            // Optional<String>
    max_data_files_per_fragment: JObject,     // Optional<Long>
    scope: JObject,                           // Optional<String>
    data_cache_bytes: JObject,                // Optional<Long>
    io_buffer_size: JObject,                  // Optional<Long>
) -> JObject<'local> {
    ok_or_throw_with_return!(
        env,
        inner_execute_task(
            &mut env,
            java_dataset,
            task_data,
            read_version,
            target_rows_per_fragment,
            max_rows_per_group,
            max_bytes_per_file,
            min_bytes_per_file,
            materialize_deletions,
            materialize_deletions_threshold,
            num_threads,
            batch_size,
            defer_index_remap,
            compaction_mode,
            binary_copy_read_batch_bytes,
            max_source_fragments,
            max_source_rows,
            max_source_bytes,
            excluded_fragment_ids,
            data_storage_version,
            max_data_files_per_fragment,
            scope,
            data_cache_bytes,
            io_buffer_size
        ),
        JObject::null()
    )
}

#[allow(clippy::too_many_arguments)]
fn inner_execute_task<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,                    // Dataset
    task_data: JObject,                       // TaskData
    read_version: jlong,                      // readVersion
    target_rows_per_fragment: JObject,        // Optional<Long>
    max_rows_per_group: JObject,              // Optional<Long>
    max_bytes_per_file: JObject,              // Optional<Long>
    min_bytes_per_file: JObject,              // Optional<Long>
    materialize_deletions: JObject,           // Optional<Boolean>
    materialize_deletions_threshold: JObject, // Optional<Float>
    num_threads: JObject,                     // Optional<Long>
    batch_size: JObject,                      // Optional<Long>
    defer_index_remap: JObject,               // Optional<Boolean>
    compaction_mode: JObject,                 // Optional<String>
    binary_copy_read_batch_bytes: JObject,    // Optional<Long>
    max_source_fragments: JObject,            // Optional<Long>
    max_source_rows: JObject,                 // Optional<Long>
    max_source_bytes: JObject,                // Optional<Long>
    excluded_fragment_ids: JObject,           // List<Long>
    data_storage_version: JObject,            // Optional<String>
    max_data_files_per_fragment: JObject,     // Optional<Long>
    scope: JObject,                           // Optional<String>
    data_cache_bytes: JObject,                // Optional<Long>
    io_buffer_size: JObject,                  // Optional<Long>
) -> Result<JObject<'local>> {
    let task_data: TaskData = task_data.extract_object(env)?;
    let config = {
        let dataset =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(&java_dataset, NATIVE_DATASET) }?;
        dataset.inner.manifest.config.clone()
    };
    let mut compaction_options = build_compaction_options(
        env,
        &target_rows_per_fragment,
        &max_rows_per_group,
        &max_bytes_per_file,
        &min_bytes_per_file,
        &materialize_deletions,
        &materialize_deletions_threshold,
        &num_threads,
        &batch_size,
        &defer_index_remap,
        &compaction_mode,
        &binary_copy_read_batch_bytes,
        &max_source_fragments,
        &max_source_rows,
        &max_source_bytes,
        &excluded_fragment_ids,
        &data_storage_version,
        None,
        &data_cache_bytes,
        &io_buffer_size,
        &config,
    )?;
    apply_repack_options(
        env,
        &mut compaction_options,
        &max_data_files_per_fragment,
        &scope,
    )?;
    let compaction_task = CompactionTask {
        task: task_data,
        read_version: read_version as u64,
        options: compaction_options,
    };
    // Executing a task only reads the snapshot, so clone it and release the native field guard;
    // holding the guard would serialize every task sharing this Java Dataset.
    let dataset = {
        let dataset =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
        dataset.inner.clone()
    };
    let rewrite_result = block_on(compaction_task.execute(&dataset))?;
    rewrite_result.into_java(env)
}

const TASK_DATA_CLASS: &str = "org/lance/compaction/TaskData";
const TASK_DATA_CONSTRUCTOR_SIG: &str = "(Ljava/util/List;Ljava/util/List;)V";
const COMPACTION_METRICS_CLASS: &str = "org/lance/compaction/CompactionMetrics";
const COMPACTION_METRICS_CONSTRUCTOR_SIG: &str = "(JJJJ)V";
const COMPACTION_PLAN_CLASS: &str = "org/lance/compaction/CompactionPlan";
const COMPACTION_PLAN_CONSTRUCTOR_SIG: &str =
    "(Ljava/util/List;JLorg/lance/compaction/CompactionOptions;)V";
const REWRITE_RESULT_CLASS: &str = "org/lance/compaction/RewriteResult";
const REWRITE_RESULT_CONSTRUCTOR_SIG: &str = "(Lorg/lance/compaction/CompactionMetrics;Ljava/util/List;Ljava/util/List;J[BLjava/lang/Long;Ljava/util/List;)V";
const COMPACTION_OPTIONS_CLASS: &str = "org/lance/compaction/CompactionOptions";
const COMPACTION_MODE_CLASS: &str = "org/lance/compaction/CompactionMode";
const SOURCE_BUDGET_MODE_CLASS: &str = "org/lance/compaction/SourceBudgetMode";
const COMPACTION_OPTIONS_CONSTRUCTOR_SIG: &str = "(Ljava/util/Optional;Ljava/util/Optional;Ljava/util/Optional;Ljava/util/Optional;Ljava/util/Optional;Ljava/util/Optional;Ljava/util/Optional;Ljava/util/Optional;Ljava/util/Optional;Ljava/util/Optional;Ljava/util/Optional;Ljava/util/Optional;Ljava/util/Optional;Ljava/util/Optional;Ljava/util/List;Ljava/util/Optional;Ljava/util/Optional;Ljava/util/Optional;Ljava/util/Optional;Ljava/util/Optional;Ljava/util/Optional;)V";

/// The Java `TaskData` carries no output properties, so a task whose outputs
/// carry a clustering id or metadata cannot cross into Java without losing
/// the planner's instruction; it is refused rather than exported stripped.
fn refuse_output_properties(task: &TaskData) -> Result<()> {
    if task.output_clustering_id.is_none() && task.output_metadata.is_empty() {
        return Ok(());
    }
    Err(crate::Error::unsupported_error(format!(
        "a compaction task whose outputs carry clustering definition {:?} and {} metadata \
         entries cannot be passed through the Java binding, which has no fields for them",
        task.output_clustering_id,
        task.output_metadata.len()
    )))
}

impl IntoJava for &TaskData {
    fn into_java<'a>(self, env: &mut JNIEnv<'a>) -> Result<JObject<'a>> {
        refuse_output_properties(self)?;
        let fragments = export_vec(env, &self.fragments)?;
        let repack_files = match &self.kind {
            CompactionTaskKind::RewriteFragments => JObject::null(),
            CompactionTaskKind::RepackColumns { files } => {
                let mut lists = Vec::with_capacity(files.len());
                for file in files {
                    let ids = file
                        .iter()
                        .map(|id| {
                            Ok(env.new_object(
                                "java/lang/Integer",
                                "(I)V",
                                &[JValueGen::Int(*id)],
                            )?)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    lists.push(to_java_list(env, &ids)?);
                }
                to_java_list(env, &lists)?
            }
        };
        Ok(env.new_object(
            TASK_DATA_CLASS,
            TASK_DATA_CONSTRUCTOR_SIG,
            &[
                JValueGen::Object(&fragments),
                JValueGen::Object(&repack_files),
            ],
        )?)
    }
}

impl IntoJava for &CompactionMetrics {
    fn into_java<'a>(self, env: &mut JNIEnv<'a>) -> Result<JObject<'a>> {
        Ok(env.new_object(
            COMPACTION_METRICS_CLASS,
            COMPACTION_METRICS_CONSTRUCTOR_SIG,
            &[
                JValueGen::Long(self.fragments_removed as i64),
                JValueGen::Long(self.fragments_added as i64),
                JValueGen::Long(self.files_removed as i64),
                JValueGen::Long(self.files_added as i64),
            ],
        )?)
    }
}

impl IntoJava for &CompactionOptions {
    fn into_java<'a>(self, env: &mut JNIEnv<'a>) -> Result<JObject<'a>> {
        let target_rows_per_fragment =
            to_java_long_obj(env, Some(self.target_rows_per_fragment as i64))?;
        let target_rows_per_fragment_opt = to_java_optional(env, target_rows_per_fragment)?;
        let max_rows_per_group = to_java_long_obj(env, Some(self.max_rows_per_group as i64))?;
        let max_rows_per_group_opt = to_java_optional(env, max_rows_per_group)?;
        let max_bytes_per_file = to_java_long_obj(env, self.max_bytes_per_file.map(|v| v as i64))?;
        let max_bytes_per_file_opt = to_java_optional(env, max_bytes_per_file)?;
        let min_bytes_per_file = to_java_long_obj(env, self.min_bytes_per_file.map(|v| v as i64))?;
        let min_bytes_per_file_opt = to_java_optional(env, min_bytes_per_file)?;
        let materialize_deletions = to_java_boolean_obj(env, Some(self.materialize_deletions))?;
        let materialize_deletions_opt = to_java_optional(env, materialize_deletions)?;
        let materialize_deletions_threshold =
            to_java_float_obj(env, Some(self.materialize_deletions_threshold))?;
        let materialize_deletions_threshold_opt =
            to_java_optional(env, materialize_deletions_threshold)?;
        let num_threads = to_java_long_obj(env, self.num_threads.map(|v| v as i64))?;
        let num_threads_opt = to_java_optional(env, num_threads)?;
        let batch_size = to_java_long_obj(env, self.batch_size.map(|v| v as i64))?;
        let batch_size_opt = to_java_optional(env, batch_size)?;
        let defer_index_remap = to_java_boolean_obj(env, Some(self.defer_index_remap))?;
        let defer_index_remap_opt = to_java_optional(env, defer_index_remap)?;
        let compaction_mode_obj = match self.compaction_mode {
            Some(mode) => {
                let name = match mode {
                    CompactionMode::Reencode => "REENCODE",
                    CompactionMode::TryBinaryCopy => "TRY_BINARY_COPY",
                    CompactionMode::ForceBinaryCopy => "FORCE_BINARY_COPY",
                };
                env.get_static_field(
                    COMPACTION_MODE_CLASS,
                    name,
                    format!("L{};", COMPACTION_MODE_CLASS),
                )?
                .l()?
            }
            None => JObject::null(),
        };
        let compaction_mode_opt = to_java_optional(env, compaction_mode_obj)?;
        let binary_copy_read_batch_bytes =
            to_java_long_obj(env, self.binary_copy_read_batch_bytes.map(|v| v as i64))?;
        let binary_copy_read_batch_bytes_opt = to_java_optional(env, binary_copy_read_batch_bytes)?;
        let max_source_fragments =
            to_java_long_obj(env, self.max_source_fragments.map(|v| v as i64))?;
        let max_source_fragments_opt = to_java_optional(env, max_source_fragments)?;
        let max_source_rows = to_java_long_obj(env, self.max_source_rows.map(|v| v as i64))?;
        let max_source_rows_opt = to_java_optional(env, max_source_rows)?;
        let max_source_bytes = to_java_long_obj(env, self.max_source_bytes.map(|v| v as i64))?;
        let max_source_bytes_opt = to_java_optional(env, max_source_bytes)?;
        let excluded_fragment_ids = self
            .excluded_fragment_ids
            .iter()
            .map(|fragment_id| to_java_long_obj(env, Some(*fragment_id as i64)))
            .collect::<Result<Vec<_>>>()?;
        let excluded_fragment_ids = to_java_list(env, &excluded_fragment_ids)?;
        let data_storage_version = match self.data_storage_version {
            Some(version) => env.new_string(version.to_string())?.into(),
            None => JObject::null(),
        };
        let data_storage_version_opt = to_java_optional(env, data_storage_version)?;
        let source_budget_mode_name = match self.source_budget_mode {
            SourceBudgetMode::Hard => "HARD",
            SourceBudgetMode::Soft => "SOFT",
        };
        let source_budget_mode = env
            .get_static_field(
                SOURCE_BUDGET_MODE_CLASS,
                source_budget_mode_name,
                format!("L{};", SOURCE_BUDGET_MODE_CLASS),
            )?
            .l()?;
        let source_budget_mode_opt = to_java_optional(env, source_budget_mode)?;
        let max_data_files_per_fragment =
            to_java_long_obj(env, self.max_data_files_per_fragment.map(|v| v as i64))?;
        let max_data_files_per_fragment_opt = to_java_optional(env, max_data_files_per_fragment)?;
        let scope = match self.scope {
            CompactionScope::All => "all",
            CompactionScope::RewriteFragments => "rewrite_fragments",
            CompactionScope::RepackColumns => "repack_columns",
        };
        let scope: JObject = env.new_string(scope)?.into();
        let scope_opt = to_java_optional(env, scope)?;
        let data_cache_bytes = to_java_long_obj(env, self.data_cache_bytes.map(|v| v as i64))?;
        let data_cache_bytes_opt = to_java_optional(env, data_cache_bytes)?;
        let io_buffer_size = to_java_long_obj(env, self.io_buffer_size.map(|v| v as i64))?;
        let io_buffer_size_opt = to_java_optional(env, io_buffer_size)?;

        Ok(env.new_object(
            COMPACTION_OPTIONS_CLASS,
            COMPACTION_OPTIONS_CONSTRUCTOR_SIG,
            &[
                JValueGen::Object(&target_rows_per_fragment_opt),
                JValueGen::Object(&max_rows_per_group_opt),
                JValueGen::Object(&max_bytes_per_file_opt),
                JValueGen::Object(&min_bytes_per_file_opt),
                JValueGen::Object(&materialize_deletions_opt),
                JValueGen::Object(&materialize_deletions_threshold_opt),
                JValueGen::Object(&num_threads_opt),
                JValueGen::Object(&batch_size_opt),
                JValueGen::Object(&defer_index_remap_opt),
                JValueGen::Object(&compaction_mode_opt),
                JValueGen::Object(&binary_copy_read_batch_bytes_opt),
                JValueGen::Object(&max_source_fragments_opt),
                JValueGen::Object(&max_source_rows_opt),
                JValueGen::Object(&max_source_bytes_opt),
                JValueGen::Object(&excluded_fragment_ids),
                JValueGen::Object(&data_storage_version_opt),
                JValueGen::Object(&source_budget_mode_opt),
                JValueGen::Object(&max_data_files_per_fragment_opt),
                JValueGen::Object(&scope_opt),
                JValueGen::Object(&data_cache_bytes_opt),
                JValueGen::Object(&io_buffer_size_opt),
            ],
        )?)
    }
}

impl IntoJava for &CompactionPlan {
    fn into_java<'a>(self, env: &mut JNIEnv<'a>) -> Result<JObject<'a>> {
        let tasks = export_vec(env, &self.tasks)?;
        let compaction_options = self.options.into_java(env)?;
        Ok(env.new_object(
            COMPACTION_PLAN_CLASS,
            COMPACTION_PLAN_CONSTRUCTOR_SIG,
            &[
                JValueGen::Object(&tasks),
                JValueGen::Long(self.read_version as i64),
                JValueGen::Object(&compaction_options),
            ],
        )?)
    }
}

impl IntoJava for &RewriteResult {
    fn into_java<'a>(self, env: &mut JNIEnv<'a>) -> Result<JObject<'a>> {
        let metrics = self.metrics.into_java(env)?;
        let new_fragments = export_vec(env, &self.new_fragments)?;
        let original_fragments = export_vec(env, &self.original_fragments)?;
        let row_addrs: JObject<'_> = if let Some(row_addrs) = &self.row_addrs {
            env.byte_array_from_slice(row_addrs)?.into()
        } else {
            JObject::null()
        };
        let (repacked_fragment_id, repacked_files) = match &self.repacked_files {
            Some(repacked) => (
                to_java_long_obj(env, Some(repacked.fragment_id as i64))?,
                export_vec(env, &repacked.files)?,
            ),
            None => (JObject::null(), JObject::null()),
        };
        Ok(env.new_object(
            REWRITE_RESULT_CLASS,
            REWRITE_RESULT_CONSTRUCTOR_SIG,
            &[
                JValueGen::Object(&metrics),
                JValueGen::Object(&new_fragments),
                JValueGen::Object(&original_fragments),
                JValueGen::Long(self.read_version as i64),
                JValueGen::Object(&row_addrs),
                JValueGen::Object(&repacked_fragment_id),
                JValueGen::Object(&repacked_files),
            ],
        )?)
    }
}

impl FromJObjectWithEnv<CompactionMetrics> for JObject<'_> {
    fn extract_object(&self, env: &mut JNIEnv<'_>) -> Result<CompactionMetrics> {
        let fragments_removed = env
            .call_method(self, "getFragmentsRemoved", "()J", &[])?
            .j()? as usize;
        let fragments_added = env
            .call_method(self, "getFragmentsAdded", "()J", &[])?
            .j()? as usize;
        let files_removed = env.call_method(self, "getFilesRemoved", "()J", &[])?.j()? as usize;
        let files_added = env.call_method(self, "getFilesAdded", "()J", &[])?.j()? as usize;
        Ok(CompactionMetrics {
            fragments_removed,
            fragments_added,
            files_removed,
            files_added,
        })
    }
}

impl FromJObjectWithEnv<TaskData> for JObject<'_> {
    fn extract_object(&self, env: &mut JNIEnv<'_>) -> Result<TaskData> {
        let task_data = import_vec_from_method(env, self, "getFragments", |env, fragment| {
            fragment.extract_object(env)
        })?;
        let repack_files = env
            .call_method(self, "getRepackFiles", "()Ljava/util/List;", &[])?
            .l()?;
        let kind = if repack_files.is_null() {
            CompactionTaskKind::RewriteFragments
        } else {
            let files =
                import_vec_to_rust(env, &repack_files, |env, file| env.get_integers(&file))?;
            CompactionTaskKind::RepackColumns { files }
        };
        // A Java task carries no output properties: its outputs carry no
        // definition and no metadata.
        Ok(TaskData {
            fragments: task_data,
            kind,
            output_clustering_id: None,
            output_metadata: Default::default(),
        })
    }
}

impl FromJObjectWithEnv<RewriteResult> for JObject<'_> {
    fn extract_object(&self, env: &mut JNIEnv<'_>) -> Result<RewriteResult> {
        let metrics_obj = env
            .call_method(
                self,
                "getMetrics",
                "()Lorg/lance/compaction/CompactionMetrics;",
                &[],
            )?
            .l()?;
        let metrics = metrics_obj.extract_object(env)?;
        let new_fragments =
            import_vec_from_method(env, self, "getNewFragments", |env, fragment| {
                fragment.extract_object(env)
            })?;
        let read_version = env.call_method(self, "getReadVersion", "()J", &[])?.j()? as u64;
        let original_fragments =
            import_vec_from_method(env, self, "getOriginalFragments", |env, fragment| {
                fragment.extract_object(env)
            })?;
        let row_addrs_obj: JByteArray<'_> = env
            .call_method(self, "getRowAddrs", "()[B", &[])?
            .l()?
            .into();
        let row_addrs = if row_addrs_obj.is_null() {
            None
        } else {
            Some(env.convert_byte_array(row_addrs_obj)?)
        };
        let repacked_fragment_id = env
            .call_method(self, "getRepackedFragmentId", "()Ljava/lang/Long;", &[])?
            .l()?;
        let repacked_files = if repacked_fragment_id.is_null() {
            None
        } else {
            let fragment_id = env
                .call_method(&repacked_fragment_id, "longValue", "()J", &[])?
                .j()? as u64;
            let files = import_vec_from_method(env, self, "getRepackedFiles", |env, file| {
                file.extract_object(env)
            })?;
            Some(RepackedFiles { fragment_id, files })
        };
        Ok(RewriteResult {
            metrics,
            new_fragments,
            read_version,
            original_fragments,
            row_addrs,
            repacked_files,
        })
    }
}

#[cfg(test)]
mod tests {
    use lance::dataset::optimize::TaskData;

    use super::refuse_output_properties;

    fn task(clustering_id: Option<u32>, metadata: &[(&str, &str)]) -> TaskData {
        TaskData {
            fragments: vec![],
            kind: Default::default(),
            output_clustering_id: clustering_id,
            output_metadata: metadata
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
        }
    }

    #[test]
    fn a_task_with_output_properties_is_refused_and_a_plain_one_passes() {
        refuse_output_properties(&task(None, &[])).unwrap();
        for (id, metadata) in [
            (Some(7), &[][..]),
            (None, &[("bucket", "3")][..]),
            (Some(7), &[("bucket", "3")][..]),
        ] {
            let error = refuse_output_properties(&task(id, metadata)).unwrap_err();
            let text = format!("{error:?}");
            assert!(text.contains("Java binding"), "{text}");
        }
    }
}
