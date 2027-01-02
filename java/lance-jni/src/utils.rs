// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use crate::sq_model::extract_sq_build_params;
use arrow::array::{ArrayRef, FixedSizeListArray, Float32Array};
use arrow_schema::{DataType, Field};
use jni::JNIEnv;
use jni::objects::{JFloatArray, JMap, JObject, JPrimitiveArray, JString, JValue, JValueGen};
use jni::signature::{Primitive, ReturnType};
use jni::sys::{jboolean, jfloat, jlong};
use lance::dataset::optimize::{
    CompactionMode, CompactionOptions, CompactionScope, SourceBudgetMode,
};
use lance::dataset::{WriteMode, WriteParams};
use lance::index::vector::{IndexFileVersion, StageParams, VectorIndexParams};
use lance::io::StorageParams;
use lance_file::version::LanceFileVersion;
use lance_file::writer::FileWriterOptions;
use lance_index::IndexParams;
use lance_index::vector::hnsw::builder::HnswBuildParams;
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::vector::pq::PQBuildParams;
use lance_linalg::distance::DistanceType;

use crate::error::{Error, Result};
use crate::ffi::JNIEnvExt;
use crate::rq_model::extract_rq_build_params;

use crate::traits::{
    FromJObjectWithEnv, JLance, JNI_COLLECTIONS, NUMERIC_BATCH_SIZE, NumericElement, export_vec,
};
use lance_index::vector::{ApproxMode, Query};
use std::collections::HashMap;
use std::fmt::Display;
use std::str::FromStr;

fn non_negative_usize<T>(value: T, field: &str) -> Result<usize>
where
    T: TryInto<usize> + Copy + Display,
{
    value
        .try_into()
        .map_err(|_| Error::input_error(format!("{field} must be non-negative, got {value}")))
}

fn non_negative_u64<T>(value: T, field: &str) -> Result<u64>
where
    T: TryInto<u64> + Copy + Display,
{
    value
        .try_into()
        .map_err(|_| Error::input_error(format!("{field} must be non-negative, got {value}")))
}

pub fn extract_storage_options(
    env: &mut JNIEnv,
    storage_options_obj: &JObject,
) -> Result<HashMap<String, String>> {
    let jmap = JMap::from_env(env, storage_options_obj)?;
    let storage_options: HashMap<String, String> = to_rust_map(env, &jmap)?;
    Ok(storage_options)
}

pub fn extract_base_store_params(
    env: &mut JNIEnv,
    base_store_params_obj: &JObject,
) -> Result<HashMap<String, StorageParams>> {
    if base_store_params_obj.is_null() {
        return Ok(HashMap::new());
    }

    env.with_local_frame(16, |env| {
        let jmap = JMap::from_env(env, base_store_params_obj)?;
        let mut base_store_params = HashMap::new();
        let mut iter = jmap.iter(env)?;

        while let Some((key, value)) = iter.next(env)? {
            if value.is_null() {
                return Err(Error::input_error(
                    "baseStoreParams values must be non-null maps".to_string(),
                ));
            }

            let key_jstring = JString::from(key);
            let base_path: String = env.get_string(&key_jstring)?.into();
            let storage_options = extract_storage_options(env, &value)?;
            base_store_params.insert(
                base_path,
                StorageParams {
                    storage_options_accessor: Some(Arc::new(
                        lance::io::StorageOptionsAccessor::with_static_options(storage_options),
                    )),
                    ..Default::default()
                },
            );
        }

        Ok::<_, Error>(base_store_params)
    })
}

pub(crate) fn parse_approx_mode(value: &str) -> Result<ApproxMode> {
    match value {
        "fast" => Ok(ApproxMode::Fast),
        "normal" => Ok(ApproxMode::Normal),
        "accurate" => Ok(ApproxMode::Accurate),
        _ => Err(Error::input_error(format!(
            "Invalid approx mode '{}'. Expected one of: fast, normal, accurate",
            value
        ))),
    }
}

pub(crate) fn extract_file_writer_options(
    env: &mut JNIEnv,
    file_write_options: &JObject,
) -> Result<Option<FileWriterOptions>> {
    let data_cache_bytes =
        env.get_optional_u64_from_method(file_write_options, "getDataCacheBytes")?;
    let max_page_bytes = env.get_optional_u64_from_method(file_write_options, "getMaxPageBytes")?;

    if data_cache_bytes.is_none() && max_page_bytes.is_none() {
        return Ok(None);
    }

    Ok(Some(FileWriterOptions {
        data_cache_bytes,
        max_page_bytes,
        ..Default::default()
    }))
}

#[allow(clippy::too_many_arguments)]
pub fn extract_write_params(
    env: &mut JNIEnv,
    max_rows_per_file: &JObject,
    max_rows_per_group: &JObject,
    max_bytes_per_file: &JObject,
    mode: &JObject,
    enable_stable_row_ids: &JObject,
    data_storage_version: &JObject,
    enable_v2_manifest_paths: Option<&JObject>,
    storage_options_obj: &JObject,
    base_store_params_obj: &JObject,
    initial_bases: &JObject,                     // Optional<BasePath>
    target_bases: &JObject,                      // Optional<String>
    allow_external_blob_outside_bases: &JObject, // Optional<Boolean>
    blob_pack_file_size_threshold: &JObject,     // Optional<Long>
    file_write_options: &JObject,                // FileWriteOptions
) -> Result<WriteParams> {
    let mut write_params = WriteParams::default();

    if let Some(max_rows_per_file_val) = env.get_int_opt(max_rows_per_file)? {
        write_params.max_rows_per_file =
            non_negative_usize(max_rows_per_file_val, "max_rows_per_file")?;
    }
    if let Some(max_rows_per_group_val) = env.get_int_opt(max_rows_per_group)? {
        write_params.max_rows_per_group =
            non_negative_usize(max_rows_per_group_val, "max_rows_per_group")?;
    }
    if let Some(max_bytes_per_file_val) = env.get_long_opt(max_bytes_per_file)? {
        write_params.max_bytes_per_file =
            non_negative_usize(max_bytes_per_file_val, "max_bytes_per_file")?;
    }
    if let Some(mode_val) = env.get_string_opt(mode)? {
        write_params.mode = WriteMode::try_from(mode_val.as_str())?;
    }
    if let Some(enable_stable_row_ids_val) = env.get_boolean_opt(enable_stable_row_ids)? {
        write_params.enable_stable_row_ids = enable_stable_row_ids_val;
    }
    if let Some(data_storage_version_val) = env.get_string_opt(data_storage_version)? {
        write_params.data_storage_version = Some(LanceFileVersion::from_str(
            data_storage_version_val.as_str(),
        )?);
    }

    // Enable v2 manifest paths by default.
    write_params.enable_v2_manifest_paths =
        if let Some(enable_v2_manifest_paths) = enable_v2_manifest_paths {
            env.get_boolean_opt(enable_v2_manifest_paths)?
                .unwrap_or(true)
        } else {
            true
        };

    let storage_options: HashMap<String, String> =
        extract_storage_options(env, storage_options_obj)?;
    let base_store_params = extract_base_store_params(env, base_store_params_obj)?;

    if let Some(initial_bases) =
        env.get_list_opt(initial_bases, |env, elem| elem.extract_object(env))?
    {
        write_params.initial_bases = Some(initial_bases);
    }

    if let Some(names) = env.get_strings_opt(target_bases)? {
        write_params.target_base_names_or_paths = Some(names);
    }

    if let Some(allow) = env.get_boolean_opt(allow_external_blob_outside_bases)? {
        write_params.allow_external_blob_outside_bases = allow;
    }
    if let Some(max_bytes) = env.get_long_opt(blob_pack_file_size_threshold)? {
        write_params.blob_pack_file_size_threshold = Some(non_negative_usize(
            max_bytes,
            "blob_pack_file_size_threshold",
        )?);
    }
    write_params.file_writer_options = extract_file_writer_options(env, file_write_options)?;

    // Create storage options accessor from static storage_options
    let accessor = if storage_options.is_empty() {
        None
    } else {
        Some(Arc::new(
            lance::io::StorageOptionsAccessor::with_static_options(storage_options),
        ))
    };

    write_params.store_params = Some(StorageParams {
        storage_options_accessor: accessor,
        ..Default::default()
    });
    for (base_path, store_params) in base_store_params {
        write_params = write_params.with_base_store_params(base_path, store_params);
    }
    Ok(write_params)
}

#[allow(clippy::too_many_arguments)]
pub fn build_compaction_options(
    env: &mut JNIEnv,
    target_rows_per_fragment: &JObject,        // Optional<Long>
    max_rows_per_group: &JObject,              // Optional<Long>
    max_bytes_per_file: &JObject,              // Optional<Long>
    min_bytes_per_file: &JObject,              // Optional<Long>
    materialize_deletions: &JObject,           // Optional<Boolean>
    materialize_deletions_threshold: &JObject, // Optional<Float>
    num_threads: &JObject,                     // Optional<Long>
    batch_size: &JObject,                      // Optional<Long>
    defer_index_remap: &JObject,               // Optional<Boolean>
    compaction_mode: &JObject,                 // Optional<String>
    binary_copy_read_batch_bytes: &JObject,    // Optional<Long>
    max_source_fragments: &JObject,            // Optional<Long>
    max_source_rows: &JObject,                 // Optional<Long>
    max_source_bytes: &JObject,                // Optional<Long>
    excluded_fragment_ids: &JObject,           // List<Long>
    data_storage_version: &JObject,            // Optional<String>
    source_budget_mode: Option<&JObject>,      // Optional<String>
    data_cache_bytes: &JObject,                // Optional<Long>
    io_buffer_size: &JObject,                  // Optional<Long>
    config: &std::collections::HashMap<String, String>,
) -> Result<CompactionOptions> {
    let mut compaction_options = CompactionOptions::from_dataset_config(config)?;

    if let Some(bytes) = env.get_long_opt(data_cache_bytes)? {
        compaction_options.data_cache_bytes = Some(u64::try_from(bytes).map_err(|_| {
            lance::Error::invalid_input(format!(
                "data_cache_bytes must be non-negative, got {bytes}"
            ))
        })?);
    }

    if let Some(bytes) = env.get_long_opt(io_buffer_size)? {
        compaction_options.io_buffer_size = Some(u64::try_from(bytes).map_err(|_| {
            lance::Error::invalid_input(format!("io_buffer_size must be non-negative, got {bytes}"))
        })?);
    }

    if let Some(target_rows_per_fragment_val) = env.get_long_opt(target_rows_per_fragment)? {
        compaction_options.target_rows_per_fragment =
            non_negative_usize(target_rows_per_fragment_val, "target_rows_per_fragment")?;
    }
    if let Some(max_rows_per_group_val) = env.get_long_opt(max_rows_per_group)? {
        compaction_options.max_rows_per_group =
            non_negative_usize(max_rows_per_group_val, "max_rows_per_group")?;
    }
    if let Some(max_bytes_per_file_val) = env.get_long_opt(max_bytes_per_file)? {
        compaction_options.max_bytes_per_file = Some(non_negative_usize(
            max_bytes_per_file_val,
            "max_bytes_per_file",
        )?);
    }
    if let Some(bytes) = env.get_long_opt(min_bytes_per_file)? {
        compaction_options.min_bytes_per_file = Some(usize::try_from(bytes).map_err(|_| {
            lance::Error::invalid_input(format!(
                "min_bytes_per_file must be a positive integer, got {bytes}"
            ))
        })?);
    }
    if let Some(materialize_deletions_val) = env.get_boolean_opt(materialize_deletions)? {
        compaction_options.materialize_deletions = materialize_deletions_val;
    }
    if let Some(materialize_deletions_threshold_val) =
        env.get_f32_opt(materialize_deletions_threshold)?
    {
        compaction_options.materialize_deletions_threshold = materialize_deletions_threshold_val;
    }
    if let Some(num_threads_val) = env.get_long_opt(num_threads)? {
        compaction_options.num_threads = Some(non_negative_usize(num_threads_val, "num_threads")?);
    }
    if let Some(batch_size_val) = env.get_long_opt(batch_size)? {
        compaction_options.batch_size = Some(non_negative_usize(batch_size_val, "batch_size")?);
    }
    if let Some(defer_index_remap_val) = env.get_boolean_opt(defer_index_remap)? {
        compaction_options.defer_index_remap = defer_index_remap_val;
    }
    if let Some(compaction_mode_val) = env.get_string_opt(compaction_mode)? {
        compaction_options.compaction_mode =
            Some(CompactionMode::try_from(compaction_mode_val.as_str())?);
    }
    if let Some(binary_copy_read_batch_bytes_val) =
        env.get_long_opt(binary_copy_read_batch_bytes)?
    {
        compaction_options.binary_copy_read_batch_bytes = Some(non_negative_usize(
            binary_copy_read_batch_bytes_val,
            "binary_copy_read_batch_bytes",
        )?);
    }
    if let Some(max_source_fragments_val) = env.get_long_opt(max_source_fragments)? {
        compaction_options.max_source_fragments = Some(non_negative_usize(
            max_source_fragments_val,
            "max_source_fragments",
        )?);
    }
    if let Some(max_source_rows_val) = env.get_long_opt(max_source_rows)? {
        compaction_options.max_source_rows =
            Some(non_negative_usize(max_source_rows_val, "max_source_rows")?);
    }
    if let Some(max_source_bytes_val) = env.get_long_opt(max_source_bytes)? {
        compaction_options.max_source_bytes =
            Some(non_negative_u64(max_source_bytes_val, "max_source_bytes")?);
    }
    compaction_options.excluded_fragment_ids = env
        .get_longs(excluded_fragment_ids)?
        .into_iter()
        .map(|fragment_id| {
            u32::try_from(fragment_id).map_err(|_| {
                Error::input_error(format!(
                    "excluded_fragment_ids must contain values between 0 and {}, got {}",
                    u32::MAX,
                    fragment_id
                ))
            })
        })
        .collect::<Result<Vec<_>>>()?;
    if let Some(version) = env.get_string_opt(data_storage_version)? {
        compaction_options.data_storage_version = Some(LanceFileVersion::from_str(&version)?);
    }
    if let Some(source_budget_mode) = source_budget_mode
        && let Some(source_budget_mode) = env.get_string_opt(source_budget_mode)?
    {
        compaction_options.source_budget_mode =
            SourceBudgetMode::try_from(source_budget_mode.as_str())?;
    }

    Ok(compaction_options)
}

/// Apply the column repack options a Java `CompactionOptions` carries.
pub fn apply_repack_options(
    env: &mut JNIEnv,
    options: &mut CompactionOptions,
    max_data_files_per_fragment: &JObject, // Optional<Long>
    scope: &JObject,                       // Optional<String>
) -> Result<()> {
    if let Some(max) = env.get_long_opt(max_data_files_per_fragment)? {
        options.max_data_files_per_fragment = Some(usize::try_from(max).map_err(|_| {
            Error::input_error(format!(
                "max_data_files_per_fragment must be positive, got {max}"
            ))
        })?);
    }
    if let Some(scope) = env.get_string_opt(scope)? {
        options.scope = CompactionScope::try_from(scope.as_str())?;
    }
    Ok(())
}

// Convert from Java Optional<Query> to Rust Option<Query>
pub fn get_query(env: &mut JNIEnv, query_obj: JObject) -> Result<Option<Query>> {
    let query = env.get_optional(&query_obj, |env, java_obj| {
        let column = env.get_string_from_method(&java_obj, "getColumn")?;
        let key_array = env.get_vec_f32_from_method(&java_obj, "getKey")?;
        let key = Arc::new(Float32Array::from(key_array));

        let k = env.get_int_as_usize_from_method(&java_obj, "getK")?;
        let lower_bound =
            env.get_optional_from_method(&java_obj, "getLowerBound", |env, value| {
                env.get_f32_from_method(&value, "floatValue")
            })?;
        let upper_bound =
            env.get_optional_from_method(&java_obj, "getUpperBound", |env, value| {
                env.get_f32_from_method(&value, "floatValue")
            })?;
        let minimum_nprobes = env.get_int_as_usize_from_method(&java_obj, "getMinimumNprobes")?;
        let maximum_nprobes = env.get_optional_usize_from_method(&java_obj, "getMaximumNprobes")?;

        let ef = env.get_optional_usize_from_method(&java_obj, "getEf")?;

        let refine_factor = env.get_optional_u32_from_method(&java_obj, "getRefineFactor")?;
        // Query filters cannot represent scanner execution stages, but read the
        // property here so JNI contract tests cover the Java method signature.
        let _quantized_refine_factor =
            env.get_optional_u32_from_method(&java_obj, "getQuantizedRefineFactor")?;

        let distance_type = if let Some(distance_type_str) =
            env.get_optional_string_from_method(&java_obj, "getDistanceTypeString")?
        {
            Some(DistanceType::try_from(distance_type_str.as_str())?)
        } else {
            None
        };

        let use_index = env.get_boolean_from_method(&java_obj, "isUseIndex")?;
        let query_parallelism = env
            .call_method(&java_obj, "getQueryParallelism", "()I", &[])?
            .i()?;
        let approx_mode_str = env.get_string_from_method(&java_obj, "getApproxModeString")?;
        let approx_mode = parse_approx_mode(&approx_mode_str)?;

        let search_effort = env
            .call_method(&java_obj, "getSearchEffort", "()D", &[])?
            .d()?;
        let query = Query {
            column,
            key,
            k,
            lower_bound,
            upper_bound,
            minimum_nprobes,
            maximum_nprobes,
            search_effort,
            ef,
            refine_factor,
            metric_type: distance_type,
            use_index,
            dist_q_c: 0.0,
            query_parallelism,
            approx_mode,
            segment_ef: Default::default(),
            // Java does not expose `rq_graph_scoring` yet.
            rq_graph_scoring: Default::default(),
        };
        query.validate_search_effort()?;
        Ok(query)
    })?;

    Ok(query)
}

pub fn get_vector_index_params(
    env: &mut JNIEnv,
    index_params_obj: JObject,
) -> Result<Box<dyn IndexParams>> {
    let vector_index_params_option = env.get_optional_from_method(
        &index_params_obj,
        "getVectorIndexParams",
        |env, vector_index_params_obj| {
            // Get distance type from VectorIndexParams
            let distance_type_obj: JString = env
                .call_method(
                    &vector_index_params_obj,
                    "getDistanceTypeString",
                    "()Ljava/lang/String;",
                    &[],
                )?
                .l()?
                .into();
            let distance_type_str: String = env.get_string(&distance_type_obj)?.into();
            let distance_type = DistanceType::try_from(distance_type_str.as_str())?;

            let ivf_params_obj = env
                .call_method(
                    &vector_index_params_obj,
                    "getIvfParams",
                    "()Lorg/lance/index/vector/IvfBuildParams;",
                    &[],
                )?
                .l()?;

            let mut stages = Vec::new();

            // Parse IvfBuildParams
            let num_partitions =
                env.get_int_as_usize_from_method(&ivf_params_obj, "getNumPartitions")?;
            let max_iters = env.get_int_as_usize_from_method(&ivf_params_obj, "getMaxIters")?;
            let sample_rate = env.get_int_as_usize_from_method(&ivf_params_obj, "getSampleRate")?;
            let shuffle_partition_batches =
                env.get_int_as_usize_from_method(&ivf_params_obj, "getShufflePartitionBatches")?;
            let shuffle_partition_concurrency = env
                .get_int_as_usize_from_method(&ivf_params_obj, "getShufflePartitionConcurrency")?;

            let mut ivf_params = IvfBuildParams {
                num_partitions: Some(num_partitions),
                max_iters,
                sample_rate,
                shuffle_partition_batches,
                shuffle_partition_concurrency,
                ..Default::default()
            };

            // Optional pre-trained IVF centroids from Java IvfBuildParams
            // Method signature: float[] getCentroids()
            let centroids_obj = env
                .call_method(&ivf_params_obj, "getCentroids", "()[F", &[])?
                .l()?;

            if !centroids_obj.is_null() {
                let jarray: JFloatArray = centroids_obj.into();
                let length = env.get_array_length(&jarray)?;
                if length > 0 {
                    if !(length as usize).is_multiple_of(num_partitions) {
                        return Err(Error::input_error(format!(
                            "Invalid IVF centroids: length {} is not divisible by num_partitions {}",
                            length, num_partitions
                        )));
                    }
                    let mut buffer = vec![0.0f32; length as usize];
                    env.get_float_array_region(&jarray, 0, &mut buffer)?;
                    let dimension = buffer.len() / num_partitions;

                    let values = Float32Array::from(buffer);
                    let fsl = FixedSizeListArray::try_new(
                        Arc::new(Field::new("item", DataType::Float32, false)),
                        dimension as i32,
                        Arc::new(values) as ArrayRef,
                        None,
                    )
                    .map_err(|e| {
                        Error::input_error(format!(
                            "Failed to construct FixedSizeListArray for IVF centroids: {e}"
                        ))
                    })?;

                    ivf_params.centroids = Some(Arc::new(fsl));
                }
            }

            crate::partition_artifact::apply_artifact_options(
                env,
                &ivf_params_obj,
                &mut ivf_params,
            )?;

            stages.push(StageParams::Ivf(ivf_params));

            // Parse HnswBuildParams
            let hnsw_params = env.get_optional_from_method(
                &vector_index_params_obj,
                "getHnswParams",
                |env, hnsw_obj| {
                    let max_level = env.get_u16_from_method(&hnsw_obj, "getMaxLevel")?;
                    let m = env.get_int_as_usize_from_method(&hnsw_obj, "getM")?;
                    let ef_construction =
                        env.get_int_as_usize_from_method(&hnsw_obj, "getEfConstruction")?;
                    let prefetch_distance =
                        env.get_optional_usize_from_method(&hnsw_obj, "getPrefetchDistance")?;

                    Ok(HnswBuildParams {
                        max_level,
                        m,
                        ef_construction,
                        prefetch_distance,
                    })
                },
            )?;

            if let Some(hnsw_params) = hnsw_params {
                stages.push(StageParams::Hnsw(hnsw_params));
            }

            // Parse PQBuildParams
            let pq_params = env.get_optional_from_method(
                &vector_index_params_obj,
                "getPqParams",
                |env, pq_obj| {
                    let num_sub_vectors =
                        env.get_int_as_usize_from_method(&pq_obj, "getNumSubVectors")?;
                    let num_bits = env.get_int_as_usize_from_method(&pq_obj, "getNumBits")?;
                    let max_iters = env.get_int_as_usize_from_method(&pq_obj, "getMaxIters")?;
                    let kmeans_redos =
                        env.get_int_as_usize_from_method(&pq_obj, "getKmeansRedos")?;
                    let sample_rate = env.get_int_as_usize_from_method(&pq_obj, "getSampleRate")?;

                    // Optional pre-trained PQ codebook from Java PQBuildParams
                    // Method signature: float[] getCodebook()
                    let codebook_obj = env
                        .call_method(&pq_obj, "getCodebook", "()[F", &[])?
                        .l()?;

                    let codebook = if !codebook_obj.is_null() {
                        let jarray: JFloatArray = codebook_obj.into();
                        let length = env.get_array_length(&jarray)?;
                        if length > 0 {
                            let mut buffer = vec![0.0f32; length as usize];
                            env.get_float_array_region(&jarray, 0, &mut buffer)?;
                            let values = Float32Array::from(buffer);
                            Some(Arc::new(values) as _)
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    Ok(PQBuildParams {
                        num_sub_vectors,
                        num_bits,
                        max_iters,
                        kmeans_redos,
                        kmeans_algorithm: Default::default(),
                        codebook,
                        sample_rate,
                    })
                },
            )?;

            if let Some(pq_params) = pq_params {
                stages.push(StageParams::PQ(pq_params));
            }

            // Parse SQBuildParams
            let sq_params = env.get_optional_from_method(
                &vector_index_params_obj,
                "getSqParams",
                extract_sq_build_params,
            )?;

            if let Some(sq_params) = sq_params {
                stages.push(StageParams::SQ(sq_params));
            }

            // Parse RQBuildParams
            let rq_params = env.get_optional_from_method(
                &vector_index_params_obj,
                "getRqParams",
                extract_rq_build_params,
            )?;

            if let Some(rq_params) = rq_params {
                stages.push(StageParams::RQ(rq_params));
            }

            Ok(VectorIndexParams {
                metric_type: distance_type,
                stages,
                version: IndexFileVersion::V3,
                skip_transpose: false,
                runtime_hints: Default::default(),
            })
        },
    )?;

    match vector_index_params_option {
        Some(params) => Ok(Box::new(params) as Box<dyn IndexParams>),
        None => Err(Error::input_error(
            "VectorIndexParams not present".to_string(),
        )),
    }
}

pub fn get_scalar_index_params(
    env: &mut JNIEnv,
    index_params_obj: JObject,
) -> Result<(String, Option<String>)> {
    env.get_optional_from_method(
        &index_params_obj,
        "getScalarIndexParams",
        |env, scalar_params_obj| {
            let index_type = env.get_string_from_method(&scalar_params_obj, "getIndexType")?;

            let params = env.get_optional_from_method(
                &scalar_params_obj,
                "getJsonParams",
                |env, params_obj| {
                    let params_str: JString = params_obj.into();
                    let params_string: String = env.get_string(&params_str)?.into();
                    Ok(params_string)
                },
            )?;

            Ok((index_type, params))
        },
    )?
    .ok_or_else(|| Error::input_error("ScalarIndexParams not present".to_string()))
}

pub fn to_rust_map(env: &mut JNIEnv, jmap: &JMap) -> Result<HashMap<String, String>> {
    env.with_local_frame(16, |env| {
        let mut map = HashMap::new();
        let mut iter = jmap.iter(env)?;

        while let Some((key, value)) = iter.next(env)? {
            let key_jstring = JString::from(key);
            let value_jstring = JString::from(value);
            let key_string: String = env.get_string(&key_jstring)?.into();
            let value_string: String = env.get_string(&value_jstring)?.into();
            map.insert(key_string, value_string);
        }

        Ok::<_, Error>(map)
    })
}

pub fn to_java_map<'local>(
    env: &mut JNIEnv<'local>,
    map: &HashMap<String, String>,
) -> Result<JObject<'local>> {
    let java_map = cached_object!(env, "java/util/HashMap", "()V", &[])?;
    if !map.is_empty() {
        let target = env.get_map(&java_map)?;
        for (key, value) in map {
            let key = env.auto_local(env.new_string(key)?);
            let value = env.auto_local(env.new_string(value)?);
            target.put(env, &key, &value)?;
        }
    }
    Ok(java_map)
}

fn export_numeric_list<'local, T: NumericElement>(
    env: &mut JNIEnv<'local>,
    len: usize,
    mut fill: impl FnMut(&mut Vec<T>, usize) -> Result<()>,
    new_array: impl FnOnce(&JNIEnv<'local>, i32) -> jni::errors::Result<JPrimitiveArray<'local, T>>,
    copy: impl Fn(&JNIEnv<'local>, &JPrimitiveArray<'local, T>, &[T]) -> jni::errors::Result<()>,
) -> Result<JObject<'local>> {
    let capacity = i32::try_from(len)
        .map_err(|_| Error::runtime_error("List exceeds Java capacity".into()))?;
    let list = cached_object!(env, "java/util/ArrayList", "(I)V", &[JValue::Int(capacity)])?;
    if len == 0 {
        return Ok(list);
    }
    let batch_size = len.min(NUMERIC_BATCH_SIZE);
    let array = new_array(env, batch_size as i32)?;
    let array = env.auto_local(array);
    let bridge = env.find_class(JNI_COLLECTIONS)?;
    let bridge = env.auto_local(bridge);
    let (method, signature) = T::BOX;
    let append = env.get_static_method_id(&bridge, method, signature)?;
    let mut buffer = Vec::with_capacity(batch_size);
    for start in (0..len).step_by(batch_size) {
        buffer.clear();
        fill(&mut buffer, batch_size.min(len - start))?;
        copy(env, &array, &buffer)?;
        // SAFETY: NumericElement matches the primitive array to the box
        // signature (List, primitive array, int) -> void on this live class.
        unsafe {
            env.call_static_method_unchecked(
                &bridge,
                append,
                ReturnType::Primitive(Primitive::Void),
                &[
                    JValue::Object(&list).as_jni(),
                    JValue::Object(&array).as_jni(),
                    JValue::Int(buffer.len() as i32).as_jni(),
                ],
            )?;
        }
    }
    Ok(list)
}

pub(crate) fn to_java_int_list<'local>(
    env: &mut JNIEnv<'local>,
    mut values: impl ExactSizeIterator<Item = Result<i32>>,
) -> Result<JObject<'local>> {
    export_numeric_list(
        env,
        values.len(),
        |buffer, n| {
            values.by_ref().take(n).try_for_each(|value| {
                buffer.push(value?);
                Ok(())
            })
        },
        JNIEnv::new_int_array,
        |env, array, src| env.set_int_array_region(array, 0, src),
    )
}

pub(crate) fn to_java_long_list<'local>(
    env: &mut JNIEnv<'local>,
    mut values: impl ExactSizeIterator<Item = i64>,
) -> Result<JObject<'local>> {
    // Singleton lists cost less to construct directly than via a temporary long[].
    if values.len() == 1
        && let Some(value) = values.next()
    {
        return export_vec(env, &[JLance(value)]);
    }
    export_numeric_list(
        env,
        values.len(),
        |buffer, n| {
            buffer.extend(values.by_ref().take(n));
            Ok(())
        },
        JNIEnv::new_long_array,
        |env, array, src| env.set_long_array_region(array, 0, src),
    )
}

pub fn to_java_list<'local>(
    env: &mut JNIEnv<'local>,
    list: &Vec<JObject>,
) -> Result<JObject<'local>> {
    let java_list = env.new_object("java/util/ArrayList", "()V", &[])?;
    for item in list {
        env.call_method(
            &java_list,
            "add",
            "(Ljava/lang/Object;)Z",
            &[JValue::Object(item)],
        )?;
    }
    Ok(java_list)
}

pub fn to_java_optional<'local>(
    env: &mut JNIEnv<'local>,
    value: JObject,
) -> Result<JObject<'local>> {
    Ok(env
        .call_static_method(
            "java/util/Optional",
            "ofNullable",
            "(Ljava/lang/Object;)Ljava/util/Optional;",
            &[JValueGen::Object(&value)],
        )?
        .l()?)
}

pub fn to_java_long_obj<'local>(
    env: &mut JNIEnv<'local>,
    value: Option<i64>,
) -> Result<JObject<'local>> {
    match value {
        Some(base_index) => Ok(env.new_object(
            "java/lang/Long",
            "(J)V",
            &[JValue::Long(base_index as jlong)],
        )?),
        None => Ok(JObject::null()),
    }
}

pub fn to_java_boolean_obj<'local>(
    env: &mut JNIEnv<'local>,
    value: Option<bool>,
) -> Result<JObject<'local>> {
    match value {
        Some(base_index) => Ok(env.new_object(
            "java/lang/Boolean",
            "(Z)V",
            &[JValue::Bool(base_index as jboolean)],
        )?),
        None => Ok(JObject::null()),
    }
}

pub fn to_java_float_obj<'local>(
    env: &mut JNIEnv<'local>,
    value: Option<f32>,
) -> Result<JObject<'local>> {
    match value {
        Some(base_index) => Ok(env.new_object(
            "java/lang/Float",
            "(F)V",
            &[JValue::Float(base_index as jfloat)],
        )?),
        None => Ok(JObject::null()),
    }
}
