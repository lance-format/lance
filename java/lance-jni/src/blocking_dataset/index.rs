// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::{BlockingDataset, NATIVE_DATASET, clone_dataset};
use crate::arrow_compat::reject_java_narrow_decimals;
use crate::blocking_scanner::build_full_text_search_query;
use crate::error::{Error, Result};
use crate::ffi::JNIEnvExt;
use crate::index::{
    IndexDescriptionSummary, index_description_to_java, index_metadata_to_java,
    resolve_missing_index_details,
};
use crate::index_progress::JavaIndexBuildProgress;
use crate::traits::{FromJObjectWithEnv, FromJString, export_vec, import_vec_to_rust};
use crate::utils::{get_scalar_index_params, get_vector_index_params};
use crate::{block_on, traits::IntoJava};
use arrow::array::Float32Array;
use arrow::compute::cast;
use arrow::datatypes::{DataType, Schema};
use arrow::ffi_stream::ArrowArrayStreamReader;
use arrow::ffi_stream::FFI_ArrowArrayStream;
use arrow::record_batch::{RecordBatch, RecordBatchIterator};
use jni::JNIEnv;
use jni::objects::{JFloatArray, JIntArray, JObject, JObjectArray, JString, JValue};
use jni::sys::{jboolean, jbyteArray, jint, jlong};
use lance::dataset::Dataset;
use lance::dataset::retrieval::{
    MaskDomain, ResolvedVectorTarget, ScoreDomain, VectorTargetRequest, find_partitions_on_cpu,
    normalize_batch_query_for_index, search_vector_segment,
};
use lance::index::vector::utils::get_vector_type;
use lance::index::{DatasetIndexExt, IndexSegment, IndexSegmentStatistics, IntoIndexSegment};
use lance::table::format::IndexMetadata;
use lance_index::IndexCriteria as RustIndexCriteria;
use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::optimize::OptimizeOptions;
use lance_index::progress::IndexBuildProgress;
use lance_index::scalar::FullTextSearchQuery;
use lance_index::vector::{DEFAULT_QUERY_PARALLELISM, Query};
use lance_index::{FtsPrewarmOptions, IndexParams, IndexType, PrewarmOptions};
use lance_linalg::distance::DistanceType;
use lance_table::io::manifest::read_manifest_indexes;
use std::collections::HashMap;
use std::future::IntoFuture;
use std::sync::Arc;
use uuid::Uuid;

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativePlanVectorIndexPartitions<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
    column: JString,
    segment_id: JString,
    query_vectors: JObjectArray,
    nprobes: jint,
) -> JObject<'local> {
    ok_or_throw!(
        env,
        inner_plan_vector_index_partitions(
            &mut env,
            java_dataset,
            column,
            segment_id,
            query_vectors,
            nprobes,
        )
    )
}

fn inner_plan_vector_index_partitions<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
    column: JString,
    segment_id: JString,
    query_vectors: JObjectArray,
    nprobes: jint,
) -> Result<JObject<'local>> {
    let column: String = env.get_string(&column)?.into();
    let segment_id = read_index_segment_id(env, segment_id)?;
    let dataset = clone_dataset(env, &java_dataset)?.inner;
    let query_count = env.get_array_length(&query_vectors)?;
    if query_count == 0 || nprobes <= 0 {
        return Err(Error::input_error(
            "Provide at least one query and positive nprobes".to_string(),
        ));
    }
    let version = jlong::try_from(dataset.version().version)
        .map_err(|_| Error::runtime_error("Dataset version exceeds Java long range".to_string()))?;
    let (key, dimension) =
        read_partition_queries(env, &dataset, &column, &query_vectors, query_count)?;
    let assignments = block_on(async {
        let target = resolve_partition_target(&dataset, &column, segment_id).await?;
        let segment = target.segments().first().ok_or_else(|| {
            Error::input_error(format!(
                "Index segment {segment_id} is unavailable on snapshot {version}"
            ))
        })?;
        let index = segment.index();
        let nprobes = (nprobes as usize).min(index.total_partitions());
        let mut query = partition_query(column, key, 1, target.index_metric);
        query.minimum_nprobes = nprobes;
        query.maximum_nprobes = Some(nprobes);
        let query =
            normalize_batch_query_for_index(index.as_ref(), query, query_count as usize, dimension)
                .map_err(lance::Error::from)?;
        let mut assignments = Vec::with_capacity(query_count as usize);
        for query_index in 0..query_count as usize {
            let mut single = query.clone();
            single.key = query.key.slice(query_index * dimension, dimension);
            assignments.push(
                find_partitions_on_cpu(index.clone(), single)
                    .await
                    .map_err(lance::Error::from)?,
            );
        }
        Ok::<_, Error>(assignments)
    })?;

    let java_partitions = env.new_object_array(query_count, "[I", JObject::null())?;
    let java_distances = env.new_object_array(query_count, "[F", JObject::null())?;
    for (query_index, (partitions, distances)) in (0..query_count).zip(assignments) {
        if distances
            .values()
            .iter()
            .any(|distance| !distance.is_finite())
        {
            return Err(Error::input_error(format!(
                "Query {query_index} produced a non-finite centroid distance"
            )));
        }
        let ids = partitions
            .values()
            .iter()
            .map(|&id| {
                jint::try_from(id).map_err(|_| {
                    Error::runtime_error(format!("IVF partition ID {id} exceeds Java int range"))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        env.with_local_frame(2, |env| {
            let java_ids = env.new_int_array(ids.len() as jint)?;
            let java_scores = env.new_float_array(distances.values().len() as jint)?;
            env.set_int_array_region(&java_ids, 0, &ids)?;
            env.set_float_array_region(&java_scores, 0, distances.values())?;
            env.set_object_array_element(&java_partitions, query_index, java_ids)?;
            env.set_object_array_element(&java_distances, query_index, java_scores)?;
            Ok::<(), Error>(())
        })?;
    }
    let java_segment = segment_id.into_java(env)?;
    Ok(env.new_object(
        "org/lance/index/vector/IvfPartitionAssignments",
        "(JLjava/util/UUID;[[I[[F)V",
        &[
            JValue::Long(version),
            JValue::Object(&java_segment),
            JValue::Object(&java_partitions),
            JValue::Object(&java_distances),
        ],
    )?)
}

fn read_index_segment_id(env: &mut JNIEnv, segment_id: JString) -> Result<Uuid> {
    let segment_id: String = env.get_string(&segment_id)?.into();
    Uuid::parse_str(&segment_id)
        .map_err(|err| Error::input_error(format!("Invalid index segment UUID: {err}")))
}

fn read_partition_queries(
    env: &mut JNIEnv,
    dataset: &Dataset,
    column: &str,
    query_vectors: &JObjectArray,
    query_count: jint,
) -> Result<(Float32Array, usize)> {
    let (vector_type, element_type) = get_vector_type(dataset.schema(), column)?;
    let dimension = match (vector_type, element_type) {
        (DataType::FixedSizeList(_, dimension), DataType::Float32) if dimension > 0 => dimension,
        _ => {
            return Err(Error::input_error(format!(
                "Column '{column}' must be a fixed-size Float32 vector with positive dimension"
            )));
        }
    };
    let mut key = Vec::new();
    for query_index in 0..query_count {
        env.with_local_frame(1, |env| {
            let vector =
                JFloatArray::from(env.get_object_array_element(query_vectors, query_index)?);
            if vector.is_null() || env.get_array_length(&vector)? != dimension {
                return Err(Error::input_error(format!(
                    "queryVectors[{query_index}] must contain {dimension} values"
                )));
            }
            let start = key.len();
            key.resize(start + dimension as usize, 0.0);
            env.get_float_array_region(&vector, 0, &mut key[start..])?;
            if key[start..].iter().any(|value| !value.is_finite()) {
                return Err(Error::input_error(format!(
                    "queryVectors[{query_index}] must contain finite values"
                )));
            }
            Ok::<(), Error>(())
        })?;
    }
    Ok((Float32Array::from(key), dimension as usize))
}

async fn resolve_partition_target(
    dataset: &Dataset,
    column: &str,
    segment_id: Uuid,
) -> Result<ResolvedVectorTarget> {
    Ok(dataset
        .resolve_vector_target(&VectorTargetRequest {
            column: column.to_owned(),
            index_segments: Some(vec![segment_id]),
            ..Default::default()
        })
        .await?)
}

fn partition_query(column: String, key: Float32Array, k: usize, metric: DistanceType) -> Query {
    Query {
        column,
        key: Arc::new(key),
        k,
        lower_bound: None,
        upper_bound: None,
        minimum_nprobes: 1,
        maximum_nprobes: None,
        search_effort: 0.5,
        ef: None,
        refine_factor: None,
        metric_type: Some(metric),
        use_index: true,
        query_parallelism: DEFAULT_QUERY_PARALLELISM,
        dist_q_c: 0.0,
        approx_mode: Default::default(),
        segment_ef: Default::default(),
        rq_graph_scoring: Default::default(),
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeSearchVectorIndexPartitions<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
    column: JString,
    query_vectors: JObjectArray,
    version: jlong,
    segment_id: JString,
    partition_ids: JObjectArray,
    centroid_distances: JObjectArray,
    k: jint,
) -> JObject<'local> {
    ok_or_throw!(
        env,
        inner_search_vector_index_partitions(
            &mut env,
            java_dataset,
            column,
            query_vectors,
            version,
            segment_id,
            partition_ids,
            centroid_distances,
            k,
        )
    )
}

#[allow(clippy::too_many_arguments)]
fn inner_search_vector_index_partitions<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
    column: JString,
    query_vectors: JObjectArray,
    version: jlong,
    segment_id: JString,
    partition_ids: JObjectArray,
    centroid_distances: JObjectArray,
    k: jint,
) -> Result<JObject<'local>> {
    let column: String = env.get_string(&column)?.into();
    let segment_id = read_index_segment_id(env, segment_id)?;
    let dataset = clone_dataset(env, &java_dataset)?.inner;
    let actual_version = dataset.version().version;
    if u64::try_from(version).ok() != Some(actual_version) {
        return Err(Error::input_error(format!(
            "IVF assignments target snapshot {version}, but Dataset is at snapshot {actual_version}"
        )));
    }

    let query_count = env.get_array_length(&query_vectors)?;
    if query_count == 0
        || env.get_array_length(&partition_ids)? != query_count
        || env.get_array_length(&centroid_distances)? != query_count
        || k <= 0
    {
        return Err(Error::input_error(
            "Provide at least one query, one partition and distance array per query, and positive k"
                .to_string(),
        ));
    }

    let (key, _) = read_partition_queries(env, &dataset, &column, &query_vectors, query_count)?;
    let mut assignments = Vec::with_capacity(query_count as usize);
    let mut signed_ids = Vec::new();
    for query_index in 0..query_count {
        env.with_local_frame(2, |env| {
            let ids = JIntArray::from(env.get_object_array_element(&partition_ids, query_index)?);
            let distances = JFloatArray::from(
                env.get_object_array_element(&centroid_distances, query_index)?,
            );
            if ids.is_null() || distances.is_null() {
                return Err(Error::input_error(format!(
                    "Partition IDs and centroid distances for query {query_index} cannot be null"
                )));
            }
            let count = env.get_array_length(&ids)?;
            if env.get_array_length(&distances)? != count {
                return Err(Error::input_error(format!(
                    "Partition IDs and centroid distances must have equal lengths for query {query_index}"
                )));
            }
            signed_ids.resize(count as usize, 0);
            env.get_int_array_region(&ids, 0, &mut signed_ids)?;
            let ids = signed_ids
                .iter()
                .map(|&id| {
                    u32::try_from(id).map_err(|_| {
                        Error::input_error(format!(
                            "Partition ID {id} for query {query_index} must be nonnegative"
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let mut centroid_values = vec![0.0; count as usize];
            env.get_float_array_region(&distances, 0, &mut centroid_values)?;
            if centroid_values.iter().any(|value| !value.is_finite()) {
                return Err(Error::input_error(format!(
                    "Centroid distances for query {query_index} must be finite"
                )));
            }
            assignments.push((ids, centroid_values));
            Ok::<(), Error>(())
        })?;
    }

    let preselected = assignments
        .iter()
        .map(|(ids, distances)| (ids.as_slice(), distances.as_slice()))
        .collect::<Vec<_>>();
    let candidates = block_on(async {
        let target = resolve_partition_target(&dataset, &column, segment_id).await?;
        let segment = target.segments().first().ok_or_else(|| {
            Error::input_error(format!(
                "Index segment {segment_id} does not exist on snapshot {version}"
            ))
        })?;
        let prefilter = target.query_prefilter(None, MaskDomain::RowId).await?;
        let query = partition_query(column, key, k as usize, target.index_metric);
        Ok::<_, Error>(
            search_vector_segment(
                segment,
                &query,
                true,
                query_count as usize,
                Some(&preselected),
                &prefilter,
                Arc::new(NoOpMetricsCollector),
            )
            .await?,
        )
    })?;

    let ScoreDomain::IndexScaledDistance { metric, scale } = candidates.score_domain else {
        return Err(Error::runtime_error(
            "IVF segment search returned an unexpected score domain".to_string(),
        ));
    };
    let mut row_ids = vec![Vec::new(); query_count as usize];
    let mut distances = vec![Vec::new(); query_count as usize];
    let indices = candidates.query_indices.ok_or_else(|| {
        Error::runtime_error("IVF batch search returned no query indices".to_string())
    })?;
    for ((row, distance), query_index) in candidates
        .row_ids
        .into_iter()
        .zip(candidates.distances)
        .zip(indices)
    {
        row_ids[query_index as usize].push(row as i64);
        distances[query_index as usize].push(distance);
    }
    let java_rows = env.new_object_array(query_count, "[J", JObject::null())?;
    let java_distances = env.new_object_array(query_count, "[F", JObject::null())?;
    for (query_index, (ids, scores)) in (0..query_count).zip(row_ids.into_iter().zip(distances)) {
        env.with_local_frame(2, |env| {
            let java_ids = env.new_long_array(ids.len() as jint)?;
            let java_scores = env.new_float_array(scores.len() as jint)?;
            env.set_long_array_region(&java_ids, 0, &ids)?;
            env.set_float_array_region(&java_scores, 0, &scores)?;
            env.set_object_array_element(&java_rows, query_index, java_ids)?;
            env.set_object_array_element(&java_distances, query_index, java_scores)?;
            Ok::<(), Error>(())
        })?;
    }
    let metric = match metric {
        DistanceType::L2 => "L2",
        DistanceType::Cosine => "Cosine",
        DistanceType::Dot => "Dot",
        DistanceType::Hamming => "Hamming",
    };
    let java_metric = env
        .get_static_field(
            "org/lance/index/DistanceType",
            metric,
            "Lorg/lance/index/DistanceType;",
        )?
        .l()?;
    Ok(env.new_object(
        "org/lance/index/vector/VectorIndexCandidates",
        "(Lorg/lance/index/DistanceType;F[[J[[F)V",
        &[
            JValue::Object(&java_metric),
            JValue::Float(scale),
            JValue::Object(&java_rows),
            JValue::Object(&java_distances),
        ],
    )?)
}

impl BlockingDataset {
    pub fn list_indexes(&self) -> Result<Arc<Vec<IndexMetadata>>> {
        let indexes = block_on(self.inner.load_indices())?;
        Ok(indexes)
    }
}

async fn stored_index_bitmaps(dataset: &Dataset) -> Result<HashMap<Uuid, IndexMetadata>> {
    if dataset
        .load_index_by_name(FRAG_REUSE_INDEX_NAME)
        .await?
        .is_none()
    {
        return Ok(HashMap::new());
    }
    let store = dataset.storage(None).await?;
    let stored =
        read_manifest_indexes(&store, dataset.manifest_location(), dataset.manifest()).await?;
    Ok(stored
        .into_iter()
        .map(|index| (index.uuid, index))
        .collect())
}

fn use_stored_bitmap(
    index: &IndexMetadata,
    stored: &HashMap<Uuid, IndexMetadata>,
) -> IndexMetadata {
    let mut index = index.clone();
    if let Some(stored) = stored.get(&index.uuid) {
        index.fragment_bitmap = stored.fragment_bitmap.clone();
    }
    index
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeListIndexes<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
) -> JObject<'local> {
    ok_or_throw!(env, inner_list_indexes(&mut env, java_dataset))
}

fn inner_list_indexes<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
) -> Result<JObject<'local>> {
    let index_names = {
        let dataset = clone_dataset(env, &java_dataset)?;
        let indexes = dataset.list_indexes()?;
        indexes
            .iter()
            .map(|index| index.name.clone())
            .collect::<Vec<String>>()
    };

    let array_list = env.new_object("java/util/ArrayList", "()V", &[])?;

    for name in index_names {
        let java_string = env.new_string(&name)?;
        env.call_method(
            &array_list,
            "add",
            "(Ljava/lang/Object;)Z",
            &[JValue::Object(&java_string)],
        )?;
    }

    Ok(array_list)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeCreateIndex<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject<'local>,
    columns_jobj: JObject<'local>, // List<String>
    index_type_code_jobj: jint,
    name_jobj: JObject<'local>,              // Optional<String>
    params_jobj: JObject<'local>,            // IndexParams
    replace_jobj: jboolean,                  // replace
    train_jobj: jboolean,                    // train
    fragments_jobj: JObject<'local>,         // List<Integer>
    index_uuid_jobj: JObject<'local>,        // String
    arrow_stream_addr_jobj: JObject<'local>, // Optional<Long>
    base_id_jobj: JObject<'local>,           // Optional<Integer>
    column_group_id_jobj: JObject<'local>,   // Optional<Integer>
    global_ownership: jboolean,              // force root/global ownership
) -> JObject<'local> {
    ok_or_throw!(
        env,
        inner_create_index(
            &mut env,
            java_dataset,
            columns_jobj,
            index_type_code_jobj,
            name_jobj,
            params_jobj,
            replace_jobj,
            train_jobj,
            fragments_jobj,
            index_uuid_jobj,
            arrow_stream_addr_jobj,
            base_id_jobj,
            column_group_id_jobj,
            global_ownership != 0,
            None,
        )
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeCreateIndexWithProgress<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject<'local>,
    columns_jobj: JObject<'local>, // List<String>
    index_type_code_jobj: jint,
    name_jobj: JObject<'local>,              // Optional<String>
    params_jobj: JObject<'local>,            // IndexParams
    replace_jobj: jboolean,                  // replace
    train_jobj: jboolean,                    // train
    fragments_jobj: JObject<'local>,         // List<Integer>
    index_uuid_jobj: JObject<'local>,        // String
    arrow_stream_addr_jobj: JObject<'local>, // Optional<Long>
    progress_jobj: JObject<'local>,          // IndexBuildProgress
    base_id_jobj: JObject<'local>,           // Optional<Integer>
    column_group_id_jobj: JObject<'local>,   // Optional<Integer>
    global_ownership: jboolean,              // force root/global ownership
) -> JObject<'local> {
    ok_or_throw!(
        env,
        inner_create_index_with_progress(
            &mut env,
            java_dataset,
            columns_jobj,
            index_type_code_jobj,
            name_jobj,
            params_jobj,
            replace_jobj,
            train_jobj,
            fragments_jobj,
            index_uuid_jobj,
            arrow_stream_addr_jobj,
            base_id_jobj,
            column_group_id_jobj,
            global_ownership != 0,
            progress_jobj,
        )
    )
}

#[allow(clippy::too_many_arguments)]
fn inner_create_index_with_progress<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject<'local>,
    columns_jobj: JObject<'local>,
    index_type_code_jobj: jint,
    name_jobj: JObject<'local>,
    params_jobj: JObject<'local>,
    replace_jobj: jboolean,
    train_jobj: jboolean,
    fragments_jobj: JObject<'local>,
    index_uuid_jobj: JObject<'local>,
    arrow_stream_addr_jobj: JObject<'local>,
    base_id_jobj: JObject<'local>,
    column_group_id_jobj: JObject<'local>,
    global_ownership: bool,
    progress_jobj: JObject<'local>,
) -> Result<JObject<'local>> {
    let progress = Arc::new(JavaIndexBuildProgress::new(env, &progress_jobj)?);
    inner_create_index(
        env,
        java_dataset,
        columns_jobj,
        index_type_code_jobj,
        name_jobj,
        params_jobj,
        replace_jobj,
        train_jobj,
        fragments_jobj,
        index_uuid_jobj,
        arrow_stream_addr_jobj,
        base_id_jobj,
        column_group_id_jobj,
        global_ownership,
        Some(progress),
    )
}

#[allow(clippy::too_many_arguments)]
fn inner_create_index<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject<'local>,
    columns_jobj: JObject<'local>, // List<String>
    index_type_code_jobj: jint,
    name_jobj: JObject<'local>,              // Optional<String>
    params_jobj: JObject<'local>,            // IndexParams
    replace_jobj: jboolean,                  // replace
    train_jobj: jboolean,                    // train
    fragments_jobj: JObject<'local>,         // Optional<List<String>>
    index_uuid_jobj: JObject<'local>,        // Optional<String>
    arrow_stream_addr_jobj: JObject<'local>, // Optional<Long>
    base_id_jobj: JObject<'local>,           // Optional<Integer>
    column_group_id_jobj: JObject<'local>,   // Optional<Integer>
    global_ownership: bool,                  // force root/global ownership
    progress: Option<Arc<dyn IndexBuildProgress>>,
) -> Result<JObject<'local>> {
    let columns = env.get_strings(&columns_jobj)?;
    let index_type = IndexType::try_from(index_type_code_jobj)?;
    let name = env.get_string_opt(&name_jobj)?;
    let columns_slice: Vec<&str> = columns.iter().map(AsRef::as_ref).collect();
    let replace = replace_jobj != 0;
    let train = train_jobj != 0;
    let fragment_ids = env
        .get_ints_opt(&fragments_jobj)?
        .map(|vec| vec.into_iter().map(|i| i as u32).collect());
    let index_uuid = env
        .get_string_opt(&index_uuid_jobj)?
        .map(|s| {
            Uuid::parse_str(&s)
                .map_err(|e| Error::input_error(format!("Invalid UUID string for index_uuid: {e}")))
        })
        .transpose()?;
    let arrow_stream_addr_opt = env.get_long_opt(&arrow_stream_addr_jobj)?;
    let base_id = env.get_optional(&base_id_jobj, |env, value| {
        env.get_u32_bits_from_method(&value, "intValue")
    })?;
    let owner = parse_index_owner(env, &column_group_id_jobj, global_ownership)?;
    let batch_reader = if let Some(arrow_stream_addr) = arrow_stream_addr_opt {
        let stream_ptr = arrow_stream_addr as *mut FFI_ArrowArrayStream;
        let reader = unsafe { ArrowArrayStreamReader::from_raw(stream_ptr) }?;
        reject_java_narrow_decimals(&arrow::record_batch::RecordBatchReader::schema(&reader))?;
        Some(reader)
    } else {
        None
    };

    // we should skip committing index when building distributed indices.
    let mut skip_commit = fragment_ids.is_some();

    // Handle scalar vs vector indices differently and get params before borrowing dataset
    let params_result: Result<Box<dyn IndexParams>> = match index_type {
        IndexType::Scalar
        | IndexType::BTree
        | IndexType::Bitmap
        | IndexType::LabelList
        | IndexType::Inverted
        | IndexType::NGram
        | IndexType::ZoneMap
        | IndexType::BloomFilter
        | IndexType::Fm
        | IndexType::RTree
        | IndexType::MinHashLsh => {
            // For scalar indices, create a scalar IndexParams
            let (index_type_str, params_opt) = get_scalar_index_params(env, params_jobj)?;
            let scalar_params = lance_index::scalar::ScalarIndexParams {
                index_type: index_type_str,
                params: params_opt.clone(),
            };
            skip_commit = skip_commit || (index_type == IndexType::BTree && batch_reader.is_some());
            Ok(Box::new(scalar_params))
        }
        IndexType::FragmentReuse | IndexType::MemWal => {
            // System indices - not user-creatable
            Err(Error::input_error(format!(
                "Cannot create system index type: {:?}. System indices are managed internally.",
                index_type
            )))
        }
        IndexType::Vector
        | IndexType::IvfFlat
        | IndexType::IvfSq
        | IndexType::IvfPq
        | IndexType::IvfRq
        | IndexType::IvfHnswSq
        | IndexType::IvfHnswPq
        | IndexType::IvfHnswFlat
        | IndexType::IvfHnswRq => {
            // For vector indices, use the existing parameter handling
            get_vector_index_params(env, params_jobj)
        }
    };

    let params = params_result?;

    let index_metadata = if progress.is_some() || skip_commit {
        // Progress callbacks may re-enter read-only methods on this Dataset. Clone the Dataset
        // and release the native field guard before the long-running build so those callbacks
        // do not deadlock on the field mutex. Uncommitted builds never publish a new version, so
        // they also build on a clone instead of serializing every build on this handle.
        let mut working_dataset = {
            let dataset_guard = unsafe {
                env.get_rust_field::<_, _, BlockingDataset>(&java_dataset, NATIVE_DATASET)
            }?;
            dataset_guard.inner.clone()
        };
        let initial_version = working_dataset.version().version;
        let index_metadata = execute_create_index(
            &mut working_dataset,
            &columns_slice,
            index_type,
            params.as_ref(),
            replace,
            train,
            name,
            fragment_ids,
            index_uuid,
            batch_reader,
            progress,
            skip_commit,
            base_id,
            owner,
        )
        .inspect_err(|_| {
            // A committed build may fail while materializing its return metadata. The clone
            // has already observed the durable commit, so publish it before propagating.
            if should_publish_working_dataset_on_error(
                skip_commit,
                initial_version,
                working_dataset.version().version,
            ) {
                match unsafe {
                    env.get_rust_field::<_, _, BlockingDataset>(&java_dataset, NATIVE_DATASET)
                } {
                    Ok(mut dataset_guard) => {
                        dataset_guard.inner = working_dataset.clone();
                    }
                    Err(publish_error) => {
                        log::warn!(
                            "Failed to publish committed dataset version {} after create-index failure: {}",
                            working_dataset.version().version,
                            publish_error
                        );
                    }
                }
            }
        })?;

        if !skip_commit {
            let mut dataset_guard = unsafe {
                env.get_rust_field::<_, _, BlockingDataset>(&java_dataset, NATIVE_DATASET)
            }?;
            dataset_guard.inner = working_dataset;
        }
        index_metadata
    } else {
        // Preserve the existing committed no-progress path, including its native-field locking
        // behavior.
        let mut dataset_guard =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
        execute_create_index(
            &mut dataset_guard.inner,
            &columns_slice,
            index_type,
            params.as_ref(),
            replace,
            train,
            name,
            fragment_ids,
            index_uuid,
            batch_reader,
            None,
            skip_commit,
            base_id,
            owner,
        )?
    };

    (&index_metadata).into_java(env)
}

fn should_publish_working_dataset_on_error(
    skip_commit: bool,
    initial_version: u64,
    current_version: u64,
) -> bool {
    !skip_commit && current_version != initial_version
}

/// How Java's index options choose ownership for a build.
#[derive(Clone, Copy, Debug)]
enum OwnerRequestArg {
    /// Automatic ownership: root/global for a root build; the single covering
    /// group for a base-pinned build.
    Auto,
    /// Force root/global ownership (`IndexOptions.withGlobalOwnership()`).
    Global,
    /// Require one column group to own the index (`withColumnGroupId`).
    Group(u32),
}

fn parse_index_owner(
    env: &mut JNIEnv,
    column_group_id_jobj: &JObject,
    global_ownership: bool,
) -> Result<OwnerRequestArg> {
    let group_id = env.get_optional(column_group_id_jobj, |env, value| {
        env.get_u32_bits_from_method(&value, "intValue")
    })?;
    match (group_id, global_ownership) {
        (Some(group_id), false) => Ok(OwnerRequestArg::Group(group_id)),
        (None, true) => Ok(OwnerRequestArg::Global),
        (None, false) => Ok(OwnerRequestArg::Auto),
        (Some(_), true) => Err(Error::input_error(
            "column_group_id and global ownership are mutually exclusive".to_string(),
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_create_index(
    dataset: &mut Dataset,
    columns: &[&str],
    index_type: IndexType,
    params: &dyn IndexParams,
    replace: bool,
    train: bool,
    name: Option<String>,
    fragment_ids: Option<Vec<u32>>,
    index_uuid: Option<Uuid>,
    batch_reader: Option<ArrowArrayStreamReader>,
    progress: Option<Arc<dyn IndexBuildProgress>>,
    skip_commit: bool,
    base_id: Option<u32>,
    owner: OwnerRequestArg,
) -> Result<IndexMetadata> {
    // `createGroupIndex` semantics: a group-owned build without an explicit
    // base is placed on the owning group's data base (the dataset root for a
    // root group). An explicit base is used as given, covering both
    // co-located placement and an explicit fast base.
    let target_base = match (owner, base_id) {
        (OwnerRequestArg::Group(group_id), None) => dataset
            .list_column_groups()?
            .into_iter()
            .find(|group| group.group_id == group_id)
            .and_then(|group| group.base_id),
        _ => base_id,
    };
    let mut index_builder = dataset
        .create_index_builder(columns, index_type, params)
        .replace(replace)
        .train(train)
        .base_id(target_base);
    match owner {
        OwnerRequestArg::Auto => {}
        OwnerRequestArg::Global => index_builder = index_builder.column_group_id(None),
        OwnerRequestArg::Group(group_id) => {
            index_builder = index_builder.column_group_id(Some(group_id));
        }
    }

    if let Some(name) = name {
        index_builder = index_builder.name(name);
    }

    if let Some(fragment_ids) = fragment_ids {
        index_builder = index_builder.fragments(fragment_ids);
    }

    if let Some(index_uuid) = index_uuid {
        index_builder = index_builder.index_uuid(index_uuid);
    }

    if let Some(reader) = batch_reader {
        index_builder = index_builder.preprocessed_data(Box::new(reader));
    }

    if let Some(progress) = progress {
        index_builder = index_builder.progress(progress);
    }

    if skip_commit {
        Ok(block_on(index_builder.execute_uncommitted())?)
    } else {
        Ok(block_on(index_builder.into_future())?)
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeDropIndex(
    mut env: JNIEnv,
    java_dataset: JObject,
    name: JString,
) {
    ok_or_throw_without_return!(env, inner_drop_index(&mut env, java_dataset, name))
}

fn inner_drop_index(env: &mut JNIEnv, java_dataset: JObject, name: JString) -> Result<()> {
    let name = name.extract(env)?;
    let mut dataset_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
    block_on(dataset_guard.inner.drop_index(&name))?;
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativePrewarmIndex(
    mut env: JNIEnv,
    java_dataset: JObject,
    name: JString,
    with_position: jboolean,
    index_segments: JObject, // List<UUID>, null for every segment
) {
    ok_or_throw_without_return!(
        env,
        inner_prewarm_index(
            &mut env,
            java_dataset,
            name,
            with_position != 0,
            index_segments
        )
    )
}

fn inner_prewarm_index(
    env: &mut JNIEnv,
    java_dataset: JObject,
    name: JString,
    with_position: bool,
    index_segments: JObject,
) -> Result<()> {
    let name: String = name.extract(env)?;
    let segment_ids = if index_segments.is_null() {
        None
    } else {
        Some(import_vec_to_rust(env, &index_segments, |env, segment| {
            env.with_local_frame(8, |env| {
                let segment = env.get_string_from_method(&segment, "toString")?;
                Uuid::parse_str(&segment)
                    .map_err(|err| Error::input_error(format!("Invalid index segment UUID: {err}")))
            })
        })?)
    };
    let options =
        with_position.then(|| PrewarmOptions::Fts(FtsPrewarmOptions::new().with_position(true)));
    // Prewarming can take a while, so do not hold the handle lock during it.
    let dataset = clone_dataset(env, &java_dataset)?.inner;
    block_on(async {
        match (segment_ids.as_deref(), options.as_ref()) {
            (Some(ids), Some(options)) => {
                dataset
                    .prewarm_index_segments_with_options(&name, ids, options)
                    .await
            }
            (None, Some(options)) => dataset.prewarm_index_with_options(&name, options).await,
            (Some(ids), None) => dataset.prewarm_index_segments(&name, ids).await,
            (None, None) => dataset.prewarm_index(&name).await,
        }
    })?;
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeMoveIndexToBase(
    mut env: JNIEnv,
    java_dataset: JObject,
    name: JString,
    target_base: jint,
) {
    ok_or_throw_without_return!(
        env,
        inner_move_index_to_base(&mut env, java_dataset, name, target_base)
    )
}

fn inner_move_index_to_base(
    env: &mut JNIEnv,
    java_dataset: JObject,
    name: JString,
    target_base: jint,
) -> Result<()> {
    let name = name.extract(env)?;
    let mut dataset_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
    block_on(
        dataset_guard
            .inner
            .move_index_to_base(&name, target_base as u32),
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeMoveIndexToRoot(
    mut env: JNIEnv,
    java_dataset: JObject,
    name: JString,
) {
    ok_or_throw_without_return!(env, inner_move_index_to_root(&mut env, java_dataset, name))
}

fn inner_move_index_to_root(env: &mut JNIEnv, java_dataset: JObject, name: JString) -> Result<()> {
    let name = name.extract(env)?;
    let mut dataset_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
    block_on(dataset_guard.inner.move_index_to_root(&name))?;
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeIndexArtifactsJson<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
    version_obj: JObject, // Optional<Long>
) -> JObject<'local> {
    ok_or_throw!(
        env,
        inner_index_artifacts_json(&mut env, java_dataset, version_obj)
    )
}

fn inner_index_artifacts_json<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
    version_obj: JObject,
) -> Result<JObject<'local>> {
    let version = env.get_optional(&version_obj, |env, value| {
        let raw = env.call_method(&value, "longValue", "()J", &[])?.j()?;
        u64::try_from(raw).map_err(|_| {
            Error::input_error(format!(
                "index artifacts version {raw} must be a non-negative long"
            ))
        })
    })?;
    let dataset = clone_dataset(env, &java_dataset)?;
    let artifacts = block_on(dataset.inner.index_artifacts(version))?;
    let json = serde_json::to_string(&artifacts).map_err(|err| {
        Error::runtime_error(format!("failed to serialize index artifacts: {err}"))
    })?;
    Ok(env.new_string(json)?.into())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeIndexArtifactDiffJson<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
    from_version: jlong,
    to_version: jlong,
) -> JObject<'local> {
    ok_or_throw!(
        env,
        inner_index_artifact_diff_json(&mut env, java_dataset, from_version, to_version)
    )
}

fn inner_index_artifact_diff_json<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
    from_version: jlong,
    to_version: jlong,
) -> Result<JObject<'local>> {
    let from = u64::try_from(from_version).map_err(|_| {
        Error::input_error(format!(
            "index artifact diff fromVersion {from_version} must be a non-negative long"
        ))
    })?;
    let to = u64::try_from(to_version).map_err(|_| {
        Error::input_error(format!(
            "index artifact diff toVersion {to_version} must be a non-negative long"
        ))
    })?;
    let dataset = clone_dataset(env, &java_dataset)?;
    let diff = block_on(dataset.inner.index_artifact_diff(from, to))?;
    let json = serde_json::to_string(&diff).map_err(|err| {
        Error::runtime_error(format!("failed to serialize index artifact diff: {err}"))
    })?;
    Ok(env.new_string(json)?.into())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeMergeExistingIndexSegments<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
    java_segments: JObject,
) -> JObject<'local> {
    ok_or_throw!(
        env,
        inner_merge_existing_index_segments(&mut env, java_dataset, java_segments)
    )
}

fn inner_merge_existing_index_segments<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
    java_segments: JObject,
) -> Result<JObject<'local>> {
    let segments = import_vec_to_rust(env, &java_segments, |env, obj| obj.extract_object(env))?;
    let merged_segment = {
        let dataset_guard =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
        block_on(dataset_guard.inner.merge_existing_index_segments(segments))?
    };
    (&merged_segment).into_java(env)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeCommitExistingIndexSegments<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
    index_name: JString,
    column: JString,
    java_segments: JObject,
) -> JObject<'local> {
    ok_or_throw!(
        env,
        inner_commit_existing_index_segments(
            &mut env,
            java_dataset,
            index_name,
            column,
            java_segments
        )
    )
}

fn inner_commit_existing_index_segments<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
    index_name: JString,
    column: JString,
    java_segments: JObject,
) -> Result<JObject<'local>> {
    let index_name = index_name.extract(env)?;
    let column = column.extract(env)?;
    let segment_metadata =
        import_vec_to_rust(env, &java_segments, |env, obj| obj.extract_object(env))?;
    let segments = segment_metadata
        .iter()
        .map(index_metadata_to_segment)
        .collect::<Result<Vec<_>>>()?;

    let committed = {
        let mut dataset_guard =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(&java_dataset, NATIVE_DATASET) }?;
        block_on(dataset_guard.inner.commit_existing_index_segments(
            &index_name,
            &column,
            segments,
        ))?;
        block_on(dataset_guard.inner.load_indices_by_name(&index_name))?
    };

    // Resolve fallback details outside the write guard so the inference probes
    // never run while the mutable dataset guard is held.
    let dataset = clone_dataset(env, &java_dataset)?;
    let fallback_details = resolve_missing_index_details(&dataset.inner, &committed);
    let stored = block_on(stored_index_bitmaps(&dataset.inner))?;

    let array_list = env.new_object("java/util/ArrayList", "()V", &[])?;
    for index_meta in committed.iter() {
        let java_index = index_metadata_to_java(
            env,
            &use_stored_bitmap(index_meta, &stored),
            fallback_details.get(&index_meta.uuid).map(Arc::as_ref),
        )?;
        env.call_method(
            &array_list,
            "add",
            "(Ljava/lang/Object;)Z",
            &[JValue::Object(&java_index)],
        )?;
    }

    Ok(array_list)
}

fn index_metadata_to_segment(metadata: &IndexMetadata) -> Result<IndexSegment> {
    Ok(metadata.clone().into_index_segment()?)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeOptimizeIndices(
    mut env: JNIEnv,
    java_dataset: JObject,
    options_obj: JObject, // OptimizeOptions
) {
    ok_or_throw_without_return!(
        env,
        inner_optimize_indices(&mut env, java_dataset, options_obj)
    );
}

/// `OptimizeOptions` from its Java counterpart; the defaults for `null`.
pub(crate) fn optimize_options_from_java(
    env: &mut JNIEnv,
    java_options: &JObject, // OptimizeOptions
) -> Result<OptimizeOptions> {
    let mut options = OptimizeOptions::default();

    if !java_options.is_null() {
        options.num_indices_to_merge =
            env.get_optional_usize_from_method(java_options, "getNumIndicesToMerge")?;
        options.segment_size_ratio =
            env.get_optional_from_method(java_options, "getSegmentSizeRatio", |env, value| {
                env.get_f32_from_method(&value, "floatValue")
            })?;
        options.enable_partition_rebalancing = env
            .call_method(java_options, "isEnablePartitionRebalancing", "()Z", &[])?
            .z()?;

        // getIndexNames(): Optional<List<String>>
        let index_names_obj = env
            .call_method(java_options, "getIndexNames", "()Ljava/util/Optional;", &[])?
            .l()?;
        let index_names = env.get_strings_opt(&index_names_obj)?;
        options.index_names = index_names;

        // isRetrain(): boolean
        let retrain = env
            .call_method(java_options, "isRetrain", "()Z", &[])?
            .z()?;
        options.retrain = retrain;

        options.max_rows_per_task =
            env.get_optional_u64_from_method(java_options, "getMaxRowsPerTask")?;
        options.max_rows_per_segment =
            env.get_optional_u64_from_method(java_options, "getMaxRowsPerSegment")?;
        options.max_rows_to_consolidate =
            env.get_optional_u64_from_method(java_options, "getMaxRowsToConsolidate")?;
        options.max_rows_to_upgrade =
            env.get_optional_u64_from_method(java_options, "getMaxRowsToUpgrade")?;
    }

    Ok(options)
}

fn inner_optimize_indices(
    env: &mut JNIEnv,
    java_dataset: JObject,
    java_options: JObject, // OptimizeOptions
) -> Result<()> {
    let options = optimize_options_from_java(env, &java_options)?;
    let mut dataset_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
    block_on(dataset_guard.inner.optimize_indices(&options))?;
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeStartTrackingIndexMinorVersions(
    mut env: JNIEnv,
    java_dataset: JObject,
) {
    ok_or_throw_without_return!(
        env,
        inner_start_tracking_index_minor_versions(&mut env, java_dataset)
    );
}

fn inner_start_tracking_index_minor_versions(
    env: &mut JNIEnv,
    java_dataset: JObject,
) -> Result<()> {
    let mut dataset_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
    block_on(dataset_guard.inner.start_tracking_index_minor_versions())?;
    Ok(())
}

//////////////////////////////

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetIndexes<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
) -> JObject<'local> {
    ok_or_throw!(env, inner_get_indexes(&mut env, java_dataset))
}

fn inner_get_indexes<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
) -> Result<JObject<'local>> {
    let dataset = clone_dataset(env, &java_dataset)?;
    let indexes = dataset.list_indexes()?;
    let fallback_details = resolve_missing_index_details(&dataset.inner, &indexes);
    let stored = block_on(stored_index_bitmaps(&dataset.inner))?;

    let array_list = env.new_object("java/util/ArrayList", "()V", &[])?;

    for index_meta in indexes.iter() {
        let java_index = index_metadata_to_java(
            env,
            &use_stored_bitmap(index_meta, &stored),
            fallback_details.get(&index_meta.uuid).map(Arc::as_ref),
        )?;
        env.call_method(
            &array_list,
            "add",
            "(Ljava/lang/Object;)Z",
            &[JValue::Object(&java_index)],
        )?;
    }

    Ok(array_list)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetIndexStatistics<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
    jindex_name: JString,
) -> JString<'local> {
    ok_or_throw_with_return!(
        env,
        inner_get_index_statistics(&mut env, java_dataset, jindex_name),
        JString::from(JObject::null())
    )
}

fn inner_get_index_statistics<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
    jindex_name: JString,
) -> Result<JString<'local>> {
    let index_name: String = jindex_name.extract(env)?;
    let stats_json = {
        let dataset = clone_dataset(env, &java_dataset)?;
        block_on(dataset.inner.index_statistics(&index_name))?
    };
    let jstats = env.new_string(stats_json)?;
    Ok(jstats)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetIndexSegmentStatistics<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
    jindex_name: JString,
    jindex_uuids: JObject,
) -> JObject<'local> {
    ok_or_throw!(
        env,
        inner_get_index_segment_statistics(&mut env, java_dataset, jindex_name, jindex_uuids)
    )
}

fn inner_get_index_segment_statistics<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
    jindex_name: JString,
    jindex_uuids: JObject,
) -> Result<JObject<'local>> {
    let index_name: String = jindex_name.extract(env)?;
    let index_uuids = import_vec_to_rust(env, &jindex_uuids, |env, index_uuid| {
        env.with_local_frame(8, |env| {
            let index_uuid = env.get_string_from_method(&index_uuid, "toString")?;
            Uuid::parse_str(&index_uuid).map_err(|error| Error::input_error(error.to_string()))
        })
    })?;
    let statistics = {
        let dataset_guard =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
        block_on(
            dataset_guard
                .inner
                .index_segment_statistics(&index_name, &index_uuids),
        )?
    };
    let results = env.new_object("java/util/ArrayList", "()V", &[])?;
    for statistics in statistics {
        env.with_local_frame(8, |env| {
            let index_uuid = env.new_string(statistics.index_uuid.to_string())?;
            let index_type_uri = env.new_string(statistics.index_type_uri)?;
            let statistics_json = env.new_string(serde_json::to_string(&statistics.statistics)?)?;
            let result = env.new_object(
                "org/lance/index/IndexSegmentStatistics",
                "(JLjava/lang/String;Ljava/lang/String;Ljava/lang/String;)V",
                &[
                    JValue::Long(statistics.read_version as i64),
                    JValue::Object(&index_uuid),
                    JValue::Object(&index_type_uri),
                    JValue::Object(&statistics_json),
                ],
            )?;
            env.call_method(
                &results,
                "add",
                "(Ljava/lang/Object;)Z",
                &[JValue::Object(&result)],
            )?;
            Ok::<(), Error>(())
        })?;
    }
    Ok(results)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetIndexStatisticsFromSegments<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
    jindex_name: JString,
    jsegment_statistics: JObject,
) -> JString<'local> {
    ok_or_throw_with_return!(
        env,
        inner_get_index_statistics_from_segments(
            &mut env,
            java_dataset,
            jindex_name,
            jsegment_statistics,
        ),
        JString::from(JObject::null())
    )
}

fn inner_get_index_statistics_from_segments<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
    jindex_name: JString,
    jsegment_statistics: JObject,
) -> Result<JString<'local>> {
    let index_name: String = jindex_name.extract(env)?;
    let segment_statistics = import_vec_to_rust(env, &jsegment_statistics, |env, statistics| {
        env.with_local_frame(8, |env| {
            let read_version = env
                .call_method(&statistics, "getReadVersion", "()J", &[])?
                .j()? as u64;
            let index_uuid = env
                .call_method(&statistics, "getIndexUuid", "()Ljava/util/UUID;", &[])?
                .l()?;
            let index_uuid = env.get_string_from_method(&index_uuid, "toString")?;
            let index_type_uri = env.get_string_from_method(&statistics, "getIndexTypeUri")?;
            let statistics_json = env.get_string_from_method(&statistics, "getStatisticsJson")?;
            Ok(IndexSegmentStatistics {
                read_version,
                index_uuid: Uuid::parse_str(&index_uuid)
                    .map_err(|error| Error::input_error(error.to_string()))?,
                index_type_uri,
                statistics: serde_json::from_str(&statistics_json)
                    .map_err(|error| Error::input_error(error.to_string()))?,
            })
        })
    })?;
    let statistics_json = {
        let dataset_guard =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
        block_on(
            dataset_guard
                .inner
                .index_statistics_from_segments(&index_name, segment_statistics),
        )?
    };
    Ok(env.new_string(statistics_json)?)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetFtsGlobalStatistics(
    mut env: JNIEnv,
    java_dataset: JObject,
    query_obj: JObject,
    index_name_obj: JObject,
) -> jbyteArray {
    ok_or_throw_with_return!(
        env,
        inner_get_fts_global_statistics(&mut env, java_dataset, query_obj, index_name_obj),
        std::ptr::null_mut()
    )
}

fn inner_get_fts_global_statistics(
    env: &mut JNIEnv,
    java_dataset: JObject,
    query_obj: JObject,
    index_name_obj: JObject,
) -> Result<jbyteArray> {
    let query = build_full_text_search_query(env, query_obj)?;
    let mut scanner = {
        let dataset = clone_dataset(env, &java_dataset)?;
        dataset.inner.scan()
    };
    scanner.full_text_search(FullTextSearchQuery::new_query(query))?;
    if let Some(index_name) = env.get_string_opt(&index_name_obj)? {
        scanner.with_fts_index_name(index_name)?;
    }
    let statistics = block_on(scanner.fts_global_statistics())?;
    Ok(**env.byte_array_from_slice(&statistics)?)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeDescribeIndices<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
    criteria_obj: JObject,
) -> JObject<'local> {
    ok_or_throw!(
        env,
        inner_describe_indices(&mut env, java_dataset, criteria_obj, true)
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeDescribeIndexSummaries<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
    criteria_obj: JObject,
) -> JObject<'local> {
    ok_or_throw!(
        env,
        inner_describe_indices(&mut env, java_dataset, criteria_obj, false)
    )
}

fn inner_describe_indices<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
    java_index_criteria: JObject,
    include_metadata: bool,
) -> Result<JObject<'local>> {
    let mut for_column = None;
    let mut has_name = None;
    let index_criteria = env.get_optional(&java_index_criteria, |env, obj| {
        for_column = env.get_optional_string_from_method(&obj, "getForColumn")?;
        has_name = env.get_optional_string_from_method(&obj, "getHasName")?;
        let must_support_fts = env.get_boolean_from_method(&obj, "mustSupportFts")?;
        let must_support_exact_equality =
            env.get_boolean_from_method(&obj, "mustSupportExactEquality")?;
        Ok(RustIndexCriteria {
            for_column: for_column.as_deref(),
            has_name: has_name.as_deref(),
            must_support_fts,
            fts_document_granularity: None,
            must_support_exact_equality,
            must_support_minhash: false,
        })
    })?;

    let dataset = clone_dataset(env, &java_dataset)?;
    let descriptions = block_on(dataset.inner.describe_indices(index_criteria))?;
    let fallback_details = if include_metadata {
        let all_segments: Vec<IndexMetadata> = descriptions
            .iter()
            .flat_map(|desc| desc.metadata().iter().cloned())
            .collect();
        resolve_missing_index_details(&dataset.inner, &all_segments)
    } else {
        HashMap::new()
    };

    if include_metadata {
        let stored = block_on(stored_index_bitmaps(&dataset.inner))?;
        let array_list = env.new_object("java/util/ArrayList", "()V", &[])?;
        for desc in &descriptions {
            let java_desc = index_description_to_java(desc, env, true, &fallback_details, &stored)?;
            env.call_method(
                &array_list,
                "add",
                "(Ljava/lang/Object;)Z",
                &[JValue::Object(&java_desc)],
            )?;
        }
        Ok(array_list)
    } else {
        let summaries = descriptions
            .iter()
            .map(IndexDescriptionSummary)
            .collect::<Vec<_>>();
        export_vec(env, &summaries)
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeCountIndexedRows(
    mut env: JNIEnv,
    java_dataset: JObject,
    jindex_name: JString,
    jfilter: JString,
    jfragment_ids: JObject, // Optional<List<Integer>>
) -> jlong {
    ok_or_throw_with_return!(
        env,
        inner_count_indexed_rows(&mut env, java_dataset, jindex_name, jfilter, jfragment_ids),
        -1
    )
}

fn inner_count_indexed_rows(
    env: &mut JNIEnv,
    java_dataset: JObject,
    jindex_name: JString,
    jfilter: JString,
    jfragment_ids: JObject, // Optional<List<Integer>>
) -> Result<i64> {
    let index_name: String = jindex_name.extract(env)?;
    let filter: String = jfilter.extract(env)?;
    let fragment_ids = extract_count_fragment_ids(env, &jfragment_ids)?;

    count_indexed_rows(env, java_dataset, index_name, filter, None, fragment_ids)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeCountIndexedRowsWithSegments(
    mut env: JNIEnv,
    java_dataset: JObject,
    jindex_name: JString,
    jfilter: JString,
    jsegment_uuids: JObject, // List<UUID>
    jfragment_ids: JObject,  // Optional<List<Integer>>
) -> jlong {
    ok_or_throw_with_return!(
        env,
        inner_count_indexed_rows_with_segments(
            &mut env,
            java_dataset,
            jindex_name,
            jfilter,
            jsegment_uuids,
            jfragment_ids,
        ),
        -1
    )
}

fn inner_count_indexed_rows_with_segments(
    env: &mut JNIEnv,
    java_dataset: JObject,
    jindex_name: JString,
    jfilter: JString,
    jsegment_uuids: JObject,
    jfragment_ids: JObject,
) -> Result<i64> {
    let index_name: String = jindex_name.extract(env)?;
    let filter: String = jfilter.extract(env)?;
    let segment_uuids =
        import_vec_to_rust(env, &jsegment_uuids, |env, obj| obj.extract_object(env))?;
    let fragment_ids = extract_count_fragment_ids(env, &jfragment_ids)?;

    count_indexed_rows(
        env,
        java_dataset,
        index_name,
        filter,
        Some(segment_uuids),
        fragment_ids,
    )
}

fn extract_count_fragment_ids(
    env: &mut JNIEnv,
    jfragment_ids: &JObject,
) -> Result<Option<Vec<u32>>> {
    env.get_ints_opt(jfragment_ids)?
        .map(|fragment_ids| {
            fragment_ids
                .into_iter()
                .map(|fragment_id| {
                    u32::try_from(fragment_id).map_err(|_| {
                        Error::input_error(format!(
                            "fragment ID must be non-negative, got {fragment_id}"
                        ))
                    })
                })
                .collect()
        })
        .transpose()
}

fn count_indexed_rows(
    env: &mut JNIEnv,
    java_dataset: JObject,
    index_name: String,
    filter: String,
    segment_uuids: Option<Vec<Uuid>>,
    fragment_ids: Option<Vec<u32>>,
) -> Result<i64> {
    let count = {
        let dataset = clone_dataset(env, &java_dataset)?;
        block_on(dataset.inner.count_indexed_rows(
            &index_name,
            &filter,
            segment_uuids.as_deref(),
            fragment_ids.as_deref(),
        ))?
    };

    i64::try_from(count)
        .map_err(|_| Error::input_error(format!("indexed row count {count} exceeds Java long")))
}

/////////////////////////////////

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetZonemapStats(
    mut env: JNIEnv,
    java_dataset: JObject,
    jcolumn_name: JString,
    stream_addr: jlong,
) {
    ok_or_throw_without_return!(
        env,
        inner_get_zonemap_stats(&mut env, java_dataset, jcolumn_name, stream_addr)
    )
}

fn inner_get_zonemap_stats(
    env: &mut JNIEnv,
    java_dataset: JObject,
    jcolumn_name: JString,
    stream_addr: jlong,
) -> Result<()> {
    use lance::dataset::index::LanceIndexStoreExt;
    use lance::index::DatasetIndexExt;
    use lance_index::scalar::lance_format::LanceIndexStore;
    use lance_index::scalar::zonemap::{ZoneMapIndex, ZoneMapIndexVersion};

    let column_name: String = jcolumn_name.extract(env)?;

    // 1. Get the dataset and find every committed zonemap segment for this column
    let zonemap_batches = {
        let dataset = {
            let dataset_guard = unsafe {
                env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET)
            }?;
            dataset_guard.inner.clone()
        };
        // Guard is dropped here — dataset is owned

        // Find the field for the requested column (validates it exists)
        let field = dataset.schema().field(&column_name).ok_or_else(|| {
            Error::input_error(format!(
                "Column '{}' not found in dataset schema",
                column_name
            ))
        })?;

        // A bound that cannot be converted would surface as null, and null
        // already means "every value in the zone is null". Decide once per
        // column and report no stats at all rather than ambiguous ones.
        if java_zone_type(&field.data_type()).is_none() {
            return export_zone_stats(Vec::new(), stream_addr);
        }

        // Do all async work in a single block_on call to avoid nested runtime issues
        block_on(async {
            // Find the zonemap index for this column using describe_indices
            let descriptions = dataset
                .describe_indices(Some(lance_index::IndexCriteria {
                    for_column: Some(&column_name),
                    has_name: None,
                    must_support_fts: false,
                    fts_document_granularity: None,
                    must_support_exact_equality: false,
                    must_support_minhash: false,
                }))
                .await
                .map_err(Error::from)?;

            let zonemap_desc = descriptions
                .iter()
                .find(|desc| desc.index_type().to_lowercase().contains("zonemap"));

            match zonemap_desc {
                Some(desc) => {
                    let mut indices = dataset
                        .load_indices_by_name(desc.name())
                        .await
                        .map_err(Error::from)?;
                    indices.sort_by_key(|idx| {
                        idx.fragment_bitmap
                            .as_ref()
                            .and_then(|bitmap| bitmap.iter().next())
                            .unwrap_or_default()
                    });

                    let mut batches = Vec::with_capacity(indices.len());
                    for index in &indices {
                        // Decode through the index's own reader (version check,
                        // invariants, typed bounds) but read only the zones:
                        // no null bitmap, no cache entry.
                        let version = ZoneMapIndexVersion::from_metadata(
                            u32::try_from(index.index_version).unwrap_or(u32::MAX),
                        )
                        .map_err(Error::from)?;
                        let store = LanceIndexStore::from_dataset_for_existing(&dataset, index)
                            .await
                            .map_err(Error::from)?;
                        batches.push(
                            ZoneMapIndex::load_zone_statistics(
                                &store,
                                version,
                                &index.local_fragment_aliases,
                            )
                            .await
                            .map_err(Error::from)?,
                        );
                    }
                    // A UInt64 bound fits a Java long only up to i64::MAX. One
                    // zone above that and the column reports no stats rather
                    // than a wrapped value.
                    if field.data_type() == arrow_schema::DataType::UInt64
                        && batches.iter().any(uint64_max_exceeds_java_long)
                    {
                        return Ok(Vec::new());
                    }
                    Ok::<_, Error>(batches)
                }
                None => Ok(Vec::new()),
            }
        })?
    };

    let batches = zonemap_batches
        .iter()
        .map(zones_for_java)
        .collect::<Result<Vec<_>>>()?;
    export_zone_stats(batches, stream_addr)
}

/// The Arrow type a zone statistics column crosses to Java in, which reads
/// integers, dates and timestamps as `Long` and floats as `Double`. None for a
/// bound without a faithful Java `Comparable`: decimal, binary or nested.
/// UInt64 fits only while its values fit a Java long; see
/// `uint64_max_exceeds_java_long`.
fn java_zone_type(data_type: &DataType) -> Option<DataType> {
    match data_type {
        DataType::Boolean | DataType::Utf8 | DataType::LargeUtf8 => Some(data_type.clone()),
        DataType::Float16 | DataType::Float32 | DataType::Float64 => Some(DataType::Float64),
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Date32
        | DataType::Date64
        | DataType::Timestamp(_, _) => Some(DataType::Int64),
        _ => None,
    }
}

/// The columns of a segment's zones that `ZoneStats` holds, in their Java types.
fn zones_for_java(zones: &RecordBatch) -> Result<RecordBatch> {
    let columns = [
        "fragment_id",
        "zone_start",
        "zone_length",
        "min",
        "max",
        "null_count",
        "nan_count",
    ]
    .into_iter()
    .map(|name| {
        let column = zones.column_by_name(name).ok_or_else(|| {
            Error::input_error(format!("ZoneMap index file missing '{name}' column"))
        })?;
        let java_type = java_zone_type(column.data_type()).ok_or_else(|| {
            Error::runtime_error(format!(
                "ZoneMap '{name}' column has unsupported type {}",
                column.data_type()
            ))
        })?;
        Ok((name, cast(column, &java_type)?, true))
    })
    .collect::<Result<Vec<_>>>()?;
    Ok(RecordBatch::try_from_iter_with_nullable(columns)?)
}

/// Exports the batches to the stream Java allocated. Java reads all of them by
/// the first one's schema, so a segment with other bound types is an error.
fn export_zone_stats(batches: Vec<RecordBatch>, stream_addr: jlong) -> Result<()> {
    let schema = batches
        .first()
        .map_or_else(|| Arc::new(Schema::empty()), |batch| batch.schema());
    if let Some(other) = batches.iter().find(|batch| batch.schema() != schema) {
        return Err(Error::runtime_error(format!(
            "ZoneMap segments on one column have different schemas: {schema} and {}",
            other.schema()
        )));
    }
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    let stream = FFI_ArrowArrayStream::new(Box::new(reader));
    unsafe { std::ptr::write_unaligned(stream_addr as *mut FFI_ArrowArrayStream, stream) }
    Ok(())
}

/// Whether any zone's UInt64 `max` is above `i64::MAX`. Since `min <= max`,
/// a column whose every `max` fits a Java long has every bound fit.
fn uint64_max_exceeds_java_long(zones: &RecordBatch) -> bool {
    use arrow_array::Array;
    zones
        .column_by_name("max")
        .and_then(|col| col.as_any().downcast_ref::<arrow_array::UInt64Array>())
        .is_some_and(|max| max.iter().flatten().any(|v| v > i64::MAX as u64))
}

#[cfg(test)]
mod tests {
    use super::should_publish_working_dataset_on_error;

    #[test]
    fn post_commit_failure_publishes_advanced_dataset() {
        assert!(should_publish_working_dataset_on_error(false, 1, 2));
    }

    #[test]
    fn pre_commit_failure_keeps_original_dataset() {
        assert!(!should_publish_working_dataset_on_error(false, 1, 1));
    }

    #[test]
    fn uncommitted_failure_keeps_original_dataset() {
        assert!(!should_publish_working_dataset_on_error(true, 1, 2));
    }
}
