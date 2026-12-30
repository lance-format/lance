// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::{BlockingDataset, NATIVE_DATASET, clone_dataset};
use crate::arrow_compat::widen_batch_for_java;
use crate::block_on;
use crate::error::{Error, Result};
use crate::ffi::JNIEnvExt;
use crate::session::handle_from_session;
use crate::traits::{IntoJava, export_vec};
use arrow::array::Float32Array;
use arrow::datatypes::{DataType, Schema};
use arrow::ffi::FFI_ArrowSchema;
use arrow::ipc::writer::StreamWriter;
use jni::JNIEnv;
use jni::objects::{JFloatArray, JLongArray, JObject, JObjectArray, JString, JValue};
use jni::sys::{jboolean, jbyteArray, jint, jintArray, jlong};
use lance::dataset::retrieval::{
    MaskDomain, ScoreDomain, VectorCandidates, refine_vector_candidates,
};
use lance::dataset::rowids::row_ids_to_row_addrs;
use lance::dataset::scanner::ExprFilter;
use lance::dataset::statistics::{DataStatistics, DatasetStatisticsExt};
use lance::dataset::{ProjectionRequest, Version, fragment_slice_planning_metadata};
use lance::index::vector::utils::get_vector_type;
use lance::table::format::Fragment;
use lance_linalg::distance::DistanceType;
use std::collections::HashMap;
use std::sync::Arc;

impl BlockingDataset {
    pub fn latest_version(&self) -> Result<u64> {
        let version = block_on(self.inner.latest_version_id())?;
        Ok(version)
    }

    pub fn list_versions(&self) -> Result<Vec<Version>> {
        let versions = block_on(self.inner.versions())?;
        Ok(versions)
    }

    pub fn list_versions_with_options(
        &self,
        offset: usize,
        limit: Option<usize>,
        descending: bool,
    ) -> Result<Vec<Version>> {
        let versions = block_on(self.inner.versions_with_options(offset, limit, descending))?;
        Ok(versions)
    }

    pub fn count_versions(&self) -> Result<u64> {
        Ok(block_on(self.inner.count_versions())?)
    }

    pub fn version(&self) -> Result<Version> {
        Ok(self.inner.version())
    }

    pub fn count_rows(&self, filter: Option<String>) -> Result<usize> {
        let rows = block_on(self.inner.count_rows(filter))?;
        Ok(rows)
    }

    pub fn calculate_data_stats(&self) -> Result<DataStatistics> {
        let stats = block_on(Arc::new(self.clone().inner).calculate_data_stats())?;
        Ok(stats)
    }

    pub fn get_table_metadata(&self) -> Result<HashMap<String, String>> {
        Ok(self.inner.metadata().clone())
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_getFragmentsNative<'a>(
    mut env: JNIEnv<'a>,
    jdataset: JObject,
) -> JObject<'a> {
    ok_or_throw!(env, inner_get_fragments(&mut env, jdataset))
}

fn inner_get_fragments<'local>(
    env: &mut JNIEnv<'local>,
    jdataset: JObject,
) -> Result<JObject<'local>> {
    let fragments = {
        let dataset =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(jdataset, NATIVE_DATASET) }?;
        dataset.inner.get_fragments()
    };
    let fragments = fragments
        .iter()
        .map(|f| f.metadata().clone())
        .collect::<Vec<Fragment>>();
    export_vec(env, &fragments)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetBasePaths<'a>(
    mut env: JNIEnv<'a>,
    jdataset: JObject,
) -> JObject<'a> {
    ok_or_throw!(env, inner_get_base_paths(&mut env, jdataset))
}

fn inner_get_base_paths<'local>(
    env: &mut JNIEnv<'local>,
    jdataset: JObject,
) -> Result<JObject<'local>> {
    let mut base_paths = {
        let dataset =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(jdataset, NATIVE_DATASET) }?;
        dataset
            .inner
            .manifest()
            .base_paths
            .values()
            .cloned()
            .collect::<Vec<_>>()
    };
    base_paths.sort_by_key(|base_path| base_path.id);
    export_vec(env, &base_paths)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetFragmentStatistics<'a>(
    mut env: JNIEnv<'a>,
    jdataset: JObject,
) -> JObject<'a> {
    ok_or_throw!(
        env,
        inner_get_fragment_statistics(&mut env, jdataset, false)
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetFragmentPlanningStatistics<'a>(
    mut env: JNIEnv<'a>,
    jdataset: JObject,
) -> JObject<'a> {
    ok_or_throw!(env, inner_get_fragment_statistics(&mut env, jdataset, true))
}

// Bound the native scratch space without paying one JNI call per fragment.
const FRAGMENT_STATISTICS_CHUNK_SIZE: usize = 4096;

fn inner_get_fragment_statistics<'local>(
    env: &mut JNIEnv<'local>,
    jdataset: JObject,
    include_planning: bool,
) -> Result<JObject<'local>> {
    let manifest = {
        let dataset =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(jdataset, NATIVE_DATASET) }?;
        Arc::clone(&dataset.inner.manifest)
    };
    let fragments = manifest.fragments.as_slice();
    let fragment_count = i32::try_from(fragments.len()).map_err(|_| {
        Error::runtime_error(format!(
            "Fragment statistics contain {} fragments, exceeding the Java array limit of {}",
            fragments.len(),
            i32::MAX
        ))
    })?;
    let statistics = build_fragment_statistics(env, fragments, fragment_count)?;
    if !include_planning {
        return Ok(statistics);
    }

    let physical_row_counts = env.new_long_array(fragment_count)?;
    let data_file_sizes = env.new_long_array(fragment_count)?;
    let row_split_supported = env.new_boolean_array(fragment_count)?;
    let capacity = FRAGMENT_STATISTICS_CHUNK_SIZE.min(fragments.len());
    let mut physical_row_count_values = Vec::with_capacity(capacity);
    let mut data_file_size_values = Vec::with_capacity(capacity);
    let mut row_split_supported_values = Vec::with_capacity(capacity);

    for (chunk_index, chunk) in fragments.chunks(FRAGMENT_STATISTICS_CHUNK_SIZE).enumerate() {
        physical_row_count_values.clear();
        data_file_size_values.clear();
        row_split_supported_values.clear();
        for fragment in chunk {
            let (physical_rows, can_split) = fragment_slice_planning_metadata(&manifest, fragment);
            physical_row_count_values.push(physical_rows.map_or(-1, |rows| rows as i64));
            row_split_supported_values.push(jboolean::from(can_split));
            let data_file_size = fragment.files.iter().try_fold(0_u64, |total, file| {
                total.checked_add(file.file_size_bytes.get()?.get())
            });
            data_file_size_values.push(
                data_file_size
                    .and_then(|size| i64::try_from(size).ok())
                    .unwrap_or(-1),
            );
        }
        // The fragment count was checked against the Java array limit above.
        let start = (chunk_index * FRAGMENT_STATISTICS_CHUNK_SIZE) as i32;
        env.set_long_array_region(&physical_row_counts, start, &physical_row_count_values)?;
        env.set_long_array_region(&data_file_sizes, start, &data_file_size_values)?;
        env.set_boolean_array_region(&row_split_supported, start, &row_split_supported_values)?;
    }

    Ok(env.new_object(
        "org/lance/FragmentPlanningStatistics",
        "(Lorg/lance/FragmentStatistics;[J[J[Z)V",
        &[
            JValue::Object(&statistics),
            JValue::Object(&physical_row_counts),
            JValue::Object(&data_file_sizes),
            JValue::Object(&row_split_supported),
        ],
    )?)
}

fn build_fragment_statistics<'local>(
    env: &mut JNIEnv<'local>,
    fragments: &[Fragment],
    fragment_count: i32,
) -> Result<JObject<'local>> {
    let ids = env.new_int_array(fragment_count)?;
    let row_counts = env.new_long_array(fragment_count)?;
    let data_file_nums = env.new_int_array(fragment_count)?;
    let capacity = FRAGMENT_STATISTICS_CHUNK_SIZE.min(fragments.len());
    let mut id_values = Vec::with_capacity(capacity);
    let mut row_count_values = Vec::with_capacity(capacity);
    let mut data_file_num_values = Vec::with_capacity(capacity);

    for (chunk_index, chunk) in fragments.chunks(FRAGMENT_STATISTICS_CHUNK_SIZE).enumerate() {
        id_values.clear();
        row_count_values.clear();
        data_file_num_values.clear();
        for fragment in chunk {
            // Match FragmentMetadata.getNumRows(), including the legacy defaults.
            let physical_rows = fragment.physical_rows.unwrap_or(0) as i64;
            let deleted_rows = fragment
                .deletion_file
                .as_ref()
                .and_then(|deletion_file| deletion_file.num_deleted_rows)
                .unwrap_or(0) as i64;
            id_values.push(fragment.id as i32);
            row_count_values.push(physical_rows - deleted_rows);
            data_file_num_values.push(fragment.files.len() as i32);
        }
        let start = (chunk_index * FRAGMENT_STATISTICS_CHUNK_SIZE) as i32;
        env.set_int_array_region(&ids, start, &id_values)?;
        env.set_long_array_region(&row_counts, start, &row_count_values)?;
        env.set_int_array_region(&data_file_nums, start, &data_file_num_values)?;
    }

    Ok(env.new_object(
        "org/lance/FragmentStatistics",
        "([I[J[I)V",
        &[
            JValue::Object(&ids),
            JValue::Object(&row_counts),
            JValue::Object(&data_file_nums),
        ],
    )?)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetColumnLayoutStatistics<'a>(
    mut env: JNIEnv<'a>,
    jdataset: JObject,
) -> JObject<'a> {
    ok_or_throw!(env, inner_get_column_layout_statistics(&mut env, jdataset))
}

/// `Dataset::column_layout_stats` as parallel Java arrays.
fn inner_get_column_layout_statistics<'local>(
    env: &mut JNIEnv<'local>,
    jdataset: JObject,
) -> Result<JObject<'local>> {
    let stats = {
        let dataset =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(jdataset, NATIVE_DATASET) }?;
        dataset.inner.column_layout_stats()
    };
    let to_int = |value: usize| {
        i32::try_from(value)
            .map_err(|_| Error::runtime_error(format!("{value} does not fit in a Java int")))
    };
    let len = to_int(stats.len())?;
    let fragment_ids: Vec<i64> = stats.iter().map(|s| s.fragment_id as i64).collect();
    let live_file_counts = stats
        .iter()
        .map(|s| to_int(s.live_file_count))
        .collect::<Result<Vec<_>>>()?;
    let ratios: Vec<f64> = stats.iter().map(|s| s.dead_slot_ratio).collect();
    let overlay_counts = stats
        .iter()
        .map(|s| to_int(s.overlay_count))
        .collect::<Result<Vec<_>>>()?;

    let jfragment_ids = env.new_long_array(len)?;
    let jlive_file_counts = env.new_int_array(len)?;
    let jratios = env.new_double_array(len)?;
    let joverlay_counts = env.new_int_array(len)?;
    env.set_long_array_region(&jfragment_ids, 0, &fragment_ids)?;
    env.set_int_array_region(&jlive_file_counts, 0, &live_file_counts)?;
    env.set_double_array_region(&jratios, 0, &ratios)?;
    env.set_int_array_region(&joverlay_counts, 0, &overlay_counts)?;

    let jfile_sizes = env.new_object_array(len, "[J", JObject::null())?;
    let jfields_per_file = env.new_object_array(len, "[I", JObject::null())?;
    for (index, s) in stats.iter().enumerate() {
        let sizes: Vec<i64> = s
            .file_sizes
            .iter()
            .map(|size| size.map_or(-1, |size| size as i64))
            .collect();
        let fields = s
            .fields_per_file
            .iter()
            .map(|count| to_int(*count))
            .collect::<Result<Vec<_>>>()?;
        let jsizes = env.new_long_array(to_int(sizes.len())?)?;
        env.set_long_array_region(&jsizes, 0, &sizes)?;
        env.set_object_array_element(&jfile_sizes, index as i32, &jsizes)?;
        env.delete_local_ref(jsizes)?;
        let jfields = env.new_int_array(to_int(fields.len())?)?;
        env.set_int_array_region(&jfields, 0, &fields)?;
        env.set_object_array_element(&jfields_per_file, index as i32, &jfields)?;
        env.delete_local_ref(jfields)?;
    }

    Ok(env.new_object(
        "org/lance/ColumnLayoutStatistics",
        "([J[I[[J[[I[D[I)V",
        &[
            JValue::Object(&jfragment_ids),
            JValue::Object(&jlive_file_counts),
            JValue::Object(&jfile_sizes),
            JValue::Object(&jfields_per_file),
            JValue::Object(&jratios),
            JValue::Object(&joverlay_counts),
        ],
    )?)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_getFragmentNative<'a>(
    mut env: JNIEnv<'a>,
    jdataset: JObject,
    fragment_id: jint,
) -> JObject<'a> {
    ok_or_throw!(env, inner_get_fragment(&mut env, jdataset, fragment_id))
}

fn inner_get_fragment<'local>(
    env: &mut JNIEnv<'local>,
    jdataset: JObject,
    fragment_id: jint,
) -> Result<JObject<'local>> {
    let fragment = {
        let dataset =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(jdataset, NATIVE_DATASET) }?;
        dataset.inner.get_fragment(fragment_id as usize)
    };
    let obj = match fragment {
        Some(f) => f.metadata().into_java(env)?,
        None => JObject::default(),
    };
    Ok(obj)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetLanceSchema<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
) -> JObject<'local> {
    ok_or_throw!(env, inner_get_lance_schema(&mut env, java_dataset))
}

fn inner_get_lance_schema<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
) -> Result<JObject<'local>> {
    let schema = {
        let dataset =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
        dataset.inner.schema().clone()
    };
    schema.into_java(env)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_importFfiSchema(
    mut env: JNIEnv,
    jdataset: JObject,
    arrow_schema_addr: jlong,
) {
    ok_or_throw_without_return!(
        env,
        inner_import_ffi_schema(&mut env, jdataset, arrow_schema_addr)
    )
}

fn inner_import_ffi_schema(
    env: &mut JNIEnv,
    jdataset: JObject,
    arrow_schema_addr: jlong,
) -> Result<()> {
    let schema = {
        let dataset =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(jdataset, NATIVE_DATASET) }?;
        Schema::from(dataset.inner.schema())
    };

    let ffi_schema = FFI_ArrowSchema::try_from(&schema)?;
    unsafe { std::ptr::write_unaligned(arrow_schema_addr as *mut FFI_ArrowSchema, ffi_schema) }
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeUri<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
) -> JString<'local> {
    ok_or_throw_with_return!(
        env,
        inner_uri(&mut env, java_dataset).map_err(|err| Error::input_error(err.to_string())),
        JString::from(JObject::null())
    )
}

fn inner_uri<'local>(env: &mut JNIEnv<'local>, java_dataset: JObject) -> Result<JString<'local>> {
    let uri = {
        let dataset_guard =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
        dataset_guard.inner.uri().to_string()
    };

    let jstring_uri = env.new_string(uri)?;
    Ok(jstring_uri)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeListVersions<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
) -> JObject<'local> {
    ok_or_throw!(env, inner_list_versions(&mut env, java_dataset))
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetVersionCount(
    mut env: JNIEnv,
    java_dataset: JObject,
) -> jlong {
    ok_or_throw_with_return!(env, inner_get_version_count(&mut env, java_dataset), -1) as jlong
}

fn inner_get_version_count(env: &mut JNIEnv, java_dataset: JObject) -> Result<u64> {
    let dataset = clone_dataset(env, &java_dataset)?;
    dataset.count_versions()
}

fn inner_list_versions<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
) -> Result<JObject<'local>> {
    let versions = {
        let dataset = clone_dataset(env, &java_dataset)?;
        dataset.list_versions()?
    };
    versions_to_java_list(env, versions)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeListVersionsWithOptions<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
    offset: jlong,
    limit: jlong,
    descending: jboolean,
) -> JObject<'local> {
    ok_or_throw!(
        env,
        inner_list_versions_with_options(&mut env, java_dataset, offset, limit, descending)
    )
}

fn inner_list_versions_with_options<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
    offset: jlong,
    limit: jlong,
    descending: jboolean,
) -> Result<JObject<'local>> {
    let offset = usize::try_from(offset)
        .map_err(|_| Error::input_error(format!("offset must be non-negative, got {offset}")))?;
    let limit = usize::try_from(limit).ok();
    let versions = {
        let dataset = clone_dataset(env, &java_dataset)?;
        dataset.list_versions_with_options(offset, limit, descending != 0)?
    };
    versions_to_java_list(env, versions)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeListVersionsBefore<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
    before_version: jlong,
    limit: jlong,
) -> JObject<'local> {
    ok_or_throw!(
        env,
        inner_list_versions_before(&mut env, java_dataset, before_version, limit)
    )
}

fn inner_list_versions_before<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
    before_version: jlong,
    limit: jlong,
) -> Result<JObject<'local>> {
    let before_version = u64::try_from(before_version).map_err(|_| {
        Error::input_error(format!(
            "beforeVersion must be non-negative, got {before_version}"
        ))
    })?;
    let limit = match limit {
        -1 => None,
        _ => Some(
            usize::try_from(limit)
                .map_err(|_| Error::input_error(format!("invalid limit: {limit}")))?,
        ),
    };
    let dataset = clone_dataset(env, &java_dataset)?;
    let versions = block_on(dataset.inner.versions_before(before_version, limit))?;
    versions_to_java_list(env, versions)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeTransactionHistory<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
    limit: jlong,
    before_version: jlong,
    property_keys: JObject,
) -> JObject<'local> {
    ok_or_throw!(
        env,
        inner_transaction_history(&mut env, java_dataset, limit, before_version, property_keys)
    )
}

fn inner_transaction_history<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
    limit: jlong,
    before_version: jlong,
    property_keys: JObject,
) -> Result<JObject<'local>> {
    let limit = usize::try_from(limit)
        .map_err(|_| Error::input_error(format!("invalid limit: {limit}")))?;
    let before_version = match before_version {
        -1 => None,
        value => Some(
            u64::try_from(value)
                .map_err(|_| Error::input_error(format!("invalid beforeVersion: {value}")))?,
        ),
    };
    let keys = env.get_strings(&property_keys)?;
    let dataset = clone_dataset(env, &java_dataset)?;
    let page = block_on(
        dataset
            .inner
            .transaction_history(limit, before_version, &keys),
    )?;
    let entries = env.new_object("java/util/ArrayList", "()V", &[])?;
    for row in page.entries {
        env.with_local_frame(16, |env| -> Result<()> {
            let operation = match row.operation {
                Some(name) => JObject::from(env.new_string(name)?),
                None => JObject::null(),
            };
            let properties = HashMap::from_iter(row.transaction_properties).into_java(env)?;
            let entry = env.new_object(
                "org/lance/TransactionHistoryPage$Entry",
                "(JJILjava/lang/String;Ljava/util/Map;)V",
                &[
                    JValue::Long(row.version as jlong),
                    JValue::Long(row.timestamp.timestamp()),
                    JValue::Int(row.timestamp.timestamp_subsec_nanos() as jint),
                    JValue::Object(&operation),
                    JValue::Object(&properties),
                ],
            )?;
            env.call_method(
                &entries,
                "add",
                "(Ljava/lang/Object;)Z",
                &[JValue::Object(&entry)],
            )?;
            Ok(())
        })?;
    }
    let gaps = env.new_object("java/util/ArrayList", "()V", &[])?;
    for gap in page.gaps {
        let range = env.new_object(
            "org/lance/TransactionHistoryPage$Gap",
            "(JJ)V",
            &[
                JValue::Long(*gap.start() as jlong),
                JValue::Long(*gap.end() as jlong),
            ],
        )?;
        env.call_method(
            &gaps,
            "add",
            "(Ljava/lang/Object;)Z",
            &[JValue::Object(&range)],
        )?;
        env.delete_local_ref(range)?;
    }
    Ok(env.new_object(
        "org/lance/TransactionHistoryPage",
        "(Ljava/util/List;Ljava/util/List;)V",
        &[JValue::Object(&entries), JValue::Object(&gaps)],
    )?)
}

fn versions_to_java_list<'local>(
    env: &mut JNIEnv<'local>,
    versions: Vec<Version>,
) -> Result<JObject<'local>> {
    let array_list = env.new_object("java/util/ArrayList", "()V", &[])?;

    versions
        .into_iter()
        .map(|inner_ver| inner_ver.into_java(env))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .try_for_each(|java_ver| -> Result<()> {
            env.call_method(
                &array_list,
                "add",
                "(Ljava/lang/Object;)Z",
                &[JValue::Object(&java_ver)],
            )?;
            Ok(())
        })?;
    Ok(array_list)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetVersion<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
) -> JObject<'local> {
    ok_or_throw!(env, inner_get_version(&mut env, java_dataset))
}

fn inner_get_version<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
) -> Result<JObject<'local>> {
    let version = {
        let dataset_guard =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
        dataset_guard.version()?
    };
    version.into_java(env)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetSnapshotIdentity<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
) -> JObject<'local> {
    let dataset = ok_or_throw!(env, clone_dataset(&mut env, &java_dataset));
    match dataset.inner.snapshot_identity() {
        Some(identity) => {
            ok_or_throw!(env, env.new_string(identity.as_str()).map_err(Error::from)).into()
        }
        None => JObject::null(),
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetLatestVersionId(
    mut env: JNIEnv,
    java_dataset: JObject,
) -> jlong {
    ok_or_throw_with_return!(env, inner_latest_version_id(&mut env, java_dataset), -1) as jlong
}

fn inner_latest_version_id(env: &mut JNIEnv, java_dataset: JObject) -> Result<u64> {
    let dataset = clone_dataset(env, &java_dataset)?;
    dataset.latest_version()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetInitialStorageOptions<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
) -> JObject<'local> {
    ok_or_throw!(
        env,
        inner_get_initial_storage_options(&mut env, java_dataset)
    )
}

fn inner_get_initial_storage_options<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
) -> Result<JObject<'local>> {
    let storage_options = {
        let dataset_guard =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
        dataset_guard.initial_storage_options()
    };
    match storage_options {
        Some(opts) => opts.into_java(env),
        None => Ok(JObject::null()),
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetLatestStorageOptions<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
) -> JObject<'local> {
    ok_or_throw!(
        env,
        inner_get_latest_storage_options(&mut env, java_dataset)
    )
}

fn inner_get_latest_storage_options<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
) -> Result<JObject<'local>> {
    let storage_options = {
        let dataset = clone_dataset(env, &java_dataset)?;
        dataset.latest_storage_options()?
    };
    match storage_options {
        Some(opts) => opts.into_java(env),
        None => Ok(JObject::null()),
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeCountRows(
    mut env: JNIEnv,
    java_dataset: JObject,
    filter_jobj: JObject, // Optional<String>
) -> jlong {
    ok_or_throw_with_return!(
        env,
        inner_count_rows(&mut env, java_dataset, filter_jobj),
        -1
    ) as jlong
}

fn inner_count_rows(
    env: &mut JNIEnv,
    java_dataset: JObject,
    filter_jobj: JObject,
) -> Result<usize> {
    let filter = env.get_string_opt(&filter_jobj)?;
    let dataset = clone_dataset(env, &java_dataset)?;
    dataset.count_rows(filter)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeCandidateFragmentIds(
    mut env: JNIEnv,
    java_dataset: JObject,
    filter: JString,
) -> jintArray {
    let result: Result<jintArray> = (|| {
        let filter = ExprFilter::Sql(env.get_string(&filter)?.into());
        let dataset = clone_dataset(&mut env, &java_dataset)?;
        let candidates = block_on(dataset.inner.candidate_fragment_ids(filter))?;
        let len = i32::try_from(candidates.len()).map_err(|_| {
            Error::runtime_error(format!(
                "Candidate fragment count {} exceeds Java's array limit {}",
                candidates.len(),
                i32::MAX
            ))
        })?;
        let ids = env.new_int_array(len)?;
        let values: Vec<jint> = candidates.iter().map(|id| id as jint).collect();
        env.set_int_array_region(&ids, 0, &values)?;
        Ok(ids.into_raw())
    })();
    ok_or_throw_with_return!(env, result, std::ptr::null_mut())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeReferencedBlobObjectBytes(
    mut env: JNIEnv,
    java_dataset: JObject,
) -> jlong {
    let result = clone_dataset(&mut env, &java_dataset).and_then(|dataset| {
        let bytes = block_on(dataset.inner.referenced_blob_object_bytes())?;
        jlong::try_from(bytes).map_err(|_| {
            Error::runtime_error(format!(
                "Referenced Blob object bytes {bytes} exceed Long.MAX_VALUE"
            ))
        })
    });
    ok_or_throw_with_return!(env, result, -1)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetDataStatistics<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
) -> JObject<'local> {
    ok_or_throw!(env, inner_get_data_statistics(&mut env, java_dataset))
}

fn inner_get_data_statistics<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
) -> Result<JObject<'local>> {
    let stats = {
        let dataset = clone_dataset(env, &java_dataset)?;
        dataset.calculate_data_stats()?
    };
    let data_stats = env.new_object("org/lance/ipc/DataStatistics", "()V", &[])?;

    for field in stats.fields {
        let id = field.id as jint;
        let byte_size = field.bytes_on_disk as jlong;
        let filed_jobj = env.new_object(
            "org/lance/ipc/FieldStatistics",
            "(IJ)V",
            &[JValue::Int(id), JValue::Long(byte_size)],
        )?;
        env.call_method(
            &data_stats,
            "addFieldStatistics",
            "(Lorg/lance/ipc/FieldStatistics;)V",
            &[JValue::Object(&filed_jobj)],
        )?;
    }
    Ok(data_stats)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeIoStats<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
    reset: jboolean,
) -> JObject<'local> {
    ok_or_throw!(env, inner_io_stats(&mut env, java_dataset, reset != 0))
}

fn inner_io_stats<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
    reset: bool,
) -> Result<JObject<'local>> {
    let stats = {
        let dataset = clone_dataset(env, &java_dataset)?;
        if reset {
            dataset.inner.io_stats_incremental()
        } else {
            dataset.inner.io_stats_snapshot()
        }
    };
    Ok(env.new_object(
        "org/lance/IoStats",
        "(JJJJ)V",
        &[
            JValue::Long(stats.read_iops as jlong),
            JValue::Long(stats.read_bytes as jlong),
            JValue::Long(stats.write_iops as jlong),
            JValue::Long(stats.written_bytes as jlong),
        ],
    )?)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetConfig<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
) -> JObject<'local> {
    ok_or_throw!(env, inner_get_config(&mut env, java_dataset))
}

fn inner_get_config<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
) -> Result<JObject<'local>> {
    let config = {
        let dataset_guard =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
        dataset_guard.inner.config().clone()
    };

    let java_hashmap = env
        .new_object("java/util/HashMap", "()V", &[])
        .expect("Failed to create Java HashMap");

    for (k, v) in config {
        let java_key = env
            .new_string(&k)
            .expect("Failed to create Java String (key)");
        let java_value = env
            .new_string(&v)
            .expect("Failed to create Java String (value)");

        env.call_method(
            &java_hashmap,
            "put",
            "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;",
            &[JValue::Object(&java_key), JValue::Object(&java_value)],
        )
        .expect("Failed to call HashMap.put()");
    }

    Ok(java_hashmap)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeHasStableRowIds(
    mut env: JNIEnv,
    java_dataset: JObject,
) -> jboolean {
    ok_or_throw_with_return!(env, inner_has_stable_row_ids(&mut env, java_dataset), 0u8)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetRowAddresses<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
    row_ids_obj: JObject, // List<Long>
) -> JLongArray<'local> {
    ok_or_throw_with_return!(
        env,
        inner_get_row_addresses(&mut env, java_dataset, row_ids_obj),
        unsafe { JLongArray::from_raw(std::ptr::null_mut()) }
    )
}

/// Unresolved ids are returned as -1, which the Java side maps to null.
fn inner_get_row_addresses<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
    row_ids_obj: JObject,
) -> Result<JLongArray<'local>> {
    let row_ids: Vec<u64> = env
        .get_longs(&row_ids_obj)?
        .into_iter()
        .map(|id| id as u64)
        .collect();
    let dataset = clone_dataset(env, &java_dataset)?;
    let addrs = block_on(row_ids_to_row_addrs(&dataset.inner, &row_ids))?;
    let addrs: Vec<i64> = addrs
        .into_iter()
        .map(|addr| addr.map_or(-1, |addr| addr as i64))
        .collect();
    let arr = env.new_long_array(addrs.len() as i32)?;
    env.set_long_array_region(&arr, 0, &addrs)?;
    Ok(arr)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeRefineVectorCandidates<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
    column: JString,
    metric: JString,
    query_vectors: JObjectArray,
    row_ids: JObjectArray,
    k: jint,
) -> JObject<'local> {
    ok_or_throw!(
        env,
        inner_refine_vector_candidates(
            &mut env,
            java_dataset,
            column,
            metric,
            query_vectors,
            row_ids,
            k,
        )
    )
}

fn inner_refine_vector_candidates<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
    column: JString,
    metric: JString,
    query_vectors: JObjectArray,
    row_ids: JObjectArray,
    k: jint,
) -> Result<JObject<'local>> {
    let column: String = env.get_string(&column)?.into();
    let metric: String = env.get_string(&metric)?.into();
    let metric = DistanceType::try_from(metric.as_str())?;
    let dataset = clone_dataset(env, &java_dataset)?;
    let (vector_type, element_type) = get_vector_type(dataset.inner.schema(), &column)?;
    let dimension = match (vector_type, element_type) {
        (DataType::FixedSizeList(_, dimension), DataType::Float32) if dimension > 0 => dimension,
        _ => {
            return Err(Error::input_error(format!(
                "Column '{column}' must be a fixed-size Float32 vector with positive dimension"
            )));
        }
    };
    let query_count = env.get_array_length(&query_vectors)?;
    let mut vectors = Vec::new();
    let mut candidate_ids = Vec::new();
    let mut query_indices = Vec::new();
    let mut ids = Vec::new();
    for query_index in 0..query_count {
        env.with_local_frame(2, |env| {
            let vector = JFloatArray::from(env.get_object_array_element(&query_vectors, query_index)?);
            if vector.is_null() || env.get_array_length(&vector)? != dimension {
                return Err(Error::input_error(format!(
                    "queryVectors[{query_index}] must contain {dimension} values for column '{column}'"
                )));
            }
            let start = vectors.len();
            vectors.resize(start + dimension as usize, 0.0);
            env.get_float_array_region(&vector, 0, &mut vectors[start..])?;

            let row_ids = JLongArray::from(env.get_object_array_element(&row_ids, query_index)?);
            if row_ids.is_null() {
                return Err(Error::input_error(format!("rowIds[{query_index}] cannot be null")));
            }
            ids.resize(env.get_array_length(&row_ids)? as usize, 0);
            env.get_long_array_region(&row_ids, 0, &mut ids)?;
            candidate_ids.extend(ids.iter().map(|&row_id| row_id as u64));
            query_indices.extend(std::iter::repeat_n(query_index, ids.len()));
            Ok(())
        })?;
    }

    let candidates = VectorCandidates {
        distances: vec![0.0; candidate_ids.len()],
        row_ids: candidate_ids,
        query_indices: Some(query_indices),
        coordinate_domain: MaskDomain::RowId,
        score_domain: ScoreDomain::ExactDistance { metric },
    };
    let refined = block_on(refine_vector_candidates(
        &dataset.inner,
        &column,
        metric,
        &Float32Array::from(vectors),
        true,
        candidates,
        k as usize,
        None,
        None,
        None,
    ))?;

    let mut per_query = vec![Vec::new(); query_count as usize];
    if let Some(indices) = refined.query_indices {
        for ((row_id, distance), query_index) in refined
            .row_ids
            .into_iter()
            .zip(refined.distances)
            .zip(indices)
        {
            per_query[query_index as usize].push((row_id, distance));
        }
    }
    let candidate_class = env.find_class("org/lance/index/vector/RefinedVectorCandidate")?;
    let result = env.new_object_array(
        query_count,
        "[Lorg/lance/index/vector/RefinedVectorCandidate;",
        JObject::null(),
    )?;
    for (query_index, candidates) in (0..query_count).zip(per_query) {
        env.with_local_frame(2, |env| {
            let array =
                env.new_object_array(candidates.len() as jint, &candidate_class, JObject::null())?;
            for (offset, (row_id, distance)) in candidates.into_iter().enumerate() {
                let candidate = env.new_object(
                    &candidate_class,
                    "(JF)V",
                    &[JValue::Long(row_id as jlong), JValue::Float(distance)],
                )?;
                let candidate = env.auto_local(candidate);
                env.set_object_array_element(&array, offset as jint, &*candidate)?;
            }
            env.set_object_array_element(&result, query_index, array)?;
            Ok::<(), Error>(())
        })?;
    }
    Ok(result.into())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetWriterVersion<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
) -> JObject<'local> {
    ok_or_throw!(env, inner_get_writer_version(&mut env, java_dataset))
}

fn inner_get_writer_version<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
) -> Result<JObject<'local>> {
    let writer_version = {
        let dataset_guard =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
        dataset_guard.inner.manifest().writer_version.clone()
    };
    match writer_version {
        Some(writer_version) => writer_version.into_java(env),
        None => Ok(JObject::null()),
    }
}

fn inner_has_stable_row_ids(env: &mut JNIEnv, java_dataset: JObject) -> Result<u8> {
    let dataset_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
    Ok(dataset_guard.inner.manifest().uses_stable_row_ids() as u8)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetLanceFileFormatVersion<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
) -> JString<'local> {
    ok_or_throw_with_return!(
        env,
        inner_get_lance_file_format_version(&mut env, java_dataset),
        JObject::null().into()
    )
}

fn inner_get_lance_file_format_version<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
) -> Result<JString<'local>> {
    let version_string = {
        let dataset_guard =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
        dataset_guard
            .inner
            .manifest()
            .data_storage_format
            .lance_file_format()
            .to_manifest_string()
            .to_string()
    };

    Ok(env
        .new_string(&version_string)
        .expect("Failed to create Java String"))
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeTake(
    mut env: JNIEnv,
    java_dataset: JObject,
    indices_obj: JObject, // List<Long>
    columns_obj: JObject, // List<String>
) -> jbyteArray {
    match inner_take(&mut env, java_dataset, indices_obj, columns_obj) {
        Ok(byte_array) => byte_array,
        Err(e) => {
            let _ = env.throw_new("java/lang/RuntimeException", format!("{:?}", e));
            std::ptr::null_mut()
        }
    }
}

fn inner_take(
    env: &mut JNIEnv,
    java_dataset: JObject,
    indices_obj: JObject, // List<Long>
    columns_obj: JObject, // List<String>
) -> Result<jbyteArray> {
    let indices: Vec<i64> = env.get_longs(&indices_obj)?;
    let indices_u64: Vec<u64> = indices.iter().map(|&x| x as u64).collect();
    let indices_slice: &[u64] = &indices_u64;
    let columns: Vec<String> = env.get_strings(&columns_obj)?;

    let result = {
        let dataset = clone_dataset(env, &java_dataset)?.inner;

        let projection = ProjectionRequest::try_from_columns(columns, dataset.schema())?;

        match block_on(dataset.take(indices_slice, projection)) {
            Ok(res) => res,
            Err(e) => {
                return Err(e.into());
            }
        }
    };

    let result = widen_batch_for_java(result)?;
    let mut buffer = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut buffer, &result.schema())?;
        writer.write(&result)?;
        writer.finish()?;
    }

    let byte_array = env.byte_array_from_slice(&buffer)?;
    Ok(**byte_array)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeTakeRows(
    mut env: JNIEnv,
    java_dataset: JObject,
    row_ids_obj: JObject, // List<Long>
    columns_obj: JObject, // List<String>
) -> jbyteArray {
    match inner_take_rows(&mut env, java_dataset, row_ids_obj, columns_obj) {
        Ok(byte_array) => byte_array,
        Err(e) => {
            let _ = env.throw_new("java/lang/RuntimeException", format!("{:?}", e));
            std::ptr::null_mut()
        }
    }
}

fn inner_take_rows(
    env: &mut JNIEnv,
    java_dataset: JObject,
    row_ids_obj: JObject, // List<Long>
    columns_obj: JObject, // List<String>
) -> Result<jbyteArray> {
    let row_ids: Vec<i64> = env.get_longs(&row_ids_obj)?;
    let row_ids_u64: Vec<u64> = row_ids.iter().map(|&x| x as u64).collect();
    let columns: Vec<String> = env.get_strings(&columns_obj)?;

    let result = {
        let dataset = clone_dataset(env, &java_dataset)?.inner;

        let projection = ProjectionRequest::try_from_columns(columns, dataset.schema())?;

        match block_on(dataset.take_rows(&row_ids_u64, projection)) {
            Ok(res) => res,
            Err(e) => {
                return Err(e.into());
            }
        }
    };

    let result = widen_batch_for_java(result)?;
    let mut buffer = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut buffer, &result.schema())?;
        writer.write(&result)?;
        writer.finish()?;
    }

    let byte_array = env.byte_array_from_slice(&buffer)?;
    Ok(**byte_array)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeSample(
    mut env: JNIEnv,
    java_dataset: JObject,
    n: jlong,
    columns_obj: JObject,      // List<String>
    fragment_ids_obj: JObject, // Optional<List<Integer>>
) -> jbyteArray {
    match inner_sample(&mut env, java_dataset, n, columns_obj, fragment_ids_obj) {
        Ok(byte_array) => byte_array,
        Err(e) => {
            let _ = env.throw_new("java/lang/RuntimeException", format!("{:?}", e));
            std::ptr::null_mut()
        }
    }
}

fn inner_sample(
    env: &mut JNIEnv,
    java_dataset: JObject,
    n: jlong,
    columns_obj: JObject,      // List<String>
    fragment_ids_obj: JObject, // Optional<List<Integer>>
) -> Result<jbyteArray> {
    let columns: Vec<String> = env.get_strings(&columns_obj)?;
    let fragment_ids: Option<Vec<i32>> = env.get_ints_opt(&fragment_ids_obj)?;
    let fragment_ids_u32: Option<Vec<u32>> =
        fragment_ids.map(|ids| ids.iter().map(|&id| id as u32).collect());

    let result = {
        let dataset = clone_dataset(env, &java_dataset)?.inner;

        let projection = dataset
            .schema()
            .project_preserve_system_columns(&columns)
            .map_err(|e| Error::runtime_error(e.to_string()))?;

        match block_on(dataset.sample(n as usize, &projection, fragment_ids_u32.as_deref())) {
            Ok(res) => res,
            Err(e) => {
                return Err(e.into());
            }
        }
    };

    let result = widen_batch_for_java(result)?;
    let mut buffer = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut buffer, &result.schema())?;
        writer.write(&result)?;
        writer.finish()?;
    }

    let byte_array = env.byte_array_from_slice(&buffer)?;
    Ok(**byte_array)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetClusteringDefinitions<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
) -> JObject<'local> {
    ok_or_throw!(
        env,
        inner_get_clustering_definitions(&mut env, java_dataset)
    )
}

fn inner_get_clustering_definitions<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
) -> Result<JObject<'local>> {
    let definitions = {
        let dataset_guard =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
        dataset_guard.inner.manifest().clustering.clone()
    };
    export_vec(env, &definitions)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetMaxClusteringId(
    mut env: JNIEnv,
    java_dataset: JObject,
) -> jlong {
    ok_or_throw_with_return!(env, inner_get_max_clustering_id(&mut env, java_dataset), -1)
}

fn inner_get_max_clustering_id(env: &mut JNIEnv, java_dataset: JObject) -> Result<jlong> {
    let dataset_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
    Ok(jlong::from(
        dataset_guard.inner.manifest().max_clustering_id,
    ))
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetUUID<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
) -> JObject<'local> {
    let uuid = ok_or_throw!(env, clone_dataset(&mut env, &java_dataset))
        .inner
        .uuid();
    match uuid {
        Some(uuid) => ok_or_throw!(env, uuid.into_java(&mut env)),
        None => JObject::null(),
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeReadSnapshot<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
) -> JObject<'local> {
    ok_or_throw!(env, inner_read_snapshot(&mut env, java_dataset))
}

fn inner_read_snapshot<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
) -> Result<JObject<'local>> {
    let dataset = clone_dataset(env, &java_dataset)?;
    let snapshot = block_on(dataset.inner.read_snapshot())?;
    let branch = match snapshot.branch() {
        Some(branch) => env.new_string(branch)?.into(),
        None => JObject::null(),
    };
    let json = env.new_string(serde_json::to_string(&snapshot)?)?;
    Ok(env.new_object(
        "org/lance/ReadSnapshot",
        "(JLjava/lang/String;Ljava/lang/String;)V",
        &[
            JValue::Long(snapshot.version() as jlong),
            JValue::Object(&branch),
            JValue::Object(&json),
        ],
    )?)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetTableMetadata<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
) -> JObject<'local> {
    ok_or_throw!(env, inner_get_table_metadata(&mut env, java_dataset))
}

fn inner_get_table_metadata<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
) -> Result<JObject<'local>> {
    let table_metadata = {
        let dataset = clone_dataset(env, &java_dataset)?;
        dataset.get_table_metadata()?
    };

    let java_hashmap = env
        .new_object("java/util/HashMap", "()V", &[])
        .expect("Failed to create Java HashMap");

    for (k, v) in table_metadata {
        let java_key = env
            .new_string(&k)
            .expect("Failed to create Java String (key)");
        let java_value = env
            .new_string(&v)
            .expect("Failed to create Java String (value)");

        env.call_method(
            &java_hashmap,
            "put",
            "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;",
            &[JValue::Object(&java_key), JValue::Object(&java_value)],
        )
        .expect("Failed to call HashMap.put()");
    }

    Ok(java_hashmap)
}

//////////////////////////////

/// Returns the session handle from a dataset.
/// The returned handle can be used to create a Java Session object.
#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetSessionHandle(
    mut env: JNIEnv,
    java_dataset: JObject,
) -> jlong {
    ok_or_throw_with_return!(env, inner_get_session_handle(&mut env, java_dataset), 0)
}

fn inner_get_session_handle(env: &mut JNIEnv, java_dataset: JObject) -> Result<jlong> {
    let dataset_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
    let session = dataset_guard.inner.session();
    Ok(handle_from_session(session))
}
