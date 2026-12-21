// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::num::NonZeroUsize;

use arrow::array::{RecordBatch, StructArray};
use arrow::ffi::{FFI_ArrowArray, FFI_ArrowSchema, from_ffi_and_data_type};
use arrow_schema::DataType;
use jni::{
    JNIEnv,
    objects::{JObject, JString},
    sys::{jboolean, jint, jlong},
};
use lance::index::vector::PartitionArtifactBuilder;
use lance_index::vector::ivf::IvfBuildParams;

use crate::arrow_compat::reject_java_narrow_decimals_in_type;
use crate::traits::export_vec;
use crate::utils::extract_storage_options;
use crate::{Error, JNIEnvExt, Result, block_on};

const NATIVE_BUILDER: &str = "nativePartitionArtifactBuilderHandle";

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_index_vector_PartitionArtifactBuilder_nativeOpen(
    mut env: JNIEnv,
    jwriter: JObject,
    juri: JString,
    num_partitions: jint,
    pq_code_width: jint,
    storage_options: JObject,
    flush_workers: JObject,
    grouped_partitions: jboolean,
) {
    ok_or_throw_without_return!(
        env,
        open_builder(
            &mut env,
            &jwriter,
            &juri,
            num_partitions,
            pq_code_width,
            &storage_options,
            &flush_workers,
            grouped_partitions != 0,
        )
    );
}

#[allow(clippy::too_many_arguments)]
fn open_builder(
    env: &mut JNIEnv,
    jwriter: &JObject,
    juri: &JString,
    num_partitions: jint,
    pq_code_width: jint,
    storage_options_obj: &JObject,
    flush_workers_obj: &JObject,
    grouped_partitions: bool,
) -> Result<()> {
    if juri.is_null() {
        return Err(Error::input_error("uri must not be null".to_string()));
    }
    let uri: String = env.get_string(juri)?.into();
    if uri.trim().is_empty() {
        return Err(Error::input_error("uri must be non-blank".to_string()));
    }
    let num_partitions = usize::try_from(num_partitions)
        .ok()
        .filter(|&count| count > 0)
        .ok_or_else(|| {
            Error::input_error(format!(
                "numPartitions must be positive, got {num_partitions}"
            ))
        })?;
    let pq_code_width = usize::try_from(pq_code_width)
        .ok()
        .filter(|&width| width > 0)
        .ok_or_else(|| {
            Error::input_error(format!("pqCodeWidth must be positive, got {pq_code_width}"))
        })?;
    let storage_options = if storage_options_obj.is_null() {
        None
    } else {
        Some(extract_storage_options(env, storage_options_obj)?)
    };
    let flush_workers = if flush_workers_obj.is_null() {
        None
    } else {
        let value = env
            .call_method(flush_workers_obj, "intValue", "()I", &[])?
            .i()?;
        let workers = usize::try_from(value)
            .ok()
            .and_then(NonZeroUsize::new)
            .ok_or_else(|| {
                Error::input_error(format!("flushWorkers must be positive, got {value}"))
            })?;
        Some(workers)
    };

    let mut builder = block_on(PartitionArtifactBuilder::try_new(
        &uri,
        num_partitions,
        pq_code_width,
        storage_options.as_ref(),
    ))?;
    if let Some(workers) = flush_workers {
        builder = builder.with_flush_workers(workers)?;
    }
    if grouped_partitions {
        builder = builder.with_grouped_partitions()?;
    }
    unsafe { env.set_rust_field(jwriter, NATIVE_BUILDER, builder) }?;
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_index_vector_PartitionArtifactBuilder_nativeAppendBatch(
    mut env: JNIEnv,
    jwriter: JObject,
    batch_address: jlong,
    schema_address: jlong,
) {
    ok_or_throw_without_return!(
        env,
        append_batch(&mut env, &jwriter, batch_address, schema_address)
    );
}

fn append_batch(
    env: &mut JNIEnv,
    jwriter: &JObject,
    batch_address: jlong,
    schema_address: jlong,
) -> Result<()> {
    // SAFETY: Java allocates ArrowArray and ArrowSchema for this call only and
    // checks snapshot().release before releasing anything left behind. Moving
    // both structs transfers ownership of their release callbacks to Rust.
    let array = unsafe { FFI_ArrowArray::from_raw(batch_address as *mut FFI_ArrowArray) };
    let schema = unsafe { FFI_ArrowSchema::from_raw(schema_address as *mut FFI_ArrowSchema) };
    let data_type = DataType::try_from(&schema)?;
    if !matches!(data_type, DataType::Struct(_)) {
        return Err(Error::input_error(format!(
            "partition artifact batch must be a struct root, got {data_type}"
        )));
    }
    reject_java_narrow_decimals_in_type(&data_type)?;
    // SAFETY: `array` and `data_type` came from matching Arrow C Data structs
    // exported by Java immediately before this call.
    let array_data = unsafe { from_ffi_and_data_type(array, data_type) }?;
    let batch = RecordBatch::from(StructArray::from(array_data));
    let mut builder =
        unsafe { env.get_rust_field::<_, _, PartitionArtifactBuilder>(jwriter, NATIVE_BUILDER) }?;
    block_on(builder.append_batch(&batch))?;
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_index_vector_PartitionArtifactBuilder_nativeFinish<'local>(
    mut env: JNIEnv<'local>,
    jwriter: JObject,
    jmetadata_file: JString,
    jtotal_loss: JObject,
) -> JObject<'local> {
    ok_or_throw!(
        env,
        finish_builder(&mut env, &jwriter, &jmetadata_file, &jtotal_loss)
    )
}

fn finish_builder<'local>(
    env: &mut JNIEnv<'local>,
    jwriter: &JObject,
    jmetadata_file: &JString,
    jtotal_loss: &JObject,
) -> Result<JObject<'local>> {
    if jmetadata_file.is_null() {
        return Err(Error::input_error(
            "metadataFile must not be null".to_string(),
        ));
    }
    let metadata_file: String = env.get_string(jmetadata_file)?.into();
    let total_loss = if jtotal_loss.is_null() {
        None
    } else {
        Some(
            env.call_method(jtotal_loss, "doubleValue", "()D", &[])?
                .d()?,
        )
    };

    // Release the guard before taking the field on success so the field lock
    // is never acquired twice. On error, leave the field intact so Rust's
    // staging state decides whether a retry can succeed.
    let files = {
        let mut builder = unsafe {
            env.get_rust_field::<_, _, PartitionArtifactBuilder>(jwriter, NATIVE_BUILDER)
        }?;
        block_on(builder.finish(&metadata_file, total_loss))?
    };
    let _finished: PartitionArtifactBuilder =
        unsafe { env.take_rust_field(jwriter, NATIVE_BUILDER) }?;
    export_vec(env, &files)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_index_vector_PartitionArtifactBuilder_nativeClose(
    mut env: JNIEnv,
    jwriter: JObject,
) {
    let builder: PartitionArtifactBuilder = ok_or_throw_without_return!(
        env,
        unsafe { env.take_rust_field(jwriter, NATIVE_BUILDER) }.map_err(Error::from)
    );
    drop(builder);
}

pub(crate) fn apply_artifact_options(
    env: &mut JNIEnv,
    obj: &JObject,
    params: &mut IvfBuildParams,
) -> Result<()> {
    let Some(uri) =
        env.get_optional_string_from_method(obj, "getPrecomputedPartitionArtifactUri")?
    else {
        return Ok(());
    };
    let storage_options = env.get_optional_from_method(obj, "getStorageOptions", |env, map| {
        extract_storage_options(env, &map)
    })?;
    params.precomputed_partition_artifact_uri = Some(uri);
    params.storage_options = storage_options;
    Ok(())
}
