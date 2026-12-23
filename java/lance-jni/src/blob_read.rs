// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow::ffi::{FFI_ArrowArray, FFI_ArrowSchema, from_ffi_and_data_type};
use arrow_array::StructArray;
use arrow_schema::DataType;
use futures::{StreamExt, TryStreamExt};
use jni::JNIEnv;
use jni::objects::{JLongArray, JObject, JString, JValue};
use jni::sys::{jint, jlong};
use lance_table_runtime::blob::{
    BlobRangeRequest, BlobReadRange, ReadBlobFile, ReadBlobFilesStream, read_blob_file_ranges,
    read_blob_files,
};
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

use crate::blocking_blob::{BlockingBlobFile, NATIVE_BLOB, transform_vec};
use crate::blocking_dataset::clone_dataset;
use crate::error::{Error, Result};
use crate::traits::FromJString;
use crate::{JNIEnvExt, block_on};

const STREAM_FIELD: &str = "nativeReadStreamHandle";
// JNI array lengths are signed 32-bit values even on a 64-bit JVM.
const MAX_JAVA_ARRAY_LENGTH: u64 = i32::MAX as u64;

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetBranch<'local>(
    mut env: JNIEnv<'local>,
    object: JObject,
) -> JObject<'local> {
    let result: Result<JObject<'local>> = (|| {
        let dataset = clone_dataset(&mut env, &object)?;
        match dataset.inner.branch_location().branch {
            Some(branch) => Ok(env.new_string(branch)?.into()),
            None => Ok(JObject::null()),
        }
    })();
    ok_or_throw!(env, result)
}

struct NativeStream {
    stream: Mutex<ReadBlobFilesStream>,
    cancelled: CancellationToken,
}

struct Options {
    buffer: Option<u64>,
    parallelism: Option<usize>,
    preserve_order: bool,
}

impl Options {
    fn from_java(env: &mut JNIEnv, object: &JObject) -> Result<Self> {
        if object.is_null() {
            return Err(Error::input_error("options must not be null".into()));
        }
        Ok(Self {
            buffer: env.get_optional_u64_from_method(object, "getIoBufferSizeBytes")?,
            parallelism: env.get_optional_usize_from_method(object, "getIoParallelism")?,
            preserve_order: env.get_boolean_from_method(object, "getPreserveOrder")?,
        })
    }
}

fn into_java<'local>(
    env: &mut JNIEnv<'local>,
    stream: ReadBlobFilesStream,
) -> Result<JObject<'local>> {
    let object = env.new_object("org/lance/BlobReadStream", "()V", &[])?;
    let state = Arc::new(NativeStream {
        stream: Mutex::new(stream),
        cancelled: CancellationToken::new(),
    });
    // SAFETY: this field is exclusively owned by the BlobReadStream JNI methods below.
    unsafe { env.set_rust_field(&object, STREAM_FIELD, state) }?;
    Ok(object)
}

fn longs(env: &mut JNIEnv, array: &JLongArray) -> Result<Vec<i64>> {
    let mut values = vec![0; env.get_array_length(array)? as usize];
    env.get_long_array_region(array, 0, &mut values)?;
    Ok(values)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeOpenBlobFiles<'local>(
    mut env: JNIEnv<'local>,
    object: JObject,
    field_id: jint,
    fragments: JLongArray,
    array_address: jlong,
    schema_address: jlong,
) -> JObject<'local> {
    ok_or_throw!(
        env,
        open_files(
            &mut env,
            object,
            field_id,
            fragments,
            array_address,
            schema_address
        )
    )
}

fn open_files<'local>(
    env: &mut JNIEnv<'local>,
    object: JObject,
    field_id: jint,
    fragments: JLongArray,
    array_address: jlong,
    schema_address: jlong,
) -> Result<JObject<'local>> {
    // Take ownership before validating arguments: Java's ArrowArray/ArrowSchema close
    // frees the C structs, but does not release their exported buffers and callbacks.
    // SAFETY: Dataset exports live Arrow C Data structures for this synchronous call.
    let (array, schema) = unsafe {
        (
            FFI_ArrowArray::from_raw(array_address as *mut FFI_ArrowArray),
            FFI_ArrowSchema::from_raw(schema_address as *mut FFI_ArrowSchema),
        )
    };
    let field_id = u32::try_from(field_id)
        .map_err(|_| Error::input_error(format!("fieldId must be nonnegative: {field_id}")))?;
    let fragments = longs(env, &fragments)?
        .into_iter()
        .map(|id| {
            u32::try_from(id)
                .map_err(|_| Error::input_error(format!("fragmentId must fit u32: {id}")))
        })
        .collect::<Result<Vec<_>>>()?;
    let data_type = DataType::try_from(&schema)?;
    if !matches!(data_type, DataType::Struct(_)) {
        return Err(Error::input_error(
            "descriptions must be an Arrow struct".into(),
        ));
    }
    // SAFETY: the imported schema describes the exported array.
    let descriptions = StructArray::from(unsafe { from_ffi_and_data_type(array, data_type) }?);
    let dataset = clone_dataset(env, &object)?;
    let files = block_on(
        dataset
            .inner
            .open_blob_files(field_id, &fragments, &descriptions),
    )?;
    transform_vec(
        env,
        files
            .into_iter()
            .map(|file| file.map(BlockingBlobFile::from))
            .collect(),
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_BlobReads_readFilesNative<'local>(
    mut env: JNIEnv<'local>,
    _class: JObject,
    files: JObject,
    offsets: JLongArray,
    lengths: JLongArray,
    options: JObject,
) -> JObject<'local> {
    ok_or_throw!(env, read_files(&mut env, files, offsets, lengths, options))
}

fn read_files<'local>(
    env: &mut JNIEnv<'local>,
    files: JObject,
    offsets: JLongArray,
    lengths: JLongArray,
    options: JObject,
) -> Result<JObject<'local>> {
    let options = Options::from_java(env, &options)?;
    let ranges = match (offsets.is_null(), lengths.is_null()) {
        (true, true) => None,
        (false, false) => {
            let offsets = longs(env, &offsets)?;
            let lengths = longs(env, &lengths)?;
            if offsets.len() != lengths.len() {
                return Err(Error::input_error(
                    "offset and length counts must match".into(),
                ));
            }
            Some(
                offsets
                    .into_iter()
                    .zip(lengths)
                    .map(|(offset, length)| {
                        let offset = u64::try_from(offset)
                            .map_err(|_| Error::input_error("offset must be nonnegative".into()))?;
                        let length = u64::try_from(length)
                            .map_err(|_| Error::input_error("length must be nonnegative".into()))?;
                        Ok(BlobReadRange::new(offset, length))
                    })
                    .collect::<Result<Vec<_>>>()?,
            )
        }
        _ => {
            return Err(Error::input_error(
                "offsets and lengths must both be present".into(),
            ));
        }
    };
    let list = env.get_list(&files)?;
    let mut iterator = list.iter(env)?;
    let mut handles = Vec::with_capacity(list.size(env)? as usize);
    while let Some(object) = iterator.next(env)? {
        let object = env.auto_local(object);
        handles.push(if object.is_null() {
            None
        } else {
            // Clone under the short field guard; duplicate handles never acquire two guards.
            // Keep the Java monitor until the Rust guard drops so close cannot take its box.
            let _monitor = env.lock_obj(&object)?;
            let handle =
                unsafe { env.get_rust_field::<_, _, BlockingBlobFile>(&object, NATIVE_BLOB) }?;
            Some(Arc::clone(&handle.inner))
        });
    }
    let mut builder = if let Some(ranges) = ranges {
        if handles.len() != ranges.len() {
            return Err(Error::input_error(
                "handle and range counts must match".into(),
            ));
        }
        read_blob_file_ranges(handles.into_iter().zip(ranges))
    } else {
        read_blob_files(handles)
    }
    .with_max_result_size_bytes(MAX_JAVA_ARRAY_LENGTH)
    .preserve_order(options.preserve_order);
    if let Some(bytes) = options.buffer {
        builder = builder.with_io_buffer_size_bytes(bytes);
    }
    if let Some(count) = options.parallelism {
        builder = builder.with_io_parallelism(count);
    }
    into_java(env, block_on(builder.try_into_stream())?)
}

enum Selection {
    Ids,
    Addresses,
    Indices,
}

impl Selection {
    fn from_java(env: &mut JNIEnv, value: JString) -> Result<Self> {
        match value.extract(env)?.as_str() {
            "row_ids" => Ok(Self::Ids),
            "row_addresses" => Ok(Self::Addresses),
            "row_indices" => Ok(Self::Indices),
            value => Err(Error::input_error(format!(
                "Unknown row selection: {value}"
            ))),
        }
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeReadBlobs<'local>(
    mut env: JNIEnv<'local>,
    object: JObject,
    rows: JObject,
    column: JString,
    selection: JString,
    options: JObject,
) -> JObject<'local> {
    ok_or_throw!(
        env,
        read_rows(&mut env, object, rows, column, selection, options, false)
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeReadBlobRanges<'local>(
    mut env: JNIEnv<'local>,
    object: JObject,
    rows: JObject,
    column: JString,
    selection: JString,
    options: JObject,
) -> JObject<'local> {
    ok_or_throw!(
        env,
        read_rows(&mut env, object, rows, column, selection, options, true)
    )
}

fn read_rows<'local>(
    env: &mut JNIEnv<'local>,
    object: JObject,
    rows: JObject,
    column: JString,
    selection: JString,
    options: JObject,
    is_range: bool,
) -> Result<JObject<'local>> {
    let dataset = Arc::new(clone_dataset(env, &object)?.inner);
    let selection = Selection::from_java(env, selection)?;
    let options = Options::from_java(env, &options)?;
    let column: String = column.extract(env)?;
    let stream = if is_range {
        let list = env.get_list(&rows)?;
        let mut iterator = list.iter(env)?;
        let mut requests = Vec::with_capacity(list.size(env)? as usize);
        while let Some(object) = iterator.next(env)? {
            let object = env.auto_local(object);
            let row = match selection {
                Selection::Addresses => env.get_u64_bits_from_method(&object, "getRow")?,
                Selection::Ids | Selection::Indices => {
                    env.get_u64_from_method(&object, "getRow")?
                }
            };
            let offset = env.call_method(&object, "getOffset", "()J", &[])?.j()?;
            let length = env.call_method(&object, "getLength", "()J", &[])?.j()?;
            let offset = u64::try_from(offset)
                .map_err(|_| Error::input_error("offset must be nonnegative".into()))?;
            let length = u64::try_from(length)
                .map_err(|_| Error::input_error("length must be nonnegative".into()))?;
            requests.push(BlobRangeRequest::new(row, offset, length));
        }
        let builder = dataset
            .read_blob_ranges(column)?
            .with_max_result_size_bytes(MAX_JAVA_ARRAY_LENGTH);
        let mut builder = match selection {
            Selection::Ids => builder.with_row_ids(requests),
            Selection::Addresses => builder.with_row_addresses(requests),
            Selection::Indices => builder.with_row_indices(requests),
        }
        .preserve_order(options.preserve_order);
        if let Some(bytes) = options.buffer {
            builder = builder.with_io_buffer_size_bytes(bytes);
        }
        if let Some(count) = options.parallelism {
            builder = builder.with_io_parallelism(count);
        }
        block_on(builder.try_into_stream())?
            .map_ok(|value| ReadBlobFile {
                request_index: value.request_index,
                data: value.data,
            })
            .boxed()
    } else {
        let rows = env
            .get_longs(&rows)?
            .into_iter()
            .map(|row| row as u64)
            .collect::<Vec<_>>();
        let builder = dataset
            .read_blobs(column)?
            .with_max_result_size_bytes(MAX_JAVA_ARRAY_LENGTH);
        let mut builder = match selection {
            Selection::Ids => builder.with_row_ids(rows),
            Selection::Addresses => builder.with_row_addresses(rows),
            Selection::Indices => builder.with_row_indices(rows),
        }
        .preserve_order(options.preserve_order);
        if let Some(bytes) = options.buffer {
            builder = builder.with_io_buffer_size_bytes(bytes);
        }
        if let Some(count) = options.parallelism {
            builder = builder.with_io_parallelism(count);
        }
        block_on(builder.try_into_indexed_stream())?
    };
    into_java(env, stream)
}

fn stream_state(env: &mut JNIEnv, object: &JObject) -> Result<Option<Arc<NativeStream>>> {
    // get_rust_field releases the Java monitor before returning its Rust mutex guard.
    // Hold an outer monitor until that guard drops; take_rust_field must never race it.
    let _monitor = env.lock_obj(object)?;
    if env.get_field(object, STREAM_FIELD, "J")?.j()? == 0 {
        return Ok(None);
    }
    // SAFETY: the field is initialized by into_java. Clone before waiting so close/cancel
    // never contend on a mutex held by a consumer performing backend I/O.
    let state = unsafe { env.get_rust_field::<_, _, Arc<NativeStream>>(object, STREAM_FIELD) }?;
    Ok(Some(Arc::clone(&state)))
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_BlobReadStream_nextNative<'local>(
    mut env: JNIEnv<'local>,
    object: JObject,
) -> JObject<'local> {
    ok_or_throw!(env, next(&mut env, object))
}

fn next<'local>(env: &mut JNIEnv<'local>, object: JObject) -> Result<JObject<'local>> {
    let Some(state) = stream_state(env, &object)? else {
        return Ok(JObject::null());
    };
    let result = block_on(async {
        tokio::select! {
            biased;
            _ = state.cancelled.cancelled() => None,
            result = async { state.stream.lock().await.try_next().await } => Some(result),
        }
    });
    let Some(result) = result else {
        return Ok(JObject::null());
    };
    let Some(result) = result? else {
        return Ok(JObject::null());
    };
    let data = match result.data {
        Some(data) => {
            i32::try_from(data.len()).map_err(|_| {
                Error::input_error(format!(
                    "Blob result has {} bytes, exceeding Java array limits",
                    data.len()
                ))
            })?;
            JObject::from(env.byte_array_from_slice(&data)?)
        }
        None => JObject::null(),
    };
    Ok(env.new_object(
        "org/lance/BlobReadResult",
        "(J[B)V",
        &[
            JValue::Long(result.request_index as jlong),
            JValue::Object(&data),
        ],
    )?)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_BlobReadStream_cancelNative(
    mut env: JNIEnv,
    object: JObject,
) {
    let result = stream_state(&mut env, &object).map(|state| {
        if let Some(state) = state {
            state.cancelled.cancel();
        }
    });
    ok_or_throw_without_return!(env, result);
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_BlobReadStream_closeNative(mut env: JNIEnv, object: JObject) {
    // SAFETY: Java's close CAS gives this method exclusive ownership of field removal.
    let result = unsafe { env.take_rust_field::<_, _, Arc<NativeStream>>(object, STREAM_FIELD) };
    match result {
        Ok(state) => state.cancelled.cancel(),
        Err(error) => Error::from(error).throw(&mut env),
    }
}
