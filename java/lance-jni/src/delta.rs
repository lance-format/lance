// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::arrow_compat::widen_stream_for_java;
use crate::blocking_dataset::{BlockingDataset, NATIVE_DATASET};
use crate::error::{Error, Result};
use crate::ffi::JNIEnvExt;
use crate::transaction::{CommitMetadata, convert_to_java_transaction};
use crate::{RT, block_on};
use arrow::ffi_stream::FFI_ArrowArrayStream;
use chrono::{DateTime, Utc};
use jni::JNIEnv;
use jni::objects::{JObject, JValue};
use jni::sys::jlong;
use lance::dataset::delta::{DatasetDelta as RustDatasetDelta, DeltaScanOptions};
use lance::dataset::scanner::DatasetRecordBatchStream;
use lance::dataset::transaction::Transaction;
use lance_io::ffi::to_ffi_arrow_array_stream;

pub const NATIVE_DELTA: &str = "nativeDeltaHandle";

pub struct BlockingDatasetDelta {
    pub(crate) inner: RustDatasetDelta,
}

fn attach_native_delta<'local>(
    env: &mut JNIEnv<'local>,
    delta: BlockingDatasetDelta,
    java_dataset: &JObject<'local>,
) -> Result<JObject<'local>> {
    let j_delta = env.new_object("org/lance/delta/DatasetDelta", "()V", &[])?;

    unsafe { env.set_rust_field(&j_delta, NATIVE_DELTA, delta) }?;

    env.set_field(
        &j_delta,
        "dataset",
        "Lorg/lance/Dataset;",
        JValue::Object(java_dataset),
    )?;
    Ok(j_delta)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_delta_DatasetDeltaBuilder_nativeBuild<'local>(
    env: JNIEnv<'local>,
    _obj: JObject<'local>,
    java_dataset: JObject<'local>,
    compared_against_obj: JObject<'local>,
    begin_version_obj: JObject<'local>,
    end_version_obj: JObject<'local>,
) -> JObject<'local> {
    Java_org_lance_Dataset_nativeBuildDelta(
        env,
        java_dataset,
        compared_against_obj,
        begin_version_obj,
        end_version_obj,
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_delta_DatasetDeltaBuilder_nativeBuildWithDates<'local>(
    mut env: JNIEnv<'local>,
    _obj: JObject<'local>,
    java_dataset: JObject<'local>,
    compared_against_obj: JObject<'local>,
    begin_version_obj: JObject<'local>,
    end_version_obj: JObject<'local>,
    begin_date_obj: JObject<'local>,
    end_date_obj: JObject<'local>,
) -> JObject<'local> {
    ok_or_throw!(
        env,
        inner_native_build(
            &mut env,
            java_dataset,
            compared_against_obj,
            begin_version_obj,
            end_version_obj,
            Some((&begin_date_obj, &end_date_obj)),
            None,
        )
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_delta_DatasetDeltaBuilder_nativeBuildWithDateChecks<
    'local,
>(
    mut env: JNIEnv<'local>,
    _obj: JObject<'local>,
    java_dataset: JObject<'local>,
    compared_against_obj: JObject<'local>,
    begin_version_obj: JObject<'local>,
    end_version_obj: JObject<'local>,
    begin_date_obj: JObject<'local>,
    end_date_obj: JObject<'local>,
    expected_begin: JObject<'local>,
    expected_end: JObject<'local>,
) -> JObject<'local> {
    ok_or_throw!(
        env,
        inner_native_build(
            &mut env,
            java_dataset,
            compared_against_obj,
            begin_version_obj,
            end_version_obj,
            Some((&begin_date_obj, &end_date_obj)),
            Some((&expected_begin, &expected_end)),
        )
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeBuildDelta<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject<'local>,
    compared_against_obj: JObject<'local>,
    begin_version_obj: JObject<'local>,
    end_version_obj: JObject<'local>,
) -> JObject<'local> {
    ok_or_throw!(
        env,
        inner_native_build(
            &mut env,
            java_dataset,
            compared_against_obj,
            begin_version_obj,
            end_version_obj,
            None,
            None,
        )
    )
}

fn instant_parts_to_datetime(epoch_secs: i64, nanos: i32, field: &str) -> Result<DateTime<Utc>> {
    let nanos = u32::try_from(nanos).map_err(|_| {
        Error::input_error(format!(
            "{field} has invalid nanoseconds {nanos} (expected 0..1_000_000_000)"
        ))
    })?;
    if nanos >= 1_000_000_000 {
        return Err(Error::input_error(format!(
            "{field} has invalid nanoseconds {nanos} (expected 0..1_000_000_000)"
        )));
    }
    DateTime::from_timestamp(epoch_secs, nanos).ok_or_else(|| {
        Error::input_error(format!(
            "{field} ({epoch_secs}s, {nanos}ns) is outside the supported timestamp range"
        ))
    })
}

fn optional_instant_from_java(
    env: &mut JNIEnv,
    obj: &JObject,
    field: &str,
) -> Result<Option<DateTime<Utc>>> {
    env.get_optional(obj, |env, instant_obj| {
        let epoch_secs = env
            .call_method(&instant_obj, "getEpochSecond", "()J", &[])?
            .j()?;
        let nanos = env.call_method(&instant_obj, "getNano", "()I", &[])?.i()?;
        instant_parts_to_datetime(epoch_secs, nanos, field)
    })
}

fn inner_native_build<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject<'local>,
    compared_against_obj: JObject<'local>,
    begin_version_obj: JObject<'local>,
    end_version_obj: JObject<'local>,
    dates: Option<(&JObject<'local>, &JObject<'local>)>,
    expected: Option<(&JObject<'local>, &JObject<'local>)>,
) -> Result<JObject<'local>> {
    let compared_against = env.get_u64_bits_opt(&compared_against_obj)?;
    let begin_version = env.get_u64_bits_opt(&begin_version_obj)?;
    let end_version = env.get_u64_bits_opt(&end_version_obj)?;
    let (begin_date, end_date) = match dates {
        Some((begin, end)) => (
            optional_instant_from_java(env, begin, "beginDate")?,
            optional_instant_from_java(env, end, "endDate")?,
        ),
        None => (None, None),
    };
    let (expected_begin, expected_end) = match expected {
        Some((begin, end)) => (env.get_u64_bits_opt(begin)?, env.get_u64_bits_opt(end)?),
        None => (None, None),
    };

    let delta = {
        let dataset_guard =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(&java_dataset, NATIVE_DATASET)? };

        // Forward every field as set: `build` rejects conflicting or half-set
        // selections, which filtering here would hide.
        let mut builder = dataset_guard.inner.delta();
        if let Some(compared) = compared_against {
            builder = builder.compared_against_version(compared);
        }
        if let Some(begin) = begin_version {
            builder = builder.with_begin_version(begin);
        }
        if let Some(end) = end_version {
            builder = builder.with_end_version(end);
        }
        if let Some(version) = expected_begin {
            builder = builder.with_expected_begin_version(version);
        }
        if let Some(version) = expected_end {
            builder = builder.with_expected_end_version(version);
        }
        if let Some(begin) = begin_date {
            builder = builder.with_begin_date(begin);
        }
        if let Some(end) = end_date {
            builder = builder.with_end_date(end);
        }
        builder.build()?
    };

    let blocking_delta = BlockingDatasetDelta { inner: delta };
    attach_native_delta(env, blocking_delta, &java_dataset)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_delta_DatasetDelta_nativeListTransactions<'local>(
    mut env: JNIEnv<'local>,
    j_delta: JObject<'local>,
) -> JObject<'local> {
    ok_or_throw!(env, inner_list_transactions(&mut env, j_delta))
}

fn inner_list_transactions<'local>(
    env: &mut JNIEnv<'local>,
    j_delta: JObject<'local>,
) -> Result<JObject<'local>> {
    let txs: Vec<Transaction> = {
        let delta_guard =
            unsafe { env.get_rust_field::<_, _, BlockingDatasetDelta>(&j_delta, NATIVE_DELTA) }?;
        block_on(delta_guard.inner.list_transactions())?
    };

    let array_list = env.new_object("java/util/ArrayList", "()V", &[])?;
    for tx in txs.into_iter() {
        let jtx = convert_to_java_transaction(env, tx, CommitMetadata::default())?;
        env.call_method(
            &array_list,
            "add",
            "(Ljava/lang/Object;)Z",
            &[JValue::Object(&jtx)],
        )?;
    }
    Ok(array_list)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_delta_DatasetDelta_nativeGetInsertedRows<'local>(
    mut env: JNIEnv<'local>,
    j_delta: JObject<'local>,
    stream_addr: jlong,
    options: JObject<'local>,
) {
    ok_or_throw_without_return!(
        env,
        inner_get_inserted_rows(&mut env, j_delta, stream_addr, options)
    )
}

fn delta_scan_options_from_java(
    env: &mut JNIEnv,
    java_options: &JObject,
) -> Result<DeltaScanOptions> {
    let mut options = DeltaScanOptions::default();
    if let Some(columns) =
        env.get_optional_from_method(java_options, "getColumns", |env, list| {
            env.get_strings(&list)
        })?
    {
        options = options.with_columns(columns);
    }
    Ok(options)
}

fn inner_get_inserted_rows<'local>(
    env: &mut JNIEnv,
    j_delta: JObject<'local>,
    stream_addr: jlong,
    java_options: JObject<'local>,
) -> Result<()> {
    let options = delta_scan_options_from_java(env, &java_options)?;
    let delta_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDatasetDelta>(&j_delta, NATIVE_DELTA) }?;

    let stream = block_on(delta_guard.inner.get_inserted_rows_with_options(&options))?;
    export_row_stream(stream_addr, stream)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_delta_DatasetDelta_nativeGetUpdatedRows<'local>(
    mut env: JNIEnv<'local>,
    j_delta: JObject<'local>,
    stream_addr: jlong,
    options: JObject<'local>,
) {
    ok_or_throw_without_return!(
        env,
        inner_get_updated_rows(&mut env, j_delta, stream_addr, options)
    )
}

fn inner_get_updated_rows<'local>(
    env: &mut JNIEnv,
    j_delta: JObject<'local>,
    stream_addr: jlong,
    java_options: JObject<'local>,
) -> Result<()> {
    let options = delta_scan_options_from_java(env, &java_options)?;
    let delta_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDatasetDelta>(&j_delta, NATIVE_DELTA) }?;

    let stream = block_on(delta_guard.inner.get_updated_rows_with_options(&options))?;
    export_row_stream(stream_addr, stream)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_delta_DatasetDelta_nativeGetUpsertedRows<'local>(
    mut env: JNIEnv<'local>,
    j_delta: JObject<'local>,
    stream_addr: jlong,
    options: JObject<'local>,
) {
    ok_or_throw_without_return!(
        env,
        inner_get_upserted_rows(&mut env, j_delta, stream_addr, options)
    )
}

fn inner_get_upserted_rows<'local>(
    env: &mut JNIEnv,
    j_delta: JObject<'local>,
    stream_addr: jlong,
    java_options: JObject<'local>,
) -> Result<()> {
    let options = delta_scan_options_from_java(env, &java_options)?;
    let delta_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDatasetDelta>(&j_delta, NATIVE_DELTA) }?;

    let stream = block_on(delta_guard.inner.get_upserted_rows_with_options(&options))?;
    export_row_stream(stream_addr, stream)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_delta_DatasetDelta_nativeGetDeletedRowIds<'local>(
    mut env: JNIEnv<'local>,
    j_delta: JObject<'local>,
    stream_addr: jlong,
) {
    ok_or_throw_without_return!(
        env,
        inner_get_deleted_row_ids(&mut env, j_delta, stream_addr)
    )
}

fn inner_get_deleted_row_ids<'local>(
    env: &mut JNIEnv,
    j_delta: JObject<'local>,
    stream_addr: jlong,
) -> Result<()> {
    let delta_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDatasetDelta>(&j_delta, NATIVE_DELTA) }?;

    let stream = block_on(delta_guard.inner.get_deleted_row_ids())?;
    export_row_stream(stream_addr, stream)
}

fn export_row_stream(stream_addr: jlong, stream: DatasetRecordBatchStream) -> Result<()> {
    let ffi_stream = to_ffi_arrow_array_stream(widen_stream_for_java(stream), RT.handle().clone())?;

    unsafe { std::ptr::write_unaligned(stream_addr as *mut FFI_ArrowArrayStream, ffi_stream) }
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_delta_DatasetDelta_releaseNativeDelta(
    mut env: JNIEnv,
    obj: JObject,
    handle: jlong,
) {
    ok_or_throw_without_return!(env, inner_release_native_delta(&mut env, obj, handle));
}

fn inner_release_native_delta(env: &mut JNIEnv, obj: JObject, _handle: jlong) -> Result<()> {
    let _: BlockingDatasetDelta = unsafe { env.take_rust_field(obj, NATIVE_DELTA) }?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::instant_parts_to_datetime;
    use chrono::{DateTime, Utc};
    use rstest::rstest;

    #[rstest]
    #[case(1_700_000_000, 123_456_789)]
    #[case(0, 0)]
    #[case(0, 1)]
    #[case(-1, 500_000_000)]
    #[case(-1, 999_999_999)]
    #[case(
        DateTime::<Utc>::MIN_UTC.timestamp(),
        DateTime::<Utc>::MIN_UTC.timestamp_subsec_nanos() as i32
    )]
    #[case(
        DateTime::<Utc>::MAX_UTC.timestamp(),
        DateTime::<Utc>::MAX_UTC.timestamp_subsec_nanos() as i32
    )]
    fn test_instant_parts_to_datetime_valid(#[case] secs: i64, #[case] nanos: i32) {
        let dt = instant_parts_to_datetime(secs, nanos, "beginDate").unwrap();
        assert_eq!(dt.timestamp(), secs);
        assert_eq!(dt.timestamp_subsec_nanos(), nanos as u32);
    }

    #[rstest]
    #[case(-31_557_014_167_219_200, 0)] // Java Instant.MIN
    #[case(31_556_889_864_403_199, 999_999_999)] // Java Instant.MAX
    #[case(i64::MIN, 0)]
    #[case(i64::MAX, 999_999_999)]
    #[case(0, -1)]
    #[case(0, 1_000_000_000)]
    #[case(0, 1_500_000_000)]
    fn test_instant_parts_to_datetime_rejects_invalid(#[case] secs: i64, #[case] nanos: i32) {
        let err = instant_parts_to_datetime(secs, nanos, "beginDate").unwrap_err();
        let message = err.to_string();
        assert!(
            message.starts_with("java/lang/IllegalArgumentException: "),
            "expected IllegalArgumentException, got: {message}"
        );
        assert!(
            message.contains("beginDate"),
            "expected field name in error message, got: {message}"
        );
    }
}
