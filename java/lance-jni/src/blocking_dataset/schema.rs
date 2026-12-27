// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::{BlockingDataset, NATIVE_DATASET};
use crate::arrow_compat::{
    prepare_new_columns_reader, reject_java_narrow_decimals_in_type, widen_batch_for_java,
};
use crate::block_on;
use crate::error::{Error, Result};
use crate::ffi::JNIEnvExt;
use crate::index_progress::take_pending_java_exception;
use arrow::array::{Array, RecordBatch, StructArray};
use arrow::ffi::{FFI_ArrowArray, FFI_ArrowSchema, from_ffi_and_data_type, to_ffi};
use arrow::ffi_stream::ArrowArrayStreamReader;
use arrow::ffi_stream::FFI_ArrowArrayStream;
use arrow_schema::{DataType, Schema as ArrowSchema};
use jni::JNIEnv;
use jni::objects::{JObject, JString, JValue};
use jni::sys::jlong;
use lance::dataset::{BatchUDF, ColumnAlteration, NewColumnTransform};
use std::sync::Arc;

//////////////////////////////
#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeDropColumns(
    mut env: JNIEnv,
    java_dataset: JObject,
    columns_obj: JObject, // List<String>
) {
    ok_or_throw_without_return!(env, inner_drop_columns(&mut env, java_dataset, columns_obj))
}

fn inner_drop_columns(
    env: &mut JNIEnv,
    java_dataset: JObject,
    columns_obj: JObject, // List<String>
) -> Result<()> {
    let columns: Vec<String> = env.get_strings(&columns_obj)?;
    let columns_slice: Vec<&str> = columns.iter().map(AsRef::as_ref).collect();
    let mut dataset_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
    block_on(dataset_guard.inner.drop_columns(&columns_slice))?;
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeAlterColumns(
    mut env: JNIEnv,
    java_dataset: JObject,
    column_alterations_obj: JObject, // List<ColumnAlteration>
    cast_schema_addr: jlong,
) {
    ok_or_throw_without_return!(
        env,
        inner_alter_columns(
            &mut env,
            java_dataset,
            column_alterations_obj,
            cast_schema_addr
        )
    )
}

fn create_column_alteration(
    env: &mut JNIEnv,
    column_alteration_jobj: JObject, // ColumnAlteration
) -> Result<(ColumnAlteration, bool)> {
    let path_obj = env
        .get_field(&column_alteration_jobj, "path", "Ljava/lang/String;")?
        .l()?;
    let path_jstring: JString = path_obj.into();
    let path: String = env.get_string(&path_jstring)?.into();

    let rename_obj = env
        .get_field(&column_alteration_jobj, "rename", "Ljava/util/Optional;")?
        .l()?;
    let rename = if env.call_method(&rename_obj, "isPresent", "()Z", &[])?.z()? {
        let jstring: JObject = env
            .call_method(rename_obj, "get", "()Ljava/lang/Object;", &[])?
            .l()?;
        let jstring: JString = jstring.into();
        let rename_str: String = env.get_string(&jstring)?.into(); // Intermediate variable
        Some(rename_str)
    } else {
        None
    };

    let nullable_obj = env
        .get_field(&column_alteration_jobj, "nullable", "Ljava/util/Optional;")?
        .l()?;
    let nullable = if env
        .call_method(&nullable_obj, "isPresent", "()Z", &[])?
        .z()?
    {
        let nullable_value = env
            .call_method(nullable_obj, "get", "()Ljava/lang/Object;", &[])?
            .l()?;
        Some(
            env.call_method(nullable_value, "booleanValue", "()Z", &[])?
                .z()?,
        )
    } else {
        None
    };

    // The cast target type (if any) is not read here: it is transferred separately through the
    // Arrow C Data Interface (see inner_alter_columns), because ArrowType#toString() does not
    // round-trip through DataType::from_str for parameterized types. This flag records whether a
    // cast was requested so the caller can attach the imported type in order.
    let data_type_obj = env
        .get_field(&column_alteration_jobj, "dataType", "Ljava/util/Optional;")?
        .l()?;
    let wants_cast = env
        .call_method(&data_type_obj, "isPresent", "()Z", &[])?
        .z()?;

    let alteration = ColumnAlteration {
        path,
        rename,
        nullable,
        data_type: None,
    };
    Ok((alteration, wants_cast))
}

fn inner_alter_columns(
    env: &mut JNIEnv,
    java_dataset: JObject,
    column_alterations_obj: JObject, // List<ColumnAlteration>
    cast_schema_addr: jlong,
) -> Result<()> {
    let list = env.get_list(&column_alterations_obj)?;
    let mut iter = list.iter(env)?;
    let mut column_alterations = Vec::new();
    let mut cast_flags = Vec::new();

    while let Some(elem) = iter.next(env)? {
        let (alteration, wants_cast) = create_column_alteration(env, elem)?;
        column_alterations.push(alteration);
        cast_flags.push(wants_cast);
    }

    // Cast target types arrive as one Arrow schema field per requested cast, in the same order
    // as the alterations that requested one.
    let cast_schema = unsafe { FFI_ArrowSchema::from_raw(cast_schema_addr as *mut _) };
    let cast_schema = ArrowSchema::try_from(&cast_schema)
        .map_err(|_| Error::input_error("ArrowSchema conversion error".to_string()))?;
    let mut cast_types = cast_schema.fields.iter().map(|f| f.data_type().clone());
    for (alteration, wants_cast) in column_alterations.iter_mut().zip(cast_flags) {
        if wants_cast {
            alteration.data_type = Some(cast_types.next().ok_or_else(|| {
                Error::input_error("Missing cast type for column alteration".to_string())
            })?);
        }
    }

    let mut dataset_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;

    block_on(dataset_guard.inner.alter_columns(&column_alterations))?;
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeAddColumnsBySqlExpressions(
    mut env: JNIEnv,
    java_dataset: JObject,
    sql_expressions: JObject, // SqlExpressions
    batch_size: JObject,      // Optional<Long>
) {
    ok_or_throw_without_return!(
        env,
        inner_add_columns_by_sql_expressions(&mut env, java_dataset, sql_expressions, batch_size)
    )
}

fn inner_add_columns_by_sql_expressions(
    env: &mut JNIEnv,
    java_dataset: JObject,
    sql_expressions: JObject, // SqlExpressions
    batch_size: JObject,      // Optional<Long>
) -> Result<()> {
    let rust_transform = sql_expressions_from_java(env, sql_expressions)?;
    let batch_size = batch_size_from_java(env, &batch_size)?;

    let mut dataset_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;

    block_on(
        dataset_guard
            .inner
            .add_columns(rust_transform, None, batch_size),
    )?;
    Ok(())
}

fn sql_expressions_from_java(
    env: &mut JNIEnv,
    sql_expressions: JObject, // SqlExpressions
) -> Result<NewColumnTransform> {
    let sql_expressions_obj = env
        .get_field(sql_expressions, "sqlExpressions", "Ljava/util/List;")?
        .l()?;

    let sql_expressions_obj_list = env.get_list(&sql_expressions_obj)?;
    let mut expressions: Vec<(String, String)> = Vec::new();
    let mut iterator = sql_expressions_obj_list.iter(env)?;

    while let Some(item) = iterator.next(env)? {
        let name = env
            .call_method(&item, "getName", "()Ljava/lang/String;", &[])?
            .l()?;
        let value = env
            .call_method(&item, "getExpression", "()Ljava/lang/String;", &[])?
            .l()?;
        let key_str: String = env.get_string(&JString::from(name))?.into();
        let value_str: String = env.get_string(&JString::from(value))?.into();
        expressions.push((key_str, value_str));
    }
    Ok(NewColumnTransform::SqlExpressions(expressions))
}

fn batch_size_from_java(env: &mut JNIEnv, batch_size: &JObject) -> Result<Option<u32>> {
    match env.get_long_opt(batch_size)? {
        Some(value) => Ok(Some(value.try_into().map_err(|_| {
            Error::input_error("Batch size conversion error".to_string())
        })?)),
        None => Ok(None),
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeAddColumnsBySqlExpressionsWithGroups(
    mut env: JNIEnv,
    java_dataset: JObject,
    sql_expressions: JObject, // SqlExpressions
    group_specs: JObject,     // List<ColumnGroupSpec>
    batch_size: JObject,      // Optional<Long>
) {
    ok_or_throw_without_return!(
        env,
        inner_add_columns_by_sql_expressions_with_groups(
            &mut env,
            java_dataset,
            sql_expressions,
            group_specs,
            batch_size
        )
    )
}

fn inner_add_columns_by_sql_expressions_with_groups(
    env: &mut JNIEnv,
    java_dataset: JObject,
    sql_expressions: JObject,
    group_specs: JObject,
    batch_size: JObject,
) -> Result<()> {
    let transform = sql_expressions_from_java(env, sql_expressions)?;
    let groups = super::column_groups::column_group_specs_from_java(env, &group_specs)?;
    let batch_size = batch_size_from_java(env, &batch_size)?;

    let mut dataset_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
    block_on(
        dataset_guard
            .inner
            .add_columns_with_group_specs(transform, None, batch_size, groups),
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeAddColumnsByReader(
    mut env: JNIEnv,
    java_dataset: JObject,
    arrow_array_stream_addr: jlong,
    batch_size: JObject, // Optional<Long>
    target_decimal_schema: JObject,
) {
    ok_or_throw_without_return!(
        env,
        inner_add_columns_by_reader(
            &mut env,
            java_dataset,
            arrow_array_stream_addr,
            batch_size,
            target_decimal_schema,
        )
    )
}

fn inner_add_columns_by_reader(
    env: &mut JNIEnv,
    java_dataset: JObject,
    arrow_array_stream_addr: jlong,
    batch_size: JObject, // Optional<Long>
    target_decimal_schema: JObject,
) -> Result<()> {
    let stream_ptr = arrow_array_stream_addr as *mut FFI_ArrowArrayStream;

    let reader = unsafe { ArrowArrayStreamReader::from_raw(stream_ptr) }?;
    let reader = prepare_new_columns_reader(env, reader, &target_decimal_schema, None)?;
    let transform = NewColumnTransform::Reader(reader);

    let batch_size = batch_size_from_java(env, &batch_size)?;

    let mut dataset_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;

    block_on(dataset_guard.inner.add_columns(transform, None, batch_size))?;

    Ok(())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeAddColumnsByBatchUdf(
    mut env: JNIEnv,
    java_dataset: JObject,
    bridge: JObject,           // BatchUdfBridge
    output_schema_addr: jlong, // Output schema pointer
    read_columns: JObject,     // Optional<List<String>>
    batch_size: JObject,       // Optional<Long>
) {
    ok_or_throw_without_return!(
        env,
        inner_add_columns_by_batch_udf(
            &mut env,
            java_dataset,
            bridge,
            output_schema_addr,
            read_columns,
            batch_size
        )
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeAddColumnsByReaderWithGroups(
    mut env: JNIEnv,
    java_dataset: JObject,
    arrow_array_stream_addr: jlong,
    group_specs: JObject, // List<ColumnGroupSpec>
    batch_size: JObject,  // Optional<Long>
) {
    ok_or_throw_without_return!(
        env,
        inner_add_columns_by_reader_with_groups(
            &mut env,
            java_dataset,
            arrow_array_stream_addr,
            group_specs,
            batch_size
        )
    )
}

/// Whether a UDF result can be stored under the declared schema. Field IDs are inferred from
/// the returned layout, so a mismatch would persist values under the wrong columns or write
/// data the declared field cannot read back. Nullable data for a non-nullable field and any
/// metadata difference (e.g. blob encoding) are mismatches.
fn output_layout_matches(returned: &DataType, declared: &ArrowSchema) -> bool {
    let DataType::Struct(fields) = returned else {
        return false;
    };
    fields.len() == declared.fields().len()
        && fields.iter().zip(declared.fields()).all(|(a, b)| {
            a.name() == b.name()
                && a.data_type() == b.data_type()
                && (!a.is_nullable() || b.is_nullable())
                && a.metadata() == b.metadata()
        })
}

fn inner_add_columns_by_batch_udf(
    env: &mut JNIEnv,
    java_dataset: JObject,
    bridge: JObject,
    output_schema_addr: jlong,
    read_columns: JObject,
    batch_size: JObject,
) -> Result<()> {
    let c_schema = unsafe { FFI_ArrowSchema::from_raw(output_schema_addr as *mut _) };
    let output_schema = ArrowSchema::try_from(&c_schema)
        .map_err(|_| Error::input_error("ArrowSchema conversion error".to_string()))?;
    let read_columns = env.get_strings_opt(&read_columns)?;
    let batch_size = match env.get_long_opt(&batch_size)? {
        Some(value) => Some(
            value
                .try_into()
                .map_err(|_| Error::input_error("Batch size conversion error".to_string()))?,
        ),
        None => None,
    };

    let jvm = env.get_java_vm()?;
    let bridge = env.new_global_ref(bridge)?;
    let declared_schema = output_schema.clone();

    let mapper = move |batch: &RecordBatch| -> lance_core::Result<RecordBatch> {
        let mut env = jvm.attach_current_thread().map_err(|e| {
            lance_core::Error::internal(format!("BatchUdf failed to attach JVM thread: {e}"))
        })?;
        let batch = widen_batch_for_java(batch.clone())
            .map_err(|e| lance_core::Error::internal(format!("BatchUdf export failed: {e}")))?;
        let data = StructArray::from(batch).into_data();
        let (mut in_array, mut in_schema) = to_ffi(&data)
            .map_err(|e| lance_core::Error::internal(format!("BatchUdf export failed: {e}")))?;
        let mut out_array = FFI_ArrowArray::empty();
        let mut out_schema = FFI_ArrowSchema::empty();

        let result = env.call_method(
            &bridge,
            "apply",
            "(JJJJ)V",
            &[
                JValue::Long(&mut in_array as *mut _ as jlong),
                JValue::Long(&mut in_schema as *mut _ as jlong),
                JValue::Long(&mut out_array as *mut _ as jlong),
                JValue::Long(&mut out_schema as *mut _ as jlong),
            ],
        );
        if let Err(e) = result {
            let detail = take_pending_java_exception(&mut env).unwrap_or_else(|| e.to_string());
            return Err(lance_core::Error::invalid_input(format!(
                "BatchUdf failed: {detail}"
            )));
        }

        let data_type = DataType::try_from(&out_schema)
            .map_err(|e| lance_core::Error::internal(format!("BatchUdf import failed: {e}")))?;
        reject_java_narrow_decimals_in_type(&data_type)
            .map_err(|e| lance_core::Error::invalid_input(e.to_string()))?;
        if !output_layout_matches(&data_type, &declared_schema) {
            return Err(lance_core::Error::invalid_input(format!(
                "BatchUdf returned {data_type:?}, which does not match the declared output \
                 schema {:?}",
                declared_schema.fields()
            )));
        }
        let array_data = unsafe { from_ffi_and_data_type(out_array, data_type) }
            .map_err(|e| lance_core::Error::internal(format!("BatchUdf import failed: {e}")))?;
        Ok(RecordBatch::from(StructArray::from(array_data)))
    };

    let transform = NewColumnTransform::BatchUDF(BatchUDF {
        mapper: Box::new(mapper),
        output_schema: Arc::new(output_schema),
        result_checkpoint: None,
    });

    // The UDF may re-enter this Dataset. Run on a clone so the native field guard is not held,
    // then publish the result.
    let mut working_dataset = {
        let dataset_guard =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(&java_dataset, NATIVE_DATASET) }?;
        dataset_guard.inner.clone()
    };
    block_on(working_dataset.add_columns(transform, read_columns, batch_size))?;
    let mut dataset_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDataset>(&java_dataset, NATIVE_DATASET) }?;
    dataset_guard.inner = working_dataset;
    Ok(())
}

fn inner_add_columns_by_reader_with_groups(
    env: &mut JNIEnv,
    java_dataset: JObject,
    arrow_array_stream_addr: jlong,
    group_specs: JObject,
    batch_size: JObject,
) -> Result<()> {
    let stream_ptr = arrow_array_stream_addr as *mut FFI_ArrowArrayStream;
    let reader = unsafe { ArrowArrayStreamReader::from_raw(stream_ptr) }?;
    // This binding has no narrowed-decimal target schema; still run the
    // reader through the shared preparation so Java narrow decimals are
    // rejected consistently with the other add-columns paths.
    let no_target_decimal_schema = JObject::null();
    let reader = prepare_new_columns_reader(env, reader, &no_target_decimal_schema, None)?;
    let transform = NewColumnTransform::Reader(reader);
    let groups = super::column_groups::column_group_specs_from_java(env, &group_specs)?;
    let batch_size = batch_size_from_java(env, &batch_size)?;

    let mut dataset_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
    block_on(
        dataset_guard
            .inner
            .add_columns_with_group_specs(transform, None, batch_size, groups),
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeAddColumnsBySchema(
    mut env: JNIEnv,
    java_dataset: JObject,
    schema_ptr: jlong, // Schema pointer
) {
    ok_or_throw_without_return!(
        env,
        inner_add_columns_by_schema(&mut env, java_dataset, schema_ptr)
    )
}

fn inner_add_columns_by_schema(
    env: &mut JNIEnv,
    java_dataset: JObject,
    schema_ptr: jlong,
) -> Result<()> {
    let c_schema = unsafe { FFI_ArrowSchema::from_raw(schema_ptr as *mut _) };

    let schema = ArrowSchema::try_from(&c_schema)
        .map_err(|_| Error::input_error("ArrowSchema conversion error".to_string()))?;

    let transform = NewColumnTransform::AllNulls(Arc::new(schema));
    let mut dataset_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;

    block_on(dataset_guard.inner.add_columns(transform, None, None))?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::output_layout_matches;
    use arrow_schema::{DataType, Field, Fields, Schema};
    use std::collections::HashMap;

    fn returned(fields: Vec<Field>) -> DataType {
        DataType::Struct(Fields::from(fields))
    }

    fn blob(field: Field) -> Field {
        field.with_metadata(HashMap::from([(
            "lance-encoding:blob".to_string(),
            "true".to_string(),
        )]))
    }

    #[test]
    fn accepts_identical_and_stricter_nullability() {
        let declared = Schema::new(vec![Field::new("a", DataType::Int32, true)]);
        assert!(output_layout_matches(
            &returned(vec![Field::new("a", DataType::Int32, true)]),
            &declared
        ));
        assert!(output_layout_matches(
            &returned(vec![Field::new("a", DataType::Int32, false)]),
            &declared
        ));
    }

    #[test]
    fn rejects_reordered_or_retyped_fields() {
        let declared = Schema::new(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Int32, true),
        ]);
        assert!(!output_layout_matches(
            &returned(vec![
                Field::new("b", DataType::Int32, true),
                Field::new("a", DataType::Int32, true),
            ]),
            &declared
        ));
        assert!(!output_layout_matches(
            &returned(vec![
                Field::new("a", DataType::Int64, true),
                Field::new("b", DataType::Int32, true),
            ]),
            &declared
        ));
    }

    #[test]
    fn rejects_nullable_result_for_required_field() {
        let declared = Schema::new(vec![Field::new("a", DataType::Int32, false)]);
        assert!(!output_layout_matches(
            &returned(vec![Field::new("a", DataType::Int32, true)]),
            &declared
        ));
    }

    #[test]
    fn rejects_metadata_mismatch() {
        let declared = Schema::new(vec![blob(Field::new("a", DataType::LargeBinary, true))]);
        assert!(!output_layout_matches(
            &returned(vec![Field::new("a", DataType::LargeBinary, true)]),
            &declared
        ));
        assert!(output_layout_matches(
            &returned(vec![blob(Field::new("a", DataType::LargeBinary, true))]),
            &declared
        ));
    }
}
