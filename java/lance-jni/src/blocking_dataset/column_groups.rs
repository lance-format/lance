// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::{BlockingDataset, NATIVE_DATASET, clone_dataset};
use crate::block_on;
use crate::error::{Error, Result};
use crate::ffi::JNIEnvExt;
use crate::index::{int_list, u32_to_jint, u64_to_jlong};
use crate::traits::{FromJString, IntoJava, export_vec};
use jni::JNIEnv;
use jni::objects::{JObject, JString, JValue};
use jni::sys::jint;
use lance::dataset::{
    ColumnGroupInfo, ColumnGroupKey, ColumnGroupSpec, ColumnGroupWriteMode, CreateColumnGroupSpec,
    RegroupColumnGroupsRequest, RegroupGroup,
};

pub(crate) fn column_group_specs_from_java(
    env: &mut JNIEnv,
    specs_obj: &JObject,
) -> Result<Vec<ColumnGroupSpec>> {
    let list = env.get_list(specs_obj)?;
    let mut specs = Vec::new();
    let mut iterator = list.iter(env)?;
    while let Some(item) = iterator.next(env)? {
        let name = env.get_string_from_method(&item, "getName")?;
        let version = env.get_string_from_method(&item, "getVersion")?;
        let columns_obj = env
            .call_method(&item, "getColumns", "()Ljava/util/List;", &[])?
            .l()?;
        let columns = env.get_strings(&columns_obj)?;
        let mode_obj = env
            .call_method(&item, "getMode", "()Lorg/lance/ColumnGroupWriteMode;", &[])?
            .l()?;
        let mode_value = env.get_string_from_method(&mode_obj, "toRustString")?;
        let base_id = env.get_optional_from_method(&item, "getBaseId", |env, value| {
            env.get_u32_bits_from_method(&value, "intValue")
        })?;
        specs.push(ColumnGroupSpec {
            key: ColumnGroupKey { name, version },
            mode: parse_column_group_write_mode(&mode_value)?,
            columns,
            base_id,
        });
    }
    Ok(specs)
}

fn parse_column_group_write_mode(value: &str) -> Result<ColumnGroupWriteMode> {
    match value {
        "new_generation" => Ok(ColumnGroupWriteMode::NewGeneration),
        "append" => Ok(ColumnGroupWriteMode::Append),
        "ensure" => Ok(ColumnGroupWriteMode::Ensure),
        other => Err(Error::input_error(format!(
            "unknown column group mode `{other}`; expected new_generation, append, or ensure"
        ))),
    }
}

/// Extract the explicit column-group layout specs of a grouped create/overwrite.
pub(crate) fn create_column_group_specs_from_java(
    env: &mut JNIEnv,
    specs_obj: &JObject,
) -> Result<Vec<CreateColumnGroupSpec>> {
    let list = env.get_list(specs_obj)?;
    let mut specs = Vec::new();
    let mut iterator = list.iter(env)?;
    while let Some(item) = iterator.next(env)? {
        let columns_obj = env
            .call_method(&item, "getColumns", "()Ljava/util/List;", &[])?
            .l()?;
        let columns = env.get_strings(&columns_obj)?;
        let name = env.get_optional_string_from_method(&item, "getName")?;
        let version = env.get_optional_string_from_method(&item, "getVersion")?;
        let base_id = env.get_optional_from_method(&item, "getBaseId", |env, value| {
            env.get_u32_bits_from_method(&value, "intValue")
        })?;
        specs.push(CreateColumnGroupSpec {
            name,
            version,
            columns,
            base_id,
        });
    }
    Ok(specs)
}

fn optional_of_nullable<'a>(env: &mut JNIEnv<'a>, value: JObject<'a>) -> Result<JObject<'a>> {
    Ok(env
        .call_static_method(
            "java/util/Optional",
            "ofNullable",
            "(Ljava/lang/Object;)Ljava/util/Optional;",
            &[JValue::Object(&value)],
        )?
        .l()?)
}

impl IntoJava for &ColumnGroupInfo {
    fn into_java<'a>(self, env: &mut JNIEnv<'a>) -> Result<JObject<'a>> {
        let name_obj: JObject = match self.name.as_ref() {
            Some(name) => env.new_string(name)?.into(),
            None => JObject::null(),
        };
        let name = optional_of_nullable(env, name_obj)?;
        let version_obj: JObject = match self.version.as_ref() {
            Some(version) => env.new_string(version)?.into(),
            None => JObject::null(),
        };
        let version = optional_of_nullable(env, version_obj)?;
        let base_obj: JObject = match self.base_id {
            Some(id) => env.new_object(
                "java/lang/Integer",
                "(I)V",
                // Base IDs cross the JNI boundary as raw unsigned 32-bit bits
                // (see `BasePath.getId()` and `get_u32_bits_from_method`), so
                // keep values above i32::MAX instead of rejecting them.
                &[JValue::Int(id as i32)],
            )?,
            None => JObject::null(),
        };
        let base_id = optional_of_nullable(env, base_obj)?;
        let group_id = u32_to_jint("groupId", self.group_id)?;
        let field_ids = int_list(env, self.field_ids.iter().copied())?;
        let field_names = export_vec(env, &self.field_names)?;
        let manifest_path = env.new_string(&self.manifest_path)?;
        let size_obj: JObject = match self.manifest_size {
            Some(size) => env.new_object(
                "java/lang/Long",
                "(J)V",
                &[JValue::Long(u64_to_jlong("manifestSize", size)?)],
            )?,
            None => JObject::null(),
        };
        let manifest_size = optional_of_nullable(env, size_obj)?;
        Ok(env.new_object(
            "org/lance/ColumnGroupInfo",
            "(Ljava/util/Optional;Ljava/util/Optional;Ljava/util/Optional;ILjava/util/List;Ljava/util/List;Ljava/lang/String;Ljava/util/Optional;)V",
            &[
                JValue::Object(&name),
                JValue::Object(&version),
                JValue::Object(&base_id),
                JValue::Int(group_id),
                JValue::Object(&field_ids),
                JValue::Object(&field_names),
                JValue::Object(&manifest_path),
                JValue::Object(&manifest_size),
            ],
        )?)
    }
}

fn usize_to_jint(field: &str, value: usize) -> Result<jint> {
    i32::try_from(value).map_err(|_| {
        Error::runtime_error(format!(
            "Cannot convert regroup metric {field}={value} to Java int"
        ))
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeListColumnGroups<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
) -> JObject<'local> {
    ok_or_throw!(env, inner_list_column_groups(&mut env, java_dataset))
}

fn inner_list_column_groups<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
) -> Result<JObject<'local>> {
    let dataset = clone_dataset(env, &java_dataset)?;
    let groups = dataset.inner.list_column_groups()?;
    export_vec(env, &groups)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeDropColumnGroup(
    mut env: JNIEnv,
    java_dataset: JObject,
    name: JString,
    version: JString,
) {
    ok_or_throw_without_return!(
        env,
        inner_drop_column_group(&mut env, java_dataset, name, version)
    )
}

fn inner_drop_column_group(
    env: &mut JNIEnv,
    java_dataset: JObject,
    name: JString,
    version: JString,
) -> Result<()> {
    let name = name.extract(env)?;
    let version = version.extract(env)?;
    let mut dataset_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
    block_on(dataset_guard.inner.drop_column_group(&name, &version))?;
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeNameColumnGroup(
    mut env: JNIEnv,
    java_dataset: JObject,
    group_id: jint,
    name: JString,
    version: JString,
) {
    ok_or_throw_without_return!(
        env,
        inner_name_column_group(&mut env, java_dataset, group_id, name, version)
    )
}

fn inner_name_column_group(
    env: &mut JNIEnv,
    java_dataset: JObject,
    group_id: jint,
    name: JString,
    version: JString,
) -> Result<()> {
    let name = name.extract(env)?;
    let version = version.extract(env)?;
    let mut dataset_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
    block_on(
        dataset_guard
            .inner
            .name_column_group(group_id as u32, &name, &version),
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeMoveColumnGroup(
    mut env: JNIEnv,
    java_dataset: JObject,
    name: JString,
    version: JString,
    target_base: jint,
) {
    ok_or_throw_without_return!(
        env,
        inner_move_column_group(&mut env, java_dataset, name, version, target_base)
    )
}

fn inner_move_column_group(
    env: &mut JNIEnv,
    java_dataset: JObject,
    name: JString,
    version: JString,
    target_base: jint,
) -> Result<()> {
    let name = name.extract(env)?;
    let version = version.extract(env)?;
    let mut dataset_guard =
        unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
    block_on(
        dataset_guard
            .inner
            .move_column_group(&name, &version, target_base as u32),
    )?;
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeRegroupColumnGroups<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
    request: JObject,
) -> JObject<'local> {
    ok_or_throw!(
        env,
        inner_regroup_column_groups(&mut env, java_dataset, request)
    )
}

fn inner_regroup_column_groups<'local>(
    env: &mut JNIEnv<'local>,
    java_dataset: JObject,
    request_obj: JObject,
) -> Result<JObject<'local>> {
    let request = regroup_request_from_java(env, &request_obj)?;
    let metrics = {
        let mut dataset_guard =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(java_dataset, NATIVE_DATASET) }?;
        block_on(dataset_guard.inner.regroup_column_groups(request))?
    };
    let Some(metrics) = metrics else {
        return Ok(JObject::null());
    };
    Ok(env.new_object(
        "org/lance/RegroupMetrics",
        "(III)V",
        &[
            JValue::Int(usize_to_jint("fragments", metrics.fragments)?),
            JValue::Int(usize_to_jint("filesAdded", metrics.files_added)?),
            JValue::Int(usize_to_jint("filesRemoved", metrics.files_removed)?),
        ],
    )?)
}

fn regroup_request_from_java(
    env: &mut JNIEnv,
    request_obj: &JObject,
) -> Result<RegroupColumnGroupsRequest> {
    let source_list_obj = env
        .call_method(request_obj, "getSourceGroups", "()Ljava/util/List;", &[])?
        .l()?;
    let source_list = env.get_list(&source_list_obj)?;
    let mut source_groups = Vec::with_capacity(source_list.size(env)? as usize);
    let mut source_iter = source_list.iter(env)?;
    while let Some(item) = source_iter.next(env)? {
        let item = env.auto_local(item);
        source_groups.push(env.get_u32_bits_from_method(&item, "intValue")?);
    }

    let groups_obj = env
        .call_method(request_obj, "getGroups", "()Ljava/util/List;", &[])?
        .l()?;
    let groups_list = env.get_list(&groups_obj)?;
    let mut groups = Vec::with_capacity(groups_list.size(env)? as usize);
    let mut groups_iter = groups_list.iter(env)?;
    while let Some(item) = groups_iter.next(env)? {
        let item = env.auto_local(item);
        let columns_obj = env
            .call_method(&item, "getColumns", "()Ljava/util/List;", &[])?
            .l()?;
        let columns = env.get_strings(&columns_obj)?;
        let retain = env.get_optional_from_method(&item, "getRetain", |env, value| {
            env.get_u32_bits_from_method(&value, "intValue")
        })?;
        let name = env.get_optional_string_from_method(&item, "getName")?;
        let version = env.get_optional_string_from_method(&item, "getVersion")?;
        let base_id = env.get_optional_from_method(&item, "getBaseId", |env, value| {
            env.get_u32_bits_from_method(&value, "intValue")
        })?;
        let clear_base = env.get_boolean_from_method(&item, "isClearBase")?;
        groups.push(RegroupGroup {
            columns,
            retain,
            name,
            version,
            base_id,
            clear_base,
        });
    }
    Ok(RegroupColumnGroupsRequest {
        source_groups,
        groups,
    })
}
