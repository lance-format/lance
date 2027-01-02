// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;

use jni::JNIEnv;
use jni::objects::{JIntArray, JLongArray, JMap, JObject, JString, JValue, JValueGen, TypeArray};

use crate::error::Result;

pub trait FromJObject<T> {
    fn extract(&self) -> Result<T>;
}

pub trait FromJObjectWithEnv<T> {
    fn extract_object(&self, env: &mut JNIEnv<'_>) -> Result<T>;
}

/// Convert a Rust type into a Java Object.
pub trait IntoJava {
    fn into_java<'a>(self, env: &mut JNIEnv<'a>) -> Result<JObject<'a>>;
}

impl FromJObject<i32> for JObject<'_> {
    fn extract(&self) -> Result<i32> {
        let res = JValue::from(self).i()?;
        Ok(res)
    }
}

impl FromJObject<i64> for JObject<'_> {
    fn extract(&self) -> Result<i64> {
        let res = JValue::from(self).j()?;
        Ok(res)
    }
}

impl FromJObject<f32> for JObject<'_> {
    fn extract(&self) -> Result<f32> {
        let res = JValue::from(self).f()?;
        Ok(res)
    }
}

impl FromJObject<f64> for JObject<'_> {
    fn extract(&self) -> Result<f64> {
        let res = JValue::from(self).d()?;
        Ok(res)
    }
}

pub trait FromJString {
    fn extract(&self, env: &mut JNIEnv) -> Result<String>;
}

impl FromJString for JString<'_> {
    fn extract(&self, env: &mut JNIEnv) -> Result<String> {
        Ok(env.get_string(self)?.into())
    }
}

pub trait JMapExt {
    #[allow(dead_code)]
    fn get_string(&self, env: &mut JNIEnv, key: &str) -> Result<Option<String>>;

    #[allow(dead_code)]
    fn get_i32(&self, env: &mut JNIEnv, key: &str) -> Result<Option<i32>>;

    #[allow(dead_code)]
    fn get_i64(&self, env: &mut JNIEnv, key: &str) -> Result<Option<i64>>;

    #[allow(dead_code)]
    fn get_f32(&self, env: &mut JNIEnv, key: &str) -> Result<Option<f32>>;

    #[allow(dead_code)]
    fn get_f64(&self, env: &mut JNIEnv, key: &str) -> Result<Option<f64>>;
}

fn get_map_value<T>(env: &mut JNIEnv, map: &JMap, key: &str) -> Result<Option<T>>
where
    for<'a> JObject<'a>: FromJObject<T>,
{
    let key_obj: JObject = env.new_string(key)?.into();
    if let Some(value) = map.get(env, &key_obj)? {
        if value.is_null() {
            Ok(None)
        } else {
            Ok(Some(value.extract()?))
        }
    } else {
        Ok(None)
    }
}

impl JMapExt for JMap<'_, '_, '_> {
    fn get_string(&self, env: &mut JNIEnv, key: &str) -> Result<Option<String>> {
        let key_obj: JObject = env.new_string(key)?.into();
        if let Some(value) = self.get(env, &key_obj)? {
            let value_str: JString = value.into();
            Ok(Some(value_str.extract(env)?))
        } else {
            Ok(None)
        }
    }

    fn get_i32(&self, env: &mut JNIEnv, key: &str) -> Result<Option<i32>> {
        get_map_value(env, self, key)
    }

    fn get_i64(&self, env: &mut JNIEnv, key: &str) -> Result<Option<i64>> {
        get_map_value(env, self, key)
    }

    fn get_f32(&self, env: &mut JNIEnv, key: &str) -> Result<Option<f32>> {
        get_map_value(env, self, key)
    }

    fn get_f64(&self, env: &mut JNIEnv, key: &str) -> Result<Option<f64>> {
        get_map_value(env, self, key)
    }
}

pub fn export_vec<'a, T: IntoJava>(
    env: &mut JNIEnv<'a>,
    items: impl IntoIterator<Item = T>,
) -> Result<JObject<'a>> {
    use jni::objects::JMethodID;
    use jni::signature::{Primitive, ReturnType};
    use std::sync::OnceLock;
    let items = items.into_iter();
    let capacity = i32::try_from(items.size_hint().0)
        .map_err(|_| crate::error::Error::runtime_error("List exceeds Java capacity".into()))?;
    let list = cached_object!(env, "java/util/ArrayList", "(I)V", &[JValue::Int(capacity)])?;
    static ADD: OnceLock<JMethodID> = OnceLock::new();
    let add = match ADD.get() {
        Some(id) => id,
        None => {
            let id = env.get_method_id("java/util/ArrayList", "add", "(Ljava/lang/Object;)Z")?;
            ADD.get_or_init(|| id)
        }
    };
    for item in items {
        // Release all temporary references, including nested collections, after insertion.
        env.with_local_frame(16, |env| -> Result<()> {
            let obj = item.into_java(env)?;
            // SAFETY: ArrayList is a bootstrap class. add takes one Object and returns boolean.
            unsafe {
                env.call_method_unchecked(
                    &list,
                    *add,
                    ReturnType::Primitive(Primitive::Boolean),
                    &[JValue::Object(&obj).as_jni()],
                )?;
            }
            Ok(())
        })?;
    }
    Ok(list)
}

pub fn import_vec_to_rust<T, F>(
    env: &mut JNIEnv<'_>,
    obj: &JObject<'_>,
    mut extractor: F,
) -> Result<Vec<T>>
where
    F: FnMut(&mut JNIEnv<'_>, JObject<'_>) -> Result<T>,
{
    use jni::objects::JMethodID;
    use jni::signature::{Primitive, ReturnType};
    use std::sync::OnceLock;

    if obj.is_null() {
        return Ok(Vec::new());
    }
    if !env.is_instance_of(obj, "java/util/List")? {
        return Err(crate::Error::input_error("Expected a Java List".into()));
    }
    static METHODS: OnceLock<(JMethodID, JMethodID)> = OnceLock::new();
    let (size, get) = match METHODS.get() {
        Some(methods) => methods,
        None => {
            let size = env.get_method_id("java/util/List", "size", "()I")?;
            let get = env.get_method_id("java/util/List", "get", "(I)Ljava/lang/Object;")?;
            METHODS.get_or_init(|| (size, get))
        }
    };
    // SAFETY: java.util.List is a bootstrap interface. The checked receiver
    // implements size()I and get(I)Ljava/lang/Object; for the lifetime of this call.
    let size = unsafe {
        env.call_method_unchecked(obj, *size, ReturnType::Primitive(Primitive::Int), &[])?
            .i()?
    };
    let len = usize::try_from(size)
        .map_err(|_| crate::Error::input_error("Negative list size".into()))?;
    let mut result = Vec::with_capacity(len);
    for i in 0..size {
        // Keep only the extracted Rust value, including for nested lists.
        let value = env.with_local_frame(16, |env| {
            // SAFETY: same checked List receiver, with one int argument.
            let item = unsafe {
                env.call_method_unchecked(
                    obj,
                    *get,
                    ReturnType::Object,
                    &[JValue::Int(i).as_jni()],
                )?
                .l()?
            };
            extractor(env, item)
        })?;
        result.push(value);
    }
    Ok(result)
}

pub fn import_vec_from_method<T, F>(
    env: &mut JNIEnv<'_>,
    java_obj: &JObject<'_>,
    method_name: &str,
    extractor: F,
) -> Result<Vec<T>>
where
    F: FnMut(&mut JNIEnv<'_>, JObject<'_>) -> Result<T>,
{
    let list_obj = env
        .call_method(java_obj, method_name, "()Ljava/util/List;", &[])?
        .l()?;

    import_vec_to_rust(env, &list_obj, extractor)
}

// Bound each JNI scratch array to 64 KiB of ints or 128 KiB of longs.
pub(crate) const NUMERIC_BATCH_SIZE: usize = 16_384;
pub(crate) const JNI_COLLECTIONS: &str = "org/lance/JniCollections";

/// Bind both Java descriptors to the primitive array type used for region copies.
pub(crate) trait NumericElement: TypeArray + Default + 'static {
    const UNBOX: (&'static str, &'static str);
    const BOX: (&'static str, &'static str);
}

impl NumericElement for i32 {
    const UNBOX: (&'static str, &'static str) = ("unboxInts", "(Ljava/util/Iterator;[IIZ)Z");
    const BOX: (&'static str, &'static str) = ("boxInts", "(Ljava/util/List;[II)V");
}

impl NumericElement for i64 {
    const UNBOX: (&'static str, &'static str) = ("unboxLongs", "(Ljava/util/Iterator;[JIZ)Z");
    const BOX: (&'static str, &'static str) = ("boxLongs", "(Ljava/util/List;[JI)V");
}

pub struct JLance<T>(pub T);

impl IntoJava for JLance<&[i32]> {
    fn into_java<'a>(self, env: &mut JNIEnv<'a>) -> Result<JObject<'a>> {
        let len = i32::try_from(self.0.len()).map_err(|_| {
            crate::error::Error::runtime_error("Array exceeds Java capacity".into())
        })?;
        let arr = env.new_int_array(len)?;
        env.set_int_array_region(&arr, 0, self.0)?;
        Ok(arr.into())
    }
}

impl IntoJava for JLance<Vec<u32>> {
    fn into_java<'a>(self, env: &mut JNIEnv<'a>) -> Result<JObject<'a>> {
        let len = i32::try_from(self.0.len()).map_err(|_| {
            crate::error::Error::runtime_error("Array exceeds Java capacity".into())
        })?;
        let arr = env.new_long_array(len)?;
        let res: Vec<i64> = self.0.iter().map(|val| *val as i64).collect();
        env.set_long_array_region(&arr, 0, &res)?;
        Ok(arr.into())
    }
}

impl IntoJava for JLance<Vec<i64>> {
    fn into_java<'a>(self, env: &mut JNIEnv<'a>) -> Result<JObject<'a>> {
        let len = i32::try_from(self.0.len()).map_err(|_| {
            crate::error::Error::runtime_error("Array exceeds Java capacity".into())
        })?;
        let arr = env.new_long_array(len)?;
        env.set_long_array_region(&arr, 0, &self.0)?;
        Ok(arr.into())
    }
}

impl IntoJava for JLance<usize> {
    fn into_java<'a>(self, env: &mut JNIEnv<'a>) -> Result<JObject<'a>> {
        Ok(cached_object!(
            env,
            "java/lang/Long",
            "(J)V",
            &[JValueGen::Long(self.0 as i64)]
        )?)
    }
}

impl IntoJava for JLance<i64> {
    fn into_java<'a>(self, env: &mut JNIEnv<'a>) -> Result<JObject<'a>> {
        Ok(cached_object!(
            env,
            "java/lang/Long",
            "(J)V",
            &[JValueGen::Long(self.0)]
        )?)
    }
}

impl IntoJava for &JLance<i64> {
    fn into_java<'a>(self, env: &mut JNIEnv<'a>) -> Result<JObject<'a>> {
        Ok(cached_object!(
            env,
            "java/lang/Long",
            "(J)V",
            &[JValueGen::Long(self.0)]
        )?)
    }
}

impl IntoJava for &JLance<i32> {
    fn into_java<'a>(self, env: &mut JNIEnv<'a>) -> Result<JObject<'a>> {
        Ok(cached_object!(
            env,
            "java/lang/Integer",
            "(I)V",
            &[JValue::Int(self.0)]
        )?)
    }
}

impl IntoJava for &String {
    fn into_java<'a>(self, env: &mut JNIEnv<'a>) -> Result<JObject<'a>> {
        Ok(env.new_string(self)?.into())
    }
}

impl IntoJava for HashMap<String, String> {
    fn into_java<'a>(self, env: &mut JNIEnv<'a>) -> Result<JObject<'a>> {
        crate::utils::to_java_map(env, &self)
    }
}

impl IntoJava for JLance<Option<usize>> {
    fn into_java<'a>(self, env: &mut JNIEnv<'a>) -> Result<JObject<'a>> {
        let obj = match self.0 {
            Some(v) => cached_object!(env, "java/lang/Long", "(J)V", &[JValueGen::Long(v as i64)])?,
            None => JObject::null(),
        };
        Ok(obj)
    }
}

impl IntoJava for JLance<Option<&str>> {
    fn into_java<'a>(self, env: &mut JNIEnv<'a>) -> Result<JObject<'a>> {
        Ok(match self.0 {
            Some(value) => env.new_string(value)?.into(),
            None => JObject::null(),
        })
    }
}

impl FromJObjectWithEnv<Option<i64>> for JObject<'_> {
    fn extract_object(&self, env: &mut JNIEnv<'_>) -> Result<Option<i64>> {
        let ret = if self.is_null() {
            None
        } else {
            let v = env.call_method(self, "longValue", "()J", &[])?.j()?;
            Some(v)
        };
        Ok(ret)
    }
}

impl FromJObjectWithEnv<Vec<i32>> for JIntArray<'_> {
    fn extract_object(&self, env: &mut JNIEnv<'_>) -> Result<Vec<i32>> {
        let len = env.get_array_length(self)?;
        let mut ret: Vec<i32> = vec![0; len as usize];
        env.get_int_array_region(self, 0, ret.as_mut_slice())?;
        Ok(ret)
    }
}

impl FromJObjectWithEnv<Vec<i64>> for JLongArray<'_> {
    fn extract_object(&self, env: &mut JNIEnv<'_>) -> Result<Vec<i64>> {
        let len = env.get_array_length(self)?;
        let mut ret: Vec<i64> = vec![0; len as usize];
        env.get_long_array_region(self, 0, ret.as_mut_slice())?;
        Ok(ret)
    }
}

impl FromJObjectWithEnv<Vec<u32>> for JLongArray<'_> {
    fn extract_object(&self, env: &mut JNIEnv<'_>) -> Result<Vec<u32>> {
        let ret: Vec<i64> = self.extract_object(env)?;
        Ok(ret.into_iter().map(|val| val as u32).collect())
    }
}
