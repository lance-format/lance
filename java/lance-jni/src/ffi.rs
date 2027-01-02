// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use core::slice;
use std::any::type_name;
use std::fmt::Display;

use crate::Error;
use crate::blocking_scanner::get_ordered_index_mode;
use crate::error::Result;
use crate::traits::{JNI_COLLECTIONS, NUMERIC_BATCH_SIZE, NumericElement};
use crate::utils::{get_query, get_vector_index_params};
use jni::objects::{
    JByteArray, JByteBuffer, JFloatArray, JObjectArray, JPrimitiveArray, JString, JValue,
};
use jni::signature::{Primitive, ReturnType};
use jni::sys::{jlong, jobjectArray};
use jni::{JNIEnv, objects::JObject};
use lance_index::scalar::inverted::query::{Occur, Operator};

/// Extend JNIEnv with helper functions.
pub trait JNIEnvExt {
    /// Get integers from Java `List<Integer>` object.
    fn get_integers(&mut self, obj: &JObject) -> Result<Vec<i32>>;

    /// Get longs from Java `List<Long>` object.
    fn get_longs(&mut self, obj: &JObject) -> Result<Vec<i64>>;

    /// Get strings from Java `List<String>` object.
    fn get_strings(&mut self, obj: &JObject) -> Result<Vec<String>>;

    /// Converts a Java `String[]` array to a Rust `Vec<String>`.
    ///
    /// # Safety
    ///
    /// This function is unsafe because it dereferences a raw pointer `jobjectArray`.
    /// The caller must ensure that the `jobjectArray` is a valid Java string array
    /// and that the JNI environment `self` is correctly initialized and valid.
    /// The function assumes that the `jobjectArray` is not null and that its elements
    /// are valid Java strings. If these conditions are not met, the function may
    /// exhibit undefined behavior.
    #[allow(dead_code)]
    unsafe fn get_strings_array(&mut self, obj: jobjectArray) -> Result<Vec<String>>;

    /// Get `Option<String>` from Java `Optional<String>`.
    fn get_string_opt(&mut self, obj: &JObject) -> Result<Option<String>>;

    /// Get `Option<Vec<String>>` from Java `Optional<List<String>>`.
    #[allow(dead_code)]
    fn get_strings_opt(&mut self, obj: &JObject) -> Result<Option<Vec<String>>>;

    /// Get `Option<i32>` from Java `Optional<Integer>`.
    fn get_int_opt(&mut self, obj: &JObject) -> Result<Option<i32>>;

    /// Get `Option<Vec<i32>>` from Java `Optional<List<Integer>>`.
    fn get_ints_opt(&mut self, obj: &JObject) -> Result<Option<Vec<i32>>>;

    /// Get `Option<i64>` from Java `Optional<Long>`.
    fn get_long_opt(&mut self, obj: &JObject) -> Result<Option<i64>>;

    /// Get `Option<u64>` from Java `Optional<Long>`, rejecting negative values.
    fn get_u64_opt(&mut self, obj: &JObject) -> Result<Option<u64>>;

    /// Get all 64 bits from Java `Optional<Long>`; for example, `-1` becomes `u64::MAX`.
    fn get_u64_bits_opt(&mut self, obj: &JObject) -> Result<Option<u64>>;

    /// Get `Option<bool>` from Java `Optional<Boolean>`.
    fn get_boolean_opt(&mut self, obj: &JObject) -> Result<Option<bool>>;

    /// Get `Option<f32>` from Java `Optional<Float>`.
    fn get_f32_opt(&mut self, obj: &JObject) -> Result<Option<f32>>;

    /// Get `Option<Vec<u8>>` from the remaining `[position..limit)` slice of a Java
    /// `Optional<ByteBuffer>` (direct or heap) without mutating the buffer's position.
    fn get_bytes_opt(&mut self, obj: &JObject) -> Result<Option<Vec<u8>>>;

    /// Get `Option<Vec<T>>` from Java `Optional<List<T>>`.
    fn get_list_opt<T, F>(&mut self, obj: &JObject, f: F) -> Result<Option<Vec<T>>>
    where
        F: Fn(&mut JNIEnv, &JObject) -> Result<T>;

    // Get String from Java Object with given method name.
    fn get_string_from_method(&mut self, obj: &JObject, method_name: &str) -> Result<String>;
    // Get float array from Java Object with given method name.
    fn get_vec_f32_from_method(&mut self, obj: &JObject, method_name: &str) -> Result<Vec<f32>>;
    // Get byte array from Java Object with given method name.
    fn get_vec_u8_from_method(&mut self, obj: &JObject, method_name: &str) -> Result<Vec<u8>>;
    /// Get a Java int as usize, returning an input error for negative values.
    fn get_int_as_usize_from_method(&mut self, obj: &JObject, method_name: &str) -> Result<usize>;
    /// Get a Java byte as u8, returning an input error for negative values.
    fn get_u8_from_method(&mut self, obj: &JObject, method_name: &str) -> Result<u8>;
    /// Get a Java short as u16, returning an input error for negative values.
    fn get_u16_from_method(&mut self, obj: &JObject, method_name: &str) -> Result<u16>;
    /// Get a Java int as u32, returning an input error for negative values.
    fn get_u32_from_method(&mut self, obj: &JObject, method_name: &str) -> Result<u32>;
    /// Get a Java long as u64, returning an input error for negative values.
    fn get_u64_from_method(&mut self, obj: &JObject, method_name: &str) -> Result<u64>;
    /// Get all 32 bits from a Java int; for example, `-1` becomes `u32::MAX`.
    fn get_u32_bits_from_method(&mut self, obj: &JObject, method_name: &str) -> Result<u32>;
    /// Get all 64 bits from a Java long; for example, `-1` becomes `u64::MAX`.
    fn get_u64_bits_from_method(&mut self, obj: &JObject, method_name: &str) -> Result<u64>;
    // Get boolean from Java Object with given method name.
    fn get_boolean_from_method(&mut self, obj: &JObject, method_name: &str) -> Result<bool>;
    // Get Option<uszie> from Java Object Optional<Integer> with given method name.
    fn get_optional_usize_from_method(
        &mut self,
        obj: &JObject,
        method_name: &str,
    ) -> Result<Option<usize>>;
    // Get Option<i32> from Java Object Optional<Integer> with given method name.
    fn get_optional_i32_from_method(
        &mut self,
        obj: &JObject,
        method_name: &str,
    ) -> Result<Option<i32>>;
    // Get Option<i32> from Java Object Optional<Integer> with given method name.
    fn get_optional_u32_from_method(
        &mut self,
        obj: &JObject,
        method_name: &str,
    ) -> Result<Option<u32>>;
    // Get f32 from Java Float with given method name.
    fn get_f32_from_method(&mut self, obj: &JObject, method_name: &str) -> Result<f32>;

    fn get_optional_integer_from_method<T>(
        &mut self,
        obj: &JObject,
        method_name: &str,
    ) -> Result<Option<T>>
    where
        T: TryFrom<i32>,
        <T as TryFrom<i32>>::Error: std::fmt::Debug;

    fn get_optional_u64_from_method(
        &mut self,
        obj: &JObject,
        method_name: &str,
    ) -> Result<Option<u64>>;

    fn get_optional_i64_from_method(
        &mut self,
        obj: &JObject,
        method_name: &str,
    ) -> Result<Option<i64>>;

    fn get_optional_long_from_method<T>(
        &mut self,
        obj: &JObject,
        method_name: &str,
    ) -> Result<Option<T>>
    where
        T: TryFrom<i64>,
        <T as TryFrom<i64>>::Error: std::fmt::Debug;

    fn get_optional_string_from_method(
        &mut self,
        obj: &JObject,
        method_name: &str,
    ) -> Result<Option<String>>;

    fn get_optional_from_method<T, F>(
        &mut self,
        obj: &JObject,
        method_name: &str,
        f: F,
    ) -> Result<Option<T>>
    where
        F: FnOnce(&mut JNIEnv, JObject) -> Result<T>;

    fn get_optional<T, F>(&mut self, obj: &JObject, f: F) -> Result<Option<T>>
    where
        F: FnOnce(&mut JNIEnv, JObject) -> Result<T>;

    fn get_fts_operator_from_method(&mut self, obj: &JObject) -> Result<Operator>;

    fn get_occur_from_method(&mut self, obj: &JObject) -> Result<Occur>;
}

fn checked_integer<S, T>(value: S, method_name: &str) -> Result<T>
where
    S: Copy + Display,
    T: TryFrom<S>,
{
    T::try_from(value).map_err(|_| {
        Error::input_error(format!(
            "{method_name} returned {value}, which cannot be represented as {}",
            type_name::<T>()
        ))
    })
}

/// Preserve strict boxed types except where the old JNI loop called Number methods.
pub(crate) enum NumericList {
    Exact,
    Number,
}

impl NumericList {
    fn read<'local, T: NumericElement>(
        self,
        env: &mut JNIEnv<'local>,
        list: &JObject,
        new_array: impl FnOnce(&JNIEnv<'local>, i32) -> jni::errors::Result<JPrimitiveArray<'local, T>>,
        copy: impl Fn(&JNIEnv<'local>, &JPrimitiveArray<'local, T>, &mut [T]) -> jni::errors::Result<()>,
    ) -> Result<Vec<T>> {
        if list.is_null() {
            return Err(jni::errors::Error::NullPtr("get_list obj argument").into());
        }
        let class = env.auto_local(env.get_object_class(list)?);
        let size = env.get_method_id(&class, "size", "()I")?;
        let iterator = env.get_method_id(&class, "iterator", "()Ljava/util/Iterator;")?;
        // SAFETY: both no-argument methods were resolved on this list's live class.
        let (size, iter) = unsafe {
            let size = env
                .call_method_unchecked(list, size, ReturnType::Primitive(Primitive::Int), &[])?
                .i()?;
            let iter = env
                .call_method_unchecked(list, iterator, ReturnType::Object, &[])?
                .l()?;
            (size, iter)
        };
        let len =
            usize::try_from(size).map_err(|_| Error::input_error("Negative list size".into()))?;
        let iter = env.auto_local(iter);
        let array = new_array(env, len.min(NUMERIC_BATCH_SIZE) as i32)?;
        let array = env.auto_local(array);
        let bridge = env.find_class(JNI_COLLECTIONS)?;
        let bridge = env.auto_local(bridge);
        let (method, signature) = T::UNBOX;
        let unbox = env.get_static_method_id(&bridge, method, signature)?;
        let mut buffer = vec![T::default(); len.min(NUMERIC_BATCH_SIZE)];
        let mut result = Vec::new();
        if len > NUMERIC_BATCH_SIZE {
            result.try_reserve_exact(len).map_err(|e| {
                Error::runtime_error(format!("Cannot allocate {len} numeric elements: {e}"))
            })?;
        }
        // An empty list also needs the iterator length check.
        loop {
            let remaining = len - result.len();
            // SAFETY: NumericElement pairs the array with its exact unbox
            // signature (Iterator, primitive array, int, boolean) -> boolean.
            let valid = unsafe {
                env.call_static_method_unchecked(
                    &bridge,
                    unbox,
                    ReturnType::Primitive(Primitive::Boolean),
                    &[
                        JValue::Object(&iter).as_jni(),
                        JValue::Object(&array).as_jni(),
                        JValue::Int(remaining as i32).as_jni(),
                        JValue::Bool(matches!(self, Self::Number).into()).as_jni(),
                    ],
                )?
                .z()?
            };
            if !valid {
                return Err(jni::errors::Error::NullPtr("call_method obj argument").into());
            }
            let count = remaining.min(NUMERIC_BATCH_SIZE);
            copy(env, &array, &mut buffer[..count])?;
            if len <= NUMERIC_BATCH_SIZE {
                return Ok(buffer);
            }
            result.extend_from_slice(&buffer[..count]);
            if result.len() == len {
                return Ok(result);
            }
        }
    }

    pub(crate) fn integers(self, env: &mut JNIEnv, obj: &JObject) -> Result<Vec<i32>> {
        self.read(env, obj, JNIEnv::new_int_array, |env, array, dst| {
            env.get_int_array_region(array, 0, dst)
        })
    }

    pub(crate) fn longs(self, env: &mut JNIEnv, obj: &JObject) -> Result<Vec<i64>> {
        self.read(env, obj, JNIEnv::new_long_array, |env, array, dst| {
            env.get_long_array_region(array, 0, dst)
        })
    }
}

impl JNIEnvExt for JNIEnv<'_> {
    fn get_integers(&mut self, obj: &JObject) -> Result<Vec<i32>> {
        NumericList::Exact.integers(self, obj)
    }

    fn get_longs(&mut self, obj: &JObject) -> Result<Vec<i64>> {
        NumericList::Exact.longs(self, obj)
    }

    fn get_strings(&mut self, obj: &JObject) -> Result<Vec<String>> {
        let list = self.get_list(obj)?;
        let mut iter = list.iter(self)?;
        let mut results = Vec::with_capacity(list.size(self)? as usize);
        while let Some(elem) = iter.next(self)? {
            let jstr = JString::from(elem);
            // `into` decodes the modified UTF-8 that JNI returns; `to_str` expects standard
            // UTF-8 and rejects characters outside the BMP.
            results.push(self.get_string(&jstr)?.into())
        }
        Ok(results)
    }

    unsafe fn get_strings_array(&mut self, obj: jobjectArray) -> Result<Vec<String>> {
        let jobject_array = unsafe { JObjectArray::from_raw(obj) };
        let array_len = self.get_array_length(&jobject_array)?;
        let mut res: Vec<String> = Vec::new();
        for i in 0..array_len {
            let item: JString = self.get_object_array_element(&jobject_array, i)?.into();
            res.push(self.get_string(&item)?.into());
        }
        Ok(res)
    }

    fn get_string_opt(&mut self, obj: &JObject) -> Result<Option<String>> {
        self.get_optional(obj, |env, java_string_obj| {
            let jstr = JString::from(java_string_obj);
            Ok(env.get_string(&jstr)?.into())
        })
    }

    fn get_strings_opt(&mut self, obj: &JObject) -> Result<Option<Vec<String>>> {
        self.get_optional(obj, |env, java_list_obj| env.get_strings(&java_list_obj))
    }

    fn get_int_opt(&mut self, obj: &JObject) -> Result<Option<i32>> {
        self.get_optional(obj, |env, java_int_obj| {
            let int_obj = env.call_method(java_int_obj, "intValue", "()I", &[])?;
            let int_value = int_obj.i()?;
            Ok(int_value)
        })
    }

    fn get_ints_opt(&mut self, obj: &JObject) -> Result<Option<Vec<i32>>> {
        self.get_optional(obj, |env, java_list_obj| env.get_integers(&java_list_obj))
    }

    fn get_long_opt(&mut self, obj: &JObject) -> Result<Option<i64>> {
        self.get_optional(obj, |env, java_long_obj| {
            let long_obj = env.call_method(java_long_obj, "longValue", "()J", &[])?;
            let long_value = long_obj.j()?;
            Ok(long_value)
        })
    }

    fn get_boolean_opt(&mut self, obj: &JObject) -> Result<Option<bool>> {
        self.get_optional(obj, |env, java_boolean_obj| {
            let boolean_obj = env.call_method(java_boolean_obj, "booleanValue", "()Z", &[])?;
            let boolean_value = boolean_obj.z()?;
            Ok(boolean_value)
        })
    }

    fn get_f32_opt(&mut self, obj: &JObject) -> Result<Option<f32>> {
        self.get_optional(obj, |env, java_float_obj| {
            let float_obj = env.call_method(java_float_obj, "floatValue", "()F", &[])?;
            let float_value = float_obj.f()?;
            Ok(float_value)
        })
    }

    fn get_u64_opt(&mut self, obj: &JObject) -> Result<Option<u64>> {
        self.get_optional(obj, |env, java_long_obj| {
            env.get_u64_from_method(&java_long_obj, "longValue")
        })
    }

    fn get_u64_bits_opt(&mut self, obj: &JObject) -> Result<Option<u64>> {
        self.get_optional(obj, |env, java_long_obj| {
            env.get_u64_bits_from_method(&java_long_obj, "longValue")
        })
    }

    fn get_bytes_opt(&mut self, obj: &JObject) -> Result<Option<Vec<u8>>> {
        self.get_optional(obj, |env, java_byte_buffer_obj| {
            let pos = env
                .call_method(&java_byte_buffer_obj, "position", "()I", &[])?
                .i()?;
            let limit = env
                .call_method(&java_byte_buffer_obj, "limit", "()I", &[])?
                .i()?;
            if pos < 0 || limit < pos {
                return Err(Error::input_error(format!(
                    "Invalid ByteBuffer bounds: position={pos}, limit={limit}"
                )));
            }
            let len = (limit - pos) as usize;
            if len == 0 {
                return Ok(Vec::new());
            }

            let is_direct = env
                .call_method(&java_byte_buffer_obj, "isDirect", "()Z", &[])?
                .z()?;
            if is_direct {
                let j_byte_buffer = JByteBuffer::from(java_byte_buffer_obj);
                let raw_data = env.get_direct_buffer_address(&j_byte_buffer)?;
                let capacity = env.get_direct_buffer_capacity(&j_byte_buffer)?;
                let end = (pos as usize)
                    .checked_add(len)
                    .filter(|&end| end <= capacity)
                    .ok_or_else(|| {
                        Error::input_error(format!(
                            "Direct ByteBuffer slice [{pos}..{limit}) exceeds capacity {capacity}"
                        ))
                    })?;
                let data = unsafe { slice::from_raw_parts(raw_data, capacity) };
                return Ok(data[pos as usize..end].to_vec());
            }

            // Non-direct ByteBuffer (heap or read-only heap view): duplicate before reading so
            // the caller's buffer position and mark remain untouched.
            let duplicate = env
                .call_method(
                    &java_byte_buffer_obj,
                    "duplicate",
                    "()Ljava/nio/ByteBuffer;",
                    &[],
                )?
                .l()?;
            let byte_array = env.new_byte_array(len as i32)?;
            env.call_method(
                &duplicate,
                "get",
                "([B)Ljava/nio/ByteBuffer;",
                &[JValue::Object(&byte_array)],
            )?;
            Ok(env.convert_byte_array(byte_array)?)
        })
    }

    fn get_list_opt<T, F>(&mut self, obj: &JObject, f: F) -> Result<Option<Vec<T>>>
    where
        F: Fn(&mut JNIEnv, &JObject) -> Result<T>,
    {
        self.get_optional(obj, |env, list_obj| {
            let list = env.get_list(&list_obj)?;
            let mut iter = list.iter(env)?;
            let mut items: Vec<T> = Vec::with_capacity(list.size(env)? as usize);
            while let Some(elem) = iter.next(env)? {
                // A single split may span many fragments. Release each local
                // reference as soon as its Rust value has been extracted.
                let elem = env.auto_local(elem);
                items.push(f(env, &elem)?);
            }

            Ok(items)
        })
    }

    fn get_fts_operator_from_method(&mut self, obj: &JObject) -> Result<Operator> {
        let operator_obj = self
            .call_method(
                obj,
                "getOperator",
                "()Lorg/lance/ipc/FullTextQuery$Operator;",
                &[],
            )?
            .l()?;
        let operator_str = self.get_string_from_method(&operator_obj, "name")?;
        Operator::try_from(operator_str.as_str())
            .map_err(|e| Error::input_error(format!("Invalid operator: {:?}", e)))
    }

    fn get_occur_from_method(&mut self, obj: &JObject) -> Result<Occur> {
        let occur_obj = self
            .call_method(
                obj,
                "getOccur",
                "()Lorg/lance/ipc/FullTextQuery$Occur;",
                &[],
            )?
            .l()?;
        let occur_str = self.get_string_from_method(&occur_obj, "name")?;
        Occur::try_from(occur_str.as_str())
            .map_err(|e| Error::input_error(format!("Invalid occur: {:?}", e)))
    }

    fn get_string_from_method(&mut self, obj: &JObject, method_name: &str) -> Result<String> {
        let string_obj = self
            .call_method(obj, method_name, "()Ljava/lang/String;", &[])?
            .l()?;
        let jstring = JString::from(string_obj);
        let rust_string = self.get_string(&jstring)?.into();
        Ok(rust_string)
    }

    fn get_vec_f32_from_method(&mut self, obj: &JObject, method_name: &str) -> Result<Vec<f32>> {
        let array: JFloatArray = self.call_method(obj, method_name, "()[F", &[])?.l()?.into();
        let length = self.get_array_length(&array)?;
        let mut buffer = vec![0.0f32; length as usize];
        self.get_float_array_region(&array, 0, &mut buffer)?;
        Ok(buffer)
    }

    fn get_vec_u8_from_method(&mut self, obj: &JObject, method_name: &str) -> Result<Vec<u8>> {
        let array = self.call_method(obj, method_name, "()[B", &[])?.l()?;
        Ok(self.convert_byte_array(JByteArray::from(array))?)
    }

    fn get_int_as_usize_from_method(&mut self, obj: &JObject, method_name: &str) -> Result<usize> {
        let value = self.call_method(obj, method_name, "()I", &[])?.i()?;
        checked_integer(value, method_name)
    }

    fn get_u8_from_method(&mut self, obj: &JObject, method_name: &str) -> Result<u8> {
        let value = self.call_method(obj, method_name, "()B", &[])?.b()?;
        checked_integer(value, method_name)
    }

    fn get_u16_from_method(&mut self, obj: &JObject, method_name: &str) -> Result<u16> {
        let value = self.call_method(obj, method_name, "()S", &[])?.s()?;
        checked_integer(value, method_name)
    }

    fn get_u32_from_method(&mut self, obj: &JObject, method_name: &str) -> Result<u32> {
        let value = self.call_method(obj, method_name, "()I", &[])?.i()?;
        checked_integer(value, method_name)
    }

    fn get_u64_from_method(&mut self, obj: &JObject, method_name: &str) -> Result<u64> {
        let value = self.call_method(obj, method_name, "()J", &[])?.j()?;
        checked_integer(value, method_name)
    }

    fn get_u32_bits_from_method(&mut self, obj: &JObject, method_name: &str) -> Result<u32> {
        Ok(self.call_method(obj, method_name, "()I", &[])?.i()? as u32)
    }

    fn get_u64_bits_from_method(&mut self, obj: &JObject, method_name: &str) -> Result<u64> {
        Ok(self.call_method(obj, method_name, "()J", &[])?.j()? as u64)
    }

    fn get_boolean_from_method(&mut self, obj: &JObject, method_name: &str) -> Result<bool> {
        Ok(self.call_method(obj, method_name, "()Z", &[])?.z()?)
    }

    fn get_optional_usize_from_method(
        &mut self,
        obj: &JObject,
        method_name: &str,
    ) -> Result<Option<usize>> {
        self.get_optional_integer_from_method(obj, method_name)
    }

    fn get_optional_i32_from_method(
        &mut self,
        obj: &JObject,
        method_name: &str,
    ) -> Result<Option<i32>> {
        self.get_optional_integer_from_method(obj, method_name)
    }

    fn get_optional_u32_from_method(
        &mut self,
        obj: &JObject,
        method_name: &str,
    ) -> Result<Option<u32>> {
        self.get_optional_integer_from_method(obj, method_name)
    }

    fn get_f32_from_method(&mut self, obj: &JObject, method_name: &str) -> Result<f32> {
        let float_obj = self.call_method(obj, method_name, "()F", &[])?;
        let float_value = float_obj.f()?;
        Ok(float_value)
    }

    fn get_optional_integer_from_method<T>(
        &mut self,
        obj: &JObject,
        method_name: &str,
    ) -> Result<Option<T>>
    where
        T: TryFrom<i32>,
        <T as TryFrom<i32>>::Error: std::fmt::Debug,
    {
        self.get_optional_from_method(obj, method_name, |env, inner_jobj| {
            let inner_value = env.call_method(&inner_jobj, "intValue", "()I", &[])?.i()?;
            checked_integer(inner_value, method_name)
        })
    }

    fn get_optional_i64_from_method(
        &mut self,
        obj: &JObject,
        method_name: &str,
    ) -> Result<Option<i64>> {
        self.get_optional_long_from_method(obj, method_name)
    }

    fn get_optional_u64_from_method(
        &mut self,
        obj: &JObject,
        method_name: &str,
    ) -> Result<Option<u64>> {
        self.get_optional_long_from_method(obj, method_name)
    }

    fn get_optional_long_from_method<T>(
        &mut self,
        obj: &JObject,
        method_name: &str,
    ) -> Result<Option<T>>
    where
        T: TryFrom<i64>,
        <T as TryFrom<i64>>::Error: std::fmt::Debug,
    {
        self.get_optional_from_method(obj, method_name, |env, inner_jobj| {
            let inner_value = env.call_method(&inner_jobj, "longValue", "()J", &[])?.j()?;
            checked_integer(inner_value, method_name)
        })
    }

    fn get_optional_string_from_method(
        &mut self,
        obj: &JObject,
        method_name: &str,
    ) -> Result<Option<String>> {
        self.get_optional_from_method(obj, method_name, |env, str_object| {
            let jstring = JString::from(str_object);
            let rust_string = env.get_string(&jstring)?.into();
            Ok(rust_string)
        })
    }

    fn get_optional_from_method<T, F>(
        &mut self,
        obj: &JObject,
        method_name: &str,
        f: F,
    ) -> Result<Option<T>>
    where
        F: FnOnce(&mut JNIEnv, JObject) -> Result<T>,
    {
        let optional_obj = self
            .call_method(obj, method_name, "()Ljava/util/Optional;", &[])?
            .l()?;
        self.get_optional(&optional_obj, f)
    }

    fn get_optional<T, F>(&mut self, obj: &JObject, f: F) -> Result<Option<T>>
    where
        F: FnOnce(&mut JNIEnv, JObject) -> Result<T>,
    {
        if obj.is_null() {
            return Ok(None);
        }
        let is_present = self.call_method(obj, "isPresent", "()Z", &[])?;
        if is_present.z()? {
            let inner_obj = self
                .call_method(obj, "get", "()Ljava/lang/Object;", &[])?
                .l()?;
            f(self, inner_obj).map(Some)
        } else {
            // TODO(lu): put get java object into here cuz can only get java Object
            Ok(None)
        }
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_test_JniTestHelper_getIntegerFromMethod<'local>(
    mut env: JNIEnv<'local>,
    _obj: JObject,
    value: JObject,
    method_name: JString,
    target_type: JString,
) -> JObject<'local> {
    let method_name: String =
        ok_or_throw!(env, env.get_string(&method_name).map_err(Error::from)).into();
    let target_type: String =
        ok_or_throw!(env, env.get_string(&target_type).map_err(Error::from)).into();
    let result = match target_type.as_str() {
        "usize" => env
            .get_int_as_usize_from_method(&value, &method_name)
            .map(|v| Some(v as jlong)),
        "u8" => env
            .get_u8_from_method(&value, &method_name)
            .map(|v| Some(jlong::from(v))),
        "u32" => env
            .get_u32_from_method(&value, &method_name)
            .map(|v| Some(jlong::from(v))),
        "u64" => env
            .get_u64_from_method(&value, &method_name)
            .map(|v| Some(v as jlong)),
        "u32_bits" => env
            .get_u32_bits_from_method(&value, &method_name)
            .map(|v| Some(jlong::from(v))),
        "u64_bits" => env
            .get_u64_bits_from_method(&value, &method_name)
            .map(|v| Some(v as jlong)),
        "u64_opt" | "u64_bits_opt" => {
            let optional = ok_or_throw!(
                env,
                env.call_method(&value, &method_name, "()Ljava/util/Optional;", &[])
                    .and_then(|v| v.l())
                    .map_err(Error::from)
            );
            let result = if target_type == "u64_opt" {
                env.get_u64_opt(&optional)
            } else {
                env.get_u64_bits_opt(&optional)
            };
            result.map(|v| v.map(|v| v as jlong))
        }
        "optional_usize" => env
            .get_optional_usize_from_method(&value, &method_name)
            .map(|v| v.map(|v| v as jlong)),
        "optional_u8" => env
            .get_optional_integer_from_method::<u8>(&value, &method_name)
            .map(|v| v.map(jlong::from)),
        "optional_u32" => env
            .get_optional_u32_from_method(&value, &method_name)
            .map(|v| v.map(jlong::from)),
        "optional_u64" => env
            .get_optional_u64_from_method(&value, &method_name)
            .map(|v| v.map(|v| v as jlong)),
        "optional_i32" => env
            .get_optional_i32_from_method(&value, &method_name)
            .map(|v| v.map(jlong::from)),
        "optional_i64" => env.get_optional_i64_from_method(&value, &method_name),
        _ => Err(Error::input_error(format!(
            "Unknown integer helper target type: {target_type}"
        ))),
    };
    let Some(value) = ok_or_throw!(env, result) else {
        return JObject::null();
    };
    ok_or_throw!(
        env,
        env.new_object("java/lang/Long", "(J)V", &[JValue::Long(value)])
            .map_err(Error::from)
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_test_JniTestHelper_parseInts(
    mut env: JNIEnv,
    _obj: JObject,
    list_obj: JObject, // List<Integer>
) {
    ok_or_throw_without_return!(env, env.get_integers(&list_obj));
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_test_JniTestHelper_parseLongs(
    mut env: JNIEnv,
    _obj: JObject,
    list_obj: JObject, // List<Long>
) {
    ok_or_throw_without_return!(env, env.get_longs(&list_obj));
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_test_JniTestHelper_parseIntsOpt(
    mut env: JNIEnv,
    _obj: JObject,
    list_obj: JObject, // Optional<List<Integer>>
) {
    ok_or_throw_without_return!(env, env.get_ints_opt(&list_obj));
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_test_JniTestHelper_parseQuery(
    mut env: JNIEnv,
    _obj: JObject,
    query_opt: JObject, // Optional<TmpQuery>
) {
    ok_or_throw_without_return!(env, get_query(&mut env, query_opt));
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_test_JniTestHelper_parseOrderedIndexMode(
    mut env: JNIEnv,
    _obj: JObject,
    name: JString, // String
) {
    ok_or_throw_without_return!(env, get_ordered_index_mode(&mut env, &name));
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_test_JniTestHelper_parseIndexParams(
    mut env: JNIEnv,
    _obj: JObject,
    index_params_obj: JObject, // IndexParams
) {
    ok_or_throw_without_return!(env, get_vector_index_params(&mut env, index_params_obj));
}
