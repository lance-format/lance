// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Rust-to-Java records. Write fields once in Java constructor order. Normal
//! batches contain only bytes. A record too large for an empty batch uses the
//! same writer with references to its variable-size fields instead.

use std::collections::HashMap;

use crate::error::{Error, Result};
use crate::traits::IntoJava;
use jni::JNIEnv;
use jni::objects::{JObject, JValue};
use jni::strings::JNIString;

mod payload;

const DECODER: &str = "org/lance/JniBatch";
const CHUNK_BYTES: usize = 4 * 1024 * 1024;
const REFERENCE: i32 = -2;

// Only a full scratch buffer is retryable. Never repeat a failed JNI call.
#[derive(Debug)]
pub(crate) enum EncodeError {
    Full,
    Failed(Box<Error>),
}

impl From<Error> for EncodeError {
    fn from(error: Error) -> Self {
        Self::Failed(Box::new(error))
    }
}

impl From<jni::errors::Error> for EncodeError {
    fn from(error: jni::errors::Error) -> Self {
        Self::from(Error::from(error))
    }
}

pub(crate) type EncodeResult = std::result::Result<(), EncodeError>;

// All records are borrowed. A retry starts a fresh traversal of the record,
// including its nested iterators, without cloning the underlying metadata.
pub(crate) trait JavaRecord: Copy {
    const CLASS: &'static str;
    fn write(self, out: &mut Encoder) -> EncodeResult;
}

fn length(n: usize) -> Result<i32> {
    i32::try_from(n)
        .map_err(|_| Error::runtime_error("JNI field exceeds Java array capacity".into()))
}

pub(crate) struct Encoder<'a, 'local> {
    data: &'a mut Vec<u8>,
    external: Option<External<'a, 'local>>,
}

// Only fixed fields and reference indices remain in the parent descriptor.
// Children reuse the same scratch buffer at every nesting depth.
struct External<'a, 'local> {
    env: &'a mut JNIEnv<'local>,
    scratch: &'a mut Vec<u8>,
    refs: Vec<JObject<'local>>,
}

impl<'a, 'local> Encoder<'a, 'local> {
    fn inline(data: &'a mut Vec<u8>) -> Self {
        Self {
            data,
            external: None,
        }
    }

    // Make the allocation boundary the budget check on the hot path.
    // Only grow here, so even an irregular write cannot double past the cap.
    #[cold]
    fn grow(&mut self, needed: usize) -> EncodeResult {
        if needed > CHUNK_BYTES {
            return Err(EncodeError::Full);
        }
        let capacity = (self.data.capacity() * 2).clamp(8, CHUNK_BYTES).max(needed);
        self.data.reserve_exact(capacity - self.data.len());
        Ok(())
    }

    #[inline(always)]
    fn put(&mut self, bytes: &[u8]) -> EncodeResult {
        let needed = self.data.len() + bytes.len();
        if needed > self.data.capacity() {
            self.grow(needed)?;
        }
        self.data.extend_from_slice(bytes);
        Ok(())
    }

    fn reference(&mut self, value: JObject<'local>) -> EncodeResult {
        let refs = &mut self.external.as_mut().unwrap().refs;
        let index = length(refs.len())?;
        refs.push(value);
        self.int(REFERENCE)?;
        self.int(index)
    }

    pub fn int(&mut self, value: i32) -> EncodeResult {
        self.put(&value.to_le_bytes())
    }

    pub fn long(&mut self, value: i64) -> EncodeResult {
        self.put(&value.to_le_bytes())
    }

    pub fn string(&mut self, value: &str) -> EncodeResult {
        if let Some(ext) = &mut self.external {
            // Use the original JNI conversion for an external field. Building
            // a StringBuilder and then a String would duplicate it on the heap.
            let encoded = JNIString::from(value);
            // NewStringUTF takes modified UTF-8, which can expand NULs and
            // supplementary characters beyond the original UTF-8 length.
            length(encoded.to_bytes().len())?;
            let string = ext.env.new_string(encoded)?.into();
            return self.reference(string);
        }
        if value.len() > CHUNK_BYTES {
            return Err(EncodeError::Full);
        }
        self.int(value.len() as i32)?;
        self.put(value.as_bytes())
    }

    pub fn ints(&mut self, values: &[i32]) -> EncodeResult {
        let n = length(values.len())?;
        if let Some(ext) = &mut self.external {
            let array = ext.env.new_int_array(n)?;
            ext.env.set_int_array_region(&array, 0, values)?;
            return self.reference(array.into());
        }
        self.int(n)?;
        #[cfg(target_endian = "little")]
        {
            use arrow::datatypes::ToByteSlice;
            self.put(values.to_byte_slice())
        }
        #[cfg(target_endian = "big")]
        {
            for &v in values {
                self.int(v)?;
            }
            Ok(())
        }
    }

    pub fn optional_int(&mut self, value: Option<i32>) -> EncodeResult {
        self.boolean(value.is_some())?;
        if let Some(v) = value {
            self.int(v)?;
        }
        Ok(())
    }

    pub fn optional_long(&mut self, value: Option<i64>) -> EncodeResult {
        self.boolean(value.is_some())?;
        if let Some(v) = value {
            self.long(v)?;
        }
        Ok(())
    }

    pub fn record(&mut self, value: Option<impl JavaRecord>) -> EncodeResult {
        self.boolean(value.is_some())?;
        if let Some(v) = value {
            v.write(self)?;
        }
        Ok(())
    }

    pub fn list<T: JavaRecord>(&mut self, values: impl IntoIterator<Item = T>) -> EncodeResult {
        if let Some(ext) = &mut self.external {
            let list = encode_list(ext.env, ext.scratch, values.into_iter())?;
            return self.reference(list);
        }
        let start = self.data.len();
        self.int(0)?;
        let mut count = 0;
        for value in values {
            value.write(self)?;
            count += 1;
        }
        self.data[start..start + 4].copy_from_slice(&length(count)?.to_le_bytes());
        Ok(())
    }

    pub fn metadata(&mut self, values: &HashMap<String, String>) -> EncodeResult {
        if let Some(ext) = &mut self.external {
            let map = ext.env.new_object("java/util/HashMap", "()V", &[])?;
            encode_many(ext.env, ext.scratch, values.iter(), &map)?;
            return self.reference(map);
        }
        self.list(values)
    }

    pub fn optional_string(&mut self, value: Option<&str>) -> EncodeResult {
        match value {
            Some(s) => self.string(s),
            None => self.int(-1),
        }
    }

    pub fn boolean(&mut self, value: bool) -> EncodeResult {
        if self.data.len() == self.data.capacity() {
            self.grow(self.data.len() + 1)?;
        }
        self.data.push(u8::from(value));
        Ok(())
    }

    pub fn bytes(&mut self, bytes: Option<&[u8]>) -> EncodeResult {
        let Some(value) = bytes else {
            return self.int(-1);
        };
        let n = length(value.len())?;
        if let Some(ext) = &mut self.external {
            // This is the final field array, not an intermediate byte[].
            let array = ext.env.byte_array_from_slice(value)?;
            return self.reference(array.into());
        }
        self.int(n)?;
        self.put(value)
    }
}

impl JavaRecord for (&String, &String) {
    const CLASS: &'static str = "java/util/Map";
    fn write(self, out: &mut Encoder) -> EncodeResult {
        out.string(self.0)?;
        out.string(self.1)
    }
}

fn encode_list<'local, T: JavaRecord>(
    env: &mut JNIEnv<'local>,
    scratch: &mut Vec<u8>,
    items: impl Iterator<Item = T>,
) -> Result<JObject<'local>> {
    let list = env.new_object(
        "java/util/ArrayList",
        "(I)V",
        &[JValue::Int(length(items.size_hint().0)?)],
    )?;
    encode_many(env, scratch, items, &list)?;
    Ok(list)
}

fn encode_many<T: JavaRecord>(
    env: &mut JNIEnv,
    scratch: &mut Vec<u8>,
    items: impl Iterator<Item = T>,
    target: &JObject,
) -> Result<()> {
    scratch.clear();
    let mut count = 0;
    for item in items {
        // Only inline writes can be retried. They have no JNI side effects.
        let start = scratch.len();
        let mut result = item.write(&mut Encoder::inline(scratch));
        if matches!(result, Err(EncodeError::Full)) && count != 0 {
            scratch.truncate(start);
            decode::<T>(env, scratch, &[], count, target)?;
            scratch.clear();
            count = 0;
            result = item.write(&mut Encoder::inline(scratch));
        }
        match result {
            Ok(()) => count += 1,
            Err(EncodeError::Failed(e)) => return Err(*e),
            Err(EncodeError::Full) => {
                external(env, scratch, item, target)?;
                scratch.clear();
            }
        }
    }
    if count != 0 {
        decode::<T>(env, scratch, &[], count, target)?;
    }
    Ok(())
}

fn external<'local, T: JavaRecord>(
    env: &mut JNIEnv<'local>,
    scratch: &mut Vec<u8>,
    item: T,
    target: &JObject,
) -> Result<JObject<'local>> {
    scratch.clear();
    // Keep only this record's field references alive until its constructor
    // returns. Nested batches have their own local frames.
    env.with_local_frame_returning_local(32, |env| {
        let mut data = Vec::new();
        let mut out = Encoder {
            data: &mut data,
            external: Some(External {
                env,
                scratch,
                refs: Vec::new(),
            }),
        };
        match item.write(&mut out) {
            Err(EncodeError::Failed(e)) => Err(*e),
            Err(EncodeError::Full) => Err(Error::runtime_error(
                "JNI record descriptor exceeds batch capacity".into(),
            )),
            Ok(()) => {
                let ext = out.external.unwrap();
                decode::<T>(ext.env, out.data, &ext.refs, 1, target)
            }
        }
    })
}

fn decode<'local, T: JavaRecord>(
    env: &mut JNIEnv<'local>,
    data: &[u8],
    refs: &[JObject],
    count: i32,
    target: &JObject,
) -> Result<JObject<'local>> {
    env.with_local_frame_returning_local(8, |env| {
        let class = env.find_class(T::CLASS)?;
        let bytes = env.byte_array_from_slice(data)?;
        let objects = if refs.is_empty() {
            JObject::null()
        } else {
            let array =
                env.new_object_array(length(refs.len())?, "java/lang/Object", JObject::null())?;
            for (i, object) in refs.iter().enumerate() {
                env.set_object_array_element(&array, i as i32, object)?;
            }
            array.into()
        };
        Ok(env
            .call_static_method(
                DECODER,
                "decode",
                "(Ljava/lang/Class;[BILjava/lang/Object;[Ljava/lang/Object;)Ljava/lang/Object;",
                &[
                    JValue::Object(&class),
                    JValue::Object(&bytes),
                    JValue::Int(count),
                    JValue::Object(target),
                    JValue::Object(&objects),
                ],
            )?
            .l()?)
    })
}

impl<T: JavaRecord> IntoJava for T {
    fn into_java<'a>(self, env: &mut JNIEnv<'a>) -> Result<JObject<'a>> {
        let mut data = Vec::new();
        match self.write(&mut Encoder::inline(&mut data)) {
            Ok(()) => decode::<T>(env, &data, &[], 1, &JObject::null()),
            Err(EncodeError::Full) => external(env, &mut data, self, &JObject::null()),
            Err(EncodeError::Failed(e)) => Err(*e),
        }
    }

    fn into_java_list<'a>(
        env: &mut JNIEnv<'a>,
        items: impl ExactSizeIterator<Item = Self>,
    ) -> Result<JObject<'a>> {
        encode_list(env, &mut Vec::new(), items)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_writes() {
        let mut data = Vec::new();
        let mut out = Encoder::inline(&mut data);
        // Growing geometrically from this capacity would exceed the budget.
        out.put(&vec![0; CHUNK_BYTES / 2 + 1]).unwrap();
        out.put(&vec![0; CHUNK_BYTES / 2 - 1]).unwrap();
        assert!(matches!(out.boolean(true), Err(EncodeError::Full)));
        assert_eq!(data.len(), CHUNK_BYTES);
        assert!(data.capacity() <= CHUNK_BYTES);
    }

    #[test]
    fn serialized_fields_respect_remaining_space() {
        let mut data = vec![0; CHUNK_BYTES - 5];
        let mut out = Encoder::inline(&mut data);
        assert!(matches!(out.json(&[42]), Err(EncodeError::Full)));
        out.data.truncate(CHUNK_BYTES - 5);
        assert!(matches!(
            out.write_bytes(2, |_| panic!("should not serialize")),
            Err(EncodeError::Full)
        ));
    }
}
