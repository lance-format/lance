// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Rust-to-Java records. Implement JavaRecord instead of IntoJava for data-only
//! objects. Write fields in Java constructor order. The same mapping handles
//! single objects, top-level lists and nested records without JNI in the loop.
//! See JniBatch.java for the matching type readers.

use crate::error::{Error, Result};
use crate::traits::IntoJava;
use jni::JNIEnv;
use jni::objects::{JObject, JValue};

const DECODER: &str = "org/lance/JniBatch";
// A chunk ends at a record boundary. A single larger record travels by itself.
const CHUNK_BYTES: usize = 4 * 1024 * 1024;

pub(crate) trait JavaRecord: Sized {
    const CLASS: &'static str;
    fn write(self, out: &mut Encoder) -> Result<()>;
}

fn length(n: usize) -> Result<i32> {
    i32::try_from(n)
        .map_err(|_| Error::runtime_error("JNI batch exceeds Java array capacity".into()))
}

#[derive(Default)]
pub(crate) struct Encoder(Vec<u8>);

impl Encoder {
    pub fn int(&mut self, value: i32) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }

    pub fn long(&mut self, value: i64) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }

    pub fn string(&mut self, value: &str) -> Result<()> {
        self.size(value.len())?;
        self.0.extend_from_slice(value.as_bytes());
        Ok(())
    }

    pub fn ints(&mut self, values: &[i32]) -> Result<()> {
        self.size(values.len())?;
        for &v in values {
            self.int(v);
        }
        Ok(())
    }

    pub fn optional_int(&mut self, value: Option<i32>) {
        self.0.push(value.is_some() as u8);
        if let Some(v) = value {
            self.int(v);
        }
    }

    pub fn optional_long(&mut self, value: Option<i64>) {
        self.0.push(value.is_some() as u8);
        if let Some(v) = value {
            self.long(v);
        }
    }

    pub fn record(&mut self, value: Option<impl JavaRecord>) -> Result<()> {
        self.0.push(value.is_some() as u8);
        if let Some(v) = value {
            v.write(self)?;
        }
        Ok(())
    }

    pub fn list(&mut self, values: impl IntoIterator<Item = impl JavaRecord>) -> Result<()> {
        let start = self.0.len();
        self.int(0);
        let mut count = 0;
        for value in values {
            value.write(self)?;
            count += 1;
        }
        self.0[start..start + 4].copy_from_slice(&length(count)?.to_le_bytes());
        Ok(())
    }

    pub fn size(&mut self, n: usize) -> Result<()> {
        self.int(length(n)?);
        Ok(())
    }

    pub fn optional_string(&mut self, value: Option<&str>) -> Result<()> {
        match value {
            Some(s) => self.string(s),
            None => {
                self.int(-1);
                Ok(())
            }
        }
    }

    pub fn boolean(&mut self, value: bool) {
        self.0.push(u8::from(value));
    }

    pub fn bytes(&mut self, bytes: Option<&[u8]>) -> Result<()> {
        if let Some(value) = bytes {
            self.size(value.len())?;
            self.0.extend_from_slice(value);
        } else {
            self.int(-1);
        }
        Ok(())
    }
}

impl<T: JavaRecord> IntoJava for T {
    fn into_java<'a>(self, env: &mut JNIEnv<'a>) -> Result<JObject<'a>> {
        let mut out = Encoder::default();
        self.write(&mut out)?;
        length(out.0.len())?;
        let class = env.find_class(T::CLASS)?;
        let class = env.auto_local(class);
        let data = env.byte_array_from_slice(&out.0)?;
        let data = env.auto_local(data);
        Ok(env
            .call_static_method(
                DECODER,
                "read",
                "(Ljava/lang/Class;[B)Ljava/lang/Object;",
                &[JValue::Object(&class), JValue::Object(&data)],
            )?
            .l()?)
    }

    fn into_java_list<'a>(
        env: &mut JNIEnv<'a>,
        items: impl ExactSizeIterator<Item = Self>,
    ) -> Result<JObject<'a>> {
        let list = env.new_object(
            "java/util/ArrayList",
            "(I)V",
            &[JValue::Int(length(items.len())?)],
        )?;
        let mut items = items.peekable();
        let mut out = Encoder::default();
        while items.peek().is_some() {
            let mut count = 0;
            for item in items.by_ref() {
                item.write(&mut out)?;
                count += 1;
                if out.0.len() >= CHUNK_BYTES {
                    break;
                }
            }
            length(out.0.len())?;
            env.with_local_frame(8, |env| -> Result<()> {
                let class = env.find_class(T::CLASS)?;
                let data = env.byte_array_from_slice(&out.0)?;
                env.call_static_method(
                    DECODER,
                    "append",
                    "(Ljava/lang/Class;[BILjava/util/List;)V",
                    &[
                        JValue::Object(&class),
                        JValue::Object(&data),
                        JValue::Int(count),
                        JValue::Object(&list),
                    ],
                )?;
                Ok(())
            })?;
            out.0.clear();
        }
        Ok(list)
    }
}
