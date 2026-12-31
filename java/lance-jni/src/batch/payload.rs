// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Stream serialized fields directly into the batch or the destination JVM
//! object. Serializing into an intermediate Vec would bypass the batch limit.

use std::io::{self, Write};

use super::{EncodeError, EncodeResult, Encoder, length};
use crate::error::{Error, Result};
use jni::JNIEnv;
use jni::objects::{JObject, JValue};

const BLOCK: usize = 64 * 1024;

impl Write for Encoder<'_, '_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.put(bytes).map_err(|_| io::ErrorKind::WriteZero)?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Encoder<'_, '_> {
    pub fn json(&mut self, value: &impl serde::Serialize) -> EncodeResult {
        if let Some(ext) = &mut self.external {
            let object = build_string(ext.env, BLOCK, |writer| {
                serde_json::to_writer(writer, value)?;
                Ok(())
            })?;
            return self.reference(object);
        }
        let start = self.data.len();
        self.int(0)?;
        if let Err(e) = serde_json::to_writer(&mut *self, value) {
            if e.io_error_kind() == Some(io::ErrorKind::WriteZero) {
                return Err(EncodeError::Full);
            }
            return Err(Error::from(e).into());
        }
        let n = length(self.data.len() - start - 4)?;
        self.data[start..start + 4].copy_from_slice(&n.to_le_bytes());
        Ok(())
    }

    pub fn write_bytes(
        &mut self,
        size: usize,
        write: impl FnOnce(&mut dyn Write) -> io::Result<()>,
    ) -> EncodeResult {
        let n = length(size)?;
        if let Some(ext) = &mut self.external {
            let array = ext.env.new_byte_array(n)?;
            let mut offset = 0;
            let mut signed = Vec::with_capacity(BLOCK);
            stream(write, |bytes| {
                signed.clear();
                signed.extend(bytes.iter().map(|&b| b as i8));
                ext.env
                    .set_byte_array_region(&array, offset, &signed)
                    .map_err(io::Error::other)?;
                offset += bytes.len() as i32;
                Ok(bytes.len())
            })?;
            if offset != n {
                return Err(
                    Error::runtime_error("Incorrect serialized byte array length".into()).into(),
                );
            }
            return self.reference(array.into());
        }
        self.int(n)?;
        if size > super::CHUNK_BYTES - self.data.len() {
            return Err(EncodeError::Full);
        }
        let start = self.data.len();
        write(self).map_err(io_error)?;
        if self.data.len() - start != size {
            return Err(
                Error::runtime_error("Incorrect serialized byte array length".into()).into(),
            );
        }
        Ok(())
    }
}

fn io_error(error: io::Error) -> Error {
    Error::io_error(format!("Failed to encode JNI field: {error}"))
}

pub(super) fn string<'local>(env: &mut JNIEnv<'local>, text: &str) -> Result<JObject<'local>> {
    if text.len() <= BLOCK {
        return Ok(env.new_string(text)?.into());
    }
    let chars = if text.is_ascii() {
        text.len()
    } else {
        text.encode_utf16().count()
    };
    build_string(env, chars, |writer| writer.write_all(text.as_bytes()))
}

fn build_string<'local>(
    env: &mut JNIEnv<'local>,
    capacity: usize,
    write: impl FnOnce(&mut dyn Write) -> io::Result<()>,
) -> Result<JObject<'local>> {
    let builder = env.new_object(
        "java/lang/StringBuilder",
        "(I)V",
        &[JValue::Int(length(capacity)?)],
    )?;
    let builder = env.auto_local(builder);
    // Reuse one char[] across all blocks.
    let part = env.auto_local(env.new_char_array(BLOCK as i32)?);
    let mut chars = Vec::with_capacity(BLOCK);
    stream(write, |bytes| {
        // Leave a partial UTF-8 code point for the next block.
        let text = match std::str::from_utf8(bytes) {
            Ok(s) => s,
            Err(e) if e.error_len().is_none() => {
                std::str::from_utf8(&bytes[..e.valid_up_to()]).unwrap()
            }
            Err(e) => return Err(io::Error::other(e)),
        };
        chars.clear();
        chars.extend(text.encode_utf16());
        env.set_char_array_region(&part, 0, &chars)
            .map_err(io::Error::other)?;
        let result = env
            .call_method(
                &builder,
                "append",
                "([CII)Ljava/lang/StringBuilder;",
                &[
                    JValue::Object(&part),
                    JValue::Int(0),
                    JValue::Int(chars.len() as i32),
                ],
            )
            .and_then(|r| r.l())
            .map_err(io::Error::other)?;
        env.delete_local_ref(result).map_err(io::Error::other)?;
        Ok(text.len())
    })?;
    Ok(env
        .call_method(&builder, "toString", "()Ljava/lang/String;", &[])?
        .l()?)
}

// The sink returns the number of bytes consumed so a partial UTF-8 sequence
// can remain buffered even when the serializer splits a code point.
fn stream(
    write: impl FnOnce(&mut dyn Write) -> io::Result<()>,
    consume: impl FnMut(&[u8]) -> io::Result<usize>,
) -> Result<()> {
    struct Blocks<F> {
        buf: Vec<u8>,
        consume: F,
    }
    impl<F: FnMut(&[u8]) -> io::Result<usize>> Write for Blocks<F> {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if self.buf.len() == BLOCK {
                self.flush()?;
            }
            let n = bytes.len().min(BLOCK - self.buf.len());
            self.buf.extend_from_slice(&bytes[..n]);
            Ok(n)
        }
        fn flush(&mut self) -> io::Result<()> {
            if !self.buf.is_empty() {
                let n = (self.consume)(&self.buf)?;
                if n == 0 {
                    return Err(io::ErrorKind::InvalidData.into());
                }
                self.buf.drain(..n);
            }
            Ok(())
        }
    }
    let mut blocks = Blocks {
        buf: Vec::with_capacity(BLOCK),
        consume,
    };
    write(&mut blocks).map_err(io_error)?;
    while !blocks.buf.is_empty() {
        blocks.flush().map_err(io_error)?;
    }
    Ok(())
}
