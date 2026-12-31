// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Serialize directly into the bounded batch. Only the external path may
//! materialize a single JSON field on the native side.

use std::io::{self, Write};

use super::{EncodeError, EncodeResult, Encoder, length};
use crate::error::Error;
use jni::JNIEnv;
use jni::objects::JByteArray;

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
        if self.external.is_some() {
            let json = serde_json::to_string(value).map_err(Error::from)?;
            return self.string(&json);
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
            let mut writer = ByteArrayWriter {
                env: ext.env,
                array: ext.env.new_byte_array(n)?,
                offset: 0,
                buffer: Vec::with_capacity(BLOCK.min(size)),
            };
            write(&mut writer).map_err(io_error)?;
            writer.flush().map_err(io_error)?;
            if writer.offset != n {
                return Err(
                    Error::runtime_error("Incorrect serialized byte array length".into()).into(),
                );
            }
            let array = writer.array.into();
            return self.reference(array);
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

// Coalesce the serializer's small writes directly into signed JNI blocks.
struct ByteArrayWriter<'a, 'local> {
    env: &'a JNIEnv<'local>,
    array: JByteArray<'local>,
    offset: i32,
    buffer: Vec<i8>,
}

impl Write for ByteArrayWriter<'_, '_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.buffer.len() == BLOCK {
            self.flush()?;
        }
        let n = bytes.len().min(BLOCK - self.buffer.len());
        self.buffer.extend(bytes[..n].iter().map(|&b| b as i8));
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        if !self.buffer.is_empty() {
            self.env
                .set_byte_array_region(&self.array, self.offset, &self.buffer)
                .map_err(io::Error::other)?;
            self.offset += self.buffer.len() as i32;
            self.buffer.clear();
        }
        Ok(())
    }
}
