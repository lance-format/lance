// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Encodings based on traditional block compression schemes
//!
//! Traditional compressors take in a buffer and return a smaller buffer.  All encoding
//! description is shoved into the compressed buffer and the entire buffer is needed to
//! decompress any of the data.
//!
//! These encodings are not transparent, which limits our ability to use them.  In addition
//! they are often quite expensive in CPU terms.
//!
//! However, they are effective and useful for some cases.  For example, when working with large
//! variable length values (e.g. source code files) they can be very effective.
//!
//! The module introduces the `[BufferCompressor]` trait which describes the interface for a
//! traditional block compressor.  It is implemented for the most common compression schemes
//! (zstd, lz4, etc).
//!
//! There is not yet a mini-block variant of this compressor (but could easily be one) and the
//! full zip variant works by applying compression on a per-value basis (which allows it to be
//! transparent).

use arrow_buffer::ArrowNativeType;
use futures::{FutureExt, future::BoxFuture, future::join_all};
use lance_core::utils::tokio::{get_num_compute_intensive_cpus, spawn_cpu};
use lance_core::{Error, Result};

use std::borrow::Cow;
use std::str::FromStr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::compression::{BlockCompressor, BlockDecompressor, require_block_payload};
use crate::encodings::physical::binary::{BinaryBlockDecompressor, VariableEncoder};
use crate::format::{
    EncodingUtils,
    metadata::{self, CompressiveEncoding},
};
use crate::{
    buffer::LanceBuffer,
    compression::{VariablePerValueDecompressor, VariableWidthOffsets},
    data::{BlockInfo, DataBlock, VariableWidthBlock},
    encodings::logical::primitive::fullzip::{PerValueCompressor, PerValueDataBlock},
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompressionConfig {
    pub(crate) scheme: CompressionScheme,
    pub(crate) level: Option<i32>,
}

impl CompressionConfig {
    /// Create a compression configuration for an encoding mechanism.
    pub fn new(scheme: CompressionScheme, level: Option<i32>) -> Self {
        Self { scheme, level }
    }

    /// Return the selected compression scheme.
    pub fn scheme(&self) -> CompressionScheme {
        self.scheme
    }

    /// Return the optional compression level.
    pub fn level(&self) -> Option<i32> {
        self.level
    }
}

impl Default for CompressionConfig {
    fn default() -> Self {
        Self {
            scheme: CompressionScheme::Lz4,
            level: Some(0),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CompressionScheme {
    None,
    Fsst,
    Zstd,
    Lz4,
}

impl TryFrom<CompressionScheme> for metadata::CompressionScheme {
    type Error = Error;

    fn try_from(scheme: CompressionScheme) -> Result<Self> {
        match scheme {
            CompressionScheme::Lz4 => Ok(Self::Lz4),
            CompressionScheme::Zstd => Ok(Self::Zstd),
            _ => Err(Error::invalid_input(format!(
                "Unsupported compression scheme: {:?}",
                scheme
            ))),
        }
    }
}

impl TryFrom<metadata::CompressionScheme> for CompressionScheme {
    type Error = Error;

    fn try_from(scheme: metadata::CompressionScheme) -> Result<Self> {
        match scheme {
            metadata::CompressionScheme::Lz4 => Ok(Self::Lz4),
            metadata::CompressionScheme::Zstd => Ok(Self::Zstd),
            _ => Err(Error::invalid_input(format!(
                "Unsupported compression scheme: {:?}",
                scheme
            ))),
        }
    }
}

impl std::fmt::Display for CompressionScheme {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let scheme_str = match self {
            Self::Fsst => "fsst",
            Self::Zstd => "zstd",
            Self::None => "none",
            Self::Lz4 => "lz4",
        };
        write!(f, "{}", scheme_str)
    }
}

impl FromStr for CompressionScheme {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "none" => Ok(Self::None),
            "fsst" => Ok(Self::Fsst),
            "zstd" => Ok(Self::Zstd),
            "lz4" => Ok(Self::Lz4),
            _ => Err(Error::invalid_input(format!(
                "Unknown compression scheme: {}",
                s
            ))),
        }
    }
}

pub trait BufferCompressor: std::fmt::Debug + Send + Sync {
    fn compress(&self, input_buf: &[u8], output_buf: &mut Vec<u8>) -> Result<()>;
    fn decompress(&self, input_buf: &[u8], output_buf: &mut Vec<u8>) -> Result<()>;

    fn decompress_exact(
        &self,
        input_buf: &[u8],
        output_buf: &mut Vec<u8>,
        expected_bytes: usize,
    ) -> Result<()> {
        self.decompress(input_buf, output_buf)?;
        if output_buf.len() != expected_bytes {
            return Err(Error::invalid_input(format!(
                "General compression produced {} bytes, expected {expected_bytes}",
                output_buf.len()
            )));
        }
        Ok(())
    }

    fn config(&self) -> CompressionConfig;

    /// Returns the decompressed size of a single compressed value by reading its
    /// frame header, without decompressing.
    ///
    /// Returns `None` if the format does not embed the decompressed size.
    fn decompressed_size_of_value(&self, _compressed: &[u8]) -> Option<u64> {
        None
    }

    /// Returns the exact decompressed size of a single compressed value when
    /// [`Self::decompress_exact`] appends exactly that many bytes to
    /// `output_buf` and returns an error for any other output length.
    ///
    /// Returns `None` when bounded append-compatible exact decompression is
    /// unsupported for the value's format.
    fn exact_decompressed_size_of_value(&self, _compressed: &[u8]) -> Option<u64> {
        None
    }
}

#[cfg(feature = "zstd")]
mod zstd {
    use std::io::{Cursor, Write};

    use super::*;

    use ::zstd::bulk::{Compressor, Decompressor};
    use ::zstd::stream::copy_decode;
    use std::cell::RefCell;

    thread_local! {
        /// One reusable decompression context per thread: decode tasks run on a
        /// shared pool, so a per-thread context avoids both per-value context
        /// setup and cross-thread lock contention.
        static DECOMPRESSOR: RefCell<Option<Decompressor<'static>>> = const { RefCell::new(None) };
        /// One compression context per thread, keyed by level, so pages compressed
        /// on several threads do not serialize on a shared context.
        static COMPRESSOR: RefCell<Option<(i32, Compressor<'static>)>> = const { RefCell::new(None) };
    }

    fn compress_frame_into(
        level: i32,
        input_buf: &[u8],
        output_buf: &mut Vec<u8>,
    ) -> std::io::Result<usize> {
        COMPRESSOR.with(|slot| {
            let mut slot = slot.borrow_mut();
            if slot.as_ref().map(|(l, _)| *l) != Some(level) {
                *slot = Some((level, Compressor::new(level)?));
            }
            slot.as_mut()
                .expect("initialized above")
                .1
                .compress_to_buffer(input_buf, &mut append_cursor(output_buf))
        })
    }

    /// Appends into `buf`'s spare capacity (reserved by the caller) without
    /// zero-filling it first; zstd writes the bytes and the cursor sets the length.
    fn append_cursor(buf: &mut Vec<u8>) -> Cursor<&mut Vec<u8>> {
        let start = buf.len() as u64;
        let mut cursor = Cursor::new(buf);
        cursor.set_position(start);
        cursor
    }

    /// Decompresses one zstd frame into `output_buf`'s spare capacity, which the
    /// caller reserves, and returns the number of bytes appended. A frame larger
    /// than the spare capacity is an error.
    fn decompress_frame_into(
        compressed: &[u8],
        output_buf: &mut Vec<u8>,
    ) -> std::io::Result<usize> {
        DECOMPRESSOR.with(|slot| {
            let mut slot = slot.borrow_mut();
            if slot.is_none() {
                *slot = Some(Decompressor::new()?);
            }
            slot.as_mut()
                .expect("initialized above")
                .decompress_to_buffer(compressed, &mut append_cursor(output_buf))
        })
    }

    /// A zstd buffer compressor that lazily creates and reuses compression contexts.
    ///
    /// The compression context is cached to enable reuse across chunks within a
    /// page. It is lazily initialized to prevent it from getting initialized on
    /// decode-only codepaths.
    ///
    /// Decompression does not share this compressor's mutex-guarded context:
    /// decode tasks run concurrently on a shared pool, so a shared context would
    /// serialize them. Each thread instead keeps its own decompression context
    /// (see `DECOMPRESSOR`), which avoids both per-value context setup and lock
    /// contention.
    pub struct ZstdBufferCompressor {
        compression_level: i32,
    }

    impl std::fmt::Debug for ZstdBufferCompressor {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("ZstdBufferCompressor")
                .field("compression_level", &self.compression_level)
                .finish()
        }
    }

    impl ZstdBufferCompressor {
        pub fn new(compression_level: i32) -> Self {
            Self { compression_level }
        }

        // https://datatracker.ietf.org/doc/html/rfc8878
        fn is_raw_stream_format(&self, input_buf: &[u8]) -> bool {
            if input_buf.len() < 8 {
                return true; // can't be length prefixed format if less than 8 bytes
            }
            // read the first 4 bytes as the magic number
            let mut magic_buf = [0u8; 4];
            magic_buf.copy_from_slice(&input_buf[..4]);
            let magic = u32::from_le_bytes(magic_buf);

            // see RFC 8878, section 3.1.1. Zstandard Frames, which defines the magic number
            const ZSTD_MAGIC_NUMBER: u32 = 0xFD2FB528;
            if magic == ZSTD_MAGIC_NUMBER {
                // the compressed buffer starts like a Zstd frame.
                // Per RFC 8878, the reserved bit (with Bit Number 3, the 4th bit) in the FHD (frame header descriptor) MUST be 0
                // see section 3.1.1.1.1. 'Frame_Header_Descriptor' and section 3.1.1.1.1.4. 'Reserved Bit' for details
                const FHD_BYTE_INDEX: usize = 4;
                let fhd_byte = input_buf[FHD_BYTE_INDEX];
                const FHD_RESERVED_BIT_MASK: u8 = 0b0001_0000;
                let reserved_bit = fhd_byte & FHD_RESERVED_BIT_MASK;

                if reserved_bit != 0 {
                    // this bit is 1. This is NOT a valid zstd frame.
                    // therefore, it must be length prefixed format where the length coincidentally
                    // started with the magic number
                    false
                } else {
                    // the reserved bit is 0. This is consistent with a valid Zstd frame.
                    // treat it as raw stream format
                    true
                }
            } else {
                // doesn't start with the magic number, so it can't be the raw stream format
                false
            }
        }

        fn decompress_length_prefixed_zstd(
            &self,
            input_buf: &[u8],
            output_buf: &mut Vec<u8>,
        ) -> Result<()> {
            const LENGTH_PREFIX_SIZE: usize = 8;
            let mut len_buf = [0u8; LENGTH_PREFIX_SIZE];
            len_buf.copy_from_slice(&input_buf[..LENGTH_PREFIX_SIZE]);

            let uncompressed_len = usize::try_from(u64::from_le_bytes(len_buf)).map_err(|_| {
                Error::invalid_input("Zstd declared output length does not fit usize")
            })?;

            let start = output_buf.len();
            // The prefix comes from the file, so a corrupt one must fail to reserve
            // rather than panic or abort the process.
            output_buf.try_reserve(uncompressed_len).map_err(|error| {
                Error::invalid_input(format!(
                    "Zstd could not reserve {uncompressed_len} output bytes: {error}"
                ))
            })?;
            let compressed_data = &input_buf[LENGTH_PREFIX_SIZE..];
            let written = decompress_frame_into(compressed_data, output_buf)?;
            if written != uncompressed_len {
                // `try_reserve` may over-allocate, so a frame longer than its prefix can
                // still fit; drop whatever it appended so an error leaves the
                // buffer exactly as the caller passed it.
                output_buf.truncate(start);
                return Err(Error::internal(format!(
                    "Zstd decompressed {written} bytes, expected {uncompressed_len}"
                )));
            }
            Ok(())
        }
    }

    impl BufferCompressor for ZstdBufferCompressor {
        fn compress(&self, input_buf: &[u8], output_buf: &mut Vec<u8>) -> Result<()> {
            output_buf.write_all(&(input_buf.len() as u64).to_le_bytes())?;

            output_buf.reserve(::zstd::zstd_safe::compress_bound(input_buf.len()));
            compress_frame_into(self.compression_level, input_buf, output_buf)
                .map_err(|e| Error::internal(format!("Zstd compression error: {}", e)))?;
            Ok(())
        }

        fn decompress(&self, input_buf: &[u8], output_buf: &mut Vec<u8>) -> Result<()> {
            if input_buf.is_empty() {
                return Ok(());
            }

            let is_raw_stream_format = self.is_raw_stream_format(input_buf);
            if is_raw_stream_format {
                copy_decode(Cursor::new(input_buf), output_buf)?;
            } else {
                self.decompress_length_prefixed_zstd(input_buf, output_buf)?;
            }

            Ok(())
        }

        fn decompress_exact(
            &self,
            input_buf: &[u8],
            output_buf: &mut Vec<u8>,
            expected_bytes: usize,
        ) -> Result<()> {
            if input_buf.is_empty() {
                if expected_bytes == 0 {
                    return Ok(());
                }
                return Err(Error::invalid_input(format!(
                    "Zstd payload is empty, expected {expected_bytes} output bytes"
                )));
            }
            let compressed = if self.is_raw_stream_format(input_buf) {
                input_buf
            } else {
                let declared = u64::from_le_bytes(input_buf[..8].try_into().map_err(|_| {
                    Error::invalid_input("Zstd payload is shorter than its 8-byte length prefix")
                })?);
                let declared = usize::try_from(declared).map_err(|_| {
                    Error::invalid_input("Zstd declared output length does not fit usize")
                })?;
                if declared != expected_bytes {
                    return Err(Error::invalid_input(format!(
                        "Zstd declares {declared} output bytes, expected {expected_bytes}"
                    )));
                }
                &input_buf[8..]
            };
            let start = output_buf.len();
            // Reports a length overflow as well as an allocation failure.
            output_buf
                .try_reserve_exact(expected_bytes)
                .map_err(|error| {
                    Error::invalid_input(format!(
                        "Zstd could not reserve {expected_bytes} output bytes: {error}"
                    ))
                })?;
            let decoded = decompress_frame_into(compressed, output_buf);
            let decoded = match decoded {
                Ok(decoded) => decoded,
                Err(error) => {
                    output_buf.truncate(start);
                    return Err(error.into());
                }
            };
            if decoded != expected_bytes {
                output_buf.truncate(start);
                return Err(Error::invalid_input(format!(
                    "Zstd produced {decoded} bytes, expected {expected_bytes}"
                )));
            }
            Ok(())
        }

        fn config(&self) -> CompressionConfig {
            CompressionConfig {
                scheme: CompressionScheme::Zstd,
                level: Some(self.compression_level),
            }
        }

        fn decompressed_size_of_value(&self, compressed: &[u8]) -> Option<u64> {
            if self.is_raw_stream_format(compressed) {
                // Legacy raw Zstd frames (see `decompress`) have no length prefix of
                // our own; read the content size out of the Zstd frame header itself.
                ::zstd::zstd_safe::get_frame_content_size(compressed)
                    .ok()
                    .flatten()
            } else {
                // compress() always writes an 8-byte LE decompressed-length prefix first.
                let prefix: [u8; 8] = compressed.get(..8)?.try_into().ok()?;
                Some(u64::from_le_bytes(prefix))
            }
        }

        fn exact_decompressed_size_of_value(&self, compressed: &[u8]) -> Option<u64> {
            if self.is_raw_stream_format(compressed) {
                return None;
            }
            let prefix: [u8; 8] = compressed.get(..8)?.try_into().ok()?;
            Some(u64::from_le_bytes(prefix))
        }
    }
}

#[cfg(feature = "lz4")]
mod lz4 {
    use super::*;

    #[derive(Debug, Default)]
    pub struct Lz4BufferCompressor {}

    /// Decode the LZ4 block after a 4-byte size prefix into the spare capacity of
    /// `output_buf` and return the decoded length. The caller must have reserved
    /// `uncompressed_size` bytes. Decoding into spare capacity avoids zero-filling
    /// output that the decoder overwrites; `output_buf` is unchanged on error.
    fn decode_into_spare_capacity(
        input_buf: &[u8],
        output_buf: &mut Vec<u8>,
        uncompressed_size: usize,
    ) -> std::result::Result<usize, String> {
        let payload = &input_buf[4..];
        let payload_len = i32::try_from(payload.len())
            .map_err(|_| format!("{}-byte payload exceeds the LZ4 limit", payload.len()))?;
        let capacity = i32::try_from(uncompressed_size)
            .map_err(|_| format!("{uncompressed_size} output bytes exceed the LZ4 limit"))?;
        let spare = output_buf.spare_capacity_mut();
        if spare.len() < uncompressed_size {
            return Err(format!(
                "output has room for {} bytes, needs {uncompressed_size}",
                spare.len()
            ));
        }
        // SAFETY: `LZ4_decompress_safe` reads at most `payload_len` bytes from
        // `payload` and writes at most `capacity` bytes to `spare`, which has room
        // for them. It rejects malformed input instead of accessing memory outside
        // either buffer.
        let decoded = unsafe {
            ::lz4::liblz4::LZ4_decompress_safe(
                payload.as_ptr().cast(),
                spare.as_mut_ptr().cast(),
                payload_len,
                capacity,
            )
        };
        let decoded = usize::try_from(decoded)
            .map_err(|_| "Decompression failed. Input invalid or too long?".to_string())?;
        // SAFETY: a non-negative result is the number of bytes the decoder wrote
        // from the start of `spare`, at most `capacity`.
        unsafe { output_buf.set_len(output_buf.len() + decoded) };
        Ok(decoded)
    }

    impl BufferCompressor for Lz4BufferCompressor {
        fn compress(&self, input_buf: &[u8], output_buf: &mut Vec<u8>) -> Result<()> {
            // Remember the starting position
            let start_pos = output_buf.len();

            // LZ4 needs space for the compressed data
            let max_size = ::lz4::block::compress_bound(input_buf.len())?;
            // Resize to ensure we have enough space (including 4 bytes for size header)
            output_buf.resize(start_pos + max_size + 4, 0);

            let compressed_size = ::lz4::block::compress_to_buffer(
                input_buf,
                None,
                true,
                &mut output_buf[start_pos..],
            )
            .map_err(|err| Error::internal(format!("LZ4 compression error: {}", err)))?;

            // Truncate to actual size
            output_buf.truncate(start_pos + compressed_size);
            Ok(())
        }

        fn decompress(&self, input_buf: &[u8], output_buf: &mut Vec<u8>) -> Result<()> {
            // When prepend_size is true, LZ4 stores the uncompressed size in the first 4 bytes
            // We can read this to know exactly how much space we need
            if input_buf.len() < 4 {
                return Err(Error::invalid_input(
                    "LZ4 buffer is missing its length prefix",
                ));
            }

            // Read the uncompressed size from the first 4 bytes (little-endian)
            let uncompressed_size =
                u32::from_le_bytes([input_buf[0], input_buf[1], input_buf[2], input_buf[3]])
                    as usize;

            // A match length grows by at most 255 per input byte, so no LZ4 block
            // decodes to more than 255 times its size, and the decoder refuses any
            // size `compress_bound` rejects. A larger prefix is corrupt and must not
            // make us allocate and zero-fill up to 4 GiB.
            if uncompressed_size > input_buf.len().saturating_mul(255)
                || ::lz4::block::compress_bound(uncompressed_size).is_err()
            {
                return Err(Error::invalid_input(format!(
                    "LZ4 declares {uncompressed_size} output bytes for a {}-byte payload",
                    input_buf.len()
                )));
            }

            output_buf.try_reserve(uncompressed_size).map_err(|error| {
                Error::invalid_input(format!(
                    "LZ4 could not reserve {uncompressed_size} output bytes: {error}"
                ))
            })?;
            decode_into_spare_capacity(input_buf, output_buf, uncompressed_size)
                .map_err(|err| Error::internal(format!("LZ4 decompression error: {err}")))?;
            Ok(())
        }

        fn decompress_exact(
            &self,
            input_buf: &[u8],
            output_buf: &mut Vec<u8>,
            expected_bytes: usize,
        ) -> Result<()> {
            let declared = input_buf.get(..4).ok_or_else(|| {
                Error::invalid_input("LZ4 payload is shorter than its 4-byte length prefix")
            })?;
            let declared =
                u32::from_le_bytes(declared.try_into().map_err(|_| {
                    Error::invalid_input("LZ4 payload has an invalid length prefix")
                })?) as usize;
            if declared != expected_bytes {
                return Err(Error::invalid_input(format!(
                    "LZ4 declares {declared} output bytes, expected {expected_bytes}"
                )));
            }
            let start = output_buf.len();
            output_buf
                .try_reserve_exact(expected_bytes)
                .map_err(|error| {
                    Error::invalid_input(format!(
                        "LZ4 could not reserve {expected_bytes} output bytes: {error}"
                    ))
                })?;
            let decoded = decode_into_spare_capacity(input_buf, output_buf, expected_bytes)
                .map_err(|error| {
                    Error::invalid_input(format!("LZ4 decompression error: {error}"))
                })?;
            if decoded != expected_bytes {
                output_buf.truncate(start);
                return Err(Error::invalid_input(format!(
                    "LZ4 produced {decoded} bytes, expected {expected_bytes}"
                )));
            }
            Ok(())
        }

        fn config(&self) -> CompressionConfig {
            CompressionConfig {
                scheme: CompressionScheme::Lz4,
                level: None,
            }
        }

        fn decompressed_size_of_value(&self, compressed: &[u8]) -> Option<u64> {
            // compress_to_buffer with prepend_size=true writes a 4-byte LE size header.
            let prefix: [u8; 4] = compressed.get(..4)?.try_into().ok()?;
            Some(u32::from_le_bytes(prefix) as u64)
        }

        fn exact_decompressed_size_of_value(&self, compressed: &[u8]) -> Option<u64> {
            let prefix: [u8; 4] = compressed.get(..4)?.try_into().ok()?;
            let uncompressed_size = usize::try_from(u32::from_le_bytes(prefix)).ok()?;
            if uncompressed_size > compressed.len().saturating_mul(255)
                || ::lz4::block::compress_bound(uncompressed_size).is_err()
            {
                return None;
            }
            Some(uncompressed_size as u64)
        }
    }
}

#[derive(Debug, Default)]
pub struct NoopBufferCompressor {}

impl BufferCompressor for NoopBufferCompressor {
    fn compress(&self, input_buf: &[u8], output_buf: &mut Vec<u8>) -> Result<()> {
        output_buf.extend_from_slice(input_buf);
        Ok(())
    }

    fn decompress(&self, input_buf: &[u8], output_buf: &mut Vec<u8>) -> Result<()> {
        output_buf.extend_from_slice(input_buf);
        Ok(())
    }

    fn decompress_exact(
        &self,
        input_buf: &[u8],
        output_buf: &mut Vec<u8>,
        expected_bytes: usize,
    ) -> Result<()> {
        if input_buf.len() != expected_bytes {
            return Err(Error::invalid_input(format!(
                "Uncompressed payload has {} bytes, expected {expected_bytes}",
                input_buf.len()
            )));
        }
        output_buf.extend_from_slice(input_buf);
        Ok(())
    }

    fn config(&self) -> CompressionConfig {
        CompressionConfig {
            scheme: CompressionScheme::None,
            level: None,
        }
    }

    fn decompressed_size_of_value(&self, compressed: &[u8]) -> Option<u64> {
        u64::try_from(compressed.len()).ok()
    }

    fn exact_decompressed_size_of_value(&self, compressed: &[u8]) -> Option<u64> {
        self.decompressed_size_of_value(compressed)
    }
}

pub struct GeneralBufferCompressor {}

impl GeneralBufferCompressor {
    pub fn get_compressor(
        compression_config: CompressionConfig,
    ) -> Result<Box<dyn BufferCompressor>> {
        match compression_config.scheme {
            // FSST has its own compression path and isn't implemented as a generic buffer compressor
            CompressionScheme::Fsst => Err(Error::invalid_input_source(
                "fsst is not usable as a general buffer compressor".into(),
            )),
            CompressionScheme::Zstd => {
                #[cfg(feature = "zstd")]
                {
                    Ok(Box::new(zstd::ZstdBufferCompressor::new(
                        compression_config.level.unwrap_or(0),
                    )))
                }
                #[cfg(not(feature = "zstd"))]
                {
                    Err(Error::invalid_input_source(
                        "package was not built with zstd support".into(),
                    ))
                }
            }
            CompressionScheme::Lz4 => {
                #[cfg(feature = "lz4")]
                {
                    Ok(Box::new(lz4::Lz4BufferCompressor::default()))
                }
                #[cfg(not(feature = "lz4"))]
                {
                    Err(Error::invalid_input_source(
                        "package was not built with lz4 support".into(),
                    ))
                }
            }
            CompressionScheme::None => Ok(Box::new(NoopBufferCompressor {})),
        }
    }
}

/// A block decompressor that first applies general-purpose compression (LZ4/Zstd)
/// before delegating to an inner block decompressor.
#[derive(Debug)]
pub struct GeneralBlockDecompressor {
    inner: Box<dyn BlockDecompressor>,
    compressor: Box<dyn BufferCompressor>,
}

impl GeneralBlockDecompressor {
    pub fn try_new(
        inner: Box<dyn BlockDecompressor>,
        compression: CompressionConfig,
    ) -> Result<Self> {
        let compressor = GeneralBufferCompressor::get_compressor(compression)?;
        Ok(Self { inner, compressor })
    }
}

impl BlockDecompressor for GeneralBlockDecompressor {
    fn decompress(&self, data: Option<LanceBuffer>, num_values: u64) -> Result<DataBlock> {
        let data = require_block_payload(data, "General block compression")?;
        let mut decompressed = Vec::new();
        self.compressor.decompress(&data, &mut decompressed)?;
        self.inner
            .decompress(Some(LanceBuffer::from(decompressed)), num_values)
    }
}

// An encoder which uses generic compression, such as zstd/lz4 to encode buffers
#[derive(Debug)]
pub struct CompressedBufferEncoder {
    pub(crate) compressor: Arc<dyn BufferCompressor>,
    // Runtime compressors normalize levels that they default or ignore. Block descriptors must
    // retain the selected configuration so stable writers preserve those present/absent values.
    block_compression: CompressionConfig,
}

impl Default for CompressedBufferEncoder {
    fn default() -> Self {
        // Pick zstd if available, otherwise lz4, otherwise none
        #[cfg(feature = "zstd")]
        let (scheme, level) = (CompressionScheme::Zstd, Some(0));
        #[cfg(all(feature = "lz4", not(feature = "zstd")))]
        let (scheme, level) = (CompressionScheme::Lz4, None);
        #[cfg(not(any(feature = "zstd", feature = "lz4")))]
        let (scheme, level) = (CompressionScheme::None, None);

        let block_compression = CompressionConfig { scheme, level };
        let compressor =
            Arc::from(GeneralBufferCompressor::get_compressor(block_compression).unwrap());
        Self {
            compressor,
            block_compression,
        }
    }
}

impl CompressedBufferEncoder {
    pub fn try_new(compression_config: CompressionConfig) -> Result<Self> {
        let compressor = Arc::from(GeneralBufferCompressor::get_compressor(compression_config)?);
        Ok(Self {
            compressor,
            block_compression: compression_config,
        })
    }

    pub fn from_scheme(scheme: metadata::CompressionScheme) -> Result<Self> {
        let scheme = CompressionScheme::try_from(scheme)?;
        let block_compression = CompressionConfig {
            scheme,
            level: Some(0),
        };
        Ok(Self {
            compressor: Arc::from(GeneralBufferCompressor::get_compressor(block_compression)?),
            block_compression,
        })
    }
}

impl CompressedBufferEncoder {
    pub fn per_value_compress<T: ArrowNativeType>(
        &self,
        data: &[u8],
        offsets: &[T],
        compressed: &mut Vec<u8>,
    ) -> Result<LanceBuffer> {
        map_values(data, offsets, compressed, &|value, out| {
            self.compressor.compress(value, out)
        })
    }

    async fn per_value_compress_async(
        &self,
        data: VariableWidthBlock,
    ) -> Result<VariableWidthBlock> {
        let data = Arc::new(data);
        match data.bits_per_offset {
            32 => self.per_value_compress_async_typed::<u32>(data).await,
            64 => self.per_value_compress_async_typed::<u64>(data).await,
            bits => Err(Error::invalid_input(format!(
                "Per-value compression does not support variable-width data with {bits}-bit offsets"
            ))),
        }
    }

    async fn per_value_compress_async_typed<T>(
        &self,
        data: Arc<VariableWidthBlock>,
    ) -> Result<VariableWidthBlock>
    where
        T: ArrowNativeType + bytemuck::Pod + Send + Sync + 'static,
    {
        let offsets = data.offsets.borrow_to_typed_view::<T>();
        let total = input_bytes(offsets.as_ref());
        let in_flight = LargePagesInFlight::enter(total);
        let chunks = in_flight.parallelism(total);
        if chunks <= 1 {
            let compressor = self.compressor.clone();
            let chunk_data = data.clone();
            let (compressed, ends) = spawn_cpu(move || {
                compress_chunk::<T>(
                    &chunk_data,
                    compressor.as_ref(),
                    0,
                    offsets_len(&chunk_data)?,
                )
            })
            .await?;
            let offsets = chunk_offsets::<T>(ends)?;
            return Ok(VariableWidthBlock {
                data: LanceBuffer::from(compressed),
                offsets,
                bits_per_offset: data.bits_per_offset,
                num_values: data.num_values,
                block_info: data.block_info.clone(),
            });
        }

        let bounds = chunk_bounds(offsets.as_ref(), chunks);
        let mut chunks = Vec::with_capacity(bounds.len().saturating_sub(1));
        for window in bounds.windows(2) {
            let compressor = self.compressor.clone();
            let chunk_data = data.clone();
            let (lo, hi) = (window[0], window[1]);
            chunks.push(spawn_cpu(move || {
                compress_chunk::<T>(&chunk_data, compressor.as_ref(), lo, hi)
            }));
        }
        let parts = join_all(chunks)
            .await
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        let (compressed, offsets) = spawn_cpu(move || stitch_chunks::<T>(parts)).await?;
        Ok(VariableWidthBlock {
            data: LanceBuffer::from(compressed),
            offsets,
            bits_per_offset: data.bits_per_offset,
            num_values: data.num_values,
            block_info: data.block_info.clone(),
        })
    }

    fn per_value_encoding(&self, bits_per_offset: u8) -> Result<CompressiveEncoding> {
        // TODO: Support setting the level
        // TODO: Support underlying compression of data (e.g. defer to binary encoding for offset bitpacking)
        EncodingUtils::wrapped(
            self.compressor.config(),
            EncodingUtils::variable(EncodingUtils::flat(bits_per_offset as u64)),
        )
    }

    pub fn per_value_decompress<T: ArrowNativeType>(
        &self,
        data: &[u8],
        offsets: &[T],
        decompressed: &mut Vec<u8>,
    ) -> Result<LanceBuffer> {
        let mut new_offsets = Vec::with_capacity(offsets.len());
        new_offsets.push(zero_offset::<T>()?);
        self.push_decompressed_values(
            data,
            offsets,
            decompressed,
            &mut new_offsets,
            |_, value, out| self.compressor.decompress(value, out),
        )?;
        Ok(LanceBuffer::reinterpret_vec(new_offsets))
    }

    fn per_value_decompress_into<T: ArrowNativeType>(
        &self,
        data: &[u8],
        offsets: &[T],
        out_data: &mut Vec<u8>,
        out_offsets: &mut Vec<T>,
    ) -> Result<()> {
        self.push_decompressed_values(data, offsets, out_data, out_offsets, |idx, value, out| {
            let declared = self
                .compressor
                .exact_decompressed_size_of_value(value)
                .ok_or_else(|| {
                    Error::not_supported(
                        "Direct variable-width decompression requires a declared per-value output size"
                            .to_string(),
                    )
                })?;
            let expected_bytes = usize::try_from(declared).map_err(|_| {
                Error::corrupt_file_named(
                    "compressed_variable_width",
                    format!("compressed value {idx} declared output size {declared} exceeds usize"),
                )
            })?;
            self.compressor
                .decompress_exact(value, out, expected_bytes)
                .map_err(|err| {
                    Error::corrupt_file_named(
                        "compressed_variable_width",
                        format!("compressed value {idx} failed exact decompression: {err}"),
                    )
                })
        })
    }

    fn push_decompressed_values<T: ArrowNativeType>(
        &self,
        data: &[u8],
        offsets: &[T],
        out_data: &mut Vec<u8>,
        out_offsets: &mut Vec<T>,
        mut decode_value: impl FnMut(usize, &[u8], &mut Vec<u8>) -> Result<()>,
    ) -> Result<()> {
        for (value_idx, pair) in offsets.windows(2).enumerate() {
            let start = pair[0].to_usize().ok_or_else(|| {
                Error::corrupt_file_named(
                    "compressed_variable_width",
                    format!("compressed value {value_idx} start offset exceeds usize"),
                )
            })?;
            let end = pair[1].to_usize().ok_or_else(|| {
                Error::corrupt_file_named(
                    "compressed_variable_width",
                    format!("compressed value {value_idx} end offset exceeds usize"),
                )
            })?;
            let value = data.get(start..end).ok_or_else(|| {
                Error::corrupt_file_named(
                    "compressed_variable_width",
                    format!(
                        "compressed value {value_idx} range {start}..{end} exceeds {} bytes",
                        data.len()
                    ),
                )
            })?;
            if !value.is_empty() {
                decode_value(value_idx, value, out_data)?;
            }
            out_offsets.push(T::from_usize(out_data.len()).ok_or_else(|| {
                Error::corrupt_file_named(
                    "compressed_variable_width",
                    format!(
                        "decompressed size {} at value {value_idx} does not fit in a {}-bit offset",
                        out_data.len(),
                        std::mem::size_of::<T>() * 8
                    ),
                )
            })?);
        }
        Ok(())
    }
}

/// A page at least this large may be worth the sampling encoders do before choosing a
/// codec. This is a planning heuristic, not the compression fan-out floor below.
pub(crate) const PARALLEL_MIN_BYTES: usize = 8 * 1024 * 1024;
/// Below this many input bytes a page's values are compressed in one CPU task.
///
/// The fan-out floor is lower than [`PARALLEL_MIN_BYTES`]: a one-megabyte page is
/// cheap to split across the pool even though it is too small to justify the
/// sampling those heuristics perform.
pub(crate) const COMPRESSION_PARALLEL_MIN_BYTES: usize = 1024 * 1024;
/// Each parallel compression chunk gets at least this many input bytes.
pub(crate) const COMPRESSION_PARALLEL_MIN_CHUNK_BYTES: usize = 256 * 1024;

/// Pages of at least [`COMPRESSION_PARALLEL_MIN_BYTES`] currently in async general
/// compression.
static LARGE_PAGES_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);

/// Registers a page while it is being compressed. A page splits over the pool only
/// while at most half of it is claimed by other large pages; once concurrent page
/// tasks fill the pool on their own they take the serial loop, which stages and
/// copies nothing.
pub(crate) struct LargePagesInFlight {
    counter: &'static AtomicUsize,
    /// Large pages in flight, this one included; 1 for a small page.
    count: usize,
    registered: bool,
}

impl LargePagesInFlight {
    pub(crate) fn enter(total: usize) -> Self {
        Self::enter_with_counter(total, &LARGE_PAGES_IN_FLIGHT)
    }

    fn enter_with_counter(total: usize, counter: &'static AtomicUsize) -> Self {
        if total < COMPRESSION_PARALLEL_MIN_BYTES {
            return Self {
                counter,
                count: 1,
                registered: false,
            };
        }
        Self {
            counter,
            count: counter.fetch_add(1, Ordering::Relaxed) + 1,
            registered: true,
        }
    }

    pub(crate) fn parallelism(&self, total: usize) -> usize {
        parallelism(total, self.count, get_num_compute_intensive_cpus())
    }
}

impl Drop for LargePagesInFlight {
    fn drop(&mut self) {
        if self.registered {
            self.counter.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

fn input_bytes<T: ArrowNativeType>(offsets: &[T]) -> usize {
    match offsets {
        [first, .., last] => last.as_usize() - first.as_usize(),
        _ => 0,
    }
}

/// Chunks for a page of `total` input bytes when `in_flight` large pages (this one
/// included) share a pool of `cpus` threads. A split page gets `cpus` chunks rather
/// than its share, so it still fills the pool after its neighbours finish; with more
/// than half the pool claimed, staging the chunks costs more than the idle threads
/// would gain (21% at full load in a four-page, four-thread encode).
pub(crate) fn parallelism(total: usize, in_flight: usize, cpus: usize) -> usize {
    if total < COMPRESSION_PARALLEL_MIN_BYTES || in_flight > cpus / 2 {
        return 1;
    }
    cpus.min(total / COMPRESSION_PARALLEL_MIN_CHUNK_BYTES)
        .max(1)
}

/// Chunk boundaries are indices into `offsets`, balanced by input bytes.
pub(crate) fn chunk_bounds<T: ArrowNativeType>(offsets: &[T], chunks: usize) -> Vec<usize> {
    let first = offsets[0].as_usize();
    let total = offsets[offsets.len() - 1].as_usize() - first;
    let target = (total / chunks).max(1);
    let mut bounds = vec![0usize];
    let mut next = first + target;
    for (i, off) in offsets.iter().enumerate().take(offsets.len() - 1).skip(1) {
        if off.as_usize() >= next {
            bounds.push(i);
            next = off.as_usize() + target;
        }
    }
    bounds.push(offsets.len() - 1);
    bounds
}

fn offsets_len(data: &VariableWidthBlock) -> Result<usize> {
    let bytes_per_offset = match data.bits_per_offset {
        32 | 64 => data.bits_per_offset as usize / 8,
        bits => {
            return Err(Error::invalid_input(format!(
                "Per-value compression does not support {bits}-bit offsets"
            )));
        }
    };
    if data.offsets.len() < bytes_per_offset || !data.offsets.len().is_multiple_of(bytes_per_offset)
    {
        return Err(Error::invalid_input(format!(
            "Variable-width offsets buffer has {} bytes for {}-bit offsets",
            data.offsets.len(),
            data.bits_per_offset
        )));
    }
    Ok(data.offsets.len() / bytes_per_offset - 1)
}

fn compress_chunk<T: ArrowNativeType + bytemuck::Pod>(
    data: &VariableWidthBlock,
    compressor: &dyn BufferCompressor,
    lo: usize,
    hi: usize,
) -> Result<(Vec<u8>, Vec<usize>)> {
    let offsets = data.offsets.borrow_to_typed_view::<T>();
    // Sized for incompressible input so the chunk rarely regrows.
    let mut out = Vec::with_capacity(offsets[hi].as_usize() - offsets[lo].as_usize());
    let mut ends = Vec::with_capacity(hi - lo);
    for off in offsets[lo..=hi].windows(2) {
        compressor.compress(&data.data[off[0].as_usize()..off[1].as_usize()], &mut out)?;
        ends.push(out.len());
    }
    Ok((out, ends))
}

fn chunk_offsets<T: ArrowNativeType>(ends: Vec<usize>) -> Result<LanceBuffer> {
    let mut offsets = Vec::with_capacity(ends.len() + 1);
    offsets.push(zero_offset::<T>()?);
    offsets.extend(
        ends.into_iter()
            .map(|end| {
                T::from_usize(end).ok_or_else(|| {
                    Error::internal(format!(
                        "Per-value compressed output size {end} does not fit in a {} bit offset",
                        std::mem::size_of::<T>() * 8
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?,
    );
    Ok(LanceBuffer::reinterpret_vec(offsets))
}

pub(crate) fn stitch_chunks<T: ArrowNativeType>(
    parts: Vec<(Vec<u8>, Vec<usize>)>,
) -> Result<(Vec<u8>, LanceBuffer)> {
    let total = parts.iter().map(|(out, _)| out.len()).sum();
    let num_offsets = parts.iter().map(|(_, ends)| ends.len()).sum::<usize>() + 1;
    let mut output = Vec::with_capacity(total);
    let mut offsets = Vec::with_capacity(num_offsets);
    offsets.push(zero_offset::<T>()?);
    for (part, ends) in parts {
        let base = output.len();
        output.extend_from_slice(&part);
        offsets.extend(
            ends.into_iter()
                .map(|end| {
                    T::from_usize(base + end).ok_or_else(|| {
                        Error::internal(format!(
                            "Per-value compressed output size {} does not fit in a {} bit offset",
                            base + end,
                            std::mem::size_of::<T>() * 8
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()?,
        );
    }
    Ok((output, LanceBuffer::reinterpret_vec(offsets)))
}

fn zero_offset<T: ArrowNativeType>() -> Result<T> {
    T::from_usize(0).ok_or_else(|| Error::internal("zero does not fit in the offset type"))
}

/// Appends the encoded form of one value to the output buffer.
type ValueCodec<'a> = dyn Fn(&[u8], &mut Vec<u8>) -> Result<()> + Sync + 'a;

/// Applies `f` to every value delimited by `offsets`, appending the results to `output`
/// in value order, and returns the output offsets.
fn map_values<T: ArrowNativeType>(
    data: &[u8],
    offsets: &[T],
    output: &mut Vec<u8>,
    f: &ValueCodec<'_>,
) -> Result<LanceBuffer> {
    let mut new_offsets: Vec<T> = Vec::with_capacity(offsets.len());
    new_offsets.push(zero_offset::<T>()?);
    if offsets.len() < 2 {
        return Ok(LanceBuffer::reinterpret_vec(new_offsets));
    }
    for off in offsets.windows(2) {
        f(&data[off[0].as_usize()..off[1].as_usize()], output)?;
        new_offsets.push(T::from_usize(output.len()).ok_or_else(|| {
            Error::internal(format!(
                "Per-value compressed output size {} does not fit in a {} bit offset",
                output.len(),
                std::mem::size_of::<T>() * 8
            ))
        })?);
    }
    Ok(LanceBuffer::reinterpret_vec(new_offsets))
}

impl PerValueCompressor for CompressedBufferEncoder {
    fn compress(&self, data: DataBlock) -> Result<(PerValueDataBlock, CompressiveEncoding)> {
        let data_type = data.name();
        let data = data.as_variable_width().ok_or(Error::internal(format!(
            "Attempt to use CompressedBufferEncoder on data of type {}",
            data_type
        )))?;

        let data_bytes = &data.data;
        let mut compressed = Vec::with_capacity(data_bytes.len());

        let new_offsets = match data.bits_per_offset {
            32 => self.per_value_compress::<u32>(
                data_bytes,
                &data.offsets.borrow_to_typed_slice::<u32>(),
                &mut compressed,
            )?,
            64 => self.per_value_compress::<u64>(
                data_bytes,
                &data.offsets.borrow_to_typed_slice::<u64>(),
                &mut compressed,
            )?,
            _ => unreachable!(),
        };

        let compressed = PerValueDataBlock::Variable(VariableWidthBlock {
            bits_per_offset: data.bits_per_offset,
            data: LanceBuffer::from(compressed),
            offsets: new_offsets,
            num_values: data.num_values,
            block_info: BlockInfo::new(),
        });

        let encoding = self.per_value_encoding(data.bits_per_offset)?;

        Ok((compressed, encoding))
    }

    fn compress_with_validity_async(
        self: Arc<Self>,
        data: DataBlock,
        _validity: Option<arrow_buffer::BooleanBuffer>,
    ) -> BoxFuture<'static, Result<(PerValueDataBlock, CompressiveEncoding)>> {
        async move {
            let data_type = data.name();
            let data = data.as_variable_width().ok_or(Error::internal(format!(
                "Attempt to use CompressedBufferEncoder on data of type {}",
                data_type
            )))?;
            let bits_per_offset = data.bits_per_offset;
            let compressed = self.per_value_compress_async(data).await?;
            let encoding = self.per_value_encoding(bits_per_offset)?;
            Ok((PerValueDataBlock::Variable(compressed), encoding))
        }
        .boxed()
    }
}

/// Number of evenly-spaced values sampled on pages with more than this many
/// values to decide whether a full exact pre-size pass is worthwhile.
const PRESIZE_SAMPLE_COUNT: usize = 8;
/// Minimum trimmed mean decompressed size (bytes) required before running a full
/// exact pre-size pass; short values decode fast enough that a second pass over
/// all offsets outweighs avoiding small reallocations.
const PRESIZE_SAMPLE_MIN_AVG_BYTES: u64 = 4096;

fn value_size<T: ArrowNativeType>(
    data: &[u8],
    start: T,
    end: T,
    size_of: impl FnOnce(&[u8]) -> Option<u64>,
) -> Option<u64> {
    let value_bytes = data.get(start.to_usize()?..end.to_usize()?)?;
    if value_bytes.is_empty() {
        return Some(0);
    }
    size_of(value_bytes)
}

#[cold]
#[inline(never)]
fn sum_exact_sizes_typed<T: ArrowNativeType>(
    compressor: &dyn BufferCompressor,
    data: &[u8],
    offsets: &[T],
) -> Option<u64> {
    let mut total = 0u64;
    for pair in offsets.windows(2) {
        let value_size = value_size(data, pair[0], pair[1], |v| {
            compressor.exact_decompressed_size_of_value(v)
        })?;
        total = total.checked_add(value_size)?;
    }
    Some(total)
}

fn planned_exact_decompressed_len<T: ArrowNativeType>(
    compressor: &dyn BufferCompressor,
    data: &[u8],
    offsets: &[T],
    fallback_cap: usize,
) -> Option<u64> {
    if offsets.first()?.to_usize()? != 0 {
        return None;
    }
    let num_values = offsets.len().saturating_sub(1);
    if num_values <= PRESIZE_SAMPLE_COUNT {
        return sum_exact_sizes_typed(compressor, data, offsets);
    }

    // Sample evenly-spaced values in O(1) time to skip the full pre-scan on
    // short-value pages, pages that already fit in the 2x fallback, legacy raw Zstd
    // streams, or corrupt offsets (which per-value decode validates and rejects).
    // Sampling uses `decompressed_size_of_value` as a cheap heuristic (avoiding
    // per-sample LZ4 bound FFI checks); `sum_exact_sizes_typed` below validates
    // every value with `exact_decompressed_size_of_value` before reserving.
    // Dropping the single largest sample keeps a lone outlier (e.g. at index 0)
    // from pulling the sample mean above the threshold.
    let step = num_values / PRESIZE_SAMPLE_COUNT;
    let mut sample_decompressed = 0u64;
    let mut max_sample = 0u64;
    for i in 0..PRESIZE_SAMPLE_COUNT {
        let idx = i * step;
        let value_size = value_size(data, offsets[idx], offsets[idx + 1], |v| {
            compressor.decompressed_size_of_value(v)
        })?;
        sample_decompressed = sample_decompressed.checked_add(value_size)?;
        max_sample = max_sample.max(value_size);
    }
    let trimmed_count = (PRESIZE_SAMPLE_COUNT - 1) as u64;
    let trimmed_sum = sample_decompressed - max_sample;
    let trimmed_avg = trimmed_sum / trimmed_count;
    let est_decompressed =
        (u128::from(trimmed_sum) * num_values as u128) / u128::from(trimmed_count);
    if trimmed_avg < PRESIZE_SAMPLE_MIN_AVG_BYTES || est_decompressed <= fallback_cap as u128 {
        return None;
    }

    sum_exact_sizes_typed(compressor, data, offsets)
}

// Keep pre-sizing out of `CompressedBufferEncoder::decompress` so LLVM does not
// bloat the function and spill `per_value_decompress` loop registers to the stack.
#[inline(never)]
fn reserve_decompressed_buffer<T: ArrowNativeType>(
    compressor: &dyn BufferCompressor,
    data_bytes: &[u8],
    offsets: &[T],
    bits_per_offset: u8,
) -> Result<Vec<u8>> {
    let fallback_cap = data_bytes.len().saturating_mul(2);
    let capacity =
        match planned_exact_decompressed_len(compressor, data_bytes, offsets, fallback_cap) {
            Some(exact_len) => {
                if bits_per_offset == 32 && exact_len > u32::MAX as u64 {
                    return Err(Error::corrupt_file_named(
                        "compressed_variable_width",
                        format!(
                            "Decompressed buffer length {exact_len} does not fit in a 32-bit offset"
                        ),
                    ));
                }
                usize::try_from(exact_len).map_err(|_| {
                    Error::invalid_input(format!(
                        "Decompressed buffer length {exact_len} exceeds usize"
                    ))
                })?
            }
            // Dense short-value pages, values without a bounded declared size
            // (e.g. legacy raw Zstd frames), or overflowing prefix sums fall back
            // to a heuristic; per-value decode validates and grows as needed.
            None => fallback_cap,
        };
    // Sizes come from the file, so fail to reserve rather than abort on corrupt input.
    let mut decompressed = Vec::new();
    decompressed.try_reserve_exact(capacity).map_err(|err| {
        Error::invalid_input(format!(
            "Cannot reserve {capacity} decompressed bytes: {err}"
        ))
    })?;
    Ok(decompressed)
}

impl VariablePerValueDecompressor for CompressedBufferEncoder {
    fn allocates_output(&self) -> bool {
        true
    }

    fn decompress(&self, data: VariableWidthBlock) -> Result<DataBlock> {
        let data_bytes = &data.data;
        let mut decompressed;

        let new_offsets = match data.bits_per_offset {
            32 => {
                // Validate offset buffer byte length before reserving memory from untrusted input.
                let offsets = offsets_view::<u32>(&data.offsets)?;
                decompressed = reserve_decompressed_buffer(
                    self.compressor.as_ref(),
                    data_bytes,
                    offsets.as_ref(),
                    32,
                )?;
                self.per_value_decompress(data_bytes, offsets.as_ref(), &mut decompressed)?
            }
            64 => {
                let offsets = offsets_view::<u64>(&data.offsets)?;
                decompressed = reserve_decompressed_buffer(
                    self.compressor.as_ref(),
                    data_bytes,
                    offsets.as_ref(),
                    64,
                )?;
                self.per_value_decompress(data_bytes, offsets.as_ref(), &mut decompressed)?
            }
            bits => {
                return Err(Error::corrupt_file_named(
                    "compressed_variable_width",
                    format!("Unsupported bits_per_offset: {bits}"),
                ));
            }
        };
        Ok(DataBlock::VariableWidth(VariableWidthBlock {
            bits_per_offset: data.bits_per_offset,
            data: LanceBuffer::from(decompressed),
            offsets: new_offsets,
            num_values: data.num_values,
            block_info: BlockInfo::new(),
        }))
    }

    fn appended_size(&self, data: &[u8], offsets_bytes: &[u8], bits_per_offset: u8) -> Option<u64> {
        if read_offset(offsets_bytes, 0, bits_per_offset)? != 0 {
            return None;
        }
        sum_decompressed_sizes(data, offsets_bytes, bits_per_offset, |value| {
            self.compressor.exact_decompressed_size_of_value(value)
        })
    }

    fn decompress_into(
        &self,
        data: VariableWidthBlock,
        out_data: &mut Vec<u8>,
        out_offsets: &mut VariableWidthOffsets,
    ) -> Result<()> {
        match (data.bits_per_offset, out_offsets) {
            (32, VariableWidthOffsets::U32(offsets)) => {
                let src_offsets = offsets_view::<u32>(&data.offsets)?;
                self.per_value_decompress_into(&data.data, src_offsets.as_ref(), out_data, offsets)
            }
            (64, VariableWidthOffsets::U64(offsets)) => {
                let src_offsets = offsets_view::<u64>(&data.offsets)?;
                self.per_value_decompress_into(&data.data, src_offsets.as_ref(), out_data, offsets)
            }
            (bits, _) => Err(Error::invalid_input(format!(
                "Destination offsets do not match the compressed block's {bits}-bit offsets"
            ))),
        }
    }

    fn decompressed_size(
        &self,
        data: &[u8],
        offsets_bytes: &[u8],
        bits_per_offset: u8,
    ) -> Option<u64> {
        sum_decompressed_sizes(data, offsets_bytes, bits_per_offset, |value| {
            self.compressor.decompressed_size_of_value(value)
        })
    }
}

fn offsets_view<T: ArrowNativeType + bytemuck::Pod>(offsets: &LanceBuffer) -> Result<Cow<'_, [T]>> {
    let bytes_per_offset = std::mem::size_of::<T>();
    if !offsets.len().is_multiple_of(bytes_per_offset) {
        return Err(Error::corrupt_file_named(
            "compressed_variable_width",
            format!(
                "{}-bit offsets buffer length {} is not a multiple of {bytes_per_offset}",
                bytes_per_offset * 8,
                offsets.len()
            ),
        ));
    }
    Ok(offsets.borrow_to_typed_view::<T>())
}

fn sum_decompressed_sizes(
    data: &[u8],
    offsets_bytes: &[u8],
    bits_per_offset: u8,
    size_of_value: impl Fn(&[u8]) -> Option<u64>,
) -> Option<u64> {
    // Iterate the per-value offset pairs and sum frame-header sizes.
    // Each value was independently compressed so each has its own frame header.
    if !matches!(bits_per_offset, 32 | 64)
        || !offsets_bytes
            .len()
            .is_multiple_of(bits_per_offset as usize / 8)
    {
        return None;
    }
    let bytes_per_offset = bits_per_offset as usize / 8;
    let num_offsets = offsets_bytes.len() / bytes_per_offset;
    if num_offsets < 2 {
        return Some(0);
    }

    let base = usize::try_from(read_offset(offsets_bytes, 0, bits_per_offset)?).ok()?;
    let mut total = 0u64;
    for i in 0..num_offsets - 1 {
        let start = usize::try_from(read_offset(offsets_bytes, i, bits_per_offset)?).ok()?;
        let end = usize::try_from(read_offset(offsets_bytes, i + 1, bits_per_offset)?).ok()?;
        // Rebase: offsets stored in self.offsets are absolute into self.data, but
        // offsets_bytes here is the raw slice starting at offset_starts[row_start],
        // so the first offset value is the base we subtract.
        let val_start = start.checked_sub(base)?;
        let val_end = end.checked_sub(base)?;
        if val_start == val_end {
            // Null / zero-length value — contributes 0 decompressed bytes.
            continue;
        }
        let value_bytes = data.get(val_start..val_end)?;
        total = total.checked_add(size_of_value(value_bytes)?)?;
    }
    Some(total)
}

/// Read an offset value (u32 or u64) from a packed byte slice at position `idx`.
fn read_offset(offsets_bytes: &[u8], idx: usize, bits_per_offset: u8) -> Option<u64> {
    if !matches!(bits_per_offset, 32 | 64) {
        return None;
    }
    let bpo = bits_per_offset as usize / 8;
    let start = idx.checked_mul(bpo)?;
    let end = start.checked_add(bpo)?;
    let bytes = offsets_bytes.get(start..end)?;
    Some(match bits_per_offset {
        32 => u32::from_le_bytes(bytes.try_into().ok()?) as u64,
        64 => u64::from_le_bytes(bytes.try_into().ok()?),
        _ => return None,
    })
}

impl BlockCompressor for CompressedBufferEncoder {
    fn compress(&self, data: DataBlock) -> Result<(Option<LanceBuffer>, CompressiveEncoding)> {
        let (encoded, inner_encoding) = match data {
            DataBlock::FixedWidth(fixed_width) => (
                fixed_width.data,
                EncodingUtils::flat(fixed_width.bits_per_value),
            ),
            DataBlock::VariableWidth(variable_width) => {
                // Wrap VariableEncoder to handle the encoding
                let encoder = VariableEncoder::default();
                let (payload, encoding) =
                    BlockCompressor::compress(&encoder, DataBlock::VariableWidth(variable_width))?;
                (
                    payload.ok_or_else(|| {
                        Error::internal(
                            "VariableEncoder returned no payload for general compression"
                                .to_string(),
                        )
                    })?,
                    encoding,
                )
            }
            _ => {
                return Err(Error::invalid_input_source(
                    "Unsupported data block type".into(),
                ));
            }
        };

        let mut compressed = Vec::new();
        self.compressor.compress(&encoded, &mut compressed)?;
        Ok((
            Some(LanceBuffer::from(compressed)),
            EncodingUtils::wrapped(self.block_compression, inner_encoding)?,
        ))
    }
}

impl BlockDecompressor for CompressedBufferEncoder {
    fn decompress(&self, data: Option<LanceBuffer>, num_values: u64) -> Result<DataBlock> {
        let data = require_block_payload(data, "Compressed variable block")?;
        let mut decompressed = Vec::new();
        self.compressor.decompress(&data, &mut decompressed)?;

        // Delegate to BinaryBlockDecompressor which handles the inline metadata
        let inner_decoder = BinaryBlockDecompressor::default();
        inner_decoder.decompress(Some(LanceBuffer::from(decompressed)), num_values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    #[test]
    fn test_default_decompress_exact_allows_replacing_nonempty_buffer() {
        #[derive(Debug)]
        struct ReplacingCompressor;

        impl BufferCompressor for ReplacingCompressor {
            fn compress(&self, input_buf: &[u8], output_buf: &mut Vec<u8>) -> Result<()> {
                output_buf.clear();
                output_buf.extend_from_slice(input_buf);
                Ok(())
            }

            fn decompress(&self, input_buf: &[u8], output_buf: &mut Vec<u8>) -> Result<()> {
                output_buf.clear();
                output_buf.extend_from_slice(input_buf);
                Ok(())
            }

            fn config(&self) -> CompressionConfig {
                CompressionConfig::new(CompressionScheme::None, None)
            }
        }

        let compressor = ReplacingCompressor;
        assert_eq!(compressor.exact_decompressed_size_of_value(b"abc"), None);

        let mut output = vec![b'x'; 8];
        compressor.decompress_exact(b"abc", &mut output, 3).unwrap();
        assert_eq!(output, b"abc");

        let mut mismatch_output = vec![b'x'; 8];
        let error = compressor
            .decompress_exact(b"abc", &mut mismatch_output, 4)
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("produced 3 bytes, expected 4"));
    }

    #[test]
    fn test_large_pages_in_flight_raii_cleanup() {
        static TEST_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);

        // Pages smaller than COMPRESSION_PARALLEL_MIN_BYTES must not touch the counter.
        let small = LargePagesInFlight::enter_with_counter(
            COMPRESSION_PARALLEL_MIN_BYTES - 1,
            &TEST_IN_FLIGHT,
        );
        assert_eq!(small.count, 1);
        assert_eq!(TEST_IN_FLIGHT.load(Ordering::Relaxed), 0);
        drop(small);
        assert_eq!(TEST_IN_FLIGHT.load(Ordering::Relaxed), 0);

        // Concurrent large pages increment and release on normal scope exit.
        {
            let first = LargePagesInFlight::enter_with_counter(
                COMPRESSION_PARALLEL_MIN_BYTES,
                &TEST_IN_FLIGHT,
            );
            assert_eq!(first.count, 1);
            assert_eq!(TEST_IN_FLIGHT.load(Ordering::Relaxed), 1);

            let second = LargePagesInFlight::enter_with_counter(
                COMPRESSION_PARALLEL_MIN_BYTES * 2,
                &TEST_IN_FLIGHT,
            );
            assert_eq!(second.count, 2);
            assert_eq!(TEST_IN_FLIGHT.load(Ordering::Relaxed), 2);
        }
        assert_eq!(TEST_IN_FLIGHT.load(Ordering::Relaxed), 0);

        // Early error return releases the guard.
        fn fail_with_guard(counter: &'static AtomicUsize) -> Result<()> {
            let _guard =
                LargePagesInFlight::enter_with_counter(COMPRESSION_PARALLEL_MIN_BYTES, counter);
            assert_eq!(counter.load(Ordering::Relaxed), 1);
            Err(Error::internal("simulated compression error"))?;
            Ok(())
        }
        let err_res = fail_with_guard(&TEST_IN_FLIGHT);
        assert!(matches!(err_res, Err(Error::Internal { .. })));
        assert_eq!(TEST_IN_FLIGHT.load(Ordering::Relaxed), 0);

        // Panic unwind also releases the guard.
        let unwind = std::panic::catch_unwind(|| {
            let _guard = LargePagesInFlight::enter_with_counter(
                COMPRESSION_PARALLEL_MIN_BYTES,
                &TEST_IN_FLIGHT,
            );
            assert_eq!(TEST_IN_FLIGHT.load(Ordering::Relaxed), 1);
            panic!("simulated compression panic");
        });
        assert!(unwind.is_err());
        assert_eq!(TEST_IN_FLIGHT.load(Ordering::Relaxed), 0);
    }

    #[rstest::rstest]
    #[case::small_page(COMPRESSION_PARALLEL_MIN_BYTES - 1, 1, 64, 1)]
    #[case::one_mib_page(1 << 20, 1, 8, 4)]
    #[case::two_mib_page(2 << 20, 1, 8, 8)]
    #[case::alone(64 << 20, 1, 8, 8)]
    #[case::bounded_by_chunk_size(4 << 20, 1, 64, 16)]
    #[case::bounded_by_pool(16 << 20, 1, 64, 64)]
    #[case::half_pool_free(64 << 20, 4, 8, 8)]
    #[case::pool_mostly_claimed(64 << 20, 5, 8, 1)]
    #[case::pool_oversubscribed(64 << 20, 20, 8, 1)]
    #[case::single_thread(64 << 20, 1, 1, 1)]
    fn test_parallelism(
        #[case] total: usize,
        #[case] in_flight: usize,
        #[case] cpus: usize,
        #[case] expected: usize,
    ) {
        assert_eq!(parallelism(total, in_flight, cpus), expected);
    }

    async fn assert_async_per_value_matches_sequential<T>(bits_per_offset: u8)
    where
        T: ArrowNativeType + bytemuck::Pod + Send + Sync + std::fmt::Debug + 'static,
    {
        let encoder = CompressedBufferEncoder::default();
        // 2560 values of ~4 KiB (10 MiB total) cross COMPRESSION_PARALLEL_MIN_BYTES.
        let mut data = Vec::new();
        let mut offsets = vec![T::from_usize(0).unwrap()];
        for i in 0..2560u32 {
            let len = if i % 7 == 0 {
                0
            } else {
                4000 + (i % 200) as usize
            };
            data.extend((0..len).map(|j| ((i as usize * 31 + j * 7) % 251) as u8));
            offsets.push(T::from_usize(data.len()).unwrap());
        }
        let mut seq = Vec::new();
        let seq_offsets = map_values(&data, &offsets, &mut seq, &|v, out| {
            encoder.compressor.compress(v, out)
        })
        .unwrap();
        let data_block = DataBlock::VariableWidth(VariableWidthBlock {
            data: LanceBuffer::from(data.clone()),
            offsets: LanceBuffer::reinterpret_vec(offsets.clone()),
            bits_per_offset,
            num_values: (offsets.len() - 1) as u64,
            block_info: BlockInfo::new(),
        });
        let (compressed, _) =
            PerValueCompressor::compress_with_validity_async(Arc::new(encoder), data_block, None)
                .await
                .unwrap();
        let PerValueDataBlock::Variable(compressed) = compressed else {
            panic!("expected variable-width output");
        };
        assert_eq!(seq, compressed.data.as_ref());
        assert_eq!(
            seq_offsets.borrow_to_typed_slice::<T>().as_ref(),
            compressed.offsets.borrow_to_typed_slice::<T>().as_ref()
        );

        let compressed_offsets = compressed.offsets.borrow_to_typed_slice::<T>();
        let mut back = Vec::new();
        let back_offsets = CompressedBufferEncoder::default()
            .per_value_decompress(
                compressed.data.as_ref(),
                compressed_offsets.as_ref(),
                &mut back,
            )
            .unwrap();
        assert_eq!(back, data);
        assert_eq!(
            back_offsets.borrow_to_typed_slice::<T>().as_ref(),
            offsets.as_slice()
        );
    }

    #[test_log::test(tokio::test)]
    async fn test_per_value_parallel_matches_sequential_u32() {
        assert_async_per_value_matches_sequential::<u32>(32).await;
    }

    #[test_log::test(tokio::test)]
    async fn test_per_value_parallel_matches_sequential_u64() {
        assert_async_per_value_matches_sequential::<u64>(64).await;
    }

    #[test]
    fn test_compression_scheme_from_str() {
        assert_eq!(
            CompressionScheme::from_str("none").unwrap(),
            CompressionScheme::None
        );
        assert_eq!(
            CompressionScheme::from_str("zstd").unwrap(),
            CompressionScheme::Zstd
        );
    }

    #[test]
    fn test_compression_scheme_from_str_invalid() {
        assert!(CompressionScheme::from_str("invalid").is_err());
    }

    #[test]
    fn test_decompress_into_rejects_unaligned_offsets_and_nonzero_appended_start() {
        let encoder =
            CompressedBufferEncoder::try_new(CompressionConfig::new(CompressionScheme::None, None))
                .unwrap();

        let bad_u32 = VariableWidthBlock {
            bits_per_offset: 32,
            data: LanceBuffer::from(b"abc".to_vec()),
            offsets: LanceBuffer::from(vec![0_u8; 5]),
            num_values: 1,
            block_info: BlockInfo::new(),
        };
        let mut out_data = Vec::new();
        let mut out_offsets = VariableWidthOffsets::U32(vec![0]);
        let err = encoder
            .decompress_into(bad_u32, &mut out_data, &mut out_offsets)
            .unwrap_err();
        assert!(
            matches!(err, Error::CorruptFile { .. }),
            "unexpected: {err}"
        );
        assert!(
            err.to_string()
                .contains("32-bit offsets buffer length 5 is not a multiple of 4"),
            "unexpected: {err}"
        );

        let bad_u64 = VariableWidthBlock {
            bits_per_offset: 64,
            data: LanceBuffer::from(b"abc".to_vec()),
            offsets: LanceBuffer::from(vec![0_u8; 10]),
            num_values: 1,
            block_info: BlockInfo::new(),
        };
        let mut out_offsets_64 = VariableWidthOffsets::U64(vec![0]);
        let err = encoder
            .decompress_into(bad_u64, &mut out_data, &mut out_offsets_64)
            .unwrap_err();
        assert!(
            matches!(err, Error::CorruptFile { .. }),
            "unexpected: {err}"
        );
        assert!(
            err.to_string()
                .contains("64-bit offsets buffer length 10 is not a multiple of 8"),
            "unexpected: {err}"
        );

        let nonzero_start_offsets: Vec<u8> =
            [4_u32, 8].into_iter().flat_map(u32::to_le_bytes).collect();
        assert_eq!(
            encoder.appended_size(b"abcdefgh", &nonzero_start_offsets, 32),
            None
        );
    }

    #[cfg(any(feature = "lz4", feature = "zstd"))]
    fn plan_exact_len(
        encoder: &CompressedBufferEncoder,
        block: &VariableWidthBlock,
    ) -> Option<u64> {
        let fallback_cap = block.data.len() * 2;
        match block.bits_per_offset {
            32 => planned_exact_decompressed_len(
                encoder.compressor.as_ref(),
                &block.data,
                offsets_view::<u32>(&block.offsets).unwrap().as_ref(),
                fallback_cap,
            ),
            64 => planned_exact_decompressed_len(
                encoder.compressor.as_ref(),
                &block.data,
                offsets_view::<u64>(&block.offsets).unwrap().as_ref(),
                fallback_cap,
            ),
            _ => unreachable!(),
        }
    }

    #[cfg(any(feature = "lz4", feature = "zstd"))]
    fn compress_test_block<T: ArrowNativeType>(
        encoder: &CompressedBufferEncoder,
        rows: usize,
        width: usize,
        outlier: Option<(usize, usize)>,
        bits_per_offset: u8,
    ) -> (Vec<u8>, VariableWidthBlock) {
        let extra = outlier.map_or(0, |(_, len)| len);
        let input: Vec<u8> = (0..rows * width + extra).map(|i| (i % 251) as u8).collect();
        let mut cursor = 0usize;
        let mut offs = Vec::with_capacity(rows + 1);
        offs.push(T::from_usize(0).unwrap());
        for i in 0..rows {
            cursor += width + usize::from(outlier.map(|(idx, _)| idx) == Some(i)) * extra;
            offs.push(T::from_usize(cursor).unwrap());
        }
        let mut compressed = Vec::new();
        let offsets = encoder
            .per_value_compress(&input, &offs, &mut compressed)
            .unwrap();
        let block = VariableWidthBlock {
            bits_per_offset,
            data: LanceBuffer::from(compressed),
            offsets,
            num_values: rows as u64,
            block_info: BlockInfo::new(),
        };
        (input, block)
    }

    #[cfg(any(feature = "lz4", feature = "zstd"))]
    #[rstest::rstest]
    #[case::small_count_u32(4, 16 * 1024, None, 32, true)]
    #[case::small_count_u64(4, 16 * 1024, None, 64, true)]
    #[case::large_64x8k_u32(64, 8 * 1024, None, 32, true)]
    #[case::large_64x8k_u64(64, 8 * 1024, None, 64, true)]
    #[case::large_512x16k_u32(512, 16 * 1024, None, 32, true)]
    #[case::short_256x128(256, 128, None, 32, false)]
    #[case::short_4096x128(4096, 128, None, 32, false)]
    #[case::outlier_at_zero(4096, 128, Some((0, 64 * 1024)), 32, false)]
    fn test_single_page_decompress_presize_policy(
        #[case] rows: usize,
        #[case] width: usize,
        #[case] outlier: Option<(usize, usize)>,
        #[case] bits_per_offset: u8,
        #[case] expect_exact: bool,
    ) {
        let schemes: &[CompressionScheme] = &[
            #[cfg(feature = "lz4")]
            CompressionScheme::Lz4,
            #[cfg(feature = "zstd")]
            CompressionScheme::Zstd,
        ];
        for &scheme in schemes {
            let encoder =
                CompressedBufferEncoder::try_new(CompressionConfig::new(scheme, Some(0))).unwrap();
            let (input, block) = match bits_per_offset {
                32 => compress_test_block::<u32>(&encoder, rows, width, outlier, 32),
                64 => compress_test_block::<u64>(&encoder, rows, width, outlier, 64),
                _ => unreachable!(),
            };
            let planned = plan_exact_len(&encoder, &block);
            if expect_exact {
                assert!(block.data.len() * 2 < input.len());
                assert_eq!(planned, Some(input.len() as u64));
            } else {
                assert_eq!(planned, None);
            }

            let decoded = VariablePerValueDecompressor::decompress(&encoder, block)
                .unwrap()
                .as_variable_width()
                .unwrap();
            assert_eq!(decoded.data.as_ref(), input.as_slice());
            if expect_exact {
                assert_eq!(decoded.data.into_buffer().capacity(), input.len());
            }
        }
    }

    #[cfg(feature = "zstd")]
    #[rstest::rstest]
    #[case::small_count(4, 8 * 1024)]
    #[case::dense(16, 8 * 1024)]
    fn test_single_page_decompress_raw_zstd_stream_fallback(
        #[case] rows: usize,
        #[case] width: usize,
    ) {
        let encoder = CompressedBufferEncoder::try_new(CompressionConfig::new(
            CompressionScheme::Zstd,
            Some(0),
        ))
        .unwrap();
        let mut expected = Vec::with_capacity(rows * width);
        let mut compressed = Vec::new();
        let mut offsets = vec![0u32];
        for i in 0..rows {
            let value: Vec<u8> = (0..width).map(|j| ((i * 17 + j) % 251) as u8).collect();
            expected.extend_from_slice(&value);
            // Mix a raw bulk frame (known content size) with streaming raw frames (unknown size).
            let frame = if i == 0 {
                let frame = ::zstd::bulk::compress(&value, 0).unwrap();
                assert_eq!(
                    ::zstd::zstd_safe::get_frame_content_size(&frame).unwrap(),
                    Some(width as u64)
                );
                frame
            } else {
                let mut stream_enc = ::zstd::stream::Encoder::new(Vec::new(), 0).unwrap();
                stream_enc.include_contentsize(false).unwrap();
                std::io::Write::write_all(&mut stream_enc, &value).unwrap();
                let frame = stream_enc.finish().unwrap();
                assert_eq!(
                    ::zstd::zstd_safe::get_frame_content_size(&frame).unwrap(),
                    None
                );
                frame
            };
            compressed.extend_from_slice(&frame);
            offsets.push(compressed.len() as u32);
        }

        let block = VariableWidthBlock {
            bits_per_offset: 32,
            data: LanceBuffer::from(compressed),
            offsets: LanceBuffer::reinterpret_vec(offsets),
            num_values: rows as u64,
            block_info: BlockInfo::new(),
        };
        assert_eq!(plan_exact_len(&encoder, &block), None);
        let decoded = VariablePerValueDecompressor::decompress(&encoder, block)
            .unwrap()
            .as_variable_width()
            .unwrap();
        assert_eq!(decoded.data.as_ref(), expected.as_slice());
    }

    #[test]
    fn test_single_page_decompress_rejects_corrupt_offset_metadata() {
        let encoder =
            CompressedBufferEncoder::try_new(CompressionConfig::new(CompressionScheme::None, None))
                .unwrap();

        for (bits_per_offset, offset_bytes, expected_msg) in [
            (16, vec![0_u8; 4], "Unsupported bits_per_offset: 16"),
            (32, vec![0_u8; 5], "32-bit offsets buffer length 5"),
            (64, vec![0_u8; 10], "64-bit offsets buffer length 10"),
        ] {
            let block = VariableWidthBlock {
                bits_per_offset,
                data: LanceBuffer::from(b"abc".to_vec()),
                offsets: LanceBuffer::from(offset_bytes),
                num_values: 1,
                block_info: BlockInfo::new(),
            };
            let err = VariablePerValueDecompressor::decompress(&encoder, block).unwrap_err();
            assert!(
                matches!(err, Error::CorruptFile { .. }),
                "unexpected: {err}"
            );
            assert!(err.to_string().contains(expected_msg), "unexpected: {err}");
        }
    }

    #[cfg(feature = "zstd")]
    #[test]
    fn test_single_page_decompress_rejects_corrupt_declared_lengths() {
        let encoder = CompressedBufferEncoder::try_new(CompressionConfig::new(
            CompressionScheme::Zstd,
            Some(0),
        ))
        .unwrap();

        // 32-bit page whose exact decompressed sum exceeds u32::MAX fails before reserving.
        let mut u32_overflow_data = (u32::MAX as u64).to_le_bytes().to_vec();
        u32_overflow_data.extend_from_slice(&1_u64.to_le_bytes());
        let u32_block = VariableWidthBlock {
            bits_per_offset: 32,
            data: LanceBuffer::from(u32_overflow_data),
            offsets: LanceBuffer::reinterpret_vec(vec![0_u32, 8, 16]),
            num_values: 2,
            block_info: BlockInfo::new(),
        };
        let err = VariablePerValueDecompressor::decompress(&encoder, u32_block).unwrap_err();
        assert!(
            matches!(err, Error::CorruptFile { .. }),
            "unexpected: {err}"
        );
        assert!(err.to_string().contains("does not fit in a 32-bit offset"));

        // 64-bit page with an unallocatable Zstd length prefix fails via try_reserve_exact.
        let u64_block = VariableWidthBlock {
            bits_per_offset: 64,
            data: LanceBuffer::from((isize::MAX as u64).to_le_bytes().to_vec()),
            offsets: LanceBuffer::reinterpret_vec(vec![0_u64, 8]),
            num_values: 1,
            block_info: BlockInfo::new(),
        };
        let err = VariablePerValueDecompressor::decompress(&encoder, u64_block).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }),
            "unexpected: {err}"
        );
        assert!(err.to_string().contains("Cannot reserve"));
    }

    #[cfg(feature = "zstd")]
    mod zstd {
        use std::io::Write;
        use std::sync::Arc;

        use super::*;
        use crate::encodings::physical::block::zstd::ZstdBufferCompressor;

        #[test]
        fn test_compress_zstd_with_length_prefixed() {
            let compressor = ZstdBufferCompressor::new(0);
            let input_data = b"Hello, world!";
            let mut compressed_data = Vec::new();

            compressor
                .compress(input_data, &mut compressed_data)
                .unwrap();
            let mut decompressed_data = Vec::new();
            compressor
                .decompress(&compressed_data, &mut decompressed_data)
                .unwrap();
            assert_eq!(input_data, decompressed_data.as_slice());
        }

        /// Deterministic pseudo-random bytes (xorshift64), so inputs are reproducible
        /// without a test-only RNG dependency.
        fn pseudo_random_bytes(seed: u64, len: usize) -> Vec<u8> {
            let mut state = seed | 1;
            (0..len)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    state as u8
                })
                .collect()
        }

        /// Inputs covering the shapes zstd treats differently: empty, tiny,
        /// incompressible, highly repetitive, and all-zero, up to 1 MiB.
        fn zstd_test_inputs() -> Vec<Vec<u8>> {
            let mut inputs = Vec::new();
            for (i, &size) in [0usize, 1, 7, 64, 4095, 65_536, 1 << 20].iter().enumerate() {
                inputs.push(pseudo_random_bytes(i as u64 + 1, size));
                inputs.push((0..size).map(|j| b"lance zstd "[j % 11]).collect());
                inputs.push(vec![0u8; size]);
            }
            inputs
        }

        /// A length-prefixed frame built with the `zstd` crate directly, independent
        /// of `ZstdBufferCompressor`: the on-disk layout the decompressor must read.
        fn reference_frame(input: &[u8], level: i32) -> Vec<u8> {
            let mut frame = (input.len() as u64).to_le_bytes().to_vec();
            frame.extend(::zstd::bulk::compress(input, level).unwrap());
            frame
        }

        /// Compression and decompression append into the buffer's spare capacity
        /// without zero-filling it first. Round-trip across sizes (including empty
        /// and incompressible inputs), levels, pre-existing buffer contents, and
        /// spare capacity left over from earlier writes; the prefix must survive
        /// and every byte past it must be exactly what zstd produced.
        #[test]
        fn test_zstd_append_into_spare_capacity_round_trips() {
            for level in [0, 1, 3, 9] {
                let compressor = ZstdBufferCompressor::new(level);
                for input in zstd_test_inputs() {
                    let prefix = b"existing-prefix".to_vec();
                    let mut compressed = Vec::with_capacity(prefix.len() + 3);
                    compressed.extend_from_slice(&prefix);
                    compressor.compress(&input, &mut compressed).unwrap();
                    assert_eq!(&compressed[..prefix.len()], &prefix[..]);

                    let mut decompressed = Vec::with_capacity(4);
                    decompressed.extend_from_slice(b"xy");
                    compressor
                        .decompress(&compressed[prefix.len()..], &mut decompressed)
                        .unwrap();
                    assert_eq!(&decompressed[..2], b"xy");
                    assert_eq!(&decompressed[2..], &input[..]);
                }
            }
        }

        /// The written bytes are exactly what one-shot zstd produces for the same
        /// level, behind the same 8-byte length prefix, so appending into spare
        /// capacity cannot change what lands on disk.
        #[test]
        fn test_zstd_compress_output_matches_reference_frame() {
            for level in [0, 1, 3, 9, 19] {
                let compressor = ZstdBufferCompressor::new(level);
                for input in zstd_test_inputs() {
                    let mut compressed = Vec::new();
                    compressor.compress(&input, &mut compressed).unwrap();
                    assert_eq!(
                        compressed,
                        reference_frame(&input, level),
                        "level {level}, {} input bytes",
                        input.len()
                    );
                }
            }
        }

        /// Frames written by plain zstd decode through `decompress`, and frames
        /// written by `compress` decode with plain zstd.
        #[test]
        fn test_zstd_interoperates_with_plain_zstd() {
            let compressor = ZstdBufferCompressor::new(3);
            for input in zstd_test_inputs() {
                let mut decompressed = Vec::new();
                compressor
                    .decompress(&reference_frame(&input, 3), &mut decompressed)
                    .unwrap();
                assert_eq!(decompressed, input);

                let mut compressed = Vec::new();
                compressor.compress(&input, &mut compressed).unwrap();
                let plain = ::zstd::bulk::decompress(&compressed[8..], input.len()).unwrap();
                assert_eq!(plain, input);
            }
        }

        /// A length prefix that disagrees with the frame is an error in both
        /// directions, and the output buffer is left exactly as it was passed in
        /// (including when the frame is longer and fits in over-reserved capacity).
        #[test]
        fn test_zstd_decompress_length_mismatch_errors_and_preserves_buffer() {
            let compressor = ZstdBufferCompressor::new(0);
            let input = pseudo_random_bytes(7, 10_000);
            let frame = reference_frame(&input, 3);
            for declared in [0u64, 1, 9_999, 10_001, 20_000] {
                let mut bad = frame.clone();
                bad[..8].copy_from_slice(&declared.to_le_bytes());
                for spare in [0usize, 64 * 1024] {
                    let mut output = Vec::with_capacity(4 + spare);
                    output.extend_from_slice(b"keep");
                    assert!(
                        compressor.decompress(&bad, &mut output).is_err(),
                        "declared {declared} bytes for a {}-byte frame must fail",
                        input.len()
                    );
                    assert_eq!(output, b"keep", "declared {declared}, spare {spare}");
                }
            }
        }

        /// A length prefix too large to allocate is an error, not a panic or an abort.
        #[test]
        fn test_zstd_decompress_rejects_unallocatable_length_prefix() {
            let compressor = ZstdBufferCompressor::new(0);
            let mut bad = reference_frame(b"bounded", 3);
            for declared in [u64::MAX, isize::MAX as u64] {
                bad[..8].copy_from_slice(&declared.to_le_bytes());
                let mut output = b"keep".to_vec();
                assert!(compressor.decompress(&bad, &mut output).is_err());
                assert_eq!(output, b"keep");
            }
        }

        /// Corrupted or truncated frames fail without exposing any bytes.
        #[test]
        fn test_zstd_decompress_corrupt_frame_errors_and_preserves_buffer() {
            let compressor = ZstdBufferCompressor::new(0);
            let input = pseudo_random_bytes(11, 50_000);
            let frame = reference_frame(&input, 3);
            let mut corrupted = frame.clone();
            corrupted[8..12].copy_from_slice(&[0, 0, 0, 0]);
            let truncated = frame[..frame.len() / 2].to_vec();
            for bad in [corrupted, truncated] {
                let mut output = b"keep".to_vec();
                assert!(compressor.decompress(&bad, &mut output).is_err());
                assert_eq!(output, b"keep");
            }
        }

        /// The per-thread decompression context is reset for every frame: a failed
        /// frame does not poison the next one, and frames of very different sizes
        /// decode correctly back to back on the same thread.
        #[test]
        fn test_zstd_decompressor_context_reuse_on_one_thread() {
            let compressor = ZstdBufferCompressor::new(0);
            let big = pseudo_random_bytes(3, 1 << 20);
            let tiny = b"x".to_vec();
            let empty = Vec::new();
            let mut corrupt = reference_frame(&big, 3);
            corrupt[8..12].copy_from_slice(&[0, 0, 0, 0]);
            for input in [&big, &tiny, &empty, &big, &tiny] {
                let mut scratch = Vec::new();
                assert!(compressor.decompress(&corrupt, &mut scratch).is_err());
                let mut output = Vec::new();
                compressor
                    .decompress(&reference_frame(input, 3), &mut output)
                    .unwrap();
                assert_eq!(&output, input);
            }
        }

        /// Many threads decompress concurrently through one shared compressor; each
        /// thread uses its own context and every frame decodes to its input.
        #[test]
        fn test_zstd_decompress_concurrently_from_many_threads() {
            let compressor = Arc::new(ZstdBufferCompressor::new(0));
            let handles: Vec<_> = (0..8u64)
                .map(|thread| {
                    let compressor = Arc::clone(&compressor);
                    std::thread::spawn(move || {
                        for i in 0..64u64 {
                            let len = ((thread * 64 + i) * 7919 % 200_000) as usize;
                            let input = pseudo_random_bytes(thread * 1000 + i, len);
                            let mut compressed = Vec::new();
                            compressor.compress(&input, &mut compressed).unwrap();
                            let mut output = Vec::new();
                            compressor.decompress(&compressed, &mut output).unwrap();
                            assert_eq!(output, input);
                        }
                    })
                })
                .collect();
            for handle in handles {
                handle.join().unwrap();
            }
        }

        /// Output buffers with no spare capacity (every append must grow the
        /// allocation) and with far more capacity than needed both produce the
        /// same bytes, with the length covering only what zstd wrote.
        #[test]
        fn test_zstd_output_buffer_capacity_edges() {
            let compressor = ZstdBufferCompressor::new(0);
            for input in zstd_test_inputs() {
                let expected = reference_frame(&input, 0);

                let mut tight = b"prefix".to_vec();
                tight.shrink_to_fit();
                compressor.compress(&input, &mut tight).unwrap();
                assert_eq!(&tight[..6], b"prefix");
                assert_eq!(&tight[6..], &expected[..]);

                let mut roomy = Vec::with_capacity(8 << 20);
                roomy.extend_from_slice(b"prefix");
                compressor.compress(&input, &mut roomy).unwrap();
                assert_eq!(roomy.len(), 6 + expected.len());
                assert_eq!(&roomy[6..], &expected[..]);

                let mut decoded = Vec::with_capacity(8 << 20);
                compressor.decompress(&expected, &mut decoded).unwrap();
                assert_eq!(decoded, input);
            }
        }

        /// Decompressing an empty input is a no-op, as before.
        #[test]
        fn test_zstd_decompress_empty_input_is_noop() {
            let compressor = ZstdBufferCompressor::new(0);
            let mut output = b"keep".to_vec();
            compressor.decompress(&[], &mut output).unwrap();
            assert_eq!(output, b"keep");
        }

        #[test]
        fn test_zstd_exact_output_rejects_declared_length() {
            let compressor = ZstdBufferCompressor::new(0);
            let mut compressed = Vec::new();
            compressor.compress(b"bounded", &mut compressed).unwrap();
            compressed[..8].copy_from_slice(&u64::MAX.to_le_bytes());

            let mut output = Vec::new();
            let error = compressor
                .decompress_exact(&compressed, &mut output, 7)
                .unwrap_err();
            assert!(error.to_string().contains("expected 7"));
            assert!(output.is_empty());
        }

        /// Exact decompression appends after existing contents, for length-prefixed
        /// and raw frames, regardless of how much spare capacity the buffer has.
        #[test]
        fn test_zstd_exact_output_appends_into_spare_capacity() {
            let compressor = ZstdBufferCompressor::new(0);
            for input in zstd_test_inputs() {
                let prefixed = reference_frame(&input, 3);
                let raw = ::zstd::stream::encode_all(input.as_slice(), 3).unwrap();
                for frame in [&prefixed, &raw] {
                    for spare in [0usize, 4 << 20] {
                        let mut output = Vec::with_capacity(4 + spare);
                        output.extend_from_slice(b"keep");
                        compressor
                            .decompress_exact(frame, &mut output, input.len())
                            .unwrap();
                        assert_eq!(&output[..4], b"keep");
                        assert_eq!(&output[4..], &input[..]);
                    }
                }
            }
        }

        /// A frame that decodes to more or fewer bytes than expected fails and
        /// leaves the buffer as it was, even when spare capacity could hold the
        /// longer frame.
        #[test]
        fn test_zstd_exact_output_frame_size_mismatch_preserves_buffer() {
            let compressor = ZstdBufferCompressor::new(0);
            let input = pseudo_random_bytes(5, 10_000);
            let raw = ::zstd::stream::encode_all(input.as_slice(), 3).unwrap();
            for expected in [0usize, 1, 9_999, 10_001] {
                let mut prefixed = reference_frame(&input, 3);
                prefixed[..8].copy_from_slice(&(expected as u64).to_le_bytes());
                for frame in [&prefixed, &raw] {
                    for spare in [0usize, 64 * 1024] {
                        let mut output = Vec::with_capacity(4 + spare);
                        output.extend_from_slice(b"keep");
                        assert!(
                            compressor
                                .decompress_exact(frame, &mut output, expected)
                                .is_err(),
                            "expected {expected} bytes from a {}-byte frame must fail",
                            input.len()
                        );
                        assert_eq!(output, b"keep", "expected {expected}, spare {spare}");
                    }
                }
            }
        }

        #[test]
        fn test_zstd_compress_decompress_multiple_times() {
            let compressor = ZstdBufferCompressor::new(0);
            let (input_data_1, input_data_2) = (b"Hello ", b"World");
            let mut compressed_data = Vec::new();

            compressor
                .compress(input_data_1, &mut compressed_data)
                .unwrap();
            let compressed_length_1 = compressed_data.len();

            compressor
                .compress(input_data_2, &mut compressed_data)
                .unwrap();

            let mut decompressed_data = Vec::new();
            compressor
                .decompress(
                    &compressed_data[..compressed_length_1],
                    &mut decompressed_data,
                )
                .unwrap();

            compressor
                .decompress(
                    &compressed_data[compressed_length_1..],
                    &mut decompressed_data,
                )
                .unwrap();

            // the output should contain both input_data_1 and input_data_2
            assert_eq!(
                decompressed_data.len(),
                input_data_1.len() + input_data_2.len()
            );
            assert_eq!(
                &decompressed_data[..input_data_1.len()],
                input_data_1,
                "First part of decompressed data should match input_1"
            );
            assert_eq!(
                &decompressed_data[input_data_1.len()..],
                input_data_2,
                "Second part of decompressed data should match input_2"
            );
        }

        #[test]
        fn test_compress_zstd_raw_stream_format_and_decompress_with_length_prefixed() {
            let compressor = ZstdBufferCompressor::new(0);
            let input_data = b"Hello, world!";
            let mut compressed_data = Vec::new();

            // compress using raw stream format
            let mut encoder = ::zstd::Encoder::new(&mut compressed_data, 0).unwrap();
            encoder.write_all(input_data).unwrap();
            encoder.finish().expect("failed to encode data with zstd");

            // decompress using length prefixed format
            let mut decompressed_data = Vec::new();
            compressor
                .decompress(&compressed_data, &mut decompressed_data)
                .unwrap();
            assert_eq!(input_data, decompressed_data.as_slice());

            // `decompressed_size_of_value` must detect the raw stream format and read
            // the content size out of the Zstd frame header itself, instead of
            // misreading the frame's leading bytes as our 8-byte length prefix (which
            // used to report a nonsensical size like `29651633825625384` for a 13-byte
            // value). This particular frame is produced by the streaming encoder,
            // which does not pledge a source size, so the honest answer is `None`
            // rather than a guess.
            assert_eq!(
                compressor.decompressed_size_of_value(&compressed_data),
                None
            );
        }

        #[test]
        fn test_zstd_decompressed_size_of_value_raw_stream_with_known_content_size() {
            let compressor = ZstdBufferCompressor::new(0);
            let input_data = b"Hello, world!";

            // Unlike the streaming `Encoder` used above, the one-shot bulk API pledges
            // the source size up front, so the resulting raw Zstd frame embeds its
            // content size and `decompressed_size_of_value` can report it exactly
            // without decompressing.
            let compressed_data = ::zstd::bulk::compress(input_data, 0).unwrap();

            let mut decompressed_data = Vec::new();
            compressor
                .decompress(&compressed_data, &mut decompressed_data)
                .unwrap();
            assert_eq!(input_data, decompressed_data.as_slice());

            assert_eq!(
                compressor.decompressed_size_of_value(&compressed_data),
                Some(input_data.len() as u64)
            );

            let encoder = CompressedBufferEncoder::try_new(CompressionConfig::new(
                CompressionScheme::Zstd,
                Some(0),
            ))
            .unwrap();
            let offsets: Vec<u8> = [0_u32, compressed_data.len() as u32]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect();
            assert_eq!(
                encoder.decompressed_size(&compressed_data, &offsets, 32),
                Some(input_data.len() as u64)
            );
            assert_eq!(encoder.appended_size(&compressed_data, &offsets, 32), None);
        }

        #[test]
        fn test_compressed_buffer_decoded_size_rejects_max_length_prefix() {
            let compressor = CompressedBufferEncoder::try_new(CompressionConfig::new(
                CompressionScheme::Zstd,
                Some(0),
            ))
            .unwrap();
            let offsets: Vec<u8> = [0_u32, 8, 16]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect();

            assert_eq!(
                compressor.decompressed_size(&[u8::MAX; 16], &offsets, 32),
                None
            );
        }
    }

    #[cfg(feature = "lz4")]
    mod lz4 {
        use std::{collections::HashMap, sync::Arc};

        use arrow_schema::{DataType, Field};
        use lance_datagen::array::{binary_prefix_plus_counter, utf8_prefix_plus_counter};

        use super::*;

        use crate::constants::DICT_SIZE_RATIO_META_KEY;
        use crate::{
            constants::{
                COMPRESSION_META_KEY, DICT_DIVISOR_META_KEY, STRUCTURAL_ENCODING_FULLZIP,
                STRUCTURAL_ENCODING_META_KEY,
            },
            encodings::physical::block::lz4::Lz4BufferCompressor,
            testing::{
                FnArrayGeneratorProvider, TestCases, TestEncoding,
                check_round_trip_encoding_generated,
            },
        };

        #[test]
        fn test_lz4_compress_decompress() {
            let compressor = Lz4BufferCompressor::default();
            let input_data = b"Hello, world!";
            let mut compressed_data = Vec::new();

            compressor
                .compress(input_data, &mut compressed_data)
                .unwrap();
            let mut decompressed_data = Vec::new();
            compressor
                .decompress(&compressed_data, &mut decompressed_data)
                .unwrap();
            assert_eq!(input_data, decompressed_data.as_slice());
        }

        /// Both decoders append after existing output, and a corrupt block leaves
        /// the output untouched.
        #[rstest::rstest]
        fn test_lz4_decompress_appends_and_preserves_output_on_error(
            #[values(false, true)] exact: bool,
        ) {
            let compressor = Lz4BufferCompressor::default();
            let input: Vec<u8> = (0..10_000u32)
                .flat_map(|v| (v % 97).to_le_bytes())
                .collect();
            let mut compressed = Vec::new();
            compressor.compress(&input, &mut compressed).unwrap();
            let decompress = |payload: &[u8], output: &mut Vec<u8>| {
                if exact {
                    compressor.decompress_exact(payload, output, input.len())
                } else {
                    compressor.decompress(payload, output)
                }
            };

            let mut output = b"prefix".to_vec();
            decompress(&compressed, &mut output).unwrap();
            assert_eq!(&output[..6], b"prefix");
            assert!(output[6..] == input);

            let mut corrupt = compressed.clone();
            corrupt.truncate(compressed.len() / 2);
            let mut output = b"prefix".to_vec();
            assert!(decompress(&corrupt, &mut output).is_err());
            assert_eq!(output, b"prefix");
        }

        #[test]
        fn test_lz4_exact_output_rejects_declared_length() {
            let compressor = Lz4BufferCompressor::default();
            let mut compressed = Vec::new();
            compressor.compress(b"bounded", &mut compressed).unwrap();
            compressed[..4].copy_from_slice(&u32::MAX.to_le_bytes());

            let mut output = Vec::new();
            let error = compressor
                .decompress_exact(&compressed, &mut output, 7)
                .unwrap_err();
            assert!(error.to_string().contains("declares"));
            assert!(output.is_empty());
        }

        /// A length prefix beyond what the payload can decode to is rejected by
        /// exact-size planning before any output is allocated, while
        /// `decompressed_size_of_value` keeps returning the raw 4-byte prefix.
        #[test]
        fn test_lz4_exact_decompressed_size_bounds_length_prefix() {
            let compressor = Lz4BufferCompressor::default();
            let mut compressed = Vec::new();
            compressor.compress(b"bounded", &mut compressed).unwrap();
            let mut max_prefix = compressed.clone();
            max_prefix[..4].copy_from_slice(&u32::MAX.to_le_bytes());
            assert_eq!(
                compressor.decompressed_size_of_value(&max_prefix),
                Some(u32::MAX as u64)
            );
            assert_eq!(
                compressor.exact_decompressed_size_of_value(&max_prefix),
                None
            );

            let mut over_255x = compressed;
            let over_limit = u32::try_from(over_255x.len() * 255 + 1).unwrap();
            over_255x[..4].copy_from_slice(&over_limit.to_le_bytes());
            assert_eq!(
                compressor.decompressed_size_of_value(&over_255x),
                Some(u64::from(over_limit))
            );
            assert_eq!(
                compressor.exact_decompressed_size_of_value(&over_255x),
                None
            );

            let encoder = CompressedBufferEncoder::try_new(CompressionConfig::new(
                CompressionScheme::Lz4,
                None,
            ))
            .unwrap();
            let offsets: Vec<u8> = [0_u32, max_prefix.len() as u32]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect();
            assert_eq!(
                encoder.decompressed_size(&max_prefix, &offsets, 32),
                Some(u32::MAX as u64)
            );
            assert_eq!(encoder.appended_size(&max_prefix, &offsets, 32), None);
        }

        #[test]
        fn test_lz4_decompress_bounds_length_prefix() {
            let compressor = Lz4BufferCompressor::default();
            let mut compressed = Vec::new();
            compressor.compress(b"bounded", &mut compressed).unwrap();
            compressed[..4].copy_from_slice(&u32::MAX.to_le_bytes());
            // A payload large enough that 255x its size exceeds any u32 is still bounded
            // by the largest size LZ4 handles.
            let mut large = vec![0u8; 17 << 20];
            large[..4].copy_from_slice(&u32::MAX.to_le_bytes());
            for bad in [compressed, large] {
                let mut output = Vec::new();
                assert!(compressor.decompress(&bad, &mut output).is_err());
                assert_eq!(output.capacity(), 0);
            }

            let zeros = vec![0u8; 16 << 20];
            let mut compressed = Vec::new();
            compressor.compress(&zeros, &mut compressed).unwrap();
            let mut output = Vec::new();
            compressor.decompress(&compressed, &mut output).unwrap();
            assert!(output == zeros);
        }

        #[test]
        fn test_lz4_per_value_decompress_skips_null_slots() {
            let encoder = CompressedBufferEncoder::try_new(CompressionConfig {
                scheme: CompressionScheme::Lz4,
                level: None,
            })
            .unwrap();
            let mut compressed = Vec::new();
            let offsets = encoder
                .per_value_compress::<u32>(b"abc", &[0, 3, 3], &mut compressed)
                .unwrap();
            let offsets = offsets.borrow_to_typed_slice::<u32>();
            // Full-zip writes no payload for a null, so append an empty slot after the
            // compressed "abc" and empty-string values.
            let offsets = [offsets.as_ref(), &[compressed.len() as u32]].concat();

            let mut decompressed = Vec::new();
            let new_offsets = encoder
                .per_value_decompress::<u32>(&compressed, &offsets, &mut decompressed)
                .unwrap();
            assert_eq!(decompressed, b"abc");
            assert_eq!(
                new_offsets.borrow_to_typed_slice::<u32>().as_ref(),
                &[0, 3, 3, 3]
            );
        }

        #[rstest::rstest]
        #[test_log::test(tokio::test)]
        async fn test_lz4_compress_round_trip(
            #[values(
                DataType::Utf8,
                DataType::LargeUtf8,
                DataType::Binary,
                DataType::LargeBinary
            )]
            data_type: DataType,
            #[values(
                TestEncoding::StructuralU16,
                TestEncoding::StructuralU32,
                TestEncoding::StructuralSparse
            )]
            encoding: TestEncoding,
            #[values(false, true)] use_slicing: bool,
        ) {
            let field = Field::new("", data_type.clone(), false);
            let mut field_meta = HashMap::new();
            field_meta.insert(COMPRESSION_META_KEY.to_string(), "lz4".to_string());
            // Some bad cardinality estimatation causes us to use dictionary encoding currently
            // which causes the expected encoding check to fail.
            field_meta.insert(DICT_DIVISOR_META_KEY.to_string(), "100000".to_string());
            field_meta.insert(DICT_SIZE_RATIO_META_KEY.to_string(), "0.0001".to_string());
            // Also disable size-based dictionary encoding
            field_meta.insert(
                STRUCTURAL_ENCODING_META_KEY.to_string(),
                STRUCTURAL_ENCODING_FULLZIP.to_string(),
            );
            let field = field.with_metadata(field_meta);
            let expected_encoding = if encoding != TestEncoding::StructuralSparse {
                // 2.1 and 2.2 honor only zstd for per-value compression and
                // otherwise fall back to the default codec, which is lz4 in
                // builds without zstd.
                if cfg!(feature = "zstd") {
                    "zstd"
                } else {
                    "lz4"
                }
            } else if matches!(data_type, DataType::Utf8 | DataType::LargeUtf8) {
                // One FSST symbol table beats compressing each short string alone.
                "fsst"
            } else {
                "lz4"
            };
            let test_cases = TestCases::basic()
                // Need to use large pages as small pages might be too small to compress
                .with_page_sizes(vec![1024 * 1024])
                .with_expected_encoding(expected_encoding)
                .with_encoding(encoding)
                .with_slicing_modes([use_slicing]);

            // Can't use the default random provider because random data isn't compressible
            // and we will fallback to uncompressed encoding
            let datagen = Box::new(FnArrayGeneratorProvider::new(move || match data_type {
                DataType::Utf8 => utf8_prefix_plus_counter("compressme", false),
                DataType::Binary => {
                    binary_prefix_plus_counter(Arc::from(b"compressme".to_owned()), false)
                }
                DataType::LargeUtf8 => utf8_prefix_plus_counter("compressme", true),
                DataType::LargeBinary => {
                    binary_prefix_plus_counter(Arc::from(b"compressme".to_owned()), true)
                }
                _ => panic!("Unsupported data type: {:?}", data_type),
            }));

            check_round_trip_encoding_generated(field, datagen, test_cases).await;
        }
    }
}
