// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use byteorder::{ByteOrder, LittleEndian};
use bytes::{Buf, Bytes, BytesMut};
use futures::TryStreamExt;
use lance_derive::async_trait;
use lance_file::{
    version::ConcreteFileVersion,
    versions::v1::{
        encoding::write_schema_dictionaries, writer::ManifestProvider as V1ManifestProvider,
    },
};
use prost::{Message, encoding::WireType};
use rayon::prelude::*;
use std::{collections::HashMap, error::Error as _, ops::Range, sync::Arc};
use tokio::io::AsyncWriteExt;
use tracing::instrument;

use lance_core::{Error, Result, datatypes::Schema};
use lance_io::{
    storage::{Error as StorageError, GetOptions, Path, Storage, strong_etag},
    traits::{Reader, WriteExt, Writer},
    utils::{ChunkedBuf, METADATA_READ_CHUNK_SIZE, read_message, read_range_in_chunks_u64},
};

use crate::feature_flags::{
    CoveringContract, ensure_supported_reader_flags, validate_paired_feature_flag_words,
};
use crate::format::{
    DataStorageFormat, Fragment, IndexMetadata, MAGIC, Manifest, Transaction as InlineTransaction,
    pb, pb_manifest_without_fragments,
};
use crate::transaction::Transaction;

use super::commit::ManifestLocation;

const MANIFEST_TAIL_SIZE: u64 = 64 * 1024;

/// Read the raw Manifest protobuf from a URI.
///
/// This only reads manifest files. It does not read data files or translate the
/// protobuf into the semantic [`Manifest`] type.
///
/// # Example
///
/// ```no_run
/// # async fn example() -> lance_core::Result<()> {
/// use lance_io::storage::Storage;
/// use lance_table::format::pb;
/// use lance_table::io::manifest::read_manifest_proto;
/// use lance_io::storage::Path;
///
/// let storage = Storage::local();
/// let path = Path::from_absolute_path("/data/table/_versions/1.manifest")?;
/// let manifest: pb::Manifest = read_manifest_proto(&storage, &path, None).await?;
/// println!("manifest version: {}", manifest.version);
/// # Ok(())
/// # }
/// ```
#[instrument(level = "debug", skip(storage))]
pub async fn read_manifest_proto(
    storage: &Storage,
    path: &Path,
    known_size: Option<u64>,
) -> Result<pb::Manifest> {
    read_encoded_manifest(storage, path, known_size)
        .await?
        .decode_proto()
}

async fn read_manifest_tail(
    storage: &Storage,
    path: &Path,
    known_size: Option<u64>,
) -> Result<(Bytes, u64, u64)> {
    let size_hint = known_size.filter(|&size| size >= 16);
    let mut can_refresh_size = size_hint.is_some();
    let mut file_size = match size_hint {
        Some(size) => size,
        None => storage.stat(path).await?.size,
    };

    loop {
        if file_size < 16 {
            return Err(Error::corrupt_file(
                path.clone(),
                format!("Invalid format: manifest is only {file_size} bytes (minimum 16)"),
            ));
        }
        let tail_start = file_size.saturating_sub(MANIFEST_TAIL_SIZE);
        file_size = match storage.read_range_raw(path, tail_start..file_size).await {
            Ok(buf) => {
                // A bounded read can be clipped at EOF while still ending in a valid footer.
                let expected_tail_len = file_size - tail_start;
                let has_expected_tail_len = buf.len() as u64 == expected_tail_len;
                if has_expected_tail_len && buf.ends_with(MAGIC) {
                    return Ok((buf, tail_start, file_size));
                }
                if !can_refresh_size {
                    let message = if !has_expected_tail_len {
                        format!(
                            "Invalid format: manifest tail read returned {} bytes, expected {expected_tail_len}",
                            buf.len()
                        )
                    } else {
                        "Invalid format: magic number does not match".to_string()
                    };
                    return Err(Error::corrupt_file(path.clone(), message));
                }
                storage.stat(path).await?.size
            }
            Err(error @ lance_io::storage::Error::Generic { .. })
                if can_refresh_size && tail_start > 0 =>
            {
                // Some stores report a range starting past EOF as a generic error.
                // Retry only if metadata confirms that the start was out of bounds.
                match storage.stat(path).await {
                    Ok(meta) if meta.size <= tail_start => meta.size,
                    _ => return Err(error.into()),
                }
            }
            Err(error) => return Err(error.into()),
        };
        can_refresh_size = false;
    }
}

/// Read the footer and capture its generation from the same GET as the bytes.
async fn read_manifest_tail_with_generation(
    storage: &Storage,
    path: &Path,
    known_size: Option<u64>,
    expected_etag: Option<&str>,
) -> Result<(Bytes, u64, u64, Option<String>, bool)> {
    let size_hint = known_size.filter(|&size| size >= 16);
    let mut can_refresh_size = size_hint.is_some();
    let mut file_size = match size_hint {
        Some(size) => size,
        None => storage.stat(path).await?.size,
    };
    let mut if_match_supported = true;

    loop {
        if file_size < 16 {
            return Err(Error::corrupt_file(
                path.clone(),
                format!("Invalid format: manifest is only {file_size} bytes (minimum 16)"),
            ));
        }
        let tail_start = file_size.saturating_sub(MANIFEST_TAIL_SIZE);
        let range = tail_start..file_size;
        let if_match = expected_etag.filter(|_| if_match_supported);
        let options = GetOptions {
            range: Some(range.clone()),
            if_match: if_match.map(str::to_owned),
            ..Default::default()
        };
        let (meta, observed_range, mut body) =
            match storage.read_snapshot_stream(path, options).await {
                Err(StorageError::NotSupported { .. }) if if_match.is_some() => {
                    if_match_supported = false;
                    continue;
                }
                Err(StorageError::Precondition { source, .. })
                    if if_match.is_none()
                        && source.to_string()
                            == "cannot verify a snapshot download with a weak ETag" =>
                {
                    // This backend cannot supply a strong validator for a
                    // snapshot. Read the tail in one unconditional request.
                    let (tail, start, size) =
                        read_manifest_tail(storage, path, Some(file_size)).await?;
                    return Ok((tail, start, size, None, false));
                }
                Err(error @ (StorageError::Generic { .. } | StorageError::InvalidInput { .. }))
                    if can_refresh_size && tail_start > 0 =>
                {
                    // Some stores reject ranges starting past EOF instead of
                    // returning a short range. Verify that the size hint was stale.
                    match storage.stat(path).await {
                        Ok(meta) if meta.size <= tail_start => {
                            file_size = meta.size;
                            can_refresh_size = false;
                            continue;
                        }
                        _ => return Err(error.into()),
                    }
                }
                result => result?,
            };
        if let Some(expected) = if_match
            && meta.e_tag.as_deref().map(|etag| etag.trim_matches('"'))
                != Some(expected.trim_matches('"'))
        {
            return Err(StorageError::Precondition {
                path: path.to_string(),
                source: "manifest generation changed before reading its tail".into(),
            }
            .into());
        }
        if meta.size != file_size || observed_range != range {
            if can_refresh_size {
                file_size = if meta.size != file_size {
                    meta.size
                } else {
                    storage.stat(path).await?.size
                };
                can_refresh_size = false;
                continue;
            }
            return Err(StorageError::Precondition {
                path: path.to_string(),
                source: format!(
                    "manifest tail requested {range:?} at size {file_size}, received {observed_range:?} at size {}",
                    meta.size
                )
                .into(),
            }
            .into());
        }

        let expected_len = (file_size - tail_start) as usize;
        let mut tail = BytesMut::with_capacity(expected_len);
        while let Some(chunk) = body.try_next().await? {
            if chunk.len() > expected_len - tail.len() {
                return Err(Error::corrupt_file(
                    path.clone(),
                    format!("manifest tail exceeds the requested {expected_len} bytes"),
                ));
            }
            tail.extend_from_slice(&chunk);
        }
        if tail.len() == expected_len && tail.ends_with(MAGIC) {
            let observed_etag = meta.e_tag.filter(|etag| strong_etag(etag));
            return Ok((
                tail.freeze(),
                tail_start,
                file_size,
                observed_etag,
                if_match_supported,
            ));
        }
        if !can_refresh_size {
            let message = if tail.len() != expected_len {
                format!(
                    "Invalid format: manifest tail read returned {} bytes, expected {expected_len}",
                    tail.len()
                )
            } else {
                "Invalid format: magic number does not match".to_string()
            };
            return Err(Error::corrupt_file(path.clone(), message));
        }
        file_size = storage.stat(path).await?.size;
        can_refresh_size = false;
    }
}

/// A manifest's protobuf message, fetched but not yet decoded.
///
/// Decoding a large manifest is CPU-bound. A caller that reads many manifests
/// can fetch them concurrently and decode them on a CPU pool. See
/// [`read_encoded_manifest`] for an example.
pub struct EncodedManifest {
    message: EncodedMessage,
    recorded_length: usize,
    file_size: u64,
}

enum EncodedMessage {
    Contiguous(Bytes),
    Chunked(ChunkedBuf),
}

impl EncodedManifest {
    /// Length of the encoded protobuf message. See [`read_encoded_manifest`]
    /// for an example.
    pub fn message_len(&self) -> usize {
        self.recorded_length
    }

    fn decode_proto(self) -> Result<pb::Manifest> {
        match self.message {
            EncodedMessage::Contiguous(buf) => decode_manifest(buf, self.recorded_length),
            EncodedMessage::Chunked(buf) => decode_manifest(buf, self.recorded_length),
        }
    }

    /// Decode the semantic [`Manifest`]. See [`read_encoded_manifest`] for an
    /// example.
    pub fn decode(self) -> Result<Manifest> {
        let recorded_length = self.recorded_length;
        let mut manifest = Manifest::try_from(self.decode_proto()?)?;
        manifest.detach_sparse_inline_row_ids(recorded_length);
        Ok(manifest)
    }
}

/// Fetch a manifest without decoding it.
///
/// # Example
///
/// ```no_run
/// # async fn example() -> lance_core::Result<()> {
/// use lance_core::utils::tokio::spawn_cpu;
/// use lance_io::storage::Storage;
/// use lance_table::io::manifest::read_encoded_manifest;
/// use lance_io::storage::Path;
///
/// let store = Storage::local();
/// let path = Path::from_absolute_path("/data/table/_versions/1.manifest")?;
/// let encoded = read_encoded_manifest(&store, &path, None).await?;
/// // Keep large decodes off the async runtime.
/// let manifest = if encoded.message_len() < 64 * 1024 {
///     encoded.decode()?
/// } else {
///     spawn_cpu(move || encoded.decode()).await?
/// };
/// # Ok(())
/// # }
/// ```
pub async fn read_encoded_manifest(
    storage: &Storage,
    path: &Path,
    known_size: Option<u64>,
) -> Result<EncodedManifest> {
    let (buf, initial_start, file_size) = read_manifest_tail(storage, path, known_size).await?;
    let manifest_pos = LittleEndian::read_u64(&buf[buf.len() - 16..buf.len() - 8]);
    let manifest_len = file_size
        .checked_sub(manifest_pos)
        .and_then(|len| usize::try_from(len).ok())
        .filter(|len| *len >= 20)
        .ok_or_else(|| {
            Error::corrupt_file(
                path.clone(),
                format!("invalid manifest offset {manifest_pos} for file size {file_size}"),
            )
        })?;

    let buf: Bytes = if manifest_len <= buf.len() {
        // The prefetch captured the entire manifest. We just need to trim the buffer.
        buf.slice(buf.len() - manifest_len..buf.len())
    } else {
        // The prefetch only captured part of the manifest. Fetch the remainder
        // as concurrent chunked range requests: a single GET is limited to one
        // connection's throughput, which dominates load time for manifests of
        // datasets with many fragments.
        let reader = storage.open_with_size_u64(path, file_size).await?;
        let mut chunks = read_range_in_chunks_u64(
            reader.as_ref(),
            manifest_pos..initial_start,
            METADATA_READ_CHUNK_SIZE,
        );
        // Decode straight from the chunks rather than re-copying ~all of the
        // file into one buffer; see `ChunkedBuf`.
        let mut chunked = ChunkedBuf::default();
        while let Some(chunk) = chunks.try_next().await? {
            chunked.push(chunk);
        }
        chunked.push(buf);
        // A u32 length prefix in front, the 16 byte footer behind.
        if chunked.remaining() < 20 {
            return Err(Error::corrupt_file(
                path.clone(),
                "Invalid format: manifest shorter than its length prefix and footer".to_string(),
            ));
        }
        let recorded_length = chunked.get_u32_le() as usize;
        chunked.truncate(chunked.remaining() - 16);
        return Ok(EncodedManifest {
            message: EncodedMessage::Chunked(chunked),
            recorded_length,
            file_size,
        });
    };

    let recorded_length = LittleEndian::read_u32(&buf[0..4]) as usize;
    // Need to trim the magic number at end and message length at beginning
    let buf = buf.slice(4..buf.len() - 16);
    Ok(EncodedManifest {
        message: EncodedMessage::Contiguous(buf),
        recorded_length,
        file_size,
    })
}

fn decode_manifest(buf: impl Buf, recorded_length: usize) -> Result<pb::Manifest> {
    if buf.remaining() != recorded_length {
        return Err(Error::invalid_input(format!(
            "Invalid format: manifest length does not match. Expected {}, got {}",
            recorded_length,
            buf.remaining()
        )));
    }
    Ok(pb::Manifest::decode(buf)?)
}

/// Read the semantic [`Manifest`] from a URI.
///
/// This only reads manifest files. It does not read data files. Use
/// [`Manifest::summary`] to inspect aggregate fragment and row counts after
/// loading.
///
/// # Example
///
/// ```no_run
/// # async fn example() -> lance_core::Result<()> {
/// use lance_io::storage::Storage;
/// use lance_table::format::Manifest;
/// use lance_table::io::manifest::read_manifest;
/// use lance_io::storage::Path;
///
/// let storage = Storage::local();
/// let path = Path::from_absolute_path("/data/table/_versions/1.manifest")?;
/// let manifest: Manifest = read_manifest(&storage, &path, None).await?;
/// println!("fragments: {}", manifest.summary().total_fragments);
/// # Ok(())
/// # }
/// ```
#[instrument(level = "debug", skip(storage))]
pub async fn read_manifest(
    storage: &Storage,
    path: &Path,
    known_size: Option<u64>,
) -> Result<Manifest> {
    Ok(read_manifest_with_size(storage, path, known_size).await?.0)
}

/// Read a manifest and return the object size used to decode its footer.
///
/// The caller can reuse the size for subsequent reads of the same object. If
/// the tail read invalidates the size hint, this retries with a fresh size.
///
/// # Example
///
/// ```no_run
/// # async fn example() -> lance_core::Result<()> {
/// use lance_io::storage::Storage;
/// use lance_table::io::manifest::read_manifest_with_size;
/// use lance_io::storage::Path;
///
/// let store = Storage::local();
/// let path = Path::from_absolute_path("/data/table/_versions/1.manifest")?;
/// let (manifest, size) = read_manifest_with_size(&store, &path, None).await?;
/// let reader = store.open_with_size_u64(&path, size).await?;
/// # Ok(())
/// # }
/// ```
pub async fn read_manifest_with_size(
    storage: &Storage,
    path: &Path,
    known_size: Option<u64>,
) -> Result<(Manifest, u64)> {
    let encoded = read_encoded_manifest(storage, path, known_size).await?;
    let file_size = encoded.file_size;
    Ok((encoded.decode()?, file_size))
}

/// Bound each scan range to the same size as the footer prefetch.
const MANIFEST_SCAN_CHUNK_SIZE: u64 = MANIFEST_TAIL_SIZE;

/// Maximum byte length of an external transaction filename we materialize.
const MAX_TRANSACTION_FILE_NAME_BYTES: u64 = 4096;

#[derive(Clone, Copy)]
enum ManifestReadGeneration<'a> {
    Latest,
    Pinned(&'a str),
    // Some backends reject conditional GETs.
    Unconditional,
}

#[derive(Clone, Copy)]
enum ScanTarget {
    IndexSection,
    Transaction,
}

impl ScanTarget {
    fn wants_transaction(self) -> bool {
        matches!(self, Self::Transaction)
    }
}

#[derive(Default)]
struct ManifestSectionHeader {
    index_section: Option<u64>,
    reader_feature_flags: u64,
    writer_feature_flags: u64,
    transaction_file_range: Option<Range<u64>>,
    transaction_section_deprecated: Option<u64>,
    transaction_section: Option<u64>,
}

struct ScannedManifest {
    header: ManifestSectionHeader,
    manifest_pos: u64,
    file_size: u64,
    tail_buf: Bytes,
    tail_start: u64,
    prefix: Option<Bytes>,
    scan_chunk: Bytes,
    scan_chunk_start: u64,
    reader: Option<Box<dyn Reader>>,
    bound_etag: Option<String>,
}

async fn open_section_range_reader(
    storage: &Storage,
    path: &Path,
    file_size: u64,
    bound_etag: Option<&str>,
) -> Result<Box<dyn Reader>> {
    Ok(match bound_etag {
        Some(etag) => {
            storage
                .open_with_expected_generation(path, file_size, etag)
                .await?
        }
        None => storage.open_range_reader(path, Some(file_size)).await?,
    })
}

impl ScannedManifest {
    async fn range_reader<'a>(
        &'a self,
        storage: &Storage,
        path: &Path,
        opened: &'a mut Option<Box<dyn Reader>>,
    ) -> Result<&'a dyn Reader> {
        if let Some(reader) = &self.reader {
            return Ok(reader.as_ref());
        }
        Ok(&**opened.insert(
            open_section_range_reader(storage, path, self.file_size, self.bound_etag.as_deref())
                .await?,
        ))
    }

    async fn read_section<M: Message + Default>(
        &self,
        storage: &Storage,
        path: &Path,
        section_pos: u64,
    ) -> Result<M> {
        let body_start = section_pos
            .checked_add(4)
            .filter(|&end| end <= self.manifest_pos)
            .ok_or_else(|| {
                Error::corrupt_file(
                    path.clone(),
                    format!(
                        "section length prefix at offset {section_pos} overlaps the manifest at {}",
                        self.manifest_pos
                    ),
                )
            })?;
        let overlap = |len| {
            Error::corrupt_file(
                path.clone(),
                format!("section at offset {section_pos} with length {len} overlaps the manifest"),
            )
        };
        let invalid_protobuf = |err| {
            Error::corrupt_file(
                path.clone(),
                format!("invalid protobuf in manifest section at offset {section_pos}: {err}"),
            )
        };

        let buffered = if section_pos >= self.tail_start {
            let start = (section_pos - self.tail_start) as usize;
            let end = (self.manifest_pos - self.tail_start) as usize;
            Some(&self.tail_buf[start..end])
        } else {
            self.prefix.as_ref().and_then(|prefix| {
                let start = usize::try_from(section_pos).ok()?;
                prefix.get(start..)
            })
        };
        if let Some(frame) = buffered {
            let len = LittleEndian::read_u32(frame) as usize;
            if len > frame.len() - 4 {
                return Err(overlap(len as u64));
            }
            return M::decode(&frame[4..4 + len]).map_err(invalid_protobuf);
        }

        let mut opened = None;
        let reader = self.range_reader(storage, path, &mut opened).await?;
        let initial_end = section_pos
            .saturating_add(MANIFEST_SCAN_CHUNK_SIZE)
            .min(self.manifest_pos);
        // The bound on body_start guarantees a four-byte prefix in this range.
        let initial = read_manifest_scan_range(reader, section_pos..initial_end).await?;
        let msg_len = u64::from(LittleEndian::read_u32(&initial[..4]));
        let body_end = body_start
            .checked_add(msg_len)
            .filter(|&end| end <= self.manifest_pos)
            .ok_or_else(|| overlap(msg_len))?;
        if body_end <= initial_end {
            return M::decode(initial.slice(4..4 + msg_len as usize)).map_err(invalid_protobuf);
        }

        let mut full = ChunkedBuf::default();
        full.push(initial.slice(4..));
        let mut chunks =
            read_range_in_chunks_u64(reader, initial_end..body_end, METADATA_READ_CHUNK_SIZE);
        while let Some(chunk) = chunks.try_next().await? {
            if chunk.len() > msg_len as usize - full.remaining() {
                return Err(Error::corrupt_file(
                    path.clone(),
                    format!(
                        "section at offset {section_pos} exceeds its declared length {msg_len}"
                    ),
                ));
            }
            full.push(chunk);
        }
        if full.remaining() as u64 != msg_len {
            return Err(Error::corrupt_file(
                path.clone(),
                format!(
                    "section at offset {section_pos} returned {} bytes, expected {msg_len}",
                    full.remaining()
                ),
            ));
        }
        M::decode(full).map_err(invalid_protobuf)
    }

    async fn read_transaction_file(
        &self,
        storage: &Storage,
        path: &Path,
        range: Range<u64>,
    ) -> Result<String> {
        if range.end - range.start > MAX_TRANSACTION_FILE_NAME_BYTES {
            return Err(Error::corrupt_file(
                path.clone(),
                format!(
                    "manifest transaction filename exceeds {MAX_TRANSACTION_FILE_NAME_BYTES} bytes"
                ),
            ));
        }
        let start = range.start;
        let bytes = if start >= self.tail_start {
            let tail_range =
                (start - self.tail_start) as usize..(range.end - self.tail_start) as usize;
            self.tail_buf[tail_range].to_vec()
        } else if start >= self.scan_chunk_start
            && range.end <= self.scan_chunk_start + self.scan_chunk.len() as u64
        {
            let chunk_range = (start - self.scan_chunk_start) as usize
                ..(range.end - self.scan_chunk_start) as usize;
            self.scan_chunk[chunk_range].to_vec()
        } else {
            let mut opened = None;
            let reader = self.range_reader(storage, path, &mut opened).await?;
            read_manifest_scan_range(reader, range).await?.to_vec()
        };
        String::from_utf8(bytes).map_err(|err| {
            Error::corrupt_file(
                path.clone(),
                format!("invalid UTF-8 in manifest transaction filename at offset {start}: {err}"),
            )
        })
    }
}

/// A cursor over the length prefix and protobuf body, with a separately
/// prefetched tail. Only the current range is held while scanning the body.
struct ChunkedWireReader<'a> {
    path: &'a Path,
    reader: Option<&'a dyn Reader>,
    tail: &'a [u8],
    tail_start: u64,
    chunk_size: u64,
    chunk: Bytes,
    chunk_start: u64,
    file_pos: u64,
    end: u64,
}

impl ChunkedWireReader<'_> {
    fn corrupt(&self, message: impl std::fmt::Display) -> Error {
        Error::corrupt_file(
            self.path.clone(),
            format!("{message} at byte {}", self.file_pos),
        )
    }

    fn remaining(&self) -> u64 {
        self.end - self.file_pos
    }

    fn ensure_remaining(&self, len: u64) -> Result<()> {
        if len > self.remaining() {
            return Err(self.corrupt(format_args!(
                "protobuf field needs {len} bytes with {} remaining",
                self.remaining()
            )));
        }
        Ok(())
    }

    async fn available(&mut self) -> Result<&[u8]> {
        self.ensure_remaining(1)?;
        if self.file_pos >= self.tail_start {
            self.chunk = Bytes::new();
            return Ok(&self.tail[(self.file_pos - self.tail_start) as usize..]);
        }

        if self.file_pos - self.chunk_start >= self.chunk.len() as u64 {
            // Release the old range before requesting the next one.
            self.chunk = Bytes::new();
            let end = self
                .file_pos
                .saturating_add(self.chunk_size)
                .min(self.tail_start);
            let reader = self
                .reader
                .ok_or_else(|| self.corrupt("missing manifest reader"))?;
            self.chunk = read_manifest_scan_range(reader, self.file_pos..end).await?;
            self.chunk_start = self.file_pos;
        }
        Ok(&self.chunk[(self.file_pos - self.chunk_start) as usize..])
    }

    async fn read_byte(&mut self) -> Result<u8> {
        let byte = self.available().await?[0];
        self.file_pos += 1;
        Ok(byte)
    }

    async fn read_varint(&mut self) -> Result<u64> {
        let mut value = 0;
        for shift in (0..63).step_by(7) {
            let byte = self.read_byte().await?;
            value |= u64::from(byte & 0x7f) << shift;
            if byte < 0x80 {
                return Ok(value);
            }
        }
        let last = self.read_byte().await?;
        if last > 1 {
            return Err(self.corrupt("protobuf varint overflows u64"));
        }
        Ok(value | (u64::from(last) << 63))
    }

    async fn read_key(&mut self) -> Result<(u32, WireType)> {
        let key = self.read_varint().await?;
        let tag = u32::try_from(key).map_err(|_| self.corrupt("protobuf key overflows u32"))? >> 3;
        if tag == 0 {
            return Err(self.corrupt("invalid protobuf tag 0"));
        }
        let wire_type = WireType::try_from(key & 7).map_err(|err| self.corrupt(err))?;
        Ok((tag, wire_type))
    }

    fn skip_bytes(&mut self, len: u64) -> Result<()> {
        self.ensure_remaining(len)?;
        // Move straight past length-delimited payloads without fetching their chunks.
        self.file_pos += len;
        Ok(())
    }

    async fn skip_field(&mut self, mut tag: u32, mut kind: WireType) -> Result<()> {
        // Groups can occur in unknown fields. Match their tags and bound nesting
        // without recursing or allocating based on the incoming data.
        let mut groups = [0; 64];
        let mut depth = 0;
        loop {
            match kind {
                WireType::Varint => {
                    self.read_varint().await?;
                }
                WireType::SixtyFourBit => self.skip_bytes(8)?,
                WireType::LengthDelimited => {
                    let len = self.read_varint().await?;
                    self.skip_bytes(len)?;
                }
                WireType::StartGroup => {
                    let group = groups.get_mut(depth).ok_or_else(|| {
                        self.corrupt("protobuf groups are nested more than 64 levels")
                    })?;
                    *group = tag;
                    depth += 1;
                }
                WireType::EndGroup => {
                    if depth == 0 || groups[depth - 1] != tag {
                        return Err(self
                            .corrupt(format_args!("unexpected end group for protobuf tag {tag}")));
                    }
                    depth -= 1;
                }
                WireType::ThirtyTwoBit => self.skip_bytes(4)?,
            }
            if depth == 0 {
                return Ok(());
            }
            (tag, kind) = self.read_key().await?;
        }
    }
}

async fn read_manifest_scan_range(reader: &dyn Reader, range: Range<u64>) -> Result<Bytes> {
    let len = range.end - range.start;
    let buf = reader.get_range_u64(range.clone()).await?;
    if buf.len() as u64 != len {
        return Err(Error::corrupt_file(
            reader.path().clone(),
            format!(
                "manifest range {range:?} returned {} bytes, expected {len}",
                buf.len()
            ),
        ));
    }
    Ok(buf)
}

async fn scan_manifest_sections_with_chunk_size(
    storage: &Storage,
    path: &Path,
    known_size: Option<u64>,
    generation: ManifestReadGeneration<'_>,
    target: ScanTarget,
    chunk_size: u64,
) -> Result<ScannedManifest> {
    if chunk_size == 0 {
        return Err(Error::invalid_input(
            "manifest scan chunk size must be positive",
        ));
    }
    let expected_etag = match generation {
        ManifestReadGeneration::Pinned(etag) => Some(etag),
        ManifestReadGeneration::Latest | ManifestReadGeneration::Unconditional => None,
    };
    let (tail_buf, tail_start, file_size, observed_etag, if_match_supported) =
        read_manifest_tail_with_generation(storage, path, known_size, expected_etag).await?;
    let bound_etag =
        if if_match_supported && !matches!(generation, ManifestReadGeneration::Unconditional) {
            expected_etag.map(str::to_owned).or(observed_etag)
        } else {
            None
        };
    let tail = &tail_buf[..tail_buf.len() - 16];
    let manifest_pos = LittleEndian::read_u64(&tail_buf[tail.len()..]);
    let expected_msg_len = file_size
        .checked_sub(manifest_pos)
        .and_then(|len| len.checked_sub(20))
        .ok_or_else(|| {
            Error::corrupt_file(
                path.clone(),
                format!("invalid manifest offset {manifest_pos} for file size {file_size}"),
            )
        })?;

    // A manifest entirely in the tail can be scanned without opening a reader.
    let reader = if manifest_pos >= tail_start {
        None
    } else {
        Some(open_section_range_reader(storage, path, file_size, bound_etag.as_deref()).await?)
    };
    let mut prefix = None;
    let mut wire = ChunkedWireReader {
        path,
        reader: reader.as_deref(),
        tail,
        tail_start,
        chunk_size,
        chunk: Bytes::new(),
        chunk_start: manifest_pos,
        file_pos: manifest_pos,
        end: file_size - 16,
    };
    if let Some(reader) = wire.reader
        && manifest_pos > 0
        && manifest_pos <= chunk_size
    {
        // Retain the tail, a prefix of at most chunk_size, and the active
        // scan chunk. Copy the prefix so advancing releases the first GET's
        // coalesced allocation (at most two chunks).
        let end = manifest_pos.saturating_add(chunk_size).min(tail_start);
        let first = read_manifest_scan_range(reader, 0..end).await?;
        prefix = Some(Bytes::copy_from_slice(&first[..manifest_pos as usize]));
        wire.chunk = first.slice(manifest_pos as usize..);
    }

    let mut length = [0; 4];
    for byte in &mut length {
        *byte = wire.read_byte().await?;
    }
    let recorded_length = u64::from(u32::from_le_bytes(length));
    if recorded_length != expected_msg_len {
        return Err(wire.corrupt(format_args!(
            "invalid manifest length {recorded_length}, expected {expected_msg_len}"
        )));
    }

    let mut header = ManifestSectionHeader::default();
    // Scan all top-level fields in bounded chunks to honor protobuf
    // last-value-wins semantics while skipping length-delimited payloads
    // (such as schema fields and fragments) without decoding them.
    // TODO(#13635): once the format defines single-occurrence guarantees for
    // non-repeated manifest fields, streamed early-header manifests can stop
    // early once both feature flag words and the target section are observed.
    while wire.remaining() != 0 {
        let (tag, kind) = wire.read_key().await?;
        if (matches!(tag, 6 | 9 | 10 | 21 | 23) && kind != WireType::Varint)
            || (tag == 12 && kind != WireType::LengthDelimited)
        {
            return Err(wire.corrupt(format_args!(
                "unexpected protobuf wire type {kind:?} for manifest field {tag}"
            )));
        }
        match tag {
            6 => header.index_section = Some(wire.read_varint().await?),
            9 => header.reader_feature_flags = wire.read_varint().await?,
            10 => header.writer_feature_flags = wire.read_varint().await?,
            12 => {
                let len = wire.read_varint().await?;
                let start = wire.file_pos;
                wire.skip_bytes(len)?;
                if target.wants_transaction() {
                    header.transaction_file_range = (len > 0).then_some(start..wire.file_pos);
                }
            }
            21 => {
                header.transaction_section_deprecated = Some(wire.read_varint().await?);
            }
            23 => {
                header.transaction_section = Some(wire.read_varint().await?);
            }
            _ => wire.skip_field(tag, kind).await?,
        }
    }

    let scan_chunk = wire.chunk;
    let scan_chunk_start = wire.chunk_start;

    Ok(ScannedManifest {
        header,
        manifest_pos,
        file_size,
        tail_buf,
        tail_start,
        prefix,
        scan_chunk,
        scan_chunk_start,
        reader,
        bound_etag,
    })
}

fn is_generation_mismatch(error: &Error) -> bool {
    if !matches!(error, Error::IO { .. } | Error::Wrapped { .. }) {
        return false;
    }
    let mut source = error.source();
    while let Some(cause) = source {
        if matches!(
            cause.downcast_ref::<StorageError>(),
            Some(StorageError::Precondition { .. })
        ) {
            return true;
        }
        source = cause.source();
    }
    let message = error.to_string().to_ascii_lowercase();
    message.contains("precondition") || message.contains("generation changed")
}

enum ScannedSectionOutput {
    IndexSection(Option<pb::IndexSection>, CoveringContract),
    Transaction(Box<Result<ManifestTransaction>>),
}

async fn read_manifest_sections(
    storage: &Storage,
    location: &ManifestLocation,
    target: ScanTarget,
) -> Result<ScannedSectionOutput> {
    let mut generation = location
        .e_tag
        .as_deref()
        .filter(|etag| strong_etag(etag))
        .map_or(
            ManifestReadGeneration::Latest,
            ManifestReadGeneration::Pinned,
        );
    let mut known_size = location.size;
    let mut retries = 2;
    loop {
        let scanned = match scan_manifest_sections_with_chunk_size(
            storage,
            &location.path,
            known_size,
            generation,
            target,
            MANIFEST_SCAN_CHUNK_SIZE,
        )
        .await
        {
            Ok(scanned) => scanned,
            Err(Error::NotSupported { .. })
                if !matches!(generation, ManifestReadGeneration::Unconditional) =>
            {
                // The tail GET may have observed an ETag even on a backend
                // that rejects If-Match on subsequent range requests.
                generation = ManifestReadGeneration::Unconditional;
                known_size = None;
                continue;
            }
            Err(ref error)
                if matches!(generation, ManifestReadGeneration::Latest)
                    && retries > 0
                    && is_generation_mismatch(error) =>
            {
                retries -= 1;
                known_size = None;
                continue;
            }
            Err(error) => return Err(error),
        };
        let header = &scanned.header;
        validate_paired_feature_flag_words(
            header.reader_feature_flags,
            header.writer_feature_flags,
        )?;
        ensure_supported_reader_flags(header.reader_feature_flags)?;
        let result = match target {
            ScanTarget::IndexSection => match header.index_section {
                Some(pos) => scanned
                    .read_section(storage, &location.path, pos)
                    .await
                    .map(|section| {
                        ScannedSectionOutput::IndexSection(
                            Some(section),
                            CoveringContract::from_reader_flags(header.reader_feature_flags),
                        )
                    }),
                None => Ok(ScannedSectionOutput::IndexSection(
                    None,
                    CoveringContract::from_reader_flags(header.reader_feature_flags),
                )),
            },
            ScanTarget::Transaction => {
                if let Some(pos) = header
                    .transaction_section
                    .or(header.transaction_section_deprecated)
                {
                    scanned
                        .read_section::<pb::Transaction>(storage, &location.path, pos)
                        .await
                        .map(|proto| {
                            // Semantic decoding errors are independent of storage retries.
                            ScannedSectionOutput::Transaction(Box::new(
                                Transaction::try_from(proto).map(ManifestTransaction::Inline),
                            ))
                        })
                } else if let Some(range) = header.transaction_file_range.clone() {
                    scanned
                        .read_transaction_file(storage, &location.path, range)
                        .await
                        .map(|file| {
                            ScannedSectionOutput::Transaction(Box::new(Ok(
                                ManifestTransaction::ExternalFile(file),
                            )))
                        })
                } else {
                    Ok(ScannedSectionOutput::Transaction(Box::new(Ok(
                        ManifestTransaction::None,
                    ))))
                }
            }
        };
        match result {
            Err(Error::NotSupported { .. })
                if !matches!(generation, ManifestReadGeneration::Unconditional) =>
            {
                generation = ManifestReadGeneration::Unconditional;
            }
            Err(ref error)
                if matches!(generation, ManifestReadGeneration::Latest)
                    && retries > 0
                    && is_generation_mismatch(error) =>
            {
                retries -= 1;
            }
            result => return result,
        }
        // Restart at the footer and discard all buffers and offsets.
        known_size = None;
    }
}

/// The identity of one index entry in a manifest, without its metadata.
///
/// Cleanup needs every index UUID (and, for branch lineage, whether the entry
/// lives in a parent base) but only needs the full [`IndexMetadata`] for the
/// fragment-reuse entries it later decodes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexSummary {
    pub uuid: uuid::Uuid,
    pub name: String,
    pub index_version: i32,
    pub base_id: Option<u32>,
}

/// One entry from a manifest's index section. `metadata` is present only for
/// entries the caller selected for a full decode.
#[derive(Clone, Debug)]
pub struct ManifestIndex {
    pub summary: IndexSummary,
    pub metadata: Option<IndexMetadata>,
}

/// Read all index metadata from a manifest without decoding its fragments.
/// A manifest without an index section returns an empty list.
///
/// Scans top-level protobuf wire fields in bounded 64 KiB chunks, skipping
/// schema and fragment payloads without decoding them. Because protobuf allows
/// later duplicates to override earlier values, the scan walks to the end of
/// the message so all field orders produce the same result as a full decode.
///
/// # Example
///
/// ```no_run
/// # async fn example() -> lance_core::Result<()> {
/// use lance_io::storage::Storage;
/// use lance_table::io::{commit::ManifestLocation, manifest::read_manifest_index_metadata};
///
/// let storage = Storage::local();
/// let location = ManifestLocation::from_external_path(1, "table/_versions/1.manifest")?;
/// let indices = read_manifest_index_metadata(&storage, &location).await?;
/// println!("{} indices", indices.len());
/// # Ok(())
/// # }
/// ```
#[instrument(level = "debug", skip(storage))]
pub async fn read_manifest_index_metadata(
    storage: &Storage,
    location: &ManifestLocation,
) -> Result<Vec<IndexMetadata>> {
    let (section, contract) = scan_manifest_index_section(storage, location).await?;
    decode_index_section(section, contract)
}

/// Read index summaries without decoding the manifest's fragments, and convert
/// only entries selected by `full` into full [`IndexMetadata`]. Unselected
/// entries skip covering-contract validation.
///
/// As with [`read_manifest_index_metadata`], this scans top-level wire fields
/// in bounded chunks without decoding fragments.
///
/// # Example
///
/// ```no_run
/// # async fn example() -> lance_core::Result<()> {
/// use lance_io::storage::Storage;
/// use lance_table::io::{
///     commit::ManifestLocation, manifest::read_manifest_index_metadata_selective,
/// };
///
/// let storage = Storage::local();
/// let location = ManifestLocation::from_external_path(1, "table/_versions/1.manifest")?;
/// let entries = read_manifest_index_metadata_selective(&storage, &location, |summary| {
///     summary.name == "category_idx"
/// }).await?;
/// println!("{} index summaries", entries.len());
/// # Ok(())
/// # }
/// ```
#[instrument(level = "debug", skip(storage, full))]
pub async fn read_manifest_index_metadata_selective(
    storage: &Storage,
    location: &ManifestLocation,
    full: impl Fn(&IndexSummary) -> bool,
) -> Result<Vec<ManifestIndex>> {
    let (section, contract) = scan_manifest_index_section(storage, location).await?;
    decode_index_section_selective(section, contract, full)
}

async fn scan_manifest_index_section(
    storage: &Storage,
    location: &ManifestLocation,
) -> Result<(Option<pb::IndexSection>, CoveringContract)> {
    match read_manifest_sections(storage, location, ScanTarget::IndexSection).await? {
        ScannedSectionOutput::IndexSection(section, contract) => Ok((section, contract)),
        ScannedSectionOutput::Transaction(_) => Err(Error::internal(
            "IndexSection scan returned unexpected Transaction output",
        )),
    }
}

/// The transaction associated with a manifest version. See [`read_manifest_transaction`].
#[derive(Clone, Debug, PartialEq)]
#[allow(
    clippy::large_enum_variant,
    reason = "Return the decoded transaction by value without another heap allocation"
)]
pub enum ManifestTransaction {
    /// The transaction was stored inside the manifest and has been decoded.
    Inline(Transaction),
    /// The transaction file name relative to the table's `_transactions` directory.
    ExternalFile(String),
    /// The manifest records no transaction.
    None,
}

/// Read a version's transaction without decoding the manifest's fragments.
/// An inline transaction takes precedence over a transaction file reference.
/// For a reference, this returns the filename for the caller to resolve.
///
/// As with [`read_manifest_index_metadata`], this scans top-level wire fields
/// in bounded chunks without decoding fragments.
///
/// # Example
///
/// ```no_run
/// # async fn example() -> lance_core::Result<()> {
/// use lance_io::storage::Storage;
/// use lance_table::io::{
///     commit::ManifestLocation,
///     manifest::{ManifestTransaction, read_manifest_transaction},
/// };
///
/// let storage = Storage::local();
/// let location = ManifestLocation::from_external_path(1, "table/_versions/1.manifest")?;
/// let transaction = read_manifest_transaction(&storage, &location).await?;
/// if let ManifestTransaction::ExternalFile(file) = transaction {
///     println!("transaction file: {file}");
/// }
/// # Ok(())
/// # }
/// ```
#[instrument(level = "debug", skip(storage))]
pub async fn read_manifest_transaction(
    storage: &Storage,
    location: &ManifestLocation,
) -> Result<ManifestTransaction> {
    match read_manifest_sections(storage, location, ScanTarget::Transaction).await? {
        ScannedSectionOutput::Transaction(transaction) => *transaction,
        ScannedSectionOutput::IndexSection(..) => Err(Error::internal(
            "Transaction scan returned unexpected IndexSection output",
        )),
    }
}

#[instrument(level = "debug", skip(storage, manifest))]
pub async fn read_manifest_indexes(
    storage: &Storage,
    location: &ManifestLocation,
    manifest: &Manifest,
) -> Result<Vec<IndexMetadata>> {
    let section = read_manifest_index_section(storage, location, manifest).await?;
    decode_index_section(section, CoveringContract::of(manifest))
}

fn decode_index_section(
    section: Option<pb::IndexSection>,
    contract: CoveringContract,
) -> Result<Vec<IndexMetadata>> {
    let Some(section) = section else {
        return Ok(vec![]);
    };
    section
        .indices
        .into_iter()
        .map(|proto| IndexMetadata::from_manifest_proto(proto, contract))
        .collect()
}

/// Reads the index section, fully decoding only the entries selected by `full`.
///
/// Every entry gets an [`IndexSummary`]. Entries that `full` rejects skip
/// [`IndexMetadata::from_manifest_proto`], including its covering-contract
/// validation; callers that need validation must select them or use
/// [`read_manifest_indexes`].
#[instrument(level = "debug", skip(storage, manifest, full))]
pub async fn read_manifest_indexes_selective(
    storage: &Storage,
    location: &ManifestLocation,
    manifest: &Manifest,
    full: impl Fn(&IndexSummary) -> bool,
) -> Result<Vec<ManifestIndex>> {
    let section = read_manifest_index_section(storage, location, manifest).await?;
    decode_index_section_selective(section, CoveringContract::of(manifest), full)
}

fn decode_index_section_selective(
    section: Option<pb::IndexSection>,
    contract: CoveringContract,
    full: impl Fn(&IndexSummary) -> bool,
) -> Result<Vec<ManifestIndex>> {
    let Some(section) = section else {
        return Ok(vec![]);
    };
    let mut entries = Vec::with_capacity(section.indices.len());
    for proto in section.indices {
        let uuid = proto
            .uuid
            .as_ref()
            .map(uuid::Uuid::try_from)
            .ok_or_else(|| {
                Error::invalid_input("uuid field does not exist in Index metadata".to_string())
            })??;
        let summary = IndexSummary {
            uuid,
            name: proto.name.clone(),
            index_version: proto.index_version.unwrap_or_default(),
            base_id: proto.base_id,
        };
        let metadata = if full(&summary) {
            Some(IndexMetadata::from_manifest_proto(proto, contract)?)
        } else {
            None
        };
        entries.push(ManifestIndex { summary, metadata });
    }
    Ok(entries)
}

/// Reads the index section message, retrying once without the listed size when
/// a stale cached size puts the offset outside the sized view.
async fn read_manifest_index_section(
    storage: &Storage,
    location: &ManifestLocation,
    manifest: &Manifest,
) -> Result<Option<pb::IndexSection>> {
    let Some(pos) = manifest.index_section.as_ref() else {
        return Ok(None);
    };
    let result = read_index_section(storage, &location.path, location.size, *pos).await;
    // A stale cached size makes the index offset fall outside the sized view,
    // so the read fails as "file size is too small". Retry once with the true
    // size; surface any other error unchanged.
    match result {
        Err(e) if location.size.is_some() && e.to_string().contains("file size is too small") => {
            read_index_section(storage, &location.path, None, *pos)
                .await
                .map(Some)
        }
        other => other.map(Some),
    }
}

/// Read the index section message at `pos`, opening the manifest with a known
/// size when one is provided.
async fn read_index_section(
    storage: &Storage,
    path: &Path,
    size: Option<u64>,
    pos: usize,
) -> Result<pb::IndexSection> {
    let reader = if let Some(size) = size {
        storage.open_with_size_u64(path, size).await?
    } else {
        storage.open(path).await?
    };
    read_message(reader.as_ref(), pos).await
}

async fn do_write_manifest(
    writer: &mut dyn Writer,
    manifest: &mut Manifest,
    indices: Option<Vec<IndexMetadata>>,
    mut transaction: Option<InlineTransaction>,
) -> Result<usize> {
    for fragment in manifest.fragments.iter() {
        if let Some(deletion_file) = &fragment.deletion_file {
            deletion_file.validate_location()?;
        }
    }
    // A reader without the bit would derive a path from the fragment id.
    let has_deletion_file_paths = manifest.fragments.iter().any(|fragment| {
        fragment
            .deletion_file
            .as_ref()
            .is_some_and(|deletion_file| deletion_file.path.is_some())
    });
    if has_deletion_file_paths {
        let paths_flag = crate::feature_flags::FLAG_DELETION_FILE_PATHS;
        if manifest.reader_feature_flags & manifest.writer_feature_flags & paths_flag == 0 {
            return Err(Error::internal(format!(
                "Refusing to write manifest version {}: a deletion file has a path, \
                 but feature flag {paths_flag} is not set in both feature words",
                manifest.version
            )));
        }
    }
    // Write indices if presented.
    if let Some(indices) = indices.as_ref() {
        let contract = CoveringContract::of(manifest);
        // Without the writer flag older writers are not fenced, so no minor
        // version is recorded, whichever path built the manifest.
        let minor_versions = crate::feature_flags::tracks_index_minor_versions(manifest);
        let section = pb::IndexSection {
            indices: indices
                .iter()
                .map(|index| {
                    let mut proto = index.to_manifest_proto(contract)?;
                    if !minor_versions {
                        proto.minor_version = None;
                    }
                    Ok(proto)
                })
                .collect::<Result<_>>()?,
        };
        let pos = writer.write_protobuf(&section).await?;
        manifest.index_section = Some(pos);
    } else {
        // No index section is written to this file, so an inherited offset
        // would point at unrelated bytes in the new manifest file.
        manifest.index_section = None;
    }

    // Write inline transaction if presented.
    if let Some(tx) = transaction.take() {
        // Convert to protobuf at the write boundary to persist inline
        let pb_tx: pb::Transaction = tx.into();
        let pos = writer.write_protobuf(&pb_tx).await?;
        manifest.transaction_section = Some(pos);
    } else {
        // No inline copy is written to this file. Clear any offset inherited
        // from a previous manifest (e.g. via restore or clone), which would
        // otherwise point at arbitrary bytes of the file being written.
        manifest.transaction_section = None;
    }

    write_manifest_message(writer, manifest).await
}

/// Field key of `Manifest.fragments` in table.proto: field 2, wire type 2
/// (length-delimited).
const MANIFEST_FRAGMENTS_KEY: u8 = (2 << 3) | 2;

/// When the fragments of a manifest are encoded in parallel.
#[derive(Clone, Copy, Debug)]
struct ParallelEncode {
    /// Fewest fragments without cached bytes for which encoding runs in
    /// parallel.
    min_uncached: usize,
    /// Fragments per chunk when encoding in parallel.
    chunk_fragments: usize,
}

const PARALLEL_ENCODE: ParallelEncode = ParallelEncode {
    min_uncached: 64 * 1024,
    chunk_fragments: 16 * 1024,
};

/// The u32 length prefix of a manifest message of `len` bytes.
///
/// Readers take the prefix as the message length, so a message that does not
/// fit in a u32 cannot be written.
fn manifest_message_len_prefix(len: usize) -> Result<u32> {
    u32::try_from(len).map_err(|_| {
        Error::invalid_input(format!(
            "Manifest message is {len} bytes, which exceeds the {} byte limit of its \
             u32 length prefix",
            u32::MAX
        ))
    })
}

/// Whether any data file of `fragment` has an unknown size.
///
/// File sizes are cached in place once learned, so the encoding of such a
/// fragment can change without the fragment list changing. It is encoded on
/// every write instead of cached.
fn has_unknown_file_size(fragment: &Fragment) -> bool {
    fragment
        .referenced_lance_files()
        .any(|file| file.file_size_bytes.get().is_none())
}

/// Append `manifest`'s protobuf message to `buf`, preceded by its u32
/// little-endian length, the layout [`WriteExt::write_protobuf`] produces.
///
/// The version, timestamp, feature flags, branch, index section, and
/// transaction fields are encoded first in a fixed order so readers can fetch
/// the manifest header without reading the schema or fragments. The schema
/// fields come next, followed by the `fragments` fields and then the remaining
/// metadata. Fragments cached in [`Manifest::encoded_fragments`] are copied
/// directly. The message decodes to the same `pb::Manifest` as
/// `pb::Manifest::from(manifest)`.
///
/// Returns, for each fragment, the range of `buf` holding its encoded bytes,
/// or `None` when those bytes must not be reused.
///
/// When many fragments have no cached bytes (the first write after a manifest
/// is loaded), they are encoded in parallel in chunks that are then appended
/// in order.
fn encode_manifest_message(
    manifest: &Manifest,
    buf: &mut Vec<u8>,
    parallel: ParallelEncode,
) -> Result<Vec<Option<Range<usize>>>> {
    let fragments = manifest.fragments.as_slice();
    let cached = manifest.encoded_fragments();
    // Each cached entry also needs a key byte and a length delimiter of at
    // most 5 bytes.
    let cached_len: usize = cached.map_or(0, |cached| {
        cached.iter().flatten().map(|bytes| bytes.len() + 6).sum()
    });
    buf.reserve(cached_len + 64 * 1024);

    let len_pos = buf.len();
    buf.extend_from_slice(&[0; 4]);
    let msg_start = buf.len();

    let mut rest = pb_manifest_without_fragments(manifest);
    encode_early_manifest_header(&mut rest, buf);
    debug_assert!(
        rest.version == 0
            && rest.index_section.is_none()
            && rest.timestamp.is_none()
            && rest.reader_feature_flags == 0
            && rest.writer_feature_flags == 0
            && rest.transaction_file.is_empty()
            && rest.branch.is_none()
            && rest.transaction_section_deprecated.is_none()
            && rest.transaction_section.is_none(),
        "early manifest header fields must be cleared before encoding the body"
    );
    let head = pb::Manifest {
        fields: std::mem::take(&mut rest.fields),
        ..Default::default()
    };
    head.encode(buf)?;

    let num_uncached = cached.map_or(fragments.len(), |cached| {
        cached.iter().filter(|bytes| bytes.is_none()).count()
    });
    let mut ranges = Vec::with_capacity(fragments.len());
    if num_uncached < parallel.min_uncached {
        append_fragments(fragments, cached, buf, &mut ranges)?;
    } else {
        let chunks = fragments
            .par_chunks(parallel.chunk_fragments)
            .enumerate()
            .map(|(chunk_index, chunk)| {
                let start = chunk_index * parallel.chunk_fragments;
                let cached = cached.map(|cached| &cached[start..start + chunk.len()]);
                let mut chunk_buf = Vec::new();
                let mut chunk_ranges = Vec::with_capacity(chunk.len());
                append_fragments(chunk, cached, &mut chunk_buf, &mut chunk_ranges)?;
                Ok((chunk_buf, chunk_ranges))
            })
            .collect::<Result<Vec<_>>>()?;
        buf.reserve(chunks.iter().map(|(chunk_buf, _)| chunk_buf.len()).sum());
        for (chunk_buf, chunk_ranges) in chunks {
            let offset = buf.len();
            buf.extend_from_slice(&chunk_buf);
            ranges.extend(
                chunk_ranges
                    .into_iter()
                    .map(|range| range.map(|range| range.start + offset..range.end + offset)),
            );
        }
    }

    rest.encode(buf)?;

    let msg_len = manifest_message_len_prefix(buf.len() - msg_start)?;
    buf[len_pos..msg_start].copy_from_slice(&msg_len.to_le_bytes());
    Ok(ranges)
}

/// Encode the manifest fields needed to locate its auxiliary sections before
/// the schema and fragment fields, clearing them from `rest` to avoid a second
/// copy when the remaining protobuf message is encoded.
fn encode_early_manifest_header(rest: &mut pb::Manifest, buf: &mut Vec<u8>) {
    if rest.version != 0 {
        prost::encoding::uint64::encode(3, &rest.version, buf);
        rest.version = 0;
    }
    if let Some(timestamp) = rest.timestamp.take() {
        prost::encoding::message::encode(7, &timestamp, buf);
    }

    // Emit both words even when zero so a streaming scan can recognize this
    // header before it visits any schema or fragment fields.
    prost::encoding::encode_key(9, WireType::Varint, buf);
    prost::encoding::encode_varint(rest.reader_feature_flags, buf);
    rest.reader_feature_flags = 0;

    prost::encoding::encode_key(10, WireType::Varint, buf);
    prost::encoding::encode_varint(rest.writer_feature_flags, buf);
    rest.writer_feature_flags = 0;
    if let Some(branch) = rest.branch.take() {
        prost::encoding::string::encode(20, &branch, buf);
    }
    if let Some(index_section) = rest.index_section.take() {
        prost::encoding::uint64::encode(6, &index_section, buf);
    }
    if !rest.transaction_file.is_empty() {
        let transaction_file = std::mem::take(&mut rest.transaction_file);
        prost::encoding::string::encode(12, &transaction_file, buf);
    }
    if let Some(transaction_section) = rest.transaction_section_deprecated.take() {
        prost::encoding::uint64::encode(21, &transaction_section, buf);
    }
    if let Some(transaction_section) = rest.transaction_section.take() {
        prost::encoding::uint64::encode(23, &transaction_section, buf);
    }
}

/// Append each fragment to `buf` as a `Manifest.fragments` field, copying
/// `cached[i]` when present and encoding `fragments[i]` otherwise, and push the
/// range of its encoded bytes in `buf` (or `None` if they must not be reused)
/// to `ranges`.
fn append_fragments(
    fragments: &[Fragment],
    cached: Option<&[Option<Bytes>]>,
    buf: &mut Vec<u8>,
    ranges: &mut Vec<Option<Range<usize>>>,
) -> Result<()> {
    for (i, fragment) in fragments.iter().enumerate() {
        // Checked before encoding: sizes only ever go from unknown to known,
        // so a fragment whose sizes are all known here is encoded with them.
        // Checking afterwards could cache bytes that missed a size filled in
        // by a concurrent reader.
        let reusable = !has_unknown_file_size(fragment);
        buf.push(MANIFEST_FRAGMENTS_KEY);
        let range = match cached.and_then(|cached| cached[i].as_ref()) {
            Some(bytes) => {
                prost::encode_length_delimiter(bytes.len(), buf)?;
                let start = buf.len();
                buf.extend_from_slice(bytes);
                start..buf.len()
            }
            None => {
                let delimiter_pos = buf.len();
                pb::DataFragment::from(fragment).encode_length_delimited(buf)?;
                let len = prost::decode_length_delimiter(&buf[delimiter_pos..])?;
                buf.len() - len..buf.len()
            }
        };
        ranges.push(reusable.then_some(range));
    }
    Ok(())
}

/// Keep the encoded fragments written in `buf` on `manifest` for the next write.
///
/// The cached slices keep all of `buf` alive, so `buf` should hold the
/// manifest message and nothing else.
fn cache_encoded_fragments(
    manifest: &mut Manifest,
    buf: Vec<u8>,
    ranges: Vec<Option<Range<usize>>>,
) {
    // `Bytes::from(Vec)` keeps the Vec allocation when capacity exceeds len,
    // so cache the capacity before conversion rather than the logical length.
    let retained_bytes = buf.capacity();
    let buf = Bytes::from(buf);
    let encoded = ranges
        .into_iter()
        .map(|range| range.map(|range| buf.slice(range)))
        .collect();
    manifest.set_encoded_fragments(encoded, retained_bytes);
}

/// Write the length-prefixed manifest message and return its position.
async fn write_manifest_message(writer: &mut dyn Writer, manifest: &mut Manifest) -> Result<usize> {
    let pos = writer.tell().await?;
    let mut buf = Vec::new();
    let ranges = encode_manifest_message(manifest, &mut buf, PARALLEL_ENCODE)?;
    writer.write_all(&buf).await?;
    cache_encoded_fragments(manifest, buf, ranges);
    Ok(pos)
}

/// Write manifest to an open file.
pub async fn write_manifest(
    writer: &mut dyn Writer,
    manifest: &mut Manifest,
    indices: Option<Vec<IndexMetadata>>,
    transaction: Option<InlineTransaction>,
) -> Result<usize> {
    match manifest.data_storage_format.version {
        ConcreteFileVersion::V1 => {
            write_schema_dictionaries(writer, &mut manifest.schema).await?;
        }
        ConcreteFileVersion::V2_0
        | ConcreteFileVersion::V2_1
        | ConcreteFileVersion::V2_2
        | ConcreteFileVersion::V2_3 => {}
    }

    do_write_manifest(writer, manifest, indices, transaction).await
}

/// Implementation of ManifestProvider that describes a Lance file by writing
/// a manifest that contains nothing but default fields and the schema
pub struct ManifestDescribing {}

#[async_trait]
impl V1ManifestProvider for ManifestDescribing {
    async fn store_schema(
        object_writer: &mut dyn Writer,
        schema: &Schema,
    ) -> Result<Option<usize>> {
        let mut manifest = Manifest::new(
            schema.clone(),
            Arc::new(vec![]),
            DataStorageFormat::new(ConcreteFileVersion::V1),
            HashMap::new(),
        );
        let pos = do_write_manifest(object_writer, &mut manifest, None, None).await?;
        Ok(Some(pos))
    }
}

#[cfg(test)]
mod test {
    use arrow_array::{Int32Array, RecordBatch};
    use std::collections::HashMap;
    #[cfg(unix)]
    use std::os::unix::fs::FileExt;
    use std::sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    };

    use crate::feature_flags::{
        FLAG_DELETION_FILE_PATHS, FLAG_OBJECT_METADATA, FLAG_STABLE_ROW_IDS,
    };
    use crate::format::SelfDescribingFileReader;
    use crate::format::{ClusteringDefinition, DeletionFile, DeletionFileType};
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use lance_core::deepsize::DeepSizeOf;
    use lance_file::format::{MAGIC, MAJOR_VERSION, MINOR_VERSION};
    use lance_file::versions::v1::{
        reader::FileReader as V1FileReader, writer::FileWriter as V1FileWriter,
    };
    use prost::encoding::{DecodeContext, decode_key, decode_varint, encode_varint, skip_field};
    use rand::{Rng, distr::Alphanumeric};
    use rstest::rstest;
    use tokio::io::AsyncWriteExt;

    use super::*;

    #[rstest]
    #[case::nested_groups(&[0x2b, 0x3b, 0x48, 1, 0x3c, 0x2c], None)]
    #[case::zero_tag(&[0], Some("invalid protobuf tag 0"))]
    #[case::invalid_wire_type(&[0x16], Some("invalid wire type"))]
    #[case::index_section_wrong_wire(&[0x32, 0], Some("unexpected protobuf wire type"))]
    #[case::reader_flags_wrong_wire(&[0x4a, 0], Some("unexpected protobuf wire type"))]
    #[case::writer_flags_wrong_wire(&[0x52, 0], Some("unexpected protobuf wire type"))]
    #[case::transaction_file_wrong_wire(&[0x60, 0], Some("unexpected protobuf wire type"))]
    #[case::deprecated_transaction_wrong_wire(&[0xaa, 0x01, 0], Some("unexpected protobuf wire type"))]
    #[case::transaction_section_wrong_wire(&[0xba, 0x01, 0], Some("unexpected protobuf wire type"))]
    #[case::truncated_varint(&[0x08, 0x80], Some("1 bytes with 0 remaining"))]
    #[case::oversized_varint(&[0xff; 11], Some("varint overflows u64"))]
    #[case::truncated_payload(&[0x12, 2, 0xff], Some("2 bytes with 1 remaining"))]
    #[case::invalid_filename(&[0x62, 1, 0xff], Some("invalid UTF-8"))]
    #[case::unmatched_end_group(&[0x2c], Some("unexpected end group"))]
    #[case::mismatched_end_group(&[0x2b, 0x34], Some("unexpected end group"))]
    #[case::deep_groups(&[0x2b; 65], Some("nested more than 64 levels"))]
    #[tokio::test]
    async fn test_scan_manifest_wire_validation(
        #[case] message: &[u8],
        #[case] error_message: Option<&str>,
    ) {
        let store = Storage::memory();
        let path = Path::from("table/_versions/1.manifest");
        let mut writer = store.create(&path).await.unwrap();
        let length = u32::try_from(message.len()).unwrap().to_le_bytes();
        writer.write_all(&length).await.unwrap();
        writer.write_all(message).await.unwrap();
        writer
            .write_magics(0, MAJOR_VERSION, MINOR_VERSION, MAGIC)
            .await
            .unwrap();
        Writer::shutdown(writer.as_mut()).await.unwrap();

        if error_message == Some("invalid UTF-8") {
            let location = ManifestLocation {
                version: 1,
                path: path.clone(),
                size: Some(store.stat(&path).await.unwrap().size),
                naming_scheme: crate::io::commit::ManifestNamingScheme::V1,
                e_tag: None,
                identity: None,
                last_modified: None,
            };
            let error = read_manifest_transaction(&store, &location)
                .await
                .expect_err("invalid transaction file name should fail the public API");
            assert!(matches!(error, Error::CorruptFile { .. }), "{error:?}");
            assert!(error.to_string().contains(path.as_ref()), "{error}");
            assert!(error.to_string().contains("invalid UTF-8"), "{error}");
            return;
        }

        let scanned = scan_manifest_sections_with_chunk_size(
            &store,
            &path,
            None,
            ManifestReadGeneration::Latest,
            ScanTarget::Transaction,
            MANIFEST_SCAN_CHUNK_SIZE,
        )
        .await;
        if let Some(error_message) = error_message {
            let error = scanned
                .err()
                .expect("invalid protobuf should fail the scan");
            assert!(matches!(error, Error::CorruptFile { .. }), "{error:?}");
            assert!(error.to_string().contains(error_message), "{error}");
        } else {
            // The scan ignores reader flags nested inside unknown groups.
            assert_eq!(scanned.unwrap().header.reader_feature_flags, 0);
        }
    }

    #[rstest]
    #[case::detached_version(1 | crate::format::DETACHED_VERSION_MASK)]
    #[case::maximum(u64::MAX)]
    #[tokio::test]
    async fn test_scan_manifest_accepts_valid_ten_byte_u64(#[case] value: u64) {
        let store = Storage::memory();
        let path = Path::from(format!("table/_versions/valid-{value}.manifest"));
        let mut message = vec![0x18]; // Manifest.version, including the detached bit.
        encode_varint(value, &mut message);
        message.extend_from_slice(&[0x48]); // Manifest.reader_feature_flags.
        encode_varint(value, &mut message);
        // Force range-backed scanning so chunk sizes 1 and 3 cross the ten-byte
        // value rather than being hidden entirely in the prefetched tail.
        prost::encoding::encode_key(50, WireType::LengthDelimited, &mut message);
        encode_varint((70 * 1024) as u64, &mut message);
        message.extend(std::iter::repeat_n(0, 70 * 1024));
        let mut writer = store.create(&path).await.unwrap();
        writer
            .write_all(&(message.len() as u32).to_le_bytes())
            .await
            .unwrap();
        writer.write_all(&message).await.unwrap();
        writer
            .write_magics(0, MAJOR_VERSION, MINOR_VERSION, MAGIC)
            .await
            .unwrap();
        Writer::shutdown(writer.as_mut()).await.unwrap();

        for chunk_size in [1, 3] {
            let scanned = scan_manifest_sections_with_chunk_size(
                &store,
                &path,
                None,
                ManifestReadGeneration::Latest,
                ScanTarget::Transaction,
                chunk_size,
            )
            .await
            .unwrap();
            assert!(scanned.reader.is_some());
            assert_eq!(scanned.header.reader_feature_flags, value);
        }
    }

    #[rstest]
    #[case::chunk_one(1)]
    #[case::chunk_three(3)]
    #[tokio::test]
    async fn test_scan_manifest_rejects_tenth_varint_byte_overflow(#[case] chunk_size: u64) {
        let store = Storage::memory();
        let path = Path::from(format!("table/_versions/overflow-{chunk_size}.manifest"));
        let mut message = vec![
            0x48, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x02,
        ];
        prost::encoding::encode_key(50, WireType::LengthDelimited, &mut message);
        encode_varint((70 * 1024) as u64, &mut message);
        message.extend(std::iter::repeat_n(0, 70 * 1024));
        let mut writer = store.create(&path).await.unwrap();
        writer
            .write_all(&(message.len() as u32).to_le_bytes())
            .await
            .unwrap();
        writer.write_all(&message).await.unwrap();
        writer
            .write_magics(0, MAJOR_VERSION, MINOR_VERSION, MAGIC)
            .await
            .unwrap();
        Writer::shutdown(writer.as_mut()).await.unwrap();

        let error = scan_manifest_sections_with_chunk_size(
            &store,
            &path,
            None,
            ManifestReadGeneration::Latest,
            ScanTarget::Transaction,
            chunk_size,
        )
        .await
        .err()
        .expect("the tenth varint byte must overflow u64");
        assert!(matches!(error, Error::CorruptFile { .. }), "{error:?}");
        assert!(
            error.to_string().contains("varint overflows u64"),
            "{error}"
        );
    }

    #[rstest]
    #[case::listed_size(Some(0))]
    #[case::head_size(None)]
    #[tokio::test]
    async fn test_read_empty_manifest_reports_path(#[case] known_size: Option<u64>) {
        let store = Storage::memory();
        let path = Path::from("dataset/_versions/1.manifest");
        store.put_payload(&path, Bytes::new().into()).await.unwrap();

        let error = read_manifest(&store, &path, known_size).await.unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }), "{error:?}");
        assert!(error.to_string().contains(path.as_ref()), "{error}");
        assert!(error.to_string().contains("0 bytes"), "{error}");
    }

    async fn write_test_manifest(
        prefix_size: usize,
        manifest_min_size: usize,
    ) -> (Storage, Path, Manifest) {
        let store = Storage::memory();
        let path = Path::from("/read_large_manifest");

        let mut writer = store.create(&path).await.unwrap();

        // Write prefix we should ignore
        let prefix: Vec<u8> = rand::rng()
            .sample_iter(&Alphanumeric)
            .take(prefix_size)
            .collect();
        writer.write_all(&prefix).await.unwrap();

        // A cheap deterministic filler; only the size matters for these tests.
        let long_name: String = "a".repeat(manifest_min_size);

        let arrow_schema =
            ArrowSchema::new(vec![ArrowField::new(long_name, DataType::Int64, false)]);
        let schema = Schema::try_from(&arrow_schema).unwrap();

        let mut config = HashMap::new();
        config.insert("key".to_string(), "value".to_string());

        let mut manifest = Manifest::new(
            schema,
            Arc::new(vec![]),
            DataStorageFormat::default(),
            HashMap::new(),
        );
        let pos = write_manifest(writer.as_mut(), &mut manifest, None, None)
            .await
            .unwrap();
        writer
            .write_magics(pos, MAJOR_VERSION, MINOR_VERSION, MAGIC)
            .await
            .unwrap();
        Writer::shutdown(writer.as_mut()).await.unwrap();

        (store, path, manifest)
    }

    async fn test_roundtrip_manifest(prefix_size: usize, manifest_min_size: usize) {
        let (store, path, manifest) = write_test_manifest(prefix_size, manifest_min_size).await;
        let roundtripped_manifest = read_manifest(&store, &path, None).await.unwrap();

        assert_eq!(manifest, roundtripped_manifest);

        store.delete(&path).await.unwrap();
    }

    #[tokio::test]
    async fn test_read_large_manifest() {
        test_roundtrip_manifest(0, 100_000).await;
        test_roundtrip_manifest(1000, 100_000).await;
        test_roundtrip_manifest(1000, 1000).await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn read_chunked_manifest_above_4gib() {
        let (store, path, manifest) = write_test_manifest(0, 100_000).await;
        let mut bytes = store.read_one_all(&path).await.unwrap().to_vec();
        let offset = 1u64 << 32;
        let footer = bytes.len() - 16;
        let manifest_pos = LittleEndian::read_u64(&bytes[footer..footer + 8]);
        bytes[footer..footer + 8].copy_from_slice(&(manifest_pos + offset).to_le_bytes());

        let temp = lance_core::utils::tempfile::TempDir::default();
        let path = temp.std_path().join("large.manifest");
        std::fs::File::create(&path)
            .unwrap()
            .write_all_at(&bytes, offset)
            .unwrap();
        let (store, path) = Storage::from_uri(path.to_str().unwrap()).await.unwrap();
        let decoded = read_manifest_proto(&store, &path, None).await.unwrap();
        assert_eq!(decoded, pb::Manifest::from(&manifest));
    }

    #[tokio::test]
    async fn test_read_manifest_proto_roundtrip() {
        let (store, path, manifest) = write_test_manifest(1000, 1000).await;
        let expected = pb::Manifest::from(&manifest);

        let roundtripped_manifest = read_manifest_proto(&store, &path, None).await.unwrap();

        assert_eq!(expected, roundtripped_manifest);
        store.delete(&path).await.unwrap();
    }

    #[rstest]
    #[case::undersized(-1)]
    #[case::oversized(1)]
    #[case::tail_starts_at_eof(64 * 1024)]
    #[tokio::test]
    async fn test_read_manifest_retries_stale_known_size(#[case] size_delta: i64) {
        // With a chunked manifest, an oversized range can stop at EOF and still
        // yield a decodable manifest.
        let (store, path, manifest) = write_test_manifest(1000, 100_000).await;
        let actual_size = store.stat(&path).await.unwrap().size;
        let stale_known_size = actual_size.checked_add_signed(size_delta).unwrap();

        let (roundtripped_manifest, observed_size) =
            read_manifest_with_size(&store, &path, Some(stale_known_size))
                .await
                .unwrap();

        assert_eq!(roundtripped_manifest, manifest);
        assert_eq!(observed_size, actual_size);
        let location = ManifestLocation {
            version: manifest.version,
            path,
            size: Some(stale_known_size),
            naming_scheme: crate::io::commit::ManifestNamingScheme::V1,
            e_tag: None,
            identity: None,
            last_modified: None,
        };
        assert!(
            read_manifest_index_metadata(&store, &location)
                .await
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn test_read_manifest_propagates_tail_read_error_with_current_size() {
        let (mut store, path, manifest) = write_test_manifest(1000, 100_000).await;
        let file_size = store.stat(&path).await.unwrap().size;
        let manifest_path = path.clone();
        let fail_next_read = AtomicBool::new(true);
        let mut policy = ProxyBackendPolicy::new();
        // The size hint makes the first request on this path the tail range read.
        policy.set_before_policy(
            "fail_manifest_tail",
            Arc::new(move |method, path| {
                if method == "get_opts"
                    && path == &manifest_path
                    && fail_next_read.swap(false, Ordering::Relaxed)
                {
                    return Err(Error::internal("transient manifest tail read"));
                }
                Ok(())
            }),
        );
        use lance_io::storage::{BackendWrapper, StorageBackend};
        use lance_io::utils::testing::{ProxyBackend, ProxyBackendPolicy};

        #[derive(Debug)]
        struct ProxyWrapper(Arc<Mutex<ProxyBackendPolicy>>);

        impl BackendWrapper for ProxyWrapper {
            fn wrap(
                &self,
                _store_prefix: &str,
                original: Arc<dyn StorageBackend>,
            ) -> Arc<dyn StorageBackend> {
                Arc::new(ProxyBackend::new(original, self.0.clone()))
            }
        }

        store.apply_wrapper(&ProxyWrapper(Arc::new(Mutex::new(policy))));

        let error = read_manifest_with_size(&store, &path, Some(file_size))
            .await
            .unwrap_err();
        assert!(matches!(error, Error::IO { .. }), "{error}");
        assert!(error.to_string().contains("transient manifest tail read"));

        let (decoded, size) = read_manifest_with_size(&store, &path, Some(file_size))
            .await
            .unwrap();
        assert_eq!(decoded, manifest);
        assert_eq!(size, file_size);
    }

    #[tokio::test]
    async fn test_read_manifest_larger_than_read_chunk() {
        // Crosses METADATA_READ_CHUNK_SIZE so the manifest body is fetched as
        // multiple concurrent chunks and reassembled with the prefetched tail.
        test_roundtrip_manifest(1000, METADATA_READ_CHUNK_SIZE + 4 * 1024 * 1024).await;
    }

    #[tokio::test]
    async fn test_write_manifest_clears_unwritten_index_section() {
        let store = Storage::memory();
        let path = Path::from("/clear_unwritten_index_section");
        let mut writer = store.create(&path).await.unwrap();
        let mut manifest = Manifest::new(
            Schema::default(),
            Arc::new(vec![]),
            DataStorageFormat::default(),
            HashMap::new(),
        );
        manifest.index_section = Some(42);

        let pos = write_manifest(writer.as_mut(), &mut manifest, None, None)
            .await
            .unwrap();
        writer
            .write_magics(pos, MAJOR_VERSION, MINOR_VERSION, MAGIC)
            .await
            .unwrap();
        Writer::shutdown(writer.as_mut()).await.unwrap();

        assert!(manifest.index_section.is_none());
        let (roundtripped_manifest, file_size) =
            read_manifest_with_size(&store, &path, None).await.unwrap();
        assert!(roundtripped_manifest.index_section.is_none());
        let location = ManifestLocation {
            version: 0,
            path,
            size: Some(file_size),
            naming_scheme: crate::io::commit::ManifestNamingScheme::V1,
            e_tag: None,
            identity: None,
            last_modified: None,
        };
        assert!(
            read_manifest_indexes(&store, &location, &roundtripped_manifest)
                .await
                .unwrap()
                .is_empty()
        );
        assert!(
            read_manifest_index_metadata(&store, &location)
                .await
                .unwrap()
                .is_empty()
        );
    }

    async fn write_index_section(
        store: &Storage,
        flags: u64,
        indices: Vec<IndexMetadata>,
    ) -> Result<(ManifestLocation, Manifest)> {
        let mut manifest = crate::transaction::test_support::sample_manifest();
        manifest.reader_feature_flags = flags;
        manifest.writer_feature_flags = flags;
        let path = Path::from(format!("_versions/{flags}.manifest"));
        let written = crate::io::commit::write_manifest_file_to_path(
            store,
            &mut manifest,
            Some(indices),
            &path,
            None,
        )
        .await?;
        let location = ManifestLocation {
            version: 1,
            path,
            size: Some(written.size as u64),
            naming_scheme: crate::io::commit::ManifestNamingScheme::V1,
            e_tag: written.e_tag,
            identity: None,
            last_modified: None,
        };
        Ok((location, manifest))
    }

    /// The manifest writer stores each entry in the layout the manifest's flags
    /// select, and the reader gives back the same keys and carried fields.
    #[tokio::test]
    async fn test_index_section_follows_the_covering_contract() {
        use crate::feature_flags::{FLAG_COVERED_INDEX_METADATA, FLAG_INDEPENDENT_COVERING_FIELDS};

        let store = Storage::memory();
        let index = |name: &str, fields: Vec<i32>, covering_fields: Vec<i32>| IndexMetadata {
            fields,
            covering_fields,
            ..crate::transaction::test_support::sample_index_metadata(name)
        };
        let suffix = index("suffix", vec![0, 1], vec![1]);
        let composite = index("composite", vec![0, 1, 1], vec![1]);
        let independent = index("independent", vec![0], vec![0, 1]);
        let entries = vec![suffix.clone(), composite.clone(), independent.clone()];

        let (location, manifest) = write_index_section(
            &store,
            FLAG_COVERED_INDEX_METADATA | FLAG_INDEPENDENT_COVERING_FIELDS,
            entries.clone(),
        )
        .await
        .unwrap();
        let stored = read_index_section(
            &store,
            &location.path,
            None,
            manifest.index_section.unwrap(),
        )
        .await
        .unwrap();
        let stored_fields = stored
            .indices
            .iter()
            .map(|entry| entry.fields.clone())
            .collect::<Vec<_>>();
        assert_eq!(stored_fields, vec![vec![0], vec![0, 1], vec![0]]);
        let read = read_manifest_indexes(&store, &location, &manifest)
            .await
            .unwrap();
        assert_eq!(
            read_manifest_index_metadata(&store, &location)
                .await
                .unwrap(),
            read
        );
        for (read, written) in read.iter().zip(&entries) {
            assert_eq!(read.keyed_fields(), written.keyed_fields(), "{}", read.name);
            assert_eq!(read.covering_fields, written.covering_fields);
        }

        let suffix_entries = vec![suffix, composite];
        let (location, manifest) =
            write_index_section(&store, FLAG_COVERED_INDEX_METADATA, suffix_entries.clone())
                .await
                .unwrap();
        let read = read_manifest_indexes(&store, &location, &manifest)
            .await
            .unwrap();
        assert_eq!(
            read_manifest_index_metadata(&store, &location)
                .await
                .unwrap(),
            read
        );
        let declarations = |indices: &[IndexMetadata]| {
            indices
                .iter()
                .map(|index| (index.fields.clone(), index.covering_fields.clone()))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            declarations(&read),
            declarations(&suffix_entries),
            "without the flag, suffix entries are stored and read unchanged"
        );

        let error = write_index_section(&store, FLAG_COVERED_INDEX_METADATA, vec![independent])
            .await
            .expect_err("a keys-only entry must not be written without the flag");
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    }

    #[rstest]
    #[case::untracked(0, 0)]
    #[case::tracked(crate::feature_flags::FLAG_INDEX_MINOR_VERSIONS, 7)]
    #[tokio::test]
    async fn test_index_minor_versions_persist_only_with_the_flag(
        #[case] writer_flags: u64,
        #[case] expected: u32,
    ) {
        let store = Storage::memory();
        let index = IndexMetadata {
            minor_version: 7,
            ..crate::transaction::test_support::sample_index_metadata("idx")
        };
        let (location, manifest) = write_index_section(&store, writer_flags, vec![index])
            .await
            .unwrap();
        let read = read_manifest_indexes(&store, &location, &manifest)
            .await
            .unwrap();
        assert_eq!(read[0].minor_version, expected);
    }

    #[tokio::test]
    async fn test_selective_index_read_decodes_only_selected_entries() {
        let store = Storage::memory();
        let entries = vec![
            IndexMetadata {
                ..crate::transaction::test_support::sample_index_metadata("plain")
            },
            IndexMetadata {
                ..crate::transaction::test_support::sample_index_metadata("frag_reuse")
            },
        ];
        let (location, manifest) = write_index_section(&store, 0, entries.clone())
            .await
            .unwrap();

        let read = read_manifest_indexes_selective(&store, &location, &manifest, |summary| {
            summary.name == "frag_reuse"
        })
        .await
        .unwrap();

        assert_eq!(read.len(), 2);
        assert_eq!(read[0].summary.name, "plain");
        assert_eq!(read[0].summary.uuid, entries[0].uuid);
        assert_eq!(read[0].summary.base_id, entries[0].base_id);
        assert!(
            read[0].metadata.is_none(),
            "unselected entries stay encoded"
        );
        assert_eq!(read[1].summary.name, "frag_reuse");
        let metadata = read[1].metadata.as_ref().expect("selected entry decoded");
        assert_eq!(metadata.uuid, entries[1].uuid);
        assert_eq!(metadata.name, entries[1].name);
    }

    #[tokio::test]
    async fn test_write_manifest_requires_flag_for_deletion_file_path() {
        let mut fragment = Fragment::new(0).with_physical_rows(10);
        fragment.deletion_file = Some(DeletionFile {
            read_version: 1,
            id: 2,
            file_type: DeletionFileType::Bitmap,
            num_deleted_rows: Some(1),
            base_id: None,
            path: Some("_deletions/ab/file.bin".to_string()),
            inline: None,
        });
        let mut manifest = Manifest::new(
            Schema::default(),
            Arc::new(vec![fragment]),
            DataStorageFormat::default(),
            HashMap::new(),
        );
        let store = Storage::memory();
        let path = Path::from("/deletion_file_path");
        let mut writer = store.create(&path).await.unwrap();
        let err = write_manifest(writer.as_mut(), &mut manifest, None, None)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Internal { .. }), "{err:?}");

        manifest.reader_feature_flags = FLAG_DELETION_FILE_PATHS;
        manifest.writer_feature_flags = FLAG_DELETION_FILE_PATHS;
        let mut writer = store.create(&path).await.unwrap();
        write_manifest(writer.as_mut(), &mut manifest, None, None)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn test_write_manifest_rejects_path_and_inline() {
        let mut fragment = Fragment::new(0).with_physical_rows(10);
        fragment.deletion_file = Some(DeletionFile {
            read_version: 1,
            id: 2,
            file_type: DeletionFileType::Bitmap,
            num_deleted_rows: Some(1),
            base_id: None,
            path: Some("_deletions/file.bin".to_string()),
            inline: Some(Bytes::from_static(&[1, 2, 3])),
        });
        let mut manifest = Manifest::new(
            Schema::default(),
            Arc::new(vec![fragment]),
            DataStorageFormat::default(),
            HashMap::new(),
        );
        let store = Storage::memory();
        let path = Path::from("/path_and_inline");
        let mut writer = store.create(&path).await.unwrap();
        let err = write_manifest(writer.as_mut(), &mut manifest, None, None)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(err.to_string().contains("both path and inline"), "{err}");
    }

    #[tokio::test]
    async fn test_update_schema_metadata() {
        let store = Storage::memory();
        let path = Path::from("/update_schema_metadata");

        let arrow_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "i",
            DataType::Int32,
            false,
        )]));
        let schema = Schema::try_from(arrow_schema.as_ref()).unwrap();
        let mut file_writer = V1FileWriter::<ManifestDescribing>::try_new(
            &store,
            &path,
            schema.clone(),
            &Default::default(),
        )
        .await
        .unwrap();

        let array = Int32Array::from_iter_values(0..10);
        let batch = RecordBatch::try_new(arrow_schema.clone(), vec![Arc::new(array)]).unwrap();
        file_writer
            .write(std::slice::from_ref(&batch))
            .await
            .unwrap();
        let mut metadata = HashMap::new();
        metadata.insert(String::from("lance:extra"), String::from("for_test"));
        file_writer.finish_with_metadata(&metadata).await.unwrap();

        let reader = store.open(&path).await.unwrap();
        let reader = V1FileReader::try_new_self_described_from_reader(reader.into(), None)
            .await
            .unwrap();
        let schema = ArrowSchema::from(reader.schema());
        assert_eq!(schema.metadata().get("lance:extra").unwrap(), "for_test");
    }

    /// A manifest whose fragments exercise most `DataFragment` fields.
    fn manifest_with_fragments(num_fragments: u64) -> Manifest {
        use crate::format::{DeletionFile, DeletionFileType, RowIdMeta};

        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int64, false),
            ArrowField::new("b", DataType::Utf8, true),
        ]);
        let fragments = (0..num_fragments)
            .map(|id| {
                let mut fragment = Fragment::new(id).with_physical_rows(1000 + id as usize);
                for field_id in 0..2 {
                    fragment.add_file(
                        format!("data/{id}-{field_id}.lance"),
                        vec![field_id],
                        vec![field_id],
                        ConcreteFileVersion::V2_0,
                        std::num::NonZero::new(4096 + id),
                    );
                }
                if id % 3 == 0 {
                    fragment.deletion_file = Some(DeletionFile {
                        read_version: id,
                        id,
                        file_type: DeletionFileType::Bitmap,
                        num_deleted_rows: Some(7),
                        base_id: None,
                        path: None,
                        inline: Some(Bytes::from_static(b"deleted-rows")),
                    });
                }
                fragment.row_id_meta = Some(RowIdMeta::Inline(vec![id as u8; 5].into()));
                fragment.clustering_id = Some(1);
                fragment
                    .metadata
                    .insert("object-key".into(), format!("fragment-{id}"));
                fragment
            })
            .collect();
        let mut manifest = Manifest::new(
            Schema::try_from(&arrow_schema).unwrap(),
            Arc::new(fragments),
            DataStorageFormat::new(ConcreteFileVersion::V2_0),
            HashMap::new(),
        );
        // One entry per map keeps prost's map encoding order deterministic,
        // so messages can be compared byte for byte.
        manifest
            .config_mut()
            .insert("key".to_string(), "value".to_string());
        manifest
            .table_metadata
            .insert("object-key".into(), "object-value".into());
        manifest.clustering = vec![ClusteringDefinition {
            id: 1,
            columns: vec![0],
            provider: "org.example.cluster".into(),
            version: 1,
        }];
        manifest.max_clustering_id = 1;
        manifest.reader_feature_flags |= FLAG_STABLE_ROW_IDS;
        manifest.writer_feature_flags |= FLAG_STABLE_ROW_IDS | FLAG_OBJECT_METADATA;
        manifest.version = 42;
        manifest.update_max_fragment_id();
        manifest
    }

    fn decode_manifest_message(buf: &[u8]) -> pb::Manifest {
        let message_len = u32::from_le_bytes(buf[..4].try_into().unwrap()) as usize;
        assert_eq!(message_len, buf.len() - 4);
        pb::Manifest::decode(&buf[4..]).unwrap()
    }

    fn encode_message(manifest: &mut Manifest) -> Vec<u8> {
        encode_message_with(manifest, PARALLEL_ENCODE)
    }

    fn encode_message_with(manifest: &mut Manifest, parallel: ParallelEncode) -> Vec<u8> {
        let mut buf = Vec::new();
        let ranges = encode_manifest_message(manifest, &mut buf, parallel).unwrap();
        let message = buf.clone();
        cache_encoded_fragments(manifest, buf, ranges);
        message
    }

    fn manifest_with_section_offsets(num_fragments: u64) -> Manifest {
        let mut manifest = manifest_with_fragments(num_fragments);
        manifest.index_section = Some(0);
        manifest.transaction_file = Some("1-example.txn".to_string());
        manifest.transaction_section = Some(16);
        manifest.timestamp_nanos = 1_000_000_001;
        manifest.branch = Some("example".to_string());
        manifest
    }

    fn assert_early_manifest_header(encoded: &[u8], reader_flags: u64, writer_flags: u64) {
        let mut wire = &encoded[4..];
        let mut tags = Vec::new();
        while !wire.is_empty() {
            let (tag, kind) = decode_key(&mut wire).unwrap();
            tags.push(tag);
            if matches!(tag, 9 | 10) {
                assert_eq!(kind, WireType::Varint);
                let flags = if tag == 9 { reader_flags } else { writer_flags };
                assert_eq!(decode_varint(&mut wire).unwrap(), flags);
            } else {
                skip_field(kind, tag, &mut wire, DecodeContext::default()).unwrap();
            }
        }
        let early_tags = [3, 7, 9, 10, 20, 6, 12, 23];
        assert_eq!(tags[..early_tags.len()], early_tags);
        assert!(tags.iter().position(|&tag| tag == 1).unwrap() >= early_tags.len());
        assert!(tags.iter().position(|&tag| tag == 2).unwrap() >= early_tags.len());
        for tag in early_tags {
            assert_eq!(tags.iter().filter(|&&actual| actual == tag).count(), 1);
        }
    }

    #[test]
    fn test_early_manifest_header_emits_deprecated_transaction_offset() {
        let mut rest = pb::Manifest {
            transaction_section_deprecated: Some(0),
            ..Default::default()
        };
        let mut header = Vec::new();
        encode_early_manifest_header(&mut rest, &mut header);

        let mut wire = header.as_slice();
        for tag in [9, 10, 21] {
            assert_eq!(decode_key(&mut wire).unwrap(), (tag, WireType::Varint));
            assert_eq!(decode_varint(&mut wire).unwrap(), 0);
        }
        assert!(wire.is_empty());
        assert!(rest.transaction_section_deprecated.is_none());
    }

    #[test]
    fn test_cached_fragments_account_for_vec_allocation_capacity() {
        let mut manifest = manifest_with_fragments(1);
        let uncached_size = manifest.deep_size_of();

        encode_message(&mut manifest);
        let cached_size = manifest.deep_size_of();
        let message_bytes = manifest.serialized().len() + 4;
        let retained_bytes = cached_size - uncached_size;

        assert!(
            retained_bytes > message_bytes + 32 * 1024,
            "cache retained {retained_bytes} bytes for a {message_bytes}-byte message; \
             it must account for the Vec allocation capacity"
        );
    }

    #[rstest]
    #[case::zero_flags(0, 0)]
    #[case::nonzero_flags(FLAG_STABLE_ROW_IDS, FLAG_STABLE_ROW_IDS | FLAG_OBJECT_METADATA)]
    fn test_encode_manifest_message_matches_prost(
        #[case] reader_flags: u64,
        #[case] writer_flags: u64,
    ) {
        let mut manifest = manifest_with_section_offsets(20);
        manifest.reader_feature_flags = reader_flags;
        manifest.writer_feature_flags = writer_flags;
        let expected = pb::Manifest::from(&manifest);

        // Cold: every fragment is encoded.
        assert!(manifest.encoded_fragments().is_none());
        let cold = encode_message(&mut manifest);
        assert_eq!(decode_manifest_message(&cold), expected);
        assert_early_manifest_header(&cold, reader_flags, writer_flags);
        let cached = manifest.encoded_fragments().unwrap();
        assert!(cached.iter().all(Option::is_some));

        // Warm: every fragment is copied from the cache.
        assert_eq!(encode_message(&mut manifest), cold);

        // Partly warm: fragments without cached bytes are encoded.
        let partial = manifest
            .encoded_fragments()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(i, bytes)| bytes.clone().filter(|_| i % 4 != 0))
            .collect();
        manifest.set_encoded_fragments(partial, cold.len());
        assert_eq!(encode_message(&mut manifest), cold);

        // No fragments.
        let mut empty = manifest_with_fragments(0);
        let empty_encoded = encode_message(&mut empty);
        assert_eq!(
            decode_manifest_message(&empty_encoded),
            pb::Manifest::from(&empty)
        );
    }

    /// Parallel encoding, in chunks that do not divide the fragment count,
    /// produces the same message as encoding sequentially.
    #[rstest]
    #[case::cold(0)]
    #[case::partly_warm(3)]
    fn test_encode_manifest_message_parallel_matches_prost(#[case] keep_every: usize) {
        let parallel = ParallelEncode {
            min_uncached: 8,
            chunk_fragments: 7,
        };
        let mut manifest = manifest_with_section_offsets(50);
        let expected = pb::Manifest::from(&manifest);

        let mut sequential = manifest.clone();
        let cold = encode_message_with(&mut manifest, parallel);
        assert_eq!(cold, encode_message(&mut sequential));
        assert_eq!(decode_manifest_message(&cold), expected);
        assert_early_manifest_header(
            &cold,
            manifest.reader_feature_flags,
            manifest.writer_feature_flags,
        );
        if keep_every > 0 {
            let partial = manifest
                .encoded_fragments()
                .unwrap()
                .iter()
                .enumerate()
                .map(|(i, bytes)| bytes.clone().filter(|_| i % keep_every == 0))
                .collect();
            manifest.set_encoded_fragments(partial, cold.len());
        }

        assert_eq!(encode_message_with(&mut manifest, parallel), cold);
        let cached = manifest.encoded_fragments().unwrap();
        assert_eq!(cached.len(), 50);
        assert!(cached.iter().all(Option::is_some));

        // Warm: every fragment is copied from the cache.
        assert_eq!(encode_message_with(&mut manifest, parallel), cold);
    }

    #[test]
    fn test_encode_manifest_message_ignores_cache_of_replaced_fragments() {
        let mut manifest = manifest_with_fragments(10);
        encode_message(&mut manifest);
        assert!(manifest.encoded_fragments().is_some());

        // Replacing the fragment list, or mutating it, makes the cache stale.
        let mut fragments = manifest.fragments.as_ref().clone();
        fragments[3].physical_rows = Some(1);
        manifest.fragments = Arc::new(fragments);
        assert!(manifest.encoded_fragments().is_none());
        let encoded = encode_message(&mut manifest);
        assert_eq!(
            decode_manifest_message(&encoded),
            pb::Manifest::from(&manifest)
        );

        Arc::make_mut(&mut manifest.fragments)[4].physical_rows = Some(2);
        assert!(manifest.encoded_fragments().is_none());
        let encoded = encode_message(&mut manifest);
        assert_eq!(
            decode_manifest_message(&encoded),
            pb::Manifest::from(&manifest)
        );
    }

    #[test]
    fn test_encode_manifest_message_does_not_cache_unknown_file_sizes() {
        let mut manifest = manifest_with_fragments(3);
        let mut fragments = manifest.fragments.as_ref().clone();
        fragments[1].add_file(
            "data/unsized.lance",
            vec![1],
            vec![1],
            ConcreteFileVersion::V2_0,
            None,
        );
        manifest.fragments = Arc::new(fragments);

        let encoded = encode_message(&mut manifest);
        assert_eq!(
            decode_manifest_message(&encoded),
            pb::Manifest::from(&manifest)
        );
        let cached = manifest.encoded_fragments().unwrap();
        assert_eq!(
            cached.iter().map(Option::is_some).collect::<Vec<_>>(),
            vec![true, false, true]
        );
    }

    #[test]
    fn test_manifest_message_len_prefix_rejects_oversized_messages() {
        assert_eq!(manifest_message_len_prefix(0).unwrap(), 0);
        assert_eq!(
            manifest_message_len_prefix(u32::MAX as usize).unwrap(),
            u32::MAX
        );
        if let Some(oversized) = (u32::MAX as usize).checked_add(1) {
            let err = manifest_message_len_prefix(oversized).unwrap_err();
            assert!(
                err.to_string().contains("exceeds"),
                "unexpected error: {err}"
            );
        }
    }

    async fn write_manifest_file(store: &Storage, path: &Path, manifest: &mut Manifest) {
        let mut writer = store.create(path).await.unwrap();
        let pos = write_manifest(writer.as_mut(), manifest, Some(vec![]), None)
            .await
            .unwrap();
        writer
            .write_magics(pos, MAJOR_VERSION, MINOR_VERSION, MAGIC)
            .await
            .unwrap();
        Writer::shutdown(writer.as_mut()).await.unwrap();
    }

    /// A manifest file written from cached fragment bytes is byte-identical to
    /// one written by encoding every fragment, and reads back the same.
    #[tokio::test]
    async fn test_write_manifest_from_cached_fragments_matches_cold_write() {
        let store = Storage::memory();
        let mut manifest = manifest_with_fragments(50);

        let cold = Path::from("cold");
        write_manifest_file(&store, &cold, &mut manifest).await;
        assert!(manifest.encoded_fragments().is_some());

        let warm = Path::from("warm");
        write_manifest_file(&store, &warm, &mut manifest).await;
        assert_eq!(
            store.read_one_all(&warm).await.unwrap(),
            store.read_one_all(&cold).await.unwrap()
        );

        let read_back = read_manifest(&store, &warm, None).await.unwrap();
        assert!(read_back.encoded_fragments().is_none());
        assert_eq!(read_back, manifest);
    }

    mod manifest_section_tests {
        use super::*;
        use crate::feature_flags::{FLAG_FRAGMENT_REUSE_INDEX, FLAG_STABLE_ROW_IDS, FLAG_UNKNOWN};
        use crate::format::Transaction;
        use crate::io::commit::{ManifestLocation, ManifestNamingScheme};
        use crate::transaction::Transaction as SemanticTransaction;
        use byteorder::{ByteOrder, LittleEndian};
        use bytes::Bytes;
        use lance_derive::async_trait;
        use lance_file::format::{MAGIC, MAJOR_VERSION, MINOR_VERSION};
        use lance_io::storage::{
            BackendWrapper, CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload,
            ObjectMeta, PaginatedListOptions, PaginatedListResult, PutMultipartOptions, PutOptions,
            PutPayload, PutResult, RenameOptions, StorageBackend,
        };
        use prost::Message;
        use std::collections::HashMap;
        use std::ops::Range;
        use std::sync::Arc;

        fn large_manifest(num_fragments: u64, payload_size: usize) -> Manifest {
            let mut manifest = super::manifest_with_fragments(num_fragments);
            for (id, fragment) in Arc::make_mut(&mut manifest.fragments)
                .iter_mut()
                .enumerate()
            {
                fragment.metadata.insert(
                    "payload".to_string(),
                    format!("{id}:{}", "x".repeat(payload_size)),
                );
            }
            manifest.reader_feature_flags = 0;
            manifest.writer_feature_flags = 0;
            manifest.index_section = None;
            manifest.transaction_file = None;
            manifest.transaction_section = None;
            manifest
        }

        fn transaction(tag: &str) -> pb::Transaction {
            pb::Transaction {
                read_version: 7,
                uuid: "00000000-0000-0000-0000-000000000001".to_string(),
                tag: tag.to_string(),
                transaction_properties: HashMap::from([(
                    "fixture".to_string(),
                    "manifest-sections".to_string(),
                )]),
                operation: Some(pb::transaction::Operation::Append(
                    pb::transaction::Append::default(),
                )),
            }
        }

        fn sample_index(name: &str) -> IndexMetadata {
            let mut index = crate::transaction::test_support::sample_index_metadata(name);
            index.created_at = None;
            index
        }

        fn location(path: &Path, size: u64) -> ManifestLocation {
            ManifestLocation {
                version: 1,
                path: path.clone(),
                size: Some(size),
                naming_scheme: ManifestNamingScheme::V1,
                e_tag: None,
                identity: None,
                last_modified: None,
            }
        }

        async fn write_early_manifest(
            store: &Storage,
            path: &Path,
            manifest: &mut Manifest,
            indices: Option<Vec<IndexMetadata>>,
            transaction: Option<Transaction>,
        ) -> ManifestLocation {
            let written = crate::io::commit::write_manifest_file_to_path(
                store,
                manifest,
                indices,
                path,
                transaction,
            )
            .await
            .unwrap();
            location(path, written.size as u64)
        }

        fn with_footer(mut body: Vec<u8>, manifest_pos: usize) -> Vec<u8> {
            body.extend_from_slice(&(manifest_pos as i64).to_le_bytes());
            body.extend_from_slice(&MAJOR_VERSION.to_le_bytes());
            body.extend_from_slice(&MINOR_VERSION.to_le_bytes());
            body.extend_from_slice(MAGIC);
            body
        }

        async fn write_raw_manifest(
            store: &Storage,
            path: &Path,
            body: Vec<u8>,
            manifest_pos: usize,
        ) -> ManifestLocation {
            let bytes = with_footer(body, manifest_pos);
            let size = bytes.len() as u64;
            store
                .put_payload(path, Bytes::from(bytes).into())
                .await
                .unwrap();
            location(path, size)
        }

        fn encode_varint_field(tag: u32, value: u64) -> Vec<u8> {
            let mut field = Vec::new();
            prost::encoding::encode_key(tag, WireType::Varint, &mut field);
            encode_varint(value, &mut field);
            field
        }

        fn encode_bytes_field(tag: u32, value: &[u8]) -> Vec<u8> {
            let mut field = Vec::new();
            prost::encoding::encode_key(tag, WireType::LengthDelimited, &mut field);
            encode_varint(value.len() as u64, &mut field);
            field.extend_from_slice(value);
            field
        }

        fn append_section_frame(body: &mut Vec<u8>, message: &[u8]) -> u64 {
            let pos = body.len() as u64;
            body.extend_from_slice(&(message.len() as u32).to_le_bytes());
            body.extend_from_slice(message);
            pos
        }

        async fn write_custom_manifest(
            store: &Storage,
            path: &Path,
            section_body: &[u8],
            fields: &[Vec<u8>],
        ) -> ManifestLocation {
            let mut body = section_body.to_vec();
            let manifest_pos = body.len();
            let message = fields.iter().flatten().copied().collect::<Vec<_>>();
            body.extend_from_slice(&(message.len() as u32).to_le_bytes());
            body.extend_from_slice(&message);
            write_raw_manifest(store, path, body, manifest_pos).await
        }

        #[derive(Debug)]
        struct ReplaceAfterTailBackend {
            target: Arc<dyn StorageBackend>,
            path: Path,
            replacement: Bytes,
            replaced: Arc<AtomicBool>,
            reject_if_match: bool,
        }

        impl std::fmt::Display for ReplaceAfterTailBackend {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "ReplaceAfterTailBackend({})", self.target)
            }
        }

        #[async_trait]
        impl StorageBackend for ReplaceAfterTailBackend {
            async fn put_opts(
                &self,
                location: &Path,
                payload: PutPayload,
                options: PutOptions,
            ) -> lance_io::storage::Result<PutResult> {
                self.target.put_opts(location, payload, options).await
            }

            async fn put_multipart_opts(
                &self,
                location: &Path,
                options: PutMultipartOptions,
            ) -> lance_io::storage::Result<Box<dyn MultipartUpload>> {
                self.target.put_multipart_opts(location, options).await
            }

            async fn get_opts(
                &self,
                location: &Path,
                options: GetOptions,
            ) -> lance_io::storage::Result<GetResult> {
                if self.reject_if_match && options.if_match.is_some() {
                    return Err(lance_io::storage::Error::NotSupported {
                        source: "conditional GET unsupported in test backend".into(),
                    });
                }
                let result = self.target.get_opts(location, options.clone()).await?;
                if location == &self.path
                    && options.range.is_some()
                    && !self.replaced.swap(true, Ordering::SeqCst)
                {
                    self.target
                        .put_opts(
                            &self.path,
                            self.replacement.clone().into(),
                            PutOptions::default(),
                        )
                        .await?;
                }
                Ok(result)
            }

            async fn get_ranges(
                &self,
                location: &Path,
                ranges: &[Range<u64>],
            ) -> lance_io::storage::Result<Vec<Bytes>> {
                self.target.get_ranges(location, ranges).await
            }

            fn delete_stream(
                &self,
                locations: futures::stream::BoxStream<'static, lance_io::storage::Result<Path>>,
            ) -> futures::stream::BoxStream<'static, lance_io::storage::Result<Path>> {
                self.target.delete_stream(locations)
            }

            fn list(
                &self,
                prefix: Option<&Path>,
            ) -> futures::stream::BoxStream<'static, lance_io::storage::Result<ObjectMeta>>
            {
                self.target.list(prefix)
            }

            fn list_with_offset(
                &self,
                prefix: Option<&Path>,
                offset: &Path,
            ) -> futures::stream::BoxStream<'static, lance_io::storage::Result<ObjectMeta>>
            {
                self.target.list_with_offset(prefix, offset)
            }

            async fn list_with_delimiter(
                &self,
                prefix: Option<&Path>,
            ) -> lance_io::storage::Result<ListResult> {
                self.target.list_with_delimiter(prefix).await
            }

            async fn list_paginated(
                &self,
                prefix: Option<&str>,
                options: PaginatedListOptions,
            ) -> lance_io::storage::Result<PaginatedListResult> {
                self.target.list_paginated(prefix, options).await
            }

            async fn copy_opts(
                &self,
                from: &Path,
                to: &Path,
                options: CopyOptions,
            ) -> lance_io::storage::Result<()> {
                self.target.copy_opts(from, to, options).await
            }

            async fn rename_opts(
                &self,
                from: &Path,
                to: &Path,
                options: RenameOptions,
            ) -> lance_io::storage::Result<()> {
                self.target.rename_opts(from, to, options).await
            }
        }

        #[derive(Debug)]
        struct ReplaceAfterTailWrapper {
            path: Path,
            replacement: Bytes,
            replaced: Arc<AtomicBool>,
            reject_if_match: bool,
        }

        impl BackendWrapper for ReplaceAfterTailWrapper {
            fn wrap(
                &self,
                _store_prefix: &str,
                target: Arc<dyn StorageBackend>,
            ) -> Arc<dyn StorageBackend> {
                Arc::new(ReplaceAfterTailBackend {
                    target,
                    path: self.path.clone(),
                    replacement: self.replacement.clone(),
                    replaced: self.replaced.clone(),
                    reject_if_match: self.reject_if_match,
                })
            }
        }

        #[rstest]
        #[case::latest(None)]
        #[case::pinned(Some(()))]
        #[tokio::test]
        async fn test_read_manifest_same_size_replacement_after_tail_snapshot(
            #[case] pinned: Option<()>,
        ) {
            let mut store = Storage::memory();
            let path = Path::from("sections-same-size-replacement.manifest");
            let old_path = Path::from("sections-same-size-replacement-old.manifest");
            let new_path = Path::from("sections-same-size-replacement-new.manifest");
            let old = transaction("A");
            let new = transaction("B");
            let mut old_sections = Vec::new();
            let old_offset = append_section_frame(&mut old_sections, &old.encode_to_vec());
            old_sections.extend(std::iter::repeat_n(0, 70 * 1024));
            write_custom_manifest(
                &store,
                &old_path,
                &old_sections,
                &[
                    encode_varint_field(9, 0),
                    encode_varint_field(23, old_offset),
                ],
            )
            .await;
            let mut new_sections = vec![0; 16];
            let new_offset = append_section_frame(&mut new_sections, &new.encode_to_vec());
            new_sections.extend(std::iter::repeat_n(
                0,
                old_sections.len() - new_sections.len(),
            ));
            assert_ne!(old_offset, new_offset);
            let _new_location = write_custom_manifest(
                &store,
                &new_path,
                &new_sections,
                &[
                    encode_varint_field(9, 0),
                    encode_varint_field(23, new_offset),
                ],
            )
            .await;
            let old_bytes = store.read_one_all(&old_path).await.unwrap();
            let new_bytes = store.read_one_all(&new_path).await.unwrap();
            assert_eq!(
                old_bytes.len(),
                new_bytes.len(),
                "replacement must keep its size"
            );
            store
                .put_payload(&path, old_bytes.clone().into())
                .await
                .unwrap();
            let old_etag = store.stat(&path).await.unwrap().e_tag;
            let mut location = location(&path, old_bytes.len() as u64);
            location.e_tag = if pinned.is_some() { old_etag } else { None };

            let replaced = Arc::new(AtomicBool::new(false));
            let wrapper = ReplaceAfterTailWrapper {
                path: path.clone(),
                replacement: new_bytes,
                replaced: replaced.clone(),
                reject_if_match: false,
            };
            store.apply_wrapper(&wrapper);

            let result = read_manifest_transaction(&store, &location).await;
            if pinned.is_some() {
                let error = result.expect_err("pinned reads must reject replacement");
                assert!(
                    error
                        .to_string()
                        .to_ascii_lowercase()
                        .contains("precondition")
                        || error
                            .to_string()
                            .to_ascii_lowercase()
                            .contains("generation"),
                    "{error}"
                );
            } else {
                assert_eq!(
                    result.unwrap(),
                    ManifestTransaction::Inline(SemanticTransaction::try_from(new).unwrap())
                );
            }
            assert!(
                replaced.load(Ordering::SeqCst),
                "tail snapshot must trigger replacement"
            );
        }

        #[rstest]
        #[case::latest(None)]
        #[case::pinned(Some(()))]
        #[tokio::test]
        async fn test_read_manifest_falls_back_when_if_match_is_unsupported(
            #[case] pinned: Option<()>,
        ) {
            let mut store = Storage::memory();
            let path = Path::from("sections-if-match-unsupported.manifest");
            let expected = transaction("if-match-fallback");
            let mut sections = Vec::new();
            let offset = append_section_frame(&mut sections, &expected.encode_to_vec());
            sections.extend(std::iter::repeat_n(0, 70 * 1024));
            let location_without_etag = write_custom_manifest(
                &store,
                &path,
                &sections,
                &[encode_varint_field(9, 0), encode_varint_field(23, offset)],
            )
            .await;
            let bytes = store.read_one_all(&path).await.unwrap();
            let etag = store.stat(&path).await.unwrap().e_tag;
            let mut location = location_without_etag;
            location.e_tag = if pinned.is_some() { etag } else { None };
            let wrapper = ReplaceAfterTailWrapper {
                path: path.clone(),
                replacement: bytes,
                replaced: Arc::new(AtomicBool::new(false)),
                reject_if_match: true,
            };
            store.apply_wrapper(&wrapper);

            assert_eq!(
                read_manifest_transaction(&store, &location).await.unwrap(),
                ManifestTransaction::Inline(SemanticTransaction::try_from(expected).unwrap())
            );
        }

        #[rstest]
        #[case::buffered(true)]
        #[case::unbuffered(false)]
        #[tokio::test]
        async fn test_read_manifest_sections_rejects_overlapping_frames(
            #[case] fits_in_tail: bool,
        ) {
            let store = Storage::memory();
            let path = Path::from(format!(
                "sections-overlap-{}.manifest",
                if fits_in_tail {
                    "buffered"
                } else {
                    "unbuffered"
                }
            ));
            let mut section_body = u32::MAX.to_le_bytes().to_vec();
            if !fits_in_tail {
                section_body.extend(std::iter::repeat_n(0xaa, 70 * 1024));
            }
            let location = write_custom_manifest(
                &store,
                &path,
                &section_body,
                &[encode_varint_field(6, 0), encode_varint_field(9, 0)],
            )
            .await;

            let error = read_manifest_index_metadata(&store, &location)
                .await
                .expect_err("the section frame overlaps the manifest");
            assert!(matches!(error, Error::CorruptFile { .. }), "{error:?}");
            assert!(error.to_string().contains(path.as_ref()), "{error}");
            assert!(error.to_string().contains("offset 0"), "{error}");
            assert!(
                error.to_string().contains("overlaps the manifest"),
                "{error}"
            );
        }

        #[rstest]
        #[case::buffered(true)]
        #[case::unbuffered(false)]
        #[tokio::test]
        async fn test_read_manifest_section_decode_error_reports_path_and_offset(
            #[case] fits_in_tail: bool,
        ) {
            let store = Storage::memory();
            let path = Path::from(format!(
                "sections-malformed-{}.manifest",
                if fits_in_tail {
                    "buffered"
                } else {
                    "unbuffered"
                }
            ));
            let mut section_body = 1u32.to_le_bytes().to_vec();
            section_body.push(0);
            if !fits_in_tail {
                section_body.extend(std::iter::repeat_n(0xaa, 70 * 1024));
            }
            let location = write_custom_manifest(
                &store,
                &path,
                &section_body,
                &[encode_varint_field(6, 0), encode_varint_field(9, 0)],
            )
            .await;

            let error = read_manifest_index_metadata(&store, &location)
                .await
                .expect_err("the section payload is not a protobuf message");
            assert!(matches!(error, Error::CorruptFile { .. }), "{error:?}");
            assert!(error.to_string().contains(path.as_ref()), "{error}");
            assert!(error.to_string().contains("offset 0"), "{error}");
            assert!(error.to_string().contains("invalid protobuf"), "{error}");
        }

        #[cfg(unix)]
        #[tokio::test]
        async fn test_read_manifest_index_section_above_u32_max() {
            let temp = lance_core::utils::tempfile::TempDir::default();
            let local_path = temp.std_path().join("sparse-index.manifest");
            let section_offset = u32::MAX as u64 + 4096;
            let expected_index = sample_index("sparse");
            let section_bytes = pb::IndexSection {
                indices: vec![pb::IndexMetadata::from(&expected_index)],
            }
            .encode_to_vec();
            let mut section_frame = (section_bytes.len() as u32).to_le_bytes().to_vec();
            section_frame.extend_from_slice(&section_bytes);
            let mut message = encode_varint_field(9, 0);
            message.extend(encode_varint_field(6, section_offset));
            let mut manifest_frame = (message.len() as u32).to_le_bytes().to_vec();
            manifest_frame.extend_from_slice(&message);
            let manifest_pos = section_offset + section_frame.len() as u64;
            let footer_pos = manifest_pos + manifest_frame.len() as u64;
            let mut footer = (manifest_pos as i64).to_le_bytes().to_vec();
            footer.extend_from_slice(&MAJOR_VERSION.to_le_bytes());
            footer.extend_from_slice(&MINOR_VERSION.to_le_bytes());
            footer.extend_from_slice(MAGIC);
            let file = std::fs::File::create(&local_path).unwrap();
            file.write_all_at(&section_frame, section_offset).unwrap();
            file.write_all_at(&manifest_frame, manifest_pos).unwrap();
            file.write_all_at(&footer, footer_pos).unwrap();

            let (store, path) = Storage::from_uri(local_path.to_str().unwrap())
                .await
                .unwrap();
            let location = location(&path, footer_pos + footer.len() as u64);
            let indices = read_manifest_index_metadata(&store, &location)
                .await
                .unwrap();
            assert_eq!(indices.len(), 1);
            assert_eq!(indices[0].uuid, expected_index.uuid);
        }

        #[cfg(unix)]
        #[tokio::test]
        async fn test_read_manifest_transaction_section_above_u32_max() {
            let temp = lance_core::utils::tempfile::TempDir::default();
            let local_path = temp.std_path().join("sparse-transaction.manifest");
            let section_offset = u32::MAX as u64 + 8192;
            let transaction = transaction("sparse");
            let transaction_bytes = transaction.encode_to_vec();
            let mut section_frame = (transaction_bytes.len() as u32).to_le_bytes().to_vec();
            section_frame.extend_from_slice(&transaction_bytes);
            let mut message = encode_varint_field(9, 0);
            message.extend(encode_varint_field(23, section_offset));
            let mut manifest_frame = (message.len() as u32).to_le_bytes().to_vec();
            manifest_frame.extend_from_slice(&message);
            let manifest_pos = section_offset + section_frame.len() as u64;
            let footer_pos = manifest_pos + manifest_frame.len() as u64;
            let mut footer = (manifest_pos as i64).to_le_bytes().to_vec();
            footer.extend_from_slice(&MAJOR_VERSION.to_le_bytes());
            footer.extend_from_slice(&MINOR_VERSION.to_le_bytes());
            footer.extend_from_slice(MAGIC);
            let file = std::fs::File::create(&local_path).unwrap();
            file.write_all_at(&section_frame, section_offset).unwrap();
            file.write_all_at(&manifest_frame, manifest_pos).unwrap();
            file.write_all_at(&footer, footer_pos).unwrap();

            let (store, path) = Storage::from_uri(local_path.to_str().unwrap())
                .await
                .unwrap();
            let location = location(&path, footer_pos + footer.len() as u64);
            assert_eq!(
                read_manifest_transaction(&store, &location).await.unwrap(),
                ManifestTransaction::Inline(SemanticTransaction::try_from(transaction).unwrap())
            );
        }

        #[rstest]
        #[case::tail_buffered(true)]
        #[case::legacy_streamed(false)]
        #[tokio::test]
        async fn test_scan_manifest_duplicate_auxiliary_fields_match_prost_last_wins(
            #[case] fits_in_tail: bool,
        ) {
            let store = Storage::memory();
            let path = Path::from("sections-duplicate-fields.manifest");
            let mut fragment = pb::DataFragment::default();
            if !fits_in_tail {
                fragment
                    .metadata
                    .insert("payload".to_string(), "x".repeat(70 * 1024));
            }
            let mut fields = vec![
                // Keep this exact wire sequence covered: zero flags, offset zero,
                // then a four-byte varint whose final byte carries bit 27.
                vec![0x48, 0x00, 0x30, 0x00, 0x48, 0x80, 0x80, 0x80, 0x40],
                encode_varint_field(10, 0),
                encode_varint_field(6, 7),
                encode_varint_field(9, FLAG_STABLE_ROW_IDS),
                encode_varint_field(10, FLAG_OBJECT_METADATA),
                encode_varint_field(9, FLAG_UNKNOWN),
                encode_bytes_field(12, b"old.txn"),
                encode_bytes_field(12, b"new.txn"),
                encode_varint_field(21, 11),
                encode_varint_field(21, 13),
                encode_varint_field(23, 17),
                encode_varint_field(23, 19),
            ];
            // A small manifest scans to EOF even when both flag words precede
            // the first fragment. The legacy stream sees its fragment first.
            let fragment_field = if fits_in_tail { 2 } else { 0 };
            fields.insert(
                fragment_field,
                encode_bytes_field(2, &fragment.encode_to_vec()),
            );
            let location = write_custom_manifest(&store, &path, &[], &fields).await;

            let bytes = store.read_one_all(&path).await.unwrap();
            let footer = bytes.len() - 16;
            let manifest_pos = LittleEndian::read_u64(&bytes[footer..footer + 8]) as usize;
            let message_start = manifest_pos + 4;
            let message_len = LittleEndian::read_u32(&bytes[manifest_pos..message_start]) as usize;
            let prost_manifest =
                pb::Manifest::decode(&bytes[message_start..message_start + message_len]).unwrap();
            assert_eq!(prost_manifest.reader_feature_flags, FLAG_UNKNOWN);

            let scanned = scan_manifest_sections_with_chunk_size(
                &store,
                &path,
                location.size,
                ManifestReadGeneration::Latest,
                ScanTarget::Transaction,
                MANIFEST_SCAN_CHUNK_SIZE,
            )
            .await
            .unwrap();
            assert_eq!(scanned.reader.is_none(), fits_in_tail);
            assert_eq!(scanned.header.index_section, prost_manifest.index_section);
            assert_eq!(
                scanned.header.reader_feature_flags,
                prost_manifest.reader_feature_flags
            );
            assert_eq!(
                scanned.header.writer_feature_flags,
                prost_manifest.writer_feature_flags
            );
            assert_eq!(
                scanned.header.transaction_section_deprecated,
                prost_manifest.transaction_section_deprecated
            );
            assert_eq!(
                scanned.header.transaction_section,
                prost_manifest.transaction_section
            );
            let transaction_range = scanned
                .header
                .transaction_file_range
                .clone()
                .expect("duplicate transaction file should be retained");
            assert_eq!(
                scanned
                    .read_transaction_file(&store, &path, transaction_range)
                    .await
                    .unwrap(),
                prost_manifest.transaction_file
            );
            let error = read_manifest_index_metadata(&store, &location)
                .await
                .unwrap_err();
            assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
            let error = read_manifest_transaction(&store, &location)
                .await
                .unwrap_err();
            assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
        }

        #[tokio::test]
        async fn test_read_manifest_rejects_oversized_external_transaction_file() {
            let store = Storage::memory();
            let path = Path::from("sections-oversized-transaction-file.manifest");
            let filename = vec![b'x'; MAX_TRANSACTION_FILE_NAME_BYTES as usize + 1];
            let location = write_custom_manifest(
                &store,
                &path,
                &[],
                &[encode_varint_field(9, 0), encode_bytes_field(12, &filename)],
            )
            .await;

            let error = read_manifest_transaction(&store, &location)
                .await
                .expect_err("an oversized transaction filename must be rejected");
            assert!(matches!(error, Error::CorruptFile { .. }), "{error:?}");
            assert!(error.to_string().contains(path.as_ref()), "{error}");
            assert!(error.to_string().contains("filename exceeds"), "{error}");
        }

        #[tokio::test]
        async fn test_read_manifest_ignores_oversized_external_file_for_inline_transaction() {
            let store = Storage::memory();
            let path = Path::from("sections-inline-oversized-transaction-file.manifest");
            let inline_proto = transaction("inline-wins");
            let mut section_body = Vec::new();
            let inline_offset =
                append_section_frame(&mut section_body, &inline_proto.encode_to_vec());
            assert_eq!(inline_offset, 0);
            let filename = vec![b'x'; MAX_TRANSACTION_FILE_NAME_BYTES as usize + 1];
            let location = write_custom_manifest(
                &store,
                &path,
                &section_body,
                &[
                    encode_varint_field(9, 0),
                    encode_bytes_field(12, &filename),
                    encode_varint_field(23, inline_offset),
                ],
            )
            .await;

            assert_eq!(
                read_manifest_transaction(&store, &location).await.unwrap(),
                ManifestTransaction::Inline(SemanticTransaction::try_from(inline_proto).unwrap())
            );
        }

        #[rstest]
        #[case::deprecated_then_current(vec![21, 23, 12])]
        #[case::current_then_deprecated(vec![23, 21, 12])]
        #[tokio::test]
        async fn test_read_manifest_current_transaction_section_wins_in_either_order(
            #[case] field_order: Vec<u32>,
        ) {
            let store = Storage::memory();
            let path = Path::from(format!(
                "sections-transaction-order-{}.manifest",
                field_order[0]
            ));
            let current = transaction("current");
            let deprecated = transaction("deprecated");
            let mut section_body = Vec::new();
            let current_offset = append_section_frame(&mut section_body, &current.encode_to_vec());
            let deprecated_offset =
                append_section_frame(&mut section_body, &deprecated.encode_to_vec());
            assert_eq!(current_offset, 0);
            let mut fields = vec![encode_varint_field(9, 0)];
            for tag in field_order {
                fields.push(match tag {
                    12 => encode_bytes_field(12, b"external.txn"),
                    21 => encode_varint_field(21, deprecated_offset),
                    23 => encode_varint_field(23, current_offset),
                    _ => unreachable!("test field order only contains transaction fields"),
                });
            }
            let location = write_custom_manifest(&store, &path, &section_body, &fields).await;

            assert_eq!(
                read_manifest_transaction(&store, &location).await.unwrap(),
                ManifestTransaction::Inline(SemanticTransaction::try_from(current).unwrap())
            );
        }

        async fn write_legacy_manifest(
            store: &Storage,
            path: &Path,
            manifest: &Manifest,
            inline_transaction: Option<&pb::Transaction>,
            indices: Option<&[IndexMetadata]>,
        ) -> ManifestLocation {
            let mut proto = pb::Manifest::from(manifest);
            let mut body = Vec::new();
            if let Some(indices) = indices {
                let pos = body.len();
                let section = pb::IndexSection {
                    indices: indices.iter().map(pb::IndexMetadata::from).collect(),
                };
                let encoded = section.encode_to_vec();
                body.extend_from_slice(&(encoded.len() as u32).to_le_bytes());
                body.extend_from_slice(&encoded);
                proto.index_section = Some(pos as u64);
            }
            if let Some(transaction) = inline_transaction {
                let pos = body.len();
                let encoded = transaction.encode_to_vec();
                body.extend_from_slice(&(encoded.len() as u32).to_le_bytes());
                body.extend_from_slice(&encoded);
                proto.transaction_section_deprecated = Some(pos as u64);
            }
            let manifest_pos = body.len();
            let encoded = proto.encode_to_vec();
            body.extend_from_slice(&(encoded.len() as u32).to_le_bytes());
            body.extend_from_slice(&encoded);
            write_raw_manifest(store, path, body, manifest_pos).await
        }

        fn read_varint(bytes: &[u8], cursor: &mut usize) -> u64 {
            let mut input = &bytes[*cursor..];
            let before = input.len();
            let value = decode_varint(&mut input).expect("valid protobuf varint");
            *cursor += before - input.len();
            value
        }

        fn corrupt_fragment_payloads(bytes: &mut [u8]) -> usize {
            let footer = bytes.len() - 16;
            let manifest_pos = LittleEndian::read_u64(&bytes[footer..footer + 8]) as usize;
            let message_start = manifest_pos + 4;
            let message_len = LittleEndian::read_u32(&bytes[manifest_pos..message_start]) as usize;
            let message_end = message_start + message_len;
            let mut cursor = message_start;
            let mut fragments = 0;

            while cursor < message_end {
                let key = read_varint(bytes, &mut cursor);
                let tag = key >> 3;
                match key & 7 {
                    0 => {
                        read_varint(bytes, &mut cursor);
                    }
                    1 => cursor += 8,
                    2 => {
                        let len = read_varint(bytes, &mut cursor) as usize;
                        let payload_start = cursor;
                        cursor += len;
                        assert!(
                            cursor <= message_end,
                            "length-delimited field crosses message"
                        );
                        if tag == 2 {
                            bytes[payload_start..cursor].fill(0xff);
                            fragments += 1;
                        }
                    }
                    5 => cursor += 4,
                    wire_type => panic!("unexpected protobuf wire type {wire_type}"),
                }
                assert!(cursor <= message_end, "protobuf field crosses message");
            }
            assert_eq!(cursor, message_end);
            fragments
        }

        #[tokio::test]
        async fn test_read_manifest_sections_skips_corrupt_fragments() {
            let store = Storage::memory();
            let path = Path::from("sections-corrupt.manifest");
            let mut manifest = large_manifest(900, 512);
            let indices = vec![sample_index("primary"), sample_index("selected")];
            let inline_proto = transaction("inline");
            let inline_transaction = Transaction::from(inline_proto.clone());
            let location = write_early_manifest(
                &store,
                &path,
                &mut manifest,
                Some(indices.clone()),
                Some(inline_transaction.clone()),
            )
            .await;

            let mut bytes = store.read_one_all(&path).await.unwrap().to_vec();
            assert!(
                bytes.len() > 256 * 1024,
                "fixture must exceed one scan chunk"
            );
            assert_eq!(corrupt_fragment_payloads(&mut bytes), 900);
            store
                .put_payload(&path, Bytes::from(bytes).into())
                .await
                .unwrap();

            let error = read_manifest(&store, &path, Some(location.size.unwrap()))
                .await
                .unwrap_err();
            assert!(matches!(error, Error::IO { .. }), "{error:?}");
            assert!(
                error
                    .to_string()
                    .to_ascii_lowercase()
                    .contains("invalid varint"),
                "{error}"
            );

            let read_indices = read_manifest_index_metadata(&store, &location)
                .await
                .unwrap();
            assert_eq!(read_indices, indices);

            let selective = read_manifest_index_metadata_selective(&store, &location, |summary| {
                summary.name == "selected"
            })
            .await
            .unwrap();
            assert_eq!(selective.len(), 2);
            assert_eq!(selective[0].summary.name, "primary");
            assert!(selective[0].metadata.is_none());
            assert_eq!(selective[1].summary.name, "selected");
            assert_eq!(selective[1].metadata.as_ref(), Some(&indices[1]));

            assert_eq!(
                read_manifest_transaction(&store, &location).await.unwrap(),
                ManifestTransaction::Inline(SemanticTransaction::try_from(inline_proto).unwrap(),)
            );
        }

        #[tokio::test]
        async fn test_read_manifest_sections_legacy_prost_order_fallback() {
            let cases = [
                (
                    "inline-zero",
                    0,
                    Some(transaction("legacy-zero")),
                    None,
                    Some(vec![sample_index("legacy-zero")]),
                ),
                (
                    "inline-flags",
                    FLAG_STABLE_ROW_IDS,
                    Some(transaction("legacy-flags")),
                    None,
                    Some(vec![sample_index("legacy-flags")]),
                ),
                ("external", 0, None, Some("7-legacy.txn"), None),
                ("none", 0, None, None, None),
            ];

            for (name, reader_flags, inline, external_file, indices) in cases {
                let store = Storage::memory();
                let path = Path::from(format!("legacy-{name}.manifest"));
                let mut manifest = large_manifest(900, 512);
                manifest.reader_feature_flags = reader_flags;
                manifest.transaction_file = external_file.map(str::to_string);
                let location = write_legacy_manifest(
                    &store,
                    &path,
                    &manifest,
                    inline.as_ref(),
                    indices.as_deref(),
                )
                .await;
                assert!(location.size.unwrap() > 256 * 1024);

                let read_indices = read_manifest_index_metadata(&store, &location)
                    .await
                    .unwrap();
                assert_eq!(read_indices, indices.unwrap_or_default());
                let expected = if let Some(transaction) = inline {
                    ManifestTransaction::Inline(SemanticTransaction::try_from(transaction).unwrap())
                } else if let Some(file) = external_file {
                    ManifestTransaction::ExternalFile(file.to_string())
                } else {
                    ManifestTransaction::None
                };
                assert_eq!(
                    read_manifest_transaction(&store, &location).await.unwrap(),
                    expected,
                    "legacy transaction disposition for {name}"
                );
            }
        }

        #[tokio::test]
        async fn test_scan_manifest_sections_tiny_chunk_boundaries() {
            let store = Storage::memory();
            let transaction_file = "t".repeat(256);
            let mut early = large_manifest(64, 256);
            early
                .table_metadata
                .insert("multi_chunk".to_string(), "m".repeat(80 * 1024));
            early.transaction_file = Some(transaction_file.clone());
            let early_body = super::encode_message(&mut early);
            let early_path = Path::from("sections-early-chunks.manifest");
            let early_location = write_raw_manifest(&store, &early_path, early_body, 0).await;
            assert!(early_location.size.unwrap() > 64 * 1024);

            let mut legacy = large_manifest(64, 256);
            legacy
                .table_metadata
                .insert("multi_chunk".to_string(), "l".repeat(80 * 1024));
            legacy.transaction_file = Some(transaction_file.clone());
            let legacy_path = Path::from("sections-legacy-chunks.manifest");
            let legacy_location =
                write_legacy_manifest(&store, &legacy_path, &legacy, None, None).await;
            assert!(legacy_location.size.unwrap() > 64 * 1024);

            for chunk_size in [1, 3, 7, 17, 64, 65_536] {
                let early_scan = super::scan_manifest_sections_with_chunk_size(
                    &store,
                    &early_path,
                    early_location.size,
                    super::ManifestReadGeneration::Latest,
                    super::ScanTarget::Transaction,
                    chunk_size,
                )
                .await
                .unwrap();
                assert!(early_scan.header.index_section.is_none());
                assert_eq!(early_scan.header.reader_feature_flags, 0);
                let range = early_scan
                    .header
                    .transaction_file_range
                    .clone()
                    .expect("transaction filename range");
                assert_eq!(
                    early_scan
                        .read_transaction_file(&store, &early_path, range)
                        .await
                        .unwrap(),
                    transaction_file
                );

                let legacy_scan = super::scan_manifest_sections_with_chunk_size(
                    &store,
                    &legacy_path,
                    legacy_location.size,
                    super::ManifestReadGeneration::Latest,
                    super::ScanTarget::Transaction,
                    chunk_size,
                )
                .await
                .unwrap();
                assert!(legacy_scan.header.index_section.is_none());
                assert_eq!(legacy_scan.header.reader_feature_flags, 0);
                let range = legacy_scan
                    .header
                    .transaction_file_range
                    .clone()
                    .expect("transaction filename range");
                assert_eq!(
                    legacy_scan
                        .read_transaction_file(&store, &legacy_path, range)
                        .await
                        .unwrap(),
                    transaction_file
                );
            }
        }

        fn assert_bounded_io(stats: &lance_io::utils::tracking_store::IoStats) {
            assert!(
                stats.read_iops > 0,
                "the reader must issue at least one read"
            );
            assert!(
                stats.read_bytes < 256 * 1024,
                "read {} bytes in {} requests",
                stats.read_bytes,
                stats.read_iops
            );
            assert!(
                stats.read_iops <= 2,
                "read in too many requests: {}",
                stats.read_iops
            );
        }

        #[tokio::test]
        async fn test_read_manifest_sections_bounds_eight_mib_block_for_large_peer_section() {
            let (store, _) = Storage::from_uri("memory://sections-peer-bound")
                .await
                .unwrap();
            let store = store.with_block_size(8 * 1024 * 1024);

            let small_index_path = Path::from("sections-small-index-large-tx.manifest");
            let mut large_transaction = transaction("large");
            large_transaction
                .transaction_properties
                .insert("payload".to_string(), "x".repeat(320 * 1024));
            let mut sections = Vec::new();
            let small_index = sample_index("small");
            let index_offset = append_section_frame(
                &mut sections,
                &pb::IndexSection {
                    indices: vec![pb::IndexMetadata::from(&small_index)],
                }
                .encode_to_vec(),
            );
            let transaction_offset =
                append_section_frame(&mut sections, &large_transaction.encode_to_vec());
            let small_index_location = write_custom_manifest(
                &store,
                &small_index_path,
                &sections,
                &[
                    encode_varint_field(9, 0),
                    encode_varint_field(6, index_offset),
                    encode_varint_field(23, transaction_offset),
                ],
            )
            .await;
            assert!(small_index_location.size.unwrap() > 100 * 1024);
            store.io_stats_incremental();
            assert_eq!(
                read_manifest_index_metadata(&store, &small_index_location)
                    .await
                    .unwrap(),
                vec![small_index]
            );
            assert_bounded_io(&store.io_stats_incremental());

            assert_eq!(
                read_manifest_transaction(&store, &small_index_location)
                    .await
                    .unwrap(),
                ManifestTransaction::Inline(
                    SemanticTransaction::try_from(large_transaction.clone()).unwrap()
                )
            );

            let large_index_path = Path::from("sections-large-index-small-tx.manifest");
            let large_index_metadata = sample_index("large");
            let mut large_index = pb::IndexMetadata::from(&large_index_metadata);
            large_index.name = "x".repeat(320 * 1024);
            let large_index_body = pb::IndexSection {
                indices: vec![large_index],
            }
            .encode_to_vec();
            let mut sections = Vec::new();
            let index_offset = append_section_frame(&mut sections, &large_index_body);
            let small_transaction = transaction("small");
            let transaction_offset =
                append_section_frame(&mut sections, &small_transaction.encode_to_vec());
            // Force a range read for the transaction on this direction too.
            sections.resize(sections.len() + MANIFEST_TAIL_SIZE as usize, 0);
            let large_index_location = write_custom_manifest(
                &store,
                &large_index_path,
                &sections,
                &[
                    encode_varint_field(9, 0),
                    encode_varint_field(6, index_offset),
                    encode_varint_field(23, transaction_offset),
                ],
            )
            .await;
            assert!(large_index_location.size.unwrap() > 100 * 1024);
            store.io_stats_incremental();
            assert_eq!(
                read_manifest_transaction(&store, &large_index_location)
                    .await
                    .unwrap(),
                ManifestTransaction::Inline(
                    SemanticTransaction::try_from(small_transaction).unwrap()
                )
            );
            assert_bounded_io(&store.io_stats_incremental());
            let indices = read_manifest_index_metadata(&store, &large_index_location)
                .await
                .unwrap();
            assert_eq!(indices.len(), 1);
            assert_eq!(indices[0].name, "x".repeat(320 * 1024));
        }

        #[tokio::test]
        async fn test_read_manifest_sections_early_flags_with_late_pointers() {
            let store = Storage::memory();
            let path = Path::from("early-flags-late-sections.manifest");
            let index = sample_index("live-index");
            let section = pb::IndexSection {
                indices: vec![pb::IndexMetadata::from(&index)],
            };
            let mut sections = Vec::new();
            let index_pos = append_section_frame(&mut sections, &section.encode_to_vec());
            let tx_proto = transaction("live-transaction");
            let tx_pos = append_section_frame(&mut sections, &tx_proto.encode_to_vec());
            let mut rest = pb::Manifest::from(&large_manifest(1, 70 * 1024));
            rest.index_section = Some(index_pos);
            rest.transaction_section = Some(tx_pos);
            let location = write_custom_manifest(
                &store,
                &path,
                &sections,
                &[
                    encode_varint_field(9, 0),
                    encode_varint_field(10, 0),
                    encode_bytes_field(12, b"early-external.txn"),
                    rest.encode_to_vec(),
                ],
            )
            .await;
            assert!(location.size.unwrap() > MANIFEST_TAIL_SIZE);

            let full = read_manifest(&store, &path, location.size).await.unwrap();
            assert_eq!(
                read_manifest_indexes(&store, &location, &full)
                    .await
                    .unwrap(),
                vec![index.clone()]
            );
            assert_eq!(full.transaction_section, Some(tx_pos as usize));

            assert_eq!(
                read_manifest_index_metadata(&store, &location)
                    .await
                    .unwrap(),
                vec![index]
            );
            assert_eq!(
                read_manifest_transaction(&store, &location).await.unwrap(),
                ManifestTransaction::Inline(SemanticTransaction::try_from(tx_proto).unwrap())
            );
        }

        #[tokio::test]
        async fn test_read_manifest_sections_scans_large_unindexed_external_transaction() {
            let (store, _) = Storage::from_uri("memory://sections-external-scan")
                .await
                .unwrap();
            let store = store.with_block_size(8 * 1024 * 1024);
            let path = Path::from("sections-large-unindexed-external.manifest");
            let mut manifest = large_manifest(3000, 768);
            manifest.transaction_file = Some("7-external.txn".to_string());
            let location = write_early_manifest(&store, &path, &mut manifest, None, None).await;
            assert!(location.size.unwrap() > 2 * 1024 * 1024);
            assert!(location.size.unwrap() < 8 * 1024 * 1024);

            let mut bytes = store.read_one_all(&path).await.unwrap().to_vec();
            assert_eq!(corrupt_fragment_payloads(&mut bytes), 3000);
            store
                .put_payload(&path, Bytes::from(bytes).into())
                .await
                .unwrap();

            assert_eq!(
                read_manifest_transaction(&store, &location).await.unwrap(),
                ManifestTransaction::ExternalFile("7-external.txn".to_string())
            );
            assert!(
                read_manifest_index_metadata(&store, &location)
                    .await
                    .unwrap()
                    .is_empty()
            );
        }

        #[rstest]
        #[case::tail_buffered(0)]
        #[case::streamed(70 * 1024)]
        #[tokio::test]
        async fn test_read_manifest_sections_late_overrides(#[case] payload_size: usize) {
            let store = Storage::memory();
            let path = Path::from(format!("late-overrides-{payload_size}.manifest"));
            let old_index = sample_index("old-index");
            let live_index = sample_index("live-index");
            let mut sections = Vec::new();
            let old_index_pos = append_section_frame(
                &mut sections,
                &pb::IndexSection {
                    indices: vec![pb::IndexMetadata::from(&old_index)],
                }
                .encode_to_vec(),
            );
            let live_index_pos = append_section_frame(
                &mut sections,
                &pb::IndexSection {
                    indices: vec![pb::IndexMetadata::from(&live_index)],
                }
                .encode_to_vec(),
            );
            let old_tx_pos = append_section_frame(
                &mut sections,
                &transaction("old-transaction").encode_to_vec(),
            );
            let live_tx = transaction("live-transaction");
            let live_tx_pos = append_section_frame(&mut sections, &live_tx.encode_to_vec());
            let mut rest = pb::Manifest::from(&large_manifest(1, payload_size));
            rest.index_section = Some(live_index_pos);
            rest.transaction_section = Some(live_tx_pos);
            let location = write_custom_manifest(
                &store,
                &path,
                &sections,
                &[
                    encode_varint_field(9, 0),
                    encode_varint_field(10, 0),
                    encode_varint_field(6, old_index_pos),
                    encode_varint_field(23, old_tx_pos),
                    rest.encode_to_vec(),
                ],
            )
            .await;

            let full = read_manifest(&store, &path, location.size).await.unwrap();
            assert_eq!(
                read_manifest_indexes(&store, &location, &full)
                    .await
                    .unwrap(),
                vec![live_index.clone()]
            );
            assert_eq!(full.transaction_section, Some(live_tx_pos as usize));

            assert_eq!(
                read_manifest_index_metadata(&store, &location)
                    .await
                    .unwrap(),
                vec![live_index]
            );
            assert_eq!(
                read_manifest_transaction(&store, &location).await.unwrap(),
                ManifestTransaction::Inline(SemanticTransaction::try_from(live_tx).unwrap())
            );

            // A later unknown reader-flag override after fragments must still be rejected.
            let flag_path = Path::from(format!("late-flag-override-{payload_size}.manifest"));
            let mut flag_rest = pb::Manifest::from(&large_manifest(1, payload_size));
            flag_rest.reader_feature_flags = FLAG_UNKNOWN;
            let flag_location = write_custom_manifest(
                &store,
                &flag_path,
                &sections,
                &[
                    encode_varint_field(9, 0),
                    encode_varint_field(10, 0),
                    encode_varint_field(6, old_index_pos),
                    encode_varint_field(23, old_tx_pos),
                    flag_rest.encode_to_vec(),
                ],
            )
            .await;
            assert!(matches!(
                read_manifest_index_metadata(&store, &flag_location)
                    .await
                    .unwrap_err(),
                Error::NotSupported { .. }
            ));
            assert!(matches!(
                read_manifest_transaction(&store, &flag_location)
                    .await
                    .unwrap_err(),
                Error::NotSupported { .. }
            ));
        }

        #[tokio::test]
        async fn test_read_manifest_sections_bounded_io_on_large_manifest() {
            let (store, _) = Storage::from_uri("memory://sections-bounded")
                .await
                .unwrap();
            let store = store.with_block_size(8 * 1024 * 1024);
            let with_path = Path::from("sections-bounded-with.manifest");
            let without_path = Path::from("sections-bounded-without.manifest");
            // Large length-delimited fragments (> 2.5 MiB total, smaller than the
            // 8 MiB block size) prove that range reads skip fragment payloads
            // without fetching skipped middle chunks or buffering the whole file.
            let mut with_sections = large_manifest(10, 256 * 1024);
            let index = sample_index("bounded");
            let inline_proto = transaction("bounded");
            let inline_transaction = Transaction::from(inline_proto.clone());
            let with_location = write_early_manifest(
                &store,
                &with_path,
                &mut with_sections,
                Some(vec![index.clone()]),
                Some(inline_transaction.clone()),
            )
            .await;
            assert!(with_location.size.unwrap() > 2 * 1024 * 1024);
            assert!(with_location.size.unwrap() < 8 * 1024 * 1024);

            let empty_index_path = Path::from("sections-bounded-empty-index.manifest");
            let mut empty_index_manifest = large_manifest(10, 256 * 1024);
            let empty_index_location = write_early_manifest(
                &store,
                &empty_index_path,
                &mut empty_index_manifest,
                Some(vec![]),
                Some(inline_transaction.clone()),
            )
            .await;
            assert!(empty_index_location.size.unwrap() > 2 * 1024 * 1024);
            assert!(empty_index_location.size.unwrap() < 8 * 1024 * 1024);

            let mut without_sections = large_manifest(10, 256 * 1024);
            let without_proto = transaction("bounded-without-index");
            let without_transaction = Transaction::from(without_proto.clone());
            let without_location = write_early_manifest(
                &store,
                &without_path,
                &mut without_sections,
                None,
                Some(without_transaction.clone()),
            )
            .await;
            assert!(without_location.size.unwrap() > 2 * 1024 * 1024);
            assert!(without_location.size.unwrap() < 8 * 1024 * 1024);

            let assert_skips_payloads = |stats: &lance_io::utils::tracking_store::IoStats,
                                         file_size: u64| {
                assert!(stats.read_iops > 0);
                assert!(
                    stats.read_bytes < file_size / 2,
                    "read {} bytes out of {} ({} requests)",
                    stats.read_bytes,
                    file_size,
                    stats.read_iops
                );
            };
            store.io_stats_incremental();

            let read_indices = read_manifest_index_metadata(&store, &with_location)
                .await
                .unwrap();
            assert_eq!(read_indices, vec![index]);
            assert_skips_payloads(&store.io_stats_incremental(), with_location.size.unwrap());

            assert_eq!(
                read_manifest_transaction(&store, &with_location)
                    .await
                    .unwrap(),
                ManifestTransaction::Inline(SemanticTransaction::try_from(inline_proto).unwrap())
            );
            assert_skips_payloads(&store.io_stats_incremental(), with_location.size.unwrap());

            assert!(
                read_manifest_index_metadata(&store, &empty_index_location)
                    .await
                    .unwrap()
                    .is_empty()
            );
            assert_skips_payloads(
                &store.io_stats_incremental(),
                empty_index_location.size.unwrap(),
            );

            assert_eq!(
                read_manifest_transaction(&store, &without_location)
                    .await
                    .unwrap(),
                ManifestTransaction::Inline(SemanticTransaction::try_from(without_proto).unwrap())
            );
            assert_skips_payloads(
                &store.io_stats_incremental(),
                without_location.size.unwrap(),
            );

            assert!(
                read_manifest_index_metadata(&store, &without_location)
                    .await
                    .unwrap()
                    .is_empty()
            );
            assert_skips_payloads(
                &store.io_stats_incremental(),
                without_location.size.unwrap(),
            );
        }

        #[test]
        fn test_manifest_section_readers_are_send() {
            fn assert_send<F: std::future::Future + Send>(_: &F) {}

            let store = Storage::memory();
            let loc = location(&Path::from("sections-send.manifest"), 0);
            assert_send(&read_manifest_index_metadata(&store, &loc));
            assert_send(&read_manifest_index_metadata_selective(
                &store,
                &loc,
                |_| false,
            ));
            assert_send(&read_manifest_transaction(&store, &loc));
            assert_send(&crate::system_index::mem_wal::read_mem_wal_index_details(
                &store, &loc,
            ));
        }

        #[tokio::test]
        async fn test_read_manifest_sections_refuses_unsupported_reader_flags() {
            let store = Storage::memory();
            let path = Path::from("sections-unsupported-flags.manifest");
            let mut manifest = large_manifest(2, 64);
            manifest.reader_feature_flags = FLAG_UNKNOWN;
            let location = write_early_manifest(
                &store,
                &path,
                &mut manifest,
                Some(vec![sample_index("idx")]),
                Some(Transaction::from(transaction("unsupported"))),
            )
            .await;

            let error = read_manifest_index_metadata(&store, &location)
                .await
                .unwrap_err();
            assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
            assert!(error.to_string().contains("cannot be read"), "{error}");

            let error = read_manifest_index_metadata_selective(&store, &location, |_| true)
                .await
                .unwrap_err();
            assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");

            let error = read_manifest_transaction(&store, &location)
                .await
                .unwrap_err();
            assert!(matches!(error, Error::NotSupported { .. }), "{error:?}");
        }

        #[tokio::test]
        async fn test_read_manifest_sections_rejects_mismatched_paired_flags() {
            let store = Storage::memory();
            let path = Path::from("sections-mismatched-paired-flags.manifest");
            let mut manifest = large_manifest(2, 64);
            manifest.reader_feature_flags = FLAG_FRAGMENT_REUSE_INDEX;
            manifest.writer_feature_flags = 0;
            let location =
                write_early_manifest(&store, &path, &mut manifest, Some(vec![]), None).await;

            for result in [
                read_manifest_index_metadata(&store, &location)
                    .await
                    .map(|_| ()),
                read_manifest_transaction(&store, &location)
                    .await
                    .map(|_| ()),
            ] {
                let error = result.expect_err("mismatched feature words must be corrupt");
                assert!(matches!(error, Error::CorruptFile { .. }), "{error:?}");
                assert!(error.to_string().contains("FRI"), "{error}");
            }
        }
    }
}
