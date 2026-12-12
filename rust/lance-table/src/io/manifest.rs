// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use byteorder::{ByteOrder, LittleEndian};
use bytes::{Buf, Bytes};
use futures::TryStreamExt;
use lance_derive::async_trait;
use lance_file::{
    version::ConcreteFileVersion,
    versions::v1::{
        encoding::write_schema_dictionaries, writer::ManifestProvider as V1ManifestProvider,
    },
};
use lance_io::storage::Path;
use prost::Message;
use rayon::prelude::*;
use std::collections::HashMap;
use std::{ops::Range, sync::Arc};
use tokio::io::AsyncWriteExt;
use tracing::instrument;

use lance_core::{Error, Result, datatypes::Schema};
use lance_io::{
    storage::Storage,
    traits::{WriteExt, Writer},
    utils::{ChunkedBuf, METADATA_READ_CHUNK_SIZE, read_message, read_range_in_chunks_u64},
};

use crate::feature_flags::CoveringContract;
use crate::format::{
    DataStorageFormat, Fragment, IndexMetadata, MAGIC, Manifest, Transaction, pb,
    pb_manifest_without_fragments,
};

use super::commit::ManifestLocation;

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
    const PREFETCH_SIZE: u64 = 64 * 1024;
    const SMALL_MANIFEST: u64 = 512 * 1024;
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
        // Listing versions gives us the manifest length. Avoid a
        // second round trip for small manifests, but cap the amount of
        // unrelated index or transaction data we might read before the footer.
        let tail_start = if can_refresh_size && file_size <= SMALL_MANIFEST {
            0
        } else {
            file_size.saturating_sub(PREFETCH_SIZE)
        };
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

#[instrument(level = "debug", skip(storage, manifest))]
pub async fn read_manifest_indexes(
    storage: &Storage,
    location: &ManifestLocation,
    manifest: &Manifest,
) -> Result<Vec<IndexMetadata>> {
    let Some(section) = read_manifest_index_section(storage, location, manifest).await? else {
        return Ok(vec![]);
    };
    let contract = CoveringContract::of(manifest);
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
    let Some(section) = read_manifest_index_section(storage, location, manifest).await? else {
        return Ok(vec![]);
    };
    let contract = CoveringContract::of(manifest);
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
    mut transaction: Option<Transaction>,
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
/// Fragments are appended one `fragments` field at a time: bytes cached in
/// [`Manifest::encoded_fragments`] are copied as they are, and only the other
/// fragments are encoded. prost encodes fields in tag order (`fields` = 1,
/// `fragments` = 2, then the rest), so the message decodes to the same
/// `pb::Manifest` as `pb::Manifest::from(manifest)` and its bytes differ at
/// most in the order of map entries.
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
    transaction: Option<Transaction>,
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
    use lance_core::datatypes::FieldId;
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
    use rand::{Rng, distr::Alphanumeric};
    use rstest::rstest;
    use tokio::io::AsyncWriteExt;

    use super::*;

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
        bytes[footer..footer + 8].copy_from_slice(&offset.to_le_bytes());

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
    #[case::listed_small(100_000, true, 1)]
    #[case::unknown_size(100_000, false, 2)]
    #[case::listed_large(525_000, true, 2)]
    #[tokio::test]
    async fn manifest_range_reads(
        #[case] message_size: usize,
        #[case] listed: bool,
        #[case] reads: u64,
    ) {
        let prefix = 1000;
        let (mut store, path, expected) = write_test_manifest(prefix, message_size).await;
        let size = store.stat(&path).await.unwrap().size;
        let tracker = lance_io::utils::tracking_store::IOTracker::default();
        store.apply_wrapper(&tracker);
        let actual = read_manifest(&store, &path, listed.then_some(size))
            .await
            .unwrap();
        assert_eq!(actual, expected);
        let io = tracker.stats();
        assert_eq!(io.read_iops, reads + u64::from(!listed)); // HEAD without a size hint
        assert_eq!(
            io.read_bytes,
            if reads == 1 {
                size
            } else {
                size - prefix as u64
            }
        );
    }

    #[rstest]
    #[case::undersized(-1)]
    #[case::oversized(1)]
    #[case::clipped_tail(64 * 1024)]
    #[case::tail_starts_past_eof(512 * 1024)]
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
        let roundtripped_manifest = read_manifest(&store, &path, None).await.unwrap();
        assert!(roundtripped_manifest.index_section.is_none());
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
            fields: fields.into_iter().map(FieldId::from).collect(),
            covering_fields: covering_fields.into_iter().map(FieldId::from).collect(),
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
        for (read, written) in read.iter().zip(&entries) {
            assert_eq!(read.keyed_fields(), written.keyed_fields(), "{}", read.name);
            assert_eq!(read.covering_fields, written.covering_fields);
        }

        let suffix_entries = vec![suffix, composite];
        let (location, manifest) =
            write_index_section(&store, FLAG_COVERED_INDEX_METADATA, suffix_entries.clone())
                .await
                .unwrap();
        let declarations = |indices: &[IndexMetadata]| {
            indices
                .iter()
                .map(|index| (index.fields.clone(), index.covering_fields.clone()))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            declarations(
                &read_manifest_indexes(&store, &location, &manifest)
                    .await
                    .unwrap()
            ),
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
                        vec![FieldId::from(field_id)],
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
            columns: vec![FieldId::from(0)],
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

    /// The length-prefixed message `write_protobuf` writes for `manifest`.
    fn prost_manifest_message(manifest: &Manifest) -> Vec<u8> {
        let message = pb::Manifest::from(manifest).encode_to_vec();
        let mut buf = (message.len() as u32).to_le_bytes().to_vec();
        buf.extend_from_slice(&message);
        buf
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

    #[test]
    fn test_encode_manifest_message_matches_prost() {
        let mut manifest = manifest_with_fragments(20);
        let expected = prost_manifest_message(&manifest);

        // Cold: every fragment is encoded.
        assert!(manifest.encoded_fragments().is_none());
        assert_eq!(encode_message(&mut manifest), expected);
        let cached = manifest.encoded_fragments().unwrap();
        assert!(cached.iter().all(Option::is_some));

        // Warm: every fragment is copied from the cache.
        assert_eq!(encode_message(&mut manifest), expected);

        // Partly warm: fragments without cached bytes are encoded.
        let partial = manifest
            .encoded_fragments()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(i, bytes)| bytes.clone().filter(|_| i % 4 != 0))
            .collect();
        manifest.set_encoded_fragments(partial, expected.len());
        assert_eq!(encode_message(&mut manifest), expected);

        // No fragments.
        let mut empty = manifest_with_fragments(0);
        assert_eq!(encode_message(&mut empty), prost_manifest_message(&empty));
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
        let mut manifest = manifest_with_fragments(50);
        let expected = prost_manifest_message(&manifest);
        if keep_every > 0 {
            encode_message(&mut manifest);
            let partial = manifest
                .encoded_fragments()
                .unwrap()
                .iter()
                .enumerate()
                .map(|(i, bytes)| bytes.clone().filter(|_| i % keep_every == 0))
                .collect();
            manifest.set_encoded_fragments(partial, expected.len());
        }

        assert_eq!(encode_message_with(&mut manifest, parallel), expected);
        let cached = manifest.encoded_fragments().unwrap();
        assert_eq!(cached.len(), 50);
        assert!(cached.iter().all(Option::is_some));

        // Warm: every fragment is copied from the cache.
        assert_eq!(encode_message_with(&mut manifest, parallel), expected);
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
        assert_eq!(
            encode_message(&mut manifest),
            prost_manifest_message(&manifest)
        );

        Arc::make_mut(&mut manifest.fragments)[4].physical_rows = Some(2);
        assert!(manifest.encoded_fragments().is_none());
        assert_eq!(
            encode_message(&mut manifest),
            prost_manifest_message(&manifest)
        );
    }

    #[test]
    fn test_encode_manifest_message_does_not_cache_unknown_file_sizes() {
        let mut manifest = manifest_with_fragments(3);
        let mut fragments = manifest.fragments.as_ref().clone();
        fragments[1].add_file(
            "data/unsized.lance",
            vec![FieldId::from(1)],
            vec![1],
            ConcreteFileVersion::V2_0,
            None,
        );
        manifest.fragments = Arc::new(fragments);

        assert_eq!(
            encode_message(&mut manifest),
            prost_manifest_message(&manifest)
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
}
