// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::ops::Range;
use std::sync::Arc;

use bytes::{Bytes, BytesMut};
use futures::TryStreamExt;
use lance_core::cache::LanceCache;
use lance_core::{Error, Result};
use lance_io::storage::Storage;
use lance_io::storage::{Error as StorageError, ReadOptions, Result as StorageResult};
use lance_io::traits::Reader;
use lance_io::utils::{
    read_message, read_message_from_buf, read_metadata_offset, read_struct_from_buf,
};
use lance_table::feature_flags::CoveringContract;
use lance_table::format::{IndexMetadata, MAGIC, Manifest, pb};
use lance_table::io::commit::{ManifestLocation, ManifestSuffixRead, read_manifest_suffix};
use lance_table::transaction::Transaction;
use prost::Message;

use crate::{TableState, VersionTransaction, caches::TransactionKey};

/// Sections belonging to the physical manifest selected by a named-branch tag.
#[derive(Clone)]
pub struct TaggedManifest {
    indices: Option<Frame>,
    transaction: Option<TransactionSource>,
    // A conditional token is local to its backend. Retain an independent
    // check when the transaction is already in the manifest tail.
    pub(super) inline_digest: Option<blake3::Hash>,
}

#[derive(Clone)]
enum TransactionSource {
    Inline(Frame),
    Sidecar(String),
}

#[derive(Clone)]
enum Frame {
    Conditional {
        offset: usize,
        etag: Arc<str>,
    },
    Observed {
        range: Range<usize>,
        digest: blake3::Hash,
    },
}

fn changed(location: &ManifestLocation) -> Error {
    Error::RefConflict {
        message: format!(
            "manifest {} changed while reading the tagged snapshot",
            location.path
        ),
    }
}

async fn collect_stream_bytes(
    mut stream: impl futures::Stream<Item = StorageResult<Bytes>> + Unpin,
    size_hint: Option<u64>,
) -> StorageResult<Bytes> {
    let Some(first) = stream.try_next().await? else {
        return Ok(Bytes::new());
    };
    let Some(second) = stream.try_next().await? else {
        return Ok(first);
    };
    let mut buf = BytesMut::with_capacity(
        size_hint
            .and_then(|s| usize::try_from(s).ok())
            .unwrap_or(first.len() + second.len()),
    );
    buf.extend_from_slice(&first);
    buf.extend_from_slice(&second);
    while let Some(chunk) = stream.try_next().await? {
        buf.extend_from_slice(&chunk);
    }
    Ok(buf.freeze())
}

pub(super) async fn read_record_tail(
    store: &Storage,
    location: &ManifestLocation,
    offset: Option<u64>,
) -> Result<(Range<u64>, Bytes, Option<String>)> {
    let read_error = |err| match err {
        StorageError::NotFound { path, source } => Error::dataset_not_found(path, source),
        other => Error::from(other),
    };
    // A listing normally gives us the size. An offset works even on stores
    // that reject suffix reads (Azure), without another metadata request.
    let tail_start = |size: u64| size.saturating_sub(store.block_size().max(20) as u64);
    let start = match (offset, location.size) {
        (Some(start), _) => start,
        (None, Some(size)) => tail_start(size),
        (None, None) => match read_manifest_suffix(store, &location.path).await? {
            ManifestSuffixRead::Ok { meta, bytes } => {
                return Ok((meta.size - bytes.len() as u64..meta.size, bytes, meta.e_tag));
            }
            ManifestSuffixRead::NotFound { path, source } => {
                return Err(Error::dataset_not_found(path, source));
            }
            ManifestSuffixRead::Fallback => {
                tail_start(store.stat(&location.path).await.map_err(read_error)?.size)
            }
        },
    };
    let options = ReadOptions {
        span: lance_io::storage::ReadSpan::Range(start..u64::MAX),
        ..Default::default()
    };
    let (meta, observed, body) = store
        .read_object_stream(&location.path, options)
        .await
        .map_err(read_error)?;
    let tail = collect_stream_bytes(body, Some(observed.end - observed.start)).await?;
    Ok((observed, tail, meta.e_tag))
}

/// Read an inline transaction and its manifest from the same object response.
/// Check the selected identity before following any sidecar reference.
pub async fn read_record_at(
    state: &TableState,
    location: &ManifestLocation,
    validate: impl Fn(&Manifest, u64) -> Result<()>,
) -> Result<VersionTransaction> {
    read_record_with_selection(state, location, None, validate).await
}

pub(super) async fn read_record_with_selection(
    state: &TableState,
    location: &ManifestLocation,
    selected: Option<&TaggedManifest>,
    validate: impl Fn(&Manifest, u64) -> Result<()>,
) -> Result<VersionTransaction> {
    let store = &state.storage;
    let mut start = None;
    // A small tail can require widening first to the manifest, then to its
    // inline transaction. Reparse the footer on each read: offsets alone do
    // not identify an object after its version has been republished.
    for _ in 0..3 {
        let (observed, tail, etag) = read_record_tail(store, location, start).await?;
        if tail.len() < 16 || !tail.ends_with(MAGIC) {
            return Err(Error::corrupt_file(
                location.path.clone(),
                "invalid manifest footer",
            ));
        }
        let header = read_metadata_offset(&tail)? as u64;
        if header.checked_add(20).is_none_or(|end| end > observed.end) {
            return Err(Error::corrupt_file(
                location.path.clone(),
                format!("invalid manifest offset {header} in {} bytes", observed.end),
            ));
        }
        if header < observed.start {
            start = Some(header);
            continue;
        }
        let pos = (header - observed.start) as usize;
        let manifest: Manifest = read_struct_from_buf(&tail.slice(pos..tail.len() - 16))?;
        validate(&manifest, observed.end)?;
        let transaction = if let Some(offset) = manifest.transaction_section {
            let offset = offset as u64;
            if offset.checked_add(4).is_none_or(|end| end > header) {
                return Err(Error::corrupt_file(
                    location.path.clone(),
                    format!("invalid transaction offset {offset} before manifest at {header}"),
                ));
            }
            if offset < observed.start {
                start = Some(offset);
                continue;
            }
            let frame = tail.slice((offset - observed.start) as usize..pos);
            // The manifest records an inline offset, not the transaction bytes.
            // Retain the tag's frame check even when a new backend serves it.
            if let Some(selected) = selected
                && let Some(TransactionSource::Inline(expected)) = &selected.transaction
            {
                let digest = match expected {
                    Frame::Conditional { etag: original, .. } => {
                        if !etag.as_deref().is_some_and(|actual| {
                            super::etags_match(store.scheme(), original, actual)
                        }) {
                            return Err(changed(location));
                        }
                        selected.inline_digest.ok_or_else(|| changed(location))?
                    }
                    Frame::Observed { digest, .. } => *digest,
                };
                if inline_digest(&frame) != Some(digest) {
                    return Err(changed(location));
                }
            }
            Some(Transaction::try_from(read_message_from_buf::<
                pb::Transaction,
            >(&frame)?)?)
        } else if let Some(file) = &manifest.transaction_file {
            Some(state.read_transaction_file(file).await?)
        } else {
            None
        };
        return Ok(VersionTransaction {
            version: manifest.version,
            timestamp: manifest.timestamp(),
            transaction,
        });
    }
    Err(changed(location))
}

pub(super) async fn read_range(
    store: &Storage,
    location: &ManifestLocation,
    range: Range<u64>,
    etag: Option<&str>,
) -> StorageResult<Bytes> {
    let (meta, observed, body) = store
        .read_object_stream(
            &location.path,
            ReadOptions {
                span: lance_io::storage::ReadSpan::Range(range.clone()),
                guard: etag.map(|v| lance_io::storage::ReadGuard::IfMatch(v.to_owned())),
                ..Default::default()
            },
        )
        .await?;
    if observed != range
        || etag.is_some_and(|expected| {
            meta.e_tag
                .as_deref()
                .is_none_or(|actual| !super::etags_match(store.scheme(), expected, actual))
        })
    {
        return Err(StorageError::Precondition {
            path: location.path.to_string(),
            source: changed(location).into(),
        });
    }
    collect_stream_bytes(body, Some(range.end - range.start)).await
}

impl Frame {
    async fn read<M: Message + Default>(&self, state: &TableState) -> Result<M> {
        let location = &state.manifest_location;
        let store = &state.storage;
        let read_error = |error| match error {
            StorageError::Precondition { .. } => changed(location),
            other => Error::from(other),
        };
        match self {
            Self::Conditional { offset, etag } => {
                let size = match location.size {
                    Some(size) => size,
                    None => store.stat(&location.path).await?.size,
                };
                let size = usize::try_from(size).map_err(|_| changed(location))?;
                if offset.checked_add(4).is_none_or(|end| end > size) {
                    return Err(changed(location));
                }
                let reader =
                    super::tagged_reader::TaggedReader::conditional(store, location, size, etag);
                read_message(&reader, *offset)
                    .await
                    .map_err(|error| match &error {
                        Error::IO { source, .. }
                            if matches!(
                                source.downcast_ref::<StorageError>(),
                                Some(StorageError::Precondition { .. })
                            ) =>
                        {
                            changed(location)
                        }
                        _ => error,
                    })
            }
            Self::Observed { range, digest } => {
                let frame = read_range(store, location, range.start as u64..range.end as u64, None)
                    .await
                    .map_err(read_error)?;
                if blake3::hash(&frame) != *digest {
                    return Err(changed(location));
                }
                read_message_from_buf::<M>(&frame)
            }
        }
    }

    fn cache(&self, parent: LanceCache, location: &ManifestLocation) -> LanceCache {
        match self {
            Self::Conditional { etag, .. } => parent
                .with_key_prefix(location.path.as_ref())
                .with_key_prefix(etag),
            Self::Observed { digest, .. } => parent.with_key_prefix(&digest.to_hex()),
        }
    }
}

// A section is a length-prefixed protobuf. Hash just that frame even if its
// prefix straddles response chunks or other sections occupy the same suffix.
struct FrameDigest {
    start: usize,
    prefix: [u8; 4],
    hash: blake3::Hasher,
}

impl FrameDigest {
    fn new(start: usize) -> Self {
        Self {
            start,
            prefix: [0; 4],
            hash: blake3::Hasher::new(),
        }
    }

    fn update(&mut self, offset: usize, chunk: &[u8]) {
        let Some(mut chunk) = chunk.get(self.start.saturating_sub(offset)..) else {
            return;
        };
        let seen = self.hash.count() as usize;
        if seen < 4 {
            let count = (4 - seen).min(chunk.len());
            self.prefix[seen..seen + count].copy_from_slice(&chunk[..count]);
            self.hash.update(&chunk[..count]);
            chunk = &chunk[count..];
        }
        if self.hash.count() >= 4 {
            let remaining = u64::from(u32::from_le_bytes(self.prefix)) + 4 - self.hash.count();
            self.hash
                .update(&chunk[..remaining.min(chunk.len() as u64) as usize]);
        }
    }

    fn finish(self, location: &ManifestLocation) -> Result<Frame> {
        let length = u64::from(u32::from_le_bytes(self.prefix)) + 4;
        if self.hash.count() != length {
            return Err(Error::corrupt_file(
                location.path.clone(),
                format!("truncated manifest section at {}", self.start),
            ));
        }
        let end = usize::try_from(length)
            .ok()
            .and_then(|length| self.start.checked_add(length))
            .ok_or_else(|| changed(location))?;
        Ok(Frame::Observed {
            range: self.start..end,
            digest: self.hash.finalize(),
        })
    }
}

fn inline_digest(frame: &[u8]) -> Option<blake3::Hash> {
    let length = u32::from_le_bytes(frame.get(..4)?.try_into().ok()?) as usize;
    Some(blake3::hash(frame.get(..length.checked_add(4)?)?))
}

impl TaggedManifest {
    fn new(manifest: &Manifest, indices: Option<Frame>, inline: Option<Frame>) -> Self {
        Self {
            indices,
            inline_digest: None,
            transaction: inline.map(TransactionSource::Inline).or_else(|| {
                manifest
                    .transaction_file
                    .clone()
                    .map(TransactionSource::Sidecar)
            }),
        }
    }

    pub(super) fn with_etag(manifest: &Manifest, etag: &str) -> Self {
        let etag = Arc::<str>::from(etag);
        let frame = |offset| Frame::Conditional {
            offset,
            etag: etag.clone(),
        };
        Self::new(
            manifest,
            manifest.index_section.map(frame),
            manifest.transaction_section.map(frame),
        )
    }

    pub(super) async fn capture(
        store: &Storage,
        location: &ManifestLocation,
        manifest: &mut Manifest,
        size: usize,
        manifest_offset: usize,
        tail: &mut Bytes,
        snapshot: Option<&dyn Reader>,
    ) -> Result<Self> {
        if let Some(etag) = &location.e_tag {
            let mut tagged = Self::with_etag(manifest, etag);
            let tail_start = size - tail.len();
            tagged.inline_digest = manifest
                .transaction_section
                .and_then(|offset| offset.checked_sub(tail_start))
                .and_then(|start| tail.get(start..))
                .and_then(inline_digest);
            return Ok(tagged);
        }
        let mut sections = [manifest.index_section, manifest.transaction_section]
            .map(|offset| offset.map(FrameDigest::new));
        let first = sections.iter().flatten().map(|frame| frame.start).min();
        if let Some(first) = first {
            let tail_start = size - tail.len();
            if manifest_offset < first || manifest_offset > size {
                return Err(Error::corrupt_file(
                    location.path.clone(),
                    format!(
                        "invalid section and manifest offsets {first}, {manifest_offset} in {size} bytes"
                    ),
                ));
            }
            let mut observe = |position, bytes: &[u8]| {
                for frame in sections.iter_mut().flatten() {
                    frame.update(position, bytes);
                }
            };
            if first >= tail_start {
                observe(
                    first,
                    &tail[first - tail_start..manifest_offset - tail_start],
                );
            } else {
                // Read the selected sections and their manifest in one response.
                // The initial footer provides offsets, not an object identity.
                let mut body = if let Some(reader) = snapshot {
                    reader
                        .get_range_stream_u64(first as u64..size as u64)
                        .await?
                } else {
                    let (_, observed, body) = store
                        .read_object_stream(
                            &location.path,
                            ReadOptions {
                                span: lance_io::storage::ReadSpan::Range(first as u64..u64::MAX),
                                ..Default::default()
                            },
                        )
                        .await?;
                    if observed != (first as u64..size as u64) {
                        return Err(changed(location));
                    }
                    body
                };
                let mut position = first;
                let mut suffix = BytesMut::new();
                let keep_from = tail_start.min(manifest_offset);
                while let Some(chunk) = body.try_next().await? {
                    if chunk.len() > size - position {
                        return Err(changed(location));
                    }
                    let boundary = manifest_offset.saturating_sub(position).min(chunk.len());
                    observe(position, &chunk[..boundary]);
                    let keep = keep_from.saturating_sub(position).min(chunk.len());
                    suffix.extend_from_slice(&chunk[keep..]);
                    position += chunk.len();
                }
                let suffix = suffix.freeze();
                if position != size
                    || !suffix.ends_with(MAGIC)
                    || read_metadata_offset(&suffix)? != manifest_offset
                {
                    return Err(changed(location));
                }
                let mut observed: Manifest =
                    read_struct_from_buf(&suffix.slice(manifest_offset - keep_from..))?;
                if observed.index_section != manifest.index_section
                    || observed.transaction_section != manifest.transaction_section
                    || observed.transaction_file != manifest.transaction_file
                    || observed.branch != manifest.branch
                    || observed.version != manifest.version
                {
                    return Err(changed(location));
                }
                observed.detach_sparse_inline_row_ids(suffix.len());
                *manifest = observed;
                *tail = suffix;
            }
        }
        let [indices, transaction] = sections;
        Ok(Self::new(
            manifest,
            indices.map(|digest| digest.finish(location)).transpose()?,
            transaction
                .map(|digest| digest.finish(location))
                .transpose()?,
        ))
    }

    pub fn index_cache(
        parent: &LanceCache,
        store: &Storage,
        location: &ManifestLocation,
        etag: &str,
    ) -> LanceCache {
        parent
            .with_key_prefix("tagged-index-section")
            .with_key_prefix(&store.store_prefix)
            .with_key_prefix(location.path.as_ref())
            .with_key_prefix(etag)
    }

    pub fn transaction_cache(
        &self,
        parent: &LanceCache,
        store: &Storage,
        location: &ManifestLocation,
    ) -> LanceCache {
        let cache = parent
            .with_key_prefix("tagged-transaction")
            .with_key_prefix(&store.store_prefix);
        match &self.transaction {
            Some(TransactionSource::Inline(frame)) => frame.cache(cache, location),
            Some(TransactionSource::Sidecar(path)) => {
                cache.with_key_prefix("sidecar").with_key_prefix(path)
            }
            None => cache,
        }
    }

    pub async fn read_indices(
        &self,
        state: &TableState,
        manifest: &Manifest,
    ) -> Result<Vec<IndexMetadata>> {
        let Some(frame) = &self.indices else {
            return Ok(Vec::new());
        };
        let section = frame.read::<pb::IndexSection>(state).await?;
        let contract = CoveringContract::of(manifest);
        section
            .indices
            .into_iter()
            .map(|index| IndexMetadata::from_manifest_proto(index, contract))
            .collect()
    }

    pub(super) async fn read_transaction(
        &self,
        state: &TableState,
        version: u64,
    ) -> Result<Option<Transaction>> {
        let cache = self.transaction_cache(
            &state.metadata_cache,
            &state.storage,
            &state.manifest_location,
        );
        let key = TransactionKey { version };
        if let Some(transaction) = cache.get_with_key(&key).await {
            return Ok(Some((*transaction).clone()));
        }
        let transaction = match &self.transaction {
            Some(TransactionSource::Inline(frame)) => {
                Transaction::try_from(frame.read::<pb::Transaction>(state).await?)?
            }
            Some(TransactionSource::Sidecar(file)) => state.read_transaction_file(file).await?,
            None => return Ok(None),
        };
        cache
            .insert_with_key(&key, Arc::new(transaction.clone()))
            .await;
        Ok(Some(transaction))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn section_digest_reads_only_the_length_prefixed_frame_across_chunks() {
        let location = ManifestLocation::from_external_path(1, "_versions/1.manifest").unwrap();
        let bytes = [9, 9, 2, 0, 0, 0, 7, 8, 9];
        for width in 1..=bytes.len() {
            let mut frame = FrameDigest::new(2);
            for (i, part) in bytes.chunks(width).enumerate() {
                frame.update(i * width, part);
            }
            let Frame::Observed { range, digest } = frame.finish(&location).unwrap() else {
                unreachable!()
            };
            assert_eq!(range, 2..8);
            assert_eq!(digest, blake3::hash(&bytes[2..8]));
        }
        for end in 2..8 {
            let mut frame = FrameDigest::new(2);
            frame.update(0, &bytes[..end]);
            assert!(frame.finish(&location).is_err());
        }
    }
}
