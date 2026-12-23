// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{ops::Range, sync::Arc};

use bytes::{Bytes, BytesMut};
use futures::{TryStreamExt, future::BoxFuture};
use lance_core::{
    Error, Result,
    deepsize::{Context, DeepSizeOf},
};
use lance_io::storage::Path;
use lance_io::{object_store::ObjectStore, spill::SpillStore, traits::Reader};
use lance_table::io::commit::ManifestLocation;
use tokio::io::AsyncWriteExt;

use super::tagged_manifest::read_range;

#[derive(Debug, Clone)]
enum Source {
    Tail(Bytes),
    Conditional(Arc<ObjectStore>, String),
    ConditionalWithTail {
        store: Arc<ObjectStore>,
        etag: String,
        tail_start: usize,
        tail: Bytes,
    },
}

#[derive(Debug, Clone)]
pub(super) struct TaggedReader {
    location: ManifestLocation,
    size: usize,
    block_size: usize,
    source: Source,
}

impl TaggedReader {
    pub(super) fn conditional(
        store: &ObjectStore,
        location: &ManifestLocation,
        size: usize,
        etag: &str,
    ) -> Self {
        Self {
            location: location.clone(),
            size,
            block_size: store.block_size().max(4),
            source: Source::Conditional(Arc::new(store.clone()), etag.to_owned()),
        }
    }

    pub(super) fn conditional_with_tail(
        store: &ObjectStore,
        location: &ManifestLocation,
        size: usize,
        etag: &str,
        tail: Bytes,
    ) -> Self {
        let tail_start = size.saturating_sub(tail.len());
        Self {
            location: location.clone(),
            size,
            block_size: store.block_size().max(4),
            source: Source::ConditionalWithTail {
                store: Arc::new(store.clone()),
                etag: etag.to_owned(),
                tail_start,
                tail,
            },
        }
    }

    pub(super) fn from_tail(location: &ManifestLocation, bytes: Bytes) -> Self {
        Self {
            location: location.clone(),
            size: bytes.len(),
            block_size: bytes.len(),
            source: Source::Tail(bytes),
        }
    }
}

impl DeepSizeOf for TaggedReader {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        self.location.path.as_ref().deep_size_of_children(context)
            + match &self.source {
                Source::Tail(bytes) => bytes.deep_size_of_children(context),
                Source::Conditional(_, etag) => etag.capacity(),
                Source::ConditionalWithTail { etag, tail, .. } => {
                    etag.capacity() + tail.deep_size_of_children(context)
                }
            }
    }
}

impl Reader for TaggedReader {
    fn path(&self) -> &Path {
        &self.location.path
    }
    fn block_size(&self) -> usize {
        self.block_size
    }
    fn io_parallelism(&self) -> usize {
        match &self.source {
            Source::Conditional(store, _) | Source::ConditionalWithTail { store, .. } => {
                store.io_parallelism()
            }
            Source::Tail(_) => 1,
        }
    }
    fn size(&self) -> BoxFuture<'_, lance_io::storage::Result<usize>> {
        Box::pin(async { Ok(self.size) })
    }
    fn get_range(
        &self,
        range: Range<usize>,
    ) -> BoxFuture<'static, lance_io::storage::Result<Bytes>> {
        let reader = self.clone();
        Box::pin(async move {
            if range.start > range.end || range.end > reader.size {
                return Err(Error::io(format!(
                    "manifest range {range:?} exceeds {} bytes",
                    reader.size
                ))
                .into());
            }
            match reader.source {
                Source::Tail(bytes) => Ok(bytes.slice(range)),
                Source::Conditional(store, etag) => {
                    read_range(
                        &store,
                        &reader.location,
                        range.start as u64..range.end as u64,
                        Some(&etag),
                    )
                    .await
                }
                Source::ConditionalWithTail {
                    store,
                    etag,
                    tail_start,
                    tail,
                } => {
                    if range.start >= tail_start {
                        Ok(tail.slice(range.start - tail_start..range.end - tail_start))
                    } else if range.end <= tail_start {
                        read_range(
                            &store,
                            &reader.location,
                            range.start as u64..range.end as u64,
                            Some(&etag),
                        )
                        .await
                    } else {
                        let prefix = read_range(
                            &store,
                            &reader.location,
                            range.start as u64..tail_start as u64,
                            Some(&etag),
                        )
                        .await?;
                        let tail_slice = &tail[..range.end - tail_start];
                        let mut combined = BytesMut::with_capacity(prefix.len() + tail_slice.len());
                        combined.extend_from_slice(&prefix);
                        combined.extend_from_slice(tail_slice);
                        Ok(combined.freeze())
                    }
                }
            }
        })
    }
    fn get_all(&self) -> BoxFuture<'_, lance_io::storage::Result<Bytes>> {
        self.get_range_u64(0..self.size as u64)
    }
}

/// V1 can put dictionary values before the inline transaction. Without a
/// validator a single response must cover the values and their descriptors.
pub(super) async fn dictionary_snapshot_with_meta(
    store: &ObjectStore,
    location: &ManifestLocation,
    spills: &dyn SpillStore,
) -> Result<(lance_io::storage::ObjectMeta, Box<dyn Reader>)> {
    let (meta, _, body) = store
        .read_object_stream(&location.path, Default::default())
        .await?;
    Ok((meta, spill_snapshot(body, spills).await?))
}

pub(super) async fn spill_snapshot(
    mut body: impl futures::Stream<Item = lance_io::storage::Result<Bytes>> + Send + Unpin,
    spills: &dyn SpillStore,
) -> Result<Box<dyn Reader>> {
    let (mut writer, spill) = spills.new_spill().await?;
    while let Some(chunk) = body.try_next().await? {
        writer.write_all(&chunk).await?;
    }
    writer.shutdown().await?;
    spill.reader().await
}

pub(super) async fn dictionary_snapshot(
    store: &ObjectStore,
    location: &ManifestLocation,
    spills: &dyn SpillStore,
) -> Result<Box<dyn Reader>> {
    let (_, reader) = dictionary_snapshot_with_meta(store, location, spills).await?;
    Ok(reader)
}
