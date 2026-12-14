// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Reservations accompany the actual local read, including detached blocking I/O.

use std::{fs::File, ops::Range, sync::Arc};

use bytes::Bytes;
use futures::{StreamExt, future::BoxFuture};
use lance_core::{
    Error,
    utils::{memory::MemoryReserver, tokio::io_task_with_resources},
};
use object_store::path::Path;

#[cfg(windows)]
use super::read_exact_at;
#[cfg(unix)]
use std::os::unix::fs::FileExt;

use super::{LocalObjectReader, open_reader_file};
use crate::{
    object_store::rooted_local::RootedLocal,
    traits::{ByteStream, buffer_length},
    utils::tracking_store::IOTracker,
};

// Close the final file handle before returning its file-state allowance.
pub(super) struct LocalFile {
    pub(super) file: Arc<File>,
    pub(super) _control: Option<Box<dyn Send + Sync>>,
}

impl std::fmt::Debug for LocalFile {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("LocalFile").finish_non_exhaustive()
    }
}

pub struct OwnedIoBuffer {
    pub(crate) bytes: Vec<u8>,
    pub(crate) _reservation: Option<Box<dyn Send + Sync>>,
}

impl AsRef<[u8]> for OwnedIoBuffer {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

impl LocalObjectReader {
    pub(crate) async fn open_with_resources(
        path: &Path,
        block_size: usize,
        known_size: Option<usize>,
        io_tracker: Arc<IOTracker>,
        io_parallelism: usize,
        pool: Arc<dyn MemoryReserver>,
        root: Option<Arc<RootedLocal>>,
    ) -> lance_core::Result<Box<dyn crate::traits::Reader>> {
        let bytes = path
            .as_ref()
            .len()
            .checked_mul(4)
            .and_then(|bytes| bytes.checked_add(8192))
            .ok_or_else(|| Error::invalid_input("local reader state size overflow"))?;
        let control = pool.reserve("local reader file and path state", bytes)?;
        let path = path.clone();
        let reader_pool = pool.clone();
        io_task_with_resources(pool, "local file open", move || {
            let file = open_reader_file(&path, root.as_deref(), false).map_err(|error| {
                if error.kind() == std::io::ErrorKind::NotFound {
                    Error::not_found(path.to_string())
                } else {
                    error.into()
                }
            })?;
            Ok(Box::new(Self {
                memory_pool: Some(reader_pool),
                file: Arc::new(LocalFile {
                    file: Arc::new(file),
                    _control: Some(control),
                }),
                block_size,
                io_parallelism,
                #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
                nowait_unsupported: Arc::default(),
                size: tokio::sync::OnceCell::new_with(known_size.map(|size| size as u64)),
                path,
                io_tracker,
            }) as Box<dyn crate::traits::Reader>)
        })?
        .await?
    }

    pub(super) fn read_with_resources(
        file: Arc<LocalFile>,
        path: Path,
        tracker: Arc<IOTracker>,
        pool: Arc<dyn MemoryReserver>,
        range: Range<u64>,
    ) -> BoxFuture<'static, object_store::Result<Bytes>> {
        let admitted = buffer_length(&range).and_then(|length| {
            let bytes = length.checked_add(1024).ok_or_else(|| {
                Error::invalid_input(format!("local read reservation size overflow: {range:?}"))
            })?;
            let owner = pool.reserve("local read buffer and task", bytes)?;
            Ok((length, owner))
        });
        Box::pin(async move {
            let (length, owner) = admitted?;
            let offset = range.start;
            let metrics = tracker.begin_io("get");
            let result = io_task_with_resources(
                pool,
                "local range read",
                move || -> std::io::Result<Bytes> {
                    // The reservation moves into the actual blocking closure. Dropping
                    // its JoinHandle cannot return the allowance while it still runs.
                    let mut data = OwnedIoBuffer {
                        bytes: vec![0; length],
                        _reservation: Some(owner),
                    };
                    read_exact(file.file.clone(), &mut data.bytes, offset)?;
                    Ok(Bytes::from_owner(data))
                },
            )?
            .await?
            .map_err(|source| object_store::Error::Generic {
                store: "LocalFileSystem",
                source: Box::new(source),
            });
            metrics.record(&result, length as u64);
            if result.is_ok() {
                tracker.record_read("get_range", path, length as u64, Some(range));
            }
            result
        })
    }

    pub(super) fn stream_with_resources(
        &self,
        range: Range<u64>,
        pool: Arc<dyn MemoryReserver>,
    ) -> ByteStream {
        let file = self.file.clone();
        let path = self.path.clone();
        let tracker = self.io_tracker.clone();
        let end = range.end;
        let chunk_bytes = self.block_size.max(8 * 1024).min(isize::MAX as usize) as u64;
        futures::stream::try_unfold(range.start, move |start| {
            let file = file.clone();
            let path = path.clone();
            let tracker = tracker.clone();
            let pool = pool.clone();
            async move {
                if start == end {
                    return Ok(None);
                }
                let next = start + (end - start).min(chunk_bytes);
                let bytes =
                    Self::read_with_resources(file, path, tracker, pool, start..next).await?;
                Ok(Some((bytes, next)))
            }
        })
        .boxed()
    }
}

pub fn read_exact(file: Arc<File>, bytes: &mut [u8], offset: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        file.read_exact_at(bytes, offset)
    }
    #[cfg(windows)]
    {
        read_exact_at(file, bytes, offset)
    }
}
