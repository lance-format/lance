// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use futures::future::{BoxFuture, ready};
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_core::{Error, Result};
use lance_file::reader::{CachedFileMetadata, FOOTER_LEN, FileReader};
use lance_file::version::ConcreteFileVersion;
use lance_io::object_store::ObjectStore;
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::traits::Reader;
use object_store::path::Path;
use tokio::sync::oneshot;

use super::{CountBudget, Reservation, exhausted};

const BUFFER_DESCRIPTOR_BYTES: u64 = 16;
// Includes the encoded tail, optional chunk reassembly, parsed protobuf
// fields, and the reader's decoded page and column descriptors.
const METADATA_WORKSPACE_PER_BYTE: u64 = 128;

pub(super) struct CountFileMetadata {
    pub(super) data: Arc<CachedFileMetadata>,
    _memory: Reservation,
}

/// Current-format metadata is parsed by the normal file reader, but its
/// scheduler sees an in-memory tail. The only storage reads are the explicitly
/// admitted ranges below, each awaited before submitting the next.
pub(super) async fn read_current(
    store: Arc<ObjectStore>,
    path: &Path,
    budget: &Arc<CountBudget>,
) -> Result<CountFileMetadata> {
    let _footer_memory = budget.reserve(2 * FOOTER_LEN as u64, "count file footer")?;
    let file_size = store.stat(path).await?.size;
    let footer_start = file_size
        .checked_sub(FOOTER_LEN as u64)
        .ok_or_else(|| Error::corrupt_file(path.clone(), "file is smaller than its footer"))?;
    let footer = read_exact(&store, path, footer_start..file_size, budget).await?;
    let major = u16::from_le_bytes(footer[32..34].try_into().unwrap());
    let minor = u16::from_le_bytes(footer[34..36].try_into().unwrap());
    if ConcreteFileVersion::from_footer_numbers(major, minor)? == ConcreteFileVersion::V1 {
        return Err(Error::not_supported("expected a current-format data file"));
    }
    let column_metadata_start = read_u64(&footer, 0);
    let column_offsets_start = read_u64(&footer, 8);
    let global_offsets_start = read_u64(&footer, 16);
    let global_buffers = u32::from_le_bytes(footer[24..28].try_into().unwrap());
    let columns = u32::from_le_bytes(footer[28..32].try_into().unwrap());
    if &footer[36..40] != b"LANC"
        || global_buffers == 0
        || column_metadata_start > column_offsets_start
        || column_offsets_start.checked_add(u64::from(columns) * BUFFER_DESCRIPTOR_BYTES)
            != Some(global_offsets_start)
        || global_offsets_start.checked_add(u64::from(global_buffers) * BUFFER_DESCRIPTOR_BYTES)
            != Some(footer_start)
    {
        return Err(Error::corrupt_file(
            path.clone(),
            "invalid count file metadata footer",
        ));
    }

    let schema_buffer = read_exact(
        &store,
        path,
        global_offsets_start..global_offsets_start + BUFFER_DESCRIPTOR_BYTES,
        budget,
    )
    .await?;
    let schema_start = read_u64(&schema_buffer, 0);
    let schema_size = read_u64(&schema_buffer, 8);
    if schema_start
        .checked_add(schema_size)
        .is_none_or(|end| end > footer_start)
    {
        return Err(Error::corrupt_file(
            path.clone(),
            "invalid count file schema range",
        ));
    }
    let tail_start = schema_start.min(column_metadata_start);
    let tail_size = file_size - tail_start;
    let workspace = tail_size
        .checked_mul(METADATA_WORKSPACE_PER_BYTE)
        .ok_or_else(|| exhausted("count file metadata size overflow"))?;
    let memory = budget.reserve(workspace, "count file metadata")?;
    let tail = read_exact(&store, path, tail_start..file_size, budget).await?;

    let (finished, drained) = oneshot::channel();
    let reader = Arc::new(StagedTail {
        path: path.clone(),
        start: tail_start,
        file_size,
        tail,
        finished: Some(finished),
    });
    let scheduler = ScanScheduler::new(store, SchedulerConfig::new(tail_size))
        .open_reader(reader)
        .with_metadata_read_size(tail_size as usize)?;
    let metadata = FileReader::read_all_metadata(&scheduler).await;
    drop(scheduler);
    // The normal metadata reader can return after dropping pending siblings.
    // They can only slice the staged tail, and all keep the reader alive.
    let _ = drained.await;
    budget.check_caller()?;
    Ok(CountFileMetadata {
        data: Arc::new(metadata?),
        _memory: memory,
    })
}

fn read_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

pub(super) async fn read_exact(
    store: &ObjectStore,
    path: &Path,
    range: Range<u64>,
    budget: &CountBudget,
) -> Result<Bytes> {
    budget.check_caller()?;
    let expected = range.end - range.start;
    let bytes = store.read_range(path, range).await?;
    budget.check_caller()?;
    if bytes.len() as u64 != expected {
        return Err(Error::corrupt_file(path.clone(), "short count file read"));
    }
    Ok(bytes)
}

#[derive(Debug)]
pub(super) struct StagedTail {
    path: Path,
    start: u64,
    file_size: u64,
    tail: Bytes,
    finished: Option<oneshot::Sender<()>>,
}

impl StagedTail {
    pub(super) fn whole(path: Path, bytes: Bytes) -> Self {
        Self {
            path,
            start: 0,
            file_size: bytes.len() as u64,
            tail: bytes,
            finished: None,
        }
    }

    fn get(&self, range: Range<u64>) -> object_store::Result<Bytes> {
        if range.end < range.start || range.start < self.start || range.end > self.file_size {
            return Err(object_store::Error::Generic {
                store: "count metadata",
                source: "read is outside the admitted metadata tail".into(),
            });
        }
        Ok(self
            .tail
            .slice((range.start - self.start) as usize..(range.end - self.start) as usize))
    }
}

impl Drop for StagedTail {
    fn drop(&mut self) {
        if let Some(finished) = self.finished.take() {
            self.tail = Bytes::new();
            let _ = finished.send(());
        }
    }
}

impl DeepSizeOf for StagedTail {
    fn deep_size_of_children(&self, _: &mut Context) -> usize {
        self.tail.len()
    }
}

impl Reader for StagedTail {
    fn path(&self) -> &Path {
        &self.path
    }

    fn block_size(&self) -> usize {
        self.tail.len()
    }

    fn io_parallelism(&self) -> usize {
        1
    }

    fn size(&self) -> BoxFuture<'_, object_store::Result<usize>> {
        Box::pin(ready(Ok(self.file_size as usize)))
    }

    fn size_u64(&self) -> BoxFuture<'_, object_store::Result<u64>> {
        Box::pin(ready(Ok(self.file_size)))
    }

    fn get_range(&self, range: Range<usize>) -> BoxFuture<'static, object_store::Result<Bytes>> {
        self.get_range_u64(range.start as u64..range.end as u64)
    }

    fn get_range_u64(&self, range: Range<u64>) -> BoxFuture<'static, object_store::Result<Bytes>> {
        Box::pin(ready(self.get(range)))
    }

    fn try_get_range_sync(&self, range: Range<u64>) -> Option<object_store::Result<Bytes>> {
        Some(self.get(range))
    }

    fn get_all(&self) -> BoxFuture<'_, object_store::Result<Bytes>> {
        Box::pin(ready(self.get(0..self.file_size)))
    }
}

#[cfg(test)]
mod tests {
    use lance_io::object_store::WrappingObjectStore;
    use lance_io::testing::MockObjectStore;
    use object_store::{ObjectStore as Store, ObjectStoreExt, memory::InMemory};
    use tokio::sync::{Notify, watch};

    use super::*;
    use crate::session::Session;

    #[derive(Debug)]
    struct TestStore(Arc<MockObjectStore>);

    impl WrappingObjectStore for TestStore {
        fn wrap(&self, _: &str, _: Arc<dyn Store>) -> Arc<dyn Store> {
            self.0.clone()
        }
    }

    #[tokio::test]
    async fn cancelled_count_drains_stat_without_starting_the_footer_read() {
        use datafusion::prelude::{SessionConfig, SessionContext};

        let path = Path::from("count.lance");
        let original = Arc::new(InMemory::new());
        original
            .put(&path, Bytes::from_static(&[0; FOOTER_LEN]).into())
            .await
            .unwrap();
        let entered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let mut mock = MockObjectStore::new();
        mock.expect_get_opts()
            .withf(|_, opts| opts.head)
            .once()
            .returning({
                let entered = entered.clone();
                let release = release.clone();
                move |path, opts| {
                    let path = path.clone();
                    let original = original.clone();
                    let entered = entered.clone();
                    let release = release.clone();
                    Box::pin(async move {
                        entered.notify_one();
                        release.notified().await;
                        original.get_opts(&path, opts).await
                    })
                }
            });
        let mut store = ObjectStore::memory();
        store.apply_wrapper(&TestStore(Arc::new(mock)));

        let (caller, cancellation) = watch::channel(());
        let cfg = SessionConfig::new().with_extension(Arc::new(cancellation));
        let session = Session::default()
            .with_read_memory_limit(1024)
            .with_datafusion_session(SessionContext::new_with_config(cfg));
        let budget = CountBudget::from_session(&session).unwrap();
        let read = tokio::spawn({
            let budget = budget.clone();
            async move { read_current(Arc::new(store), &path, &budget).await }
        });
        entered.notified().await;
        drop(caller);
        assert_eq!(budget.available(), 1024 - 2 * FOOTER_LEN as u64);
        release.notify_one();
        let result = read.await.unwrap();
        assert!(matches!(result, Err(error) if error.to_string().contains("stream closed")));
        assert_eq!(budget.available(), 1024);
    }
}
