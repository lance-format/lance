// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::ops::Range;
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use futures::future::{BoxFuture, ready};
use lance_core::deepsize::{Context, DeepSizeOf};
use lance_core::{Error, Result};
use lance_file::reader::{CachedFileMetadata, FOOTER_LEN, FileReader};
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::storage::Path;
use lance_io::storage::Storage;
use lance_io::traits::Reader;
use tokio::sync::oneshot;

use super::{CountBudget, Reservation, exhausted};

// Includes the encoded tail, optional chunk reassembly, parsed protobuf
// fields, and the reader's decoded page and column descriptors.
const METADATA_WORKSPACE_PER_BYTE: u64 = 128;

#[derive(Debug)]
pub(super) struct CountFileMetadata {
    pub(super) data: Arc<CachedFileMetadata>,
    _memory: Vec<Reservation>,
}

pub(super) async fn read_current(
    store: Arc<Storage>,
    path: &Path,
    budget: &Arc<CountBudget>,
) -> Result<CountFileMetadata> {
    let footer = FOOTER_LEN as u64;
    let file_size = {
        let _stat = budget.reserve(2 * footer, "count file stat")?;
        store.stat(path).await?.size
    };
    budget.check_caller()?;

    // The native reader builds the chunk roster before calling the admitted
    // reader. The tail can be at most the physical file size.
    let chunk_roster = file_size.div_ceil(1024 * 1024).saturating_mul(128);
    let _chunks = budget.reserve(chunk_roster, "count metadata chunk roster")?;
    let initial_read = (budget.available() / METADATA_WORKSPACE_PER_BYTE).clamp(footer, 4096);
    let (finished, drained) = oneshot::channel();
    let memory = Arc::new(Mutex::new(Vec::new()));
    let reader = Arc::new(CountMetadataReader {
        store: store.clone(),
        path: path.clone(),
        file_size,
        reads: Arc::new(MetadataReads {
            budget: budget.clone(),
            memory: memory.clone(),
            _finished: finished,
        }),
    });
    let scheduler = ScanScheduler::new(store, SchedulerConfig::new(budget.limit))
        .open_reader(reader)
        .with_block_size(1)
        .with_metadata_read_size(initial_read as usize)?;
    let metadata = FileReader::read_all_metadata(&scheduler).await;
    drop(scheduler);
    // Queued scheduler work holds the Reader. A submitted range also keeps the
    // shared ledger alive until the storage read exits, including after errors.
    let _ = drained.await;
    budget.check_caller()?;
    Ok(CountFileMetadata {
        data: Arc::new(metadata?),
        _memory: std::mem::take(&mut *memory.lock().unwrap()),
    })
}

#[derive(Debug)]
struct MetadataReads {
    budget: Arc<CountBudget>,
    memory: Arc<Mutex<Vec<Reservation>>>,
    _finished: oneshot::Sender<()>,
}

#[derive(Debug)]
struct CountMetadataReader {
    store: Arc<Storage>,
    path: Path,
    file_size: u64,
    reads: Arc<MetadataReads>,
}

impl DeepSizeOf for CountMetadataReader {
    fn deep_size_of_children(&self, _: &mut Context) -> usize {
        self.path.as_ref().len()
    }
}

impl Reader for CountMetadataReader {
    fn path(&self) -> &Path {
        &self.path
    }

    fn block_size(&self) -> usize {
        1
    }

    fn io_parallelism(&self) -> usize {
        1
    }

    fn size(&self) -> BoxFuture<'_, lance_io::storage::Result<usize>> {
        Box::pin(ready(Ok(self.file_size as usize)))
    }

    fn size_u64(&self) -> BoxFuture<'_, lance_io::storage::Result<u64>> {
        Box::pin(ready(Ok(self.file_size)))
    }

    fn get_range(
        &self,
        range: Range<usize>,
    ) -> BoxFuture<'static, lance_io::storage::Result<Bytes>> {
        self.get_range_u64(range.start as u64..range.end as u64)
    }

    fn get_range_u64(
        &self,
        range: Range<u64>,
    ) -> BoxFuture<'static, lance_io::storage::Result<Bytes>> {
        let store = self.store.clone();
        let path = self.path.clone();
        let reads = self.reads.clone();
        Box::pin(async move {
            let result: Result<Bytes> = async {
                let bytes = range
                    .end
                    .checked_sub(range.start)
                    .and_then(|length| length.checked_mul(METADATA_WORKSPACE_PER_BYTE))
                    .ok_or_else(|| exhausted("count file metadata size overflow"))?;
                let memory = reads.budget.reserve(bytes, "count file metadata")?;
                reads.memory.lock().unwrap().push(memory);
                read_exact(&store, &path, range, &reads.budget).await
            }
            .await;
            result.map_err(|source| lance_io::storage::Error::Io {
                status: None,
                retryable: true,
                source: Box::new(source),
            })
        })
    }

    fn get_all(&self) -> BoxFuture<'_, lance_io::storage::Result<Bytes>> {
        self.get_range_u64(0..self.file_size)
    }
}

pub(super) async fn read_exact(
    store: &Storage,
    path: &Path,
    range: Range<u64>,
    budget: &CountBudget,
) -> Result<Bytes> {
    budget.check_caller()?;
    let expected = range.end - range.start;
    if expected == 0 {
        return Ok(Bytes::new());
    }
    let bytes = store.read_range_raw(path, range).await?;
    budget.check_caller()?;
    if bytes.len() as u64 != expected {
        return Err(Error::corrupt_file(path.clone(), "short count file read"));
    }
    Ok(bytes)
}

#[derive(Debug)]
pub(super) struct StagedTail {
    path: Path,
    file_size: u64,
    tail: Bytes,
}

impl StagedTail {
    pub(super) fn whole(path: Path, bytes: Bytes) -> Self {
        Self {
            path,
            file_size: bytes.len() as u64,
            tail: bytes,
        }
    }

    fn get(&self, range: Range<u64>) -> lance_io::storage::Result<Bytes> {
        if range.end < range.start || range.end > self.file_size {
            return Err(lance_io::storage::Error::Io {
                status: None,
                retryable: true,
                source: "read is outside the admitted file".into(),
            });
        }
        Ok(self.tail.slice(range.start as usize..range.end as usize))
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

    fn size(&self) -> BoxFuture<'_, lance_io::storage::Result<usize>> {
        Box::pin(ready(Ok(self.file_size as usize)))
    }

    fn size_u64(&self) -> BoxFuture<'_, lance_io::storage::Result<u64>> {
        Box::pin(ready(Ok(self.file_size)))
    }

    fn get_range(
        &self,
        range: Range<usize>,
    ) -> BoxFuture<'static, lance_io::storage::Result<Bytes>> {
        self.get_range_u64(range.start as u64..range.end as u64)
    }

    fn get_range_u64(
        &self,
        range: Range<u64>,
    ) -> BoxFuture<'static, lance_io::storage::Result<Bytes>> {
        Box::pin(ready(self.get(range)))
    }

    fn try_get_range_sync(&self, range: Range<u64>) -> Option<lance_io::storage::Result<Bytes>> {
        Some(self.get(range))
    }

    fn get_all(&self) -> BoxFuture<'_, lance_io::storage::Result<Bytes>> {
        Box::pin(ready(self.get(0..self.file_size)))
    }
}

#[cfg(test)]
mod tests {
    use datafusion::error::DataFusionError;
    use tokio::sync::watch;

    use super::*;
    use crate::dataset::mem_wal::test_util::{failing_memory_store, observable_store_params};
    use crate::session::Session;

    #[tokio::test]
    async fn metadata_read_preserves_resource_exhaustion_through_the_scheduler() {
        let (store, base, controls) = failing_memory_store().await;
        let path = base.join("count.lance");
        store
            .put_payload(&path, Bytes::from_static(&[0; FOOTER_LEN]).into())
            .await
            .unwrap();
        let session = Session::default().with_read_memory_limit(1024);
        let budget = CountBudget::from_session(&session).unwrap();
        let error = read_current(store, &path, &budget).await.unwrap_err();
        let mut causes = std::iter::successors(
            Some(&error as &(dyn std::error::Error + 'static)),
            |cause| cause.source(),
        );
        assert!(causes.any(|cause| matches!(
            cause.downcast_ref::<DataFusionError>(),
            Some(DataFusionError::ResourcesExhausted(_))
        )));
        assert_eq!(controls.read_count_under("count.lance"), 1);
        assert_eq!(budget.available(), 1024);
    }

    #[tokio::test]
    async fn native_metadata_read_drains_submitted_chunks_on_error() {
        use arrow_array::{Int32Array, RecordBatch};
        use lance_core::utils::tempfile::TempStrDir;
        use lance_file::version::ConcreteFileVersion;
        use lance_file::versions::v2_0::Writer;
        use lance_file::writer::FileWriterOptions;
        use lance_io::storage::StorageRegistry;
        use std::time::Duration;

        // The standard scheduler keeps submitted chunks running after an
        // error, so the read must drain them. Memory stores use the lite
        // scheduler, which cancels them on drop, so use a local store.
        let dir = TempStrDir::default();
        let (params, controls) = observable_store_params();
        let (store, base) = Storage::from_uri_and_params(
            Arc::new(StorageRegistry::default()),
            dir.as_str(),
            &params,
        )
        .await
        .unwrap();
        assert!(!store.prefers_lite_scheduler());
        let path = base.join("count-v2-0.lance");
        let mut writer = Writer::new_lazy(
            store.create(&path).await.unwrap(),
            FileWriterOptions::default(),
        );
        let batch = RecordBatch::try_from_iter([(
            "id",
            Arc::new(Int32Array::from(vec![7])) as arrow_array::ArrayRef,
        )])
        .unwrap();
        writer.write_batch(&batch).await.unwrap();
        // Force the native reader to submit multiple metadata chunks.
        writer.add_schema_metadata("large", "x".repeat(3 << 20));
        writer.finish().await.unwrap();
        let limit = 512 << 20;
        let session = Session::default().with_read_memory_limit(limit);
        let budget = CountBudget::from_session(&session).unwrap();
        let metadata = read_current(store.clone(), &path, &budget).await.unwrap();
        assert_eq!(metadata.data.version, ConcreteFileVersion::V2_0);
        assert_eq!(metadata.data.num_rows, 1);
        assert_eq!(metadata.data.file_schema.metadata["large"].len(), 3 << 20);
        let schema_start = metadata.data.file_buffers[0].position;
        drop(metadata);

        if std::env::var("LANCE_PARALLEL_TAIL_READ").is_ok_and(|value| {
            matches!(
                value.trim(),
                "0" | "false" | "FALSE" | "no" | "NO" | "off" | "OFF"
            )
        }) {
            return;
        }

        let (first, fail_first) = controls.hold_range_at(schema_start);
        let (second, release_second) = controls.hold_range_at(schema_start + (1 << 20));
        let (caller, cancellation) = watch::channel(());
        let budget =
            CountBudget::with_indexes(&session, Some(cancellation), Default::default()).unwrap();
        let mut read = tokio::spawn({
            let budget = budget.clone();
            async move { read_current(store, &path, &budget).await }
        });
        tokio::time::timeout(Duration::from_secs(5), async {
            first.await.unwrap();
            second.await.unwrap();
        })
        .await
        .expect("the native reader must submit sibling chunks");
        fail_first.send(true).unwrap();
        drop(caller);
        assert!(
            tokio::time::timeout(Duration::from_millis(50), &mut read)
                .await
                .is_err()
        );
        assert!(budget.available() < limit);
        release_second.send(false).unwrap();
        assert!(read.await.unwrap().is_err());
        assert_eq!(budget.available(), limit);
    }

    #[tokio::test]
    async fn cancelled_count_drains_stat_without_starting_the_footer_read() {
        let (store, base, controls) = failing_memory_store().await;
        let path = base.join("count.lance");
        store
            .put_payload(&path, Bytes::from_static(&[0; FOOTER_LEN]).into())
            .await
            .unwrap();
        let (entered, release) = controls.hold_next_head();

        let (caller, cancellation) = watch::channel(());
        let session = Session::default().with_read_memory_limit(1024);
        let budget =
            CountBudget::with_indexes(&session, Some(cancellation), Default::default()).unwrap();
        let read = tokio::spawn({
            let budget = budget.clone();
            async move { read_current(store, &path, &budget).await }
        });
        entered.await.unwrap();
        drop(caller);
        assert_eq!(budget.available(), 1024 - 2 * FOOTER_LEN as u64);
        release.send(()).unwrap();
        let result = read.await.unwrap();
        assert!(matches!(result, Err(error) if error.to_string().contains("stream closed")));
        assert_eq!(controls.read_count_under("count.lance"), 1);
        assert_eq!(budget.available(), 1024);
    }
}
