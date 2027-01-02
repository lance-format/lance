// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Tests for io_uring reader implementation.

use super::current_thread::{UringCurrentThreadReader, push_request};
use super::current_thread_future::UringCurrentThreadFuture;
use super::future::UringReadFuture;
use super::reader::UringReader;
use super::requests::{IoRequest, PendingRequests, RequestState};
use super::thread::push_to_sq;
use crate::storage::{Storage, StorageOptionsAccessor, StorageParams, StorageRegistry};
use crate::utils::tracking_store::IOTracker;
use bytes::BytesMut;
use io_uring::IoUring;
use lance_core::Result;
use rstest::rstest;
use std::fs::File;
use std::io::Write;
use std::os::fd::OwnedFd;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tempfile::NamedTempFile;

macro_rules! skip_if_no_uring_workers {
    () => {
        if super::thread::URING_THREADS.threads.is_empty() {
            return Ok(());
        }
    };
}

macro_rules! skip_if_no_thread_local_uring {
    () => {
        // The thread-local ring needs Linux 6.1 for `IORING_SETUP_DEFER_TASKRUN`.
        let ring: std::io::Result<IoUring> = IoUring::builder()
            .setup_defer_taskrun()
            .setup_single_issuer()
            .build(super::current_thread::DEFAULT_THREAD_LOCAL_QUEUE_DEPTH as u32);
        if ring.is_err() {
            return Ok(());
        }
    };
}

/// Helper to create a temporary file with test data
fn create_test_file(size: usize) -> Result<(NamedTempFile, Vec<u8>)> {
    let mut file = NamedTempFile::new()?;
    let data: Vec<u8> = (0..size).map(|i| (i % 256) as u8).collect();
    file.write_all(&data)?;
    file.flush()?;
    Ok((file, data))
}

fn open_files_in_dir(directory: &Path) -> usize {
    std::fs::read_dir("/proc/self/fd")
        .unwrap()
        .filter_map(|entry| std::fs::read_link(entry.unwrap().path()).ok())
        .filter(|path| path.starts_with(directory))
        .count()
}

#[rstest]
#[case::background(false)]
#[case::current_thread(true)]
#[tokio::test(flavor = "current_thread")]
async fn uring_range_above_4gib(#[case] current_thread: bool) -> Result<()> {
    let offset = 1u64 << 32;
    let file = NamedTempFile::new()?;
    file.as_file().write_all_at(b"tail", offset)?;
    let path = crate::storage::path::Path::from_filesystem_path(file.path())?;
    let tracker = Arc::new(IOTracker::default());
    let reader = if current_thread {
        UringCurrentThreadReader::open(&path, 4096, None, tracker, None).await?
    } else {
        UringReader::open(&path, 4096, None, tracker, None).await?
    };
    assert_eq!(reader.size_u64().await?, offset + 4);
    assert!(reader.get_range_u64(offset..offset).await?.is_empty());
    if current_thread {
        skip_if_no_thread_local_uring!();
    } else {
        skip_if_no_uring_workers!();
    }
    assert_eq!(
        reader.get_range_u64(offset..offset + 4).await?.as_ref(),
        b"tail"
    );
    Ok(())
}

#[rstest]
#[case::background(false)]
#[case::current_thread(true)]
#[tokio::test(flavor = "current_thread")]
async fn test_reader_drop_closes_files(
    #[case] is_current_thread: bool,
    #[values(false, true)] is_deleted: bool,
) -> Result<()> {
    // Opening a reader does not require a ring, so this also runs without io_uring support.
    let directory = tempfile::tempdir()?;
    for i in 0..16 {
        let file_path = directory.path().join(format!("{i}.dat"));
        std::fs::write(&file_path, b"data")?;
        let path = crate::storage::path::Path::from_filesystem_path(&file_path)?;
        let tracker = Arc::new(IOTracker::default());
        let reader = if is_current_thread {
            UringCurrentThreadReader::open(&path, 4096, None, tracker, None).await?
        } else {
            UringReader::open(&path, 4096, None, tracker, None).await?
        };
        assert_eq!(open_files_in_dir(directory.path()), 1);
        if is_deleted {
            std::fs::remove_file(&file_path)?;
        }
        drop(reader);
        assert_eq!(
            open_files_in_dir(directory.path()),
            0,
            "dropping a reader must release its file without further cache activity"
        );
    }
    Ok(())
}

#[tokio::test]
async fn test_read_small_file() -> Result<()> {
    skip_if_no_uring_workers!();
    let (file, expected_data) = create_test_file(1024)?;
    let file_path = file.path().to_str().unwrap();
    let uri = format!("file+uring://{}", file_path);

    let (store, path) = Storage::from_uri(&uri).await?;
    let reader = store.open(&path).await?;

    // Read entire file
    let data = reader.get_all().await.unwrap();
    assert_eq!(data.as_ref(), expected_data.as_slice());

    Ok(())
}

#[rstest]
#[case("file+uring")]
#[case("file")]
#[tokio::test]
async fn test_read_range(#[case] scheme: &str) -> Result<()> {
    skip_if_no_uring_workers!();
    let (file, expected_data) = create_test_file(4096)?;
    let file_path = file.path().to_str().unwrap();
    let uri = format!("{scheme}://{file_path}");
    let params = StorageParams {
        storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
            [("local_read_engine".into(), "io_uring".into())].into(),
        ))),
        ..Default::default()
    };
    let (store, path) =
        Storage::from_uri_and_params(Arc::new(StorageRegistry::default()), &uri, &params).await?;
    assert!(store.prefers_lite_scheduler());
    let reader = store.open(&path).await?;

    // Read a range in the middle
    let range = 1000..2000;
    let data = reader
        .get_range_u64(range.start as u64..range.end as u64)
        .await
        .unwrap();
    assert_eq!(data.as_ref(), &expected_data[range]);

    Ok(())
}

#[tokio::test]
async fn test_read_multiple_ranges() -> Result<()> {
    skip_if_no_uring_workers!();
    let (file, expected_data) = create_test_file(8192)?;
    let file_path = file.path().to_str().unwrap();
    let uri = format!("file+uring://{}", file_path);

    let (store, path) = Storage::from_uri(&uri).await?;
    let reader = store.open(&path).await?;

    // Read multiple ranges
    let ranges = vec![0..100, 500..600, 2000..3000];
    for range in ranges {
        let data = reader
            .get_range_u64(range.start as u64..range.end as u64)
            .await
            .unwrap();
        assert_eq!(data.as_ref(), &expected_data[range]);
    }

    Ok(())
}

#[tokio::test]
async fn test_file_size() -> Result<()> {
    skip_if_no_uring_workers!();
    let size = 5000;
    let (file, _) = create_test_file(size)?;
    let file_path = file.path().to_str().unwrap();
    let uri = format!("file+uring://{}", file_path);

    let (store, path) = Storage::from_uri(&uri).await?;
    let reader = store.open(&path).await?;

    assert_eq!(reader.size_u64().await.unwrap(), size as u64);

    Ok(())
}

#[tokio::test]
async fn test_concurrent_reads() -> Result<()> {
    skip_if_no_uring_workers!();
    let (file, expected_data) = create_test_file(16384)?;
    let file_path = file.path().to_str().unwrap();
    let uri = format!("file+uring://{}", file_path);

    let (store, path) = Storage::from_uri(&uri).await?;

    // Perform multiple concurrent reads
    let mut tasks = vec![];
    for i in 0..10 {
        let reader_clone = store.open(&path).await?;
        let expected = expected_data.clone();
        tasks.push(tokio::spawn(async move {
            let range = (i * 1000)..((i + 1) * 1000);
            let data = reader_clone
                .get_range_u64(range.start as u64..range.end as u64)
                .await
                .unwrap();
            assert_eq!(data.as_ref(), &expected[range]);
        }));
    }

    // Wait for all tasks
    for task in tasks {
        task.await.unwrap();
    }

    Ok(())
}

#[tokio::test]
async fn test_large_file_read() -> Result<()> {
    skip_if_no_uring_workers!();
    // Test with a larger file (1MB)
    let size = 1024 * 1024;
    let (file, expected_data) = create_test_file(size)?;
    let file_path = file.path().to_str().unwrap();
    let uri = format!("file+uring://{}", file_path);

    let (store, path) = Storage::from_uri(&uri).await?;
    let reader = store.open(&path).await?;

    // Read entire file
    let data = reader.get_all().await.unwrap();
    assert_eq!(data.len(), size);
    assert_eq!(data.as_ref(), expected_data.as_slice());

    Ok(())
}

#[tokio::test]
async fn test_read_edge_cases() -> Result<()> {
    skip_if_no_uring_workers!();
    let (file, expected_data) = create_test_file(4096)?;
    let file_path = file.path().to_str().unwrap();
    let uri = format!("file+uring://{}", file_path);

    let (store, path) = Storage::from_uri(&uri).await?;
    let reader = store.open(&path).await?;

    // Read from start
    let data = reader.get_range_u64(0..100).await.unwrap();
    assert_eq!(data.as_ref(), &expected_data[0..100]);

    // Read to end
    let data = reader.get_range_u64(4000..4096).await.unwrap();
    assert_eq!(data.as_ref(), &expected_data[4000..4096]);

    // Read single byte
    let data = reader.get_range_u64(2000..2001).await.unwrap();
    assert_eq!(data.as_ref(), &expected_data[2000..2001]);

    Ok(())
}

#[tokio::test]
async fn test_file_not_found() -> Result<()> {
    skip_if_no_uring_workers!();
    let uri = "file+uring:///nonexistent/file.dat";
    let (store, path) = Storage::from_uri(uri).await.unwrap();

    // Should fail to open non-existent file
    let result = store.open(&path).await;
    assert!(result.is_err());

    Ok(())
}

#[tokio::test]
async fn test_block_size_and_parallelism() -> Result<()> {
    skip_if_no_uring_workers!();
    let (file, _) = create_test_file(1024)?;
    let file_path = file.path().to_str().unwrap();
    let uri = format!("file+uring://{}", file_path);

    let (store, path) = Storage::from_uri(&uri).await?;
    let reader = store.open(&path).await?;

    // Check default values (or configured values)
    assert!(reader.block_size() > 0);
    assert!(reader.io_parallelism() > 0);

    Ok(())
}

#[tokio::test]
async fn test_path() -> Result<()> {
    skip_if_no_uring_workers!();
    let (file, _) = create_test_file(1024)?;
    let file_path = file.path().to_str().unwrap();
    let uri = format!("file+uring://{}", file_path);

    let (store, path) = Storage::from_uri(&uri).await?;
    let reader = store.open(&path).await?;

    // Verify path is preserved
    assert_eq!(reader.path(), &path);

    Ok(())
}

/// Test that reading past EOF returns an error.
///
/// This exercises the case where `known_size` passed to `open_with_size` is larger
/// than the actual file, causing io_uring to hit EOF before the full read completes.
#[tokio::test]
async fn test_short_read_get_all() -> Result<()> {
    skip_if_no_uring_workers!();
    let actual_size: usize = 8192;
    let (file, _expected_data) = create_test_file(actual_size)?;
    let file_path = file.path().to_str().unwrap();
    let uri = format!("file+uring://{}", file_path);

    let (store, path) = Storage::from_uri(&uri).await?;

    // Open with inflated known_size — the reader will think the file is 2x its real size
    let inflated_size = actual_size * 2;
    let reader = store
        .open_with_size_u64(&path, inflated_size as u64)
        .await?;

    // get_all() will submit a read for inflated_size bytes from an actual_size file.
    // The kernel reads actual_size bytes then returns 0 (EOF) — this should be an error.
    let result = reader.get_all().await;
    assert!(result.is_err(), "reading past EOF should return an error");

    Ok(())
}

/// Test that a range read extending past EOF returns an error.
#[tokio::test]
async fn test_short_read_get_range_past_eof() -> Result<()> {
    skip_if_no_uring_workers!();
    let actual_size: usize = 8192;
    let (file, _expected_data) = create_test_file(actual_size)?;
    let file_path = file.path().to_str().unwrap();
    let uri = format!("file+uring://{}", file_path);

    let (store, path) = Storage::from_uri(&uri).await?;
    let reader = store.open(&path).await?;

    // Request a range that starts inside the file but extends past EOF.
    // File is 8192 bytes; reading 4096..16384 hits EOF — this should be an error.
    let range_start = 4096;
    let range_end = actual_size * 2; // 16384, well past EOF
    let result = reader.get_range_u64(range_start..range_end as u64).await;
    assert!(
        result.is_err(),
        "range extending past EOF should return an error"
    );

    Ok(())
}

/// Test that when push_to_sq fails (SQ full), the request's future returns
/// an error instead of hanging forever.
///
/// This directly tests the thread-path scenario: create an IoUring with
/// queue_depth=2, fill the SQ, then try to push a 3rd request. The 3rd
/// request's future should return an error within the timeout.
///
/// BUG: currently the failed push silently drops the request, so the
/// future hangs and the timeout fires.
#[tokio::test]
async fn test_retry_sq_full_thread() -> Result<()> {
    skip_if_no_uring_workers!();
    let (file, _) = create_test_file(4096)?;
    let file = Arc::new(file.reopen()?);

    // Create a tiny ring with queue_depth=2
    let mut ring = IoUring::new(2).unwrap();
    let mut pending = PendingRequests::default();

    // Helper to create a request
    let make_request = || {
        Arc::new(IoRequest {
            file: Arc::clone(&file),
            offset: 0,
            length: 4096,
            thread_id: std::thread::current().id(),
            state: Mutex::new(RequestState {
                completed: false,
                waker: None,
                err: None,
                buffer: BytesMut::zeroed(4096),
                bytes_read: 0,
            }),
        })
    };

    // Fill the SQ (capacity=2)
    let _r1 = make_request();
    let _r2 = make_request();
    push_to_sq(&mut ring, &mut pending, _r1).unwrap();
    push_to_sq(&mut ring, &mut pending, _r2).unwrap();

    // 3rd push should fail — SQ is full
    let r3 = make_request();
    let push_result = push_to_sq(&mut ring, &mut pending, r3.clone());
    assert!(push_result.is_err(), "3rd push should fail (SQ full)");

    // r3's future should return an error, not hang forever.
    // BUG: currently nobody sets completed=true or err on r3, so the future hangs.
    let future = UringReadFuture { request: r3 };
    let result = tokio::time::timeout(Duration::from_secs(2), future).await;
    assert!(
        result.is_ok(),
        "future timed out — request was dropped without error on SQ-full push failure"
    );

    Ok(())
}

/// Test that when push_to_sq fails (SQ full) on the current-thread path,
/// the request's future returns an error instead of hanging forever.
///
/// Uses UringCurrentThreadFuture (which will be a no-op poller since the
/// thread-local URING has no knowledge of this request) after push_to_sq
/// has already completed the request with an error.
#[tokio::test(flavor = "current_thread")]
async fn test_retry_sq_full_current_thread() -> Result<()> {
    skip_if_no_uring_workers!();
    let (file, _) = create_test_file(4096)?;
    let file = Arc::new(file.reopen()?);

    // Create a tiny ring with queue_depth=2
    let mut ring = IoUring::new(2).unwrap();
    let mut pending = PendingRequests::default();

    let make_request = || {
        Arc::new(IoRequest {
            file: Arc::clone(&file),
            offset: 0,
            length: 4096,
            thread_id: std::thread::current().id(),
            state: Mutex::new(RequestState {
                completed: false,
                waker: None,
                err: None,
                buffer: BytesMut::zeroed(4096),
                bytes_read: 0,
            }),
        })
    };

    // Fill the SQ (capacity=2)
    push_to_sq(&mut ring, &mut pending, make_request()).unwrap();
    push_to_sq(&mut ring, &mut pending, make_request()).unwrap();

    // 3rd push should fail — SQ is full
    let r3 = make_request();
    let push_result = push_to_sq(&mut ring, &mut pending, r3.clone());
    assert!(push_result.is_err(), "3rd push should fail (SQ full)");

    // r3's future should return an error, not hang forever.
    let future = UringCurrentThreadFuture::new(r3);
    let result = tokio::time::timeout(Duration::from_secs(2), future).await;
    assert!(
        result.is_ok(),
        "future timed out — request was dropped without error on SQ-full push failure"
    );

    Ok(())
}

/// A thread that exits with a read still in flight on its ring waits for that read before
/// freeing its request, instead of freeing a buffer the kernel may still write.
#[test]
fn test_thread_exit_waits_for_reads_in_flight() -> Result<()> {
    skip_if_no_thread_local_uring!();
    // A read from an empty pipe stays in flight until the test writes to the pipe.
    let (pipe_reader, mut pipe_writer) = std::io::pipe()?;
    let request = Arc::new(IoRequest {
        file: Arc::new(File::from(OwnedFd::from(pipe_reader))),
        offset: 0,
        length: 4,
        thread_id: std::thread::current().id(),
        state: Mutex::new(RequestState {
            completed: false,
            waker: None,
            err: None,
            buffer: BytesMut::zeroed(4),
            bytes_read: 0,
        }),
    });

    // `push_request` only queues the read, so the exiting thread's ring submits it on the way out.
    let queued = Arc::clone(&request);
    let exiting = std::thread::spawn(move || push_request(queued).unwrap());
    // Give the thread time to submit the read before the data arrives.
    std::thread::sleep(Duration::from_millis(50));
    pipe_writer.write_all(b"data")?;
    exiting.join().unwrap();

    assert_eq!(Arc::strong_count(&request), 1);
    assert_eq!(request.state.lock().unwrap().buffer.as_ref(), b"data");
    Ok(())
}

/// A read that the current-thread reader has queued, but not yet submitted, must still read its
/// own file after the reader is dropped and another file is opened.
#[tokio::test(flavor = "current_thread")]
async fn test_queued_read_keeps_its_file_open() -> Result<()> {
    skip_if_no_thread_local_uring!();
    // `create_test_file` writes a different pattern, so bytes read from any other test file
    // cannot match.
    let expected_data = vec![0x5A; 4096];
    let directory = tempfile::tempdir()?;
    let mut file = NamedTempFile::new_in(directory.path())?;
    file.write_all(&expected_data)?;
    let file = file.into_temp_path();
    let uri = format!("file+uring://{}", file.to_str().unwrap());
    let (_, path) = Storage::from_uri(&uri).await?;

    let reader =
        UringCurrentThreadReader::open(&path, 4096, None, Arc::new(IOTracker::default()), None)
            .await?;
    // The read is queued here and submitted only when the future is first polled.
    let read = reader.get_range_u64(0..4096);
    drop(reader);
    assert_eq!(
        open_files_in_dir(directory.path()),
        1,
        "only the queued request must keep the file open"
    );
    // Had the file been closed, this would likely take over its descriptor number.
    let (_other_file, _) = create_test_file(4096)?;

    let data = read.await.unwrap();
    assert_eq!(data.as_ref(), expected_data.as_slice());
    assert_eq!(open_files_in_dir(directory.path()), 0);
    Ok(())
}

#[tokio::test]
async fn test_uring_not_enabled_with_file_scheme() -> Result<()> {
    // Verify that files opened with file:// don't use uring
    let (file, expected_data) = create_test_file(1024)?;
    let file_path = file.path().to_str().unwrap();
    // Use regular file:// scheme, should NOT use uring
    let uri = format!("file://{}", file_path);

    let (store, path) = Storage::from_uri(&uri).await?;
    let reader = store.open(&path).await?;

    // Should still be able to read, just won't use uring
    let data = reader.get_all().await.unwrap();
    assert_eq!(data.as_ref(), expected_data.as_slice());

    Ok(())
}
