// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Tests across a real library boundary.
//!
//! The provider is `examples/ffi_fixture.rs`, compiled as its own shared library with its own
//! allocator, async runtime and copy of every dependency, the way an out-of-tree provider is
//! built separately from the Lance that loads it.

use std::collections::HashMap;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use arrow_array::RecordBatchReader;
use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use futures::TryStreamExt;
use lance::dataset::builder::DatasetBuilder;
use lance::dataset::{Dataset, WriteMode, WriteParams};
use lance::session::Session;
use lance_datagen::{BatchCount, ByteCount, RowCount, array, gen_batch};
use lance_io::storage::{ListOptions, Path};
use lance_io::storage::{Storage, StorageOptionsAccessor, StorageParams, StorageRegistry};
use lance_io_ffi::abi::{FfiProvider, FfiStr};
use lance_io_ffi::host::ForeignProvider;
use libloading::Library;

/// Same layout as the fixture's counters.
#[repr(C)]
#[derive(Debug, Default)]
struct FixtureCounters {
    live_buffers: AtomicI64,
    pending_reads_started: AtomicU64,
    pending_reads_dropped: AtomicU64,
    dropped_stores: AtomicU64,
    dropped_providers: AtomicU64,
}

type NewProviderFn = unsafe extern "C" fn(FfiStr, *const FixtureCounters) -> FfiProvider;

fn fixture_library() -> &'static Library {
    static LIBRARY: OnceLock<Library> = OnceLock::new();
    LIBRARY.get_or_init(|| {
        // Tests run from target/<profile>/deps; examples are built into target/<profile>/examples.
        let exe = std::env::current_exe().unwrap();
        let path = exe
            .parent()
            .and_then(|deps| deps.parent())
            .unwrap()
            .join("examples")
            .join(libloading::library_filename("ffi_fixture"));
        // SAFETY: the fixture runs no code when loaded. It is never unloaded, since threads of
        // its runtimes can outlive a test.
        unsafe { Library::new(&path) }.unwrap_or_else(|error| {
            panic!(
                "cannot load the fixture library {}: {error}; build it with \
                 `cargo build -p lance-io-ffi --examples`",
                path.display()
            )
        })
    })
}

/// A provider from the fixture library, serving a fresh temporary directory.
struct LoadedProvider {
    dir: tempfile::TempDir,
    counters: &'static FixtureCounters,
    provider: ForeignProvider,
}

/// A provider exported by the fixture library, serving `dir`. It holds one reference.
fn export_provider(dir: &tempfile::TempDir, counters: &'static FixtureCounters) -> FfiProvider {
    let root = dir.path().to_str().unwrap();
    // SAFETY: the fixture exports this symbol with this signature, and the arguments outlive
    // the call.
    unsafe {
        let new_provider = fixture_library()
            .get::<NewProviderFn>(b"lance_io_ffi_fixture_provider")
            .unwrap();
        new_provider(FfiStr::new(root), counters)
    }
}

fn load_provider() -> LoadedProvider {
    let dir = tempfile::tempdir().unwrap();
    // The fixture writes to these for as long as it runs, so they live as long as the process.
    let counters: &'static FixtureCounters = Box::leak(Box::default());
    let raw = export_provider(&dir, counters);
    // SAFETY: `raw` is a valid provider.
    let provider = unsafe { ForeignProvider::import(&raw) }.unwrap();
    // The import holds its own reference, so give back the one the fixture handed over.
    // SAFETY: `raw` holds one reference, released once.
    unsafe { (raw.release.unwrap())(raw.data) };
    LoadedProvider {
        dir,
        counters,
        provider,
    }
}

fn wait_until(what: &str, condition: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !condition() {
        assert!(Instant::now() < deadline, "timed out waiting until {what}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn registry(provider: ForeignProvider) -> Arc<StorageRegistry> {
    let registry = Arc::new(StorageRegistry::default());
    registry.insert("fixture", Arc::new(provider));
    registry
}

#[tokio::test]
async fn test_reads_cross_the_library_boundary() {
    let LoadedProvider {
        dir,
        counters,
        provider,
    } = load_provider();
    assert_eq!(provider.name(), "fixture");
    let data = dir.path().join("data");
    std::fs::create_dir_all(&data).unwrap();
    std::fs::write(data.join("small.txt"), b"hello world").unwrap();
    // Larger than a body the exporter returns inline, so it streams chunk by chunk.
    let large: Vec<u8> = (0..17 * 1024 * 1024).map(|i| (i % 251) as u8).collect();
    std::fs::write(data.join("large.bin"), &large).unwrap();

    let (store, base) = Storage::from_uri_and_params(
        registry(provider),
        "fixture://bucket/data",
        &StorageParams::default(),
    )
    .await
    .unwrap();
    assert_eq!(
        store.block_size(),
        4096,
        "the provider's block size applies"
    );
    let small = base.clone().join("small.txt");
    assert_eq!(
        store.read_one_all(&small).await.unwrap().as_ref(),
        b"hello world"
    );
    assert_eq!(
        store.read_range(&small, 6..11).await.unwrap().as_ref(),
        b"world"
    );
    assert_eq!(store.size(&small).await.unwrap(), 11);
    let read = store
        .read_one_all(&base.clone().join("large.bin"))
        .await
        .unwrap();
    assert!(
        read.as_ref() == large.as_slice(),
        "the streamed body differs"
    );
    let mut listed = store.read_dir(base.clone()).await.unwrap();
    listed.sort();
    assert_eq!(listed, vec!["large.bin", "small.txt"]);
    assert!(!store.exists(&base.clone().join("missing")).await.unwrap());

    drop(read);
    drop(store);
    wait_until("the fixture dropped its store", || {
        counters.dropped_stores.load(Ordering::SeqCst) == 1
    });
    wait_until("the fixture dropped its provider", || {
        counters.dropped_providers.load(Ordering::SeqCst) == 1
    });
    wait_until("every body buffer was released", || {
        counters.live_buffers.load(Ordering::SeqCst) == 0
    });
}

/// Warnings logged anywhere in this test binary once [`test_stores_carry_the_provider_prefix`]
/// installs [`WarningCapture`] as the process-wide logger.
static WARNINGS: Mutex<Vec<String>> = Mutex::new(Vec::new());

struct WarningCapture;

impl log::Log for WarningCapture {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.level() <= log::Level::Warn
    }

    fn log(&self, record: &log::Record) {
        if self.enabled(record.metadata()) {
            WARNINGS.lock().unwrap().push(record.args().to_string());
        }
    }

    fn flush(&self) {}
}

/// A store is labelled with the prefix its provider computes, `<scheme>$<authority>` by
/// default, the same one the registry uses, without a warning that it had to be guessed.
#[tokio::test]
async fn test_stores_carry_the_provider_prefix() {
    static CAPTURE: WarningCapture = WarningCapture;
    log::set_logger(&CAPTURE).unwrap();
    log::set_max_level(log::LevelFilter::Warn);

    let loaded = load_provider();
    let registry = registry(loaded.provider);
    // An authority no other test uses, so their warnings cannot match.
    let uri = "fixture://prefix-bucket/data";
    let (store, _) = Storage::from_uri_and_params(registry.clone(), uri, &StorageParams::default())
        .await
        .unwrap();
    assert_eq!(store.store_prefix, "fixture$prefix-bucket");
    assert_eq!(
        registry.calculate_storage_prefix(uri, None).unwrap(),
        store.store_prefix
    );
    let warnings: Vec<String> = WARNINGS
        .lock()
        .unwrap()
        .iter()
        .filter(|warning| warning.contains("fixture$prefix-bucket"))
        .cloned()
        .collect();
    assert!(warnings.is_empty(), "{warnings:?}");
}

#[rstest::rstest]
#[tokio::test]
async fn test_registry_instruments_foreign_stores_once(#[values(false, true)] uncached: bool) {
    let loaded = load_provider();
    std::fs::write(loaded.dir.path().join("item"), b"hello").unwrap();
    let registry = registry(loaded.provider);
    let params = StorageParams::default();
    let (store, _) = if uncached {
        Storage::from_uri_and_params_uncached(registry, "fixture://bucket", &params).await
    } else {
        Storage::from_uri_and_params(registry, "fixture://bucket", &params).await
    }
    .unwrap();
    let path = Path::from("item");
    let bytes = store.read_one_all(&path).await.unwrap();
    assert_eq!(bytes.as_ref(), b"hello");
    let stats = store.io_stats_snapshot();
    assert_eq!(stats.read_iops, 1);
    assert_eq!(stats.read_bytes, 5);
    assert_eq!(store.size(&path).await.unwrap(), 5);
    let stats = store.io_stats_snapshot();
    assert_eq!(stats.read_iops, 2);
    assert_eq!(stats.read_bytes, 5);
    assert_eq!(
        store.read_range(&path, 1..4).await.unwrap().as_ref(),
        b"ell"
    );
    let stats = store.io_stats_snapshot();
    assert_eq!(stats.read_iops, 3);
    assert_eq!(stats.read_bytes, 8);
    let listed = store.list_with_delimiter(None).await.unwrap();
    assert_eq!(listed.objects.len(), 1);
    let stats = store.io_stats_snapshot();
    assert_eq!(stats.read_iops, 4);
    assert_eq!(stats.read_bytes, 8);
    let listed: Vec<_> = store.list(None).try_collect().await.unwrap();
    assert_eq!(listed.len(), 1);
    let stats = store.io_stats_snapshot();
    assert_eq!(stats.read_iops, 5);
    assert_eq!(stats.read_bytes, 8);
    let listed: Vec<_> = store
        .list_with_options(
            None,
            ListOptions::default().with_offset(Path::from("before")),
        )
        .try_collect()
        .await
        .unwrap();
    assert_eq!(listed.len(), 1);
    let stats = store.io_stats_snapshot();
    assert_eq!(stats.read_iops, 6);
    assert_eq!(stats.read_bytes, 8);
}

/// A host may import one provider several times, for example into several registries. Each
/// import holds its own reference, so dropping either one first leaves the other serving.
#[rstest::rstest]
#[tokio::test]
async fn test_one_provider_imported_twice(#[values(false, true)] drop_first_import_first: bool) {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("item"), b"hello").unwrap();
    let counters: &'static FixtureCounters = Box::leak(Box::default());
    let raw = export_provider(&dir, counters);
    // SAFETY: `raw` is a valid provider for both calls.
    let first = unsafe { ForeignProvider::import(&raw) }.unwrap();
    let second = unsafe { ForeignProvider::import(&raw) }.unwrap();
    // SAFETY: `raw` holds one reference, released once.
    unsafe { (raw.release.unwrap())(raw.data) };

    let (dropped, kept) = if drop_first_import_first {
        (first, second)
    } else {
        (second, first)
    };
    drop(dropped);
    // Keep the registry, and with it the remaining import, alive until the check below.
    let registry = registry(kept);
    let (store, _) = Storage::from_uri_and_params(
        registry.clone(),
        "fixture://bucket",
        &StorageParams::default(),
    )
    .await
    .unwrap();
    assert_eq!(
        store
            .read_one_all(&Path::from("item"))
            .await
            .unwrap()
            .as_ref(),
        b"hello"
    );
    assert_eq!(counters.dropped_providers.load(Ordering::SeqCst), 0);

    drop(store);
    drop(registry);
    wait_until("the fixture dropped its provider", || {
        counters.dropped_providers.load(Ordering::SeqCst) == 1
    });
}

#[tokio::test]
async fn test_a_panic_stays_inside_its_operation() {
    let loaded = load_provider();
    std::fs::write(loaded.dir.path().join("after.txt"), b"still serving").unwrap();
    let (store, _) = Storage::from_uri_and_params(
        registry(loaded.provider),
        "fixture://bucket",
        &StorageParams::default(),
    )
    .await
    .unwrap();

    let error = store
        .read_one_all(&Path::from("special/panic"))
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("fixture panic"), "{error}");
    let after = store.read_one_all(&Path::from("after.txt")).await.unwrap();
    assert_eq!(after.as_ref(), b"still serving");
}

#[tokio::test]
async fn test_dropping_a_read_cancels_it_in_the_provider() {
    let loaded = load_provider();
    let counters = loaded.counters;
    let (store, _) = Storage::from_uri_and_params(
        registry(loaded.provider),
        "fixture://bucket",
        &StorageParams::default(),
    )
    .await
    .unwrap();

    let path = Path::from("special/pending");
    let mut read = Box::pin(store.read_one_all(&path));
    // The provider starts the read on its own runtime, some time after the first poll.
    let deadline = Instant::now() + Duration::from_secs(5);
    while counters.pending_reads_started.load(Ordering::SeqCst) == 0 {
        assert!(
            Instant::now() < deadline,
            "the read never reached the provider"
        );
        assert!(futures::poll!(read.as_mut()).is_pending());
        tokio::task::yield_now().await;
    }
    assert_eq!(counters.pending_reads_dropped.load(Ordering::SeqCst), 0);
    drop(read);
    wait_until("the provider dropped the cancelled read", || {
        counters.pending_reads_dropped.load(Ordering::SeqCst) == 1
    });
}

#[rstest::rstest]
#[case::permission_denied("fixture.deny", "denied by the fixture: for this test", false)]
#[case::invalid_argument("fixture.invalid", "rejected by the fixture: for this test", true)]
#[tokio::test]
async fn test_open_errors_cross_the_library_boundary(
    #[case] option: &str,
    #[case] expected: &str,
    #[case] is_invalid_input: bool,
) {
    let loaded = load_provider();
    let params = StorageParams {
        storage_options_accessor: Some(Arc::new(StorageOptionsAccessor::with_static_options(
            HashMap::from([(option.to_string(), "for this test".to_string())]),
        ))),
        ..Default::default()
    };
    let error =
        Storage::from_uri_and_params(registry(loaded.provider), "fixture://bucket", &params)
            .await
            .unwrap_err();
    assert_eq!(
        matches!(error, lance_io::storage::Error::InvalidInput { .. }),
        is_invalid_input,
        "{error:?}"
    );
    assert!(error.to_string().contains(expected), "{error}");
}

fn rows(first_id: i64, batches: u32) -> impl RecordBatchReader + Send + 'static {
    gen_batch()
        .col("id", array::step_custom::<Int64Type>(first_id, 1))
        .col("text", array::rand_utf8(ByteCount::from(8), false))
        .into_reader_rows(RowCount::from(100), BatchCount::from(batches))
}

/// A dataset written the usual way, then opened, scanned and read through the interface.
#[tokio::test]
async fn test_dataset_reads_through_a_foreign_provider() {
    let loaded = load_provider();
    let local = loaded.dir.path().join("table.lance");
    let local = local.to_str().unwrap();
    let params = WriteParams {
        max_rows_per_file: 100,
        ..Default::default()
    };
    Dataset::write(rows(0, 3), local, Some(params))
        .await
        .unwrap();
    let append = WriteParams {
        mode: WriteMode::Append,
        ..Default::default()
    };
    Dataset::write(rows(300, 1), local, Some(append))
        .await
        .unwrap();

    let session = Arc::new(Session::new(0, 0, registry(loaded.provider)));
    let uri = "fixture://bucket/table.lance";
    let dataset = DatasetBuilder::from_uri(uri)
        .with_session(session.clone())
        .load()
        .await
        .unwrap();
    assert_eq!(dataset.version().version, 2);
    assert_eq!(dataset.get_fragments().len(), 4);
    assert_eq!(dataset.count_rows(None).await.unwrap(), 400);

    let mut scanner = dataset.scan();
    scanner.filter("id >= 150 AND id < 160").unwrap();
    assert_eq!(scanner.try_into_batch().await.unwrap().num_rows(), 10);

    let taken = dataset
        .take(&[0, 150, 399], dataset.schema().clone())
        .await
        .unwrap();
    let ids = taken["id"].as_primitive::<Int64Type>().values().to_vec();
    assert_eq!(ids, vec![0, 150, 399]);

    let first = dataset.checkout_version(1).await.unwrap();
    assert_eq!(first.count_rows(None).await.unwrap(), 300);

    let write = WriteParams {
        mode: WriteMode::Append,
        session: Some(session),
        ..Default::default()
    };
    let error = Dataset::write(rows(400, 1), uri, Some(write))
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("read-only"), "{error}");
}
