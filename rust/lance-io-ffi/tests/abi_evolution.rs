// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Providers built against other versions of the interface.
//!
//! A provider written for an older minor version has smaller structs and none of the fields
//! added since; one written for a newer minor version has fields this host does not know. Both
//! must work, and a provider of another major version must be refused up front.

use std::ffi::c_void;
use std::mem::{offset_of, size_of};
use std::ptr::{self, NonNull};
use std::sync::Arc;

use lance_io::object_store::{ObjectStore, ObjectStoreParams, ObjectStoreRegistry};
use lance_io_ffi::abi::{
    ABI_MAJOR, ABI_MINOR, FfiError, FfiListCompletion, FfiListRequest, FfiOpenStoreCompletion,
    FfiOpenStoreRequest, FfiOperation, FfiProvider, FfiStore, FfiStr,
};
use lance_io_ffi::export::{ExportProvider, ExportStore, ExportedProvider, OpenStoreRequest};
use lance_io_ffi::host::ForeignProvider;
use object_store::ObjectStoreExt;
use object_store::memory::InMemory;
use object_store::path::Path;
use rstest::rstest;

#[derive(Debug)]
struct MemoryProvider(Arc<InMemory>);

#[async_trait::async_trait]
impl ExportProvider for MemoryProvider {
    async fn open_store(&self, _request: OpenStoreRequest) -> object_store::Result<ExportStore> {
        Ok(ExportStore::new(self.0.clone()))
    }
}

/// A provider serving one object, `data/file.txt`.
async fn exported() -> ExportedProvider {
    let backend = Arc::new(InMemory::new());
    backend
        .put(&Path::from("data/file.txt"), "hello".into())
        .await
        .unwrap();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .unwrap();
    ExportedProvider::new("memory", MemoryProvider(backend), runtime).unwrap()
}

async fn open(provider: ForeignProvider) -> Arc<ObjectStore> {
    let registry = Arc::new(ObjectStoreRegistry::default());
    registry.insert("versioned", Arc::new(provider));
    let (store, _) = ObjectStore::from_uri_and_params(
        registry,
        "versioned://bucket",
        &ObjectStoreParams::default(),
    )
    .await
    .unwrap();
    store
}

/// Copy a provider struct without its reference: the copy is only valid while `provider` is.
fn copy(provider: &ExportedProvider) -> FfiProvider {
    // SAFETY: `FfiProvider` holds plain pointers; the copy adds no reference and is not
    // released.
    unsafe { ptr::read(provider.as_ffi()) }
}

/// Reading anything past the end of the struct would dereference this.
fn trap_str() -> FfiStr {
    FfiStr {
        ptr: NonNull::<u8>::dangling().as_ptr(),
        len: 64,
    }
}

#[tokio::test]
async fn test_provider_without_optional_fields() {
    let exported = exported().await;
    let mut older = copy(&exported);
    older.header.struct_size = offset_of!(FfiProvider, name) as u32;
    older.name = trap_str();

    let provider = unsafe { ForeignProvider::import(&older) }.unwrap();
    assert_eq!(provider.name(), "unnamed");
    let store = open(provider).await;
    let read = store
        .read_one_all(&lance_io::storage::Path::from("data/file.txt"))
        .await
        .unwrap();
    assert_eq!(read.as_ref(), b"hello");
}

#[tokio::test]
async fn test_provider_with_unknown_appended_fields() {
    #[repr(C)]
    struct NewerProvider {
        provider: FfiProvider,
        appended: u64,
    }

    let exported = exported().await;
    let mut newer = NewerProvider {
        provider: copy(&exported),
        appended: u64::MAX,
    };
    newer.provider.header.abi_minor = ABI_MINOR + 1;
    newer.provider.header.struct_size = size_of::<NewerProvider>() as u32;

    let provider = unsafe { ForeignProvider::import(&newer.provider) }.unwrap();
    assert_eq!(provider.name(), "memory");
    let store = open(provider).await;
    let read = store
        .read_one_all(&lance_io::storage::Path::from("data/file.txt"))
        .await
        .unwrap();
    assert_eq!(read.as_ref(), b"hello");
    assert_eq!(newer.appended, u64::MAX);
}

#[derive(Debug, Clone, Copy)]
enum Broken {
    OtherMajor,
    TooSmall,
    NoOpenStore,
    Null,
}

#[rstest]
#[case::another_major_version(Broken::OtherMajor, "major version 2 is not supported")]
#[case::a_struct_smaller_than_any_version(Broken::TooSmall, "smaller than the minimum")]
#[case::a_missing_required_function(Broken::NoOpenStore, "a required function is missing")]
#[case::a_null_pointer(Broken::Null, "null interface struct")]
#[tokio::test]
async fn test_import_refuses_providers_it_cannot_use(
    #[case] broken: Broken,
    #[case] expected: &str,
) {
    let exported = exported().await;
    let mut provider = copy(&exported);
    let pointer: *const FfiProvider = match broken {
        Broken::OtherMajor => {
            provider.header.abi_major = ABI_MAJOR + 1;
            &provider
        }
        Broken::TooSmall => {
            provider.header.struct_size = offset_of!(FfiProvider, open_store) as u32;
            &provider
        }
        Broken::NoOpenStore => {
            provider.open_store = None;
            &provider
        }
        Broken::Null => ptr::null(),
    };
    let error = unsafe { ForeignProvider::import(pointer) }
        .unwrap_err()
        .to_string();
    assert!(error.contains(expected), "{error}");
}

/// Forwards to the exporter's provider, but hands out stores the way a producer that predates
/// `FfiStore::list` writes them, with a trap where the field would be.
struct OlderStores {
    inner: FfiProvider,
}

unsafe extern "C" fn older_retain(data: *mut c_void) {
    let inner = unsafe { &(*data.cast::<OlderStores>()).inner };
    unsafe { (inner.retain.unwrap())(inner.data) }
}

unsafe extern "C" fn older_release(data: *mut c_void) {
    let inner = unsafe { &(*data.cast::<OlderStores>()).inner };
    unsafe { (inner.release.unwrap())(inner.data) }
}

unsafe extern "C" fn older_open_store(
    data: *mut c_void,
    request: *const FfiOpenStoreRequest,
    done: FfiOpenStoreCompletion,
) -> FfiOperation {
    let inner = unsafe { &(*data.cast::<OlderStores>()).inner };
    let done = FfiOpenStoreCompletion {
        ctx: Box::into_raw(Box::new(done)).cast(),
        complete: Some(older_complete),
    };
    unsafe { (inner.open_store.unwrap())(inner.data, request, done) }
}

unsafe extern "C" fn older_complete(ctx: *mut c_void, store: *mut FfiStore, error: *mut FfiError) {
    let host = unsafe { Box::from_raw(ctx.cast::<FfiOpenStoreCompletion>()) };
    if let Some(store) = unsafe { store.as_mut() } {
        store.header.struct_size = offset_of!(FfiStore, list) as u32;
        store.list = Some(trap_list);
    }
    unsafe { (host.complete.unwrap())(host.ctx, store, error) }
}

unsafe extern "C" fn trap_list(
    _data: *mut c_void,
    _request: *const FfiListRequest,
    _done: FfiListCompletion,
) -> FfiOperation {
    // Reading a field past the end of the struct is the bug this guards against.
    std::process::abort()
}

#[tokio::test]
async fn test_store_without_optional_functions() {
    let exported = exported().await;
    let older = Box::new(OlderStores {
        inner: exported.into_ffi(),
    });
    let older = FfiProvider {
        data: Box::into_raw(older).cast(),
        retain: Some(older_retain),
        release: Some(older_release),
        open_store: Some(older_open_store),
        name: FfiStr::new("older"),
        ..empty_provider()
    };
    let provider = unsafe { ForeignProvider::import(&older) }.unwrap();
    // The import holds its own reference; give back the one `into_ffi` handed over.
    unsafe { (older.release.unwrap())(older.data) };

    let store = open(provider).await;
    let read = store
        .read_one_all(&lance_io::storage::Path::from("data/file.txt"))
        .await
        .unwrap();
    assert_eq!(read.as_ref(), b"hello");
    let error = store.read_dir("data").await.unwrap_err().to_string();
    assert!(error.contains("does not support listing"), "{error}");
}

/// A provider struct of this version with no data and no functions.
fn empty_provider() -> FfiProvider {
    FfiProvider {
        header: lance_io_ffi::abi::FfiHeader::of::<FfiProvider>(),
        data: ptr::null_mut(),
        retain: None,
        release: None,
        open_store: None,
        name: FfiStr::ABSENT,
    }
}
