// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! A versioned C interface for object store providers built separately from Lance.
//!
//! A provider compiled into its own library can serve storage without sharing Lance's Rust
//! trait-object layout. Only `#[repr(C)]` structs, C function pointers and plain integers cross
//! the boundary. Both sides must follow the same interface major version and use compatible
//! target C ABIs; they need not share Rust dependency versions, allocators or async runtimes.
//! This interface is experimental. Compatibility across compiler and platform combinations
//! requires validation for those combinations.
//!
//! Version 1 is read-only: get (whole objects, byte ranges and metadata) and paginated list.
//! Providers are explicitly registered under a URL scheme. An exported store is rooted at
//! the URL authority and serves authority-relative object keys. This interface does not wrap
//! existing Lance providers or reproduce their custom URL-to-key and prefix mappings.
//!
//! - [`abi`] holds the types and the rules for reading them.
//! - [`export`] (feature `export`) serves an `object_store` store through the interface. A
//!   provider library depends only on this feature, which does not pull in Lance.
//! - [`host`] (feature `host`) imports a provider as a lance-io `StorageProvider`, which
//!   is registered in a `StorageRegistry` like any other.
//!
//! # Contract
//!
//! **Versions.** Every struct that may grow starts with an [`abi::FfiHeader`]. A reader accepts
//! only its own major version and reads `min(struct_size, its own size)` bytes, so it ignores
//! fields a newer producer appended and sees the fields an older producer did not write as
//! zero: absent strings, null function pointers, unset flags. A minor version only appends
//! fields, and only optional ones. New fields must start at or beyond the previous version's
//! complete struct size, including its tail padding; appending a field must never reuse that
//! padding, which older producers leave uninitialized.
//!
//! **Memory.** A borrowed string or array is valid for the duration of the call it is passed to
//! or, inside a result, until that result is released. Owned memory always travels with the
//! function that frees it, and is freed by the side that allocated it, exactly once.
//!
//! **References.** A host may import the same provider more than once, for example into several
//! registries; each import holds its own reference, and the provider lives until the last one is
//! released.
//!
//! **Completions.** Every operation takes a completion and returns an
//! [`abi::FfiOperation`]. The completion is called exactly once, from any thread, possibly
//! before the starting function returns, with either a result or an error. Cancelling asks the
//! provider to stop; the operation still completes exactly once.
//!
//! **Threads and runtimes.** All functions are thread-safe and none of them blocks. The
//! provider runs its I/O on a runtime that runs on its own threads, since the host never drives
//! it. [`export::ExportedProvider::new`] takes over a multi-thread Tokio runtime, which lives
//! until the last reference to the provider and its stores is released.
//! [`export::ExportedProvider::new_with_handle`] shares a multi-thread runtime its caller already
//! owns and keeps alive; if that runtime shuts down first, operations in progress and later
//! operations complete with [`abi::ErrorKind::Cancelled`].
//!
//! **Errors.** A provider reports a request it rejects as invalid, such as a malformed URL or
//! storage option, with [`export::InvalidArgumentError`], which reaches the host as
//! [`abi::ErrorKind::InvalidArgument`]; Lance reports a store that cannot be opened for this
//! reason as invalid input.
//!
//! **Panics.** No panic crosses the boundary. A panic in provider code completes its operation
//! with [`abi::ErrorKind::Panicked`].
//!
//! # Example
//!
//! A provider library exports its provider; a host imports it and opens a store through a
//! registry. Both sides run in one process here.
//!
//! ```
//! # #[cfg(all(feature = "export", feature = "host"))]
//! # tokio::runtime::Runtime::new().unwrap().block_on(async {
//! use std::sync::Arc;
//!
//! use lance_io::storage::{Storage, StorageParams, StorageRegistry};
//! use lance_io_ffi::export::{ExportProvider, ExportStore, ExportedProvider, OpenStoreRequest};
//! use lance_io_ffi::host::ForeignProvider;
//! use object_store::memory::InMemory;
//! use object_store::{ObjectStoreExt, path::Path};
//!
//! #[derive(Debug)]
//! struct MemoryProvider(Arc<InMemory>);
//!
//! #[async_trait::async_trait]
//! impl ExportProvider for MemoryProvider {
//!     async fn open_store(&self, _request: OpenStoreRequest) -> object_store::Result<ExportStore> {
//!         Ok(ExportStore::new(self.0.clone()).with_lexically_ordered_list(true))
//!     }
//! }
//!
//! let backend = Arc::new(InMemory::new());
//! backend.put(&Path::from("table/data.bin"), vec![1u8, 2, 3].into()).await?;
//! let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(1).enable_all().build()?;
//! let exported = ExportedProvider::new("memory", MemoryProvider(backend), runtime)?;
//!
//! // SAFETY: `exported` is a valid provider for the duration of the call.
//! let provider = unsafe { ForeignProvider::import(exported.as_ffi()) }?;
//! let registry = Arc::new(StorageRegistry::default());
//! registry.insert("example", Arc::new(provider));
//! let (store, path) = Storage::from_uri_and_params(
//!     registry,
//!     "example://bucket/table/data.bin",
//!     &StorageParams::default(),
//! )
//! .await?;
//! assert_eq!(store.read_one_all(&path).await?.as_ref(), &[1, 2, 3]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! # }).unwrap();
//! ```

pub mod abi;
#[cfg(feature = "export")]
pub mod export;
#[cfg(feature = "host")]
pub mod host;

/// Run `f`, logging and swallowing a panic instead of letting it unwind into foreign code.
#[cfg(any(feature = "export", feature = "host"))]
fn contain_panic(context: &str, f: impl FnOnce()) {
    if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        log::error!(
            "panic contained at the object store provider interface ({context}): {}",
            panic_message(payload.as_ref())
        );
    }
}

/// The message of a panic payload, when it has one.
#[cfg(any(feature = "export", feature = "host"))]
fn panic_message(payload: &(dyn std::any::Any + Send)) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("non-string panic payload")
}
