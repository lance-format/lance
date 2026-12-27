// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Runtime registration hook for external `StorageProvider` implementations.
//!
//! This module exposes two pyclasses:
//!
//! - `PyStorageRegistry` wraps [`lance_io::storage::StorageRegistry`]
//!   and lets Python code register additional `StorageProvider`s under new
//!   URL schemes. A registry constructed here can be passed to `Session` so
//!   `lance.dataset("myscheme://...")` dispatches through the new provider.
//! - `PyStorageProvider` is a bridge that adapts a built-in Rust provider
//!   (currently just `MemoryStoreProvider`), a Python object that implements
//!   the `new_store` protocol, or an `Arc<dyn StorageProvider>` produced
//!   by a *separate* wheel and handed across a `PyCapsule`, to
//!   `Arc<dyn StorageProvider>`.
//!
//! The Python-callable path is intentionally stubbed for this first cut: the
//! full Python-to-Rust `Storage` bridge (i.e. wrapping a Python-returned
//! object as a `StorageBackend`) is a follow-up. The smoke test
//! against the built-in memory provider proves the registration + dispatch
//! plumbing works end to end.
//!
//! # Out-of-tree providers via `PyCapsule`
//!
//! [`PyStorageProvider::from_capsule`] lets an external wheel register a
//! Rust `StorageProvider` it compiled itself. The external wheel builds an
//! `Arc<dyn StorageProvider>`, wraps it in a `PyCapsule` named
//! [`PROVIDER_CAPSULE_NAME`], and passes that capsule here. Because Rust has
//! no stable ABI, this is sound **only when both wheels are built in lockstep**:
//! identical `rustc`, identical `lance-io` / `object_store` source, and
//! identical resolved dependency versions, so the trait object's vtable and the
//! types in `new_backend`'s signature have the same layout on both sides. In
//! Phase I both wheels are built locally from the same branch and toolchain, so
//! the constraint holds; distributing pre-built wheels that must interoperate
//! is deferred (a packaging-phase concern).
//!
//! # Out-of-tree providers via the versioned C interface
//!
//! [`PyStorageRegistry::register_provider`] also accepts any Python object
//! implementing `__lance_object_store_provider__()`, which returns a `PyCapsule`
//! named [`PYTHON_CAPSULE_NAME`] carrying a `lance_io_ffi` provider. That
//! experimental interface uses the target C ABI, so the provider's package does
//! not need to share Lance's Rust dependency versions. Both sides must follow
//! the same interface major version and use compatible target C ABIs. Compiler
//! and platform combinations require validation. Version 1 is read-only.

use std::ffi::CStr;
use std::path::PathBuf;
use std::sync::Arc;

use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyCapsuleMethods};

use lance_io::storage::BackendConfig;
use lance_io::storage::providers::local::FileStoreProvider;
use lance_io::storage::providers::memory::MemoryStoreProvider;
use lance_io::storage::{StorageParams, StorageProvider, StorageRegistry};
use lance_io_ffi::abi::{FfiProvider, PYTHON_CAPSULE_NAME, PYTHON_PROTOCOL_METHOD};
use lance_io_ffi::export::{ExportProvider, ExportStore, ExportedProvider, OpenStoreRequest};
use lance_io_ffi::host::ForeignProvider;

/// Name that every capsule passed to [`PyStorageProvider::from_capsule`]
/// must carry. External wheels create their capsule with this exact name so a
/// capsule holding some unrelated pointer cannot be mistaken for a provider.
/// The version rejects mismatched releases before dereferencing a Rust trait
/// object. Matching versions still require lockstep builds of both wheels.
pub const PROVIDER_CAPSULE_NAME: &CStr = match CStr::from_bytes_with_nul(
    concat!("lance_storage_provider.v", env!("CARGO_PKG_VERSION"), "\0").as_bytes(),
) {
    Ok(name) => name,
    Err(_) => panic!("invalid provider capsule name"),
};

/// Bridge between a Python object and the Rust `StorageProvider` trait.
///
/// For the memory variant we short-circuit to a real Rust provider so the
/// smoke test can prove the scheme-dispatch plumbing works. For the Python
/// callable variant we hold a `Py<PyAny>` and (in a follow-up) will call
/// `new_store(base_path, storage_options)` on it via the GIL.
#[derive(Debug)]
enum PyProviderBridge {
    /// Built-in `MemoryStoreProvider`, wrapped directly.
    Memory(MemoryStoreProvider),
    /// A Python object implementing the `new_store(base_path, storage_options)`
    /// protocol. Not yet dispatchable end-to-end (see module docstring).
    ///
    /// The wrapped `Py<PyAny>` is intentionally held even though we do not
    /// invoke it yet: keeping the Python object alive here means once the
    /// bridge lands, we can dispatch without changing the enum shape.
    #[allow(dead_code)]
    PyCallable(Py<PyAny>),
}

#[async_trait::async_trait]
impl StorageProvider for PyProviderBridge {
    async fn new_backend(
        &self,
        base_path: url::Url,
        params: &StorageParams,
    ) -> lance_core::Result<BackendConfig> {
        match self {
            Self::Memory(inner) => inner.new_backend(base_path, params).await,
            Self::PyCallable(_) => Err(lance_core::Error::not_supported(
                "PyStorageProvider: the Python-callable bridge is not yet \
                 implemented. Use PyStorageProvider.memory() for the current cut.",
            )),
        }
    }
}

/// Python-facing wrapper around `Arc<dyn StorageProvider>`.
///
/// There are three ways to construct one from Python, ordered here by how
/// complete they are today:
///
/// 1. `_StorageProvider.from_capsule(capsule)` — **fully dispatches.**
///    Adopt an `Arc<dyn StorageProvider>` built by a separate,
///    ABI-compatible wheel and handed over in a `PyCapsule`. `new_backend` then
///    calls that provider's own Rust implementation directly — the
///    `PyProviderBridge` below is not involved. This is how an out-of-tree Rust
///    provider (e.g. an on-node NVMe cache) plugs in without living in the
///    Lance source tree; see the module docs for the `PyCapsule` handoff and
///    its ABI-lockstep build requirement.
/// 2. `_StorageProvider.memory()` — **fully dispatches.** Wrap the built-in
///    `MemoryStoreProvider`; registrable under any scheme and functional for
///    read/write. Primarily a test/reference vehicle.
/// 3. `_StorageProvider(py_obj)` — **stub; does not dispatch yet.** Hold a
///    Python object implementing `new_store(base_path, storage_options)`.
///    Registration succeeds, but dispatch raises `not_supported`: the full
///    Python-to-Rust `Storage` bridge (calling back into Python from
///    `new_backend` under the GIL) is a follow-up.
#[pyclass(name = "_StorageProvider", module = "_lib", from_py_object)]
#[derive(Clone)]
pub struct PyStorageProvider {
    pub(crate) inner: Arc<dyn StorageProvider>,
}

#[pymethods]
impl PyStorageProvider {
    /// Wrap a Python object implementing the `new_store(base_path, storage_options)`
    /// protocol. Registration will succeed, but scheme-dispatch will raise until
    /// the full Python-to-Rust `Storage` bridge is implemented.
    #[new]
    fn new(py_object: Py<PyAny>) -> Self {
        Self {
            inner: Arc::new(PyProviderBridge::PyCallable(py_object)),
        }
    }

    /// Return a provider backed by the built-in `MemoryStoreProvider`. Every
    /// call to `new_backend` allocates a fresh in-memory backend.
    /// the enclosing `StorageRegistry` caches the resulting `Storage`
    /// so writers and readers using the same scheme share storage as long as
    /// something holds a strong reference.
    #[staticmethod]
    fn memory() -> Self {
        Self {
            inner: Arc::new(PyProviderBridge::Memory(MemoryStoreProvider)),
        }
    }

    /// Adopt an `Arc<dyn StorageProvider>` carried in a `PyCapsule` created
    /// by a separate wheel. The capsule must be named [`PROVIDER_CAPSULE_NAME`]
    /// and hold exactly an `Arc<dyn StorageProvider>`.
    ///
    /// See the module docstring for the ABI-lockstep requirement: the calling
    /// wheel must be built against the identical `lance-io` / `object_store`
    /// source and toolchain as this one.
    #[staticmethod]
    fn from_capsule(capsule: &Bound<'_, PyCapsule>) -> PyResult<Self> {
        // `pointer_checked(Some(name))` asks CPython for the pointer *and*
        // requires the capsule to carry exactly this name and a non-null
        // pointer, so a foreign or misnamed capsule is rejected here rather
        // than dereferenced. (Passing `None` asks for a *nameless* capsule and
        // would reject every correctly-named one.)
        let ptr = capsule
            .pointer_checked(Some(PROVIDER_CAPSULE_NAME))
            .map_err(|e| {
                PyValueError::new_err(format!(
                    "expected a PyCapsule named {:?}: {e}",
                    PROVIDER_CAPSULE_NAME.to_string_lossy(),
                ))
            })?;

        // SAFETY: by the capsule-name contract above, the capsule carries an
        // `Arc<dyn StorageProvider>` built against the identical lance-io /
        // object_store types (same source, rustc, and resolved dependency
        // versions). We dereference only long enough to clone the `Arc`
        // (bumping the strong count); the capsule keeps its own reference and
        // its destructor drops that on GC.
        let provider = unsafe { ptr.cast::<Arc<dyn StorageProvider>>().as_ref() };
        Ok(Self {
            inner: provider.clone(),
        })
    }

    /// Test/reference producer: wrap the built-in memory provider in a
    /// `PyCapsule` named [`PROVIDER_CAPSULE_NAME`], mirroring what an external,
    /// ABI-compatible wheel emits. Lets `from_capsule` be exercised end to end
    /// from Python without a second wheel in the tree.
    #[staticmethod]
    fn _memory_capsule(py: Python<'_>) -> PyResult<Bound<'_, PyCapsule>> {
        let provider: Arc<dyn StorageProvider> =
            Arc::new(PyProviderBridge::Memory(MemoryStoreProvider));
        PyCapsule::new_with_value(py, provider, PROVIDER_CAPSULE_NAME)
    }

    /// Test/reference producer for the versioned C interface: a `PyCapsule`
    /// named [`PYTHON_CAPSULE_NAME`] carrying a provider that serves the local
    /// directory `root`, as a separately built package returns it from
    /// `__lance_object_store_provider__()`.
    #[staticmethod]
    fn _local_directory_capsule(py: Python<'_>, root: PathBuf) -> PyResult<Bound<'_, PyCapsule>> {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .map_err(|e| PyRuntimeError::new_err(format!("cannot start a runtime: {e}")))?;
        let provider = ExportedProvider::new("local-directory", LocalDirectory(root), runtime)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        PyCapsule::new_with_value(py, provider, PYTHON_CAPSULE_NAME)
    }

    fn __repr__(&self) -> String {
        format!("_StorageProvider({:?})", self.inner)
    }
}

/// Serves a local directory through the versioned C interface.
#[derive(Debug)]
struct LocalDirectory(PathBuf);

#[async_trait::async_trait]
impl ExportProvider for LocalDirectory {
    async fn open_store(&self, _request: OpenStoreRequest) -> object_store::Result<ExportStore> {
        let store = object_store::local::LocalFileSystem::new_with_prefix(&self.0)?;
        Ok(ExportStore::new(Arc::new(store)))
    }
}

/// The provider `provider` stands for: an `_StorageProvider`, or an object
/// implementing the versioned C interface through `__lance_object_store_provider__()`.
fn provider_from_py(provider: &Bound<'_, PyAny>) -> PyResult<Arc<dyn StorageProvider>> {
    if let Ok(provider) = provider.extract::<PyStorageProvider>() {
        return Ok(provider.inner);
    }
    if !provider.hasattr(PYTHON_PROTOCOL_METHOD)? {
        return Err(PyTypeError::new_err(format!(
            "provider must be an _StorageProvider or implement {PYTHON_PROTOCOL_METHOD}()"
        )));
    }
    let capsule = provider.call_method0(PYTHON_PROTOCOL_METHOD)?;
    let capsule = capsule.cast::<PyCapsule>().map_err(|_| {
        PyTypeError::new_err(format!(
            "{PYTHON_PROTOCOL_METHOD}() must return a PyCapsule named {:?}",
            PYTHON_CAPSULE_NAME.to_string_lossy(),
        ))
    })?;
    // The name carries the interface major version, so a provider of another
    // major version is refused here, before its pointer is read.
    let pointer = capsule
        .pointer_checked(Some(PYTHON_CAPSULE_NAME))
        .map_err(|e| {
            PyValueError::new_err(format!(
                "{PYTHON_PROTOCOL_METHOD}() must return a PyCapsule named {:?}: {e}",
                PYTHON_CAPSULE_NAME.to_string_lossy(),
            ))
        })?;
    // SAFETY: a capsule with this name points to a provider of this interface
    // major version that stays valid while the capsule is alive. The import adds
    // a reference of its own, so the capsule may be collected afterwards.
    let provider = unsafe { ForeignProvider::import(pointer.as_ptr().cast::<FfiProvider>()) }
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(Arc::new(provider))
}

/// Python-facing wrapper around `Arc<StorageRegistry>`.
///
/// A new registry includes the default schemes (memory, file, and the cloud
/// providers enabled at build time). Use `register_provider` to add or
/// override a scheme.
///
/// Pass an instance as the `store_registry` argument of `Session(...)` to
/// make its schemes visible to `lance.dataset(uri, session=...)` and
/// `lance.write_dataset(..., uri, session=...)`. Python code uses it as
/// `lance.StorageRegistry`.
///
/// Parameters
/// ----------
/// enable_direct_io : bool, default False
///     Register ``file+direct://`` for local reads on Linux. Only URIs with
///     this scheme request ``O_DIRECT``, bypassing the OS page cache. Plain
///     paths, ``file://`` reads and writes remain buffered. If the filesystem
///     reports direct I/O is unsupported, Lance logs a warning once and
///     falls back to buffered reads. Enabling this on other platforms raises
///     ``NotImplementedError``.
///
/// Examples
/// --------
/// ```python
/// import lance
///
/// registry = lance.StorageRegistry(enable_direct_io=True)
/// session = lance.Session(store_registry=registry)
/// ds = lance.dataset("file+direct:///mnt/data/frames.lance", session=session)
/// ```
#[pyclass(name = "_StorageRegistry", module = "_lib", from_py_object)]
#[derive(Clone)]
pub struct PyStorageRegistry {
    pub(crate) inner: Arc<StorageRegistry>,
}

#[pymethods]
impl PyStorageRegistry {
    /// Create a new registry pre-populated with the built-in schemes.
    #[new]
    #[pyo3(signature = (*, enable_direct_io=false))]
    fn new(enable_direct_io: bool) -> PyResult<Self> {
        let registry = StorageRegistry::default();
        if enable_direct_io {
            if !cfg!(target_os = "linux") {
                return Err(PyNotImplementedError::new_err(
                    "enable_direct_io=True requires Linux",
                ));
            }
            registry.insert("file+direct", Arc::new(FileStoreProvider));
        }
        Ok(Self {
            inner: Arc::new(registry),
        })
    }

    /// Register a provider under a scheme. Idempotent: registering the same
    /// scheme again replaces the previous provider. Registering under a
    /// built-in scheme (e.g. `"memory"`) overrides that built-in.
    ///
    /// `provider` is an `_StorageProvider`, or any object implementing
    /// `__lance_object_store_provider__()` (see the module docs).
    ///
    /// For such an object, registration calls the protocol method once and
    /// keeps its own reference to the provider, so the capsule and the object
    /// may be dropped afterwards. The same capsule may be registered on several
    /// registries; each registration holds its own reference, and all of them
    /// share one provider instance. Version 1 of the interface is read-only.
    fn register_provider(&self, scheme: &str, provider: &Bound<'_, PyAny>) -> PyResult<()> {
        if scheme.is_empty() {
            return Err(PyValueError::new_err("scheme must be a non-empty string"));
        }
        self.inner.insert(scheme, provider_from_py(provider)?);
        Ok(())
    }

    fn __repr__(&self) -> String {
        let stats = self.inner.stats();
        format!(
            "_StorageRegistry(active_stores={}, hits={}, misses={})",
            stats.active_stores, stats.hits, stats.misses,
        )
    }
}
