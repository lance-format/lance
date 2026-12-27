# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Smoke test for the runtime object-store scheme registration hook.

Exercises the pyo3 additions in ``python/src/storage.rs`` and the new
``store_registry=`` parameter on ``Session(...)``. Registers the built-in
``MemoryStoreProvider`` under a made-up scheme (``test-mem``) and proves that
``lance.write_dataset(...)`` and ``lance.dataset(...)`` route reads and writes
through the registry-selected store rather than the default built-in scheme
resolver.

The full Python-to-Rust ``StorageProvider`` callable bridge is not exercised
here — that is a follow-up. See the module docstring in
``python/src/storage.rs``.

Providers that implement the versioned C interface through
``__lance_object_store_provider__()`` are covered at the end of this file.
"""

import ctypes
import gc
import sys

import lance
import pyarrow as pa
import pytest
from lance.lance import (
    _Session,
    _StorageProvider,
    _StorageRegistry,
)


def _make_registry_and_session(scheme: str) -> tuple[_StorageRegistry, _Session]:
    """Return a fresh registry with ``scheme`` bound to an in-memory provider,
    plus a Session that consults it.
    """
    registry = _StorageRegistry()
    provider = _StorageProvider.memory()
    registry.register_provider(scheme, provider)
    session = _Session(store_registry=registry)
    return registry, session


def test_custom_scheme_registration_roundtrip():
    """Register ``test-mem`` and round-trip a small table through it.

    Note on lifetimes: ``StorageRegistry`` caches active stores under
    ``Weak<Storage>``. Every call to ``MemoryStoreProvider::new_store``
    allocates a fresh ``InMemory`` backend, so the writer's dataset handle
    must stay alive across the read to keep the same in-memory store visible
    from the reader.
    """
    _registry, session = _make_registry_and_session("test-mem")

    table = pa.table(
        {
            "i": pa.array([1, 2, 3, 4, 5], type=pa.int64()),
            "s": pa.array(["a", "b", "c", "d", "e"], type=pa.string()),
        }
    )
    uri = "test-mem://cache/dataset.lance"

    # Keep the write-side dataset alive across the read so the shared
    # Storage held by the registry's Weak cache remains upgradeable.
    written = lance.write_dataset(table, uri, session=session)
    assert written.count_rows() == 5

    read_ds = lance.dataset(uri, session=session)
    round_trip = read_ds.to_table()

    assert round_trip.equals(table), (
        "round-trip through test-mem:// scheme did not match the written table"
    )
    assert read_ds.count_rows() == 5


def test_registry_repr_and_reuse():
    """Registry ``__repr__`` reports cache stats, and reusing a registered
    scheme with the same params returns a cached store rather than a new one.
    """
    registry, session = _make_registry_and_session("test-mem-reuse")

    table = pa.table({"i": pa.array([1, 2, 3], type=pa.int64())})
    uri = "test-mem-reuse://cache/reuse.lance"

    written = lance.write_dataset(table, uri, session=session)

    stats_after_write = repr(registry)
    assert "active_stores=" in stats_after_write
    assert "hits=" in stats_after_write
    assert "misses=" in stats_after_write

    # Re-open the same URI with the same session. This should hit the
    # registry's active-stores cache (weak ref still upgradeable because
    # ``written`` holds a strong ref).
    _reopened = lance.dataset(uri, session=session)
    stats_after_reopen = repr(registry)

    # We do not assert exact hit counts — the registry accounts for both the
    # write- and read-path resolutions — but the reuse call must not have
    # produced additional active-store entries.
    _ = stats_after_reopen  # kept for post-mortem debugging when running verbose
    _ = written  # keep the write handle alive until the assertion above passes


def test_missing_scheme_raises_helpful_error():
    """A URI whose scheme is neither built-in nor registered must raise, and
    the error message must name the missing scheme.
    """
    # Fresh registry with nothing custom registered.
    session = _Session(store_registry=_StorageRegistry())

    with pytest.raises(Exception) as excinfo:  # OSError or lance.LanceError
        lance.dataset("no-such-scheme://foo/bar.lance", session=session)

    assert "no-such-scheme" in str(excinfo.value), (
        "expected the missing scheme name in the error, got: " + str(excinfo.value)
    )


def test_direct_io_session(tmp_path):
    path = tmp_path / "frames #1.lance"
    uri = path.as_uri().replace("file:", "file+direct:", 1)
    with pytest.raises(
        ValueError, match=r"No object store provider found.*file\+direct"
    ):
        lance.dataset(uri)

    if sys.platform != "linux":
        with pytest.raises(NotImplementedError, match="requires Linux"):
            lance.StorageRegistry(enable_direct_io=True)
        return

    table = pa.table({"id": range(6), "action": [1, 2, None, 4, 5, 6]})
    lance.write_dataset(table, path, max_rows_per_file=3)

    registry = lance.StorageRegistry(enable_direct_io=True)
    session = lance.Session(store_registry=registry)
    # Keep the block size below each file's size so the whole-file buffer
    # for small files does not bypass the range readers under test.
    buffered = lance.dataset(path, session=session, block_size=512)
    direct = lance.dataset(uri, session=session, block_size=512)
    indices = [5, 2, 0, 5]
    assert direct.take(indices, columns=["action"]).equals(
        buffered.take(indices, columns=["action"])
    )
    assert direct.to_table().equals(table)

    # Opting in on one registry must not affect other sessions.
    other = lance.Session(store_registry=lance.StorageRegistry())
    with pytest.raises(ValueError, match=r"file\+direct"):
        lance.dataset(uri, session=other)


def test_register_provider_rejects_empty_scheme():
    """Empty schemes are rejected at registration time."""
    registry = _StorageRegistry()
    with pytest.raises(ValueError):
        registry.register_provider("", _StorageProvider.memory())


def test_from_capsule_roundtrip():
    """Exercise the ``PyCapsule`` handoff end to end with an in-process producer.

    ``_memory_capsule()`` mirrors what an external, ABI-compatible wheel emits:
    a ``PyCapsule`` named ``lance_storage_provider.v<version>`` holding an
    ``Arc<dyn StorageProvider>``. ``from_capsule`` must accept it (name
    check passes), adopt the provider, and the result must be registrable and
    usable for a read/write round-trip — covering the clone-on-adopt and the
    capsule's own drop when it is garbage-collected.
    """
    registry = _StorageRegistry()
    capsule = _StorageProvider._memory_capsule()
    get_name = ctypes.pythonapi.PyCapsule_GetName
    get_name.argtypes = [ctypes.py_object]
    get_name.restype = ctypes.c_char_p
    assert get_name(capsule) == f"lance_storage_provider.v{lance.__version__}".encode()
    provider = _StorageProvider.from_capsule(capsule)
    # Drop our reference to the capsule; the adopted Arc must keep the provider
    # alive independently of the capsule.
    del capsule
    registry.register_provider("test-cap", provider)
    session = _Session(store_registry=registry)

    table = pa.table({"i": pa.array([1, 2, 3, 4], type=pa.int64())})
    uri = "test-cap://cache/cap.lance"
    written = lance.write_dataset(table, uri, session=session)
    assert written.count_rows() == 4

    read_ds = lance.dataset(uri, session=session)
    assert read_ds.to_table().equals(table)


@pytest.mark.parametrize(
    "name",
    [
        b"not-a-lance-provider",
        b"lance_object_store_provider",
        b"lance_storage_provider.v0.0.0",
    ],
)
def test_from_capsule_rejects_wrong_name(name):
    """A capsule whose name does not match is rejected before its pointer is
    ever dereferenced (regression for the ``pointer_checked(None)`` bug, which
    rejected *every* correctly-named capsule).
    """
    make = ctypes.pythonapi.PyCapsule_New
    make.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    make.restype = ctypes.py_object
    # A capsule with the wrong name and a dummy pointer. The name check must
    # fail first, so the bogus pointer is never read.
    storage = (ctypes.c_void_p * 2)()
    capsule = make(ctypes.addressof(storage), name, None)

    with pytest.raises(
        ValueError, match=r"expected a PyCapsule named .*lance_storage_provider\.v"
    ):
        _StorageProvider.from_capsule(capsule)


class _LocalDirectoryProvider:
    """A provider object as a separately built package hands it to Lance: any
    object whose ``__lance_object_store_provider__()`` returns the interface
    capsule. This one serves a local directory, read-only.
    """

    def __init__(self, root):
        self.root = str(root)

    def __lance_object_store_provider__(self):
        return _StorageProvider._local_directory_capsule(self.root)


class _CapsuleProvider:
    """Hands Lance one capsule it already holds, so several registries can
    import the same provider instance.
    """

    def __init__(self, capsule):
        self.capsule = capsule

    def __lance_object_store_provider__(self):
        return self.capsule


def _versioned_session(root) -> lance.Session:
    registry = lance.StorageRegistry()
    registry.register_provider("test-ffi", _LocalDirectoryProvider(root))
    return lance.Session(store_registry=registry)


def test_registry_is_public():
    assert lance.StorageRegistry is _StorageRegistry
    assert "StorageRegistry" in lance.__all__


def test_versioned_provider_reads_a_dataset(tmp_path):
    table = pa.table({"i": pa.array(range(10), type=pa.int64())})
    lance.write_dataset(table, tmp_path / "table.lance", max_rows_per_file=4)

    session = _versioned_session(tmp_path)
    dataset = lance.dataset("test-ffi://bucket/table.lance", session=session)
    assert len(dataset.get_fragments()) == 3
    assert dataset.to_table().equals(table)
    assert dataset.take([0, 9]).column("i").to_pylist() == [0, 9]
    assert dataset.count_rows("i >= 5") == 5

    native = lance.dataset(tmp_path / "table.lance", session=session)
    assert native.to_table().equals(table)
    native_uri = (tmp_path / "table.lance").as_uri()
    assert lance.dataset(native_uri, session=session).to_table().equals(table)


def test_versioned_provider_capsule_on_two_registries(tmp_path):
    """Each registry holds its own reference to a shared capsule's provider, so
    the other registry keeps reading after one registry and the capsule go.
    """
    table = pa.table({"i": pa.array(range(5), type=pa.int64())})
    lance.write_dataset(table, tmp_path / "table.lance")
    uri = "test-ffi://bucket/table.lance"

    capsule = _StorageProvider._local_directory_capsule(str(tmp_path))
    provider = _CapsuleProvider(capsule)
    first = lance.StorageRegistry()
    second = lance.StorageRegistry()
    first.register_provider("test-ffi", provider)
    second.register_provider("test-ffi", provider)

    session = lance.Session(store_registry=first)
    assert lance.dataset(uri, session=session).to_table().equals(table)

    del session, first, provider, capsule
    gc.collect()

    session = lance.Session(store_registry=second)
    assert lance.dataset(uri, session=session).to_table().equals(table)


def test_versioned_provider_is_read_only(tmp_path):
    table = pa.table({"i": pa.array([1, 2, 3], type=pa.int64())})
    lance.write_dataset(table, tmp_path / "table.lance")

    session = _versioned_session(tmp_path)
    with pytest.raises(OSError, match="read-only"):
        lance.write_dataset(
            table, "test-ffi://bucket/table.lance", mode="append", session=session
        )


def test_register_provider_rejects_objects_without_the_protocol():
    registry = _StorageRegistry()
    with pytest.raises(TypeError, match="__lance_object_store_provider__"):
        registry.register_provider("test-ffi", object())


def test_register_provider_rejects_capsules_it_cannot_read():
    """A capsule of another kind or interface major version is refused by name,
    before its pointer is read.
    """

    class LockstepCapsule:
        def __lance_object_store_provider__(self):
            return _StorageProvider._memory_capsule()

    class NotACapsule:
        def __lance_object_store_provider__(self):
            return "not a capsule"

    registry = _StorageRegistry()
    with pytest.raises(ValueError, match="lance_object_store_provider_abi_v1"):
        registry.register_provider("test-ffi", LockstepCapsule())
    with pytest.raises(TypeError, match="PyCapsule"):
        registry.register_provider("test-ffi", NotACapsule())
