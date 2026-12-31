# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""
Vector index compatibility tests for Lance.

Tests that vector indices (IVF_PQ, etc.) created with one version of Lance
can be read and written by other versions.
"""

import os
import shutil
from pathlib import Path

import lance
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from packaging.version import Version

from .compat_decorator import (
    UpgradeDowngradeTest,
    compat_test,
)

# Shared with the scalar cases rather than duplicated: the writer capability
# gate and the fenced-write assertion are properties of the row-address
# migration, not of any one index type.
from .test_scalar_indices import (
    _assert_row_address_writes_fenced,
    _writer_supports_row_address_indices,
)
from .util import safe_data_storage_version


@compat_test(min_version="0.30.0")
class PqVectorIndex(UpgradeDowngradeTest):
    """Test PQ (Product Quantization) vector index compatibility."""

    def __init__(self, path: Path):
        self.path = path

    def create(self):
        """Create dataset with PQ vector index."""
        shutil.rmtree(self.path, ignore_errors=True)
        ndims = 32
        nvecs = 512

        data = pa.table(
            {
                "id": pa.array(range(nvecs)),
                "vec": pa.FixedSizeListArray.from_arrays(
                    pc.random(ndims * nvecs).cast(pa.float32()), ndims
                ),
            }
        )

        dataset = lance.write_dataset(
            data,
            self.path,
            data_storage_version=safe_data_storage_version(self.compat_version),
        )
        dataset.create_index(
            "vec",
            "IVF_PQ",
            num_partitions=1,
            num_sub_vectors=4,
        )

    def check_read(self):
        """Verify PQ index can be queried."""
        ds = lance.dataset(self.path)
        # Query with random vector
        q = pc.random(32).cast(pa.float32())
        result = ds.to_table(
            nearest={
                "q": q,
                "k": 4,
                "column": "vec",
            }
        )
        assert result.num_rows == 4

        if hasattr(ds, "describe_indices"):
            indices = ds.describe_indices()
            assert len(indices) >= 1
            name = indices[0].name
        elif Version(self.compat_version) >= Version("0.39.0"):
            indices = ds.list_indices()
            assert len(indices) >= 1
            name = indices[0]["name"]
        else:
            return

        stats = ds.stats.index_stats(name)
        assert stats["num_indexed_rows"] > 0

    def check_write(self):
        """Verify can insert vectors and rebuild index."""
        ds = lance.dataset(self.path)
        # Add new vectors
        data = pa.table(
            {
                "id": pa.array([1000]),
                "vec": pa.FixedSizeListArray.from_arrays(
                    pc.random(32).cast(pa.float32()), 32
                ),
            }
        )
        ds.insert(data)
        ds.optimize.optimize_indices()
        ds.optimize.compact_files()


@compat_test(min_version="0.39.0")
class HnswPqVectorIndex(UpgradeDowngradeTest):
    """Test IVF_HNSW_PQ vector index compatibility.

    Note: Only tests versions >= 0.39.0 because earlier versions don't support
    remapping for IVF_HNSW_PQ indices, which is required for optimize operations.
    """

    def __init__(self, path: Path):
        self.path = path

    def create(self):
        """Create dataset with IVF_HNSW_PQ vector index."""
        shutil.rmtree(self.path, ignore_errors=True)
        ndims = 32
        nvecs = 512

        data = pa.table(
            {
                "id": pa.array(range(nvecs)),
                "vec": pa.FixedSizeListArray.from_arrays(
                    pc.random(ndims * nvecs).cast(pa.float32()), ndims
                ),
            }
        )

        dataset = lance.write_dataset(
            data,
            self.path,
            data_storage_version=safe_data_storage_version(self.compat_version),
        )
        dataset.create_index(
            "vec",
            "IVF_HNSW_PQ",
            num_partitions=4,
            num_sub_vectors=4,
        )

    def check_read(self):
        """Verify IVF_HNSW_PQ index can be queried."""
        ds = lance.dataset(self.path)
        # Query with random vector
        q = pc.random(32).cast(pa.float32())
        result = ds.to_table(
            nearest={
                "q": q,
                "k": 4,
                "column": "vec",
            }
        )
        assert result.num_rows == 4

        if hasattr(ds, "describe_indices"):
            indices = ds.describe_indices()
            assert len(indices) >= 1
            name = indices[0].name
        else:
            indices = ds.list_indices()
            assert len(indices) >= 1
            name = indices[0]["name"]

        stats = ds.stats.index_stats(name)
        assert stats["num_indexed_rows"] > 0

    def check_write(self):
        """Verify can insert vectors and rebuild index."""
        ds = lance.dataset(self.path)
        # Add new vectors
        data = pa.table(
            {
                "id": pa.array([1000]),
                "vec": pa.FixedSizeListArray.from_arrays(
                    pc.random(32).cast(pa.float32()), 32
                ),
            }
        )
        ds.insert(data)
        ds.optimize.optimize_indices()
        ds.optimize.compact_files()


@compat_test(min_version="0.39.0")
class HnswSqVectorIndex(UpgradeDowngradeTest):
    """Test IVF_HNSW_SQ vector index compatibility.

    Note: Only tests versions >= 0.39.0 because earlier versions don't support
    remapping for IVF_HNSW_SQ indices, which is required for optimize operations.
    """

    def __init__(self, path: Path):
        self.path = path

    def create(self):
        """Create dataset with IVF_HNSW_SQ vector index."""
        shutil.rmtree(self.path, ignore_errors=True)
        ndims = 32
        nvecs = 512

        data = pa.table(
            {
                "id": pa.array(range(nvecs)),
                "vec": pa.FixedSizeListArray.from_arrays(
                    pc.random(ndims * nvecs).cast(pa.float32()), ndims
                ),
            }
        )

        dataset = lance.write_dataset(
            data,
            self.path,
            data_storage_version=safe_data_storage_version(self.compat_version),
        )
        dataset.create_index(
            "vec",
            "IVF_HNSW_SQ",
            num_partitions=4,
            num_sub_vectors=4,
        )

    def check_read(self):
        """Verify IVF_HNSW_SQ index can be queried."""
        ds = lance.dataset(self.path)
        # Query with random vector
        q = pc.random(32).cast(pa.float32())
        result = ds.to_table(
            nearest={
                "q": q,
                "k": 4,
                "column": "vec",
            }
        )
        assert result.num_rows == 4

        if hasattr(ds, "describe_indices"):
            indices = ds.describe_indices()
            assert len(indices) >= 1
            name = indices[0].name
        else:
            indices = ds.list_indices()
            assert len(indices) >= 1
            name = indices[0]["name"]

        stats = ds.stats.index_stats(name)
        assert stats["num_indexed_rows"] > 0

    def check_write(self):
        """Verify can insert vectors and rebuild index."""
        ds = lance.dataset(self.path)
        # Add new vectors
        data = pa.table(
            {
                "id": pa.array([1000]),
                "vec": pa.FixedSizeListArray.from_arrays(
                    pc.random(32).cast(pa.float32()), 32
                ),
            }
        )
        ds.insert(data)
        ds.optimize.optimize_indices()
        ds.optimize.compact_files()


@compat_test(min_version="4.0.0")
class IvfRqVectorIndex(UpgradeDowngradeTest):
    """Test IVF_RQ vector index compatibility with V2 files."""

    def __init__(self, path: Path):
        self.path = path

    def current_env(self, method_name: str):
        if method_name == "check_read":
            return {"LANCE_COMPAT_CURRENT_RUNTIME": "1"}
        return {}

    def skip_read_after_current_write(self, version: str) -> bool:
        # Newly written IVF_RQ indexes carry raw-query estimator metadata and
        # split-code schema that older runtimes cannot query or optimize safely.
        # The upgrade_downgrade variant still covers old 1-bit residual-query
        # indexes being read and rewritten by the current runtime.
        return True

    def skip_write_after_current_write(self, version: str) -> bool:
        return True

    def create(self):
        """Create dataset with IVF_RQ vector index."""
        shutil.rmtree(self.path, ignore_errors=True)
        ndims = 32
        nvecs = 512

        data = pa.table(
            {
                "id": pa.array(range(nvecs)),
                "vec": pa.FixedSizeListArray.from_arrays(
                    pc.random(ndims * nvecs).cast(pa.float32()), ndims
                ),
            }
        )

        dataset = lance.write_dataset(
            data,
            self.path,
            data_storage_version=safe_data_storage_version(self.compat_version),
        )
        dataset.create_index(
            "vec",
            "IVF_RQ",
            num_partitions=4,
            num_bits=1,
        )

    def check_read(self):
        """Verify vector query can run (indexed or brute-force fallback)."""
        ds = lance.dataset(self.path)
        q = np.random.random(32).astype(np.float32)
        result = ds.to_table(
            nearest={
                "q": q,
                "k": 4,
                "column": "vec",
            }
        )
        assert result.num_rows == 4

        if hasattr(ds, "describe_indices"):
            indices = ds.describe_indices()
            assert len(indices) >= 1
            name = indices[0].name
        else:
            indices = ds.list_indices()
            assert len(indices) >= 1
            name = indices[0].name

        stats = ds.stats.index_stats(name)
        assert stats["num_indexed_rows"] > 0
        if os.environ.get("LANCE_COMPAT_CURRENT_RUNTIME") == "1":
            # Old 1-bit IVF_RQ indexes do not have split ex-code columns.
            # The successful query above verifies the current reader does not
            # require them.
            sub_index = stats["indices"][0]["sub_index"]
            assert sub_index["num_bits"] == 1

    def check_write(self):
        """Verify can insert vectors and run optimize workflows."""
        ds = lance.dataset(self.path)
        data = pa.table(
            {
                "id": pa.array([1000]),
                "vec": pa.FixedSizeListArray.from_arrays(
                    pc.random(32).cast(pa.float32()), 32
                ),
            }
        )
        ds.insert(data)
        ds.optimize.optimize_indices()
        ds.optimize.compact_files()


@compat_test(min_version="4.0.0")
class IvfHnswRqVectorIndex(UpgradeDowngradeTest):
    """Verify indexed search from 15.0.0 and exact fallback in earlier releases."""

    def __init__(self, path: Path):
        self.path = path

    def _release_supports_index(self) -> bool:
        return Version(self.compat_version) >= Version("15.0.0")

    def create(self):
        shutil.rmtree(self.path, ignore_errors=True)
        vecs = pc.random(32 * 512, initializer=7).cast(pa.float32())
        data = pa.table(
            {
                "id": pa.array(range(512)),
                "vec": pa.FixedSizeListArray.from_arrays(vecs, 32),
            }
        )
        dataset = lance.write_dataset(
            data,
            self.path,
            data_storage_version=safe_data_storage_version(self.compat_version),
        )
        if not self._running_in_old_venv or self._release_supports_index():
            dataset.create_index("vec", "IVF_HNSW_RQ", num_partitions=1, num_bits=5)

    def check_read(self):
        ds = lance.dataset(self.path)
        # The current reader sees the fixture created by the stable release.
        # Pre-15.0.0 readers also fall back on current-created fixtures.
        expect_index = self._release_supports_index()
        ann_markers = ("ANNSubIndex", "ANNIvfPartition")
        queries = np.random.default_rng(7).random((8, 32), dtype=np.float32)
        k = 4
        recalls = []
        for query in queries:
            nearest = {"q": query, "k": k, "column": "vec"}
            columns = ["id", "_distance"]
            scanner = ds.scanner(nearest=nearest, columns=columns)
            exact = ds.scanner(nearest={**nearest, "use_index": False}, columns=columns)
            plan = scanner.explain_plan()
            exact_plan = exact.explain_plan()
            assert any(marker in plan for marker in ann_markers) == expect_index, plan
            assert not any(marker in exact_plan for marker in ann_markers), exact_plan

            ids = scanner.to_table()["id"].to_pylist()
            exact_ids = exact.to_table()["id"].to_pylist()
            assert len(ids) == len(set(ids)) == len(exact_ids) == k
            if expect_index:
                recalls.append(len(set(ids).intersection(exact_ids)) / k)
            else:
                assert ids == exact_ids

        if expect_index:
            recall = np.mean(recalls)
            assert recall >= 0.5, f"IVF_HNSW_RQ recall@{k}: {recall:.3f}"


@compat_test(min_version="0.39.0")
class VectorRowAddressDomainIndex(UpgradeDowngradeTest):
    """Test vector index forward/backward compatibility across the
    row-address-domain format change.

    min_version is 0.39.0 for the same reason as the scalar
    `NgramRowAddressDomainIndex`: this test's whole point is an old build
    correctly ignoring an index format version newer than it understands, and
    that mechanism was only introduced in 0.39.0 (#4906).

    Vector was the last builtin index type still in the row-id domain. Every
    subtype now stores each vector's physical row address in the auxiliary
    file's identity column, which moved them all to index_version 4
    (`VECTOR_ROW_ADDR_DOMAIN_VERSION`). This dataset enables stable row ids, so
    the two domains genuinely differ and a reader that predates the change
    must not read one for the other. This test checks the full story:

    - An old-format (row-id domain) vector index is loaded and used correctly
      by the current build.
    - Updating it (inserting rows, then optimizing) with the current build
      keeps both old and new rows queryable. Unlike the scalar types, a
      legacy vector segment is extended in its own domain rather than
      rebuilt: retraining an IVF model is far more expensive than rebuilding
      a scalar index, so new rows are ingested as row ids and the merged
      segment keeps the version it had.
    - Stable readers that do not support the updated index must ignore it and
      answer correctly via a flat KNN scan. Readers from 16.0.0 onward must
      use it. Stable writers without the row-address capability must reject
      inserts and unsafe updates without changing the dataset.

    Without stable row ids the current build keeps stamping each subtype's
    pre-migration version, which the other cases in this file check.
    """

    def __init__(self, path: Path):
        self.path = path

    @property
    def _marker(self) -> Path:
        return self.path.parent / "created_by_row_address_build"

    def _index_is_row_address_domain(self) -> bool:
        """Whether the index on disk stores row addresses.

        A vector index keeps the domain it was created in: unlike every scalar
        type, a legacy row-id-domain segment is extended rather than rebuilt
        (see the class docstring), and the delta appended to it inherits its
        `index_version`. So the build that ran `create` decides this for the
        whole test, and the marker it left is what every later phase reads --
        in whichever venv, without needing an API that release may not have.
        """
        return self._marker.exists()

    def _supports_row_address_index(self) -> bool:
        """Whether the reader running now will use the index on disk.

        A row-id-domain index stays readable by every release that understood
        it when it was created, which is the point of extending it in place.
        Only a row-address index has to be ignored, and only by a release that
        predates it: vector was the last builtin type to move, at
        `VECTOR_ROW_ADDR_DOMAIN_VERSION` (index_version 4) in 16.0.0 -- the
        same release that moved Inverted, and for the same reason (see
        `_reader_supports_inverted_row_address_index` in
        `test_scalar_indices.py`). A 15.x build handles every migrated scalar
        type and still has to ignore this one as a format from the future.
        """
        if not self._index_is_row_address_domain():
            return True
        return not self._running_in_old_venv or Version(self.compat_version) >= Version(
            "16.0.0"
        )

    def create(self):
        """Create a stable-row-id dataset with an IVF_PQ index."""
        shutil.rmtree(self.path, ignore_errors=True)
        ndims = 32
        nvecs = 512
        data = pa.table(
            {
                "idx": pa.array(range(nvecs)),
                "vec": pa.FixedSizeListArray.from_arrays(
                    pc.random(ndims * nvecs).cast(pa.float32()), ndims
                ),
            }
        )
        dataset = lance.write_dataset(
            data,
            self.path,
            max_rows_per_file=100,
            data_storage_version=safe_data_storage_version(self.compat_version),
            enable_stable_row_ids=True,
        )
        # Only a build that has the migration writes a row-address index, and
        # only on a dataset that opts in; an older one writes the row-id domain
        # and the current build preserves it. See
        # `_index_is_row_address_domain`.
        if self._running_in_old_venv:
            self._marker.unlink(missing_ok=True)
        else:
            dataset.update_config({"lance.vector_index.row_addr_domain": "true"})
            self._marker.touch()
        dataset.create_index("vec", "IVF_PQ", num_partitions=2, num_sub_vectors=4)

    def _assert_queryable(self, expect_index_used: bool):
        ds = lance.dataset(self.path)
        q = np.random.random(32).astype(np.float32)
        nearest = {"q": q, "k": 4, "column": "vec"}
        result = ds.to_table(nearest=nearest, columns=["idx"])
        assert result.num_rows == 4

        # Whichever path answers, it must name real rows of the table. An
        # address read as a row id would not resolve to one.
        live = set(ds.to_table(columns=["idx"])["idx"].to_pylist())
        assert set(result["idx"].to_pylist()).issubset(live)

        explain = ds.scanner(nearest=nearest, columns=["idx"]).explain_plan()
        used_index = "ANNSubIndex" in explain
        if expect_index_used:
            assert used_index, f"expected the vector index to be used:\n{explain}"
        else:
            assert not used_index, (
                "an older build must not use a vector index in a format it "
                f"does not understand -- it should fall back to a flat scan:\n{explain}"
            )

    def check_read(self):
        """Use supported index formats and safely ignore too-new ones."""
        self._assert_queryable(expect_index_used=self._supports_row_address_index())

    def check_write(self):
        """Fence old writers; verify current writes and index maintenance."""
        ds = lance.dataset(self.path)
        new_key = ds.count_rows()
        data = pa.table(
            {
                "idx": pa.array([new_key]),
                "vec": pa.FixedSizeListArray.from_arrays(
                    pc.random(32).cast(pa.float32()), 32
                ),
            }
        )
        # Only a row-address index fences an older writer. A row-id-domain one
        # is the format that writer already produced, so it keeps writing.
        if (
            self._running_in_old_venv
            and self._index_is_row_address_domain()
            and not _writer_supports_row_address_indices(self.compat_version)
        ):
            _assert_row_address_writes_fenced(ds, data, self.compat_version)
            return
        try:
            ds.insert(data)
        except OSError as error:
            if (
                not self._running_in_old_venv
                or "cannot be written by this version" not in str(error)
            ):
                raise
            _assert_row_address_writes_fenced(ds, data, self.compat_version)
            return
        # For the current build updating a legacy row-id-domain segment, this
        # merges in that same domain -- see the class docstring.
        ds.optimize.optimize_indices()
        ds.optimize.compact_files()

        # A row count alone would still pass if the update silently left the
        # column unindexed (a flat scan gives the same counts), so also check
        # the index is used wherever this writer can read it.
        self._assert_queryable(expect_index_used=self._supports_row_address_index())
        ds = lance.dataset(self.path)
        assert ds.count_rows() == new_key + 1
