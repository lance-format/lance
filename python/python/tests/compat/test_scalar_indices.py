# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""
Scalar index compatibility tests for Lance.

Tests that scalar indices (BTREE, BITMAP, LABEL_LIST, NGRAM, ZONEMAP,
BLOOMFILTER, JSON, FTS) created with one version of Lance can be read
and written by other versions.
"""

import dataclasses
import json
import os
import shutil
from pathlib import Path

import lance
import pyarrow as pa
import pytest
from packaging.version import Version

from .compat_decorator import (
    UpgradeDowngradeTest,
    compat_test,
    compat_versions,
)
from .util import safe_data_storage_version


def _writer_supports_row_address_indices(compat_version):
    return Version(compat_version) >= Version("15.0.0")


def _reader_supports_inverted_row_address_index(compat_version):
    """Whether this release's reader understands an Inverted index stored in
    the row-address domain.

    BTREE migrated in 14.0.0 and BITMAP/LABEL_LIST/NGRAM in 15.0.0, but
    Inverted was the last builtin scalar type to move, at
    `INVERTED_ROW_ADDR_DOMAIN_VERSION` (index_version 4) in 16.0.0. A 15.x
    build therefore handles every other row-address index and still has to
    ignore this one as a format from the future.
    """
    return Version(compat_version) >= Version("16.0.0")


def _creator_rejects_json_wrapped_row_address_index(compat_version):
    """Whether this release's writer outright rejects creating a JSON-wrapped
    BTREE/BITMAP/LABEL_LIST index on a stable-row-id dataset.

    The 14.x line added a safety guard rejecting that combination, because the
    JSON wrapper could not yet carry its target's own domain through its own
    metadata (see `build_scalar_index` in `rust/lance/src/index/scalar.rs`).
    This guard is lifted starting with the release that ships
    `JsonIndexDetails::target_index_version` (15.0.0), which is otherwise the
    first release whose writer understands row-address-domain JSON indices.
    """
    return Version("14.0.0") <= Version(compat_version) < Version("15.0.0")


def _old_format_fts_kwargs(test):
    """FTS index kwargs that keep the current build on an old index version.

    A new INVERTED index with ASCII folding is written at index_version 5,
    which selects folding that preserves the non-ASCII parts of a
    decomposition and which no released reader supports. Tests about other
    format changes turn folding off, which keeps the old version, so that they
    keep checking what they were written for; their data is ASCII-only, so
    folding would not change it. `AsciiFoldingPolicyFtsIndex` checks the new
    default. Released builds always write an old version, so they get no
    kwargs.
    """
    if test is not None and test._running_in_old_venv:
        return {}
    return {"ascii_folding": False}


def _assert_row_address_writes_fenced(dataset, data, compat_version):
    version = dataset.version
    original = dataset.to_table()
    with pytest.raises(OSError, match="cannot be written by this version"):
        dataset.insert(data)
    # The affected 12.x/13.x updates retain unsupported index metadata and can
    # corrupt its coverage (#10351). The legacy 0.39 update path drops it instead
    # and predates writer capability checks on that path.
    if Version(compat_version) >= Version("12.0.0"):
        with pytest.raises(OSError, match="cannot be written by this version"):
            dataset.update({"idx": "idx + 1000"}, where="idx < 20")

    reopened = lance.dataset(dataset.uri)
    assert reopened.version == version
    assert reopened.to_table().equals(original)


@compat_test(min_version="0.30.0")
class BTreeIndex(UpgradeDowngradeTest):
    """Test BTREE scalar index compatibility (introduced in 0.20.0).

    Started fully working in 0.30.0 with various fixes.
    """

    def __init__(self, path: Path):
        self.path = path

    def create(self):
        """Create dataset with BTREE index."""
        shutil.rmtree(self.path, ignore_errors=True)
        data = pa.table(
            {
                "idx": pa.array(range(1000)),
                "btree": pa.array(range(1000)),
            }
        )
        dataset = lance.write_dataset(
            data,
            self.path,
            max_rows_per_file=100,
            data_storage_version=safe_data_storage_version(self.compat_version),
        )
        dataset.create_scalar_index("btree", "BTREE")

    def check_read(self):
        """Verify BTREE index can be queried."""
        ds = lance.dataset(self.path)
        table = ds.to_table(filter="btree == 7")
        assert table.num_rows == 1
        assert table.column("idx").to_pylist() == [7]

        # Verify index is used -- but only when we can be sure this build
        # recognizes whatever format the index is actually in. BTREE moved to
        # storing row addresses and bumped its on-disk format version (see
        # BTreeRowAddressDomainIndex below); the current build understands
        # both the old and new format, but an older build only understands
        # the old one. In the upgrade/downgrade round trip this same method
        # runs under the older build *after* the current build's check_write
        # has already rebuilt the index in the newer format, so the older
        # build can no longer see it here and must fall back to a full scan
        # -- still correct, just not re-asserted as "indexed" in that case.
        #
        # Checked via _running_in_old_venv, not a lance.__version__ /
        # compat_version comparison: the current build's own version is not a
        # fixed marker distinct from every pinned release (see that flag's
        # docstring on UpgradeDowngradeTest).
        if not self._running_in_old_venv:
            explain = ds.scanner(filter="btree == 7").explain_plan()
            assert "ScalarIndexQuery" in explain or "MaterializeIndex" in explain

    def check_write(self):
        """Verify can insert data and optimize BTREE index."""
        ds = lance.dataset(self.path)
        data = pa.table(
            {
                "idx": pa.array([1000]),
                "btree": pa.array([1000]),
            }
        )
        ds.insert(data)
        ds.optimize.optimize_indices()
        ds.optimize.compact_files()

        # Verify new data is queryable
        table = ds.to_table(filter="btree == 1000")
        assert table.num_rows >= 1


@compat_test(min_version="0.39.0")
class BTreeRowAddressDomainIndex(UpgradeDowngradeTest):
    """Test BTREE forward/backward compatibility across the row-address-domain
    format change.

    min_version is 0.39.0, not the usual 0.36.0, because this test's whole
    point is an old build correctly ignoring an index format version newer
    than it understands -- and that mechanism itself was only introduced in
    0.39.0 (#4906). Before that, an old build doesn't inspect index_version
    at all and will happily misuse a too-new BTREE index.

    BTREE was changed to store physical row addresses (``_rowaddr``) instead
    of row ids, which bumped its on-disk format version. This dataset enables
    stable row ids, so the two domains genuinely differ and updating a
    pre-change segment must rebuild it rather than merge new data into it (a
    merge would otherwise silently combine row ids and row addresses in the
    same column). This test checks the full story:

    - An old-format (row-id domain) BTREE index is loaded and used correctly
      by the current build.
    - Updating it (inserting rows, then optimizing) with the current build
      keeps both old and new rows queryable.
    - Readers released before 14.0.0 must ignore the updated index and
      answer correctly via a full scan. Readers from 14.0.0 onward must
      use it. The writer capability must reject inserts and unsafe updates
      from released writers without changing the dataset.
    """

    def __init__(self, path: Path):
        self.path = path

    def _supports_row_address_index(self) -> bool:
        return not self._running_in_old_venv or Version(self.compat_version) >= Version(
            "14.0.0"
        )

    def create(self):
        """Create a stable-row-id dataset with a BTREE index."""
        shutil.rmtree(self.path, ignore_errors=True)
        data = pa.table(
            {
                "idx": pa.array(range(1000)),
                "btree": pa.array(range(1000)),
            }
        )
        dataset = lance.write_dataset(
            data,
            self.path,
            max_rows_per_file=100,
            data_storage_version=safe_data_storage_version(self.compat_version),
            enable_stable_row_ids=True,
        )
        dataset.create_scalar_index("btree", "BTREE")

    def _assert_queryable(self, expect_index_used: bool):
        ds = lance.dataset(self.path)
        table = ds.to_table(filter="btree == 7")
        assert table.num_rows == 1
        assert table.column("idx").to_pylist() == [7]

        explain = ds.scanner(filter="btree == 7").explain_plan()
        used_index = "ScalarIndexQuery" in explain or "MaterializeIndex" in explain
        if expect_index_used:
            assert used_index, "expected the BTREE index to be used"
        else:
            assert not used_index, (
                "an older build must not use a BTREE index in a format it "
                "does not understand -- it should fall back to a full scan"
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
                "btree": pa.array([new_key]),
            }
        )
        if self._running_in_old_venv and not _writer_supports_row_address_indices(
            self.compat_version
        ):
            _assert_row_address_writes_fenced(ds, data, self.compat_version)
            return
        ds.insert(data)
        # Rebuild legacy row-id-domain segments rather than merging domains.
        ds.optimize.optimize_indices()
        ds.optimize.compact_files()

        ds = lance.dataset(self.path)
        table = ds.to_table(filter="btree == 7")
        assert table.num_rows == 1
        table = ds.to_table(filter=f"btree == {new_key}")
        assert table.num_rows == 1
        assert table.column("idx").to_pylist() == [new_key]

        # Preserve the post-compaction result checks above, then restore
        # physical-address coverage before testing the next reader's format
        # support.
        ds.optimize.optimize_indices()


@compat_test(min_version="0.30.0")
class BTreeRowIdDomainIndex(UpgradeDowngradeTest):
    """Test that a BTREE index on a dataset *without* stable row ids stays
    usable -- not just readable -- by an older build, no matter which build
    wrote it.

    BTREE moved to storing physical row addresses (``_rowaddr``) instead of
    row ids, bumping its on-disk format version to 1 (see
    BTreeRowAddressDomainIndex above). But a row id and a row address are the
    same value on a dataset that does not enable stable row ids, so the
    current build keeps writing the old format (index_version 0) there --
    on creation, and again on every rebuild during optimize -- specifically
    so a user who never turns on stable row ids sees no
    forward-compatibility impact from that migration.

    Unlike BTreeIndex above, this asserts the index is genuinely *used*
    (not answered via a full-scan fallback) in every direction: right after
    the current build creates it, and after the current build has rebuilt
    it with optimize_indices() -- the scenario that would have forced a
    fallback if the rebuild had silently bumped the format version.
    """

    def __init__(self, path: Path):
        self.path = path

    def create(self):
        """Create a dataset without stable row ids and a BTREE index."""
        shutil.rmtree(self.path, ignore_errors=True)
        data = pa.table(
            {
                "idx": pa.array(range(1000)),
                "btree": pa.array(range(1000)),
            }
        )
        dataset = lance.write_dataset(
            data,
            self.path,
            max_rows_per_file=100,
            data_storage_version=safe_data_storage_version(self.compat_version),
        )
        dataset.create_scalar_index("btree", "BTREE")

    def _assert_queryable_and_indexed(self):
        ds = lance.dataset(self.path)
        table = ds.to_table(filter="btree == 7")
        assert table.num_rows == 1
        assert table.column("idx").to_pylist() == [7]

        explain = ds.scanner(filter="btree == 7").explain_plan()
        assert "ScalarIndexQuery" in explain or "MaterializeIndex" in explain, (
            "a BTREE index on a dataset without stable row ids must stay "
            "usable by every build, not fall back to a full scan"
        )

    def check_read(self):
        """The index must be used, whichever build wrote it."""
        self._assert_queryable_and_indexed()

    def check_write(self):
        """Insert a row and rebuild the index, then verify it is still
        queryable -- and still actually used, including by an older build
        reading what the current build just rebuilt."""
        ds = lance.dataset(self.path)
        data = pa.table(
            {
                "idx": pa.array([1000]),
                "btree": pa.array([1000]),
            }
        )
        ds.insert(data)
        ds.optimize.optimize_indices()
        ds.optimize.compact_files()

        ds = lance.dataset(self.path)
        table = ds.to_table(filter="btree == 7")
        assert table.num_rows == 1
        # `check_write` runs more than once across the upgrade/downgrade
        # round trip, each time inserting another `btree == 1000` row, so
        # this can't assert an exact count the way the `== 7` row (written
        # once, in `create`) can.
        table = ds.to_table(filter="btree == 1000")
        assert table.num_rows >= 1
        self._assert_queryable_and_indexed()


@compat_test(min_version="0.22.0")
class BitmapLabelListIndex(UpgradeDowngradeTest):
    """Test BITMAP and LABEL_LIST scalar index compatibility (introduced in 0.20.0).

    Started fully working in 0.22.0 with fixes to LABEL_LIST index.
    """

    def __init__(self, path: Path):
        self.path = path

    def create(self):
        """Create dataset with BITMAP and LABEL_LIST indices."""
        shutil.rmtree(self.path, ignore_errors=True)
        data = pa.table(
            {
                "idx": pa.array(range(1000)),
                "bitmap": pa.array([i % 10 for i in range(1000)]),
                "label_list": pa.array([[f"label{i}"] for i in range(1000)]),
            }
        )
        dataset = lance.write_dataset(
            data,
            self.path,
            max_rows_per_file=100,
            data_storage_version=safe_data_storage_version(self.compat_version),
        )
        dataset.create_scalar_index("bitmap", "BITMAP")
        dataset.create_scalar_index("label_list", "LABEL_LIST")

    def check_read(self):
        """Verify BITMAP and LABEL_LIST indices can be queried."""
        ds = lance.dataset(self.path)

        # Test BITMAP index
        stats = ds.stats.index_stats("bitmap_idx")
        values = ds.to_table(columns=["bitmap"])["bitmap"]
        assert stats["num_indexed_rows"] == len(values)
        assert stats["num_unindexed_rows"] == 0
        # The appended key is absent from the original segment, so the bitmap
        # counts add up to the distinct key count even before a segment merge.
        num_bitmaps = sum(segment["num_bitmaps"] for segment in stats["indices"])
        assert num_bitmaps == len(values.unique())

        table = ds.to_table(filter="bitmap == 7")
        assert sorted(table.column("idx").to_pylist()) == list(range(7, 1000, 10))

        # Test LABEL_LIST index
        table = ds.to_table(filter="array_has_any(label_list, ['label7'])")
        assert table.num_rows == 1
        assert table.column("idx").to_pylist() == [7]

    def check_write(self):
        """Verify can insert data and optimize indices."""
        ds = lance.dataset(self.path)
        data = pa.table(
            {
                "idx": pa.array([1000]),
                "bitmap": pa.array([1000]),
                "label_list": pa.array([["label1000"]]),
            }
        )
        ds.insert(data)
        ds.optimize.optimize_indices()
        ds.optimize.compact_files()


@compat_test(min_version="0.39.0")
class BitmapRowAddressDomainIndex(UpgradeDowngradeTest):
    """Test BITMAP forward/backward compatibility across the row-address-domain
    format change.

    min_version is 0.39.0, not BitmapLabelListIndex's 0.22.0, because this
    test's whole point is an old build correctly ignoring an index format
    version newer than it understands -- and that mechanism itself was only
    introduced in 0.39.0 (#4906). Before that, an old build doesn't inspect
    index_version at all and will happily misuse a too-new BITMAP index.

    BITMAP was changed to store physical row addresses (``_rowaddr``)
    instead of row ids, which bumped its on-disk format version. This
    dataset enables stable row ids, so the two domains genuinely differ and
    updating a pre-change segment must rebuild it rather than merge new
    data into it (a merge would otherwise silently combine row ids and row
    addresses in the same column). This test checks the full story:

    - An old-format (row-id domain) BITMAP index is loaded and used
      correctly by the current build.
    - Updating it (inserting rows, then optimizing) with the current build
      keeps both old and new rows queryable.
    - Stable readers that do not support the updated index must ignore it and
      answer correctly via a full scan. Readers from 15.0.0 onward must use
      it. Stable writers without the row-address capability must reject
      inserts and unsafe updates without changing the dataset.
    """

    def __init__(self, path: Path):
        self.path = path

    def _supports_row_address_index(self) -> bool:
        return not self._running_in_old_venv or Version(self.compat_version) >= Version(
            "15.0.0"
        )

    def create(self):
        """Create a stable-row-id dataset with a BITMAP index."""
        shutil.rmtree(self.path, ignore_errors=True)
        data = pa.table(
            {
                "idx": pa.array(range(1000)),
                "bitmap": pa.array(range(1000)),
            }
        )
        dataset = lance.write_dataset(
            data,
            self.path,
            max_rows_per_file=100,
            data_storage_version=safe_data_storage_version(self.compat_version),
            enable_stable_row_ids=True,
        )
        dataset.create_scalar_index("bitmap", "BITMAP")

    def _assert_queryable(self, expect_index_used: bool):
        ds = lance.dataset(self.path)
        table = ds.to_table(filter="bitmap == 7")
        assert table.num_rows == 1
        assert table.column("idx").to_pylist() == [7]

        explain = ds.scanner(filter="bitmap == 7").explain_plan()
        used_index = "ScalarIndexQuery" in explain or "MaterializeIndex" in explain
        if expect_index_used:
            assert used_index, "expected the BITMAP index to be used"
        else:
            assert not used_index, (
                "an older build must not use a BITMAP index in a format it "
                "does not understand -- it should fall back to a full scan"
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
                "bitmap": pa.array([new_key]),
            }
        )
        if self._running_in_old_venv and not _writer_supports_row_address_indices(
            self.compat_version
        ):
            _assert_row_address_writes_fenced(ds, data, self.compat_version)
            return
        ds.insert(data)
        # Rebuild legacy row-id-domain segments rather than merging domains.
        ds.optimize.optimize_indices()
        ds.optimize.compact_files()

        ds = lance.dataset(self.path)
        table = ds.to_table(filter="bitmap == 7")
        assert table.num_rows == 1
        table = ds.to_table(filter=f"bitmap == {new_key}")
        assert table.num_rows == 1
        assert table.column("idx").to_pylist() == [new_key]


@compat_test(min_version="0.22.0")
class BitmapRowIdDomainIndex(UpgradeDowngradeTest):
    """Test that a BITMAP index on a dataset *without* stable row ids stays
    usable -- not just readable -- by an older build, no matter which build
    wrote it.

    BITMAP moved to storing physical row addresses (``_rowaddr``) instead of
    row ids, bumping its on-disk format version to 1 (see
    BitmapRowAddressDomainIndex above). But a row id and a row address are
    the same value on a dataset that does not enable stable row ids, so the
    current build keeps writing the old format (index_version 0) there --
    on creation, and again on every rebuild during optimize -- specifically
    so a user who never turns on stable row ids sees no
    forward-compatibility impact from that migration.

    Unlike BitmapLabelListIndex above, this asserts the index is genuinely
    *used* (not answered via a full-scan fallback) in every direction: right
    after the current build creates it, and after the current build has
    rebuilt it with optimize_indices() -- the scenario that would have
    forced a fallback if the rebuild had silently bumped the format
    version.
    """

    def __init__(self, path: Path):
        self.path = path

    def create(self):
        """Create a dataset without stable row ids and a BITMAP index."""
        shutil.rmtree(self.path, ignore_errors=True)
        data = pa.table(
            {
                "idx": pa.array(range(1000)),
                "bitmap": pa.array(range(1000)),
            }
        )
        dataset = lance.write_dataset(
            data,
            self.path,
            max_rows_per_file=100,
            data_storage_version=safe_data_storage_version(self.compat_version),
        )
        dataset.create_scalar_index("bitmap", "BITMAP")

    def _assert_queryable_and_indexed(self):
        ds = lance.dataset(self.path)
        table = ds.to_table(filter="bitmap == 7")
        assert table.num_rows == 1
        assert table.column("idx").to_pylist() == [7]

        explain = ds.scanner(filter="bitmap == 7").explain_plan()
        assert "ScalarIndexQuery" in explain or "MaterializeIndex" in explain, (
            "a BITMAP index on a dataset without stable row ids must stay "
            "usable by every build, not fall back to a full scan"
        )

    def check_read(self):
        """The index must be used, whichever build wrote it."""
        self._assert_queryable_and_indexed()

    def check_write(self):
        """Insert a row and rebuild the index, then verify it is still
        queryable -- and still actually used, including by an older build
        reading what the current build just rebuilt."""
        ds = lance.dataset(self.path)
        data = pa.table(
            {
                "idx": pa.array([1000]),
                "bitmap": pa.array([1000]),
            }
        )
        ds.insert(data)
        ds.optimize.optimize_indices()
        ds.optimize.compact_files()

        ds = lance.dataset(self.path)
        table = ds.to_table(filter="bitmap == 7")
        assert table.num_rows == 1
        # `check_write` runs more than once across the upgrade/downgrade
        # round trip, each time inserting another `bitmap == 1000` row, so
        # this can't assert an exact count the way the `== 7` row (written
        # once, in `create`) can.
        table = ds.to_table(filter="bitmap == 1000")
        assert table.num_rows >= 1
        self._assert_queryable_and_indexed()


@compat_test(min_version="0.39.0")
class LabelListRowAddressDomainIndex(UpgradeDowngradeTest):
    """Test LABEL_LIST forward/backward compatibility across the
    row-address-domain format change.

    min_version is 0.39.0, not BitmapLabelListIndex's 0.22.0, because this
    test's whole point is an old build correctly ignoring an index format
    version newer than it understands -- and that mechanism itself was only
    introduced in 0.39.0 (#4906). Before that, an old build doesn't inspect
    index_version at all and will happily misuse a too-new LABEL_LIST index.

    LABEL_LIST was changed to store physical row addresses (``_rowaddr``)
    instead of row ids, which bumped its on-disk format version. This
    dataset enables stable row ids, so the two domains genuinely differ and
    updating a pre-change segment must rebuild it rather than merge new
    data into it (a merge would otherwise silently combine row ids and row
    addresses in the same column). This test checks the full story:

    - An old-format (row-id domain) LABEL_LIST index is loaded and used
      correctly by the current build.
    - Updating it (inserting rows, then optimizing) with the current build
      keeps both old and new rows queryable.
    - Stable readers that do not support the updated index must ignore it and
      answer correctly via a full scan. Readers from 15.0.0 onward must use
      it. Stable writers without the row-address capability must reject
      inserts and unsafe updates without changing the dataset.
    """

    def __init__(self, path: Path):
        self.path = path

    def _supports_row_address_index(self) -> bool:
        return not self._running_in_old_venv or Version(self.compat_version) >= Version(
            "15.0.0"
        )

    def create(self):
        """Create a stable-row-id dataset with a LABEL_LIST index."""
        shutil.rmtree(self.path, ignore_errors=True)
        data = pa.table(
            {
                "idx": pa.array(range(1000)),
                "label_list": pa.array([[f"label{i}"] for i in range(1000)]),
            }
        )
        dataset = lance.write_dataset(
            data,
            self.path,
            max_rows_per_file=100,
            data_storage_version=safe_data_storage_version(self.compat_version),
            enable_stable_row_ids=True,
        )
        dataset.create_scalar_index("label_list", "LABEL_LIST")

    def _assert_queryable(self, expect_index_used: bool):
        ds = lance.dataset(self.path)
        table = ds.to_table(filter="array_has_any(label_list, ['label7'])")
        assert table.num_rows == 1
        assert table.column("idx").to_pylist() == [7]

        explain = ds.scanner(
            filter="array_has_any(label_list, ['label7'])"
        ).explain_plan()
        used_index = "ScalarIndexQuery" in explain or "MaterializeIndex" in explain
        if expect_index_used:
            assert used_index, "expected the LABEL_LIST index to be used"
        else:
            assert not used_index, (
                "an older build must not use a LABEL_LIST index in a format "
                "it does not understand -- it should fall back to a full scan"
            )

    def check_read(self):
        """Use supported index formats and safely ignore too-new ones."""
        self._assert_queryable(expect_index_used=self._supports_row_address_index())

    def check_write(self):
        """Fence old writers; verify current writes and index maintenance."""
        ds = lance.dataset(self.path)
        new_key = ds.count_rows()
        label = f"label{new_key}"
        data = pa.table(
            {
                "idx": pa.array([new_key]),
                "label_list": pa.array([[label]]),
            }
        )
        if self._running_in_old_venv and not _writer_supports_row_address_indices(
            self.compat_version
        ):
            _assert_row_address_writes_fenced(ds, data, self.compat_version)
            return
        ds.insert(data)
        # Rebuild legacy row-id-domain segments rather than merging domains.
        ds.optimize.optimize_indices()
        ds.optimize.compact_files()

        ds = lance.dataset(self.path)
        table = ds.to_table(filter="array_has_any(label_list, ['label7'])")
        assert table.num_rows == 1
        table = ds.to_table(filter=f"array_has_any(label_list, ['{label}'])")
        assert table.num_rows == 1
        assert table.column("idx").to_pylist() == [new_key]


@compat_test(min_version="0.22.0")
class LabelListRowIdDomainIndex(UpgradeDowngradeTest):
    """Test that a LABEL_LIST index on a dataset *without* stable row ids
    stays usable -- not just readable -- by an older build, no matter which
    build wrote it.

    LABEL_LIST moved to storing physical row addresses (``_rowaddr``)
    instead of row ids, bumping its on-disk format version to 2 (see
    LabelListRowAddressDomainIndex above). But a row id and a row address
    are the same value on a dataset that does not enable stable row ids, so
    the current build keeps writing the old format (index_version 1) there
    -- on creation, and again on every rebuild during optimize --
    specifically so a user who never turns on stable row ids sees no
    forward-compatibility impact from that migration.

    Unlike BitmapLabelListIndex above, this asserts the index is genuinely
    *used* (not answered via a full-scan fallback) in every direction: right
    after the current build creates it, and after the current build has
    rebuilt it with optimize_indices() -- the scenario that would have
    forced a fallback if the rebuild had silently bumped the format
    version.
    """

    def __init__(self, path: Path):
        self.path = path

    def create(self):
        """Create a dataset without stable row ids and a LABEL_LIST index."""
        shutil.rmtree(self.path, ignore_errors=True)
        data = pa.table(
            {
                "idx": pa.array(range(1000)),
                "label_list": pa.array([[f"label{i}"] for i in range(1000)]),
            }
        )
        dataset = lance.write_dataset(
            data,
            self.path,
            max_rows_per_file=100,
            data_storage_version=safe_data_storage_version(self.compat_version),
        )
        dataset.create_scalar_index("label_list", "LABEL_LIST")

    def _assert_queryable_and_indexed(self):
        ds = lance.dataset(self.path)
        table = ds.to_table(filter="array_has_any(label_list, ['label7'])")
        assert table.num_rows == 1
        assert table.column("idx").to_pylist() == [7]

        explain = ds.scanner(
            filter="array_has_any(label_list, ['label7'])"
        ).explain_plan()
        assert "ScalarIndexQuery" in explain or "MaterializeIndex" in explain, (
            "a LABEL_LIST index on a dataset without stable row ids must "
            "stay usable by every build, not fall back to a full scan"
        )

    def check_read(self):
        """The index must be used, whichever build wrote it."""
        self._assert_queryable_and_indexed()

    def check_write(self):
        """Insert a row and rebuild the index, then verify it is still
        queryable -- and still actually used, including by an older build
        reading what the current build just rebuilt."""
        ds = lance.dataset(self.path)
        data = pa.table(
            {
                "idx": pa.array([1000]),
                "label_list": pa.array([["label1000"]]),
            }
        )
        ds.insert(data)
        ds.optimize.optimize_indices()
        ds.optimize.compact_files()

        ds = lance.dataset(self.path)
        table = ds.to_table(filter="array_has_any(label_list, ['label7'])")
        assert table.num_rows == 1
        # `check_write` runs more than once across the upgrade/downgrade
        # round trip, each time inserting another row, so this can't assert
        # an exact count the way the `label7` row (written once, in
        # `create`) can.
        table = ds.to_table(filter="array_has_any(label_list, ['label1000'])")
        assert table.num_rows >= 1
        self._assert_queryable_and_indexed()


@compat_test(min_version="0.36.0")
class NgramIndex(UpgradeDowngradeTest):
    """Test NGRAM index compatibility (introduced in 0.36.0).

    The current build writes a new NGRAM index at format version 2, which no
    released reader supports, so only the round trip from an index a released
    build created is checked here; AsciiFoldingPolicyNgramIndex checks how
    released builds handle a version 2 index.
    """

    def __init__(self, path: Path):
        self.path = path

    def skip_downgrade(self, version: str) -> bool:
        return True

    def create(self):
        """Create dataset with NGRAM index."""
        shutil.rmtree(self.path, ignore_errors=True)
        data = pa.table(
            {
                "idx": pa.array(range(1000)),
                "ngram": pa.array([f"word{i}" for i in range(1000)]),
            }
        )
        dataset = lance.write_dataset(
            data,
            self.path,
            max_rows_per_file=100,
            data_storage_version=safe_data_storage_version(self.compat_version),
        )
        dataset.create_scalar_index("ngram", "NGRAM")

    def check_read(self):
        """Verify NGRAM index can be queried."""
        ds = lance.dataset(self.path)
        table = ds.to_table(filter="contains(ngram, 'word7')")
        # word7, word70-79, word700-799 = 111 results
        assert table.num_rows == 111

        # Verify index is used
        explain = ds.scanner(filter="contains(ngram, 'word7')").explain_plan()
        assert "ScalarIndexQuery" in explain

    def check_write(self):
        """Verify can insert data and optimize NGRAM index."""
        ds = lance.dataset(self.path)
        data = pa.table(
            {
                "idx": pa.array([1000]),
                "ngram": pa.array(["word1000"]),
            }
        )
        ds.insert(data)
        ds.optimize.optimize_indices()
        ds.optimize.compact_files()


@compat_test(min_version="0.39.0")
class NgramRowAddressDomainIndex(UpgradeDowngradeTest):
    """Test NGRAM forward/backward compatibility across the row-address-domain
    format change.

    min_version is 0.39.0, not NgramIndex's 0.36.0, because this test's whole
    point is an old build correctly ignoring an index format version newer
    than it understands -- and that mechanism itself was only introduced in
    0.39.0 (#4906). Before that, an old build doesn't inspect index_version
    at all and will happily misuse a too-new NGRAM index.

    NGRAM was changed to store physical row addresses (``_rowaddr``) instead
    of row ids, which bumped its on-disk format version to 1. This dataset
    enables stable row ids, so the two domains genuinely differ and updating
    a pre-change segment must rebuild it rather than merge new data into it
    (a merge would otherwise silently combine row ids and row addresses in
    the same column). This test checks the full story:

    - An old-format (row-id domain) NGRAM index is loaded and used correctly
      by the current build.
    - Updating it (inserting rows, then optimizing) with the current build
      keeps both old and new rows queryable.
    - Stable readers that do not support the updated index must ignore it and
      answer correctly via a full scan. Readers from 15.0.0 onward must use
      it. Stable writers without the row-address capability must reject
      inserts and unsafe updates without changing the dataset.

    A new NGRAM index from the current build is written at format version 2
    whether or not the dataset uses stable row ids, and no released reader
    supports it, so only the round trip from an index a released build created
    is checked here; an update by the current build keeps that index's
    version. AsciiFoldingPolicyNgramIndex checks how released builds handle a
    version 2 index.
    """

    def __init__(self, path: Path):
        self.path = path

    def skip_downgrade(self, version: str) -> bool:
        return True

    def _supports_row_address_index(self) -> bool:
        return not self._running_in_old_venv or Version(self.compat_version) >= Version(
            "15.0.0"
        )

    def create(self):
        """Create a stable-row-id dataset with an NGRAM index."""
        shutil.rmtree(self.path, ignore_errors=True)
        data = pa.table(
            {
                "idx": pa.array(range(1000)),
                "ngram": pa.array([f"word{i}" for i in range(1000)]),
            }
        )
        dataset = lance.write_dataset(
            data,
            self.path,
            max_rows_per_file=100,
            data_storage_version=safe_data_storage_version(self.compat_version),
            enable_stable_row_ids=True,
        )
        dataset.create_scalar_index("ngram", "NGRAM")

    def _assert_queryable(self, expect_index_used: bool):
        ds = lance.dataset(self.path)
        table = ds.to_table(filter="contains(ngram, 'word7')")
        # word7, word70-79, word700-799 = 111 results
        assert table.num_rows == 111

        explain = ds.scanner(filter="contains(ngram, 'word7')").explain_plan()
        used_index = "ScalarIndexQuery" in explain or "MaterializeIndex" in explain
        if expect_index_used:
            assert used_index, "expected the NGRAM index to be used"
        else:
            assert not used_index, (
                "an older build must not use an NGRAM index in a format it "
                "does not understand -- it should fall back to a full scan"
            )

    def check_read(self):
        """Use supported index formats and safely ignore too-new ones."""
        self._assert_queryable(expect_index_used=self._supports_row_address_index())

    def check_write(self):
        """Fence old writers; verify current writes and index maintenance."""
        ds = lance.dataset(self.path)
        new_key = ds.count_rows()
        word = f"word{new_key}"
        data = pa.table(
            {
                "idx": pa.array([new_key]),
                "ngram": pa.array([word]),
            }
        )
        if self._running_in_old_venv and not _writer_supports_row_address_indices(
            self.compat_version
        ):
            _assert_row_address_writes_fenced(ds, data, self.compat_version)
            return
        ds.insert(data)
        # For the current build updating a legacy row-id-domain segment,
        # this must rebuild (not merge) the index -- see the class docstring.
        ds.optimize.optimize_indices()
        ds.optimize.compact_files()

        # A row-count match alone would still pass if the rebuild silently
        # left the column unindexed (a full scan gives the same counts), so
        # also check the rebuilt index is actually used.
        self._assert_queryable(expect_index_used=True)
        ds = lance.dataset(self.path)
        table = ds.to_table(filter=f"contains(ngram, '{word}')")
        assert table.num_rows == 1


@compat_test(min_version="0.36.0")
class ZonemapBloomfilterIndex(UpgradeDowngradeTest):
    """Test ZONEMAP and BLOOMFILTER index compatibility (introduced in 0.36.0)."""

    def __init__(self, path: Path):
        self.path = path

    def create(self):
        """Create dataset with ZONEMAP and BLOOMFILTER indices.

        The zonemap columns contain nulls at rows 0 and 500 so that IS NULL
        queries can be verified across version boundaries. The string column
        defaults to `use_seeds=True` on Lance >= 10, exercising write-seed
        compatibility across versions.
        """
        shutil.rmtree(self.path, ignore_errors=True)
        zonemap_values = [None if i in (0, 500) else i for i in range(1000)]
        zonemap_str_values = [
            None if i in (0, 500) else f"v{i:04d}" for i in range(1000)
        ]
        data = pa.table(
            {
                "idx": pa.array(range(1000)),
                "zonemap": pa.array(zonemap_values, type=pa.int64()),
                "zonemap_str": pa.array(zonemap_str_values, type=pa.string()),
                "bloomfilter": pa.array(range(1000)),
            }
        )
        dataset = lance.write_dataset(
            data,
            self.path,
            max_rows_per_file=100,
            data_storage_version=safe_data_storage_version(self.compat_version),
        )
        dataset.create_scalar_index("zonemap", "ZONEMAP")
        dataset.create_scalar_index("zonemap_str", "ZONEMAP")
        dataset.create_scalar_index("bloomfilter", "BLOOMFILTER")

    def check_read(self):
        """Verify ZONEMAP and BLOOMFILTER indices can be queried."""
        ds = lance.dataset(self.path)

        # Test ZONEMAP equality
        table = ds.to_table(filter="zonemap == 7")
        assert table.num_rows == 1
        assert table.column("idx").to_pylist() == [7]

        # Test string ZONEMAP equality
        table = ds.to_table(filter="zonemap_str == 'v0007'")
        assert table.num_rows == 1
        assert table.column("idx").to_pylist() == [7]

        # Test ZONEMAP IS NULL — two nulls were inserted at rows 0 and 500.
        # Older versions without a null bitmap fall back to a zone scan, which
        # is still correct; newer versions may return an exact result. Derive
        # the expected count from a full scan so a stale index that misses the
        # appended row cannot pass by also changing the condition below.
        expected_nulls = (
            3 if 1000 in ds.to_table(columns=["idx"]).column("idx").to_pylist() else 2
        )
        table = ds.to_table(filter="zonemap IS NULL")
        assert table.num_rows == expected_nulls

        table = ds.to_table(filter="zonemap_str IS NULL")
        assert table.num_rows == expected_nulls

        # Test BLOOMFILTER
        table = ds.to_table(filter="bloomfilter == 7")
        assert table.num_rows == 1
        assert table.column("idx").to_pylist() == [7]

    def check_write(self):
        """Verify can insert data and let the other version optimize."""
        ds = lance.dataset(self.path)
        before = ds.to_table(
            filter="zonemap_str IS NULL", use_scalar_index=False
        ).num_rows
        data = pa.table(
            {
                "idx": pa.array([1000]),
                "zonemap": pa.array([None], type=pa.int64()),
                "zonemap_str": pa.array([None], type=pa.string()),
                "bloomfilter": pa.array([1000]),
            }
        )
        if self._running_in_old_venv:
            # The previous version owns the index update over the candidate
            # append, which deliberately did not optimize. Verify that update
            # before adding this version's own row.
            ds.optimize.optimize_indices()
            assert ds.to_table(filter="zonemap_str IS NULL").num_rows == before
            assert (
                ds.to_table(
                    filter="zonemap_str IS NULL", use_scalar_index=False
                ).num_rows
                == before
            )
            assert ds.to_table(filter="zonemap IS NULL").num_rows == before

        ds.insert(data)
        expected = before + 1

        # The append alone must be exact. Do not optimize here: when this runs
        # in the candidate version, rebuilding the index first would let the
        # previous-version read skip its index instead of testing that a
        # previous-version optimization can consume candidate v0 seeds.
        assert ds.to_table(filter="zonemap_str IS NULL").num_rows == expected
        assert (
            ds.to_table(filter="zonemap_str IS NULL", use_scalar_index=False).num_rows
            == expected
        )
        assert ds.to_table(filter="zonemap IS NULL").num_rows == expected
        assert (
            ds.to_table(filter="zonemap IS NULL", use_scalar_index=False).num_rows
            == expected
        )

        if self._running_in_old_venv:
            # The old version owns the index update over the candidate-version
            # append. Both indexed and unindexed results must see every row.
            ds.optimize.optimize_indices()
            ds.optimize.compact_files()
            assert ds.to_table(filter="zonemap_str IS NULL").num_rows == expected
            assert (
                ds.to_table(
                    filter="zonemap_str IS NULL", use_scalar_index=False
                ).num_rows
                == expected
            )
            assert ds.to_table(filter="zonemap IS NULL").num_rows == expected
            assert (
                ds.to_table(filter="zonemap IS NULL", use_scalar_index=False).num_rows
                == expected
            )

    def skip_downgrade(self, version: str) -> bool:
        # In 0.X the zonemap index did not properly handle NULL in filters
        return version.startswith("0.")


@compat_test(min_version="14.0.0")
class ZonemapConfigSeedNestedNameIndex(UpgradeDowngradeTest):
    """Test a ZONEMAP index on a nested column named like a top-level column.

    With `lance.zone_write_seeds.enabled`, writers store a seed for top-level
    `val` but none for nested `st.val`. Index maintenance must not use the
    seed of `val` for the index on `st.val`. Maintenance clients before
    14.0.0 resolved seeds by leaf name, so those versions are excluded.

    Both columns are strings, so the index defaults to `use_seeds=True`. The
    filters reach the appended rows, whose zones would carry the bounds of
    `val` if its seed were used.
    """

    APPENDED = "st.val >= 'z0010'"
    FILTERS = [
        "st.val == 'z0005'",
        "st.val == 'z0015'",
        "st.val == 'a0015'",
        "st.val >= 'z0005' AND st.val < 'z0012'",
        APPENDED,
    ]

    def __init__(self, path: Path):
        self.path = path

    @staticmethod
    def _table(ids):
        return pa.table(
            {
                "val": pa.array([f"a{i:04d}" for i in ids], type=pa.string()),
                "st": pa.StructArray.from_arrays(
                    [pa.array([f"z{i:04d}" for i in ids], type=pa.string())],
                    names=["val"],
                ),
            }
        )

    def create(self):
        """Create the dataset and index `st.val`."""
        shutil.rmtree(self.path, ignore_errors=True)
        dataset = lance.write_dataset(
            self._table(range(10)),
            self.path,
            data_storage_version=safe_data_storage_version(self.compat_version),
        )
        dataset.create_scalar_index("st.val", "ZONEMAP")

    def skip_downgrade(self, version: str) -> bool:
        # Older versions skip an index created by the current version, so
        # they would run no maintenance on it.
        return True

    def _append_seeded_fragment(self):
        """Append a fragment with a configured seed for `val`, not optimized."""
        from lance.file import LanceFileReader

        ds = lance.dataset(self.path)
        ds.update_config({"lance.zone_write_seeds.enabled": "true"})
        known = {fragment.fragment_id for fragment in ds.get_fragments()}
        start = ds.count_rows()
        ds.insert(self._table(range(start, start + 10)))
        ds = lance.dataset(self.path)
        (fragment,) = [f for f in ds.get_fragments() if f.fragment_id not in known]
        (data_file,) = fragment.data_files()
        metadata = (
            LanceFileReader(str(Path(self.path) / "data" / data_file.path))
            .metadata()
            .schema.metadata
        )
        assert b"lance.seed.val" in (metadata or {})

    def _check_filters(self):
        ds = lance.dataset(self.path)
        for filter in self.FILTERS:
            expected = ds.to_table(filter=filter, use_scalar_index=False).num_rows
            assert ds.to_table(filter=filter).num_rows == expected, filter
        explain = ds.scanner(filter=self.APPENDED).explain_plan()
        assert "ScalarIndexQuery" in explain, explain

    def check_read(self):
        """Indexed filters on `st.val` match a scan."""
        self._check_filters()

    def check_write(self):
        """Hand a seeded fragment to the older version's index maintenance.

        The current version only appends a fragment that carries a configured
        seed for `val`. It does not optimize, which would replace the index
        the older version created with one that version skips. The older
        version then appends, optimizes its own index over the seeded
        fragment, and compares indexed results with a scan.
        """
        if not self._running_in_old_venv:
            self._append_seeded_fragment()
            self._check_filters()
            return
        ds = lance.dataset(self.path)
        start = ds.count_rows()
        ds.insert(self._table(range(start, start + 10)))
        ds.optimize.optimize_indices()
        ds = lance.dataset(self.path)
        covered = set()
        for index in ds.list_indices():
            covered |= set(index["fragment_ids"])
        fragments = {fragment.fragment_id for fragment in ds.get_fragments()}
        assert fragments <= covered, (fragments, covered)
        self._check_filters()
        assert ds.to_table(filter=self.APPENDED).num_rows == start


@compat_test(min_version="0.36.0")
class JsonIndex(UpgradeDowngradeTest):
    """Test JSON index compatibility (introduced in 0.36.0)."""

    def __init__(self, path: Path):
        self.path = path

    def create(self):
        """Create dataset with JSON index."""
        from lance.indices import IndexConfig

        shutil.rmtree(self.path, ignore_errors=True)
        data = pa.table(
            {
                "idx": pa.array(range(1000)),
                "json": pa.array([f'{{"val": {i}}}' for i in range(1000)], pa.json_()),
            }
        )
        dataset = lance.write_dataset(
            data,
            self.path,
            max_rows_per_file=100,
            data_storage_version=safe_data_storage_version(self.compat_version),
        )
        dataset.create_scalar_index(
            "json",
            IndexConfig(
                index_type="json",
                parameters={"target_index_type": "btree", "path": "val"},
            ),
        )

    def check_read(self):
        """Verify JSON index can be queried."""
        ds = lance.dataset(self.path)
        table = ds.to_table(filter="json_get_int(json, 'val') == 7")
        assert table.num_rows == 1
        assert table.column("idx").to_pylist() == [7]

        # Verify index is used
        explain = ds.scanner(filter="json_get_int(json, 'val') == 7").explain_plan()
        assert "ScalarIndexQuery" in explain

    def check_write(self):
        """Verify can insert data with JSON index."""
        ds = lance.dataset(self.path)
        data = pa.table(
            {
                "idx": pa.array([1000]),
                "json": pa.array(['{"val": 1000}'], pa.json_()),
            }
        )
        ds.insert(data)
        ds.optimize.compact_files()


@compat_test(min_version="0.39.0")
class JsonRowAddressDomainIndex(UpgradeDowngradeTest):
    """Test JSON (over BTREE) forward/backward compatibility across the
    row-address-domain format change.

    min_version is 0.39.0, not JsonIndex's 0.36.0, because this test relies on
    an old build ignoring an index format version newer than it understands,
    which was only introduced in 0.39.0 (#4906).

    A JSON index now records its target's own format version, and is itself
    stamped with format version 1 when that target stores physical row
    addresses (``_rowaddr``). This dataset enables stable row ids, so the two
    domains genuinely differ:

    - An old-format JSON index (whose BTREE target stores row ids) is loaded
      and used correctly by the current build.
    - Updating it with the current build rebuilds it, keeping both old and
      new rows queryable.
    - Readers from 15.0.0 onward must use the rebuilt index. Older readers must
      fall back to a full scan and return the same rows.
    - Stable writers without the row-address capability must reject inserts
      and unsafe updates without changing the dataset.

    The upgrade/downgrade round trip (old build creates) is skipped for a
    release whose writer rejected creating this combination outright -- see
    `_creator_rejects_json_wrapped_row_address_index`.
    """

    def __init__(self, path: Path):
        self.path = path

    def skip_upgrade_downgrade(self, version: str) -> bool:
        return _creator_rejects_json_wrapped_row_address_index(version)

    def create(self):
        """Create a stable-row-id dataset with a JSON index over BTREE."""
        from lance.indices import IndexConfig

        shutil.rmtree(self.path, ignore_errors=True)
        data = pa.table(
            {
                "idx": pa.array(range(1000)),
                "json": pa.array([f'{{"val": {i}}}' for i in range(1000)], pa.json_()),
            }
        )
        dataset = lance.write_dataset(
            data,
            self.path,
            max_rows_per_file=100,
            data_storage_version=safe_data_storage_version(self.compat_version),
            enable_stable_row_ids=True,
        )
        dataset.create_scalar_index(
            "json",
            IndexConfig(
                index_type="json",
                parameters={"target_index_type": "btree", "path": "val"},
            ),
        )

    def _assert_queryable(self, expect_index_used: bool):
        ds = lance.dataset(self.path)
        # Row 107 starts outside the first fragment, so its row id and row
        # address differ.
        predicate = "json_get_int(json, 'val') == 107"
        scans = (
            (ds.scanner(filter=predicate), expect_index_used),
            (ds.scanner(filter=predicate, use_scalar_index=False), False),
        )
        for scanner, expect_index in scans:
            assert scanner.to_table().column("idx").to_pylist() == [107]
            explain = scanner.explain_plan()
            used_index = "ScalarIndexQuery" in explain or "MaterializeIndex" in explain
            assert used_index == expect_index, (
                f"expected JSON index use to be {expect_index}\n{explain}"
            )

    def check_read(self):
        """Use supported index formats and safely ignore too-new ones."""
        expect_index_used = not self._running_in_old_venv or Version(
            self.compat_version
        ) >= Version("15.0.0")
        self._assert_queryable(expect_index_used=expect_index_used)

    def check_write(self):
        """Fence old writers; verify current writes and index maintenance."""
        ds = lance.dataset(self.path)
        new_key = ds.count_rows()
        data = pa.table(
            {
                "idx": pa.array([new_key]),
                "json": pa.array([f'{{"val": {new_key}}}'], pa.json_()),
            }
        )
        if self._running_in_old_venv and not _writer_supports_row_address_indices(
            self.compat_version
        ):
            _assert_row_address_writes_fenced(ds, data, self.compat_version)
            return
        ds.insert(data)
        ds.optimize.compact_files()
        # Compaction can clear JSON index coverage, so index the compacted data
        # before the next reader checks whether it can use the index.
        ds.optimize.optimize_indices()

        ds = lance.dataset(self.path)
        for key in (107, new_key):
            table = ds.to_table(filter=f"json_get_int(json, 'val') == {key}")
            assert table.column("idx").to_pylist() == [key]


@compat_test(min_version="0.36.0")
class FtsIndex(UpgradeDowngradeTest):
    """Test FTS (full-text search) index compatibility (introduced in 0.36.0)."""

    def __init__(self, path: Path):
        self.path = path

    def create(self):
        """Create dataset with FTS index."""
        shutil.rmtree(self.path, ignore_errors=True)
        data = pa.table(
            {
                "idx": pa.array(range(1000)),
                "text": pa.array(
                    [f"document with words {i} and more text" for i in range(1000)]
                ),
            }
        )
        dataset = lance.write_dataset(
            data,
            self.path,
            max_rows_per_file=100,
            data_storage_version=safe_data_storage_version(self.compat_version),
        )
        kwargs = {"with_position": True}
        # Downgrade reads use older wheels, so current-created FTS indexes must
        # stay on the legacy posting block layout.
        if os.environ.get("LANCE_COMPAT_FTS_LEGACY_BLOCK_SIZE") == "1":
            kwargs["block_size"] = 128
        kwargs.update(_old_format_fts_kwargs(self))
        dataset.create_scalar_index("text", "INVERTED", format_version=1, **kwargs)

    def check_read(self):
        """Verify FTS index can be queried."""
        ds = lance.dataset(self.path)
        match_table = ds.to_table(
            full_text_query={"query": "words 7", "columns": ["text"]}
        )
        assert match_table.num_rows > 0
        assert 7 in match_table.column("idx").to_pylist()

    def check_write(self):
        """Verify can insert data with FTS index."""
        # Dataset::load_manifest does not do retain_supported_indices
        # so this can only work with no cache
        session = lance.Session(index_cache_size_bytes=0, metadata_cache_size_bytes=0)
        ds = lance.dataset(self.path, session=session)
        data = pa.table(
            {
                "idx": pa.array([1000]),
                "text": pa.array(["new document to index"]),
            }
        )
        ds.insert(data)
        ds.optimize.compact_files()

    def skip_downgrade(self, version: str) -> bool:
        return version.startswith("0.")

    def current_env(self, method_name: str) -> dict[str, str]:
        if method_name == "create":
            return {
                "LANCE_COMPAT_FTS_LEGACY_BLOCK_SIZE": "1",
                "LANCE_FTS_FORMAT_VERSION": "1",
            }
        if method_name == "check_write":
            return {"LANCE_FTS_FORMAT_VERSION": "2"}
        return {}

    def compat_env(self, version: str, method_name: str) -> dict[str, str]:
        if method_name in {"create", "check_write"}:
            return {"LANCE_FTS_FORMAT_VERSION": "1"}
        return {}


class CoveredBTreeIndex(UpgradeDowngradeTest):
    """A BTREE index on `a` that carries `b`, in either covering layout.

    The suffix layout, `fields=[a, b]`, stays readable by releases that know
    covered indices. The keys-only layout, `fields=[a]` carrying `a` and `b`,
    needs feature flag 1 << 13, which those releases must refuse.
    """

    def __init__(self, path: Path, keys_only: bool):
        self.path = path
        self.keys_only = keys_only

    def declaration(self) -> dict[str, list[int]]:
        fields = lance.dataset(self.path).lance_schema.fields()
        ids = {field.name(): field.id() for field in fields}
        a_id, b_id = ids["a"], ids["b"]
        if self.keys_only:
            return {"fields": [a_id], "covering_fields": [a_id, b_id]}
        return {"fields": [a_id, b_id], "covering_fields": [b_id]}

    def create(self):
        shutil.rmtree(self.path, ignore_errors=True)
        dataset = lance.write_dataset(
            pa.table({"a": pa.array(range(16)), "b": pa.array(range(16))}),
            self.path,
            data_storage_version="2.1",
        )
        dataset.create_scalar_index("a", "BTREE")
        plain = dataset.get_transactions(1)[0].operation.new_indices[0]
        covered = dataclasses.replace(plain, **self.declaration())
        lance.LanceDataset.commit(
            self.path,
            lance.LanceOperation.CreateIndex(
                new_indices=[covered], removed_indices=[plain]
            ),
            read_version=dataset.version,
        )

    def check_read(self):
        lance.dataset(self.path).count_rows()

    def check_commit_then_drop_transactions(self):
        dataset = lance.dataset(self.path)
        committed = dataset.read_transaction(dataset.version - 1).operation
        dropped = dataset.read_transaction(dataset.version).operation
        declaration = self.declaration()
        for index in committed.new_indices + dropped.removed_indices:
            carried = index.covering_fields
            assert carried == declaration["covering_fields"]
            assert index.fields[: len(index.fields) - len(carried)] == [
                declaration["fields"][0]
            ]


@pytest.mark.compat
@pytest.mark.parametrize("keys_only", [False, True], ids=["suffix", "keys_only"])
def test_independent_covering_fields_with_older_release(
    venv_factory, tmp_path, keys_only
):
    case = CoveredBTreeIndex(tmp_path / "data.lance", keys_only)
    case.create()
    segment = lance.dataset(case.path).describe_indices()[0].segments[0]
    assert segment.covering_fields == case.declaration()["covering_fields"]
    case.check_read()

    older = venv_factory.get_venv("13.0.0")
    if keys_only:
        with pytest.raises(RuntimeError, match="cannot be read by this version"):
            older.execute_method(case, "check_read")
    else:
        older.execute_method(case, "check_read")


@pytest.mark.compat
def test_keys_only_index_transactions_with_older_release(venv_factory, tmp_path):
    case = CoveredBTreeIndex(tmp_path / "data.lance", keys_only=True)
    case.create()
    dataset = lance.dataset(case.path)
    dataset.drop_index(dataset.describe_indices()[0].name)
    case.check_commit_then_drop_transactions()

    venv_factory.get_venv("13.0.0").execute_method(
        case, "check_commit_then_drop_transactions"
    )


class CoveredFtsIndex(UpgradeDowngradeTest):
    def __init__(self, path: Path):
        self.path = path

    def plain_scan(self):
        assert lance.dataset(self.path).to_table(columns=["_doc_index_0"]).num_rows == 6

    def rename_identifier(self):
        ds = lance.dataset(self.path)
        ds.prewarm_index("text_idx")
        initial = ds.to_table(columns=["_doc_index_0"], full_text_query="alpha")
        assert initial["_doc_index_0"].to_pylist() == ["before"]
        ds.alter_columns({"path": "_doc_index_0", "name": "business_id"})

    def update_identifier(self):
        ds = lance.dataset(self.path)
        ds.update({"business_id": "'after'"}, where="business_id = 'before'")

    def update_unindexed_field(self):
        ds = lance.dataset(self.path)
        ds.update({"other": "8"}, where="business_id = 'before'")

    def read_v4_with_older_reader(self):
        scan = lance.dataset(self.path).scanner(
            columns=["business_id"],
            with_row_id=True,
            full_text_query={"query": "needle", "columns": ["text"]},
        )
        assert "FlatMatchQuery" in scan.explain_plan()
        result = scan.to_table()
        assert result["business_id"].to_pylist() == ["before"]
        assert result["_rowid"].to_pylist() == [1]

    def compact(self):
        ds = lance.dataset(self.path)
        metrics = ds.optimize.compact_files(target_rows_per_fragment=20, num_threads=1)
        assert metrics.fragments_removed > 0


@pytest.mark.compat
@pytest.mark.parametrize(
    ("covered", "version"),
    [
        (False, "13.0.0"),
        (True, "13.0.0"),
        (False, "14.0.3"),
        (True, "14.0.3"),
        (True, "15.0.0"),
    ],
)
def test_fts_covering_with_older_writers(
    venv_factory, tmp_path, covered, version, record_property
):
    evidence = run_fts_covering_old_writer_case(
        venv_factory.get_venv(version), tmp_path, covered
    )
    record_property("fts_manifest_history", json.dumps(evidence))


def run_fts_covering_old_writer_case(old, tmp_path, covered=True):
    case = CoveredFtsIndex(tmp_path / "data.lance")
    ds = lance.write_dataset(
        pa.table(
            {
                "text": ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"],
                "_doc_index_0": [
                    "before",
                    "keep-b",
                    "keep-g",
                    None,
                    "repeat",
                    "repeat",
                ],
            }
        ),
        case.path,
        max_rows_per_file=1,
        data_storage_version="2.1",
    )
    ds.create_scalar_index(
        "text",
        "FTS",
        block_size=128,
        format_version=2,
        covering_columns=["_doc_index_0"] if covered else [],
        **_old_format_fts_kwargs(None),
    )
    before_version = ds.version
    if covered and old.version in {"13.0.0", "14.0.3"}:
        with pytest.raises(RuntimeError, match="cannot be read by this version"):
            old.execute_method(case, "plain_scan")
        with pytest.raises(RuntimeError, match="cannot be read by this version"):
            old.execute_method(case, "rename_identifier")
        assert lance.dataset(case.path).version == before_version
        return {
            "plain_scan": "refused",
            "maintenance": "refused",
            "version": before_version,
        }
    old.execute_method(case, "plain_scan")
    old.execute_method(case, "rename_identifier")
    renamed = lance.dataset(case.path)
    renamed_result = renamed.to_table(columns=["business_id"], full_text_query="alpha")
    assert renamed_result["business_id"].to_pylist() == ["before"]
    old.execute_method(case, "update_identifier")
    history = []
    for compacted in (False, True):
        if compacted:
            old.execute_method(case, "compact")
        latest = lance.dataset(case.path)
        live = {frag.fragment_id for frag in latest.get_fragments()}
        coverage = {
            segment.uuid: sorted(live.intersection(segment.fragment_ids))
            for index in latest.describe_indices()
            if index.name == "text_idx"
            for segment in index.segments
        }
        history.append(
            {"version": latest.version, "live": sorted(live), "coverage": coverage}
        )
        for term, value in [("alpha", "after"), ("beta", "keep-b"), ("delta", None)]:
            hits = latest.to_table(
                columns=["business_id"],
                full_text_query={"query": term, "columns": ["text"]},
            )
            assert hits["business_id"].to_pylist() == [value]
    if covered:
        assert any(history[0]["coverage"].values())
        assert not any(history[1]["coverage"].values())
    original = lance.dataset(case.path, version=before_version)
    assert original.to_table(columns=["_doc_index_0"], full_text_query="alpha")[
        "_doc_index_0"
    ].to_pylist() == ["before"]
    return history


@pytest.mark.compat
@pytest.mark.parametrize("update_payload", [False, True])
def test_v15_update_with_row_address_fts_covering(
    venv_factory, tmp_path, update_payload
):
    case = CoveredFtsIndex(tmp_path / "data.lance")
    ds = lance.write_dataset(
        pa.table(
            {
                "text": ["other", "needle", "third"],
                "business_id": ["other", "before", "last"],
                "other": [0, 1, 2],
            }
        ),
        case.path,
        enable_stable_row_ids=True,
        max_rows_per_file=1,
        data_storage_version="2.1",
    )
    ds.create_scalar_index(
        "text",
        "FTS",
        covering_columns=["business_id"],
        **_old_format_fts_kwargs(None),
    )
    original_version = ds.version
    old = venv_factory.get_venv("15.0.0")
    old.execute_method(case, "read_v4_with_older_reader")
    old.execute_method(
        case, "update_identifier" if update_payload else "update_unindexed_field"
    )

    def verify(version, value):
        latest = lance.dataset(case.path, version=version, session=lance.Session())
        expected = latest.to_table(
            columns=["business_id"], filter="text = 'needle'", with_row_id=True
        )
        result = latest.to_table(
            columns=["business_id"],
            with_row_id=True,
            full_text_query={"query": "needle", "columns": ["text"]},
        )
        assert expected["business_id"].to_pylist() == [value]
        assert expected["_rowid"].to_pylist() == [1]
        assert result.select(expected.column_names).equals(expected)

    value = "after" if update_payload else "before"
    verify(None, value)
    updated_version = lance.dataset(case.path).version
    old.execute_method(case, "compact")
    verify(None, value)
    # A current writer copying the v15 index metadata into another manifest
    # must not certify coverage of fragments the index never searched.
    latest = lance.dataset(case.path, session=lance.Session())
    latest.update_metadata({"checkpoint": "after_v15_compact"})
    verify(None, value)
    # Restore the old writer's post-update version, where the moved fragment
    # can still be listed as covered by the original postings.
    restored = lance.dataset(
        case.path, version=updated_version, session=lance.Session()
    )
    restored.restore()
    verify(None, value)
    restored.optimize.optimize_indices(index_names=["text_idx"])
    verify(None, value)
    verify(original_version, "before")


@compat_test(min_version="0.39.0")
class InvertedRowAddressDomainIndex(UpgradeDowngradeTest):
    """Test Inverted (FTS) forward/backward compatibility across the
    row-address-domain format change.

    min_version is 0.39.0, not FtsIndex's 0.36.0, for the same reason as
    NgramRowAddressDomainIndex above: this test's whole point is an old
    build correctly ignoring an index format version newer than it
    understands, and that mechanism was only introduced in 0.39.0 (#4906).

    Inverted was the last builtin scalar index type still in the row-id
    domain; it was changed to store physical row addresses in `docs.lance`'s
    identity column instead, which bumped its index_version to 4
    (`INVERTED_ROW_ADDR_DOMAIN_VERSION`). This dataset enables stable row
    ids, so the two domains genuinely differ and updating a pre-change
    segment must rebuild it rather than merge new data into it. This test
    checks the full story:

    - An old-format (row-id domain) Inverted index is loaded and used
      correctly by the current build.
    - Updating it (inserting rows, then optimizing) with the current build
      keeps both old and new rows queryable.
    - Stable readers that do not support the updated index must ignore it and
      answer correctly via a full scan. Because this is the last type to
      migrate and it moves in 16.0.0, that is every released build so far --
      including the 15.x ones that already read every other row-address
      index. Stable writers without the row-address capability
      (`FLAG_ROW_ADDR_INDICES`, 15.0.0) must reject inserts and unsafe
      updates without changing the dataset; a 15.x writer has that capability
      and so maintains the index's coverage safely while still answering its
      own queries by scan.

    Without stable row ids the current build keeps writing the legacy
    posting-format version, which FtsIndex above checks every build keeps
    using. Both tests turn ASCII folding off so that the current build keeps
    writing those versions; AsciiFoldingPolicyFtsIndex checks the
    index_version 5 that a new index with folding is written at.
    """

    def __init__(self, path: Path):
        self.path = path

    def _supports_row_address_index(self) -> bool:
        return not self._running_in_old_venv or (
            _reader_supports_inverted_row_address_index(self.compat_version)
        )

    def create(self):
        """Create a stable-row-id dataset with an Inverted (FTS) index."""
        shutil.rmtree(self.path, ignore_errors=True)
        data = pa.table(
            {
                "idx": pa.array(range(1000)),
                "text": pa.array(
                    [f"document with words {i} and more text" for i in range(1000)]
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
        dataset.create_scalar_index("text", "INVERTED", **_old_format_fts_kwargs(self))

    def _assert_queryable(self, expect_index_used: bool):
        ds = lance.dataset(self.path)
        match_table = ds.to_table(
            full_text_query={"query": "words 7", "columns": ["text"]}
        )
        assert match_table.num_rows > 0
        assert 7 in match_table.column("idx").to_pylist()

        explain = ds.scanner(
            full_text_query={"query": "words 7", "columns": ["text"]}
        ).explain_plan()
        # "FlatMatchQuery" (the brute-force fallback) also contains
        # "MatchQuery" as a substring, so check its absence too.
        used_index = "MatchQuery" in explain and "FlatMatchQuery" not in explain
        if expect_index_used:
            assert used_index, "expected the Inverted index to be used"
        else:
            assert not used_index, (
                "an older build must not use an Inverted index in a format "
                "it does not understand -- it should fall back to a full scan"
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
                "text": pa.array([f"brand new document {new_key}"]),
            }
        )
        if self._running_in_old_venv and not _writer_supports_row_address_indices(
            self.compat_version
        ):
            _assert_row_address_writes_fenced(ds, data, self.compat_version)
            return
        ds.insert(data)
        # For the current build updating a legacy row-id-domain segment,
        # this must rebuild (not merge) the index -- see the class docstring.
        ds.optimize.optimize_indices()
        ds.optimize.compact_files()

        # A row-count match alone would still pass if the rebuild silently
        # left the column unindexed (a full scan gives the same counts), so
        # also check the index is used wherever the writer can read it. A 15.x
        # writer reaches here -- it understands `FLAG_ROW_ADDR_INDICES` and so
        # maintains coverage safely -- but still cannot read index_version 4,
        # so it keeps answering by scan.
        self._assert_queryable(expect_index_used=self._supports_row_address_index())
        ds = lance.dataset(self.path)
        match_table = ds.to_table(
            full_text_query={
                "query": f"brand new document {new_key}",
                "columns": ["text"],
            }
        )
        assert new_key in match_table.column("idx").to_pylist()


_HALF = "\u00bd"
# The first release that skips an index whose version it does not support
# (#4906); older releases would use a preserving segment as if it were
# historical.
_ASCII_FOLDING_POLICY_MIN_VERSION = "0.39.0"


def _ascii_folding_policy_versions():
    minimum = Version(_ASCII_FOLDING_POLICY_MIN_VERSION)
    return sorted(
        (
            v
            for v in {_ASCII_FOLDING_POLICY_MIN_VERSION, *compat_versions()}
            if Version(v) >= minimum
        ),
        key=Version,
    )


class _AsciiFoldingPolicyIndex(UpgradeDowngradeTest):
    """Shared body of the ASCII folding policy compatibility tests.

    The current build writes a new INVERTED or NGRAM index with the preserving
    ASCII folding policy, at the index version that selects it (INVERTED 5,
    NGRAM 2); the index stores nothing else about the policy. Released builds
    only fold historically and do not support those versions. The dataset does
    not use stable row ids, so no writer feature flag keeps released writers
    away from the index. The tests check that:

    - the current build folds the way each segment's version selects, and
      keeps a segment's version, and so its policy, when it adds data to the
      index;
    - a released reader ignores a preserving index and answers by scanning;
    - a released writer can append and compact, and afterwards the current
      build still answers correctly and every remaining segment keeps its
      preserving version (`test_ascii_folding_policy_after_older_writer`).

    Which build created the index is recorded beside the dataset, because a
    released build cannot report the policy and an update keeps it.
    """

    index_type = ""
    preserving_version = 0
    ascii_rows = []
    folded_rows = []

    def __init__(self, path: Path):
        self.path = path

    def _policy_file(self):
        return Path(f"{self.path}.policy")

    def _preserving(self):
        return self._policy_file().read_text() == "preserve_non_ascii"

    def create(self):
        shutil.rmtree(self.path, ignore_errors=True)
        rows = self.ascii_rows + self.folded_rows
        dataset = lance.write_dataset(
            pa.table({"idx": pa.array(range(len(rows))), "text": pa.array(rows)}),
            self.path,
            max_rows_per_file=100,
            data_storage_version=safe_data_storage_version(self.compat_version),
        )
        # Released builds fold historically; the current build writes a new
        # index with the preserving folding.
        dataset.create_scalar_index("text", self.index_type, name="text_idx")
        self._policy_file().write_text(
            "historical" if self._running_in_old_venv else "preserve_non_ascii"
        )

    def _open(self):
        # Dataset::load_manifest does not do retain_supported_indices, so an
        # older build only skips an unsupported index with no cache.
        session = lance.Session(index_cache_size_bytes=0, metadata_cache_size_bytes=0)
        return lance.dataset(self.path, session=session)

    def _segment_versions(self, ds):
        return [
            segment.index_version
            for index in ds.describe_indices()
            if index.name == "text_idx"
            for segment in index.segments
        ]

    def _assert_queryable(self, require_index):
        ds = self._open()
        preserving = self._preserving()
        self._assert_ascii_results(ds)
        if self._running_in_old_venv:
            if preserving:
                assert not self._uses_index(ds), (
                    "a released build must not use a preserving index -- it "
                    "should fall back to a full scan"
                )
            return
        versions = self._segment_versions(ds)
        if preserving:
            assert all(v == self.preserving_version for v in versions), versions
        else:
            assert all(v < self.preserving_version for v in versions), versions
        if require_index:
            assert versions
            assert self._uses_index(ds), "expected the index to be used"
        if preserving:
            # A historical index is not checked: releases before 7.0.0 folded
            # with the Lucene table (U+00BD to "1/2"), later ones with NFKD
            # (U+00BD to "12"), and the index does not record which.
            self._assert_preserved_results(ds)

    def check_read(self):
        self._assert_queryable(require_index=True)

    def check_write(self):
        ds = self._open()
        start = ds.count_rows()
        rows = [row.replace("cup", "jar") for row in self.folded_rows]
        ds.insert(
            pa.table(
                {
                    "idx": pa.array(range(start, start + len(rows))),
                    "text": pa.array(rows),
                }
            )
        )
        if not self._running_in_old_venv:
            ds.optimize.optimize_indices()
        ds.optimize.compact_files()
        self._assert_queryable(require_index=not self._running_in_old_venv)

    def check_after_older_writer(self):
        """Run by the current build after a released writer changed the data."""
        self._assert_queryable(require_index=False)


@compat_test(min_version=_ASCII_FOLDING_POLICY_MIN_VERSION)
class AsciiFoldingPolicyFtsIndex(_AsciiFoldingPolicyIndex):
    """INVERTED index with the preserving ASCII folding policy (index_version
    5); see `_AsciiFoldingPolicyIndex`. U+00BD folds to "1/2" under it and to
    "12" under the historical policy."""

    index_type = "INVERTED"
    preserving_version = 5
    ascii_rows = [f"document with words {i}" for i in range(300)]
    folded_rows = [f"{_HALF} cup", "12 cup"]

    def _matches(self, ds, query):
        table = ds.to_table(
            columns=["text"], full_text_query={"query": query, "columns": ["text"]}
        )
        return set(table.column("text").to_pylist())

    def _uses_index(self, ds):
        explain = ds.scanner(
            full_text_query={"query": "cup", "columns": ["text"]}
        ).explain_plan()
        # "FlatMatchQuery" (the brute-force fallback) also contains
        # "MatchQuery" as a substring, so check its absence too.
        return "MatchQuery" in explain and "FlatMatchQuery" not in explain

    def _texts(self, ds):
        return ds.to_table(columns=["text"]).column("text").to_pylist()

    def _assert_ascii_results(self, ds):
        texts = self._texts(ds)
        assert self._matches(ds, "cup") == {t for t in texts if t.endswith(" cup")}
        assert self._matches(ds, "words") == set(self.ascii_rows)

    def _assert_preserved_results(self, ds):
        texts = self._texts(ds)
        # "1/2", not "12": the number twelve does not match.
        assert self._matches(ds, _HALF) == {t for t in texts if t.startswith(_HALF)}


@compat_test(min_version=_ASCII_FOLDING_POLICY_MIN_VERSION)
class AsciiFoldingPolicyNgramIndex(_AsciiFoldingPolicyIndex):
    """NGRAM index with the preserving ASCII folding policy (format version 2);
    see `_AsciiFoldingPolicyIndex`. `contains` rechecks every candidate row, so
    the policy changes which rows the index proposes, not the answer."""

    index_type = "NGRAM"
    preserving_version = 2
    ascii_rows = [f"word{i}" for i in range(300)]
    folded_rows = [f"xa{_HALF}by cup", "xa12by cup"]

    def _contains(self, ds, needle):
        table = ds.to_table(columns=["text"], filter=f"contains(text, '{needle}')")
        return sorted(table.column("text").to_pylist())

    def _uses_index(self, ds):
        explain = ds.scanner(filter="contains(text, 'word7')").explain_plan()
        return "ScalarIndexQuery" in explain or "MaterializeIndex" in explain

    def _assert_ascii_results(self, ds):
        texts = ds.to_table(columns=["text"]).column("text").to_pylist()
        assert self._contains(ds, "word7") == sorted(t for t in texts if "word7" in t)
        assert self._contains(ds, "a12b") == sorted(t for t in texts if "a12b" in t)

    def _assert_preserved_results(self, ds):
        texts = ds.to_table(columns=["text"]).column("text").to_pylist()
        needle = f"a{_HALF}b"
        assert self._contains(ds, needle) == sorted(t for t in texts if needle in t)


@pytest.mark.compat
@pytest.mark.parametrize("version", _ascii_folding_policy_versions())
@pytest.mark.parametrize(
    "case_type", [AsciiFoldingPolicyFtsIndex, AsciiFoldingPolicyNgramIndex]
)
def test_ascii_folding_policy_after_older_writer(
    venv_factory, tmp_path, case_type, version
):
    """A released writer appends to and compacts a dataset that holds a
    preserving index it cannot read, with no writer feature flag to stop it.
    The current build must still answer correctly from what is left, and every
    remaining segment must keep its preserving version."""
    case = case_type(tmp_path / "data.lance")
    case.compat_version = version
    case.create()
    venv_factory.get_venv(version).execute_method(case, "check_write")
    case.check_after_older_writer()
