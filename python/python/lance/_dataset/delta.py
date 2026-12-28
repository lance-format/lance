# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Dataset version delta bindings."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, List, TypedDict

from ..util import sanitize_ts

if TYPE_CHECKING:
    import pyarrow as pa

    from ..util import ts_types
    from .transaction import Transaction


class DeltaChangeCounts(TypedDict):
    """Exact row counts for a dataset version range."""

    inserted: int
    updated: int
    deleted: int


class DatasetDelta:
    """
    A view of differences between two versions.

    Created by :meth:`LanceDataset.delta`.
    Provides convenient methods to stream inserted/updated rows or list transactions.
    """

    def __init__(self, delta):
        self._delta = delta

    def list_transactions(self) -> List[Transaction]:
        """
        List transactions in the range from begin_version + 1 to end_version.
        """
        return self._delta.list_transactions()

    def change_counts(self) -> DeltaChangeCounts:
        """Count row changes without reading user columns.

        Returns counts matching the inserted, updated, and deleted row streams.
        Counts describe the resolved end state, rather than the number of write
        operations. Rows inserted and later updated in the range count once as
        inserted. The range is resolved once, including open-ended date windows.
        Requires stable row IDs at both nonzero endpoints.

        For example, ``ds.delta(compared_against=1).change_counts()``.
        """
        return self._delta.change_counts()

    def get_inserted_rows(
        self, columns: list[str] | None = None
    ) -> pa.RecordBatchReader:
        """
        Stream rows inserted in the range and still present at the end version.

        Pass user column names, e.g. ``delta.get_inserted_rows(columns=["id"])``,
        to read only those columns from the end snapshot. By default all user
        columns are read. The result always includes ``_rowid``,
        ``_row_created_at_version``, and ``_row_last_updated_at_version``.
        Pass ``columns=[]`` for just these three columns.

        Raises ``ValueError`` if a column is unknown or either nonzero endpoint
        lacks stable row IDs.
        """
        return self._delta.get_inserted_rows(columns=columns)

    def get_updated_rows(
        self, columns: list[str] | None = None
    ) -> pa.RecordBatchReader:
        """
        Stream rows that existed at the start, changed in the range, and are
        still present at the end version.

        Pass user column names, e.g. ``delta.get_updated_rows(columns=["id"])``,
        to read those columns in the requested order from the end snapshot.
        The default, ``None``, reads all user columns. The reader always appends
        ``_rowid``, ``_row_created_at_version``, and
        ``_row_last_updated_at_version``. Pass ``columns=[]`` for just these columns.

        Raises ``ValueError`` when creating the reader if a column is unknown in
        the end snapshot or either nonzero endpoint lacks stable row IDs.
        """
        return self._delta.get_updated_rows(columns=columns)

    def get_upserted_rows(
        self, columns: list[str] | None = None
    ) -> pa.RecordBatchReader:
        """
        Stream rows inserted or updated in the range and still present at the
        end version. A row inserted and then updated in the range appears once.

        Pass user column names, e.g. ``delta.get_upserted_rows(columns=["id"])``,
        to read those columns in the requested order from the end snapshot.
        The default, ``None``, reads all user columns. The reader always appends
        ``_rowid``, ``_row_created_at_version``, and
        ``_row_last_updated_at_version``. Pass ``columns=[]`` for just these columns.

        Raises ``ValueError`` when creating the reader if a column is unknown in
        the end snapshot or either nonzero endpoint lacks stable row IDs.
        """
        return self._delta.get_upserted_rows(columns=columns)

    def get_deleted_row_ids(self) -> pa.RecordBatchReader:
        """
        Return a streaming RecordBatchReader of the row ids deleted in the range.

        The batches carry a single ``_rowid`` column. Requires stable row ids.
        """
        return self._delta.get_deleted_row_ids()

    def get_deleted_rows(
        self, columns: list[str] | None = None
    ) -> pa.RecordBatchReader:
        """
        Stream the deleted rows as of the begin version.

        Pass user column names, e.g. ``delta.get_deleted_rows(columns=["id"])``,
        to read those columns in the requested order from the begin snapshot.
        The default, ``None``, reads all user columns. The reader always appends
        ``_rowid``, ``_row_created_at_version``, and
        ``_row_last_updated_at_version`` from the begin snapshot. Pass
        ``columns=[]`` for just these columns.

        The deleted values are no longer in the end snapshot, so the begin
        version must still be retained while the reader is consumed. Requires
        stable row ids. Raises ``ValueError`` when creating the reader if a
        column is unknown in the begin snapshot or the range is invalid.

        The row ids match those from :meth:`get_deleted_row_ids`; output order
        is not guaranteed.
        """
        return self._delta.get_deleted_rows(columns=columns)


class _DatasetDeltaBuilder:
    """Internal builder for :class:`DatasetDelta`.

    This class is not part of the public API. Use :meth:`LanceDataset.delta` instead.
    """

    def __init__(self, builder):
        self._builder = builder

    def compared_against_version(self, version: int) -> "_DatasetDeltaBuilder":
        self._builder = self._builder.compared_against_version(version)
        return self

    def with_begin_version(self, version: int) -> "_DatasetDeltaBuilder":
        self._builder = self._builder.with_begin_version(version)
        return self

    def with_end_version(self, version: int) -> "_DatasetDeltaBuilder":
        self._builder = self._builder.with_end_version(version)
        return self

    def with_expected_begin_version(self, version: int) -> "_DatasetDeltaBuilder":
        self._builder = self._builder.with_expected_begin_version(version)
        return self

    def with_expected_end_version(self, version: int) -> "_DatasetDeltaBuilder":
        self._builder = self._builder.with_expected_end_version(version)
        return self

    def with_begin_date(self, timestamp: ts_types) -> "_DatasetDeltaBuilder":
        # `_as_utc` yields a microsecond datetime. The extension then covers
        # that whole microsecond before the full-precision Rust comparison.
        self._builder = self._builder.with_begin_date(_as_utc(timestamp))
        return self

    def with_end_date(self, timestamp: ts_types) -> "_DatasetDeltaBuilder":
        self._builder = self._builder.with_end_date(_as_utc(timestamp))
        return self

    def build(self) -> DatasetDelta:
        return DatasetDelta(self._builder.build())


def _as_utc(timestamp: ts_types) -> datetime:
    # versions() reports a naive local wall time. A tzinfo whose utcoffset()
    # is None is still naive, matching asof: interpret it as local wall time.
    # Aware values convert as instants. Rust still receives DateTime<Utc>.
    # `sanitize_ts` gives a plain datetime: a pandas Timestamp is a datetime too,
    # but `astimezone` fails on one without a time zone.
    timestamp = sanitize_ts(timestamp)
    if timestamp.utcoffset() is None:
        timestamp = timestamp.replace(tzinfo=None)
    return timestamp.astimezone(timezone.utc)
