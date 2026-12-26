# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

from __future__ import annotations

import copy
import os
import pickle
import sqlite3
from contextlib import closing, suppress
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    NamedTuple,
    Optional,
    Set,
    Union,
)

import pyarrow as pa

from .blob import BlobType
from .dependencies import (
    _check_for_pandas,
)
from .dependencies import pandas as pd
from .lance import _parse_field_path
from .types import _coerce_reader, _rebase_nested_structs
from .util import _whole_dataset

if TYPE_CHECKING:
    from pathlib import Path

    from .dataset import LanceDataset, LanceFragment
    from .types import ReaderLike


class BatchUDF:
    """A user-defined function that can be passed to :meth:`LanceDataset.add_columns`.

    Use :func:`lance.add_columns_udf` decorator to wrap a function with this class.
    """

    def __init__(
        self,
        func: Callable[[pa.RecordBatch], Any],
        output_schema: Optional[pa.Schema] = None,
        checkpoint_file: Optional[Union[str, Path]] = None,
    ) -> None:
        self.func = func
        self.output_schema = output_schema
        # A schema inferred from a sample only validates the results.
        self._is_schema_inferred = False
        self.cache: Optional[BatchUDFCheckpoint]
        if checkpoint_file is not None:
            self.cache = BatchUDFCheckpoint(checkpoint_file)
        else:
            self.cache = None

    def __call__(self, batch: pa.RecordBatch) -> Any:
        # Directly call inner function. This is to allow the user to test the
        # function and have it behave exactly as it was written.
        return self.func(batch)

    def _call(self, batch: pa.RecordBatch) -> pa.RecordBatch:
        if self.output_schema is None:
            raise ValueError(
                "output_schema must be provided when using a function that "
                "returns a RecordBatch"
            )
        result = self.func(batch)

        if _check_for_pandas(result):
            if isinstance(result, pd.DataFrame):
                result = pa.RecordBatch.from_pandas(result)
                if not self._is_schema_inferred:
                    result = _cast_to_declared_schema(result, self.output_schema)
        assert result.schema == self.output_schema, (
            f"Output schema of function does not match the expected schema. "
            f"Expected:\n{self.output_schema}\nGot:\n{result.schema}"
        )
        return _rebase_nested_structs(result)


def _cast_to_declared_schema(
    batch: pa.RecordBatch, schema: pa.Schema
) -> pa.RecordBatch:
    """Cast the types pandas data was inferred as to the ones the user declared.

    They differ when a batch holds nulls, or when pandas stores strings as
    ``large_string``. A batch with other columns or struct fields, or with a
    nested value of another kind of container than declared, is returned as it
    is, because a cast could drop data the schema lacks.
    """
    if batch.schema.names != schema.names or any(
        _cast_may_drop_fields(source, target)
        for source, target in zip(batch.schema.types, schema.types)
    ):
        return batch
    # Casting from the inferred types, rather than building the arrays with the
    # declared ones, is what rejects values such as 1.5 for an integer list.
    arrays = [
        column.cast(field.type, safe=True) for column, field in zip(batch, schema)
    ]
    return pa.RecordBatch.from_arrays(arrays, schema=schema)


def _cast_may_drop_fields(source: pa.DataType, target: pa.DataType) -> bool:
    """Whether casting ``source`` to ``target`` could drop part of the data.

    A struct field that ``target`` lacks would be dropped, and so would a
    nested value cast to another kind of container (such as a map to a list of
    structs), so such casts are not attempted.
    """
    # A cast converts the storage of an extension type, which may itself be an
    # extension type, so compare the innermost storage.
    while isinstance(source, pa.BaseExtensionType):
        source = source.storage_type
    while isinstance(target, pa.BaseExtensionType):
        target = target.storage_type
    if not pa.types.is_nested(source):
        return False
    if pa.types.is_struct(source) and pa.types.is_struct(target):
        targets = {field.name: field.type for field in target}
        return any(
            field.name not in targets
            or _cast_may_drop_fields(field.type, targets[field.name])
            for field in source
        )
    if pa.types.is_map(source) and pa.types.is_map(target):
        return _cast_may_drop_fields(
            source.key_type, target.key_type
        ) or _cast_may_drop_fields(source.item_type, target.item_type)
    if _is_list_like(source) and _is_list_like(target):
        return _cast_may_drop_fields(source.value_type, target.value_type)
    return True


# PyArrow 14 and 15 lack the list-view predicates.
_PA_IS_LIST_VIEW = getattr(pa.types, "is_list_view", None)
_PA_IS_LARGE_LIST_VIEW = getattr(pa.types, "is_large_list_view", None)


def _is_list_like(data_type: pa.DataType) -> bool:
    return (
        pa.types.is_list(data_type)
        or pa.types.is_large_list(data_type)
        or pa.types.is_fixed_size_list(data_type)
        or (_PA_IS_LIST_VIEW is not None and _PA_IS_LIST_VIEW(data_type))
        or (_PA_IS_LARGE_LIST_VIEW is not None and _PA_IS_LARGE_LIST_VIEW(data_type))
    )


def batch_udf(
    output_schema: Optional[pa.Schema] = None,
    checkpoint_file: Optional[Union[str, Path]] = None,
) -> Callable[[Callable[[pa.RecordBatch], Any]], BatchUDF]:
    """
    Create a user defined function (UDF) that adds columns to a dataset.

    This function is used to add columns to a dataset. It takes a function that
    takes a single argument, a RecordBatch, and returns a RecordBatch. The
    function is called once for each batch in the dataset. The function should
    not modify the input batch, but instead create a new batch with the new
    columns added.

    Without a ``checkpoint_file``, batches from different fragments may reach the
    function out of order. Batches within a fragment stay in order, and calls never
    overlap. Do not rely on state that assumes dataset order, such as a running row
    counter. To get batches in dataset order, set ``checkpoint_file``.

    Parameters
    ----------
    output_schema : Schema, optional
        The schema of the output RecordBatch. This is used to validate the
        output of the function. If not provided, the schema of the first output
        RecordBatch will be used. The columns of a returned pandas DataFrame are
        converted to the types in this schema, and a value that does not fit its
        type, such as 1.5 for an integer column, raises an error.
    checkpoint_file : str or Path, optional
        If specified, this file will be used as a cache for unsaved results of
        this UDF. If the process fails, and you call add_columns again with this
        same file, it will resume from the last saved state. This is useful for
        long running processes that may fail and need to be resumed. This file
        may get very large. It will hold up to an entire data files' worth of
        results on disk, which can be multiple gigabytes of data.
        Resume with the same UDF, dataset snapshot, read columns, output schema,
        and batch size. Reusing results for a different input raises an error;
        use a new checkpoint file for a changed invocation. Checkpoints without
        input-context metadata must also be replaced.

    Returns
    -------
    AddColumnsUDF
    """

    def inner(func: Callable[[pa.RecordBatch], Any]) -> BatchUDF:
        return BatchUDF(func, output_schema, checkpoint_file)

    return inner


class BatchUDFCheckpoint:
    """A cache for BatchUDF results to avoid recomputation.

    This is backed by a SQLite database.
    """

    class BatchInfo(NamedTuple):
        fragment_id: int
        batch_index: int

    def __init__(self, path):
        self.path = path
        self._connect().close()

    def _connect(self) -> sqlite3.Connection:
        """Open the database, creating its tables if they are missing.

        They are missing on first use, and when the UDF is applied again after
        :meth:`cleanup` removed the file.
        """
        # We don't re-use the connection because it's not thread safe.
        # Each method creates and closes its own connection.
        # Note: sqlite3's context manager only handles transactions, not connection
        # closing. We use closing() to ensure connections are closed, which is
        # required on Windows to avoid file locking issues.
        conn = sqlite3.connect(self.path)
        try:
            # One table to store the results for each batch.
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS batches
                (fragment_id INT, batch_index INT, result BLOB)
                """
            )
            # One table to store fully written (but not committed) fragments.
            conn.execute(
                "CREATE TABLE IF NOT EXISTS fragments (fragment_id INT, data BLOB)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS batches_lookup "
                "ON batches(fragment_id, batch_index)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS fragments_lookup ON fragments(fragment_id)"
            )
            conn.commit()
        except BaseException:
            conn.close()
            raise
        return conn

    def cleanup(self):
        # An update without fragments never opens the database.
        with suppress(FileNotFoundError):
            os.remove(self.path)

    def get_batch(self, info: BatchInfo) -> Optional[pa.RecordBatch]:
        with closing(self._connect()) as conn:
            cursor = conn.execute(
                "SELECT result FROM batches WHERE fragment_id = ? AND batch_index = ?",
                (info.fragment_id, info.batch_index),
            )
            row = cursor.fetchone()
            if row is not None:
                return pickle.loads(row[0])
            return None

    def insert_batch(self, info: BatchInfo, batch: pa.RecordBatch):
        with closing(self._connect()) as conn:
            conn.execute(
                "INSERT INTO batches (fragment_id, batch_index, result) "
                "VALUES (?, ?, ?)",
                (info.fragment_id, info.batch_index, pickle.dumps(batch)),
            )
            conn.commit()

    def get_fragment(self, fragment_id: int) -> Optional[str]:
        """Retrieves a fragment as a JSON string."""
        with closing(self._connect()) as conn:
            cursor = conn.execute(
                "SELECT data FROM fragments WHERE fragment_id = ?", (fragment_id,)
            )
            row = cursor.fetchone()
            if row is not None:
                return row[0]
            return None

    def insert_fragment(self, fragment_id: int, fragment: str):
        """Save a JSON string of a fragment to the cache."""
        with closing(self._connect()) as conn:
            conn.execute(
                "INSERT INTO fragments (fragment_id, data) VALUES (?, ?)",
                (fragment_id, fragment),
            )
            # Clear all batches for the fragment
            conn.execute("DELETE FROM batches WHERE fragment_id = ?", (fragment_id,))
            conn.commit()


def _blob_kinds(field: pa.Field) -> Set[str]:
    """The kinds of blobs, "legacy" and "v2", that a field of a dataset holds."""
    data_type = field.type
    if isinstance(data_type, BlobType):
        return {"v2"}
    if pa.types.is_struct(data_type):
        children = [data_type.field(i) for i in range(data_type.num_fields)]
    elif pa.types.is_map(data_type):
        children = [data_type.key_field, data_type.item_field]
    elif _is_list_like(data_type):
        children = [data_type.value_field]
    else:
        return {"legacy"} if _is_legacy_blob(field) else set()
    return set().union(*map(_blob_kinds, children))


def _is_legacy_blob(field: pa.Field) -> bool:
    return b"lance-encoding:blob" in (field.metadata or {}) and (
        pa.types.is_binary(field.type) or pa.types.is_large_binary(field.type)
    )


def _with_blob_bytes(
    column: pa.Array,
    field: pa.Field,
    path: str,
    read_blob: Callable[[str], Optional[bytes]],
    read_list: Optional[Callable[[str], pa.Array]],
) -> pa.Array:
    """Replace the descriptions of legacy blobs in a sampled row by their bytes.

    ``field`` is the field of the dataset for ``column``, and ``path`` its name.
    Without ``read_list``, blobs inside lists and maps keep their descriptions.
    """
    if "legacy" not in _blob_kinds(field):
        return column
    if _is_legacy_blob(field):
        return pa.array([read_blob(path)], field.type)
    if not pa.types.is_struct(field.type):
        return read_list(path) if read_list else column
    children, fields = [], []
    for i in range(field.type.num_fields):
        child = field.type.field(i)
        array = _with_blob_bytes(
            column.field(i),
            child,
            f"{path}.{_quoted(child.name)}",
            read_blob,
            read_list,
        )
        children.append(array)
        fields.append(column.type.field(i).with_type(array.type))
    return pa.StructArray.from_arrays(children, fields=fields, mask=column.is_null())


def _quoted(name: str) -> str:
    return f"`{name.replace('`', '``')}`"


def _select_paths(
    column: pa.Array, field: pa.Field, paths: List[List[str]]
) -> pa.Array:
    """Keep the struct fields of ``column`` that ``paths`` select, in that order.

    An empty path selects every field. A list, a map or the description of a
    blob is returned whole.
    """
    is_blob = b"lance-encoding:blob" in (field.metadata or {})
    if not any(paths) or is_blob or not pa.types.is_struct(column.type):
        return column
    indices = {child.name: i for i, child in enumerate(column.type)}
    children, fields = [], []
    for name in dict.fromkeys(n for path in paths for n in (path[:1] or indices)):
        if name not in indices:
            raise ValueError(f"No field named {name!r} in {column.type}")
        rest = [path[1:] for path in paths if path[:1] in ([], [name])]
        selected = column.type.field(indices[name])
        child = _select_paths(column.field(indices[name]), selected, rest)
        children.append(child)
        fields.append(selected.with_type(child.type))
    return pa.StructArray.from_arrays(children, fields=fields, mask=column.is_null())


def normalize_transform(
    udf_like: Dict[str, str] | BatchUDF | ReaderLike,
    data_source: LanceDataset | LanceFragment,
    read_columns: Optional[List[str]] = None,
    reader_schema: Optional[pa.Schema] = None,
):
    # A transform runs on every row and column, so infer its schema from the
    # same batches and not through the dataset's default scan options.
    options = getattr(data_source, "_default_scan_options", None) or {}
    all_binary = options.get("blob_handling") == "all_binary"
    data_source = _whole_dataset(data_source)

    def first_batch() -> pa.RecordBatch:
        # A transform gets a nested path such as ``s.x`` as a struct ``s`` with
        # the field ``x``. A scan returns a column ``s.x``, so sample all of ``s``.
        selected = [] if read_columns is None else list(read_columns)
        paths: Dict[str, List[List[str]]] = {}
        for col in selected:
            if col not in ("_rowid", "_rowaddr"):
                name, *path = _parse_field_path(col)
                paths.setdefault(name, []).append(path)
        batch = sample_columns(
            None if read_columns is None else list(paths),
            with_row_id="_rowid" in selected,
            with_row_address="_rowaddr" in selected,
        )
        if not any(path for selection in paths.values() for path in selection):
            return batch
        columns = [
            _select_paths(column, field, paths.get(field.name, [[]]))
            for field, column in zip(batch.schema, batch.columns)
        ]
        fields = [f.with_type(c.type) for f, c in zip(batch.schema, columns)]
        schema = pa.schema(fields, metadata=batch.schema.metadata)
        return pa.RecordBatch.from_arrays(columns, schema=schema)

    def sample_columns(read_columns, **row_ids) -> pa.RecordBatch:
        def sample(columns, **options):
            for batch in data_source.to_batches(columns=columns, limit=1, **options):
                # Legacy files give an empty batch for a row group without live rows.
                if batch.num_rows > 0:
                    return batch
            raise ValueError(
                "Cannot infer the output schema of the transform, because there are "
                "no rows to call it with. Set the schema with "
                "lance.batch_udf(output_schema=...)."
            )

        # A transform gets the bytes of legacy blobs, but the descriptions of
        # Blob v2 columns. One scan can read only one of these for all columns.
        source = {field.name: field for field in data_source.schema}
        lower_names = {name.lower() for name in source}

        def column_expr(name: str) -> str:
            # Literal column names bypass SQL quoting (avoiding backtick-named
            # sibling collisions) except "*", which SQL treats as a wildcard.
            if name in source and name != "*":
                return name
            expr = _quoted(name)
            while expr.lower() in lower_names:
                expr = f"({expr})"
            return expr

        kinds = {name: _blob_kinds(field) for name, field in source.items()}
        found = set().union(*kinds.values())
        projected = (
            None
            if read_columns is None
            else {name: column_expr(name) for name in read_columns}
        )
        batch = sample(
            projected,
            **row_ids,
            blob_handling="all_binary" if found == {"legacy"} else None,
        )
        names = [n for n in batch.schema.names if "legacy" in kinds.get(n, ())]
        if "v2" not in found or not names:
            return batch

        arrays = {}
        legacy = [name for name in names if "v2" not in kinds[name]]
        if legacy:
            blobs = sample(
                {n: column_expr(n) for n in legacy}, blob_handling="all_binary"
            )
            arrays.update(zip(legacy, blobs.columns))
        mixed = [name for name in names if "v2" in kinds[name]]
        if mixed:
            is_dataset = hasattr(data_source, "read_blobs")
            dataset = data_source if is_dataset else data_source._ds
            address = sample([], with_row_address=True).column(0).to_pylist()

            def read_blob(path: str) -> Optional[bytes]:
                return dataset.read_blobs(path, addresses=address)[0][1]

            def read_list(path: str) -> pa.Array:
                expr = path
                while expr.lower() in lower_names:
                    expr = f"({expr})"
                columns = [path] if expr == path else {path: expr}
                return sample(columns, blob_handling="all_binary").column(0)

            for name in mixed:
                # Reading a list can also open the files of a Blob v2 in its
                # column, so do that only if the caller asked for all bytes.
                arrays[name] = _with_blob_bytes(
                    batch[name],
                    source[name],
                    _quoted(name),
                    read_blob,
                    read_list if all_binary else None,
                )
        fields = [
            f.with_type(arrays[f.name].type) if f.name in arrays else f
            for f in batch.schema
        ]
        schema = pa.schema(fields, metadata=batch.schema.metadata)
        columns = [arrays.get(f.name, c) for f, c in zip(fields, batch.columns)]
        return pa.RecordBatch.from_arrays(columns, schema=schema)

    if isinstance(udf_like, BatchUDF):
        if udf_like.output_schema is None:
            # Infer the schema based on the first batch
            sample_batch = udf_like(first_batch())
            if _check_for_pandas(sample_batch) and isinstance(
                sample_batch, pd.DataFrame
            ):
                sample_batch = pa.RecordBatch.from_pandas(sample_batch)
            # The inferred schema belongs to this data source, so keep it off
            # the caller's UDF, which may be applied to another one.
            inferred = copy.copy(udf_like)
            inferred.output_schema = sample_batch.schema
            inferred._is_schema_inferred = True
            return inferred

        return udf_like
    elif isinstance(udf_like, dict):
        for k, v in udf_like.items():
            if not isinstance(k, str):
                raise TypeError(f"Column names must be a string. Got {type(k)}")
            if not isinstance(v, str):
                raise TypeError(f"Column expressions must be a string. Got {type(v)}")

        return udf_like
    # Is this a callable/function that is not a BatchUDF?  If so, wrap in a BatchUDF
    elif callable(udf_like):
        batch = first_batch()
        try:
            sample_batch = udf_like(batch)
            if _check_for_pandas(sample_batch) and isinstance(
                sample_batch, pd.DataFrame
            ):
                sample_batch = pa.RecordBatch.from_pandas(sample_batch)
            udf_like = BatchUDF(udf_like, output_schema=sample_batch.schema)
            udf_like._is_schema_inferred = True

            return udf_like
        except Exception as inner_err:
            raise TypeError(
                "transforms must be a BatchUDF, dict, map function, or ReaderLike "
                f"value.  Received {type(udf_like)}, which is callable, but gave "
                f"an error when called with a batch of data: {inner_err}"
            )
    # Last thing we check is to see if we can coerce into a RecordBatchReader
    else:
        try:
            reader = _coerce_reader(udf_like, reader_schema)
            return reader

        except TypeError as inner_err:
            raise TypeError(
                "transforms must be a BatchUDF, dict, map function, or ReaderLike  "
                f"value.  Received {type(udf_like)}.  Could not coerce to a "
                f"reader: {inner_err}"
            )
