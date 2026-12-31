# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

from __future__ import annotations

import copy
import operator
import uuid
from datetime import datetime, timedelta
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Iterable,
    Iterator,
    List,
    Literal,
    Optional,
    Union,
    cast,
)

import pyarrow as pa

from .dependencies import _PANDAS_AVAILABLE, _check_for_numpy, _check_for_pandas
from .dependencies import numpy as np
from .dependencies import pandas as pd
from .lance import _Hnsw, _KMeans, _parse_field_path

if TYPE_CHECKING:
    from pandas.api.typing import NaTType

    from . import LanceDataset

    # ``pd.Timestamp`` is a ``datetime``, but pandas types its constructor as
    # ``Timestamp | NaTType``; ``sanitize_ts`` rejects ``NaT`` at runtime.
    ts_types = Union[datetime, NaTType, str]

MetricType = Literal["l2", "euclidean", "dot", "cosine"]


def _whole_dataset(dataset: LanceDataset) -> LanceDataset:
    """The dataset without its default scan options.

    An index or a transform covers every row, so it must not read through a
    saved filter, limit or fragment selection. An index would leave the other
    rows out while it still reports them as indexed.
    """
    if getattr(dataset, "_default_scan_options", None):
        dataset = copy.copy(dataset)
        dataset._default_scan_options = None
    return dataset


def _take_batches(
    take: Callable[[Any], pa.RecordBatch], rows: Any
) -> List[pa.RecordBatch]:
    """Take ``rows``, in order, as one batch where possible.

    The rows of one batch share a dictionary per column, and the values of several
    fragments can be more than its keys address. The rows are then halved until
    each part fits.
    """
    try:
        return [take(rows)]
    except (OSError, RuntimeError, ValueError) as error:
        # The error type depends on `missing_row_policy`.
        overflows = "Dictionary key bigger than the key type" in str(error)
        if not overflows or len(rows) < 2:
            raise
    middle = len(rows) // 2
    return _take_batches(take, rows[:middle]) + _take_batches(take, rows[middle:])


def _check_take_indices(indices, name: str = "indices") -> None:
    """Reject negative or null take indices before they reach the bindings."""
    if isinstance(indices, (pa.Array, pa.ChunkedArray)):
        if indices.null_count:
            raise ValueError(f"{name} must not contain nulls")
        if pa.types.is_signed_integer(indices.type) and indices.null_count < len(
            indices
        ):
            import pyarrow.compute as pc

            smallest = pc.call_function("min", [indices]).as_py()
            if smallest < 0:
                raise ValueError(
                    f"{name} must be non-negative integers, got {smallest}"
                )
        return
    if _check_for_numpy(indices) and isinstance(indices, np.ndarray):
        if np.issubdtype(indices.dtype, np.signedinteger) and indices.size:
            smallest = indices.min()
            if smallest < 0:
                raise ValueError(
                    f"{name} must be non-negative integers, got {smallest}"
                )
        return
    if isinstance(indices, range):
        # A range is monotonic, so its smallest value is its first or last.
        if len(indices) and min(indices[0], indices[-1]) < 0:
            smallest = min(indices[0], indices[-1])
            raise ValueError(f"{name} must be non-negative integers, got {smallest}")
        return
    if isinstance(indices, (list, tuple)):
        for i in indices:
            if i is None:
                raise ValueError(f"{name} must not contain nulls")
            is_integer = isinstance(i, int) or (
                _check_for_numpy(i) and isinstance(i, np.integer)
            )
            if is_integer and i < 0:
                raise ValueError(f"{name} must be non-negative integers, got {i}")


def _check_io_parallelism(io_parallelism) -> Optional[int]:
    """Return a take's ``io_parallelism`` as an int, or raise if it is invalid."""
    if io_parallelism is None:
        return None
    if isinstance(io_parallelism, bool):
        raise TypeError("io_parallelism must be an integer, not bool")
    try:
        io_parallelism = operator.index(io_parallelism)
    except TypeError as err:
        raise TypeError("io_parallelism must be an integer") from err
    if io_parallelism <= 0:
        raise ValueError("io_parallelism must be greater than 0")
    return io_parallelism


def _normalize_metric_type(metric_type: str) -> MetricType:
    normalized = metric_type.lower()
    if normalized == "euclidean":
        normalized = "l2"
    if normalized not in {"l2", "dot", "cosine"}:
        raise ValueError(f"Invalid metric_type: {metric_type}")
    return cast("MetricType", normalized)


def sanitize_ts(ts: ts_types) -> datetime:
    """Returns a python datetime object from various timestamp input types."""
    if isinstance(ts, str):
        if not _PANDAS_AVAILABLE:
            try:
                return datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")
            except ValueError:
                raise ValueError(
                    f"Failed to parse timestamp string {ts}. Try installing Pandas."
                ) from None
        ts = pd.to_datetime(ts)
    if _check_for_pandas(ts):
        # ``NaT`` subclasses ``datetime`` but compares false against every version.
        if ts is pd.NaT:
            raise ValueError("NaT is not a valid version timestamp")
        if isinstance(ts, pd.Timestamp):
            ts = ts.to_pydatetime()
    if isinstance(ts, datetime):
        return ts
    raise TypeError(f"Unrecognized version timestamp {ts} of type {type(ts)}")


def td_to_micros(td: timedelta) -> int:
    """Returns the number of microseconds in a timedelta object."""
    return round(td / timedelta(microseconds=1))


def _normalize_index_segment_ids(
    index_segments: Optional[Iterable[Union[str, uuid.UUID]]],
) -> Optional[List[str]]:
    """Normalize a physical index segment selection to a list of UUID strings."""
    if index_segments is None:
        return None
    if isinstance(index_segments, (str, uuid.UUID)):
        raise TypeError(
            "index_segments must be an iterable of str or uuid.UUID, "
            f"not a single {type(index_segments)}."
        )
    segment_ids = []
    for segment_id in index_segments:
        if isinstance(segment_id, (str, uuid.UUID)):
            segment_ids.append(str(segment_id))
        else:
            raise TypeError(
                "index_segments must be an iterable of str or uuid.UUID. "
                f"Got {type(segment_id)} instead."
            )
    return segment_ids


class KMeans:
    """KMean model for clustering.

    It works with 2-D arrays of float32 type,
    and support distance metrics: "l2", "cosine", "dot".

    Note, you must train the kmeans model by calling :meth:`fit` before
    calling :meth:`predict`.
    Calling `fit()` again will reset the model.

    Currently, the initial centroids are initialized randomly. ``kmean++``
    is implemented but not exposed yet.

    Examples
    --------
    >>> import numpy as np
    >>> import lance
    >>> data = np.random.randn(1000, 128).astype(np.float32)
    >>> kmeans = lance.util.KMeans(8, metric_type="l2")
    >>> kmeans.fit(data)
    >>> centroids = np.stack(kmeans.centroids.to_numpy(zero_copy_only=False))
    >>> clusters = kmeans.predict(data)
    """

    def __init__(
        self,
        k: int,
        metric_type: MetricType = "l2",
        max_iters: int = 50,
        centroids: Optional[pa.FixedSizeListArray] = None,
    ):
        """Create a KMeans model.

        Parameters
        ----------
        k: int
            The number of clusters to create.
        metric_type: str, default="l2"
            The metric to use for calculating distances between vectors.
            Supported distance metrics: "l2", "cosine", "dot". "cosine"
            normalizes the vectors to unit length and clusters them with "l2",
            so ``predict`` normalizes its input the same way.
        max_iters: int
            The maximum number of iterations to run the KMeans algorithm. Default: 50.
        centroids (pyarrow.FixedSizeListArray, optional.) – Provide existing centroids.
        """
        metric_type = _normalize_metric_type(metric_type)
        self.k = k
        self._metric_type = metric_type
        self._kmeans = _KMeans(
            k, metric_type, max_iters=max_iters, centroids_arr=centroids
        )

    def __repr__(self) -> str:
        return f"lance.KMeans(k={self.k}, metric_type={self._metric_type})"

    @property
    def centroids(self) -> Optional[pa.FixedShapeTensorArray]:
        """Returns the centroids of the model,

        Returns None if the model is not trained.
        """
        ret = self._kmeans.centroids()
        if ret is None:
            return None

        shape = (ret.type.list_size,)
        tensor_type = pa.fixed_shape_tensor(ret.type.value_type, shape)
        ret = pa.FixedShapeTensorArray.from_storage(tensor_type, ret)
        return ret

    def _to_fixed_size_list(self, data: pa.Array) -> pa.FixedSizeListArray:
        if isinstance(data, pa.FixedSizeListArray):
            if data.type.value_type != pa.float32():
                raise ValueError(
                    f"Array must be float32 type, got: {data.type.value_type}"
                )
            return data
        elif isinstance(data, pa.FixedShapeTensorArray):
            if len(data.type.shape) != 1:
                raise ValueError(
                    f"Fixed shape tensor array must be a 1-D array, "
                    f"got {len(data.type.shape)}-D"
                )
            return self._to_fixed_size_list(data.storage)
        elif _check_for_numpy(data) and isinstance(data, np.ndarray):
            if len(data.shape) != 2:
                raise ValueError(
                    f"Numpy array must be a 2-D array, got {len(data.shape)}-D"
                )
            elif data.dtype != np.float32:
                raise ValueError(f"Numpy array must be float32 type, got: {data.dtype}")

            inner_arr = pa.array(data.reshape((-1,)), type=pa.float32())
            return pa.FixedSizeListArray.from_arrays(inner_arr, data.shape[1])
        else:
            raise ValueError("Data must be a FixedSizeListArray, Tensor or numpy array")

    def fit(
        self, data: Union[pa.FixedSizeListArray, "pa.FixedShapeTensorArray", np.ndarray]
    ):
        """Fit the model to the data.

        Parameters
        ----------
        data: pa.FixedSizeListArray, pa.FixedShapeTensorArray, np.ndarray
            The data to fit the model to. Must be a 2-D array of float32 type.
        """
        arr = self._to_fixed_size_list(data)
        self._kmeans.fit(arr)

    def predict(
        self, data: Union[pa.FixedSizeListArray, "pa.FixedShapeTensorArray", np.ndarray]
    ) -> pa.UInt32Array:
        """Predict the cluster for each vector in the data.

        A null vector or a vector with a null coordinate gets a null cluster ID.
        """
        arr = self._to_fixed_size_list(data)
        return self._kmeans.predict(arr)


def validate_vector_index(
    dataset,
    column: str,
    refine_factor: int = 5,
    sample_size: Optional[int] = None,
    pass_threshold: float = 1.0,
):
    """Run in-sample queries and make sure that the recall
    for k=1 is very high (should be near 100%).

    For a cosine multivector index, each sampled document supplies one query
    containing its finite, nonzero token vectors. Documents without such a
    token are skipped. Self-distance is checked per query token because the
    multivector distance sums the best match for each token.

    Parameters
    ----------
    dataset: LanceDataset
        The dataset to sanity check.
    column: str
        The column name of the vector column.
    refine_factor: int, default=5
        The refine factor to use for the nearest neighbor query.
    sample_size: int, optional
        The number of vectors to sample from the dataset.
        If None, the entire dataset will be used.
    pass_threshold: float, default=1.0
        The minimum fraction of vectors that must pass the sanity check.
        If less than this fraction of vectors pass, a ValueError will be raised.
    """

    dataset = _whole_dataset(dataset)
    data = (
        dataset.to_table(columns=[column])
        if sample_size is None
        else dataset.sample(sample_size, columns=[column])
    )
    vectors = _extract_column(data, column)
    multivector = pa.types.is_list(vectors.type) and pa.types.is_fixed_size_list(
        vectors.type.value_type
    )
    vecs = (
        (_multivector_query(row) for row in vectors)
        if multivector
        else vectors.to_numpy(zero_copy_only=False)
    )
    passes = 0
    total = len(vectors)
    metric = _index_metric(dataset, column)

    for vec in vecs:
        # Cosine also excludes zero vectors because they have no direction.
        if (
            vec is None
            or np.isnan(vec).any()
            or (metric == "cosine" and not np.any(vec))
        ):
            total -= 1
            continue
        nearest = {
            "column": column,
            "q": vec,
            "k": 1,
            "nprobes": 1,
            "refine_factor": refine_factor,
        }
        if metric is not None:
            # Query the index whose metric the check below expects, when the
            # column has indices with different metrics.
            nearest["metric"] = metric
        distances = dataset.to_table(columns=["_distance"], nearest=nearest)
        distance = distances["_distance"][0].as_py()
        if metric == "dot":
            # The dot distance of a vector to itself is 1 - |v|^2, not 0, and
            # a longer vector may be nearer still. Pass when the result is at
            # least as near as the query vector itself. The engine computes
            # float16 and bfloat16 distances in float32, so the reference does too.
            vec32 = vec.astype(np.float32)
            self_distance = 1.0 - float(np.dot(vec32, vec32))
            tolerance = 1e-5 * max(1.0, abs(self_distance))
            passes += 1 if distance <= self_distance + tolerance else 0
        else:
            tolerance = 1e-6 * len(vec) if multivector else 1e-6
            passes += 1 if abs(distance) < tolerance else 0

    if total == 0:
        return
    if passes / total < pass_threshold:
        raise ValueError(
            f"Vector index failed sanity check, only {passes}/{total} passed"
        )


def _multivector_query(row: pa.ListScalar):
    if not row.is_valid:
        return None
    tokens = row.values
    # Flatten skips null token lists and respects the document's slice.
    values = tokens.flatten().to_numpy(zero_copy_only=False)
    vectors = values.reshape(-1, tokens.type.list_size)
    usable = np.isfinite(vectors).all(axis=1) & vectors.any(axis=1)
    if not usable.any():
        return None
    return vectors if usable.all() else vectors[usable]


def _extract_column(data: pa.Table, column: str):
    """Extract a top-level or nested struct column from ``data``."""
    if column in data.column_names:
        return data[column]
    segments = _parse_field_path(column)
    col = data[segments[0]]
    if len(segments) > 1:
        import pyarrow.compute as pc

        return pc.call_function(
            "struct_field", [col], pc.StructFieldOptions(segments[1:])
        )
    return col


def _index_metric(dataset, column: str) -> Optional[str]:
    """Return the lower-case metric of the vector index on ``column``, if known."""
    path = _parse_field_path(column)
    for index in dataset.describe_indices():
        if any(_parse_field_path(name) == path for name in index.field_names):
            metric = (index.details or {}).get("metric_type")
            if isinstance(metric, str):
                return metric.lower()
    return None


class HNSW:
    _hnsw: _Hnsw

    def __init__(self, hnsw) -> None:
        self._hnsw = hnsw

    @staticmethod
    def build(
        vectors_array: Iterator[pa.Array],
        max_level=7,
        m=20,
        ef_construction=100,
    ) -> HNSW:
        hnsw = _Hnsw.build(
            vectors_array,
            max_level,
            m,
            ef_construction,
        )
        return HNSW(hnsw)

    def to_lance_file(self, file_path):
        self._hnsw.to_lance_file(file_path)

    def vectors(self) -> pa.Array:
        return self._hnsw.vectors()


def _target_partition_size_to_num_partitions(
    num_rows: int, target_partition_size: Optional[int]
) -> int:
    if target_partition_size is None:
        target_partition_size = 8192
    num_partitions = num_rows // target_partition_size
    return min(max(1, num_partitions), 4096)
