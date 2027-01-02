# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Embedding vector utilities"""

from __future__ import annotations

import operator
import re
import tempfile
from typing import TYPE_CHECKING, Any, Iterable, List, Optional, Tuple, Union

import pyarrow as pa

from . import write_dataset
from .dependencies import (
    _check_for_numpy,
    torch,
)
from .dependencies import numpy as np
from .lance import _parse_field_path
from .log import LOGGER
from .udf import _quoted
from .util import (
    MetricType,
    _normalize_index_segment_ids,
    _normalize_metric_type,
    _whole_dataset,
)

if TYPE_CHECKING:
    import uuid
    from pathlib import Path

    from . import LanceDataset


def _normalize_vectors(vectors, ndim):
    if ndim is None:
        if isinstance(vectors, np.ndarray) and vectors.ndim == 2 and len(vectors) == 0:
            ndim = vectors.shape[1]
        else:
            try:
                first = next(iter(vectors))
            except StopIteration:
                raise ValueError(
                    "Cannot infer vector dimensionality from empty input; "
                    "pass ndim explicitly"
                ) from None
            ndim = len(first)
    values = np.array(vectors, dtype="float32", order="C").ravel()
    return pa.FixedSizeListArray.from_arrays(values, list_size=ndim)


def _validate_ndim(values, ndim):
    array_type = type(values)
    if (array_type is np.ndarray or array_type is np.memmap) and values.ndim == 2:
        # All rows of a rectangular matrix have the same width.
        if ndim is None:
            return values.shape[1]
        values = values[:1]
    for v in values:
        if ndim is None:
            ndim = len(v)
        else:
            if ndim != len(v):
                raise ValueError(f"Expected {ndim} dimensions but got {len(v)} for {v}")
    return ndim


def vec_to_table(
    data: Union[dict, list, np.ndarray],
    names: Optional[Union[str, list]] = None,
    ndim: Optional[int] = None,
    check_ndim: bool = True,
) -> pa.Table:
    """
    Create a pyarrow Table containing vectors.
    Vectors are created as FixedSizeListArray's in pyarrow with Float32 values.

    Examples
    --------
    >>> import numpy as np
    >>> np.random.seed(0)
    >>> from lance.vector import vec_to_table
    >>> dd = {"vector0": np.random.randn(10), "vector1": np.random.randn(10)}
    >>> vec_to_table(dd)
    pyarrow.Table
    id: string
    vector: fixed_size_list<item: float>[10]
      child 0, item: float
    ----
    id: [["vector0","vector1"]]
    vector: [[[1.7640524,0.4001572,0.978738,2.2408931,1.867558,-0.9772779,0.95008844,\
-0.1513572,-0.10321885,0.41059852],[0.14404356,1.4542735,0.7610377,\
0.121675014,0.44386324,0.33367434,1.4940791,-0.20515826,0.3130677,-0.85409576]]]
    >>> vec_to_table(dd).to_pandas()  # doctest: +ELLIPSIS
            id                                             vector
    0  vector0  [1.7640..., 0.4001..., 0.9787..., 2.2408...
    1  vector1  [0.1440..., 1.4542..., 0.7610..., 0.1216...

    Parameters
    ----------
    data: dict, list, or np.ndarray
        If dict, the keys are added as "id" column
        If list, then each element is assumed to be a vector
        If ndarray, then each row is assumed to be a vector
    names: str or list, optional
        If data is dict, then names should be a list of 2 str; default ["id", "vector"]
        If data is list or ndarray, then names should be str; default "vector"
    ndim: int, optional
        Number of dimensions of the vectors. Inferred if omitted.
    check_ndim: bool, default True
        Whether to verify that all vectors have the same length

    Returns
    -------
    tbl: pa.Table
        A pyarrow Table with vectors converted to appropriate types
    """
    if isinstance(data, dict):
        if names is None:
            names = ["id", "vector"]
        elif not isinstance(names, (list, tuple)) or len(names) != 2:
            raise ValueError(
                "If data is a dict, names must be a list or tuple of 2 strings"
            )
        else:
            names = list(names)
        values = list(data.values())
        if check_ndim:
            ndim = _validate_ndim(values, ndim)
        vectors = _normalize_vectors(values, ndim)
        ids = pa.array(data.keys())
        arrays = [ids, vectors]
    elif isinstance(data, list) or (
        _check_for_numpy(data) and isinstance(data, np.ndarray)
    ):
        if names is None:
            names = ["vector"]
        elif isinstance(names, str):
            names = [names]
        elif not isinstance(names, (list, tuple)):
            raise ValueError(f"names must be a list or tuple of 1 entry, got {names!r}")
        elif len(names) != 1:
            raise ValueError(f"names must contain exactly 1 entry, got {len(names)}")
        else:
            names = list(names)
        if check_ndim:
            ndim = _validate_ndim(data, ndim)
        vectors = _normalize_vectors(data, ndim)
        arrays = [vectors]
    else:
        raise NotImplementedError(
            f"data must be dict, list, or ndarray (require numpy installed), \
            got {type(data)} instead"
        )
    return pa.Table.from_arrays(arrays, names=names)


CUDA_REGEX = re.compile(r"^cuda(:\d+)?$")


def train_pq_codebook_on_accelerator(
    dataset: LanceDataset | Path | str,
    metric_type: MetricType,
    accelerator: Union[str, "torch.Device"],
    num_sub_vectors: int,
    batch_size: int = 1024 * 10 * 4,
    dtype: np.dtype = np.float32,
    *,
    num_bits: int = 8,
    sample_rate: int = 256,
    max_iters: int = 50,
) -> Tuple[np.ndarray, List[Any]]:
    """Use accelerator (GPU or MPS) to train pq codebook."""

    from .torch.data import LanceDataset as TorchDataset
    from .torch.kmeans import KMeans

    metric_type = _normalize_metric_type(metric_type)

    # A narrow NumPy integer would overflow below.
    num_bits, sample_rate = operator.index(num_bits), operator.index(sample_rate)

    centroids_list = []
    kmeans_list = []

    field_names = [f"__residual_subvec_{i + 1}" for i in range(num_sub_vectors)]

    num_centroids = 2**num_bits

    ds_init = TorchDataset(
        dataset,
        batch_size=num_centroids,
        columns=field_names,
        samples=num_centroids,
        # Index builds are single-node, so train on a sample of the whole dataset
        # even when torch.distributed is initialized.
        auto_detect_rank=False,
    )

    init_centroids = next(iter(ds_init))

    ds_fit = TorchDataset(
        dataset,
        batch_size=20480,
        columns=field_names,
        samples=num_centroids * sample_rate,
        cache=True,
        auto_detect_rank=False,
    )

    for sub_vector in range(num_sub_vectors):
        LOGGER.info("Training IVF partitions using GPU(%s)", accelerator)
        if num_sub_vectors == 1:
            # sampler has different behaviour with one column
            init_centroids_slice = init_centroids
        else:
            init_centroids_slice = init_centroids[field_names[sub_vector]]
        kmeans_local = KMeans(
            num_centroids,
            max_iters=max_iters,
            # For cosine the residuals are computed from normalized vectors, and
            # the index treats the PQ codebook as an L2 codebook over them.
            # Training it with cosine would normalize the codewords and drop
            # the residual norms. For dot the index trains an L2 codebook over
            # the raw vectors (no residuals), so train L2 here as well.
            metric="l2" if metric_type in ("cosine", "dot") else metric_type,
            device=accelerator,
            centroids=init_centroids_slice,
        )
        if num_sub_vectors == 1:
            kmeans_local.fit(ds_fit)
        else:
            kmeans_local.fit(ds_fit, column=field_names[sub_vector])

        ivf_centroids_local = kmeans_local.centroids.cpu().numpy()
        centroids_list.append(ivf_centroids_local)
        kmeans_list.append(kmeans_local)

    pq_codebook = np.stack(centroids_list).astype(dtype)
    return pq_codebook, kmeans_list


def _sample_init_centroids(
    ds: Iterable["torch.Tensor"], k: int, filter_nan: bool
) -> "torch.Tensor":
    """Take up to k vectors from ds to seed kmeans, skipping non-finite ones."""
    # `column is not null` does not exclude NaN vectors, so they can still be
    # sampled here.  Training drops them (distance returns id -1), but a NaN
    # centroid never recovers and leaves every partition NaN.
    sampled = []
    num_sampled = 0
    for batch in ds:
        if filter_nan:
            batch = batch[batch.isfinite().flatten(1).all(dim=1)]
        if batch.shape[0] == 0:
            continue
        sampled.append(batch)
        num_sampled += batch.shape[0]
        if num_sampled >= k:
            break

    if num_sampled == 0:
        raise ValueError(
            "Cannot initialize centroids: the sampled vectors are all null or "
            "non-finite"
        )
    return torch.cat(sampled)[:k]


def _vector_column(
    dataset: LanceDataset, column: str
) -> Tuple[pa.DataType, Optional[str]]:
    """Return the type of a column or field path, and a filter for its null rows.

    The filter is None if no row can be null. A row of a nested column is also
    null if a struct that holds it is null.
    """
    schema = dataset.schema
    names = [column] if column in schema.names else _parse_field_path(column)
    field = schema.field(names[0])
    nullable = field.nullable
    for name in names[1:]:
        field = field.type.field(name)
        nullable = nullable or field.nullable
    # Quote the names: they may contain spaces, hyphens or other SQL syntax.
    path = ".".join(_quoted(name) for name in names)
    return field.type, f"{path} is not null" if nullable else None


def train_ivf_centroids_on_accelerator(
    dataset: LanceDataset,
    column: str,
    k: int,
    metric_type: MetricType,
    accelerator: Union[str, "torch.Device"],
    batch_size: int = 1024 * 10 * 4,
    *,
    sample_rate: int = 256,
    max_iters: int = 50,
    filter_nan: bool = True,
) -> Tuple[np.ndarray, Any]:
    """Use accelerator (GPU or MPS) to train kmeans."""

    from .torch.data import LanceDataset as TorchDataset
    from .torch.kmeans import KMeans

    dataset = _whole_dataset(dataset)
    metric_type = _normalize_metric_type(metric_type)
    vector_type, not_null = _vector_column(dataset, column)

    if isinstance(accelerator, str) and (
        not (CUDA_REGEX.match(accelerator) or accelerator == "mps")
    ):
        raise ValueError(
            "Train ivf centroids on accelerator: "
            + f"only support 'cuda' or 'mps' as accelerator, got '{accelerator}'."
        )

    sample_size = k * sample_rate

    k = int(k)

    filt = not_null if filter_nan else None

    LOGGER.info("Randomly select %s centroids from %s (filt=%s)", k, dataset, filt)

    ds = TorchDataset(
        dataset,
        batch_size=k,
        columns=[column],
        samples=sample_size,
        filter=filt,
        # Index builds are single-node, so train on a sample of the whole dataset
        # even when torch.distributed is initialized.
        auto_detect_rank=False,
    )

    init_centroids = _sample_init_centroids(ds, k, filter_nan)
    LOGGER.info("Done sampling: centroids shape: %s", init_centroids.shape)

    ds = TorchDataset(
        dataset,
        batch_size=20480,
        columns=[column],
        samples=sample_size,
        filter=filt,
        cache=True,
        auto_detect_rank=False,
    )

    LOGGER.info("Training IVF partitions using GPU(%s)", accelerator)
    kmeans = KMeans(
        k,
        max_iters=max_iters,
        metric=metric_type,
        device=accelerator,
        centroids=init_centroids,
    )
    kmeans.fit(ds)

    centroids = (
        kmeans.centroids.cpu().numpy().astype(vector_type.value_type.to_pandas_dtype())
    )

    return centroids, kmeans


def compute_pq_codes(
    dataset: LanceDataset,
    kmeans_list: List[Any],  # KMeans
    batch_size: int = 1024 * 10 * 4,
    dst_dataset_uri: Optional[Union[str, Path]] = None,
    allow_cuda_tf32: bool = True,
) -> Tuple[Union[str, Path], List[str]]:
    """Compute pq codes for each row using GPU kmeans and spill to disk.

    Parameters
    ----------
    dataset: LanceDataset
        Dataset to compute pq codes for.
    kmeans_list: List[lance.torch.kmeans.KMeans]
        KMeans models to use to compute pq (one per subspace)
    batch_size: int, default 40960
        The batch size used to read the dataset.
    dst_dataset_uri: Union[str, Path], optional
        The path to store the partitions.  If not specified a random
        directory is used instead
    allow_cuda_tf32: bool, default True
        Whether to allow tf32 for matmul on CUDA.

    Returns
    -------
    Tuple[Union[str, Path], List[str]]
        The absolute path of the pq codes dataset and shuffle buffers
    """
    from tqdm.auto import tqdm

    from .torch.data import LanceDataset as TorchDataset

    device = kmeans_list[0].device
    if torch.device(device).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = allow_cuda_tf32

    num_rows = dataset.count_rows()

    num_sub_vectors = len(kmeans_list)

    field_names = [f"__residual_subvec_{i + 1}" for i in range(num_sub_vectors)]

    torch_ds = TorchDataset(
        dataset,
        batch_size=batch_size,
        with_row_id=False,
        columns={
            "row_id": "row_id",
            # PyTorch before 2.3 has no uint32.
            "partition": "CAST(partition AS BIGINT)",
            **{name: name for name in field_names},
        },
        # Every row needs a code, even when torch.distributed is initialized.
        auto_detect_rank=False,
    )
    loader = torch.utils.data.DataLoader(
        torch_ds,
        batch_size=1,
        pin_memory=True,
        collate_fn=_collate_fn,
    )
    output_schema = pa.schema(
        [
            pa.field("row_id", pa.uint64()),
            pa.field("__ivf_part_id", pa.uint32()),
            pa.field("__pq_code", pa.list_(pa.uint8(), list_size=num_sub_vectors)),
        ]
    )

    progress = tqdm(total=num_rows)
    progress.set_description("Assigning PQ codes")

    def _pq_codes_assignment() -> Iterable[pa.RecordBatch]:
        with torch.no_grad():
            for batch in loader:
                vecs_lists = [
                    batch[field_names[i]]
                    .to(device)
                    .reshape(-1, kmeans_list[i].centroids.shape[1])
                    for i in range(num_sub_vectors)
                ]

                pq_codes = torch.stack(
                    [
                        kmeans_list[i].transform(vecs_lists[i])
                        for i in range(num_sub_vectors)
                    ],
                    dim=1,
                )
                pq_codes = pq_codes.to(torch.uint8)

                ids = batch["row_id"].reshape(-1)
                partitions = batch["partition"].reshape(-1)

                ids = ids.cpu()
                partitions = partitions.cpu()
                pq_codes = pq_codes.cpu()

                pq_values = pa.array(pq_codes.numpy().reshape(-1))
                pq_codes = pa.FixedSizeListArray.from_arrays(pq_values, num_sub_vectors)
                part_batch = pa.RecordBatch.from_arrays(
                    [ids, partitions, pq_codes],
                    schema=output_schema,
                )

                progress.update(part_batch.num_rows)
                yield part_batch

    rbr = pa.RecordBatchReader.from_batches(output_schema, _pq_codes_assignment())
    if dst_dataset_uri is None:
        dst_dataset_uri = tempfile.mkdtemp()
    ds = write_dataset(
        rbr,
        dst_dataset_uri,
        schema=output_schema,
        data_storage_version="legacy",
    )

    progress.close()

    LOGGER.info("Saved precomputed pq_codes to %s", dst_dataset_uri)

    shuffle_buffers = [
        data_file.path for frag in ds.get_fragments() for data_file in frag.data_files()
    ]
    return dst_dataset_uri, shuffle_buffers


def _collate_fn(batch):
    return batch[0]


def compute_partitions(
    dataset: LanceDataset,
    column: str,
    kmeans: Any,  # KMeans
    batch_size: int = 1024 * 10 * 4,
    dst_dataset_uri: Optional[Union[str, Path]] = None,
    allow_cuda_tf32: bool = True,
    num_sub_vectors: Optional[int] = None,
    filter_nan: bool = True,
    sample_size: Optional[int] = None,
) -> str:
    """Compute partitions for each row using GPU kmeans and spill to disk.

    Parameters
    ----------
    dataset: LanceDataset
        Dataset to compute partitions for.
    column: str
        Column name of the vector column.
    kmeans: lance.torch.kmeans.KMeans
        KMeans model to use to compute partitions.
    batch_size: int, default 40960
        The batch size used to read the dataset.
    dst_dataset_uri: Union[str, Path], optional
        The path to store the partitions.  If not specified a random
        directory is used instead
    allow_cuda_tf32: bool, default True
        Whether to allow tf32 for matmul on CUDA.

    Returns
    -------
    str
        The absolute path of the partition dataset.
    """
    from tqdm.auto import tqdm

    from .torch import _to_device
    from .torch.data import LanceDataset as TorchDataset

    if torch.device(kmeans.device).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = allow_cuda_tf32

    dataset = _whole_dataset(dataset)
    num_rows = dataset.count_rows()

    filt = _vector_column(dataset, column)[1] if filter_nan else None

    torch_ds = TorchDataset(
        dataset,
        batch_size=batch_size,
        with_row_id=True,
        columns=[column],
        samples=sample_size,
        filter=filt,
        # Every row needs a partition, even when torch.distributed is initialized.
        auto_detect_rank=False,
    )
    loader = torch.utils.data.DataLoader(
        torch_ds,
        batch_size=1,
        pin_memory=True,
        collate_fn=_collate_fn,
    )

    dim = kmeans.centroids.shape[1]

    fields = []
    if num_sub_vectors is not None:
        field_names = [f"__residual_subvec_{i + 1}" for i in range(num_sub_vectors)]
        subvector_size = dim // num_sub_vectors
        fields = [
            pa.field(name, pa.list_(pa.float32(), list_size=subvector_size))
            for name in field_names
        ]

    output_schema = pa.schema(
        [
            pa.field("row_id", pa.uint64()),
            pa.field("partition", pa.uint32()),
        ]
        + fields
    )

    progress = tqdm(total=num_rows)

    if num_sub_vectors is not None:
        progress.set_description("Assigning partitions and computing residuals")
    else:
        progress.set_description("Assigning partitions")

    def _partition_assignment() -> Iterable[pa.RecordBatch]:
        with torch.no_grad():
            for batch in loader:
                vecs = batch[column]
                ids = batch["_rowid"].reshape(-1)

                vecs = _to_device(vecs, kmeans.device).reshape(
                    -1, kmeans.centroids.shape[1]
                )

                partitions = kmeans.transform(vecs)

                # this is expected to be true, so just assert
                assert vecs.shape[0] == ids.shape[0]

                # Ignore any invalid vectors. Like the CPU build, leave out rows
                # with infinite values, which can still get a partition here.
                mask_gpu = (partitions >= 0) & vecs.isfinite().all(dim=1)
                mask = mask_gpu.cpu()
                ids = ids[mask]
                partitions = partitions[mask_gpu]

                partitions = partitions.cpu()

                split_columns = []
                if num_sub_vectors is not None:
                    residual_vecs = vecs[mask_gpu]
                    if kmeans.metric == "cosine":
                        # Match the index build: normalize before the residual.
                        residual_vecs = torch.nn.functional.normalize(residual_vecs)
                    if kmeans.metric != "dot":
                        # The index only uses residuals for l2 and cosine.
                        residual_vecs = residual_vecs - kmeans.centroids[partitions]
                    for i in range(num_sub_vectors):
                        subvector_tensor = residual_vecs[
                            :, i * subvector_size : (i + 1) * subvector_size
                        ]
                        subvector_arr = pa.array(
                            subvector_tensor.cpu().detach().numpy().reshape(-1)
                        )
                        subvector_fsl = pa.FixedSizeListArray.from_arrays(
                            subvector_arr, subvector_size
                        )
                        split_columns.append(subvector_fsl)

                part_batch = pa.RecordBatch.from_arrays(
                    [
                        ids.numpy(),
                        partitions.numpy(),
                    ]
                    + split_columns,
                    schema=output_schema,
                )
                if len(part_batch) < len(ids):
                    LOGGER.warning(
                        "%s vectors are ignored during partition assignment",
                        len(part_batch) - len(ids),
                    )

                progress.update(part_batch.num_rows)
                yield part_batch

    rbr = pa.RecordBatchReader.from_batches(output_schema, _partition_assignment())
    if dst_dataset_uri is None:
        dst_dataset_uri = tempfile.mkdtemp()
    write_dataset(
        rbr,
        dst_dataset_uri,
        schema=output_schema,
        max_rows_per_file=dataset.count_rows(),
        data_storage_version="stable",
    )

    progress.close()

    LOGGER.info("Saved precomputed partitions to %s", dst_dataset_uri)
    return str(dst_dataset_uri)


def _kmeans_from_centroids(dataset, column, centroids, metric_type, accelerator):
    """Build an accelerator KMeans model from caller-supplied IVF centroids."""
    from .torch import _to_device
    from .torch.kmeans import KMeans

    if isinstance(accelerator, str) and not (
        CUDA_REGEX.match(accelerator) or accelerator == "mps"
    ):
        raise ValueError(
            f"only support 'cuda' or 'mps' as accelerator, got '{accelerator}'."
        )
    col_type, _ = _vector_column(dataset, column)
    is_fst = isinstance(col_type, pa.FixedShapeTensorType)
    dim = col_type.shape[0] if is_fst else col_type.list_size
    kmeans = KMeans(0, metric=metric_type, device=accelerator)
    tensor = kmeans._to_tensor(centroids)
    if tensor.ndim != 2 or tensor.shape[0] == 0 or tensor.shape[1] != dim:
        raise ValueError(
            f"Ivf centroids must be 2D array: (clusters, {dim}), "
            f"got {tuple(tensor.shape)}"
        )
    pq_dtype = col_type.value_type.to_pandas_dtype()
    target = _to_device(torch.from_numpy(np.empty(0, dtype=pq_dtype)), accelerator)
    kmeans.k = tensor.shape[0]
    kmeans.centroids = tensor.to(target.dtype)
    return kmeans, pq_dtype


def one_pass_train_ivf_pq_on_accelerator(
    dataset: LanceDataset,
    column: str,
    k: Optional[int],
    metric_type: MetricType,
    accelerator: Union[str, "torch.Device"],
    num_sub_vectors: int,
    batch_size: int = 1024 * 10 * 4,
    *,
    sample_rate: int = 256,
    max_iters: int = 50,
    filter_nan: bool = True,
    ivf_centroids: Optional[Any] = None,
    num_bits: int = 8,
):
    # A narrow NumPy integer would overflow below.
    num_bits, sample_rate = operator.index(num_bits), operator.index(sample_rate)
    max_iters = operator.index(max_iters)
    # The same limits as in the index build, which comes after the training.
    if num_bits not in (4, 8):
        raise ValueError(f"num_bits must be 4 or 8, got {num_bits}")
    if num_bits == 4 and num_sub_vectors % 2 != 0:
        raise ValueError(
            "num_sub_vectors must be divisible by 2 for num_bits=4, "
            f"got {num_sub_vectors}"
        )
    if sample_rate < 1 or max_iters < 1:
        raise ValueError(
            "sample_rate and max_iters must be positive, "
            f"got sample_rate={sample_rate} and max_iters={max_iters}"
        )
    metric_type = _normalize_metric_type(metric_type)
    if ivf_centroids is not None:
        kmeans, pq_dtype = _kmeans_from_centroids(
            dataset, column, ivf_centroids, metric_type, accelerator
        )
        centroids = ivf_centroids
    else:
        centroids, kmeans = train_ivf_centroids_on_accelerator(
            dataset,
            column,
            k,
            metric_type,
            accelerator,
            batch_size,
            sample_rate=sample_rate,
            max_iters=max_iters,
            filter_nan=filter_nan,
        )
        pq_dtype = centroids.dtype
    dataset_residuals = compute_partitions(
        dataset,
        column,
        kmeans,
        batch_size,
        num_sub_vectors=num_sub_vectors,
        filter_nan=filter_nan,
        sample_size=2**num_bits * sample_rate,
    )
    pq_codebook, kmeans_list = train_pq_codebook_on_accelerator(
        dataset_residuals,
        metric_type,
        accelerator,
        num_sub_vectors,
        batch_size,
        num_bits=num_bits,
        sample_rate=sample_rate,
        max_iters=max_iters,
    )
    pq_codebook = pq_codebook.astype(dtype=pq_dtype)
    return centroids, kmeans, pq_codebook, kmeans_list


def one_pass_assign_ivf_pq_on_accelerator(
    dataset: LanceDataset,
    column: str,
    metric_type: MetricType,
    accelerator: Union[str, "torch.Device"],
    ivf_kmeans: Any,  # KMeans
    pq_kmeans_list: List[Any],  # List[KMeans]
    dst_dataset_uri: Optional[Union[str, Path]] = None,
    batch_size: int = 1024 * 10 * 4,
    *,
    filter_nan: bool = True,
    allow_cuda_tf32: bool = True,
    num_bits: int = 8,
):
    """Compute partitions for each row using GPU kmeans and spill to disk.

    Parameters
    ----------

    Returns
    -------
    str
        The absolute path of the ivfpq codes dataset, as precomputed partition buffers.
    """
    from tqdm.auto import tqdm

    from .torch import _to_device
    from .torch.data import LanceDataset as TorchDataset

    if torch.device(ivf_kmeans.device).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = allow_cuda_tf32

    dataset = _whole_dataset(dataset)
    num_rows = dataset.count_rows()

    filt = _vector_column(dataset, column)[1] if filter_nan else None

    torch_ds = TorchDataset(
        dataset,
        batch_size=batch_size,
        with_row_id=True,
        columns=[column],
        filter=filt,
        # Every row needs a partition, even when torch.distributed is initialized.
        auto_detect_rank=False,
    )
    loader = torch.utils.data.DataLoader(
        torch_ds,
        batch_size=1,
        pin_memory=True,
        collate_fn=_collate_fn,
    )

    num_sub_vectors = len(pq_kmeans_list)
    dim = ivf_kmeans.centroids.shape[1]
    subvector_size = dim // num_sub_vectors
    code_size = num_sub_vectors * operator.index(num_bits) // 8

    output_schema = pa.schema(
        [
            pa.field("row_id", pa.uint64()),
            pa.field("__ivf_part_id", pa.uint32()),
            pa.field("__pq_code", pa.list_(pa.uint8(), list_size=code_size)),
        ]
    )

    progress = tqdm(total=num_rows)

    progress.set_description("Assigning partitions and computing pq codes")

    def _partition_and_pq_codes_assignment() -> Iterable[pa.RecordBatch]:
        with torch.no_grad():
            first_iter = True
            for batch in loader:
                vecs = _to_device(batch[column], ivf_kmeans.device).reshape(
                    -1, ivf_kmeans.centroids.shape[1]
                )

                partitions = ivf_kmeans.transform(vecs)
                ids = batch["_rowid"].reshape(-1)

                # this is expected to be true, so just assert
                assert vecs.shape[0] == ids.shape[0]

                # Ignore any invalid vectors. Like the CPU build, leave out rows
                # with infinite values, which can still get a partition here.
                mask_gpu = (partitions >= 0) & vecs.isfinite().all(dim=1)
                if not mask_gpu.any():
                    continue
                ids = ids.to(ivf_kmeans.device)[mask_gpu].cpu().reshape(-1)
                partitions = partitions[mask_gpu].cpu()
                vecs = vecs[mask_gpu]
                if ivf_kmeans.metric == "cosine":
                    # Match the index build: normalize before the residual.
                    vecs = torch.nn.functional.normalize(vecs)

                if ivf_kmeans.metric == "dot":
                    # The index only uses residuals for l2 and cosine.
                    residual_vecs = vecs
                else:
                    residual_vecs = vecs - ivf_kmeans.centroids[partitions]
                # cast centroids to the same dtype as vecs
                if first_iter:
                    first_iter = False
                    LOGGER.info("Residual shape: %s", residual_vecs.shape)
                    for kmeans in pq_kmeans_list:
                        cents: torch.Tensor = kmeans.centroids
                        kmeans.centroids = cents.to(
                            dtype=vecs.dtype, device=ivf_kmeans.device
                        )
                pq_codes = torch.stack(
                    [
                        pq_kmeans_list[i].transform(
                            residual_vecs[
                                :, i * subvector_size : (i + 1) * subvector_size
                            ]
                        )
                        for i in range(num_sub_vectors)
                    ],
                    dim=1,
                )
                pq_codes = pq_codes.to(torch.uint8)
                if num_bits == 4:
                    # Two codes share a byte, the first one in the low bits.
                    pq_codes = pq_codes[:, 0::2] | (pq_codes[:, 1::2] << 4)

                pq_values = pa.array(pq_codes.cpu().numpy().reshape(-1))
                pq_codes = pa.FixedSizeListArray.from_arrays(pq_values, code_size)
                part_batch = pa.RecordBatch.from_arrays(
                    [ids, partitions, pq_codes],
                    schema=output_schema,
                )

                if len(part_batch) < len(ids):
                    LOGGER.warning(
                        "%s vectors are ignored during partition assignment",
                        len(part_batch) - len(ids),
                    )

                progress.update(part_batch.num_rows)
                yield part_batch

    rbr = pa.RecordBatchReader.from_batches(
        output_schema, _partition_and_pq_codes_assignment()
    )
    if dst_dataset_uri is None:
        dst_dataset_uri = tempfile.mkdtemp()
        if re.search(r".:\\", dst_dataset_uri) is not None:
            # Hack for Windows due to
            # https://github.com/apache/arrow-rs-object-store/issues/499
            dst_dataset_uri = dst_dataset_uri.replace("\\", "/", 1)
    ds = write_dataset(
        rbr,
        dst_dataset_uri,
        schema=output_schema,
        data_storage_version="legacy",
    )

    progress.close()

    LOGGER.info("Saved precomputed pq_codes to %s", dst_dataset_uri)

    shuffle_buffers = [
        data_file.path for frag in ds.get_fragments() for data_file in frag.data_files()
    ]
    return dst_dataset_uri, shuffle_buffers


# =============================================================================
# Embedding Duplicate Pairs
# =============================================================================


def find_duplicate_pairs(
    dataset: LanceDataset,
    column: str,
    distance_threshold: float,
    *,
    memory_limit: Optional[int] = None,
    max_concurrency: Optional[int] = None,
) -> pa.RecordBatchReader:
    """Stream embedding duplicate pairs from an existing vector index.

    The column must have exactly one current-format vector index covering all
    dataset fragments. Segments and partitions are evaluated independently;
    cross-partition and cross-segment pairs are omitted. No search or top-k
    truncation is performed. Deleted rows are excluded at this dataset
    snapshot. This operation does not delete rows.

    Distances are computed natively between the index representations ``a``
    and ``b`` of two rows (the vectors that the index codes reconstruct; the
    stored vectors for IVF_FLAT) without fetching or reconstructing any
    vector. They use the index metric's definition:

    =========  ==========================================================
    metric     distance
    =========  ==========================================================
    l2         squared L2 ``||a - b||^2``
    cosine     ``1 - cos(a, b)`` in ``[0, 2]``; 0 for identical codes
    dot        ``1 - a . b``
    hamming    number of differing bits
    =========  ==========================================================

    Pairwise cosine renormalizes both reconstructed vectors. Dense scanner
    results for IVF_PQ, IVF_SQ, IVF_RQ, IVF_HNSW_PQ, and IVF_HNSW_SQ use the
    same cosine distance units. Quantization and reconstruction may lead to
    different scores. A pair qualifies when its finite distance is
    ``<= distance_threshold``. Distances are bit-identical regardless of
    ``memory_limit``, ``max_concurrency`` and whether this function or
    :func:`find_duplicate_pairs_in_partition` is used.

    Returns a reader with non-null ``row_id_a: uint64``, ``row_id_b: uint64``
    and ``distance: float32`` columns, containing every qualifying unordered
    pair once. ``row_id_a`` is the row at the lower index storage position,
    not the numerically smaller row ID. Close the reader to cancel further work.

    Output order is deterministic: segments, partitions in ascending order, then
    tiles of the partition's vector batches (anchor batch ``I``, candidate batch
    ``J >= I``), row-major within a tile (anchor row, then candidate row). Pairs
    of one ``row_id_a`` are contiguous within a tile but not across tiles. Each
    Arrow batch holds the pairs of up to 32 anchor rows against one vector
    batch, so it contains at most ``32 * 8,192`` rows.

    Each partition's index codes are staged once, in vector batches of at most
    8,192 rows (fewer for wide codes, targeting 16 MiB per batch, at least 32
    rows). ``memory_limit`` (default 256 MiB) bounds the staged codes of a
    partition; larger partitions, or any with ``memory_limit=0``, are staged to
    temporary session spill storage, read back once per tile, and reclaimed
    when the reader advances or closes. Staging completes before emitting pairs
    from the partition. The budget excludes quantizer models, row masks, spill
    metadata, source reads and in-flight scoring buffers; it is not a process
    RSS limit. ``max_concurrency`` (positive; defaults to the CPU pool size)
    limits in-flight scoring jobs; each shares its tile's two vector batches and
    produces one output batch. Spilled batches are read back as decoded
    copies; those alive at once hold at most ``memory_limit`` bytes of staged
    codes (or three batches, if larger), even when sparse row selection leaves
    one job per tile. Completion is ordered, so output does not depend on
    concurrency.

    Examples
    --------
    .. code-block:: python

        from lance.vector import find_duplicate_pairs

        with find_duplicate_pairs(dataset, "embedding", 0.05) as pairs:
            for batch in pairs:
                consume(batch)

    See Also
    --------
    find_duplicate_pairs_in_partition : Execute one segment/partition.
    """
    return dataset._ds.find_duplicate_pairs(
        column,
        distance_threshold,
        memory_limit=memory_limit,
        max_concurrency=max_concurrency,
    )


def find_duplicate_pairs_in_partition(
    dataset: LanceDataset,
    column: str,
    segment_id: Union[str, uuid.UUID],
    partition_id: int,
    distance_threshold: float,
    *,
    memory_limit: Optional[int] = None,
    max_concurrency: Optional[int] = None,
) -> pa.RecordBatchReader:
    """Stream duplicate pairs from one physical index segment and partition.

    Uses the same output schema, distances and ordering as
    :func:`find_duplicate_pairs`, and returns exactly that function's output
    for this segment and partition. ``segment_id`` is a physical index UUID,
    not an index name or fragment ID. ``partition_id`` is local to that segment.
    Other dataset fragments need not be indexed for this scoped operation; rows
    they hold are not paired.
    Distributed callers must open the same dataset version on every worker.
    ``memory_limit`` and ``max_concurrency`` have the same meaning and
    defaults as in :func:`find_duplicate_pairs` and apply to this invocation.

    Examples
    --------
    .. code-block:: python

        from lance.vector import find_duplicate_pairs_in_partition

        segment_id = dataset.describe_indices()[0].segments[0].uuid
        with find_duplicate_pairs_in_partition(
            dataset, "embedding", segment_id, 0, 0.05
        ) as pairs:
            for batch in pairs:
                consume(batch)
    """
    return dataset._ds.find_duplicate_pairs_in_partition(
        column,
        str(segment_id),
        partition_id,
        distance_threshold,
        memory_limit=memory_limit,
        max_concurrency=max_concurrency,
    )


# =============================================================================
# Hamming Distance Clustering
# =============================================================================


def hamming_clustering_for_ivf_partition(
    dataset: "LanceDataset",
    index_name: str,
    partition_id: int,
    hamming_threshold: int,
    *,
    index_segments: Optional[Iterable[Union[str, uuid.UUID]]] = None,
) -> pa.RecordBatchReader:
    """
    Perform hamming clustering on a partition of an IVF_FLAT index.

    Loads a partition from every segment of an IVF_FLAT index on a hash
    column, computes pairwise hamming distances between all hashes in the
    combined partition, filters by threshold, and clusters the results using
    union-find. All segments of the logical index must share the same global
    IVF centroids; an error is raised if they do not.

    Parameters
    ----------
    dataset : LanceDataset
        The Lance dataset containing the hash column with an IVF_FLAT index.
    index_name : str
        Name of the IVF_FLAT index on the hash column
    partition_id : int
        The partition ID within the IVF_FLAT index
    hamming_threshold : int
        Maximum hamming distance to consider as similar
    index_segments : iterable of str or uuid.UUID, optional
        If specified, only these physical index segment UUIDs of the named
        logical index contribute rows. Use
        :meth:`LanceDataset.describe_indices` to obtain segment UUIDs from
        ``IndexDescription.segments``. Defaults to all segments.

    Returns
    -------
    pa.RecordBatchReader
        A reader yielding batches with columns:

        - 'representative': uint64 - The representative row ID for each cluster
        - 'duplicates': list<uint64> - List of duplicate row IDs in each cluster
    """
    return dataset._ds.hamming_clustering_for_ivf_partition(
        index_name,
        partition_id,
        hamming_threshold,
        _normalize_index_segment_ids(index_segments),
    )


def get_ivf_partition_info(
    dataset: "LanceDataset",
    index_name: str,
    *,
    index_segments: Optional[Iterable[Union[str, uuid.UUID]]] = None,
) -> List[dict]:
    """
    Get partition information for an IVF_FLAT index.

    Partition sizes are aggregated across all segments of the logical index
    unless a subset is selected via ``index_segments``.

    Parameters
    ----------
    dataset : LanceDataset
        The Lance dataset containing the hash column with an IVF_FLAT index.
    index_name : str
        Name of the IVF_FLAT index
    index_segments : iterable of str or uuid.UUID, optional
        If specified, only these physical index segment UUIDs of the named
        logical index contribute to the sizes. Defaults to all segments.

    Returns
    -------
    list[dict]
        List of partition info dicts with 'partition_id' and 'size'
    """
    return dataset._ds.get_ivf_partition_info(
        index_name, _normalize_index_segment_ids(index_segments)
    )


def hamming_clustering_for_sample(
    dataset: "LanceDataset",
    column: str,
    sample_size: Optional[int] = None,
    hamming_threshold: int = 10,
) -> pa.RecordBatchReader:
    """
    Perform pairwise hamming distance clustering on a sample of the dataset.

    Randomly samples rows from the dataset, computes pairwise hamming distances
    between all hashes in the sample, filters by threshold, and clusters the
    results using union-find.

    Parameters
    ----------
    dataset : LanceDataset
        The Lance dataset containing the hash column.
    column : str
        Name of the hash column (must be FixedSizeList<UInt8, N> where N is a
        positive multiple of 8 bytes)
    sample_size : int, optional
        Number of rows to sample. If None, uses all rows.
    hamming_threshold : int, default 10
        Maximum hamming distance to consider as similar

    Returns
    -------
    pa.RecordBatchReader
        A reader yielding batches with columns:

        - 'representative': uint64 - The representative row ID for each cluster
        - 'duplicates': list<uint64> - List of duplicate row IDs in each cluster
    """
    return dataset._ds.hamming_clustering_for_sample(
        column, sample_size, hamming_threshold
    )


def hamming_clustering_for_range(
    dataset: "LanceDataset",
    column: str,
    fragment_id: int,
    start_row: int,
    num_rows: int,
    hamming_threshold: int = 10,
) -> pa.RecordBatchReader:
    """
    Perform pairwise hamming distance clustering on a contiguous range of rows.

    Reads a contiguous range of rows from a specific fragment, computes pairwise
    hamming distances between all hashes in the range, filters by threshold,
    and clusters the results using union-find.

    Unlike sampling, this reads sequential rows which is useful for distributed
    processing where each worker handles a specific range of a fragment.

    Parameters
    ----------
    dataset : LanceDataset
        The Lance dataset containing the hash column.
    column : str
        Name of the hash column (must be FixedSizeList<UInt8, N> where N is a
        positive multiple of 8 bytes)
    fragment_id : int
        The fragment ID to read from
    start_row : int
        The starting row offset within the fragment
    num_rows : int
        Number of rows to read from the start position
    hamming_threshold : int, default 10
        Maximum hamming distance to consider as similar

    Returns
    -------
    pa.RecordBatchReader
        A reader yielding batches with columns:

        - 'representative': uint64 - The representative row ID for each cluster
        - 'duplicates': list<uint64> - List of duplicate row IDs in each cluster
    """
    return dataset._ds.hamming_clustering_for_range(
        column, fragment_id, start_row, num_rows, hamming_threshold
    )
