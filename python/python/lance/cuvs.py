# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Delegate IVF_PQ training and encoding to the optional cuVS backend."""

from __future__ import annotations

import logging
import os
from importlib import import_module
from pathlib import Path

import pyarrow as pa

logger = logging.getLogger(__name__)


def is_cuvs_accelerator(accelerator: object) -> bool:
    return isinstance(accelerator, str) and accelerator.lower() == "cuvs"


def _require_lance_cuvs():
    try:
        backend = import_module("lance_cuvs")
    except ModuleNotFoundError as exc:
        if exc.name != "lance_cuvs":
            raise
        raise ModuleNotFoundError(
            "accelerator='cuvs' requires the optional 'pylance-cuvs' loader. "
            "Install 'pylance-cuvs' and a matching backend such as "
            "'pylance-cuvs-cu12'.",
            name="lance_cuvs",
        ) from exc
    for api in ("train_ivf_pq", "build_ivf_pq_artifact"):
        if not callable(getattr(backend, api, None)):
            raise ImportError(
                "Upgrade 'pylance-cuvs' and its backend to versions compatible "
                f"with this Lance build. The loader is missing {api}()."
            )
    return backend


def _direct_io_uri(dataset_uri: str) -> str:
    """Return the ``file+direct://`` form of a local dataset URI.

    Plain paths are converted to escaped file URIs first, so characters such as
    ``#``, ``?`` and ``%`` keep selecting the same dataset. ``file://`` URIs are
    already escaped and are only re-schemed. Non-local datasets are returned
    unchanged with a warning, because O_DIRECT reads apply to local files only.
    """
    if dataset_uri.startswith("file+direct://"):
        return dataset_uri
    if dataset_uri.startswith("file://"):
        file_uri = dataset_uri
    elif "://" in dataset_uri:
        logger.warning(
            "cuvs_direct_io=True is ignored for the non-local dataset %s",
            dataset_uri,
        )
        return dataset_uri
    else:
        file_uri = Path(os.path.abspath(dataset_uri)).as_uri()
    return "file+direct://" + file_uri[len("file://") :]


def _call_with_dataset_version(backend, api, dataset_uri, column, version, **kwargs):
    try:
        return getattr(backend, api)(
            dataset_uri, column, dataset_version=version, **kwargs
        )
    except TypeError as exc:
        unexpected = f"{api}() got an unexpected keyword argument"
        if str(exc).endswith(f"{unexpected} 'dataset_version'"):
            raise ImportError(
                "Upgrade 'pylance-cuvs' and its backend to versions compatible with "
                "this Lance build. The backend must accept 'dataset_version' to read "
                "the dataset snapshot being indexed."
            ) from exc
        if "bucket_buffer_rows" in kwargs and str(exc).endswith(
            f"{unexpected} 'bucket_buffer_rows'"
        ):
            raise ImportError(
                "Upgrade 'pylance-cuvs' and its backend to versions compatible with "
                "this Lance build. The backend must accept 'bucket_buffer_rows' to "
                "honor cuvs_bucket_buffer_rows."
            ) from exc
        raise


def _validate_model_array(
    name: str, array: object, *, rows: int, width: int
) -> pa.FixedSizeListArray:
    if not isinstance(array, pa.FixedSizeListArray) or not pa.types.is_floating(
        array.type.value_type
    ):
        actual = array.type if isinstance(array, pa.Array) else type(array).__name__
        raise TypeError(
            f"cuVS backend {name}() must return a FixedSizeListArray of floating "
            f"values, got {actual}"
        )
    if len(array) != rows or array.type.list_size != width:
        raise ValueError(
            f"cuVS backend {name}() must return {rows} rows of width {width}, "
            f"got {len(array)} rows of width {array.type.list_size}"
        )
    if array.null_count or array.flatten().null_count:
        raise ValueError(f"cuVS backend {name}() returned nulls in the model array")
    return array


def _model_arrays(
    training,
    *,
    dimension: int,
    num_partitions: int,
    num_sub_vectors: int,
    num_bits: int,
) -> tuple[pa.FixedSizeListArray, pa.FixedSizeListArray]:
    ivf_centroids = _validate_model_array(
        "ivf_centroids", training.ivf_centroids(), rows=num_partitions, width=dimension
    )
    pq_codebook = _validate_model_array(
        "pq_codebook",
        training.pq_codebook(),
        rows=num_sub_vectors * (1 << num_bits),
        width=dimension // num_sub_vectors,
    )
    return ivf_centroids, pq_codebook


def build_vector_index_on_cuvs(
    dataset_uri: str,
    column: str,
    artifact_uri: str,
    *,
    dataset_version: int,
    dimension: int,
    metric_type: str,
    num_partitions: int,
    num_sub_vectors: int,
    sample_rate: int,
    max_iters: int,
    num_bits: int,
    batch_size: int,
    filter_nan: bool,
    storage_options: dict[str, str] | None,
    direct_io: bool = False,
    bucket_buffer_rows: int | None = None,
) -> tuple[str, pa.FixedSizeListArray, pa.FixedSizeListArray]:
    """Encode a snapshot and return its artifact URI, IVF centroids and PQ codebook.

    Both model methods return Arrow ``FixedSizeListArray`` instances with non-null
    floating-point components. ``ivf_centroids()`` returns ``num_partitions`` rows
    of width ``dimension`` ordered by partition ID. ``pq_codebook()`` returns
    ``num_sub_vectors * (1 << num_bits)`` codewords of width
    ``dimension // num_sub_vectors``. Row ``subspace * (1 << num_bits) + code`` holds
    the components of codeword ``code`` for ``subspace``. The PQ component type
    must match the vector column's floating-point type.

    The backend uses this model to write a complete artifact in the supplied
    ``artifact_uri`` scratch directory before returning. Lance owns the directory,
    keeps it available through native finalization and removes it when that call
    finishes or the build fails.

    ``direct_io`` asks the backend to read the dataset with O_DIRECT. Lance
    does this by handing the backend a ``file+direct://`` dataset URI, so the
    backend must register that scheme (recent ``pylance-cuvs`` backends do).
    The artifact and the later merge keep their buffered stores.

    ``bucket_buffer_rows`` sets the rows staged per bucket before the artifact
    writer flushes. It is passed to ``build_ivf_pq_artifact`` only when it is
    not ``None``, so backends that predate the argument keep working until it
    is requested.
    """
    backend = _require_lance_cuvs()
    if direct_io:
        dataset_uri = _direct_io_uri(dataset_uri)
    training = _call_with_dataset_version(
        backend,
        "train_ivf_pq",
        dataset_uri,
        column,
        dataset_version,
        metric_type=metric_type,
        num_partitions=num_partitions,
        num_sub_vectors=num_sub_vectors,
        sample_rate=sample_rate,
        max_iters=max_iters,
        num_bits=num_bits,
        filter_nan=filter_nan,
        storage_options=storage_options,
    )
    ivf_centroids, pq_codebook = _model_arrays(
        training,
        dimension=dimension,
        num_partitions=num_partitions,
        num_sub_vectors=num_sub_vectors,
        num_bits=num_bits,
    )
    artifact_options = {}
    if bucket_buffer_rows is not None:
        artifact_options["bucket_buffer_rows"] = bucket_buffer_rows
    artifact = _call_with_dataset_version(
        backend,
        "build_ivf_pq_artifact",
        dataset_uri,
        column,
        dataset_version,
        training=training,
        artifact_uri=artifact_uri,
        batch_size=batch_size,
        filter_nan=filter_nan,
        storage_options=storage_options,
        **artifact_options,
    )
    return artifact.artifact_uri, ivf_centroids, pq_codebook


def prepare_global_ivf_pq_on_cuvs(
    dataset_uri: str,
    column: str,
    *,
    dataset_version: int,
    dimension: int,
    distance_type: str,
    num_partitions: int,
    num_sub_vectors: int,
    sample_rate: int,
    max_iters: int,
    num_bits: int,
    storage_options: dict[str, str] | None,
) -> dict[str, pa.FixedSizeListArray]:
    """Train a snapshot using the same model layout as a delegated index build."""
    training = _call_with_dataset_version(
        _require_lance_cuvs(),
        "train_ivf_pq",
        dataset_uri,
        column,
        dataset_version,
        metric_type=distance_type,
        num_partitions=num_partitions,
        num_sub_vectors=num_sub_vectors,
        sample_rate=sample_rate,
        max_iters=max_iters,
        num_bits=num_bits,
        filter_nan=True,
        storage_options=storage_options,
    )
    ivf_centroids, pq_codebook = _model_arrays(
        training,
        dimension=dimension,
        num_partitions=num_partitions,
        num_sub_vectors=num_sub_vectors,
        num_bits=num_bits,
    )
    return {"ivf_centroids": ivf_centroids, "pq_codebook": pq_codebook}
