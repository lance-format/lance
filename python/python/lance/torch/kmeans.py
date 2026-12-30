# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import time
from typing import List, Literal, Optional, Tuple, Union

import pyarrow as pa
from tqdm import tqdm

from lance.dependencies import (
    _check_for_numpy,
    _check_for_torch,
    torch,
)
from lance.dependencies import numpy as np
from lance.log import LOGGER
from lance.util import MetricType, _normalize_metric_type

from . import _to_device, preferred_device
from .data import TensorDataset, _bf16_to_tensor, _from_numpy, _is_bfloat16_type
from .distance import dot_distance, l2_distance

__all__ = ["KMeans"]


class KMeans:
    """K-Means trains over vectors and divide into K clusters.

    This implement is built on PyTorch, supporting CPU, GPU and Apple Silicon GPU.

    Parameters
    ----------
    k: int
        The number of clusters
    metric : str
        Metric type, support "l2", "cosine" or "dot"
    init: str
        Initialization method. Only support "random" now.
    max_iters: int
        Max number of iterations to train the kmean model.
    tolerance: float
        Relative tolerance in regard to Frobenius norm of the difference in
        the cluster centers of two consecutive iterations to declare convergence.
    centroids : torch.Tensor, optional.
        Provide existing centroids.
    seed: int, optional
        Random seed
    device: str, optional
        The device to run the PyTorch algorithms. Default we will pick
        the most performant device on the host. See `lance.torch.preferred_device()`
    """

    def __init__(
        self,
        k: int,
        *,
        metric: MetricType = "l2",
        init: Literal["random"] = "random",
        max_iters: int = 50,
        tolerance: float = 1e-4,
        centroids: Optional[torch.Tensor] = None,
        seed: Optional[int] = None,
        device: Optional[str] = None,
    ):
        self.k = k
        self.max_iters = max_iters

        self.metric = _normalize_metric_type(metric)
        if self.metric in ["l2", "cosine"]:
            # Cosine uses normalized unit vector and calculate l2 distance
            self.dist_func = l2_distance
        elif self.metric == "dot":
            self.dist_func = dot_distance
        else:
            raise ValueError(
                f"Only l2/cosine/dot is supported as metric type, got: {metric}"
            )

        self.total_distance = 0
        self.centroids: Optional[torch.Tensor] = centroids
        self.init = init
        self.device = preferred_device(device)
        self.tolerance = tolerance
        self.seed = seed

        self.y2 = None

    def __repr__(self):
        return f"KMeans(k={self.k}, metric={self.metric}, device={self.device})"

    def _to_tensor(
        self, data: Union[pa.Array, np.ndarray, torch.Tensor]
    ) -> torch.Tensor:
        if isinstance(data, pa.FixedShapeTensorArray):
            if len(data.type.shape) != 1 or data.null_count:
                raise ValueError(
                    "KMeans.transform requires non-null vectors, "
                    f"got shape={data.type.shape}, null_count={data.null_count}"
                )
            data = data.storage
        if isinstance(data, pa.FixedSizeListArray):
            # ``values`` ignores the array offset and length, so slice explicitly.
            dim = data.type.list_size
            values = data.values.slice(data.offset * dim, len(data) * dim)
            np_tensor = values.to_numpy(zero_copy_only=False).reshape(-1, dim)
            data = torch.from_numpy(np_tensor)
        elif _check_for_numpy(data) and isinstance(data, np.ndarray):
            data = _from_numpy(data)
        elif isinstance(data, torch.Tensor):
            # Good type
            pass
        else:
            raise ValueError(
                "KMeans::fit accepts pyarrow FixedSizeListArray"
                + f"np.ndarray or torch.Tensor, got: {type(data)}"
            )

        return _to_device(data, self.device)

    def _random_init(self, data: torch.Tensor):
        """Random centroid initialization."""
        if self.centroids is not None:
            LOGGER.debug("KMeans centroids already initialized")
            return

        if self.init != "random":
            raise ValueError(f"Unsupported init={self.init!r}, expected 'random'")

        if data.shape[0] > 0:
            # Use the seed when given; otherwise keep the global NumPy generator.
            rng = np.random if self.seed is None else np.random.default_rng(self.seed)
            centroids = data[rng.choice(data.shape[0], self.k)]
            if torch.isfinite(centroids).all():
                self.centroids = centroids
                return
            # Avoid scanning all rows unless the initial draw hit a non-finite one.
            finite = torch.isfinite(data).reshape(data.shape[0], -1).all(dim=1)
            valid = finite.nonzero(as_tuple=True)[0]
            if valid.numel() > 0:
                self.centroids = data[valid[rng.choice(valid.numel(), self.k)]]
                return
        raise ValueError("Cannot initialize centroids: input has no finite vectors")

    def fit(
        self,
        data: Union[
            torch.utils.data.IterableDataset,
            np.ndarray,
            torch.Tensor,
            pa.FixedSizeListArray,
            pa.FixedShapeTensorArray,
        ],
        column: Optional[str] = None,
    ) -> None:
        """Fit - Train the kmeans model.

        Parameters
        ----------
        data : pa.FixedSizeListArray, np.ndarray, or torch.Tensor
            2-D vectors to train kmeans. Null rows of an Arrow array and rows
            with a NaN or infinite value are skipped.

        Raises
        ------
        ValueError
            If the starting centroids are drawn from ``data`` and it has no
            row with only finite values.
        """
        start = time.time()
        if isinstance(data, pa.FixedShapeTensorArray) and len(data.type.shape) == 1:
            data = data.storage
        if isinstance(data, pa.FixedSizeListArray):
            # Flatten respects slices and skips null lists, including masked ones
            # whose child buffer still holds values.
            dim = data.type.list_size
            value_type = data.type.value_type
            valid_rows = len(data) - data.null_count
            if _is_bfloat16_type(value_type):
                data = (
                    _bf16_to_tensor(data.flatten()).reshape(valid_rows, dim)
                    if valid_rows
                    else torch.empty((0, dim), dtype=torch.bfloat16)
                )
            elif pa.types.is_floating(value_type) or pa.types.is_integer(value_type):
                values = data.flatten().to_numpy(zero_copy_only=False, writable=True)
                data = values.reshape(valid_rows, dim)
            else:
                data = np.stack(data.to_numpy(zero_copy_only=False))
        elif isinstance(data, pa.FixedShapeTensorArray):
            data = data.to_numpy_ndarray()
        if _check_for_numpy(data) and isinstance(data, np.ndarray):
            data = _from_numpy(data)
        if _check_for_torch(data) and isinstance(data, torch.Tensor):
            self._random_init(data)
            data = TensorDataset(data, batch_size=10240)

        assert self.centroids is not None
        self.centroids = _to_device(self.centroids, self.device)
        if self.metric == "cosine":
            # The default normalization epsilon underflows in float16 for zero rows.
            dtype = torch.promote_types(self.centroids.dtype, torch.float32)
            self.centroids = torch.nn.functional.normalize(self.centroids.to(dtype)).to(
                self.centroids.dtype
            )

        LOGGER.info(
            "Start kmean training, metric: %s, iters: %s", self.metric, self.max_iters
        )
        self.total_distance = 0
        for i in tqdm(range(self.max_iters)):
            try:
                self.total_distance = self._fit_once(
                    data, i, last_dist=self.total_distance, column=column
                )
            except StopIteration:
                break
            if i % 10 == 0:
                LOGGER.debug("Total distance: %s, iter: %s", self.total_distance, i)
        LOGGER.info("Finish KMean training in %s", time.time() - start)

    def _updated_centroids(
        self, centroids: torch.Tensor, counts: torch.Tensor
    ) -> torch.Tensor:
        centroids = centroids / counts[:, None]
        zero_counts = counts == 0
        for idx in zero_counts.nonzero(as_tuple=False):
            # split the largest cluster and remove empty cluster
            max_idx = torch.argmax(counts).item()
            # add 1% gaussian noise to the largest centroid
            # do this twice so we effectively split the largest cluster into 2
            # rand_like returns on [0, 1) so we need to shift it to [-0.5, 0.5)
            noise = (torch.rand_like(centroids[idx]) - 0.5) * 0.01 + 1
            centroids[idx] = centroids[max_idx] * noise
            noise = (torch.rand_like(centroids[idx]) - 0.5) * 0.01 + 1
            centroids[max_idx] = centroids[max_idx] * noise

        if self.metric == "cosine":
            # normalize the centroids
            centroids = torch.nn.functional.normalize(centroids)
        return centroids

    @staticmethod
    def _count_rows_in_clusters(part_ids: List[torch.Tensor], k: int) -> torch.Tensor:
        max_len = max([len(ids) for ids in part_ids])
        ones = torch.ones(max_len, device=part_ids[0].device)
        num_rows = torch.zeros(k, device=part_ids[0].device)
        for part_id in part_ids:
            num_rows.scatter_add_(0, part_id, ones)
        return num_rows

    def _fit_once(
        self,
        data: torch.utils.data.IterableDataset,
        epoch: int,
        last_dist: float = 0.0,
        column: Optional[str] = None,
    ) -> float:
        """Train KMean once and return the total distance.

        Parameters
        ----------
        data : List[torch.Tensor]
            A list of 2-D tensors, each tensor is a chunk of the input data.
        epoch : int
            The epoch of this training process
        last_dist : float
            The total distance of the last epoch.

        Returns
        -------
        float
            The total distance of the current centroids and the input data.
        """
        # Half-precision counts can stop increasing, and the epoch distance can
        # overflow even when every individual distance fits.
        stats_dtype = torch.promote_types(torch.get_default_dtype(), torch.float32)
        total_dist = torch.zeros((), device=self.device, dtype=stats_dtype)

        # Accumulate half-precision vectors in float32 and keep double precision.
        centroid_dtype = torch.promote_types(self.centroids.dtype, torch.float32)
        new_centroids = torch.zeros_like(
            self.centroids, device=self.device, dtype=centroid_dtype
        )
        counts_per_part = torch.zeros(
            self.centroids.shape[0], device=self.device, dtype=stats_dtype
        )
        ones = counts_per_part.new_ones(1024 * 16)
        self.rebuild_index()
        for idx, chunk in enumerate(data):
            if idx % 50 == 0:
                LOGGER.info("Kmeans::train: epoch %s, chunk %s", epoch, idx)
            if column is not None:
                chunk = chunk[column]
            chunk: torch.Tensor = chunk
            chunk = _to_device(chunk, self.device)
            dtype = chunk.dtype
            # Assignment IDs and the scalar convergence check need no backward pass.
            with torch.no_grad():
                ids, dists = self._transform(chunk, y2=self.y2)

            # Training is significantly faster w/o these checks. A row with an
            # infinite value has an infinite distance, but so can a finite row
            # that overflows, so look at the values before dropping a row.
            if torch.any((ids < 0) | dists.isinf()):
                valid_mask = (ids >= 0) & chunk.isfinite().all(dim=1)
                chunk = chunk[valid_mask]
                ids = ids[valid_mask]
                dists = dists[valid_mask]

            # A float16 batch sum can overflow before reaching total_dist.
            sum_dtype = torch.float32 if dists.dtype == torch.float16 else None
            total_dist += dists.nansum(dtype=sum_dtype)
            if ones.shape[0] < ids.shape[0]:
                ones = torch.ones(len(ids), out=ones, device=self.device)

            chunk = chunk.to(centroid_dtype)
            if self.metric == "cosine":
                # Average unit rows, or long rows pull the centroid towards them.
                chunk = torch.nn.functional.normalize(chunk)
            new_centroids.index_add_(0, ids, chunk)
            counts_per_part.index_add_(0, ids, ones[: ids.shape[0]])
            del ids
            del dists
            del chunk

        total_dist = total_dist.item()

        # Zero is a lower bound for L2 and cosine distances, but dot distances
        # are 1 - x.y and can sum to zero before the centroids are stationary.
        if total_dist == 0:
            if self.metric != "dot" or not counts_per_part.any():
                LOGGER.warning(
                    "Kmeans::train: total_dist is 0, this is unusual."
                    " This could result in bad performance during search."
                )
                raise StopIteration("kmeans: converged")
        elif abs(total_dist - last_dist) / abs(total_dist) < self.tolerance:
            raise StopIteration("kmeans: converged")

        # cast to the type we get the data in
        updated = self._updated_centroids(new_centroids, counts_per_part).type(dtype)
        stationary = total_dist == 0 and torch.equal(updated, self.centroids)
        self.centroids = updated
        if stationary:
            raise StopIteration("kmeans: converged")
        return total_dist

    def rebuild_index(self):
        self.y2 = (self.centroids * self.centroids).sum(dim=1)

    def _transform(
        self,
        data: torch.Tensor,
        y2: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.metric == "cosine":
            data = torch.nn.functional.normalize(data)

        # A direct transform can use preset centroids without calling fit.
        centroids = self.centroids
        if centroids.device != data.device:
            centroids = _to_device(centroids, data.device)

        if self.metric in ["l2", "cosine"]:
            return self.dist_func(data, centroids, y2=y2)
        else:
            return self.dist_func(data, centroids)

    def transform(
        self, data: Union[pa.Array, np.ndarray, torch.Tensor]
    ) -> torch.Tensor:
        """Return a cluster ID per row, with -1 for null fixed-size lists."""
        assert self.centroids is not None

        # Only integer IDs are returned. Autograd cannot save inference-mode
        # centroids for backward when the input requires gradients.
        with torch.no_grad():
            ids = self._transform(self._to_tensor(data))[0]
        if isinstance(data, pa.FixedSizeListArray) and data.null_count:
            # The child values used for distance computation do not carry the
            # parent list's validity bitmap.
            mask = torch.from_numpy(data.is_null().to_numpy(zero_copy_only=False))
            ids.masked_fill_(mask.to(ids.device), -1)
        return ids
