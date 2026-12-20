// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! KMeans implementation for Apache Arrow Arrays.
//!
//! Supports ``l2`` and ``dot`` over float vectors and ``hamming`` over
//! ``uint8`` vectors, see [DistanceType].
//!
//! ``Cosine`` is not supported: callers normalize the vectors to unit length
//! and train with ``l2``.
//!

use core::f32;
use std::cell::Cell;
use std::cmp::Reverse;
use std::ops::{AddAssign, DivAssign};
use std::sync::Arc;
use std::vec;
use std::{collections::HashMap, ops::MulAssign};

use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, PrimitiveArray, UInt32Array,
    cast::AsArray,
    types::{ArrowPrimitiveType, Float16Type, Float32Type, Float64Type, UInt8Type},
};
use arrow_array::{ArrowNumericType, UInt8Array};
use arrow_ord::sort::sort_to_indices;
use arrow_schema::{ArrowError, DataType};
use bitvec::prelude::*;
use half::f16;
use lance_arrow::FixedSizeListArrayExt;
use lance_core::utils::tokio::get_num_compute_intensive_cpus;
use lance_linalg::distance::dot_f16::{
    PackedCentroidsF16, amx_fp16_available, amx_fp16_supported, dot_f16_batch_16,
};
use lance_linalg::distance::hamming::{hamming, hamming_distance_batch_into};
use lance_linalg::distance::l2::F32L2Kernel;
use lance_linalg::distance::{DistanceType, Normalize, dot_distance_batch_into};
use lance_linalg::kernels::{
    Normalizable, argmin_value_float, argmin_value_float_with_bias, normalize,
};
use log::{info, warn};
use num_traits::{AsPrimitive, Float, FromPrimitive, Num, Zero};
use rand::prelude::*;
use rayon::prelude::*;
use {
    lance_linalg::distance::{
        Dot,
        l2::{L2, L2Prepared, l2_distance_batch_into},
    },
    lance_linalg::kernels::argmin_value,
};

use crate::vector::utils::SimpleIndex;
use lance_core::{Error, Result};

pub mod emeans;
mod membership_owner_index;
pub mod profile;

use emeans::assign::{CenteredCentroids, DotCentroids, NearestCentroid, assign_rows_dot};
use emeans::{BatchSize, EMeansParams, train_emeans_with_l2};
use membership_owner_index::MembershipOwnerIndex;
use profile::{Phase, Work};

/// The clustering algorithm a k-means trainer runs.
///
/// In hierarchical k-means it is the clustering each node runs to split its
/// vectors into [`KMeansParams::hierarchical_k`] sub-clusters. The tree around
/// the nodes (size-proportional quotas, sibling sub-trees trained in parallel,
/// leaves as member means, optional global refinement) is the same for both.
#[derive(Debug, Clone, Default)]
pub enum KMeansAlgorithm {
    /// Lloyd iterations bounded by [`KMeansParams::max_iters`] and
    /// [`KMeansParams::tolerance`], with [`KMeansParams::redos`] restarts.
    #[default]
    Lloyd,
    /// Mini-batch e-means, see [`emeans::train_emeans`]. Supports only the
    /// L2 distance. It trains for [`EMeansParams::epochs`] and ignores
    /// [`KMeansParams::max_iters`], [`KMeansParams::tolerance`] and
    /// [`KMeansParams::redos`]. In hierarchical k-means, each node's seed is
    /// derived from [`KMeansParams::seed`], so [`EMeansParams::seed`] is
    /// ignored.
    EMeans(EMeansParams),
}

impl KMeansAlgorithm {
    /// Rejects e-means for an index metric other than L2 or cosine, which
    /// training reaches by normalizing. `trainer` names the model being
    /// trained in the error.
    pub fn validate_metric(&self, metric: DistanceType, trainer: &str) -> Result<()> {
        if matches!(self, Self::EMeans(_))
            && !matches!(metric, DistanceType::L2 | DistanceType::Cosine)
        {
            return Err(Error::invalid_input(format!(
                "{trainer} kmeans_algorithm e-means supports only the l2 and cosine metrics, got {metric}"
            )));
        }
        Ok(())
    }
}

/// KMean initialization method.
#[derive(Debug, Clone, PartialEq)]
pub enum KMeanInit {
    Random,
    Incremental(Arc<FixedSizeListArray>),
}

/// KMean Training Parameters
#[derive(Clone)]
pub struct KMeansParams {
    /// Max number of iterations.
    pub max_iters: u32,

    /// When the difference of mean distance to the centroids is less than this `tolerance`
    /// threshold, stop the training.
    pub tolerance: f64,

    /// Run kmeans multiple times and pick the best (balanced) one.
    pub redos: usize,

    /// Init methods.
    pub init: KMeanInit,

    /// The metric to calculate distance.
    pub distance_type: DistanceType,

    /// Balance factor for the kmeans clustering.
    /// Higher value means more balanced clustering.
    ///
    /// Setting this value to 0 means no balance factor,
    /// which is the same as normal kmeans clustering.
    pub balance_factor: f32,

    /// The number of sub-clusters each node of the hierarchy is split into.
    ///
    /// Default is 16. A larger fan-out makes a shallower tree with fewer
    /// sub-tree boundaries, which improves the clustering a little at a higher
    /// training cost; a smaller one is faster but loses recall.
    /// Hierarchical k-means is enabled only if hierarchical_k > 1, k > 256 and
    /// no initial centroids are supplied.
    pub hierarchical_k: usize,

    /// The clustering each node of the hierarchy runs. Default is Lloyd.
    /// Non-hierarchical training always runs Lloyd and ignores it.
    pub hierarchical_node_algorithm: KMeansAlgorithm,

    /// Number of global Lloyd iterations run over the whole training sample after
    /// the hierarchical tree is built, with every centroid competing for every
    /// vector. The tree fits each centroid only against its own sub-tree's
    /// vectors, so this pass repairs the boundaries between sub-trees. Each
    /// iteration costs about as much as assigning the training sample to the
    /// centroids once. Off by default (`0`); two iterations typically recover
    /// most of the gap to flat k-means in WCSS and recall. Non-hierarchical
    /// training already iterates globally and ignores it.
    pub refine_iters: u32,

    /// Seed for centroid initialization and hierarchical subsampling. `None`
    /// uses OS randomness, so two trainings of the same data may differ.
    pub seed: Option<u64>,

    /// Optional sync callback for iteration progress: (current_iteration, max_iterations).
    pub on_progress: Option<Arc<dyn Fn(u32, u32) + Send + Sync>>,
}

impl std::fmt::Debug for KMeansParams {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KMeansParams")
            .field("max_iters", &self.max_iters)
            .field("tolerance", &self.tolerance)
            .field("redos", &self.redos)
            .field("init", &self.init)
            .field("distance_type", &self.distance_type)
            .field("balance_factor", &self.balance_factor)
            .field("hierarchical_k", &self.hierarchical_k)
            .field(
                "hierarchical_node_algorithm",
                &self.hierarchical_node_algorithm,
            )
            .field("refine_iters", &self.refine_iters)
            .field("seed", &self.seed)
            .field("on_progress", &self.on_progress.as_ref().map(|_| "..."))
            .finish()
    }
}

impl Default for KMeansParams {
    fn default() -> Self {
        Self {
            max_iters: 50,
            tolerance: 1e-4,
            redos: 1,
            init: KMeanInit::Random,
            distance_type: DistanceType::L2,
            balance_factor: 0.0,
            hierarchical_k: 16,
            hierarchical_node_algorithm: KMeansAlgorithm::default(),
            refine_iters: 0,
            seed: None,
            on_progress: None,
        }
    }
}

impl KMeansParams {
    pub fn new(
        centroids: Option<Arc<FixedSizeListArray>>,
        max_iters: u32,
        redos: usize,
        distance_type: DistanceType,
    ) -> Self {
        let init = match centroids {
            Some(centroids) => KMeanInit::Incremental(centroids),
            None => KMeanInit::Random,
        };
        Self {
            max_iters,
            redos,
            distance_type,
            init,
            ..Default::default()
        }
    }

    /// Set the balance factor for the kmeans clustering.
    ///
    /// Higher value means more balanced clustering.
    /// Setting this value to 0 means no balance factor,
    /// which is the same as normal kmeans clustering.
    pub fn with_balance_factor(mut self, balance_factor: f32) -> Self {
        self.balance_factor = balance_factor;
        self
    }

    pub fn with_on_progress(mut self, cb: Arc<dyn Fn(u32, u32) + Send + Sync>) -> Self {
        self.on_progress = Some(cb);
        self
    }

    /// Set the number of sub-clusters each node of the hierarchy is split into.
    /// See [`KMeansParams::hierarchical_k`].
    pub fn with_hierarchical_k(mut self, hierarchical_k: usize) -> Self {
        self.hierarchical_k = hierarchical_k;
        self
    }

    /// Set the clustering each node of the hierarchy runs.
    /// See [`KMeansParams::hierarchical_node_algorithm`].
    pub fn with_hierarchical_node_algorithm(mut self, algorithm: KMeansAlgorithm) -> Self {
        self.hierarchical_node_algorithm = algorithm;
        self
    }

    /// Set the number of global refinement iterations run after hierarchical
    /// training. See [`KMeansParams::refine_iters`].
    pub fn with_refine_iters(mut self, refine_iters: u32) -> Self {
        self.refine_iters = refine_iters;
        self
    }

    /// Seed centroid initialization and hierarchical subsampling, making
    /// training reproducible.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    fn rng(&self) -> SmallRng {
        match self.seed {
            Some(seed) => SmallRng::seed_from_u64(seed),
            None => SmallRng::from_os_rng(),
        }
    }

    /// The same parameters with a seed derived for one sub-problem, so sibling
    /// sub-trees do not share subsampling and initialization randomness.
    /// Unseeded parameters stay unseeded.
    fn derive(&self, salt: u64) -> Self {
        let mut params = self.clone();
        params.seed = self
            .seed
            .map(|seed| seed ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17));
        params
    }
}

/// Randomly initialize kmeans centroids.
///
///
fn kmeans_random_init<T: ArrowPrimitiveType>(
    data: &[T::Native],
    dimension: usize,
    k: usize,
    mut rng: impl Rng,
    distance_type: DistanceType,
) -> KMeans {
    assert!(data.len() >= k * dimension);
    let chosen = (0..data.len() / dimension).choose_multiple(&mut rng, k);
    let centroids = PrimitiveArray::<T>::from_iter_values(
        chosen
            .iter()
            .flat_map(|&i| data[i * dimension..(i + 1) * dimension].iter())
            .copied(),
    );
    KMeans {
        centroids: Arc::new(centroids),
        dimension,
        distance_type,
        loss: f64::MAX,
    }
}

/// Give every empty cluster half of the currently largest cluster. After the
/// split each of the two has approximately half of the vectors.
///
/// Draining the largest cluster first keeps the result independent of a random
/// draw, so seeded trainings stay reproducible.
fn split_clusters<T: Float + MulAssign>(cnts: &mut [usize], centroids: &mut [T], dim: usize) {
    let eps = T::from(1.0 / 1024.0).unwrap();
    for i in 0..cnts.len() {
        if cnts[i] == 0 {
            let Some(j) = (0..cnts.len()).max_by_key(|&j| cnts[j]) else {
                break;
            };
            if cnts[j] < 2 {
                // Nothing left to split.
                break;
            }

            cnts[i] = cnts[j] / 2;
            cnts[j] -= cnts[i];
            for k in 0..dim {
                let original = centroids[j * dim + k];
                let increased = original * (T::one() + eps);
                let decreased = original * (T::one() - eps);
                // A finite mean near the storage limit must stay finite after
                // perturbation. The other half still moves toward zero.
                let increased = if increased.is_finite() {
                    increased
                } else {
                    original
                };
                let (new, donor) = if k % 2 == 0 {
                    (increased, decreased)
                } else {
                    (decreased, increased)
                };
                centroids[i * dim + k] = new;
                centroids[j * dim + k] = donor;
            }
        }
    }
}

// compute the cluster sizes and return adjusted balance factor
fn compute_cluster_sizes(
    membership: &[Option<u32>],
    radius: &[f32],
    losses: &[f64],
    cluster_sizes: &mut [usize],
) -> f32 {
    cluster_sizes.fill(0);
    let mut max_cluster_id = 0;
    let mut max_cluster_size = 0;
    membership.iter().for_each(|cluster_id| {
        if let Some(cluster_id) = cluster_id {
            let cluster_id = *cluster_id as usize;
            cluster_sizes[cluster_id] += 1;
            if cluster_sizes[cluster_id] > max_cluster_size {
                max_cluster_size = cluster_sizes[cluster_id];
                max_cluster_id = cluster_id;
            }
        }
    });

    (radius[max_cluster_id] - losses[max_cluster_id] as f32 / cluster_sizes[max_cluster_id] as f32)
        / membership.len() as f32
}

fn compute_balance_loss(cluster_sizes: &[usize], n: usize, balance_factor: f32) -> f32 {
    let size_loss = cluster_sizes.iter().map(|size| size.pow(2)).sum::<usize>() as f32;
    balance_factor * (size_loss - n.pow(2) as f32 / cluster_sizes.len() as f32)
}

/// Dot clustering constrains nonzero centroids to the unit sphere. A zero
/// cluster sum has no preferred direction, so leave it zero instead of creating
/// NaNs. Normalize after splitting as well, since perturbation changes the norm.
fn normalize_centroids<T: ArrowPrimitiveType>(
    centroids: &PrimitiveArray<T>,
    dimension: usize,
) -> ArrayRef
where
    T::Native: Normalizable,
{
    Arc::new(PrimitiveArray::<T>::from_iter_values(
        centroids.values().chunks(dimension).flat_map(|centroid| {
            let is_zero = centroid.iter().all(Zero::is_zero);
            let (normalized, _) = normalize(centroid);
            normalized.zip(centroid).map(
                move |(value, &original)| {
                    if is_zero { original } else { value }
                },
            )
        }),
    ))
}

fn kmeans_has_converged(previous_loss: f64, loss: f64, tolerance: f64) -> bool {
    if loss == 0.0 {
        previous_loss == 0.0
    } else {
        (previous_loss - loss).abs() < tolerance * loss.abs()
    }
}

pub trait KMeansAlgo<T: Num> {
    /// Pair scoring for temporary centroid graphs and exact winner distances.
    const F32_L2: F32L2Kernel = F32L2Kernel::Standard;

    /// Recompute the membership of each vector.
    ///
    /// Parameters:
    ///
    /// - *data*: a `N * dimension` floating array. Not necessarily normalized.
    ///
    /// Returns:
    /// - *membership*: the membership of each vector.
    /// - *cluster_radius*: the radius of each cluster.
    /// - *losses*: the losses of each cluster.
    fn compute_membership_and_loss(
        centroids: &[T],
        data: &[T],
        dimension: usize,
        distance_type: DistanceType,
        balance_factor: f32,
        cluster_sizes: Option<&[usize]>,
        index: Option<&SimpleIndex>,
    ) -> (Vec<Option<u32>>, Vec<f32>, Vec<f64>) {
        let (membership, dists) = Self::compute_membership_and_dist(
            centroids,
            data,
            dimension,
            distance_type,
            balance_factor,
            cluster_sizes,
            index,
        );

        let _busy = profile::work(Work::Assign);
        let k = centroids.len() / dimension;
        let mut cluster_radius = vec![f32::NEG_INFINITY; k];
        let mut losses = vec![0.0; k];
        for (cluster_id, dist) in membership.iter().zip(dists.iter()) {
            if let (Some(cluster_id), Some(dist)) = (cluster_id, dist) {
                let cluster_id = *cluster_id as usize;
                cluster_radius[cluster_id] = cluster_radius[cluster_id].max(*dist);
                losses[cluster_id] += *dist as f64;
            }
        }
        cluster_radius.iter_mut().for_each(|radius| {
            if *radius == f32::NEG_INFINITY {
                *radius = 0.0;
            }
        });

        (membership, cluster_radius, losses)
    }

    fn compute_membership_and_dist(
        centroids: &[T],
        data: &[T],
        dimension: usize,
        distance_type: DistanceType,
        balance_factor: f32,
        cluster_sizes: Option<&[usize]>,
        index: Option<&SimpleIndex>,
    ) -> (Vec<Option<u32>>, Vec<Option<f32>>);

    /// Nearest centroid of every row of `data` named by `indices`, without
    /// balancing: how hierarchical training hands a node's vectors to its
    /// sub-clusters. `None` for a row whose distances are all NaN.
    fn membership_of_rows(
        centroids: &[T],
        data: &[T],
        dimension: usize,
        indices: &[usize],
        distance_type: DistanceType,
    ) -> Vec<Option<u32>>
    where
        T: Clone + Send + Sync,
        Self: Sized,
    {
        gathered_membership_of_rows::<T, Self>(centroids, data, dimension, indices, distance_type)
    }

    /// Construct a new KMeans model.
    fn to_kmeans(
        data: &[T],
        dimension: usize,
        k: usize,
        membership: &[Option<u32>],
        cluster_sizes: &mut [usize],
        distance_type: DistanceType,
        loss: f64,
    ) -> KMeans;
}

/// [`KMeansAlgo::membership_of_rows`] by gathering the rows in chunks and
/// running [`KMeansAlgo::compute_membership_and_dist`] on each, so that no copy
/// of the whole node is ever held.
fn gathered_membership_of_rows<T: Num + Clone + Send + Sync, Algo: KMeansAlgo<T>>(
    centroids: &[T],
    data: &[T],
    dimension: usize,
    indices: &[usize],
    distance_type: DistanceType,
) -> Vec<Option<u32>> {
    let chunk_rows = (MEMBERSHIP_CHUNK_BYTES / (dimension * size_of::<T>())).max(1);
    indices
        .par_chunks(chunk_rows)
        .flat_map_iter(|chunk| {
            let gather_busy = profile::work(Work::Gather);
            let mut rows = Vec::with_capacity(chunk.len() * dimension);
            for &idx in chunk {
                rows.extend_from_slice(&data[idx * dimension..(idx + 1) * dimension]);
            }
            drop(gather_busy);
            let (membership, _) = Algo::compute_membership_and_dist(
                centroids,
                &rows,
                dimension,
                distance_type,
                0.0,
                None,
                None,
            );
            membership
        })
        .collect()
}

/// Whether an `f32` centroid table of `num_values` values is small enough for
/// the transposed [`L2Prepared`] kernel, as PQ sub-vector codebooks are.
fn fits_l2_prepared(num_values: usize, dimension: usize) -> bool {
    dimension <= L2_PREPARED_MAX_DIMENSION && num_values * size_of::<f32>() <= L2_PREPARED_MAX_BYTES
}

/// The nearest centroid of every `f32` vector of `data` under L2 and the
/// squared distance to it, with the tiled GEMM of e-means assignment.
fn gemm_membership_and_dist(
    centroids: &[f32],
    data: &[f32],
    dimension: usize,
    f32_l2: F32L2Kernel,
) -> (Vec<Option<u32>>, Vec<Option<f32>>) {
    let prepared = f32::prepare_centroids(centroids, dimension, f32_l2);
    let num_rows = data.len() / dimension;
    let chunk_rows = membership_task_rows(num_rows, dimension);
    data[..num_rows * dimension]
        .par_chunks(chunk_rows * dimension)
        .flat_map_iter(|vectors| {
            let _busy = profile::work(Work::Assign);
            let rows: Vec<usize> = (0..vectors.len() / dimension).collect();
            let mut assignments = Vec::with_capacity(rows.len());
            f32::assign_rows(
                vectors,
                dimension,
                centroids,
                &prepared,
                &rows,
                &mut assignments,
            );
            assignments.into_iter().map(Option::unzip)
        })
        .unzip()
}

/// [`gemm_membership_and_dist`] under Dot distance, `1 - x.c`: the centroid of
/// every `f32` vector of `data` that minimizes that distance plus its entry of
/// `biases` (none when unbalanced), and the unbiased distance to it.
fn gemm_dot_membership_and_dist(
    centroids: &[f32],
    data: &[f32],
    dimension: usize,
    biases: Option<Vec<f32>>,
) -> (Vec<Option<u32>>, Vec<Option<f32>>) {
    let prepared = DotCentroids::new(centroids, dimension, biases);
    let num_rows = data.len() / dimension;
    let chunk_rows = membership_task_rows(num_rows, dimension);
    data[..num_rows * dimension]
        .par_chunks(chunk_rows * dimension)
        // Lloyd iterations of a hierarchy node trained on this thread take
        // this path too, so it must stay inline there.
        .with_min_len(job_min_len(1))
        .flat_map_iter(|vectors| {
            let _busy = profile::work(Work::Assign);
            let rows: Vec<usize> = (0..vectors.len() / dimension).collect();
            let mut assignments = Vec::with_capacity(rows.len());
            assign_rows_dot(
                vectors,
                dimension,
                centroids,
                &prepared,
                &rows,
                &mut assignments,
            );
            assignments.into_iter().map(Option::unzip)
        })
        .unzip()
}

/// Rows per GEMM membership task over `num_rows` rows.
fn membership_task_rows(num_rows: usize, dimension: usize) -> usize {
    (MEMBERSHIP_CHUNK_BYTES / (dimension * size_of::<f32>()))
        .min(num_rows.div_ceil(MEMBERSHIP_MIN_TASKS))
        .max(MEMBERSHIP_MIN_TASK_ROWS)
}

/// [`KMeansAlgo::membership_of_rows`] for `f32` vectors under L2 or Dot: every
/// task scores its rows against all centroids with the tiled GEMM of e-means
/// assignment, reading the rows in place. Tasks are sequential inside, so the
/// parallelism comes from the many chunks of a large node and from sibling
/// nodes, never from rayon jobs per vector.
fn gemm_membership_of_rows(
    centroids: &[f32],
    data: &[f32],
    dimension: usize,
    indices: &[usize],
    is_dot: bool,
    f32_l2: F32L2Kernel,
) -> Vec<Option<u32>> {
    enum Prepared {
        L2(CenteredCentroids),
        Dot(DotCentroids),
    }
    let prepared = if is_dot {
        Prepared::Dot(DotCentroids::new(centroids, dimension, None))
    } else {
        Prepared::L2(f32::prepare_centroids(centroids, dimension, f32_l2))
    };
    let chunk_rows = membership_task_rows(indices.len(), dimension);
    indices
        .par_chunks(chunk_rows)
        .flat_map_iter(|rows| {
            let _busy = profile::work(Work::Assign);
            let mut assignments = Vec::with_capacity(rows.len());
            match &prepared {
                Prepared::L2(prepared) => {
                    f32::assign_rows(data, dimension, centroids, prepared, rows, &mut assignments)
                }
                Prepared::Dot(prepared) => {
                    assign_rows_dot(data, dimension, centroids, prepared, rows, &mut assignments)
                }
            }
            assignments
                .into_iter()
                .map(|assignment| assignment.map(|(centroid, _)| centroid))
        })
        .collect()
}

/// Reads a `T::Native` slice as `f16` when — and only when — that is what it is.
///
/// The default body answers `None`, so every element type opts out until it
/// says otherwise, and [`Float16Type`] is the one that overrides it with the
/// identity. That keeps "is this f16?" a compile-time property of `T` for the
/// dot-distance kernel below, rather than a `DataType` comparison paired with a
/// transmute whose correctness the compiler cannot check.
pub(crate) trait MaybeF16: ArrowNumericType {
    fn as_f16_slice(_values: &[Self::Native]) -> Option<&[f16]> {
        None
    }
}

impl MaybeF16 for Float16Type {
    fn as_f16_slice(values: &[f16]) -> Option<&[f16]> {
        Some(values)
    }
}
impl MaybeF16 for Float32Type {}
impl MaybeF16 for Float64Type {}

/// The `f32` counterpart of [`MaybeF16`], for the pre-transposed L2 path below.
pub(crate) trait MaybeF32: ArrowNumericType {
    fn as_f32_slice(_values: &[Self::Native]) -> Option<&[f32]> {
        None
    }
}

impl MaybeF32 for Float32Type {
    fn as_f32_slice(values: &[f32]) -> Option<&[f32]> {
        Some(values)
    }
}
impl MaybeF32 for Float16Type {}
impl MaybeF32 for Float64Type {}

/// [`L2Prepared`] (SoA, all centroids of a vector in one pass) is used only for
/// PQ sub-vectors: at most 16 dimensions, where the per-centroid kernels are
/// dominated by call overhead (a 16 × 512 IVF node ran 4× slower through SoA),
/// and a table that fits the L1 data cache.
const L2_PREPARED_MAX_DIMENSION: usize = 16;
const L2_PREPARED_MAX_BYTES: usize = 32 * 1024;

thread_local! {
    /// Set while this thread trains one node of the hierarchy by itself; see
    /// [`train_on_this_thread`].
    static TRAINS_ON_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
}

/// The `with_min_len` of a k-means rayon loop that would otherwise use `min`:
/// `usize::MAX` while [`train_on_this_thread`] runs, so the loop is a single
/// job that runs inline.
fn job_min_len(min: usize) -> usize {
    if TRAINS_ON_THIS_THREAD.get() {
        usize::MAX
    } else {
        min
    }
}

/// Runs `train` with every k-means rayon loop on this thread as one inline
/// job: no fork, no join, no work stealing. Hierarchical training uses it once
/// sibling nodes alone outnumber the threads, where splitting a node's small
/// loops across threads only spends time in rayon's scheduler. Results are the
/// same either way: chunk boundaries, and with them summation order, do not
/// depend on how chunks are grouped into jobs.
fn train_on_this_thread<R>(train: impl FnOnce() -> R) -> R {
    // Restore rather than clear: a loop outside this module may still split
    // and join, and the job this thread steals meanwhile sets its own state.
    let previous = TRAINS_ON_THIS_THREAD.replace(true);
    let result = train();
    TRAINS_ON_THIS_THREAD.set(previous);
    result
}

/// Vector-centroid coordinate pairs one rayon job of a membership pass scores
/// at least, about 50 µs of work. One job per vector would drown small
/// centroid tables, such as the 16-centroid nodes of hierarchical training, in
/// work-stealing overhead: on 96 threads most CPU time went to rayon's
/// scheduler, and training slowed down as threads were added.
const MIN_JOB_DISTANCE_TERMS: usize = 1 << 17;

/// Centroid tables up to this size are summed with one partial table per data
/// chunk ([`sum_members_single_pass`]); larger tables keep the centroid-split
/// update, whose redundant passes over the data cost less than replicating the
/// table per chunk.
const SINGLE_PASS_SUMS_MAX_BYTES: usize = 1024 * 1024;
/// Chunks, hence partial tables and workers, of a single-pass update. Fixed
/// rather than derived from the CPU count so the summation order, and with it
/// the trained centroids, is the same on every host.
const SINGLE_PASS_MAX_CHUNKS: usize = 64;

/// Sums the members of each centroid with one partial table per chunk of
/// `rows_per_chunk` rows, merged in chunk order. Memberships outside `0..k`
/// are skipped, as the centroid-split update skips them.
/// Accumulate in f64 so f16/f32 cluster sums cannot overflow their storage type.
fn sum_members_single_pass<N: Float + Send + Sync>(
    data: &[N],
    dimension: usize,
    k: usize,
    membership: &[Option<u32>],
    rows_per_chunk: usize,
) -> Vec<f64> {
    let partial_sums = data
        .par_chunks(rows_per_chunk * dimension)
        .zip(membership.par_chunks(rows_per_chunk))
        .with_min_len(job_min_len(1))
        .map(|(vectors, members)| {
            let _busy = profile::work(Work::Update);
            let mut sums = vec![0.0; k * dimension];
            for (vector, cluster_id) in vectors.chunks(dimension).zip(members) {
                if let Some(cluster_id) = cluster_id.filter(|&id| (id as usize) < k) {
                    let centroid = &mut sums[cluster_id as usize * dimension..][..dimension];
                    centroid.iter_mut().zip(vector).for_each(|(c, v)| {
                        *c += v.to_f64().expect("Arrow floats can be represented as f64")
                    });
                }
            }
            sums
        })
        .collect::<Vec<_>>();
    let _busy = profile::work(Work::Update);
    partial_sums
        .into_iter()
        .reduce(|mut total, sums| {
            total.iter_mut().zip(sums).for_each(|(t, s)| *t += s);
            total
        })
        .unwrap_or_else(|| vec![0.0; k * dimension])
}

/// Sums the members of each centroid with the centroids split across workers.
/// Each owner scans the memberships or uses a stable row index when indexing
/// can amortize the repeated scans. Both visit a centroid's rows in input order.
fn sum_members_centroid_split<N: Float + Send + Sync>(
    data: &[N],
    dimension: usize,
    k: usize,
    membership: &[Option<u32>],
    num_cpus: usize,
) -> Vec<f64> {
    let mut centroids = vec![0.0; k * dimension];

    let num_cpus = if k < num_cpus || k < 16 { 1 } else { num_cpus };
    let chunk_size = k / num_cpus;
    let centroid_chunks = centroids
        .par_chunks_mut(dimension * chunk_size)
        .enumerate()
        .with_max_len(1);

    // The rescan also handles a trailing partial vector. Only index whole rows.
    if data.len().is_multiple_of(dimension)
        && !TRAINS_ON_THIS_THREAD.get()
        && let Some(owner_index) = MembershipOwnerIndex::for_workload::<N>(
            &membership[..membership.len().min(data.len() / dimension)],
            dimension,
            k,
            chunk_size,
            num_cpus.min(rayon::current_num_threads()),
        )
    {
        centroid_chunks.for_each(|(owner, centroids)| {
            let _busy = profile::work(Work::Update);
            let first_cluster = owner * chunk_size;
            for row in owner_index.rows_for_owner(owner) {
                let cluster_id = membership[row].expect("indexed row has a cluster") as usize;
                let local_id = cluster_id - first_cluster;
                let centroid = &mut centroids[local_id * dimension..][..dimension];
                let vector = &data[row * dimension..][..dimension];
                centroid.iter_mut().zip(vector).for_each(|(c, v)| {
                    *c += v.to_f64().expect("Arrow floats can be represented as f64")
                });
            }
        });
    } else {
        centroid_chunks.for_each(|(i, centroids)| {
            let _busy = profile::work(Work::Update);
            let start = i * chunk_size;
            let end = ((i + 1) * chunk_size).min(k);
            data.chunks(dimension)
                .zip(membership.iter())
                .filter_map(|(vector, cluster_id)| {
                    cluster_id.map(|cluster_id| (vector, cluster_id as usize))
                })
                .for_each(|(vector, cluster_id)| {
                    if start <= cluster_id && cluster_id < end {
                        let local_id = cluster_id - start;
                        let centroid =
                            &mut centroids[local_id * dimension..(local_id + 1) * dimension];
                        centroid.iter_mut().zip(vector).for_each(|(c, v)| {
                            *c += v.to_f64().expect("Arrow floats can be represented as f64")
                        });
                    }
                });
        });
    }
    centroids
}

/// Per-thread score-buffer budget for [`dot_membership_amx_f16`], in f32
/// values: 256 KB, sized to stay within a typical private L2 alongside the
/// vectors and packed centroids a block streams past.
const AMX_DOT_SCRATCH_F32: usize = 64 * 1024;

/// Assigns each row of `data` (row-major `[_, dimension]`) to its nearest
/// centroid under dot distance using the AMX-FP16 GEMM, scoring 32 vectors
/// against every centroid per tile pass instead of one vector at a time.
///
/// `None` — the kernel is unavailable on this build or host, or the shape does
/// not suit it — means the caller must run its own per-vector path. The output
/// is otherwise identical in content and order to that path: `(centroid,
/// distance)` per row, `None` for a row whose distances are all NaN.
///
/// Answers only "can this shape run here": the `LANCE_DISABLE_AMX` kill switch
/// is checked by the caller, so the accelerated path stays directly testable
/// while production traffic honours an operator who turned it off.
fn dot_membership_amx_f16(
    centroids: &[f16],
    data: &[f16],
    dimension: usize,
    balance_factor: f32,
    cluster_sizes: Option<&[usize]>,
) -> Option<Vec<Option<(u32, f32)>>> {
    let k = centroids.len() / dimension;
    // Under one full 32-wide k-pass the GEMM degenerates to the kernel's scalar
    // cleanup, so `dimension` still has to clear 32.
    //
    // `k` only has to clear 16, not the kernel's 32-centroid block width. The
    // hierarchical k-means splitter caps every sub-clustering at
    // `hierarchical_k` (16 by default), so a 32-centroid floor kept the GEMM out
    // of every one of those sub-clusterings -- inside `train_ivf` it only ever
    // ran for the closing assignment against the full centroid set, and during
    // shuffle. A 16-centroid block half-fills the kernel's 32-wide pass with the
    // zero padding `PackedCentroidsF16` already appends. The kernel accepts a
    // half-filled block, which lets those sub-clusterings use the GEMM instead
    // of scoring one vector at a time, at the cost of wasting half the columns.
    if dimension < 32 || k < 16 {
        return None;
    }
    let packed = PackedCentroidsF16::new(centroids, k, dimension)?;
    let n_padded = packed.num_centroids_padded();
    // Rows per block: as many as the scratch budget buys, rounded down to the
    // kernel's 32-row granularity, and capped so a large input still splits
    // into enough blocks to spread across threads. Very large `k` blows the
    // budget on a single row, hence the lower clamp back to one tile pass.
    let block_rows = ((AMX_DOT_SCRATCH_F32 / n_padded) & !31).clamp(32, 512);
    // Precomputed once, not per row. The bias depends only on the centroid, so
    // rebuilding it inside the loop would repeat `k` multiplications for every
    // one of the `n` vectors -- `n * k` of them across the call, against `k` here.
    let biases: Option<Vec<f32>> = cluster_sizes.map(|sizes| {
        sizes
            .iter()
            .map(|size| balance_factor * *size as f32)
            .collect()
    });
    let biases = || biases.as_deref().map(|b| b.iter().copied());

    Some(
        data.par_chunks(block_rows * dimension)
            .with_min_len(job_min_len(1))
            .map_init(
                || (vec![0f32; block_rows * n_padded], vec![0f32; k]),
                |(scores, distances), block| {
                    let rows = block.len() / dimension;
                    let tiled = rows - rows % 32;
                    let mut assignments = Vec::with_capacity(rows);

                    packed.score(block, tiled, dimension, scores, n_padded);
                    for row in 0..tiled {
                        // Only the first `k` columns. The rest score the zero
                        // centroids padding `n` up to the kernel's block size,
                        // at distance exactly 1.0 — which beats every real
                        // centroid whose dot product happens to be negative.
                        let dots = &scores[row * n_padded..row * n_padded + k];
                        assignments.push(argmin_value_float_with_bias(
                            dots.iter().map(|dot| 1.0 - dot),
                            biases(),
                        ));
                    }
                    // Rows past the last whole tile pass keep the per-vector path.
                    for vector in block[tiled * dimension..].chunks(dimension) {
                        dot_distance_batch_into(vector, centroids, dimension, distances);
                        assignments.push(argmin_value_float_with_bias(
                            distances.iter().copied(),
                            biases(),
                        ));
                    }
                    assignments
                },
            )
            .flatten_iter()
            .collect(),
    )
}

pub struct KMeansAlgoFloat<T: ArrowNumericType, const FOUR_ACCUMULATORS: bool = false>
where
    T::Native: Float + Num,
{
    phantom_data: std::marker::PhantomData<T>,
}

impl<T: ArrowNumericType + MaybeF16 + MaybeF32, const FOUR_ACCUMULATORS: bool> KMeansAlgo<T::Native>
    for KMeansAlgoFloat<T, FOUR_ACCUMULATORS>
where
    T::Native: Float + Dot + L2 + MulAssign + DivAssign + AddAssign + FromPrimitive + Sync,
    PrimitiveArray<T>: From<Vec<T::Native>>,
{
    const F32_L2: F32L2Kernel = if FOUR_ACCUMULATORS {
        F32L2Kernel::FourAccumulators
    } else {
        F32L2Kernel::Standard
    };

    fn compute_membership_and_dist(
        centroids: &[T::Native],
        data: &[T::Native],
        dimension: usize,
        distance_type: DistanceType,
        balance_factor: f32,
        cluster_sizes: Option<&[usize]>,
        index: Option<&SimpleIndex>,
    ) -> (Vec<Option<u32>>, Vec<Option<f32>>) {
        let biases =
            || cluster_sizes.map(|size| size.iter().map(|size| balance_factor * *size as f32));
        // Large centroid tables keep one vector per job: a vector already
        // carries enough work there.
        let min_rows = MIN_JOB_DISTANCE_TERMS.div_ceil(centroids.len().max(1));
        // Unbiased L2 assignment against a table too large for `L2Prepared`,
        // as in the IVF shuffle: one GEMM per tile instead of one kernel call
        // per vector-centroid pair.
        if index.is_none()
            && distance_type == DistanceType::L2
            && cluster_sizes.is_none()
            && let (Some(centroids), Some(data)) =
                (T::as_f32_slice(centroids), T::as_f32_slice(data))
            && !fits_l2_prepared(centroids.len(), dimension)
        {
            return gemm_membership_and_dist(centroids, data, dimension, Self::F32_L2);
        }
        // Dot assignment of `f32` vectors, balanced or not, as in Lloyd
        // training and the IVF shuffle. PQ-sized tables keep the per-vector
        // kernel, as under L2, and `f16` keeps the AMX path below.
        if index.is_none()
            && distance_type == DistanceType::Dot
            && let (Some(centroids), Some(data)) =
                (T::as_f32_slice(centroids), T::as_f32_slice(data))
            && !fits_l2_prepared(centroids.len(), dimension)
        {
            let biases = cluster_sizes.map(|sizes| {
                sizes
                    .iter()
                    .map(|size| balance_factor * *size as f32)
                    .collect()
            });
            return gemm_dot_membership_and_dist(centroids, data, dimension, biases);
        }
        let cluster_and_dists = match index {
            Some(index) => data
                .par_chunks(dimension)
                .map_init(
                    || index.visited_generator(),
                    |visited, vec| {
                        let query = PrimitiveArray::<T>::from_iter_values(vec.iter().copied());
                        // unable to use balance_factor here because index.search returns the closest centroid
                        index
                            .search(Arc::new(query), visited)
                            .map(|(id, dist)| Some((id, dist)))
                            .unwrap()
                    },
                )
                .collect::<Vec<_>>(),
            None => match distance_type {
                DistanceType::L2 => match T::as_f32_slice(centroids)
                    .zip(T::as_f32_slice(data))
                    .filter(|(centroids, _)| fits_l2_prepared(centroids.len(), dimension))
                {
                    // PQ sub-vector codebooks: one SoA pass per vector instead of one
                    // kernel call per centroid, whose call and dispatch overhead
                    // dominates at these dimensions.
                    Some((centroids, data)) => {
                        let prepared = L2Prepared::new(centroids, dimension);
                        data.par_chunks(dimension)
                            .with_min_len(job_min_len(min_rows))
                            .map_init(
                                || vec![0f32; prepared.num_targets()],
                                |dists, vec| {
                                    let _busy = profile::work(Work::Assign);
                                    prepared.distances_into(vec, dists);
                                    argmin_value_float_with_bias(dists.iter().copied(), biases())
                                },
                            )
                            .collect::<Vec<_>>()
                    }
                    None => data
                        .par_chunks(dimension)
                        .with_min_len(job_min_len(min_rows))
                        .map_init(
                            || vec![0.0; centroids.len() / dimension],
                            |distances, vec| {
                                let _busy = profile::work(Work::Assign);
                                l2_distance_batch_into(vec, centroids, dimension, distances);
                                argmin_value_float_with_bias(distances.iter().copied(), biases())
                            },
                        )
                        .collect::<Vec<_>>(),
                },
                DistanceType::Dot => T::as_f16_slice(centroids)
                    .zip(T::as_f16_slice(data))
                    // The kill switch is enforced here rather than inside the
                    // kernel wrapper: this is the one place production work is
                    // routed onto the GEMM, and `prefers_flat_amx_assignment`
                    // reads the same flag, so the two stay in lockstep.
                    .filter(|_| amx_fp16_available())
                    .and_then(|(centroids, data)| {
                        dot_membership_amx_f16(
                            centroids,
                            data,
                            dimension,
                            balance_factor,
                            cluster_sizes,
                        )
                    })
                    .unwrap_or_else(|| {
                        data.par_chunks(dimension)
                            .with_min_len(job_min_len(min_rows))
                            .map_init(
                                || vec![0.0; centroids.len() / dimension],
                                |distances, vec| {
                                    dot_distance_batch_into(vec, centroids, dimension, distances);
                                    argmin_value_float_with_bias(
                                        distances.iter().copied(),
                                        cluster_sizes.map(|size| {
                                            size.iter().map(|size| balance_factor * *size as f32)
                                        }),
                                    )
                                },
                            )
                            .collect::<Vec<_>>()
                    }),
                _ => {
                    panic!(
                        "KMeans::find_partitions: {} is not supported",
                        distance_type
                    );
                }
            },
        };

        let _busy = profile::work(Work::Assign);
        cluster_and_dists.into_iter().map(Option::unzip).unzip()
    }

    fn membership_of_rows(
        centroids: &[T::Native],
        data: &[T::Native],
        dimension: usize,
        indices: &[usize],
        distance_type: DistanceType,
    ) -> Vec<Option<u32>> {
        match (T::as_f32_slice(centroids), T::as_f32_slice(data)) {
            (Some(centroids), Some(data))
                if matches!(distance_type, DistanceType::L2 | DistanceType::Dot) =>
            {
                gemm_membership_of_rows(
                    centroids,
                    data,
                    dimension,
                    indices,
                    distance_type == DistanceType::Dot,
                    Self::F32_L2,
                )
            }
            _ => gathered_membership_of_rows::<T::Native, Self>(
                centroids,
                data,
                dimension,
                indices,
                distance_type,
            ),
        }
    }

    fn to_kmeans(
        data: &[T::Native],
        dimension: usize,
        k: usize,
        membership: &[Option<u32>],
        cluster_sizes: &mut [usize],
        distance_type: DistanceType,
        loss: f64,
    ) -> KMeans {
        let mut centroids = if k * dimension * size_of::<f64>() <= SINGLE_PASS_SUMS_MAX_BYTES {
            let rows_per_chunk = membership.len().div_ceil(SINGLE_PASS_MAX_CHUNKS).max(1);
            sum_members_single_pass(data, dimension, k, membership, rows_per_chunk)
        } else {
            sum_members_centroid_split(
                data,
                dimension,
                k,
                membership,
                get_num_compute_intensive_cpus(),
            )
        };

        centroids
            .par_chunks_mut(dimension)
            .zip(cluster_sizes.par_iter())
            .with_min_len(job_min_len(1))
            .for_each(|(centroid, &cnt)| {
                let _busy = profile::work(Work::Update);
                if cnt > 0 {
                    let norm = 1.0 / cnt as f64;
                    centroid.iter_mut().for_each(|v| *v *= norm);
                }
            });

        let _busy = profile::work(Work::Update);
        let mut centroids: Vec<T::Native> = centroids
            .into_iter()
            .map(|value| {
                T::Native::from_f64(value).expect("f64 converts to all Arrow floating point types")
            })
            .collect();

        let empty_clusters = cluster_sizes.iter().filter(|&cnt| *cnt == 0).count();
        if empty_clusters as f32 / k as f32 > 0.1 {
            if data.len() / dimension < k * 256 {
                warn!(
                    "KMeans: more than 10% of clusters are empty: {} of {}.\nHelp: this could mean your dataset \
                is too small to have a meaningful index ({} < {}) or has many duplicate vectors.",
                    empty_clusters,
                    k,
                    data.len() / dimension,
                    k * 256
                );
            } else {
                warn!(
                    "KMeans: more than 10% of clusters are empty: {} of {}.\nHelp: this could mean your dataset \
                has many duplicate vectors.",
                    empty_clusters, k
                );
            }
        }

        split_clusters(cluster_sizes, &mut centroids, dimension);

        let mut model = KMeans {
            centroids: Arc::new(PrimitiveArray::<T>::from(centroids)),
            dimension,
            distance_type,
            loss,
        };
        model.normalize_dot_centroids();
        model
    }
}

struct KModeAlgo {}

impl KMeansAlgo<u8> for KModeAlgo {
    fn compute_membership_and_dist(
        centroids: &[u8],
        data: &[u8],
        dimension: usize,
        distance_type: DistanceType,
        balance_factor: f32,
        cluster_sizes: Option<&[usize]>,
        _: Option<&SimpleIndex>,
    ) -> (Vec<Option<u32>>, Vec<Option<f32>>) {
        assert_eq!(distance_type, DistanceType::Hamming);
        let cluster_and_dists = data
            .par_chunks(dimension)
            .map(|vec| {
                argmin_value(
                    centroids
                        .chunks_exact(dimension)
                        .enumerate()
                        .map(|(id, c)| {
                            hamming(vec, c)
                                + balance_factor
                                    * cluster_sizes.map(|sizes| sizes[id] as f32).unwrap_or(0.0)
                        }),
                )
            })
            .collect::<Vec<_>>();
        let _busy = profile::work(Work::Assign);
        cluster_and_dists.into_iter().map(Option::unzip).unzip()
    }

    fn to_kmeans(
        data: &[u8],
        dimension: usize,
        k: usize,
        membership: &[Option<u32>],
        _cluster_sizes: &mut [usize],
        distance_type: DistanceType,
        loss: f64,
    ) -> KMeans {
        assert_eq!(distance_type, DistanceType::Hamming);

        let mut clusters = HashMap::<u32, Vec<usize>>::new();
        membership.iter().enumerate().for_each(|(i, part_id)| {
            if let Some(part_id) = part_id {
                clusters.entry(*part_id).or_default().push(i);
            }
        });
        let centroids = (0..k as u32)
            .into_par_iter()
            .flat_map(|part_id| {
                if let Some(vecs) = clusters.get(&part_id) {
                    let mut ones = vec![0_u32; dimension * 8];
                    let cnt = vecs.len() as u32;
                    vecs.iter().for_each(|&i| {
                        let vec = &data[i * dimension..(i + 1) * dimension];
                        ones.iter_mut()
                            .zip(vec.view_bits::<Lsb0>())
                            .for_each(|(c, v)| {
                                if *v.as_ref() {
                                    *c += 1;
                                }
                            });
                    });

                    let bits = ones.iter().map(|&c| c * 2 > cnt).collect::<BitVec<u8>>();
                    bits.as_raw_slice()
                        .iter()
                        .copied()
                        .map(Some)
                        .collect::<Vec<_>>()
                } else {
                    vec![None; dimension]
                }
            })
            .collect::<Vec<_>>();

        KMeans {
            centroids: Arc::new(UInt8Array::from(centroids)),
            dimension,
            distance_type,
            loss,
        }
    }
}

/// Cluster id assignment for each vector in a batch.
pub type KMeansMembership = Vec<Option<u32>>;

/// Distance from each vector to its assigned centroid.
pub type KMeansDistances = Vec<Option<f32>>;

/// Maximum assignment distance per centroid.
pub type KMeansClusterRadii = Vec<f32>;

/// Sum of assignment distances per centroid.
pub type KMeansClusterLosses = Vec<f64>;

/// Batch assignment results with per-centroid radii and losses.
pub type KMeansMembershipAndLoss = (KMeansMembership, KMeansClusterRadii, KMeansClusterLosses);

/// Batch assignment results with per-vector distances.
pub type KMeansMembershipAndDistances = (KMeansMembership, KMeansDistances);

/// Rows gathered per centroid to train one node of the hierarchy; the same
/// prefix `train_kmeans` keeps for itself.
const TRAINING_ROWS_PER_CENTROID: usize = 512;
/// Bytes of vectors gathered at a time when assigning a node's rows to its
/// sub-clusters. One such chunk is held per worker thread, so this is sized in
/// bytes rather than rows: a row-count budget would hold a multiple of it on
/// high-dimensional data.
const MEMBERSHIP_CHUNK_BYTES: usize = 4 * 1024 * 1024;
/// A node's rows are split into at least this many GEMM membership tasks,
/// unless that would leave fewer than [`MEMBERSHIP_MIN_TASK_ROWS`] per task, so
/// nodes with few siblings still spread across the pool.
const MEMBERSHIP_MIN_TASKS: usize = 64;
/// Rows below which a GEMM membership task would spend more on scheduling than
/// on scoring.
const MEMBERSHIP_MIN_TASK_ROWS: usize = 256;

/// One leaf of the proportional hierarchy: a centroid and the training vectors
/// it was fitted on.
struct Leaf<N> {
    centroid: Vec<N>,
    indices: Vec<usize>,
}

/// Apportion `quota` centroids over sub-clusters of the given sizes so that each
/// sub-cluster's share follows its share of the vectors (largest-remainder
/// rounding). A sub-cluster never gets more centroids than it has vectors, and
/// one whose share rounds to zero gets none.
fn allocate_quotas(sizes: &[usize], quota: usize) -> Vec<usize> {
    let total: usize = sizes.iter().sum();
    debug_assert!(
        total > 0,
        "cannot apportion centroids over empty sub-clusters"
    );
    let mut quotas: Vec<usize> = sizes
        .iter()
        .map(|&size| (quota * size / total).min(size))
        .collect();
    let mut remaining = quota.saturating_sub(quotas.iter().sum::<usize>());
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    order.sort_by_key(|&i| (Reverse(quota * sizes[i] % total), Reverse(sizes[i])));
    // Hand out the remainder by fractional share, going around again while some
    // sub-cluster still has room for another centroid.
    while remaining > 0 {
        let mut handed = 0;
        for &i in &order {
            if remaining == 0 {
                break;
            }
            if quotas[i] < sizes[i] {
                quotas[i] += 1;
                remaining -= 1;
                handed += 1;
            }
        }
        if handed == 0 {
            break;
        }
    }
    quotas
}

/// KMeans implementation for Apache Arrow Arrays.
#[derive(Debug, Clone)]
pub struct KMeans {
    /// Flattened array of centroids.
    ///
    /// dimension * k of floating number.
    pub centroids: ArrayRef,

    /// The dimension of each vector.
    pub dimension: usize,

    /// How to calculate distance between two vectors.
    pub distance_type: DistanceType,

    /// The loss of the last training.
    pub loss: f64,
}

impl KMeans {
    fn normalize_dot_centroids(&mut self) {
        if self.distance_type != DistanceType::Dot {
            return;
        }
        self.centroids = match self.centroids.data_type() {
            DataType::Float16 => {
                normalize_centroids(self.centroids.as_primitive::<Float16Type>(), self.dimension)
            }
            DataType::Float32 => {
                normalize_centroids(self.centroids.as_primitive::<Float32Type>(), self.dimension)
            }
            DataType::Float64 => {
                normalize_centroids(self.centroids.as_primitive::<Float64Type>(), self.dimension)
            }
            _ => self.centroids.clone(),
        };
    }

    fn empty(dimension: usize, distance_type: DistanceType) -> Self {
        Self {
            centroids: arrow_array::array::new_empty_array(&DataType::Float32),
            dimension,
            distance_type,
            loss: f64::MAX,
        }
    }

    /// Create a [`KMeans`] with existing centroids.
    /// It is useful for continuing training.
    pub fn with_centroids(
        centroids: ArrayRef,
        dimension: usize,
        distance_type: DistanceType,
        loss: f64,
    ) -> Self {
        assert!(matches!(
            centroids.data_type(),
            DataType::Float16 | DataType::Float32 | DataType::Float64 | DataType::UInt8
        ));
        Self {
            centroids,
            dimension,
            distance_type,
            loss,
        }
    }

    /// Initialize a [`KMeans`] with random centroids.
    ///
    /// Parameters
    /// - *data*: training data. provided to do samplings.
    /// - *k*: the number of clusters.
    /// - *distance_type*: the distance type to calculate distance.
    /// - *rng*: random generator.
    fn init_random<T: ArrowPrimitiveType>(
        data: &[T::Native],
        dimension: usize,
        k: usize,
        rng: impl Rng,
        distance_type: DistanceType,
    ) -> Self {
        kmeans_random_init::<T>(data, dimension, k, rng, distance_type)
    }

    /// Train a KMeans model on data with `k` clusters.
    pub fn new(data: &FixedSizeListArray, k: usize, max_iters: u32) -> arrow::error::Result<Self> {
        let params = KMeansParams {
            max_iters,
            distance_type: DistanceType::L2,
            ..Default::default()
        };
        Self::new_with_params(data, k, &params)
    }

    /// Assign a batch of vectors to these centroids and return membership, radius, and loss.
    pub fn compute_membership_and_loss(
        &self,
        data: &FixedSizeListArray,
    ) -> arrow::error::Result<KMeansMembershipAndLoss> {
        let (membership, distances) = self.compute_membership_and_distances(data)?;
        let k = self.centroids.len() / self.dimension;
        let mut cluster_radius = vec![f32::NEG_INFINITY; k];
        let mut losses = vec![0.0; k];
        for (cluster_id, dist) in membership.iter().zip(distances.iter()) {
            if let (Some(cluster_id), Some(dist)) = (cluster_id, dist) {
                let cluster_id = *cluster_id as usize;
                cluster_radius[cluster_id] = cluster_radius[cluster_id].max(*dist);
                losses[cluster_id] += *dist as f64;
            }
        }
        cluster_radius.iter_mut().for_each(|radius| {
            if *radius == f32::NEG_INFINITY {
                *radius = 0.0;
            }
        });
        Ok((membership, cluster_radius, losses))
    }

    /// Assign a batch of vectors to these centroids and return per-vector distances.
    pub fn compute_membership_and_distances(
        &self,
        data: &FixedSizeListArray,
    ) -> arrow::error::Result<KMeansMembershipAndDistances> {
        self.compute_membership_and_distances_with_l2(data, F32L2Kernel::Standard)
    }

    /// Assign with the pairwise reduction selected by the enclosing index build.
    pub fn compute_membership_and_distances_with_l2(
        &self,
        data: &FixedSizeListArray,
        f32_l2: F32L2Kernel,
    ) -> arrow::error::Result<KMeansMembershipAndDistances> {
        if data.value_length() as usize != self.dimension {
            return Err(ArrowError::InvalidArgumentError(format!(
                "KMeans: data dimension {} does not match centroid dimension {}",
                data.value_length(),
                self.dimension
            )));
        }

        // Before the optional centroid index is built, not after: the index is
        // built from `self.distance_type`, and HNSW construction panics on a
        // metric its kernels do not implement, which would beat the dispatch
        // below to the rejection.
        let combination = (
            data.value_type(),
            self.centroids.data_type().clone(),
            self.distance_type,
        );
        match &combination {
            (DataType::Float16, DataType::Float16, DistanceType::L2 | DistanceType::Dot)
            | (DataType::Float32, DataType::Float32, DistanceType::L2 | DistanceType::Dot)
            | (DataType::Float64, DataType::Float64, DistanceType::L2 | DistanceType::Dot)
            | (DataType::UInt8, DataType::UInt8, DistanceType::Hamming) => {}
            (value_type, centroid_type, distance_type) => {
                return Err(ArrowError::InvalidArgumentError(format!(
                    "KMeans: can not compute membership for data type {} with centroid type {} and distance type {}",
                    value_type, centroid_type, distance_type
                )));
            }
        }

        let index = SimpleIndex::may_train_index_with_l2(
            self.centroids.clone(),
            self.dimension,
            self.distance_type,
            f32_l2,
        )
        .map_err(|e| ArrowError::ExternalError(Box::new(e)))?;
        match combination {
            (DataType::Float16, DataType::Float16, DistanceType::L2 | DistanceType::Dot) => {
                let data_values = data.values().as_primitive::<Float16Type>().values();
                let centroids = self.centroids.as_primitive::<Float16Type>().values();
                Ok(KMeansAlgoFloat::<Float16Type>::compute_membership_and_dist(
                    centroids,
                    data_values,
                    self.dimension,
                    self.distance_type,
                    0.0,
                    None,
                    index.as_ref(),
                ))
            }
            (DataType::Float32, DataType::Float32, DistanceType::L2 | DistanceType::Dot) => {
                let data_values = data.values().as_primitive::<Float32Type>().values();
                let centroids = self.centroids.as_primitive::<Float32Type>().values();
                let assign = match f32_l2 {
                    F32L2Kernel::Standard => {
                        KMeansAlgoFloat::<Float32Type>::compute_membership_and_dist
                    }
                    F32L2Kernel::FourAccumulators => {
                        KMeansAlgoFloat::<Float32Type, true>::compute_membership_and_dist
                    }
                };
                Ok(assign(
                    centroids,
                    data_values,
                    self.dimension,
                    self.distance_type,
                    0.0,
                    None,
                    index.as_ref(),
                ))
            }
            (DataType::Float64, DataType::Float64, DistanceType::L2 | DistanceType::Dot) => {
                let data_values = data.values().as_primitive::<Float64Type>().values();
                let centroids = self.centroids.as_primitive::<Float64Type>().values();
                Ok(KMeansAlgoFloat::<Float64Type>::compute_membership_and_dist(
                    centroids,
                    data_values,
                    self.dimension,
                    self.distance_type,
                    0.0,
                    None,
                    index.as_ref(),
                ))
            }
            (DataType::UInt8, DataType::UInt8, DistanceType::Hamming) => {
                let data_values = data.values().as_primitive::<UInt8Type>().values();
                let centroids = self.centroids.as_primitive::<UInt8Type>().values();
                Ok(KModeAlgo::compute_membership_and_dist(
                    centroids,
                    data_values,
                    self.dimension,
                    self.distance_type,
                    0.0,
                    None,
                    index.as_ref(),
                ))
            }
            _ => Err(ArrowError::InvalidArgumentError(format!(
                "KMeans: can not compute membership for data type {} with centroid type {} and distance type {}",
                data.value_type(),
                self.centroids.data_type(),
                self.distance_type
            ))),
        }
    }

    /// Compute the kmeans loss for a batch of vectors against these centroids.
    pub fn compute_loss(&self, data: &FixedSizeListArray) -> arrow::error::Result<f64> {
        let (_, _, losses) = self.compute_membership_and_loss(data)?;
        Ok(losses.iter().sum())
    }

    fn train_kmeans<T: ArrowNumericType, Algo: KMeansAlgo<T::Native>>(
        data: &FixedSizeListArray,
        k: usize,
        params: &KMeansParams,
    ) -> arrow::error::Result<Self>
    where
        T::Native: Num,
    {
        // the data is `num_partitions * sample_rate` vectors,
        // but here `k` may be not `num_partitions` in the case of hierarchical kmeans,
        // so we need to sample the sampled data again here.
        // Keep at most 512 vectors per centroid to bound training cost.
        let data = if data.len() >= k * 512 {
            data.slice(0, k * 512)
        } else {
            data.clone()
        };

        let n = data.len();
        let dimension = data.value_length() as usize;

        let data =
            data.values()
                .as_primitive_opt::<T>()
                .ok_or(ArrowError::InvalidArgumentError(format!(
                    "KMeans: data must be {}, got: {}",
                    T::DATA_TYPE,
                    data.value_type()
                )))?;

        let mut best_kmeans = Self::empty(dimension, params.distance_type);
        let mut cluster_sizes = vec![0; k];
        let mut adjusted_balance_factor = f32::MAX;

        let mut rng = params.rng();
        for redo in 1..=params.redos {
            let init_busy = profile::work(Work::Other);
            let mut kmeans: Self = match &params.init {
                KMeanInit::Random => Self::init_random::<T>(
                    data.values(),
                    dimension,
                    k,
                    &mut rng,
                    params.distance_type,
                ),
                KMeanInit::Incremental(centroids) => Self::with_centroids(
                    centroids.values().clone(),
                    dimension,
                    params.distance_type,
                    f64::MAX,
                ),
            };

            // Random samples and caller-provided training seeds may have
            // different norms; constrain them before the first assignment.
            kmeans.normalize_dot_centroids();
            drop(init_busy);
            let mut loss = f64::MAX;
            for i in 1..=params.max_iters {
                if let Some(cb) = &params.on_progress {
                    cb(i, params.max_iters);
                }
                if i % 10 == 0 {
                    info!(
                        "KMeans training: iteration {} / {}, redo={}",
                        i, params.max_iters, redo
                    );
                };

                let index = SimpleIndex::may_train_index_with_l2(
                    kmeans.centroids.clone(),
                    kmeans.dimension,
                    kmeans.distance_type,
                    Algo::F32_L2,
                )?;

                let assign_phase = profile::phase(Phase::LloydAssign);
                let balance_factor = adjusted_balance_factor.min(params.balance_factor);
                let (membership, radius, losses) = Algo::compute_membership_and_loss(
                    kmeans.centroids.as_primitive::<T>().values(),
                    data.values(),
                    dimension,
                    params.distance_type,
                    balance_factor,
                    Some(&cluster_sizes),
                    index.as_ref(),
                );

                drop(assign_phase);

                let update_phase = profile::phase(Phase::LloydUpdate);
                let sizes_busy = profile::work(Work::Update);
                adjusted_balance_factor =
                    compute_cluster_sizes(&membership, &radius, &losses, &mut cluster_sizes);
                let assigned = cluster_sizes.iter().sum::<usize>();
                if assigned < k {
                    return Err(ArrowError::InvalidArgumentError(format!(
                        "KMeans: only {assigned} of {n} training vectors could be assigned to {k} clusters \
                         at iteration {i}; check for non-finite values or distances that overflow"
                    )));
                }
                let balance_loss = compute_balance_loss(&cluster_sizes, n, balance_factor);
                let last_loss = losses.iter().sum::<f64>() + balance_loss as f64;
                drop(sizes_busy);

                kmeans = Algo::to_kmeans(
                    data.values(),
                    dimension,
                    k,
                    &membership,
                    &mut cluster_sizes,
                    params.distance_type,
                    last_loss,
                );
                drop(update_phase);
                // Keep `last_loss` as the scale reference to preserve the legacy
                // convergence threshold.
                if kmeans_has_converged(loss, last_loss, params.tolerance) {
                    let relative_loss_diff = if last_loss == 0.0 {
                        if loss == 0.0 { 0.0 } else { f64::INFINITY }
                    } else {
                        (loss - last_loss).abs() / last_loss.abs()
                    };
                    info!(
                        "KMeans training: converged at iteration {} / {}, redo={}, loss={}, last_loss={}, loss_diff={}",
                        i, params.max_iters, redo, loss, last_loss, relative_loss_diff
                    );
                    break;
                }
                loss = last_loss;
            }
            if kmeans.loss < best_kmeans.loss {
                best_kmeans = kmeans;
            }
        }

        Ok(best_kmeans)
    }

    /// Helper function to create a FixedSizeListArray from indices
    fn create_array_from_indices<T: ArrowNumericType>(
        indices: &[usize],
        data_values: &[T::Native],
        dimension: usize,
    ) -> arrow::error::Result<FixedSizeListArray>
    where
        T::Native: Clone,
        PrimitiveArray<T>: From<Vec<T::Native>>,
    {
        let _busy = profile::work(Work::Gather);
        let mut subset_data = Vec::with_capacity(indices.len() * dimension);
        for &idx in indices {
            let start = idx * dimension;
            let end = start + dimension;
            subset_data.extend_from_slice(&data_values[start..end]);
        }
        let array = PrimitiveArray::<T>::from(subset_data);
        FixedSizeListArray::try_new_from_values(array, dimension as i32)
    }

    /// Train a hierarchical KMeans model when k > 256.
    ///
    /// Grows the centroid tree with size-proportional quotas
    /// ([`Self::train_hierarchical_proportional`]), then optionally refines every
    /// centroid against the whole sample ([`KMeansParams::refine_iters`]).
    fn train_hierarchical_kmeans<T: ArrowNumericType, Algo: KMeansAlgo<T::Native>>(
        data: &FixedSizeListArray,
        target_k: usize,
        params: &KMeansParams,
    ) -> arrow::error::Result<Self>
    where
        T::Native: Num,
        PrimitiveArray<T>: From<Vec<T::Native>>,
    {
        let tree = Self::train_hierarchical_proportional::<T, Algo>(data, target_k, params)?;
        if params.refine_iters == 0 {
            return Ok(tree);
        }
        info!(
            "Hierarchical clustering: refining {} centroids for {} iterations",
            target_k, params.refine_iters
        );
        let centroids =
            FixedSizeListArray::try_new_from_values(tree.centroids.clone(), tree.dimension as i32)?;
        let refine_params = KMeansParams {
            init: KMeanInit::Incremental(Arc::new(centroids)),
            max_iters: params.refine_iters,
            redos: 1,
            ..params.clone()
        };
        Self::train_kmeans::<T, Algo>(data, target_k, &refine_params)
    }

    /// Hierarchical training that gives every sub-cluster a centroid quota
    /// proportional to its share of the vectors and grows the sub-trees in
    /// parallel.
    ///
    /// Every node holds `n` vectors and owes `quota` centroids. It runs one small
    /// k-means with `min(hierarchical_k, quota)` centroids over its vectors and
    /// hands each sub-cluster `quota * n_i / n` of the quota, so a leaf ends up
    /// with roughly `n / k` training vectors however skewed the data is. The
    /// recursion bottoms out where a node's quota fits one k-means run; there the
    /// sub-clusters become the leaves, each centroid the mean of its vectors.
    fn train_hierarchical_proportional<T: ArrowNumericType, Algo: KMeansAlgo<T::Native>>(
        data: &FixedSizeListArray,
        target_k: usize,
        params: &KMeansParams,
    ) -> arrow::error::Result<Self>
    where
        T::Native: Num,
        PrimitiveArray<T>: From<Vec<T::Native>>,
    {
        let n = data.len();
        let dimension = data.value_length() as usize;
        let data_values = data
            .values()
            .as_primitive_opt::<T>()
            .ok_or(ArrowError::InvalidArgumentError(format!(
                "KMeans: data must be {}, got: {}",
                T::DATA_TYPE,
                data.value_type()
            )))?
            .values();
        info!(
            "Hierarchical clustering (proportional): branching {}, target k={}",
            params.hierarchical_k.max(2),
            target_k
        );

        let indices: Vec<usize> = (0..n).collect();
        let mut leaves = Self::grow_proportional_subtree::<T, Algo>(
            data_values,
            dimension,
            indices,
            target_k,
            params,
            1,
        )?;
        Self::fill_missing_leaves::<T, Algo>(
            data_values,
            dimension,
            &mut leaves,
            target_k,
            params,
        )?;

        let centroids: Vec<T::Native> = leaves.into_iter().flat_map(|leaf| leaf.centroid).collect();
        Ok(Self {
            centroids: Arc::new(PrimitiveArray::<T>::from(centroids)),
            dimension,
            distance_type: params.distance_type,
            loss: 0.0, // Loss is not meaningful for hierarchical clustering
        })
    }

    /// Grow the sub-tree under one node of the proportional hierarchy.
    ///
    /// `indices` are the node's training vectors and `quota` the number of leaf
    /// centroids it owes. `salt` derives per-node seeds for subsampling and
    /// initialization, so sibling sub-trees use different randomness.
    fn grow_proportional_subtree<T: ArrowNumericType, Algo: KMeansAlgo<T::Native>>(
        data_values: &[T::Native],
        dimension: usize,
        mut indices: Vec<usize>,
        quota: usize,
        params: &KMeansParams,
        salt: u64,
    ) -> arrow::error::Result<Vec<Leaf<T::Native>>>
    where
        T::Native: Num,
        PrimitiveArray<T>: From<Vec<T::Native>>,
    {
        let n = indices.len();
        if quota <= 1 || n <= 1 {
            return Ok(vec![Self::leaf_from_indices::<T, Algo>(
                data_values,
                dimension,
                indices,
                params.distance_type,
            )?]);
        }

        let branching = params.hierarchical_k.max(2);
        let k = branching.min(quota).min(n);
        // Each node samples uniformly regardless of input order: upstream
        // reads can be sorted, and merging zero-quota children appends rows.
        // Partially shuffle the existing indices instead of copying all vectors
        // or allocating another full index array. All rows still get assigned.
        let node_params = params.derive(salt);
        let training_rows = n.min(k * TRAINING_ROWS_PER_CENTROID);
        let sample_phase = profile::phase(Phase::NodeSample);
        let shuffle_busy = profile::work(Work::Gather);
        let training_indices = if training_rows < n {
            indices
                .partial_shuffle(&mut node_params.rng(), training_rows)
                .0
        } else {
            indices.as_mut_slice()
        };
        drop(shuffle_busy);
        let training =
            Self::create_array_from_indices::<T>(training_indices, data_values, dimension)?;
        drop(sample_phase);
        let train_phase = profile::phase(Phase::NodeTrain);
        let train = || match &params.hierarchical_node_algorithm {
            KMeansAlgorithm::Lloyd => Self::train_kmeans::<T, Algo>(&training, k, &node_params),
            KMeansAlgorithm::EMeans(emeans_params) => {
                // Nodes shrink down the hierarchy, so a fixed batch larger
                // than a node's training rows uses all of them, as documented
                // on `BatchSize::Fixed`.
                let batch_size = match emeans_params.batch_size {
                    BatchSize::Fixed(rows) => BatchSize::Fixed(rows.min(training_indices.len())),
                    law => law,
                };
                let emeans_params = EMeansParams {
                    seed: node_params.seed,
                    batch_size,
                    ..emeans_params.clone()
                };
                train_emeans_with_l2(&training, k, &emeans_params, Algo::F32_L2)
                    .map_err(|e| ArrowError::ExternalError(Box::new(e)))
            }
        };
        // Once this node holds at most 1/threads of the vectors, its siblings
        // alone can keep every thread busy, so it trains on one thread. Nodes
        // nearer the root split their training across the pool.
        let total_rows = data_values.len() / dimension;
        let kmeans = if n.saturating_mul(rayon::current_num_threads()) <= total_rows {
            train_on_this_thread(train)?
        } else {
            train()?
        };
        drop(train_phase);
        drop(training);
        let membership_phase = profile::phase(Phase::Membership);
        let membership = Algo::membership_of_rows(
            kmeans.centroids.as_primitive::<T>().values(),
            data_values,
            dimension,
            &indices,
            params.distance_type,
        );
        drop(membership_phase);
        let children_busy = profile::work(Work::Other);
        let mut children: Vec<(usize, Vec<usize>)> =
            (0..k).map(|centroid| (centroid, Vec::new())).collect();
        for (local, cluster) in membership.iter().enumerate() {
            if let Some(cluster) = cluster {
                children[*cluster as usize].1.push(indices[local]);
            }
        }
        children.retain(|(_, child)| !child.is_empty());
        drop(children_busy);

        if children.len() <= 1 {
            // Every vector landed in the same sub-cluster (duplicates): the node
            // cannot be split. It becomes one leaf; the centroids it still owes
            // are filled from other leaves afterwards.
            return Ok(vec![Self::leaf_from_indices::<T, Algo>(
                data_values,
                dimension,
                indices,
                params.distance_type,
            )?]);
        }

        if quota <= k {
            // Bottom of the tree: the sub-clusters are the leaves.
            return children
                .into_iter()
                .map(|(_, child)| {
                    Self::leaf_from_indices::<T, Algo>(
                        data_values,
                        dimension,
                        child,
                        params.distance_type,
                    )
                })
                .collect();
        }

        let sizes: Vec<usize> = children.iter().map(|(_, child)| child.len()).collect();
        let quotas = allocate_quotas(&sizes, quota);
        let (children, quotas) = Self::merge_unfunded_children::<T, Algo>(
            data_values,
            dimension,
            children,
            quotas,
            kmeans.centroids.as_primitive::<T>().values(),
            params.distance_type,
        )?;
        if children.len() < 2 {
            // The merge handed every vector to one sub-cluster (say 999 duplicates
            // and one outlier with a quota of 300), which would be this very node
            // again: recursing could never make progress. Stop here as a leaf;
            // `fill_missing_leaves` tries the remaining splits with a bounded
            // loop and reports the shortfall.
            let indices = children.into_iter().flatten().collect();
            return Ok(vec![Self::leaf_from_indices::<T, Algo>(
                data_values,
                dimension,
                indices,
                params.distance_type,
            )?]);
        }
        debug_assert!(
            children.iter().all(|child| child.len() < n),
            "every sub-cluster must be smaller than its parent for the recursion to end"
        );

        let leaves = children
            .into_par_iter()
            .zip(quotas.into_par_iter())
            .enumerate()
            .map(|(child_id, (child, child_quota))| {
                Self::grow_proportional_subtree::<T, Algo>(
                    data_values,
                    dimension,
                    child,
                    child_quota,
                    params,
                    salt.wrapping_mul(branching as u64 + 1)
                        .wrapping_add(child_id as u64 + 1),
                )
            })
            .collect::<arrow::error::Result<Vec<_>>>()?;
        Ok(leaves.into_iter().flatten().collect())
    }

    /// Hand the vectors of sub-clusters whose quota rounded to zero to the
    /// nearest sibling that did earn centroids, and drop those sub-clusters.
    fn merge_unfunded_children<T: ArrowNumericType, Algo: KMeansAlgo<T::Native>>(
        data_values: &[T::Native],
        dimension: usize,
        children: Vec<(usize, Vec<usize>)>,
        quotas: Vec<usize>,
        centroids: &[T::Native],
        distance_type: DistanceType,
    ) -> arrow::error::Result<(Vec<Vec<usize>>, Vec<usize>)>
    where
        T::Native: Num,
        PrimitiveArray<T>: From<Vec<T::Native>>,
    {
        let (mut funded, unfunded): (Vec<_>, Vec<_>) = children
            .into_iter()
            .zip(quotas)
            .partition(|(_, quota)| *quota > 0);
        if !unfunded.is_empty() {
            let funded_centroids: Vec<T::Native> = funded
                .iter()
                .flat_map(|((centroid, _), _)| {
                    centroids[centroid * dimension..(centroid + 1) * dimension]
                        .iter()
                        .copied()
                })
                .collect();
            let orphans: Vec<usize> = unfunded
                .into_iter()
                .flat_map(|((_, child), _)| child)
                .collect();
            let orphan_data =
                Self::create_array_from_indices::<T>(&orphans, data_values, dimension)?;
            let (membership, _) = Algo::compute_membership_and_dist(
                &funded_centroids,
                orphan_data.values().as_primitive::<T>().values(),
                dimension,
                distance_type,
                0.0,
                None,
                None,
            );
            for (orphan, cluster) in orphans.into_iter().zip(membership) {
                if let Some(cluster) = cluster {
                    funded[cluster as usize].0.1.push(orphan);
                }
            }
        }
        Ok(funded
            .into_iter()
            .map(|((_, child), quota)| (child, quota))
            .unzip())
    }

    /// One leaf from the given vectors: its centroid is their mean (or mode).
    fn leaf_from_indices<T: ArrowNumericType, Algo: KMeansAlgo<T::Native>>(
        data_values: &[T::Native],
        dimension: usize,
        indices: Vec<usize>,
        distance_type: DistanceType,
    ) -> arrow::error::Result<Leaf<T::Native>>
    where
        T::Native: Num,
        PrimitiveArray<T>: From<Vec<T::Native>>,
    {
        let _phase = profile::phase(Phase::Leaves);
        let sub_data = Self::create_array_from_indices::<T>(&indices, data_values, dimension)?;
        let membership = vec![Some(0); indices.len()];
        let mut sizes = vec![indices.len()];
        let kmeans = Algo::to_kmeans(
            sub_data.values().as_primitive::<T>().values(),
            dimension,
            1,
            &membership,
            &mut sizes,
            distance_type,
            0.0,
        );
        Ok(Leaf {
            centroid: kmeans.centroids.as_primitive::<T>().values().to_vec(),
            indices,
        })
    }

    /// Split the largest leaves in two until `target_k` leaves exist, for the
    /// rare tree that came up short because nodes of duplicate vectors could not
    /// be split.
    fn fill_missing_leaves<T: ArrowNumericType, Algo: KMeansAlgo<T::Native>>(
        data_values: &[T::Native],
        dimension: usize,
        leaves: &mut Vec<Leaf<T::Native>>,
        target_k: usize,
        params: &KMeansParams,
    ) -> arrow::error::Result<()>
    where
        T::Native: Num,
        PrimitiveArray<T>: From<Vec<T::Native>>,
    {
        let n = data_values.len() / dimension;
        let mut unsplittable = vec![false; leaves.len()];
        let mut salt = u64::MAX / 2;
        while leaves.len() < target_k {
            let largest = (0..leaves.len())
                .filter(|&i| !unsplittable[i] && leaves[i].indices.len() >= 2)
                .max_by_key(|&i| leaves[i].indices.len());
            let Some(largest) = largest else {
                return Err(ArrowError::InvalidArgumentError(format!(
                    "Cannot create {target_k} IVF partitions: k-means could only form {} non-empty \
                     clusters from {n} training vectors. The dataset is likely too small or has too \
                     many (near-)duplicate vectors for this many partitions. Reduce num_partitions to \
                     <= {} or provide more diverse data.",
                    leaves.len(),
                    leaves.len()
                )));
            };
            salt += 1;
            let indices = std::mem::take(&mut leaves[largest].indices);
            let mut halves = Self::grow_proportional_subtree::<T, Algo>(
                data_values,
                dimension,
                indices.clone(),
                2,
                params,
                salt,
            )?;
            if halves.len() < 2 {
                leaves[largest].indices = indices;
                unsplittable[largest] = true;
                continue;
            }
            leaves[largest] = halves.pop().unwrap();
            leaves.push(halves.pop().unwrap());
            unsplittable.push(false);
        }
        Ok(())
    }

    /// Train a [`KMeans`] model with full parameters.
    ///
    /// `Cosine` is not supported here: callers must normalize the input
    /// vectors themselves and train with [`DistanceType::L2`].
    ///
    /// Dot training normalizes centroids, including initialization and
    /// hierarchical leaves, while preserving the norms of the input vectors.
    pub fn new_with_params(
        data: &FixedSizeListArray,
        k: usize,
        params: &KMeansParams,
    ) -> arrow::error::Result<Self> {
        Self::new_with_kernel::<false>(data, k, params)
    }

    fn new_with_kernel<const FOUR_ACCUMULATORS: bool>(
        data: &FixedSizeListArray,
        k: usize,
        params: &KMeansParams,
    ) -> arrow::error::Result<Self> {
        // Without a centroid, an iteration or a run, training has nothing to
        // return, so reject these before they panic or yield an empty model.
        if k == 0 {
            return Err(ArrowError::InvalidArgumentError(
                "KMeans: k must be greater than 0".to_string(),
            ));
        }
        if params.max_iters == 0 || params.redos == 0 {
            return Err(ArrowError::InvalidArgumentError(format!(
                "KMeans: max_iters and redos must be greater than 0, got max_iters={} and redos={}",
                params.max_iters, params.redos
            )));
        }
        let n = data.len();
        if n < k {
            return Err(ArrowError::InvalidArgumentError(format!(
                "KMeans: training does not have sufficient data points: n({}) is smaller than k({})",
                n, k
            )));
        }

        // use hierarchical clustering if k > 256 and hierarchical_k > 1
        // we set 256 as the threshold because:
        // 1. PQ would run kmeans with k=256, in that case we don't want to use hierarchical clustering for accuracy
        // 2. kmeans with k=256 is small enough that we don't need to use hierarchical clustering for efficiency
        // Supplied initial centroids train flat: the hierarchy seeds each node
        // from its own vectors and would discard them.
        if k > 256 && params.hierarchical_k > 1 && !matches!(params.init, KMeanInit::Incremental(_))
        {
            log::debug!("Using hierarchical clustering for k={}", k);
            if matches!(
                params.hierarchical_node_algorithm,
                KMeansAlgorithm::EMeans(_)
            ) && params.distance_type != DistanceType::L2
            {
                return Err(ArrowError::InvalidArgumentError(format!(
                    "KMeans: hierarchical e-means supports only the l2 distance, got {}",
                    params.distance_type
                )));
            }
            return match (data.value_type(), params.distance_type) {
                (DataType::Float16, DistanceType::L2 | DistanceType::Dot) => {
                    Self::train_hierarchical_kmeans::<Float16Type, KMeansAlgoFloat<Float16Type>>(
                        data, k, params,
                    )
                }
                (DataType::Float32, DistanceType::L2 | DistanceType::Dot) => {
                    Self::train_hierarchical_kmeans::<
                        Float32Type,
                        KMeansAlgoFloat<Float32Type, FOUR_ACCUMULATORS>,
                    >(data, k, params)
                }
                (DataType::Float64, DistanceType::L2 | DistanceType::Dot) => {
                    Self::train_hierarchical_kmeans::<Float64Type, KMeansAlgoFloat<Float64Type>>(
                        data, k, params,
                    )
                }
                (DataType::UInt8, DistanceType::Hamming) => {
                    Self::train_hierarchical_kmeans::<UInt8Type, KModeAlgo>(data, k, params)
                }
                _ => Err(ArrowError::InvalidArgumentError(format!(
                    "KMeans: can not train data type {} with distance type: {}",
                    data.value_type(),
                    params.distance_type
                ))),
            };
        }

        match (data.value_type(), params.distance_type) {
            (DataType::Float16, DistanceType::L2 | DistanceType::Dot) => {
                Self::train_kmeans::<Float16Type, KMeansAlgoFloat<Float16Type>>(data, k, params)
            }

            (DataType::Float32, DistanceType::L2 | DistanceType::Dot) => {
                Self::train_kmeans::<Float32Type, KMeansAlgoFloat<Float32Type, FOUR_ACCUMULATORS>>(
                    data, k, params,
                )
            }
            (DataType::Float64, DistanceType::L2 | DistanceType::Dot) => {
                Self::train_kmeans::<Float64Type, KMeansAlgoFloat<Float64Type>>(data, k, params)
            }
            (DataType::UInt8, DistanceType::Hamming) => {
                Self::train_kmeans::<UInt8Type, KModeAlgo>(data, k, params)
            }
            _ => Err(ArrowError::InvalidArgumentError(format!(
                "KMeans: can not train data type {} with distance type: {}",
                data.value_type(),
                params.distance_type
            ))),
        }
    }
}

pub fn kmeans_find_partitions_arrow_array(
    centroids: &FixedSizeListArray,
    query: &dyn Array,
    nprobes: usize,
    distance_type: DistanceType,
) -> arrow::error::Result<(UInt32Array, Float32Array)> {
    if centroids.value_length() as usize != query.len() {
        return Err(ArrowError::InvalidArgumentError(format!(
            "Centroids and vectors have different dimensions: {} != {}",
            centroids.value_length(),
            query.len()
        )));
    }

    match (centroids.value_type(), query.data_type()) {
        (DataType::Float16, DataType::Float16) => {
            let centroids = centroids.values().as_primitive::<Float16Type>().values();
            let query = query.as_primitive::<Float16Type>().values();
            if distance_type == DistanceType::Dot
                && amx_fp16_available()
                && let Some(dists) = dot_f16_partitions_amx(centroids, query)
            {
                return smallest_nprobes(dists, nprobes);
            }
            Ok(kmeans_find_partitions(
                centroids,
                query,
                nprobes,
                distance_type,
            )?)
        }
        (DataType::Float32, DataType::Float32) => Ok(kmeans_find_partitions(
            centroids.values().as_primitive::<Float32Type>().values(),
            query.as_primitive::<Float32Type>().values(),
            nprobes,
            distance_type,
        )?),
        (DataType::Float64, DataType::Float64) => Ok(kmeans_find_partitions(
            centroids.values().as_primitive::<Float64Type>().values(),
            query.as_primitive::<Float64Type>().values(),
            nprobes,
            distance_type,
        )?),
        (DataType::UInt8, DataType::UInt8) => Ok(kmeans_find_partitions_binary(
            centroids.values().as_primitive::<UInt8Type>().values(),
            query.as_primitive::<UInt8Type>().values(),
            nprobes,
            distance_type,
        )?),
        _ => Err(ArrowError::InvalidArgumentError(format!(
            "Centroids and vectors have different types: {} != {}",
            centroids.value_type(),
            query.data_type()
        ))),
    }
}

#[inline]
fn f32_to_total_order_u32(v: f32) -> u32 {
    let bits = v.to_bits();
    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

#[inline]
fn total_order_u32_to_f32(bits: u32) -> f32 {
    let raw = if bits & 0x8000_0000 != 0 {
        bits ^ 0x8000_0000
    } else {
        !bits
    };
    f32::from_bits(raw)
}

/// KMeans finds N nearest partitions.
///
/// Parameters:
/// The `nprobes` smallest distances and the partitions they belong to.
fn smallest_nprobes(
    dists: Vec<f32>,
    nprobes: usize,
) -> arrow::error::Result<(UInt32Array, Float32Array)> {
    let n = dists.len();
    let k = nprobes.min(n);
    if k == 0 {
        return Ok((
            UInt32Array::from(Vec::<u32>::new()),
            Float32Array::from(Vec::<f32>::new()),
        ));
    }
    let pack = |d: f32, idx: usize| -> u64 {
        ((f32_to_total_order_u32(d) as u64) << 32) | (idx as u32 as u64)
    };
    let sorted_keys: Vec<u64> = if k <= 64 && k.saturating_mul(8) < n {
        // Bounded max-heap scan: avoids allocating an O(n) pair buffer and
        // rejects ~98% of centroids with a single raw f32 comparison before
        // packing or touching the heap.
        let mut heap = std::collections::BinaryHeap::with_capacity(k);
        for (idx, &d) in dists[..k].iter().enumerate() {
            heap.push(pack(d, idx));
        }
        let mut worst = *heap.peek().expect("k > 0");
        let mut worst_f32 = total_order_u32_to_f32((worst >> 32) as u32);
        let mut worst_is_nan = worst_f32.is_nan();
        for (offset, &d) in dists[k..].iter().enumerate() {
            if d <= worst_f32 || worst_is_nan || d.is_nan() {
                let key = pack(d, k + offset);
                if key < worst {
                    if let Some(mut top) = heap.peek_mut() {
                        *top = key;
                    }
                    worst = *heap.peek().expect("k > 0");
                    worst_f32 = total_order_u32_to_f32((worst >> 32) as u32);
                    worst_is_nan = worst_f32.is_nan();
                }
            }
        }
        heap.into_sorted_vec()
    } else {
        let mut keys: Vec<u64> = dists
            .into_iter()
            .enumerate()
            .map(|(idx, d)| pack(d, idx))
            .collect();
        if k < n {
            keys.select_nth_unstable(k - 1);
            keys.truncate(k);
        }
        keys.sort_unstable();
        keys
    };

    let mut indices = Vec::with_capacity(k);
    let mut sorted_dists = Vec::with_capacity(k);
    for key in sorted_keys {
        indices.push(key as u32);
        sorted_dists.push(total_order_u32_to_f32((key >> 32) as u32));
    }
    Ok((UInt32Array::from(indices), Float32Array::from(sorted_dists)))
}

/// `Dot` distances from `query` to every centroid, through the AMX-FP16 kernel,
/// or `None` when this build/CPU/shape cannot use it.
///
/// Partition selection is one query against every centroid, so on paper it needs
/// well under 1% of this machine's arithmetic. It measured at 33% of a saturated
/// IVF_HNSW_SQ query because `dot_f16_avx512` carries no vector instruction at
/// all under GCC 13.4 -- disassembly shows 30 `vcvtsh2ss` / 15 `vmulss` /
/// 14 `vaddss` and zero `zmm` operands, since GCC has no packed `_Float16` ->
/// `float` widening pattern. The scalar loop, not the work, is the cost.
///
/// Sixteen centroids at a time rather than the `M x N` GEMM: the GEMM steps its
/// centroid loop by 32 and would spend 31 of every 32 output columns on padding
/// for a single query (16 MAC/cycle), while this shape wastes 15 of 16 and
/// reaches 32 MAC/cycle. Those rates count tile work only; each call also pays
/// one LDTILECFG plus one TILERELEASE, which at these shapes is the larger term.
/// Beating either needs several queries scored together, which the per-query
/// search API does not offer.
fn dot_f16_partitions_amx(centroids: &[f16], query: &[f16]) -> Option<Vec<f32>> {
    let dim = query.len();
    // Below one full 32-wide k-pass the kernel is all scalar cleanup, so a dim
    // that short would run at a loss. Support, not the `LANCE_DISABLE_AMX` kill
    // switch: the caller has already decided to use AMX, and this only declines
    // shapes the kernel cannot pay for.
    if dim < 32 || !amx_fp16_supported() {
        return None;
    }
    debug_assert_eq!(centroids.len() % dim, 0);

    let mut dists = vec![0f32; centroids.len() / dim];
    let row = |i: usize| &centroids[i * dim..(i + 1) * dim];
    for (g, out) in dists.chunks_mut(16).enumerate() {
        let base = g * 16;
        // `dot_f16_batch_16` requires 16 slices of the query's length even when
        // only `len` of them are scored, so the tail repeats a valid row; those
        // lanes are computed and discarded.
        let mut group: [&[f16]; 16] = [row(base); 16];
        for (i, slot) in group.iter_mut().enumerate().take(out.len()) {
            *slot = row(base + i);
        }
        // The kernel returns raw dot products; `Dot` distance is `1 - dot`, the
        // same convention `dot_distance_batch_into` applies.
        let dots = dot_f16_batch_16(query, &group, out.len());
        for (d, dot) in out.iter_mut().zip(dots.iter()) {
            *d = 1.0 - *dot;
        }
    }
    Some(dists)
}

/// The centroid count is `centroids.len() / query.len()`, so an empty query
/// must be rejected before that division.
fn check_query_not_empty(centroids_len: usize, query_len: usize) -> arrow::error::Result<()> {
    if query_len == 0 {
        return Err(ArrowError::InvalidArgumentError(format!(
            "kmeans partition search got an empty query (centroids length {centroids_len})"
        )));
    }
    Ok(())
}

/// - *centroids*: a `k * dimension` floating array.
/// - *query*: a `dimension` floating array.
/// - *nprobes*: the number of partitions to find.
/// - *distance_type*: the distance type to calculate distance.
///
/// This function allows to conduct kmeans search without constructing
/// `Arrow Array` or `Vec<Float>` types.
///
pub fn kmeans_find_partitions<T: Float + L2 + Dot>(
    centroids: &[T],
    query: &[T],
    nprobes: usize,
    distance_type: DistanceType,
) -> arrow::error::Result<(UInt32Array, Float32Array)> {
    check_query_not_empty(centroids.len(), query.len())?;
    let mut dists = vec![0.0; centroids.len() / query.len()];
    match distance_type {
        DistanceType::L2 => l2_distance_batch_into(query, centroids, query.len(), &mut dists),
        DistanceType::Dot => dot_distance_batch_into(query, centroids, query.len(), &mut dists),
        _ => {
            panic!(
                "KMeans::find_partitions: {} is not supported",
                distance_type
            );
        }
    }

    smallest_nprobes(dists, nprobes)
}

pub fn kmeans_find_partitions_binary(
    centroids: &[u8],
    query: &[u8],
    nprobes: usize,
    distance_type: DistanceType,
) -> arrow::error::Result<(UInt32Array, Float32Array)> {
    check_query_not_empty(centroids.len(), query.len())?;
    let dists: Vec<f32> = match distance_type {
        DistanceType::Hamming => {
            let mut dists = vec![0.0; centroids.len() / query.len()];
            hamming_distance_batch_into(query, centroids, query.len(), &mut dists);
            dists
        }
        _ => {
            panic!(
                "KMeans::find_partitions: {} is not supported",
                distance_type
            );
        }
    };

    // TODO: use heap to just keep nprobes smallest values.
    let dists_arr = Float32Array::from(dists);
    let indices = sort_to_indices(&dists_arr, None, Some(nprobes))?;
    let dists = arrow::compute::take(&dists_arr, &indices, None)?
        .as_primitive::<Float32Type>()
        .clone();
    Ok((indices, dists))
}

/// Compute partitions from Arrow FixedSizeListArray.
pub fn compute_partitions_arrow_array(
    centroids: &FixedSizeListArray,
    vectors: &FixedSizeListArray,
    distance_type: DistanceType,
) -> arrow::error::Result<KMeansMembershipAndDistances> {
    compute_partitions_arrow_array_with_l2(centroids, vectors, distance_type, F32L2Kernel::Standard)
}

/// Assign rows using the enclosing build's pairwise f32 L2 reduction.
pub fn compute_partitions_arrow_array_with_l2(
    centroids: &FixedSizeListArray,
    vectors: &FixedSizeListArray,
    distance_type: DistanceType,
    f32_l2: F32L2Kernel,
) -> arrow::error::Result<KMeansMembershipAndDistances> {
    if centroids.value_length() != vectors.value_length() {
        return Err(ArrowError::InvalidArgumentError(
            "Centroids and vectors have different dimensions".to_string(),
        ));
    }
    match (centroids.value_type(), vectors.value_type()) {
        (DataType::Float16, DataType::Float16) => Ok(compute_partitions_with_dists::<
            Float16Type,
            KMeansAlgoFloat<Float16Type>,
        >(
            centroids.values().as_primitive(),
            vectors.values().as_primitive(),
            centroids.value_length(),
            distance_type,
        )),
        (DataType::Float32, DataType::Float32) => {
            let assign = match f32_l2 {
                F32L2Kernel::Standard => {
                    compute_partitions_with_dists::<Float32Type, KMeansAlgoFloat<Float32Type>>
                }
                F32L2Kernel::FourAccumulators => {
                    compute_partitions_with_dists::<Float32Type, KMeansAlgoFloat<Float32Type, true>>
                }
            };
            Ok(assign(
                centroids.values().as_primitive(),
                vectors.values().as_primitive(),
                centroids.value_length(),
                distance_type,
            ))
        }
        (DataType::Float32, DataType::Int8) => Ok(compute_partitions_with_dists::<
            Float32Type,
            KMeansAlgoFloat<Float32Type>,
        >(
            centroids.values().as_primitive(),
            vectors.convert_to_floating_point()?.values().as_primitive(),
            centroids.value_length(),
            distance_type,
        )),
        (DataType::Float64, DataType::Float64) => Ok(compute_partitions_with_dists::<
            Float64Type,
            KMeansAlgoFloat<Float64Type>,
        >(
            centroids.values().as_primitive(),
            vectors.values().as_primitive(),
            centroids.value_length(),
            distance_type,
        )),
        (DataType::UInt8, DataType::UInt8) => {
            Ok(compute_partitions_with_dists::<UInt8Type, KModeAlgo>(
                centroids.values().as_primitive(),
                vectors.values().as_primitive(),
                centroids.value_length(),
                distance_type,
            ))
        }
        _ => Err(ArrowError::InvalidArgumentError(
            "Centroids and vectors have incompatible types".to_string(),
        )),
    }
}

/// Compute partition ID of each vector in the KMeans.
///
/// If returns `None`, means the vector is not valid, i.e., all `NaN`.
pub fn compute_partitions<T: ArrowNumericType, K: KMeansAlgo<T::Native>>(
    centroids: &PrimitiveArray<T>,
    vectors: &PrimitiveArray<T>,
    dimension: impl AsPrimitive<usize>,
    distance_type: DistanceType,
) -> (Vec<Option<u32>>, f64)
where
    T::Native: Num,
{
    let dimension = dimension.as_();
    let (membership, _, losses) = K::compute_membership_and_loss(
        centroids.values(),
        vectors.values(),
        dimension,
        distance_type,
        0.0,
        None,
        None,
    );
    (membership, losses.iter().sum::<f64>())
}

/// compute the partition id and the distance to the centroid for each vector,
/// NOTE the distance is squared distance for L2
pub fn compute_partitions_with_dists<T: ArrowNumericType, K: KMeansAlgo<T::Native>>(
    centroids: &PrimitiveArray<T>,
    vectors: &PrimitiveArray<T>,
    dimension: impl AsPrimitive<usize>,
    distance_type: DistanceType,
) -> (Vec<Option<u32>>, Vec<Option<f32>>)
where
    T::Native: Num,
{
    let dimension = dimension.as_();
    K::compute_membership_and_dist(
        centroids.values(),
        vectors.values(),
        dimension,
        distance_type,
        0.0,
        None,
        None,
    )
}

/// Train KMeans model and returns the centroids of each cluster.
///
/// Parameters
/// ----------
/// - *centroids*: initial centroids, use the random initialization if None
/// - *array*: a flatten floating number array of vectors
/// - *dimension*: dimension of the vector
/// - *k*: number of clusters
/// - *max_iterations*: maximum number of iterations
/// - *redos*: number of times to redo the k-means clustering
/// - *distance_type*: distance type to compute pair-wise vector distance
/// - *sample_rate*: sample rate to select the data for training
#[allow(clippy::too_many_arguments)]
pub fn train_kmeans<T: ArrowPrimitiveType>(
    array: &PrimitiveArray<T>,
    params: KMeansParams,
    dimension: usize,
    k: usize,
    sample_rate: usize,
) -> Result<KMeans>
where
    T::Native: Dot + L2 + Normalize,
    PrimitiveArray<T>: From<Vec<T::Native>>,
{
    train_kmeans_with_l2(
        array,
        params,
        dimension,
        k,
        sample_rate,
        F32L2Kernel::Standard,
    )
}

/// Train with a build-local reduction for pairwise f32 L2 comparisons.
pub fn train_kmeans_with_l2<T: ArrowPrimitiveType>(
    array: &PrimitiveArray<T>,
    mut params: KMeansParams,
    dimension: usize,
    k: usize,
    sample_rate: usize,
    f32_l2: F32L2Kernel,
) -> Result<KMeans>
where
    T::Native: Dot + L2 + Normalize,
    PrimitiveArray<T>: From<Vec<T::Native>>,
{
    let num_rows = array.len() / dimension;
    if num_rows < k {
        return Err(Error::unprocessable(format!(
            "KMeans cannot train {k} centroids with {num_rows} vectors; choose a smaller K (< {num_rows})"
        )));
    }

    // Only sample sample_rate * num_clusters. See Faiss
    let data = if num_rows > sample_rate * k {
        log::info!(
            "Sample {} out of {} to train kmeans of {} dim, {} clusters",
            sample_rate * k,
            array.len() / dimension,
            dimension,
            k,
        );
        let sample_size = sample_rate * k;
        array.slice(0, sample_size * dimension)
    } else {
        array.clone()
    };

    let data = FixedSizeListArray::try_new_from_values(data, dimension as i32)?;

    params.balance_factor /= data.len() as f32;
    let model = match f32_l2 {
        F32L2Kernel::Standard => KMeans::new_with_params(&data, k, &params),
        F32L2Kernel::FourAccumulators => KMeans::new_with_kernel::<true>(&data, k, &params),
    }?;
    Ok(model)
}

/// Returns the centroid nearest to `vector`.
///
/// `distances` is scratch space with one slot per centroid, so that callers
/// assigning many vectors can reuse it.
#[inline]
pub fn compute_partition<T: Float + L2 + Dot>(
    centroids: &[T],
    vector: &[T],
    distance_type: DistanceType,
    distances: &mut [f32],
) -> Option<u32> {
    match distance_type {
        DistanceType::L2 => l2_distance_batch_into(vector, centroids, vector.len(), distances),
        DistanceType::Dot => dot_distance_batch_into(vector, centroids, vector.len(), distances),
        _ => {
            panic!(
                "KMeans::compute_partition: distance type {} is not supported",
                distance_type
            );
        }
    }
    argmin_value_float(distances.iter().copied()).map(|(c, _)| c)
}

#[cfg(test)]
mod tests {
    use std::iter::repeat_n;

    use arrow_array::Float16Array;
    use arrow_array::types::Float16Type;
    use half::f16;
    use lance_arrow::*;
    use lance_testing::datagen::{generate_random_array, generate_random_array_with_seed};
    use rstest::rstest;

    use super::*;
    use lance_linalg::distance::dot_f16::amx_fp16_supported;
    use lance_linalg::distance::l2;
    use lance_linalg::kernels::argmin;

    /// The AMX partition path must pick the same partitions as the scalar one.
    /// Exact equality on the distances is not required -- the kernel accumulates
    /// in a different order -- but the chosen partition ids must match, since a
    /// different choice silently changes which vectors a query can ever see.
    #[test]
    fn test_amx_find_partitions_matches_scalar() {
        if !amx_fp16_supported() {
            return;
        }
        // (dim, k): a production shape, one with a partial 16-group tail, and one
        // whose dimension is not a multiple of the kernel's 32-wide k-pass.
        for (dim, k) in [(768usize, 10_000usize), (768, 37), (133, 100)] {
            let mut st = 0x9E37u64;
            let mut next = || {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                f16::from_f32(((st >> 33) as f32 / (1u64 << 31) as f32) - 0.5)
            };
            let centroids: Vec<f16> = (0..k * dim).map(|_| next()).collect();
            let query: Vec<f16> = (0..dim).map(|_| next()).collect();

            let amx = dot_f16_partitions_amx(&centroids, &query)
                .expect("the AMX path declined a shape it should accept");
            let mut scalar = vec![0.0; k];
            dot_distance_batch_into(&query[..], &centroids[..], dim, &mut scalar);
            assert_eq!(amx.len(), scalar.len(), "dim={dim} k={k}");

            for nprobes in [1usize, 8, 32] {
                let (amx_idx, _) = smallest_nprobes(amx.clone(), nprobes).unwrap();
                let (scalar_idx, _) = smallest_nprobes(scalar.clone(), nprobes).unwrap();
                assert_eq!(
                    amx_idx.values(),
                    scalar_idx.values(),
                    "dim={dim} k={k} nprobes={nprobes} picked different partitions"
                );
            }
        }
    }

    #[test]
    fn test_kmeans_rejects_cosine_and_hamming_for_floats() {
        // Cosine/Hamming used to be accepted by the float dispatch arms and
        // then hit a panic in the first membership pass; they must be
        // rejected up front (callers normalize cosine input and train L2).
        let dimension = 8;
        let values: Vec<f32> = (0..16).map(|i| i as f32 * 0.5).collect();
        let data =
            FixedSizeListArray::try_new_from_values(Float32Array::from(values), dimension).unwrap();
        for distance_type in [DistanceType::Cosine, DistanceType::Hamming] {
            let params = KMeansParams {
                distance_type,
                max_iters: 1,
                ..KMeansParams::default()
            };
            let err = KMeans::new_with_params(&data, 2, &params).unwrap_err();
            assert!(
                err.to_string().contains("can not train"),
                "expected rejection for {distance_type}, got: {err}"
            );
        }

        // The hierarchical dispatch (k > 256 with default hierarchical_k)
        // is a separate match that used to keep the wildcard arms.
        let dimension = 8;
        let values: Vec<f32> = (0..257 * dimension).map(|i| i as f32 * 0.5).collect();
        let data =
            FixedSizeListArray::try_new_from_values(Float32Array::from(values), dimension).unwrap();
        let params = KMeansParams {
            distance_type: DistanceType::Cosine,
            max_iters: 1,
            ..KMeansParams::default()
        };
        let err = KMeans::new_with_params(&data, 257, &params).unwrap_err();
        assert!(err.to_string().contains("can not train"), "got: {err}");
    }

    /// Assignment dispatches on the same triple as training, so it has to
    /// reject the same combinations: a caller that builds a cosine model with
    /// `with_centroids` used to reach the panic through this path instead.
    ///
    /// The rejection has to happen before the optional centroid index is built.
    /// This test only covers that ordering when the index is actually built,
    /// which the default `Auto` mode does not do at this size: run it with
    /// `LANCE_USE_HNSW_SPEEDUP_INDEXING=enabled` to exercise that path, where
    /// validating after the build panics in the HNSW kernels instead.
    #[test]
    fn test_compute_membership_rejects_cosine_and_hamming_for_floats() {
        let dimension = 8;
        let values: Vec<f32> = (0..16).map(|i| i as f32 * 0.5).collect();
        let data =
            FixedSizeListArray::try_new_from_values(Float32Array::from(values.clone()), dimension)
                .unwrap();
        let centroids = Arc::new(Float32Array::from(values));

        for distance_type in [DistanceType::Cosine, DistanceType::Hamming] {
            let kmeans = KMeans::with_centroids(
                centroids.clone(),
                dimension as usize,
                distance_type,
                f64::MAX,
            );
            let err = kmeans.compute_membership_and_distances(&data).unwrap_err();
            assert!(
                err.to_string().contains("can not compute membership"),
                "expected rejection for {distance_type}, got: {err}"
            );
        }

        let kmeans =
            KMeans::with_centroids(centroids, dimension as usize, DistanceType::L2, f64::MAX);
        kmeans
            .compute_membership_and_distances(&data)
            .expect("l2 must still be assigned");
    }

    #[test]
    fn test_dot_normalizes_initial_centroids_before_assignment() {
        let data = FixedSizeListArray::try_new_from_values(
            Float32Array::from(vec![10.0, 0.0, 1.0, 1.0]),
            2,
        )
        .unwrap();
        let params = KMeansParams {
            init: KMeanInit::Incremental(Arc::new(data.clone())),
            distance_type: DistanceType::Dot,
            max_iters: 1,
            ..Default::default()
        };
        let model = KMeans::new_with_params(&data, 2, &params).unwrap();
        let centroids = model.centroids.as_primitive::<Float32Type>().values();
        assert_eq!(&centroids[..2], &[1.0, 0.0]);
        for value in &centroids[2..] {
            assert!((value - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        }
        assert_eq!(
            model.compute_membership_and_loss(&data).unwrap().0,
            vec![Some(0), Some(1)]
        );
    }

    #[rstest::rstest]
    #[case(DataType::Float16, 2e-3, 1.0)]
    #[case(DataType::Float32, 1e-6, 1.0)]
    #[case(DataType::Float64, 1e-12, 1.0)]
    #[case(DataType::Float64, 1e-12, 1e-50)]
    fn test_dot_normalizes_means_without_normalizing_data(
        #[case] data_type: DataType,
        #[case] tolerance: f64,
        #[case] scale: f64,
    ) {
        let values = arrow::compute::cast(
            &arrow_array::Float64Array::from(vec![6.0 * scale, 0.0, 0.0, 2.0 * scale]),
            &data_type,
        )
        .unwrap();
        let data = FixedSizeListArray::try_new_from_values(values, 2).unwrap();
        let model = KMeans::new_with_params(
            &data,
            1,
            &KMeansParams {
                distance_type: DistanceType::Dot,
                max_iters: 1,
                seed: Some(42),
                ..Default::default()
            },
        )
        .unwrap();
        let centroids = arrow::compute::cast(model.centroids.as_ref(), &DataType::Float64).unwrap();
        let values = centroids.as_primitive::<Float64Type>().values();
        // Preserve the input norms: normalizing the rows would instead yield
        // equal centroid coordinates.
        assert!((values[0] - 3.0 / 10.0f64.sqrt()).abs() < tolerance);
        assert!((values[1] - 1.0 / 10.0f64.sqrt()).abs() < tolerance);
    }

    #[rstest::rstest]
    #[case(vec![0.0, 0.0, 0.0, 0.0])]
    #[case(vec![3.0, 4.0, -3.0, -4.0])]
    fn test_dot_zero_cluster_sum_stays_finite(#[case] values: Vec<f32>) {
        let data = FixedSizeListArray::try_new_from_values(Float32Array::from(values), 2).unwrap();
        let model = KMeans::new_with_params(
            &data,
            1,
            &KMeansParams {
                distance_type: DistanceType::Dot,
                max_iters: 2,
                seed: Some(42),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            model
                .centroids
                .as_primitive::<Float32Type>()
                .values()
                .as_ref(),
            &[0.0, 0.0]
        );
    }

    #[test]
    fn test_dot_normalizes_split_centroids() {
        let model = KMeansAlgoFloat::<Float32Type>::to_kmeans(
            &[3.0, 4.0, 3.0, 4.0],
            2,
            2,
            &[Some(0), Some(0)],
            &mut [2, 0],
            DistanceType::Dot,
            0.0,
        );
        let centroids = model.centroids.as_primitive::<Float32Type>().values();
        for centroid in centroids.as_chunks::<2>().0 {
            assert!((centroid.iter().map(|v| v * v).sum::<f32>() - 1.0).abs() < 1e-6);
        }
        assert_ne!(&centroids[..2], &centroids[2..]);
    }

    #[test]
    fn test_dot_hierarchical_centroids_are_normalized() {
        let mut rng = SmallRng::seed_from_u64(42);
        let values = (0..512 * 8)
            .map(|_| rng.random_range(-3.0f32..3.0))
            .collect::<Vec<_>>();
        let data = FixedSizeListArray::try_new_from_values(Float32Array::from(values), 8).unwrap();
        let model = KMeans::new_with_params(
            &data,
            257,
            &KMeansParams {
                distance_type: DistanceType::Dot,
                max_iters: 2,
                seed: Some(42),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(model.centroids.len(), 257 * 8);
        for centroid in model
            .centroids
            .as_primitive::<Float32Type>()
            .values()
            .as_chunks::<8>()
            .0
        {
            assert!((centroid.iter().map(|v| v * v).sum::<f32>() - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn test_train_with_small_dataset() {
        let data = Float32Array::from(vec![1.0, 2.0, 3.0, 4.0]);
        let data = FixedSizeListArray::try_new_from_values(data, 2).unwrap();
        match KMeans::new(&data, 128, 5) {
            Ok(_) => panic!("Should fail to train KMeans"),
            Err(e) => {
                assert!(e.to_string().contains("smaller than"));
            }
        }
    }

    #[rstest]
    #[case::zero_k(0, 10, 1, "k must be greater than 0")]
    #[case::zero_max_iters(2, 0, 1, "max_iters=0")]
    #[case::zero_redos(2, 10, 0, "redos=0")]
    fn test_kmeans_rejects_zero_k_iters_or_redos(
        #[case] k: usize,
        #[case] max_iters: u32,
        #[case] redos: usize,
        #[case] message: &str,
    ) {
        let data = FixedSizeListArray::try_new_from_values(
            Float32Array::from((0..16).map(|v| v as f32).collect::<Vec<_>>()),
            2,
        )
        .unwrap();
        let params = KMeansParams::new(None, max_iters, redos, DistanceType::L2);
        let error = KMeans::new_with_params(&data, k, &params).unwrap_err();
        assert!(matches!(error, ArrowError::InvalidArgumentError(_)));
        assert!(error.to_string().contains(message), "{error}");
    }

    #[test]
    fn test_compute_partitions() {
        const DIM: usize = 256;
        let centroids = generate_random_array(DIM * 18);
        let data = generate_random_array(DIM * 20);

        let expected = data
            .values()
            .chunks(DIM)
            .map(|row| {
                argmin(
                    centroids
                        .values()
                        .chunks(DIM)
                        .map(|centroid| l2(row, centroid)),
                )
            })
            .collect::<Vec<_>>();
        let (actual, _) = compute_partitions::<Float32Type, KMeansAlgoFloat<Float32Type>>(
            &centroids,
            &data,
            DIM,
            DistanceType::L2,
        );
        assert_eq!(expected, actual);
    }

    #[rstest]
    #[case::l2(DistanceType::L2)]
    #[case::dot(DistanceType::Dot)]
    fn test_find_partitions_rejects_empty_query(#[case] distance_type: DistanceType) {
        let centroids = [1.0f32; 8];
        let err = kmeans_find_partitions::<f32>(&centroids, &[], 1, distance_type).unwrap_err();
        assert!(err.to_string().contains("empty query"), "{err}");
    }

    #[test]
    fn test_find_partitions_binary_rejects_empty_query() {
        let centroids = [0xFFu8; 8];
        let err =
            kmeans_find_partitions_binary(&centroids, &[], 1, DistanceType::Hamming).unwrap_err();
        assert!(err.to_string().contains("empty query"), "{err}");
    }

    /// Unbiased flat L2 and Dot assignment against a large centroid table, as
    /// the IVF shuffle runs it, picks the centroid the pairwise distance picks
    /// up to rounding on exact ties, reports the same distance, and leaves NaN
    /// rows unassigned.
    #[rstest]
    #[case::ivf_partitions(2_000, 366, 128)]
    #[case::high_dimension(300, 40, 1024)]
    #[case::large_low_dimension_table(1_000, 4_096, 16)]
    #[case::odd_dimension(777, 129, 33)]
    fn test_flat_gemm_assignment_matches_pairwise(
        #[case] num_rows: usize,
        #[case] k: usize,
        #[case] dimension: usize,
        #[values(DistanceType::L2, DistanceType::Dot)] distance_type: DistanceType,
    ) {
        let mut rng = SmallRng::seed_from_u64(5);
        let mut data: Vec<f32> = (0..num_rows * dimension)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        data[dimension..2 * dimension].fill(f32::NAN);
        let centroids: Vec<f32> = (0..k * dimension)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();

        let (membership, distances) = KMeansAlgoFloat::<Float32Type>::compute_membership_and_dist(
            &centroids,
            &data,
            dimension,
            distance_type,
            0.0,
            None,
            None,
        );

        let distance = distance_type.try_func::<f32>().unwrap();
        assert_eq!(membership.len(), num_rows);
        assert_eq!((membership[1], distances[1]), (None, None));
        for (row, vector) in data
            .chunks_exact(dimension)
            .enumerate()
            .filter(|(row, _)| *row != 1)
        {
            let pairwise: Vec<f32> = centroids
                .chunks_exact(dimension)
                .map(|centroid| distance(vector, centroid))
                .collect();
            let expected = argmin(pairwise.iter().copied()).unwrap();
            let best = pairwise[expected as usize];
            let chosen = membership[row].unwrap();
            let tolerance = 1e-4 * best.abs().max(1.0);
            assert!(
                (pairwise[chosen as usize] - best).abs() <= tolerance,
                "row {row}: centroid {chosen} at {} is not tied with {expected} at {best}",
                pairwise[chosen as usize]
            );
            let distance = distances[row].unwrap();
            assert!(
                (distance - best).abs() <= tolerance,
                "row {row}: distance {distance} vs {best}"
            );
        }
    }

    /// Rows and centroids clustered tightly far from the origin, as a partition
    /// split trains on, are assigned as pairwise L2 assigns them: at an offset
    /// of 50 the GEMM expansion would otherwise round away gaps this small.
    #[test]
    fn test_flat_l2_gemm_assignment_far_from_origin() {
        let (num_rows, k, dimension) = (1_000, 5, 32);
        let mut rng = SmallRng::seed_from_u64(9);
        let mut clustered = |len: usize| -> Vec<f32> {
            (0..len)
                .map(|i| {
                    (if i % dimension == 0 { 50.0 } else { 0.0 }) + rng.random_range(-0.01..0.01)
                })
                .collect()
        };
        let data = clustered(num_rows * dimension);
        let centroids = clustered(k * dimension);

        let (membership, distances) = KMeansAlgoFloat::<Float32Type>::compute_membership_and_dist(
            &centroids,
            &data,
            dimension,
            DistanceType::L2,
            0.0,
            None,
            None,
        );

        for (row, vector) in data.chunks_exact(dimension).enumerate() {
            let pairwise: Vec<f32> = centroids
                .chunks_exact(dimension)
                .map(|centroid| l2::l2(vector, centroid))
                .collect();
            let best = pairwise[argmin(pairwise.iter().copied()).unwrap() as usize];
            let chosen = membership[row].unwrap() as usize;
            let tolerance = 1e-3 * best;
            assert!(
                pairwise[chosen] - best <= tolerance,
                "row {row}: centroid {chosen} at {} is not the nearest at {best}",
                pairwise[chosen]
            );
            assert!((distances[row].unwrap() - best).abs() <= tolerance);
        }
    }

    /// Pairs of centroids close to each other but far from their common
    /// mean, which centering alone leaves under the expansion's rounding,
    /// each keep their own vectors.
    #[test]
    fn test_flat_l2_gemm_assignment_close_pairs_spread_around_mean() {
        let dimension = 32;
        let centroids: Vec<f32> = [1000.0, 1000.01, -1000.0, -1000.01]
            .into_iter()
            .flat_map(|x| (0..dimension).map(move |j| if j == 0 { x } else { 0.0 }))
            .collect();
        let (membership, distances) = KMeansAlgoFloat::<Float32Type>::compute_membership_and_dist(
            &centroids,
            &centroids,
            dimension,
            DistanceType::L2,
            0.0,
            None,
            None,
        );
        assert_eq!(membership, vec![Some(0), Some(1), Some(2), Some(3)]);
        assert_eq!(distances, vec![Some(0.0); 4]);
    }

    /// Hierarchical e-means separates groups of identical vectors that are far
    /// from the origin and closer to each other than the GEMM expansion can
    /// resolve there.
    #[test]
    fn test_hierarchical_emeans_separates_close_groups_far_from_origin() {
        const DIM: usize = 8;
        const NUM_GROUPS: usize = 257;
        let values: Vec<f32> = (0..4)
            .flat_map(|_| 0..NUM_GROUPS)
            .flat_map(|group| [1000.0 + group as f32 * 0.001; DIM])
            .collect();
        let data = FixedSizeListArray::try_new_from_values(Float32Array::from(values), DIM as i32)
            .unwrap();
        let params = KMeansParams {
            seed: Some(42),
            hierarchical_k: 2,
            ..Default::default()
        }
        .with_hierarchical_node_algorithm(KMeansAlgorithm::EMeans(EMeansParams::default()));

        let kmeans = KMeans::new_with_params(&data, NUM_GROUPS, &params).unwrap();
        let mut first_components: Vec<f32> = kmeans
            .centroids
            .as_primitive::<Float32Type>()
            .values()
            .as_chunks::<DIM>()
            .0
            .iter()
            .map(|centroid| centroid[0])
            .collect();
        first_components.sort_by(f32::total_cmp);
        first_components.dedup();
        assert_eq!(first_components.len(), NUM_GROUPS);
    }

    /// Balanced Dot assignment, as Lloyd training runs it with a balance
    /// factor, picks the centroid that minimizes
    /// `1 - x.c + balance_factor * size` as the per-vector path does, and
    /// reports the unbiased distance.
    #[test]
    fn test_balanced_dot_gemm_assignment_matches_pairwise() {
        let (num_rows, k, dimension) = (1_500, 100, 48);
        let mut rng = SmallRng::seed_from_u64(13);
        let data: Vec<f32> = (0..num_rows * dimension)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        let centroids: Vec<f32> = (0..k * dimension)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        let cluster_sizes: Vec<usize> = (0..k).map(|_| rng.random_range(0..40)).collect();
        let balance_factor = 0.02;

        let (membership, distances) = KMeansAlgoFloat::<Float32Type>::compute_membership_and_dist(
            &centroids,
            &data,
            dimension,
            DistanceType::Dot,
            balance_factor,
            Some(&cluster_sizes),
            None,
        );

        let mut pairwise = vec![0.0; k];
        for (row, vector) in data.chunks_exact(dimension).enumerate() {
            dot_distance_batch_into(vector, &centroids, dimension, &mut pairwise);
            let (expected, expected_distance) = argmin_value_float_with_bias(
                pairwise.iter().copied(),
                Some(
                    cluster_sizes
                        .iter()
                        .map(|size| balance_factor * *size as f32),
                ),
            )
            .unwrap();
            assert_eq!(membership[row], Some(expected), "row {row}");
            assert!((distances[row].unwrap() - expected_distance).abs() <= 1e-5);
        }
    }

    /// With no centroids, flat L2 assignment of vectors too wide for
    /// `L2Prepared`, as a partition split can request, leaves every row
    /// unassigned instead of panicking in the GEMM path.
    #[test]
    fn test_flat_l2_assignment_without_centroids() {
        let dimension = 32;
        let data = vec![1.0f32; 3 * dimension];
        let (membership, distances) = KMeansAlgoFloat::<Float32Type>::compute_membership_and_dist(
            &[],
            &data,
            dimension,
            DistanceType::L2,
            0.0,
            None,
            None,
        );
        assert_eq!(membership, vec![None; 3]);
        assert_eq!(distances, vec![None; 3]);
    }

    /// The GEMM membership of hierarchical nodes picks the child that the
    /// gathered per-vector path and direct L2 pick for every row, and leaves
    /// NaN rows unassigned.
    #[rstest]
    #[case::small_node(100, 16, 64, 0.0, 1.0)]
    #[case::many_tasks(20_000, 16, 128, 0.0, 1.0)]
    #[case::high_dimension(600, 16, 1024, 0.0, 1.0)]
    #[case::many_centroids(3_000, 300, 32, 0.0, 1.0)]
    // A deep node: rows within 0.001 of each other at 1000 from the origin,
    // where an uncentered expansion rounds by more than their gaps.
    #[case::far_from_origin(3_000, 16, 128, 1000.0, 0.001)]
    #[case::odd_dimension(1_001, 17, 47, 0.0, 1.0)]
    fn test_gemm_membership_matches_gathered_path(
        #[case] num_rows: usize,
        #[case] k: usize,
        #[case] dimension: usize,
        #[case] offset: f32,
        #[case] spread: f32,
        #[values(DistanceType::L2, DistanceType::Dot)] distance_type: DistanceType,
    ) {
        let mut rng = SmallRng::seed_from_u64(11);
        let mut data: Vec<f32> = (0..2 * num_rows * dimension)
            .map(|_| offset + rng.random_range(-spread..spread))
            .collect();
        data[dimension..2 * dimension].fill(f32::NAN);
        let centroids: Vec<f32> = data[..k * dimension]
            .iter()
            .map(|value| value + 0.1 * spread)
            .collect();
        // A shuffled subset of the rows, as a node of the hierarchy holds.
        let mut indices: Vec<usize> = (0..2 * num_rows).collect();
        indices.shuffle(&mut rng);
        indices.truncate(num_rows - 1);
        indices.push(1);

        let gemm = KMeansAlgoFloat::<Float32Type>::membership_of_rows(
            &centroids,
            &data,
            dimension,
            &indices,
            distance_type,
        );
        let gathered = gathered_membership_of_rows::<f32, KMeansAlgoFloat<Float32Type>>(
            &centroids,
            &data,
            dimension,
            &indices,
            distance_type,
        );

        assert_eq!(gemm.len(), indices.len());
        assert_eq!(gemm[num_rows - 1], None);
        assert_eq!(gemm, gathered);
        // The gathered path shares the GEMM for wide vectors, so check against
        // the direct kernel as well.
        let mut distances = vec![0.0; k];
        let direct: Vec<Option<u32>> = indices
            .iter()
            .map(|&row| {
                let vector = &data[row * dimension..(row + 1) * dimension];
                match distance_type {
                    DistanceType::Dot => {
                        compute_partition(&centroids, vector, distance_type, &mut distances)
                    }
                    _ => argmin(
                        centroids
                            .chunks_exact(dimension)
                            .map(|centroid| l2::l2(vector, centroid)),
                    ),
                }
            })
            .collect();
        assert_eq!(gemm, direct);
    }

    /// Training a node on this thread only regroups chunks into jobs, so it
    /// yields the very centroids that training across the pool does.
    #[rstest]
    #[case::lloyd(KMeansAlgorithm::Lloyd)]
    #[case::emeans(KMeansAlgorithm::EMeans(EMeansParams::default()))]
    fn test_training_on_this_thread_matches_pool(#[case] algorithm: KMeansAlgorithm) {
        let data = generate_random_array_with_seed::<Float32Type>(64 * 4096, [3; 32]);
        let data = FixedSizeListArray::try_new_from_values(data, 64).unwrap();
        let train = || match &algorithm {
            KMeansAlgorithm::Lloyd => {
                let params = KMeansParams {
                    seed: Some(5),
                    ..Default::default()
                };
                KMeans::new_with_params(&data, 16, &params).unwrap()
            }
            KMeansAlgorithm::EMeans(params) => {
                let params = EMeansParams {
                    seed: Some(5),
                    ..params.clone()
                };
                emeans::train_emeans(&data, 16, &params).unwrap()
            }
        };

        let pooled = train();
        let alone = train_on_this_thread(|| {
            assert_eq!(job_min_len(4), usize::MAX);
            train()
        });
        assert_eq!(job_min_len(4), 4, "the scope must not outlive the call");
        assert_eq!(
            pooled.centroids.as_primitive::<Float32Type>().values(),
            alone.centroids.as_primitive::<Float32Type>().values()
        );
    }

    /// The SoA path and the per-centroid fallback must pick the centroids the
    /// per-centroid f64 path picks, up to rounding on exact ties.
    #[rstest]
    #[case::pq_table(8, 256, 0.0, true)]
    #[case::pq_table_with_bias(8, 256, 0.5, true)]
    #[case::wide_table_falls_back(32, 256, 0.0, false)]
    #[case::large_table_falls_back(16, 4096, 0.0, false)]
    fn test_l2_assignment_matches_per_centroid_path(
        #[case] dim: usize,
        #[case] k: usize,
        #[case] balance_factor: f32,
        #[case] expect_soa: bool,
    ) {
        assert_eq!(
            expect_soa,
            dim <= L2_PREPARED_MAX_DIMENSION && k * dim * size_of::<f32>() <= L2_PREPARED_MAX_BYTES,
            "the case must exercise the path its name claims"
        );
        let centroids = generate_random_array_with_seed::<Float32Type>(dim * k, [7; 32]);
        let data = generate_random_array_with_seed::<Float32Type>(dim * 1000, [8; 32]);
        let cluster_sizes = (balance_factor != 0.0)
            .then(|| (0..k).map(|cluster| cluster * 3).collect::<Vec<usize>>());
        let (prepared, prepared_dists) =
            KMeansAlgoFloat::<Float32Type>::compute_membership_and_dist(
                centroids.values(),
                data.values(),
                dim,
                DistanceType::L2,
                balance_factor,
                cluster_sizes.as_deref(),
                None,
            );
        let widen = |array: &Float32Array| arrow::compute::cast(array, &DataType::Float64).unwrap();
        let (reference, reference_dists) =
            KMeansAlgoFloat::<Float64Type>::compute_membership_and_dist(
                widen(&centroids).as_primitive::<Float64Type>().values(),
                widen(&data).as_primitive::<Float64Type>().values(),
                dim,
                DistanceType::L2,
                balance_factor,
                cluster_sizes.as_deref(),
                None,
            );
        assert_eq!(prepared, reference);
        for (dist, expected) in prepared_dists.iter().zip(&reference_dists) {
            let (dist, expected) = (dist.unwrap(), expected.unwrap());
            assert!(
                (dist - expected).abs() <= 1e-4 * expected.max(1.0),
                "{dist} vs {expected}"
            );
        }
    }

    /// Sums every row into its centroid one row at a time, in input order.
    fn sum_members_sequential(
        data: &[f32],
        dimension: usize,
        k: usize,
        membership: &[Option<u32>],
    ) -> Vec<f32> {
        let mut sums = vec![0f32; k * dimension];
        for (vector, cluster_id) in data.chunks(dimension).zip(membership) {
            if let Some(cluster_id) = cluster_id.filter(|&id| (id as usize) < k) {
                let centroid = &mut sums[cluster_id as usize * dimension..][..dimension];
                centroid.iter_mut().zip(vector).for_each(|(c, v)| *c += *v);
            }
        }
        sums
    }

    /// Both update strategies must agree with the sequential sums, including
    /// when the single pass merges several partial tables and when a membership
    /// points outside the table.
    #[test]
    fn test_member_sums_match_sequential_reference() {
        let (k, dim, rows) = (3, 2, 50);
        let data = generate_random_array_with_seed::<Float32Type>(rows * dim, [9; 32]);
        let mut membership: Vec<Option<u32>> = (0..rows)
            .map(|row| (row % 4 != 3).then_some((row % k) as u32))
            .collect();
        membership[5] = Some(k as u32);
        let expected = sum_members_sequential(data.values(), dim, k, &membership);
        // 50 rows in chunks of 4: 13 partial tables to merge.
        let single_pass = sum_members_single_pass(data.values(), dim, k, &membership, 4);
        let split = sum_members_centroid_split(data.values(), dim, k, &membership, 2);
        for (actual, name) in [(&single_pass, "single pass"), (&split, "centroid split")] {
            for (value, reference) in actual.iter().zip(&expected) {
                assert!(
                    (value - f64::from(*reference)).abs() <= 1e-4,
                    "{name}: {value} vs {reference}"
                );
            }
        }
    }

    #[test]
    fn test_indexed_member_sums_preserve_input_order() {
        let (k, dim, rows, workers) = (71, 2, 2049, 12);
        let membership: Vec<_> = (0..rows)
            .map(|row| match row % 17 {
                0 => None,
                1 => Some(k as u32),
                _ => Some((row % k) as u32),
            })
            .collect();
        // These terms make summation order observable even with f64 sums.
        let data: Vec<f64> = (0..rows)
            .flat_map(|row| {
                let value = match (row / k) % 3 {
                    0 => 1e20,
                    1 => 1.0,
                    _ => -1e20,
                };
                [value, value + (row % k) as f64]
            })
            .collect();
        let mut expected = vec![0.0_f64; k * dim];
        for (row, member) in membership.iter().enumerate() {
            if let Some(cluster_id) = member.filter(|&id| (id as usize) < k) {
                let start = cluster_id as usize * dim;
                expected[start] += data[row * dim];
                expected[start + 1] += data[row * dim + 1];
            }
        }

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        pool.install(|| {
            assert!(
                MembershipOwnerIndex::for_workload::<f64>(
                    &membership,
                    dim,
                    k,
                    k / workers,
                    workers
                )
                .is_some(),
                "fixture must select indexing"
            );
            let actual = sum_members_centroid_split(&data, dim, k, &membership, workers);
            assert_eq!(actual, expected);
        });
    }

    #[rstest]
    #[case::large_values(128, 1000.0)]
    #[case::large_count(65536, 1.0)]
    #[case::small_values(65536, f16::MIN_POSITIVE.to_f32())]
    fn test_float16_centroid_mean(#[case] rows: usize, #[case] value: f32) {
        let value = f16::from_f32(value);
        let data = vec![value; rows * 2];
        let membership = vec![Some(0); rows];
        let expected_sum = value.to_f64() * rows as f64;
        // Exercise both summation strategies without a large centroid table.
        for sums in [
            sum_members_single_pass(&data, 2, 1, &membership, rows.div_ceil(4)),
            sum_members_centroid_split(&data, 2, 1, &membership, 1),
        ] {
            for sum in sums {
                assert_eq!(num_traits::ToPrimitive::to_f64(&sum).unwrap(), expected_sum);
            }
        }
        let model = KMeansAlgoFloat::<Float16Type>::to_kmeans(
            &data,
            2,
            1,
            &membership,
            &mut [rows],
            DistanceType::L2,
            0.0,
        );
        assert_eq!(
            model
                .centroids
                .as_primitive::<Float16Type>()
                .values()
                .as_ref(),
            &[value; 2]
        );
    }

    /// Both update strategies must return the member means: a table under
    /// `SINGLE_PASS_SUMS_MAX_BYTES` takes the single pass, a larger one the
    /// centroid split.
    #[rstest]
    #[case::single_pass(3, 2)]
    #[case::centroid_split(256, 1025)]
    fn test_to_kmeans_centroids_are_member_means(#[case] k: usize, #[case] dim: usize) {
        assert_eq!(
            k == 3,
            k * dim * size_of::<f64>() <= SINGLE_PASS_SUMS_MAX_BYTES,
            "the case must exercise the update its name claims"
        );
        let rows = 2 * k;
        let data: Vec<f32> = (0..rows).flat_map(|row| vec![row as f32; dim]).collect();
        let membership: Vec<Option<u32>> = (0..rows).map(|row| Some((row % k) as u32)).collect();
        let mut cluster_sizes = vec![2; k];
        let model = KMeansAlgoFloat::<Float32Type>::to_kmeans(
            &data,
            dim,
            k,
            &membership,
            &mut cluster_sizes,
            DistanceType::L2,
            0.0,
        );
        let centroids = model.centroids.as_primitive::<Float32Type>().values();
        for (cluster, centroid) in centroids.chunks(dim).enumerate() {
            // Rows `cluster` and `cluster + k` are its members.
            let mean = cluster as f32 + k as f32 / 2.0;
            assert!(
                centroid.iter().all(|&v| (v - mean).abs() < 1e-3),
                "cluster {cluster}: expected {mean}, got {centroid:?}"
            );
        }
    }

    #[test]
    fn test_random_init_advances_rng() {
        let values = Float32Array::from_iter_values((0..64).map(|value| value as f32));
        let mut rng = SmallRng::seed_from_u64(42);
        let first =
            KMeans::init_random::<Float32Type>(values.values(), 1, 8, &mut rng, DistanceType::L2);
        let second =
            KMeans::init_random::<Float32Type>(values.values(), 1, 8, &mut rng, DistanceType::L2);

        assert_ne!(
            first.centroids.as_primitive::<Float32Type>().values(),
            second.centroids.as_primitive::<Float32Type>().values(),
        );
    }

    #[tokio::test]
    async fn test_compute_membership_and_loss() {
        const DIM: usize = 256;
        let centroids = generate_random_array(DIM * 18);
        let data = generate_random_array(DIM * 20);

        let (membership, _, losses) = KMeansAlgoFloat::<Float32Type>::compute_membership_and_loss(
            centroids.as_slice(),
            data.values(),
            DIM,
            DistanceType::L2,
            0.0,
            None,
            None,
        );
        let loss = losses.iter().sum::<f64>();
        assert!(loss > 0.0, "loss is not zero: {}", loss);
        membership.iter().for_each(|cd| {
            assert!(cd.is_some());
        });
    }

    #[test]
    fn test_dot_membership_preserves_negative_distances_and_radius() {
        let centroids = Float32Array::from(vec![2.0, 1.0]);
        let kmeans = KMeans::with_centroids(Arc::new(centroids), 1, DistanceType::Dot, f64::MAX);
        let data =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![2.0, 3.0]), 1).unwrap();

        let (membership, radii, losses) = kmeans.compute_membership_and_loss(&data).unwrap();

        assert_eq!(membership, vec![Some(0), Some(0)]);
        assert_eq!(radii, vec![-3.0, 0.0]);
        assert_eq!(losses, vec![-8.0, 0.0]);
    }

    #[test]
    fn test_l2_membership_preserves_positive_radii() {
        let centroids = Float32Array::from(vec![0.0, 10.0]);
        let kmeans = KMeans::with_centroids(Arc::new(centroids), 1, DistanceType::L2, f64::MAX);
        let data = FixedSizeListArray::try_new_from_values(Float32Array::from(vec![1.0, 12.0]), 1)
            .unwrap();

        let (membership, radii, losses) = kmeans.compute_membership_and_loss(&data).unwrap();

        assert_eq!(membership, vec![Some(0), Some(1)]);
        assert_eq!(radii, vec![1.0, 4.0]);
        assert_eq!(losses, vec![1.0, 4.0]);
    }

    #[test]
    fn test_convergence_scale_is_sign_independent() {
        assert!(kmeans_has_converged(-10.0, -10.0005, 1e-4));
        assert!(kmeans_has_converged(10.0, 10.0005, 1e-4));
        assert!(!kmeans_has_converged(-10.0, -10.01, 1e-4));
        assert!(!kmeans_has_converged(10.0, 10.01, 1e-4));
        assert!(kmeans_has_converged(0.0, 0.0, 1e-4));
        assert!(!kmeans_has_converged(1.0, 0.0, 1e-4));
    }

    #[test]
    fn scaled_l2_does_not_stop_early() {
        let scale = 1e-5_f32;
        let data = FixedSizeListArray::try_new_from_values(
            Float32Array::from_iter_values((0..=100).map(|value| value as f32 * scale)),
            1,
        )
        .unwrap();
        let initial =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0, scale]), 1)
                .unwrap();
        let params = KMeansParams::new(Some(Arc::new(initial)), 50, 1, DistanceType::L2);

        let model = KMeans::new_with_params(&data, 2, &params).unwrap();
        let centroids = model.centroids.as_primitive::<Float32Type>().values();

        assert!((centroids[0] - 24.5 * scale).abs() < 1e-7, "{centroids:?}");
        assert!((centroids[1] - 75.0 * scale).abs() < 1e-7, "{centroids:?}");
    }

    #[tokio::test]
    async fn test_l2_with_nans() {
        const DIM: usize = 8;
        const K: usize = 32;
        const NUM_CENTROIDS: usize = 16 * 2048;
        let centroids = generate_random_array(DIM * NUM_CENTROIDS);
        let values = Float32Array::from_iter_values(repeat_n(f32::NAN, DIM * K));

        compute_partitions::<Float32Type, KMeansAlgoFloat<Float32Type>>(
            &centroids,
            &values,
            DIM,
            DistanceType::L2,
        )
        .0
        .iter()
        .for_each(|cd| {
            assert!(cd.is_none());
        });
    }

    #[tokio::test]
    async fn test_train_l2_kmeans_with_nans() {
        const DIM: usize = 8;
        const K: usize = 32;
        const NUM_CENTROIDS: usize = 16 * 2048;
        let centroids = generate_random_array(DIM * NUM_CENTROIDS);
        let values = repeat_n(f32::NAN, DIM * K).collect::<Vec<_>>();

        let (membership, _, _) = KMeansAlgoFloat::<Float32Type>::compute_membership_and_loss(
            centroids.as_slice(),
            &values,
            DIM,
            DistanceType::L2,
            0.0,
            None,
            None,
        );

        membership.iter().for_each(|cd| assert!(cd.is_none()));
    }

    #[rstest]
    #[case::nan(f32::NAN, 0)]
    #[case::infinity(f32::INFINITY, 0)]
    #[case::distance_overflow(f32::MAX, 0)]
    #[case::too_few_valid_rows(f32::NAN, 1)]
    fn test_kmeans_rejects_unassignable_training_data(
        #[case] value: f32,
        #[case] valid_rows: usize,
    ) {
        let mut values = vec![value; 8];
        values[..valid_rows * 2].fill(0.0);
        let data = FixedSizeListArray::try_new_from_values(Float32Array::from(values), 2).unwrap();
        let initial =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0; 4]), 2).unwrap();
        let params = KMeansParams::new(Some(Arc::new(initial)), 2, 1, DistanceType::L2);
        let error = KMeans::new_with_params(&data, 2, &params).unwrap_err();
        assert!(matches!(error, ArrowError::InvalidArgumentError(_)));
        assert!(
            error
                .to_string()
                .contains(&format!("only {valid_rows} of 4 training vectors")),
            "{error}"
        );
    }

    #[tokio::test]
    async fn test_train_kmode() {
        const DIM: usize = 16;
        const K: usize = 32;
        const NUM_VALUES: usize = 256 * K;

        let mut rng = SmallRng::from_os_rng();
        let values =
            UInt8Array::from_iter_values((0..NUM_VALUES * DIM).map(|_| rng.random_range(0..255)));

        let fsl = FixedSizeListArray::try_new_from_values(values, DIM as i32).unwrap();

        let params = KMeansParams {
            distance_type: DistanceType::Hamming,
            ..Default::default()
        };
        let kmeans = KMeans::new_with_params(&fsl, K, &params).unwrap();
        assert_eq!(kmeans.centroids.len(), K * DIM);
        assert_eq!(kmeans.dimension, DIM);
        assert_eq!(kmeans.centroids.data_type(), &DataType::UInt8);
    }

    #[tokio::test]
    async fn test_hierarchical_kmeans_too_few_distinct_vectors_errors() {
        // Regression test for https://github.com/lance-format/lance/issues/7867
        //
        // With a small number of distinct vectors repeated many times (heavy
        // near-duplication) and dot distance, hierarchical k-means cannot form
        // `target_k` non-empty clusters no matter how it splits: every split of a
        // cluster of identical vectors is either ineffective (`all_same`) or
        // immediately hits the "<= 1 point" floor. This used to trip
        // `debug_assert_eq!(heap.len(), target_k)` (panic in debug builds) or
        // silently return a half-empty centroid set (release builds). It should
        // now return a clear error instead.
        const DIM: usize = 8;
        const NUM_DISTINCT: usize = 5;
        const REPEATS: usize = 200;
        const TARGET_K: usize = 300; // > 256 to trigger hierarchical clustering

        let base_vectors = generate_random_array(NUM_DISTINCT * DIM);
        let mut values = Vec::with_capacity(NUM_DISTINCT * REPEATS * DIM);
        for _ in 0..REPEATS {
            values.extend_from_slice(base_vectors.values());
        }
        let values = Float32Array::from(values);
        let fsl = FixedSizeListArray::try_new_from_values(values, DIM as i32).unwrap();

        let params = KMeansParams {
            max_iters: 10,
            hierarchical_k: 16,
            distance_type: DistanceType::Dot,
            ..Default::default()
        };

        let err = KMeans::new_with_params(&fsl, TARGET_K, &params)
            .expect_err("training should fail rather than panic or silently under-produce");
        let msg = err.to_string();
        assert!(
            msg.contains("Cannot create") && msg.contains(&TARGET_K.to_string()),
            "unexpected error message: {msg}"
        );
    }

    // -----------------------------------------------------------------------
    // AMX-FP16 dot-distance assignment
    // -----------------------------------------------------------------------

    /// Relative tolerance between the AMX and per-vector distances. Both
    /// accumulate f32-widened products and differ only in summation order, so
    /// this is far looser than what they actually differ by (~1e-4) and far
    /// tighter than fp16's own representational error.
    const AMX_REL_TOL: f32 = 5e-3;

    /// A vector this much nearer its best centroid than its runner-up cannot
    /// change hands on summation order alone. Closer ties are allowed to
    /// disagree — that is fp16 arithmetic, not a bug.
    const AMX_TIE_GAP: f32 = 1e-2;

    fn random_f16(count: usize, rng: &mut SmallRng) -> Vec<f16> {
        (0..count)
            .map(|_| f16::from_f32(rng.random_range(-1.0f32..1.0)))
            .collect()
    }

    /// Assert the AMX dot path engages for this input and assigns every vector
    /// where the per-vector path does.
    fn assert_dot_paths_agree(
        centroids: &[f16],
        data: &[f16],
        dimension: usize,
        balance_factor: f32,
        cluster_sizes: Option<&[usize]>,
        ctx: &str,
    ) {
        let k = centroids.len() / dimension;
        // The AMX path's own output, not `compute_membership_and_dist`'s: that
        // entry point falls back to the per-vector path whenever this one
        // declines, so going through it would silently degrade this into a
        // scalar-against-scalar comparison on any host or build that lacks the
        // kernel, and prove nothing about it.
        let amx = dot_membership_amx_f16(centroids, data, dimension, balance_factor, cluster_sizes)
            .unwrap_or_else(|| {
                panic!("{ctx}: the AMX path declined this shape, so agreeing proves nothing")
            });

        let mut row = vec![0.0; centroids.len() / dimension];
        for (i, vector) in data.chunks(dimension).enumerate() {
            dot_distance_batch_into(vector, centroids, dimension, &mut row);
            let want = argmin_value_float_with_bias(
                row.iter().copied(),
                cluster_sizes.map(|sizes| sizes.iter().map(|size| balance_factor * *size as f32)),
            );
            let got = amx[i];
            let (Some((want_id, _)), Some((got_id, got_dist))) = (want, got) else {
                assert_eq!(
                    want.is_none(),
                    got.is_none(),
                    "{ctx}: row {i} is assigned by one path only: {want:?} vs {got:?}"
                );
                continue;
            };

            assert!(
                (got_id as usize) < k,
                "{ctx}: row {i} landed on centroid {got_id}, outside the {k} real ones"
            );
            // Check the reported distance against the reported centroid's own
            // rather than against the winner's: on a near-tie the paths may
            // pick different centroids, and then only this identity has to hold.
            let want_dist = row[got_id as usize];
            assert!(
                (got_dist - want_dist).abs() <= AMX_REL_TOL * want_dist.abs() + 1e-3,
                "{ctx}: row {i} centroid {got_id} distance {got_dist}, want {want_dist}"
            );

            let mut biased = row
                .iter()
                .enumerate()
                .map(|(j, dist)| {
                    dist + cluster_sizes.map_or(0.0, |sizes| balance_factor * sizes[j] as f32)
                })
                .collect::<Vec<_>>();
            biased.sort_by(f32::total_cmp);
            if biased[1] - biased[0] > AMX_TIE_GAP {
                assert_eq!(
                    got_id, want_id,
                    "{ctx}: row {i} is not a tie ({} vs {}) but the paths disagree",
                    biased[0], biased[1]
                );
            }
        }
    }

    /// The two paths across the shapes that exercise each boundary: `k` on and
    /// off the kernel's 32-centroid block (so with and without zero padding),
    /// `dim` with and without the kernel's scalar tail, and row counts on and
    /// off the 32-row tile pass (so with and without trailing fallback rows).
    #[test]
    fn test_dot_amx_matches_per_vector_path() {
        if !amx_fp16_supported() {
            return;
        }
        let mut rng = SmallRng::seed_from_u64(0xD07);
        for k in [32usize, 64, 100] {
            for dimension in [32usize, 64, 768] {
                for n in [64usize, 100, 1000] {
                    let centroids = random_f16(k * dimension, &mut rng);
                    let data = random_f16(n * dimension, &mut rng);
                    assert_dot_paths_agree(
                        &centroids,
                        &data,
                        dimension,
                        0.0,
                        None,
                        &format!("k={k} dim={dimension} n={n}"),
                    );
                }
            }
        }
    }

    /// The padding columns must be unreachable by the argmin.
    ///
    /// `k` is not a multiple of 32, so the GEMM's `n` block is filled out with
    /// zero centroids, which score a dot product of 0 — distance exactly 1.0.
    /// Here every real dot product is negative, so every real distance exceeds
    /// 1.0 and a reduction over the padded row width would hand *every* vector
    /// a cluster id past the end of the centroid set.
    ///
    /// `k = 16` is the worst case the training path actually runs at: half the
    /// block is padding, so half of every scored row is a column that must
    /// never win.
    #[test]
    fn test_dot_amx_padding_columns_never_win() {
        if !amx_fp16_supported() {
            return;
        }
        const DIM: usize = 64;
        const N: usize = 128;

        let mut rng = SmallRng::seed_from_u64(0xBAD5);
        for k in [100usize, 16] {
            let negate = |v: &f16| f16::from_f32(-v.to_f32().abs() - 0.1);
            let centroids = random_f16(k * DIM, &mut rng)
                .iter()
                .map(negate)
                .collect::<Vec<_>>();
            let data = random_f16(N * DIM, &mut rng)
                .iter()
                .map(|v| f16::from_f32(v.to_f32().abs() + 0.1))
                .collect::<Vec<_>>();

            let mut distances = vec![0.0; k];
            for vector in data.chunks(DIM) {
                dot_distance_batch_into(vector, &centroids, DIM, &mut distances);
                assert!(
                    distances.iter().all(|&dist| dist > 1.0),
                    "premise broken: a real centroid is nearer than the zero padding"
                );
            }
            assert_dot_paths_agree(&centroids, &data, DIM, 0.0, None, &format!("padding k={k}"));
        }
    }

    /// Shapes the kernel is not worth entering for must decline before touching
    /// it, so this needs no AMX host to run.
    ///
    /// The `k` bound is 16 -- half the kernel's 32-centroid block -- and
    /// `prefers_flat_amx_assignment` in `utils.rs` mirrors it; the two have to
    /// move together or a build could take the exact-assignment route with no
    /// GEMM under it.
    #[test]
    fn test_dot_amx_declines_shapes_below_half_a_block() {
        let mut rng = SmallRng::seed_from_u64(0x5A11);
        for (k, dimension) in [(15usize, 64usize), (64, 31), (15, 31)] {
            let centroids = random_f16(k * dimension, &mut rng);
            let data = random_f16(64 * dimension, &mut rng);
            assert!(
                dot_membership_amx_f16(&centroids, &data, dimension, 0.0, None).is_none(),
                "k={k} dim={dimension}"
            );
        }
    }

    /// The bias path. `argmin_value_float_with_bias` minimizes `distance +
    /// bias` but reports the unbiased distance, so both halves of that have to
    /// survive the AMX path; the balance factor is sized to actually move
    /// assignments, which the test asserts rather than assumes.
    #[test]
    fn test_dot_amx_with_balance_bias() {
        if !amx_fp16_supported() {
            return;
        }
        const K: usize = 64;
        const DIM: usize = 128;
        const N: usize = 256;
        const BALANCE_FACTOR: f32 = 0.02;

        let mut rng = SmallRng::seed_from_u64(0xB1A5);
        let centroids = random_f16(K * DIM, &mut rng);
        let data = random_f16(N * DIM, &mut rng);
        let cluster_sizes = (0..K).map(|id| id * 4).collect::<Vec<_>>();

        assert_dot_paths_agree(
            &centroids,
            &data,
            DIM,
            BALANCE_FACTOR,
            Some(&cluster_sizes),
            "bias",
        );

        let assign = |balance_factor, sizes| {
            KMeansAlgoFloat::<Float16Type>::compute_membership_and_dist(
                &centroids,
                &data,
                DIM,
                DistanceType::Dot,
                balance_factor,
                sizes,
                None,
            )
            .0
        };
        assert_ne!(
            assign(BALANCE_FACTOR, Some(cluster_sizes.as_slice())),
            assign(0.0, None),
            "the balance factor is too small to move any assignment"
        );
    }

    /// A row of NaNs has no nearest centroid — `distance + bias < min` is false
    /// for every centroid — and the AMX path has to reach the same `None` as
    /// the per-vector one instead of defaulting to cluster 0. Covered in both
    /// the tiled rows and the trailing rows that fall back per vector.
    #[test]
    fn test_dot_amx_all_nan_row_is_unassigned() {
        if !amx_fp16_supported() {
            return;
        }
        const K: usize = 64;
        const DIM: usize = 64;
        const N: usize = 100; // 3 full tile passes, then 4 fallback rows
        const NAN_ROWS: [usize; 2] = [7, 98];

        let mut rng = SmallRng::seed_from_u64(0x4A4);
        let centroids = random_f16(K * DIM, &mut rng);
        let mut data = random_f16(N * DIM, &mut rng);
        for row in NAN_ROWS {
            data[row * DIM..(row + 1) * DIM].fill(f16::NAN);
        }

        assert_dot_paths_agree(&centroids, &data, DIM, 0.0, None, "nan");

        let (membership, _) = KMeansAlgoFloat::<Float16Type>::compute_membership_and_dist(
            &centroids,
            &data,
            DIM,
            DistanceType::Dot,
            0.0,
            None,
            None,
        );
        for (row, cluster_id) in membership.iter().enumerate() {
            assert_eq!(
                cluster_id.is_none(),
                NAN_ROWS.contains(&row),
                "row {row} membership {cluster_id:?}"
            );
        }
    }

    /// Wall-clock throughput of the dot-distance assignment the AMX path above
    /// accelerates, swept over `(threads, dim, k)`.
    ///
    /// The path is picked inside `compute_membership_and_dist` from run-time
    /// capability and the data's shape, so there is nothing to toggle per
    /// iteration: run this same binary twice — once as-is for the AMX path, once
    /// with `LANCE_DISABLE_AMX=1` for the per-vector path — and divide. The
    /// header line reports which path the process took, so the two outputs
    /// cannot be confused.
    ///
    /// Each point runs for a wall-clock budget rather than a fixed pass count, so
    /// a 1-thread point and an all-core point take comparable time and every
    /// point averages over enough work to be stable.
    ///
    /// `#[ignore]` -- run:
    ///   cargo test -p lance-index --release \
    ///     kmeans_dot_f16_membership_bench -- --ignored --nocapture
    /// Tune with `BENCH_N`, `BENCH_DIMS` / `BENCH_KS` / `BENCH_THREADS`
    /// (comma-separated; threads default `<ncpu>,32,1`) and `BENCH_SECONDS` (the
    /// wall-clock budget each measured point gets).
    #[test]
    #[ignore]
    #[allow(clippy::print_stderr)]
    fn kmeans_dot_f16_membership_bench() {
        use std::time::{Duration, Instant};

        let env_usize = |key: &str, default: usize| -> usize {
            std::env::var(key)
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(default)
        };
        let env_list = |key: &str, default: &[usize]| -> Vec<usize> {
            std::env::var(key)
                .ok()
                .map(|s| s.split(',').filter_map(|t| t.trim().parse().ok()).collect())
                .unwrap_or_else(|| default.to_vec())
        };

        let n = env_usize("BENCH_N", 65_536);
        let dims = env_list("BENCH_DIMS", &[128, 768, 1536]);
        let ks = env_list("BENCH_KS", &[32, 64, 128, 256, 1024, 4096]);
        let ncpu = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8);
        let thread_counts = env_list("BENCH_THREADS", &[ncpu, 32, 1]);
        let budget = Duration::from_secs_f64(
            std::env::var("BENCH_SECONDS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(3.0),
        );

        eprintln!(
            "[kmeans_dot_f16_bench] n={n} ncpu={ncpu} budget={:.1}s amx_fp16_available={}",
            budget.as_secs_f64(),
            amx_fp16_available(),
        );

        let mut rng = SmallRng::seed_from_u64(0x9E37);
        for &dimension in &dims {
            // Random data *and* random centroids: with degenerate inputs every
            // vector would reduce to the same centroid and the argmin's branches
            // and the score buffer's access pattern would both be unrealistic.
            let data = random_f16(n * dimension, &mut rng);
            for &k in &ks {
                if k >= n {
                    eprintln!(
                        "[kmeans_dot_f16_bench]   dim={dimension} k={k}: skipped, k must be < n={n}"
                    );
                    continue;
                }
                let centroids = random_f16(k * dimension, &mut rng);
                for &nthreads in &thread_counts {
                    if nthreads == 0 || nthreads > ncpu {
                        eprintln!(
                            "[kmeans_dot_f16_bench]   dim={dimension} k={k} threads={nthreads}: skipped, not in 1..={ncpu}"
                        );
                        continue;
                    }
                    // A private pool so the sweep sets the width exactly, without
                    // reconfiguring (or being limited by) the global one.
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(nthreads)
                        .build()
                        .unwrap();
                    let run_pass = || {
                        pool.install(|| {
                            KMeansAlgoFloat::<Float16Type>::compute_membership_and_dist(
                                &centroids,
                                &data,
                                dimension,
                                DistanceType::Dot,
                                0.0,
                                None,
                                None,
                            )
                        })
                    };
                    let warm = run_pass(); // page-in and thread spin-up, untimed
                    std::hint::black_box(&warm);
                    drop(warm);

                    let t0 = Instant::now();
                    let mut passes = 0usize;
                    while t0.elapsed() < budget {
                        let assigned = run_pass();
                        std::hint::black_box(&assigned);
                        passes += 1;
                    }
                    let elapsed = t0.elapsed().as_secs_f64();
                    let vectors = passes * n;
                    let vec_per_s = vectors as f64 / elapsed;
                    eprintln!(
                        "[kmeans_dot_f16_bench]   dim={dimension:>5} k={k:>5} threads={nthreads:>4} passes={passes:>6} vec_per_s={vec_per_s:>12.0} us_per_vec={:>9.4} Gpair_per_s={:>8.2}",
                        1e6 / vec_per_s,
                        vec_per_s * k as f64 / 1e9,
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn test_float16_underflow_fix() {
        // This test verifies the fix for float16 division underflow
        // When training k-means on many float16 vectors with small k,
        // without limiting the data size, dividing centroids by count
        // can underflow to 0,
        // The fix limits data to k * 512 to prevent this
        const DIM: usize = 2;
        const K: usize = 2;
        const NUM_VALUES: usize = K * 65536; // Many vectors to trigger the issue

        let f32_values = generate_random_array(NUM_VALUES * DIM);
        let f16_values = Float16Array::from_iter_values(
            f32_values.values().iter().map(|&v| half::f16::from_f32(v)),
        );
        let fsl = FixedSizeListArray::try_new_from_values(f16_values, DIM as i32).unwrap();

        let params = KMeansParams {
            max_iters: 10,
            ..Default::default()
        };

        let kmeans = KMeans::new_with_params(&fsl, K, &params).unwrap();

        // Verify that we have the correct number of clusters
        assert_eq!(kmeans.centroids.len(), K * DIM);
        assert_eq!(kmeans.dimension, DIM);
        assert_eq!(kmeans.centroids.data_type(), &DataType::Float16);

        // Verify that all centroids are valid (not zero or NaN)
        // Without the fix, they would all be zero due to underflow
        let centroids = kmeans.centroids.as_primitive::<Float16Type>().values();
        for &val in centroids {
            assert!(!val.is_nan(), "Centroid should not contain NaN values");
            assert!(val != f16::ZERO);
        }
    }

    #[test]
    fn test_hierarchical_kmeans_one_outlier_among_duplicates_errors() {
        // 999 identical rows plus one outlier with a quota of 300: the outlier's
        // sub-cluster earns no centroid and is merged back, which used to hand the
        // whole node to itself again and recurse until the stack overflowed. It
        // must end in the bounded "cannot create" error instead.
        let mut values = vec![1.0_f32; 999];
        values.push(100.0);
        let data = FixedSizeListArray::try_new_from_values(Float32Array::from(values), 1).unwrap();
        let params = KMeansParams {
            max_iters: 10,
            seed: Some(42),
            ..Default::default()
        };
        let err = KMeans::new_with_params(&data, 300, &params)
            .expect_err("duplicates cannot be split into 300 partitions");
        let msg = err.to_string();
        assert!(
            msg.contains("Cannot create") && msg.contains("300"),
            "unexpected error message: {msg}"
        );
    }

    #[test]
    fn test_allocate_quotas_follows_sizes() {
        // Exact shares.
        assert_eq!(allocate_quotas(&[100, 100, 100, 100], 8), vec![2, 2, 2, 2]);
        assert_eq!(allocate_quotas(&[700, 200, 100], 10), vec![7, 2, 1]);
        // Equal fractional parts: the remainder still adds up to the quota.
        let quotas = allocate_quotas(&[1000, 1000, 1000], 10);
        assert_eq!(quotas.iter().sum::<usize>(), 10);
        assert!(quotas.iter().all(|&q| (3..=4).contains(&q)));
        // Sub-clusters whose share rounds to zero get nothing; the remainder
        // goes to the largest fractional share.
        assert_eq!(allocate_quotas(&[1, 1, 1000], 20), vec![0, 0, 20]);
        assert_eq!(allocate_quotas(&[1, 10_000], 10), vec![0, 10]);
        // A sub-cluster never gets more centroids than vectors.
        assert_eq!(allocate_quotas(&[2, 2], 10), vec![2, 2]);
    }

    #[test]
    fn test_split_clusters_takes_half_of_the_largest() {
        let mut cnts = vec![0, 10, 4];
        let mut centroids = vec![0.0f32, 0.0, 1.0, 2.0, 3.0, 4.0];
        split_clusters(&mut cnts, &mut centroids, 2);
        assert_eq!(cnts, vec![5, 5, 4]);
        // The empty cluster's centroid is a perturbed copy of the largest one.
        assert!((centroids[0] - 1.0).abs() < 0.01 && centroids[0] != centroids[2]);
        assert!((centroids[1] - 2.0).abs() < 0.01 && centroids[1] != centroids[3]);
    }

    #[rstest]
    #[case::positive(f16::MAX)]
    #[case::negative(f16::MIN)]
    fn test_split_clusters_stays_finite(#[case] value: f16) {
        let mut counts = [2, 0];
        let mut centroids = [value, value, f16::ZERO, f16::ZERO];
        split_clusters(&mut counts, &mut centroids, 2);
        assert_eq!(counts, [1, 1]);
        assert!(centroids.iter().all(|v| v.is_finite()));
        assert_ne!(&centroids[..2], &centroids[2..]);
    }

    fn skewed_training_data(rows: usize, dim: usize) -> FixedSizeListArray {
        // 80% of the vectors sit in one dense blob near the origin, the rest
        // spread over the unit cube, so a fixed fan-out would starve the blob
        // of centroids.
        //
        // Seeded so that tests asserting on seeded training see the same input
        // every run: on about 1% of random inputs, exact reassignment leaves a
        // hierarchical leaf without vectors when refinement is off.
        let mut values = generate_random_array_with_seed::<Float32Type>(rows * dim, [42; 32])
            .values()
            .to_vec();
        for value in values.iter_mut().take(rows * 8 / 10 * dim) {
            *value *= 0.05;
        }
        FixedSizeListArray::try_new_from_values(Float32Array::from(values), dim as i32).unwrap()
    }

    fn assigned_sizes(kmeans: &KMeans, data: &FixedSizeListArray) -> Vec<usize> {
        let (membership, _) =
            compute_partitions_with_dists::<Float32Type, KMeansAlgoFloat<Float32Type>>(
                kmeans.centroids.as_primitive(),
                data.values().as_primitive(),
                kmeans.dimension,
                kmeans.distance_type,
            );
        let mut sizes = vec![0; kmeans.centroids.len() / kmeans.dimension];
        for cluster in membership.into_iter().flatten() {
            sizes[cluster as usize] += 1;
        }
        sizes
    }

    #[rstest::rstest]
    #[case::all_rows(8)]
    #[case::subsampled(1024)]
    fn test_hierarchical_node_handles_sorted_input(#[case] rows_per_group: usize) {
        // Contiguous groups model upstream samples read in source-row order.
        let mut values = vec![0.0_f32; rows_per_group];
        values.extend(repeat_n(100.0, rows_per_group));
        let params = KMeansParams {
            max_iters: 5,
            hierarchical_k: 2,
            seed: Some(42),
            ..Default::default()
        };
        let leaves =
            KMeans::grow_proportional_subtree::<Float32Type, KMeansAlgoFloat<Float32Type>>(
                &values,
                1,
                (0..values.len()).collect(),
                2,
                &params,
                7,
            )
            .unwrap();
        let mut centroids: Vec<f32> = leaves.iter().map(|leaf| leaf.centroid[0]).collect();
        centroids.sort_by(f32::total_cmp);
        assert_eq!(centroids, vec![0.0, 100.0]);
        let mut indices: Vec<usize> = leaves.into_iter().flat_map(|leaf| leaf.indices).collect();
        indices.sort_unstable();
        assert_eq!(indices, (0..values.len()).collect::<Vec<_>>());
    }

    #[test]
    fn test_hierarchical_node_handles_merged_children() {
        // A zero-quota child is merged into its nearest funded sibling.
        // Its rows must participate in the sibling's clustering.
        let mut values = vec![0.0_f32; 2048];
        values.extend(repeat_n(1000.0, 4096));
        values.extend(repeat_n(100.0, 128));
        let children = vec![
            (0, (0..2048).collect()),
            (1, (2048..6144).collect()),
            (2, (6144..6272).collect()),
        ];
        let quotas = allocate_quotas(&[2048, 4096, 128], 5);
        assert_eq!(quotas, vec![2, 3, 0]);
        let (mut children, quotas) =
            KMeans::merge_unfunded_children::<Float32Type, KMeansAlgoFloat<Float32Type>>(
                &values,
                1,
                children,
                quotas,
                &[0.0, 1000.0, 100.0],
                DistanceType::L2,
            )
            .unwrap();
        assert_eq!(children[0].len(), 2176);
        let params = KMeansParams {
            max_iters: 5,
            hierarchical_k: 2,
            seed: Some(42),
            ..Default::default()
        };
        let leaves =
            KMeans::grow_proportional_subtree::<Float32Type, KMeansAlgoFloat<Float32Type>>(
                &values,
                1,
                std::mem::take(&mut children[0]),
                quotas[0],
                &params,
                4,
            )
            .unwrap();
        let mut centroids: Vec<f32> = leaves.iter().map(|leaf| leaf.centroid[0]).collect();
        centroids.sort_by(f32::total_cmp);
        assert_eq!(centroids, vec![0.0, 100.0]);
        let mut indices: Vec<usize> = leaves.into_iter().flat_map(|leaf| leaf.indices).collect();
        indices.sort_unstable();
        let expected: Vec<usize> = (0..2048).chain(6144..6272).collect();
        assert_eq!(indices, expected);
    }

    #[rstest]
    #[case::lloyd(KMeansAlgorithm::Lloyd)]
    #[case::emeans(KMeansAlgorithm::EMeans(EMeansParams::default()))]
    fn test_hierarchical_kmeans_sorted_groups(#[case] node_algorithm: KMeansAlgorithm) {
        const K: usize = 257; // Greater than 256 to trigger hierarchical clustering
        // Ordered groups include exactly K distinct vectors, so successful
        // hierarchical training must recover every group.
        let mut values = vec![0.0_f32; 1024];
        for group in 1..K {
            values.extend(repeat_n(group as f32, 4));
        }
        let data = FixedSizeListArray::try_new_from_values(Float32Array::from(values), 1).unwrap();
        let params = KMeansParams {
            max_iters: 5,
            hierarchical_k: 2,
            hierarchical_node_algorithm: node_algorithm,
            seed: Some(42),
            ..Default::default()
        };
        let kmeans = KMeans::new_with_params(&data, K, &params).unwrap();
        assert_eq!(kmeans.dimension, 1);
        assert_eq!(kmeans.centroids.data_type(), &DataType::Float32);
        let mut centroids = kmeans
            .centroids
            .as_primitive::<Float32Type>()
            .values()
            .to_vec();
        centroids.sort_by(f32::total_cmp);
        assert_eq!(
            centroids,
            (0..K).map(|group| group as f32).collect::<Vec<_>>()
        );
        assert_eq!(kmeans.compute_loss(&data).unwrap(), 0.0);
        assert!(assigned_sizes(&kmeans, &data).iter().all(|&size| size > 0));
    }

    #[rstest]
    #[case::lloyd(KMeansAlgorithm::Lloyd)]
    #[case::emeans(KMeansAlgorithm::EMeans(EMeansParams::default()))]
    #[case::emeans_fractional(KMeansAlgorithm::EMeans(EMeansParams {
        epochs: 2.5,
        ..Default::default()
    }))]
    fn test_hierarchical_kmeans_is_seeded_and_balanced(#[case] node_algorithm: KMeansAlgorithm) {
        const DIM: usize = 16;
        const K: usize = 300;
        let data = skewed_training_data(K * 32, DIM);
        let params = KMeansParams {
            max_iters: 10,
            hierarchical_k: 16,
            hierarchical_node_algorithm: node_algorithm,
            seed: Some(42),
            ..Default::default()
        };

        let kmeans = KMeans::new_with_params(&data, K, &params).unwrap();
        assert_eq!(kmeans.centroids.len(), K * DIM);
        assert_eq!(kmeans.dimension, DIM);
        assert!(
            kmeans
                .centroids
                .as_primitive::<Float32Type>()
                .values()
                .iter()
                .all(|value| !value.is_nan()),
            "centroids must not contain NaN"
        );
        let again = KMeans::new_with_params(&data, K, &params).unwrap();
        assert_eq!(
            kmeans.centroids.as_primitive::<Float32Type>().values(),
            again.centroids.as_primitive::<Float32Type>().values(),
            "seeded training must be reproducible"
        );

        let sizes = assigned_sizes(&kmeans, &data);
        let mean = data.len() as f64 / K as f64;
        let max = *sizes.iter().max().unwrap() as f64;
        assert_eq!(
            sizes.iter().filter(|&&s| s == 0).count(),
            0,
            "no empty partition"
        );
        assert!(max <= 4.0 * mean, "largest partition {max} vs mean {mean}");
    }

    #[rstest]
    #[case::lloyd(KMeansAlgorithm::Lloyd)]
    #[case::emeans(KMeansAlgorithm::EMeans(EMeansParams::default()))]
    fn test_hierarchical_refinement_lowers_loss(#[case] node_algorithm: KMeansAlgorithm) {
        const DIM: usize = 16;
        const K: usize = 300;
        let data = skewed_training_data(K * 16, DIM);
        let loss_of = |refine_iters: u32| {
            let params = KMeansParams {
                max_iters: 5,
                hierarchical_k: 8,
                hierarchical_node_algorithm: node_algorithm.clone(),
                refine_iters,
                seed: Some(7),
                ..Default::default()
            };
            KMeans::new_with_params(&data, K, &params)
                .unwrap()
                .compute_loss(&data)
                .unwrap()
        };
        let unrefined = loss_of(0);
        let refined = loss_of(3);
        assert!(
            refined <= unrefined * 1.001,
            "refinement raised the loss from {unrefined} to {refined}"
        );
    }

    #[test]
    fn test_hierarchical_emeans_matches_lloyd_loss() {
        const DIM: usize = 16;
        const K: usize = 300;
        let data = skewed_training_data(K * 32, DIM);
        let loss_of = |node_algorithm: KMeansAlgorithm| {
            let params = KMeansParams {
                hierarchical_node_algorithm: node_algorithm,
                seed: Some(42),
                ..Default::default()
            };
            KMeans::new_with_params(&data, K, &params)
                .unwrap()
                .compute_loss(&data)
                .unwrap()
        };
        let lloyd = loss_of(KMeansAlgorithm::Lloyd);
        let emeans = loss_of(KMeansAlgorithm::EMeans(EMeansParams::default()));
        assert!(
            emeans <= lloyd * 1.02,
            "hierarchical e-means loss {emeans} exceeds Lloyd loss {lloyd}"
        );
    }

    /// A fixed batch larger than the deepest nodes' training rows must not
    /// abort hierarchical training.
    #[test]
    fn test_hierarchical_emeans_fixed_batch_larger_than_node() {
        const K: usize = 300;
        let data = skewed_training_data(K * 32, 8);
        let params = KMeansParams {
            hierarchical_node_algorithm: KMeansAlgorithm::EMeans(EMeansParams {
                batch_size: BatchSize::Fixed(K * 32),
                ..Default::default()
            }),
            seed: Some(42),
            ..Default::default()
        };
        let kmeans = KMeans::new_with_params(&data, K, &params).unwrap();
        assert_eq!(kmeans.centroids.len(), K * 8);
    }

    #[test]
    fn test_hierarchical_emeans_rejects_dot() {
        let data = skewed_training_data(300 * 4, 4);
        let params = KMeansParams {
            distance_type: DistanceType::Dot,
            hierarchical_node_algorithm: KMeansAlgorithm::EMeans(EMeansParams::default()),
            ..Default::default()
        };
        let err = KMeans::new_with_params(&data, 300, &params).unwrap_err();
        assert!(
            matches!(&err, ArrowError::InvalidArgumentError(message) if message.contains("e-means")),
            "{err}"
        );
    }

    #[test]
    fn test_flat_kmeans_seed_is_reproducible() {
        const DIM: usize = 8;
        let data = generate_random_array(4096 * DIM);
        let data = FixedSizeListArray::try_new_from_values(data, DIM as i32).unwrap();
        let params = KMeansParams {
            max_iters: 5,
            seed: Some(3),
            ..Default::default()
        };
        let first = KMeans::new_with_params(&data, 16, &params).unwrap();
        let second = KMeans::new_with_params(&data, 16, &params).unwrap();
        assert_eq!(
            first.centroids.as_primitive::<Float32Type>().values(),
            second.centroids.as_primitive::<Float32Type>().values()
        );
    }

    #[test]
    fn test_smallest_nprobes_matches_total_cmp_across_paths() {
        let mut dists: Vec<f32> = (0..1024)
            .map(|i| ((i * 7919) % 1024) as f32 * 0.25 - 50.0)
            .collect();
        dists[10] = -0.0;
        dists[11] = 0.0;
        dists[12] = -0.0;
        dists[13] = f32::NEG_INFINITY;
        dists[14] = f32::INFINITY;
        dists[15] = f32::NAN;
        dists[16] = dists[100]; // tie

        let mut expected: Vec<(f32, u32)> = dists
            .iter()
            .enumerate()
            .map(|(i, &d)| (d, i as u32))
            .collect();
        expected.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        // Exercises bounded max-heap (k=1, 20, 64), select_nth (k=200), and full sort (k=1024).
        for k in [0, 1, 20, 64, 200, 1024, 2000] {
            let (ids, vals) = smallest_nprobes(dists.clone(), k).unwrap();
            let want = k.min(dists.len());
            assert_eq!(ids.len(), want);
            assert_eq!(vals.len(), want);
            for (i, &(exp_dist, exp_id)) in expected.iter().enumerate().take(want) {
                assert_eq!(ids.value(i), exp_id, "k={k} pos={i}");
                assert_eq!(vals.value(i).to_bits(), exp_dist.to_bits(), "k={k} pos={i}");
            }
        }
    }
}
