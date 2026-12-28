// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::vector::storage::VectorStore;
use arrow::{
    array::{ArrayData, make_array},
    buffer::{BooleanBuffer, Buffer, NullBuffer},
    compute::cast,
    util::bit_chunk_iterator::BitChunks,
};
use arrow_array::ArrowPrimitiveType;
use arrow_array::types::{Float16Type, Float32Type, Float64Type};
use arrow_array::{Array, ArrayRef, BooleanArray, FixedSizeListArray, cast::AsArray};
use arrow_schema::{DataType, Field};
use lance_arrow::{BufferExt, DataTypeExt, FixedSizeListArrayExt};
use lance_core::{Error, Result};
use lance_linalg::distance::DistanceType;
use lance_linalg::distance::dot_f16::amx_fp16_available;
use lance_linalg::distance::l2::F32L2Kernel;
use num_traits::Float;
use prost::bytes;
use rayon::prelude::*;
use std::sync::Arc;
use std::sync::LazyLock;

use super::pb;
use crate::pb::Tensor;
use crate::vector::flat::storage::FlatBinStorage;
use crate::vector::flat::storage::FlatFloatStorage;
use crate::vector::graph::VisitedGenerator;
use crate::vector::hnsw::HNSW;
use crate::vector::hnsw::builder::{HnswBuildParams, HnswQueryParams};
use crate::vector::v3::subindex::IvfSubIndex;

enum SimpleIndexStatus {
    Auto,
    Enabled,
    Disabled,
}

static USE_HNSW_SPEEDUP_INDEXING: LazyLock<SimpleIndexStatus> = LazyLock::new(|| {
    if let Ok(v) = std::env::var("LANCE_USE_HNSW_SPEEDUP_INDEXING") {
        if v == "enabled" {
            SimpleIndexStatus::Enabled
        } else if v == "disabled" {
            SimpleIndexStatus::Disabled
        } else {
            SimpleIndexStatus::Auto
        }
    } else {
        SimpleIndexStatus::Auto
    }
});

/// Whether partition assignment is better served by the exact flat path than by
/// an approximate lookup through this index.
///
/// The index turns one `M x N` problem -- every vector against every centroid --
/// into `M` independent top-1 graph searches. Each search walks its own path, so
/// no two vectors share a candidate set and the AMX-FP16 kernel behind them can
/// only ever score one query against a handful of neighbors: 32 MAC/cycle, one
/// of the tile's 16 output columns. Keeping the problem in its matrix shape lets
/// [`crate::vector::kmeans::compute_partitions`] reach the AMX-FP16 GEMM, which
/// fills all four accumulator tiles at 512 MAC/cycle.
///
/// Measured on 100M x 768 fp16 (dot, node-local, m=20, ef_construction=150), the
/// flat path won on both build time and recall at every `k` tried:
///
/// | k     | flat        | indexed     |
/// |-------|-------------|-------------|
/// | 10000 | 1965s / .980 | 2011s / .976 |
/// | 20000 | 2494s / .964 | 2588s / .832 |
/// | 40000 | 3730s / .970 | 3976s / .940 |
///
/// The recall gap is the larger effect: the graph lookup runs at `ef = 15`, so
/// some vectors land in a partition that is not their nearest and no `nprobes`
/// setting recovers them. Flat assignment is exact.
///
/// The conditions below must stay in lockstep with the AMX gate in
/// `compute_membership_and_dist`; without the GEMM the flat path is ~2.7x slower
/// than the index (5361s vs 2011s at k=10000), so a mismatch here is expensive.
/// That includes the `LANCE_DISABLE_AMX` kill switch, which both consult through
/// [`amx_fp16_available`]: an operator turning AMX off has to move this decision
/// too, or the build would take the exact-assignment path with no GEMM under it.
fn prefers_flat_amx_assignment(
    centroid_type: &DataType,
    num_centroids: usize,
    dimension: usize,
    distance_type: DistanceType,
) -> bool {
    centroid_type == &DataType::Float16
        && distance_type == DistanceType::Dot
        && dimension >= 32
        && num_centroids >= 16
        && amx_fp16_available()
}

#[derive(Debug)]
pub struct SimpleIndex {
    store: SimpleStore,
    index: HNSW,
}

#[derive(Debug)]
enum SimpleStore {
    Float(FlatFloatStorage),
    Binary(FlatBinStorage),
}

impl SimpleIndex {
    fn try_new(store: SimpleStore) -> Result<Self> {
        let hnsw = match &store {
            SimpleStore::Float(store) => HNSW::index_vectors(
                store,
                HnswBuildParams::default().ef_construction(15).num_edges(12),
            )?,
            SimpleStore::Binary(store) => HNSW::index_vectors(
                store,
                HnswBuildParams::default().ef_construction(15).num_edges(12),
            )?,
        };
        Ok(Self { store, index: hnsw })
    }

    // train HNSW over the centroids to speed up finding the nearest clusters,
    // only train if all conditions are met:
    //  - the centroids are float16/float32 or uint8 with hamming distance
    //  - `num_centroids * dimension >= 1_000_000`
    //      we benchmarked that it's 2x faster in the case of 1024 centroids and 1024 dimensions,
    //      so set the threshold to 1_000_000.
    //  - the exact flat assignment is not already faster, see `prefers_flat_amx_assignment`
    pub fn may_train_index(
        centroids: ArrayRef,
        dimension: usize,
        distance_type: DistanceType,
    ) -> Result<Option<Self>> {
        Self::may_train_index_with_l2(centroids, dimension, distance_type, F32L2Kernel::Standard)
    }

    pub(crate) fn may_train_index_with_l2(
        centroids: ArrayRef,
        dimension: usize,
        distance_type: DistanceType,
        f32_l2: F32L2Kernel,
    ) -> Result<Option<Self>> {
        match *USE_HNSW_SPEEDUP_INDEXING {
            SimpleIndexStatus::Auto => {
                if centroids.len() < 1_000_000 {
                    return Ok(None);
                }
                if prefers_flat_amx_assignment(
                    centroids.data_type(),
                    centroids.len() / dimension,
                    dimension,
                    distance_type,
                ) {
                    return Ok(None);
                }
            }
            SimpleIndexStatus::Disabled => return Ok(None),
            _ => {}
        }

        let store = match (centroids.data_type(), distance_type) {
            (DataType::Float16 | DataType::Float32 | DataType::Float64, _) => {
                let fsl = FixedSizeListArray::try_new_from_values(centroids, dimension as i32)?;
                SimpleStore::Float(FlatFloatStorage::new(fsl, distance_type).with_f32_l2(f32_l2))
            }
            (DataType::UInt8, DistanceType::Hamming) => {
                let fsl = FixedSizeListArray::try_new_from_values(centroids, dimension as i32)?;
                SimpleStore::Binary(FlatBinStorage::new(fsl, distance_type))
            }
            _ => return Ok(None),
        };
        Self::try_new(store).map(Some)
    }

    /// A visited set for [`Self::search`] to reuse across the searches of
    /// one thread.
    pub(crate) fn visited_generator(&self) -> VisitedGenerator {
        VisitedGenerator::new(self.index.len())
    }

    /// The nearest centroid to `query` and the distance to it, searched with
    /// `visited`, which one thread can reuse for all its queries.
    pub(crate) fn search(
        &self,
        query: ArrayRef,
        visited: &mut VisitedGenerator,
    ) -> Result<(u32, f32)> {
        let params = HnswQueryParams {
            ef: 15,
            lower_bound: None,
            upper_bound: None,
            dist_q_c: 0.0,
            use_acorn: false,
            rq_graph_scoring: Default::default(),
        };
        let (res, _) = match &self.store {
            SimpleStore::Float(store) => {
                // Int8 vectors have Float32 centroids.
                let query = if query.data_type() == &DataType::Int8 {
                    cast(&query, &DataType::Float32).map_err(|e| Error::index(e.to_string()))?
                } else {
                    query
                };
                self.index
                    .search_basic_with(query, 1, &params, None, visited, store)?
            }
            SimpleStore::Binary(store) => {
                let query = if query.data_type() == &DataType::UInt8 {
                    query
                } else {
                    cast(&query, &DataType::UInt8).map_err(|e| Error::index(e.to_string()))?
                };
                self.index
                    .search_basic_with(query, 1, &params, None, visited, store)?
            }
        };
        Ok((res[0].id, res[0].dist.0))
    }
}

/// Cap on how many 64-byte stride prefetch hints one `do_prefetch` call issues
/// (up to 512 bytes, matching 8 lines on 64-byte-line CPUs).
///
/// Distance kernels read a vector sequentially, so once its head is resident
/// the hardware stream prefetcher covers the tail; issuing one prefetch
/// instruction per 64-byte chunk of a large vector (48 for a 768-dim f32
/// vector) costs more in issue overhead and cache pollution than the misses it
/// hides. Eight 64-byte steps is one full 128-dim f32 vector, so smaller
/// vectors are prefetched exactly as before, while at 768 dims the cap turns a
/// within-noise effect into a 20-28% search speedup on the `x86_64`
/// `search_hnsw_prefetch` bench (issue #8275).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const PREFETCH_MAX_CACHE_LINES: usize = 8;

#[inline]
pub(crate) fn do_prefetch<T>(data: &[T]) {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    // SAFETY: `data` is a live slice and `len` is bounded by `size_of_val(data)`,
    // so every `start.add(offset)` stays inside `data`'s allocation. SSE is
    // baseline on x86_64 and `prfm pldl1keep` is a baseline hint instruction on
    // aarch64.
    unsafe {
        const CACHE_LINE_SIZE: usize = 64;
        // Cap the byte length before any pointer arithmetic: `ptr::add` must
        // stay within the allocation even for intermediate values, and a
        // short vector at the end of its backing buffer has fewer bytes left
        // than the cap.
        let start = data.as_ptr().cast::<i8>();
        let len = std::mem::size_of_val(data).min(PREFETCH_MAX_CACHE_LINES * CACHE_LINE_SIZE);
        let mut offset = 0;
        while offset < len {
            let ptr = start.add(offset);
            #[cfg(target_arch = "x86_64")]
            {
                use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                _mm_prefetch(ptr, _MM_HINT_T0);
            }
            #[cfg(target_arch = "aarch64")]
            {
                core::arch::asm!(
                    "prfm pldl1keep, [{ptr}]",
                    ptr = in(reg) ptr,
                    options(nostack, preserves_flags, readonly),
                );
            }
            offset += CACHE_LINE_SIZE;
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = data;
}

impl From<pb::tensor::DataType> for DataType {
    fn from(dt: pb::tensor::DataType) -> Self {
        match dt {
            pb::tensor::DataType::Uint8 => Self::UInt8,
            pb::tensor::DataType::Uint16 => Self::UInt16,
            pb::tensor::DataType::Uint32 => Self::UInt32,
            pb::tensor::DataType::Uint64 => Self::UInt64,
            pb::tensor::DataType::Float16 => Self::Float16,
            pb::tensor::DataType::Float32 => Self::Float32,
            pb::tensor::DataType::Float64 => Self::Float64,
            pb::tensor::DataType::Bfloat16 => unimplemented!(),
        }
    }
}

impl TryFrom<&DataType> for pb::tensor::DataType {
    type Error = Error;

    fn try_from(dt: &DataType) -> Result<Self> {
        match dt {
            DataType::UInt8 => Ok(Self::Uint8),
            DataType::UInt16 => Ok(Self::Uint16),
            DataType::UInt32 => Ok(Self::Uint32),
            DataType::UInt64 => Ok(Self::Uint64),
            DataType::Float16 => Ok(Self::Float16),
            DataType::Float32 => Ok(Self::Float32),
            DataType::Float64 => Ok(Self::Float64),
            _ => Err(Error::index(format!(
                "pb tensor type not supported: {:?}",
                dt
            ))),
        }
    }
}

impl TryFrom<DataType> for pb::tensor::DataType {
    type Error = Error;

    fn try_from(dt: DataType) -> Result<Self> {
        (&dt).try_into()
    }
}

impl TryFrom<&FixedSizeListArray> for pb::Tensor {
    type Error = Error;

    fn try_from(array: &FixedSizeListArray) -> Result<Self> {
        let mut tensor = Self::default();
        tensor.data_type = pb::tensor::DataType::try_from(array.value_type())? as i32;
        tensor.shape = vec![Array::len(array) as u32, array.value_length() as u32];
        let flat_array = array.values();
        tensor.data = flat_array.into_data().buffers()[0].to_vec();
        Ok(tensor)
    }
}

impl TryFrom<&pb::Tensor> for FixedSizeListArray {
    type Error = Error;

    fn try_from(tensor: &Tensor) -> Result<Self> {
        if tensor.shape.len() != 2 {
            return Err(Error::index(format!(
                "only accept 2-D tensor shape, got: {:?}",
                tensor.shape
            )));
        }
        let dim = tensor.shape[1] as usize;
        let num_rows = tensor.shape[0] as usize;
        let num_values = dim.checked_mul(num_rows).ok_or_else(|| {
            Error::index(format!(
                "Tensor shape {:?} exceeds the supported size",
                tensor.shape
            ))
        })?;
        let pb_data_type = pb::tensor::DataType::try_from(tensor.data_type).map_err(|_| {
            Error::index(format!(
                "Unsupported tensor data type: {}",
                tensor.data_type
            ))
        })?;
        if pb_data_type == pb::tensor::DataType::Bfloat16 {
            return Err(Error::index(format!(
                "Unsupported tensor data type: {:?}",
                pb_data_type
            )));
        }
        let data_type = DataType::from(pb_data_type);
        let expected_data_len =
            num_values
                .checked_mul(data_type.byte_width())
                .ok_or_else(|| {
                    Error::index(format!(
                        "Tensor shape {:?} exceeds the supported byte length",
                        tensor.shape
                    ))
                })?;
        if tensor.data.len() != expected_data_len {
            return Err(Error::index(format!(
                "Tensor shape {:?} with data type {data_type} requires {expected_data_len} bytes, got {}",
                tensor.shape,
                tensor.data.len()
            )));
        }

        let buffer = Buffer::from_bytes_bytes(
            bytes::Bytes::from(tensor.data.clone()),
            data_type.byte_width() as u64,
        );
        let data = ArrayData::builder(data_type)
            .len(num_values)
            .null_count(0)
            .add_buffer(buffer)
            .build()?;
        let flat_array = make_array(data);
        let field = Field::new("item", flat_array.data_type().clone(), true);
        Ok(Self::try_new(
            Arc::new(field),
            dim as i32,
            flat_array,
            None,
        )?)
    }
}

/// Bytes of vector data one rayon job of [`is_finite`] covers. Small enough to
/// balance load, large enough that scheduling cost stays negligible.
const IS_FINITE_JOB_BYTES: usize = 1 << 20;

/// Evaluates `row_ok` for every row, in parallel, into a [`BooleanArray`].
fn collect_rows_par(
    num_rows: usize,
    row_bytes: usize,
    row_ok: impl Fn(usize) -> bool + Sync + Send,
) -> BooleanArray {
    let rows_per_job = (IS_FINITE_JOB_BYTES / row_bytes.max(1)).max(1);
    let result: Vec<bool> = (0..num_rows)
        .into_par_iter()
        .with_min_len(rows_per_job)
        .map(row_ok)
        .collect();
    BooleanArray::from(result)
}

/// Check if all vectors in the FixedSizeListArray are finite
/// null values are considered as not finite
/// returns a BooleanArray
/// with the same length as the FixedSizeListArray
/// with true for finite values and false for non-finite values
pub fn is_finite(fsl: &FixedSizeListArray) -> BooleanArray {
    match fsl.values().data_type() {
        DataType::Float16 => is_finite_typed::<Float16Type>(fsl),
        DataType::Float32 => is_finite_typed::<Float32Type>(fsl),
        DataType::Float64 => is_finite_typed::<Float64Type>(fsl),
        _ => is_finite_by_nulls(fsl),
    }
}

/// Returns `true` if all `len` bits starting at `start` in `nulls` are valid.
///
/// Reads 64-bit chunks directly from the underlying bitmap buffer to avoid
/// per-row `NullBuffer::slice` refcount contention across rayon workers, and
/// short-circuits on the first chunk containing a null bit.
#[inline]
fn all_bits_set(nulls: &NullBuffer, start: usize, len: usize) -> bool {
    let chunks = BitChunks::new(nulls.buffer().as_slice(), nulls.offset() + start, len);
    let rem_len = chunks.remainder_len();
    let rem_ok = rem_len == 0 || chunks.remainder_bits() == (1u64 << rem_len) - 1;
    chunks.iter().all(|chunk| chunk == u64::MAX) && rem_ok
}

/// Finite check for a float child type. Works on the flat values buffer by
/// index instead of slicing an array per row, and reduces each row without
/// short-circuiting so the loop compiles to a branchless SIMD reduction.
fn is_finite_typed<T: ArrowPrimitiveType>(fsl: &FixedSizeListArray) -> BooleanArray
where
    T::Native: Float,
{
    let dim = fsl.value_length() as usize;
    let values = fsl.values().as_primitive::<T>();
    let data = values.values();
    let parent_nulls = fsl.nulls().filter(|n| n.null_count() > 0);
    let child_nulls = values.nulls().filter(|n| n.null_count() > 0);
    let row_bytes = dim * size_of::<T::Native>();
    match (parent_nulls, child_nulls) {
        (None, None) => collect_rows_par(fsl.len(), row_bytes, |row| {
            let start = row * dim;
            data[start..start + dim]
                .iter()
                .fold(true, |acc, v| acc & v.is_finite())
        }),
        (Some(parent), None) => collect_rows_par(fsl.len(), row_bytes, |row| {
            let start = row * dim;
            parent.is_valid(row)
                && data[start..start + dim]
                    .iter()
                    .fold(true, |acc, v| acc & v.is_finite())
        }),
        (None, Some(child)) => collect_rows_par(fsl.len(), row_bytes, |row| {
            let start = row * dim;
            all_bits_set(child, start, dim)
                && data[start..start + dim]
                    .iter()
                    .fold(true, |acc, v| acc & v.is_finite())
        }),
        (Some(parent), Some(child)) => collect_rows_par(fsl.len(), row_bytes, |row| {
            let start = row * dim;
            parent.is_valid(row)
                && all_bits_set(child, start, dim)
                && data[start..start + dim]
                    .iter()
                    .fold(true, |acc, v| acc & v.is_finite())
        }),
    }
}

/// Non-float child type: finiteness is not meaningful, only nulls count.
fn is_finite_by_nulls(fsl: &FixedSizeListArray) -> BooleanArray {
    let dim = fsl.value_length() as usize;
    let parent_nulls = fsl.nulls().filter(|n| n.null_count() > 0);
    let child_nulls = fsl.values().nulls().filter(|n| n.null_count() > 0);
    match (parent_nulls, child_nulls) {
        (None, None) => BooleanArray::new(BooleanBuffer::new_set(fsl.len()), None),
        (Some(parent), None) => BooleanArray::new(parent.inner().clone(), None),
        (None, Some(child)) => {
            collect_rows_par(fsl.len(), dim, |row| all_bits_set(child, row * dim, dim))
        }
        (Some(parent), Some(child)) => collect_rows_par(fsl.len(), dim, |row| {
            parent.is_valid(row) && all_bits_set(child, row * dim, dim)
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A vector shorter than the prefetch cap whose slice ends exactly at its
    /// allocation must not make `do_prefetch` form an out-of-allocation
    /// pointer, and neither may a range that is not a multiple of the cache
    /// line (UB under Miri; caught in review of #8882).
    #[test]
    fn test_do_prefetch_stays_in_short_allocations() {
        let empty: &[f32] = &[];
        do_prefetch(empty);

        let one_float: Vec<f32> = vec![0.0; 1]; // 4 bytes, sub-cache-line
        do_prefetch(&one_float);

        let one_line: Vec<f32> = vec![0.0; 16]; // 64 bytes, far below the cap
        do_prefetch(&one_line);

        let odd_length: Vec<f32> = vec![0.0; 24]; // 96 bytes, not line-aligned
        do_prefetch(&odd_length);

        let unaligned: Vec<u8> = vec![0; 131]; // odd length and unaligned start
        do_prefetch(&unaligned[1..]);
    }

    use arrow_array::{Float16Array, Float32Array, Float64Array, Int8Array, UInt8Array};
    use half::f16;
    use lance_arrow::FixedSizeListArrayExt;
    use num_traits::identities::Zero;
    use rayon::ThreadPoolBuilder;

    use arrow::buffer::NullBuffer;
    use arrow::compute::cast;
    use rand::{Rng, SeedableRng, rngs::SmallRng};
    use rstest::rstest;
    use std::time::Instant;

    fn build_index(centroids: ArrayRef, dim: usize) -> SimpleIndex {
        let f32_centroids = cast(&centroids, &DataType::Float32).unwrap();
        let fsl = FixedSizeListArray::try_new_from_values(f32_centroids, dim as i32).unwrap();
        let store = SimpleStore::Float(FlatFloatStorage::new(fsl, DistanceType::L2));
        SimpleIndex::try_new(store).unwrap()
    }

    fn build_binary_index(centroids: ArrayRef, dim: usize) -> SimpleIndex {
        let u8_centroids = if centroids.data_type() == &DataType::UInt8 {
            centroids
        } else {
            cast(&centroids, &DataType::UInt8).unwrap()
        };
        let fsl = FixedSizeListArray::try_new_from_values(u8_centroids, dim as i32).unwrap();
        let store = SimpleStore::Binary(FlatBinStorage::new(fsl, DistanceType::Hamming));
        SimpleIndex::try_new(store).unwrap()
    }

    #[rstest]
    #[case::f16(Arc::new(Float16Array::from(
        (0..100).flat_map(|i| std::iter::repeat_n(f16::from_f32(i as f32), 16)).collect::<Vec<_>>(),
    )) as ArrayRef, 42.0f32)]
    #[case::f32(Arc::new(Float32Array::from(
        (0..100).flat_map(|i| std::iter::repeat_n(i as f32, 16)).collect::<Vec<_>>(),
    )) as ArrayRef, 42.0f32)]
    fn test_simple_index_nearest_centroid(#[case] centroids: ArrayRef, #[case] query_val: f32) {
        let thread_pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let index = thread_pool.install(|| build_index(centroids, 16));
        // Int8 vectors are assigned to Float32 centroids.
        let queries: [ArrayRef; 2] = [
            Arc::new(Float32Array::from(vec![query_val; 16])),
            Arc::new(Int8Array::from(vec![query_val as i8; 16])),
        ];
        for query in queries {
            let (id, dist) = index.search(query, &mut index.visited_generator()).unwrap();
            assert_eq!(id, 42);
            assert_eq!(dist, 0.0);
        }
    }

    /// A visited set reused across a thread's searches, as IVF assignment
    /// reuses one per batch, finds what a fresh set per search finds.
    #[test]
    fn test_simple_index_reused_visited_set_matches_fresh() {
        let dim = 16;
        let mut rng = SmallRng::seed_from_u64(7);
        let centroids: ArrayRef = Arc::new(Float32Array::from_iter_values(
            (0..2_000 * dim).map(|_| rng.random_range(-1.0f32..1.0)),
        ));
        let index = build_index(centroids, dim);
        let mut reused = index.visited_generator();
        for _ in 0..300 {
            let query: ArrayRef = Arc::new(Float32Array::from_iter_values(
                (0..dim).map(|_| rng.random_range(-1.0f32..1.0)),
            ));
            let fresh = index
                .search(query.clone(), &mut index.visited_generator())
                .unwrap();
            assert_eq!(index.search(query, &mut reused).unwrap(), fresh);
        }
    }

    #[test]
    fn test_simple_index_nearest_centroid_binary() {
        let centroids: ArrayRef = Arc::new(UInt8Array::from(
            (0..100)
                .flat_map(|i| std::iter::repeat_n(i as u8, 16))
                .collect::<Vec<_>>(),
        ));
        let index = build_binary_index(centroids, 16);
        let query: ArrayRef = Arc::new(UInt8Array::from(vec![42u8; 16]));
        let (id, dist) = index.search(query, &mut index.visited_generator()).unwrap();
        assert_eq!(id, 42);
        assert_eq!(dist, 0.0);
    }

    #[test]
    fn test_simple_index_rejects_f64() {
        let centroids: ArrayRef = Arc::new(Float64Array::from(vec![0.0; 1600]));
        let result = SimpleIndex::may_train_index(centroids, 16, DistanceType::L2).unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn test_simple_index_rejects_uint8_non_hamming() {
        let centroids: ArrayRef = Arc::new(UInt8Array::from(vec![0u8; 1600]));
        let result = SimpleIndex::may_train_index(centroids, 16, DistanceType::L2).unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn test_fsl_to_tensor() {
        let fsl =
            FixedSizeListArray::try_new_from_values(Float16Array::from(vec![f16::zero(); 20]), 5)
                .unwrap();
        let tensor = pb::Tensor::try_from(&fsl).unwrap();
        assert_eq!(tensor.data_type, pb::tensor::DataType::Float16 as i32);
        assert_eq!(tensor.shape, vec![4, 5]);
        assert_eq!(tensor.data.len(), 20 * 2);
        let decoded = FixedSizeListArray::try_from(&tensor).unwrap();
        assert_eq!(decoded.values().to_data(), fsl.values().to_data());

        let fsl =
            FixedSizeListArray::try_new_from_values(Float32Array::from(vec![0.0; 20]), 5).unwrap();
        let tensor = pb::Tensor::try_from(&fsl).unwrap();
        assert_eq!(tensor.data_type, pb::tensor::DataType::Float32 as i32);
        assert_eq!(tensor.shape, vec![4, 5]);
        assert_eq!(tensor.data.len(), 20 * 4);
        let decoded = FixedSizeListArray::try_from(&tensor).unwrap();
        assert_eq!(decoded.values().to_data(), fsl.values().to_data());

        let fsl =
            FixedSizeListArray::try_new_from_values(Float64Array::from(vec![0.0; 20]), 5).unwrap();
        let tensor = pb::Tensor::try_from(&fsl).unwrap();
        assert_eq!(tensor.data_type, pb::tensor::DataType::Float64 as i32);
        assert_eq!(tensor.shape, vec![4, 5]);
        assert_eq!(tensor.data.len(), 20 * 8);
        let decoded = FixedSizeListArray::try_from(&tensor).unwrap();
        assert_eq!(decoded.values().to_data(), fsl.values().to_data());
    }

    #[rstest]
    #[case::too_short(vec![0; 7])]
    #[case::too_long(vec![0; 9])]
    fn test_tensor_to_fsl_rejects_invalid_data_length(#[case] data: Vec<u8>) {
        let tensor = pb::Tensor {
            data_type: pb::tensor::DataType::Uint32 as i32,
            shape: vec![1, 2],
            data,
        };

        let error = FixedSizeListArray::try_from(&tensor).unwrap_err();
        assert!(error.to_string().contains("requires 8 bytes"));
    }

    #[rstest]
    #[case::unknown_data_type(999)]
    #[case::bfloat16(pb::tensor::DataType::Bfloat16 as i32)]
    fn test_tensor_to_fsl_rejects_unsupported_data_type_without_panic(#[case] data_type: i32) {
        let tensor = pb::Tensor {
            data_type,
            shape: vec![1, 2],
            data: vec![0; 4],
        };

        let error = FixedSizeListArray::try_from(&tensor).unwrap_err();
        assert!(
            matches!(error, Error::Index { .. }),
            "expected Error::Index, got {error:?}"
        );
    }

    /// Every shape the AMX-FP16 GEMM cannot serve must keep the centroid index,
    /// because without the GEMM the flat path it would fall back to is ~2.7x
    /// slower than the index. These four are the exact complement of the gate in
    /// `compute_membership_and_dist`.
    #[rstest]
    #[case::not_f16(&DataType::Float32, 10_000, 768, DistanceType::Dot)]
    #[case::not_dot(&DataType::Float16, 10_000, 768, DistanceType::L2)]
    #[case::dim_below_one_k_pass(&DataType::Float16, 10_000, 31, DistanceType::Dot)]
    #[case::k_below_half_a_block(&DataType::Float16, 15, 768, DistanceType::Dot)]
    fn test_flat_amx_assignment_declines_unsupported_shapes(
        #[case] centroid_type: &DataType,
        #[case] num_centroids: usize,
        #[case] dimension: usize,
        #[case] distance_type: DistanceType,
    ) {
        assert!(!prefers_flat_amx_assignment(
            centroid_type,
            num_centroids,
            dimension,
            distance_type
        ));
    }

    /// On a supported shape the decision is exactly "is AMX-FP16 usable here",
    /// which is a property of the build, the CPU and the `LANCE_DISABLE_AMX`
    /// kill switch, so the expectation is derived rather than hardcoded -- the
    /// same assertion has to hold with the switch set, on a machine without AMX,
    /// and in a build whose toolchain could not compile the kernel.
    #[test]
    fn test_flat_amx_assignment_follows_amx_availability() {
        assert_eq!(
            prefers_flat_amx_assignment(&DataType::Float16, 10_000, 768, DistanceType::Dot),
            amx_fp16_available()
        );
    }

    fn mask(fsl: &FixedSizeListArray) -> Vec<bool> {
        is_finite(fsl).values().iter().collect()
    }

    #[test]
    fn test_is_finite_f32() {
        // dim 2: finite, NaN, +inf, -inf.
        let values = Float32Array::from(vec![
            1.0,
            2.0,
            3.0,
            f32::NAN,
            f32::INFINITY,
            4.0,
            5.0,
            f32::NEG_INFINITY,
        ]);
        let fsl = FixedSizeListArray::try_new_from_values(values, 2).unwrap();
        assert_eq!(mask(&fsl), vec![true, false, false, false]);
    }

    #[test]
    fn test_is_finite_f16() {
        let values = Float16Array::from(vec![
            f16::from_f32(1.0),
            f16::from_f32(2.0),
            f16::NAN,
            f16::from_f32(2.0),
            f16::INFINITY,
            f16::from_f32(2.0),
        ]);
        let fsl = FixedSizeListArray::try_new_from_values(values, 2).unwrap();
        assert_eq!(mask(&fsl), vec![true, false, false]);
    }

    #[test]
    fn test_is_finite_f64() {
        let values = Float64Array::from(vec![1.0, 2.0, f64::NAN, 2.0, 3.0, f64::INFINITY]);
        let fsl = FixedSizeListArray::try_new_from_values(values, 2).unwrap();
        assert_eq!(mask(&fsl), vec![true, false, false]);
    }

    #[test]
    fn test_is_finite_row_null() {
        // The second row is null at the list level, so it is not finite
        // whatever the (finite) values under it are.
        let values = Float32Array::from(vec![1.0, 2.0, 3.0, 4.0]);
        let field = Arc::new(Field::new("item", DataType::Float32, true));
        let row_nulls = NullBuffer::from(vec![true, false]);
        let fsl = FixedSizeListArray::try_new(field, 2, Arc::new(values), Some(row_nulls)).unwrap();
        assert_eq!(mask(&fsl), vec![true, false]);
    }

    #[test]
    fn test_is_finite_child_null() {
        // Row 1's second element is null, so the row is not finite although
        // every present value is.
        let values = Float32Array::from(vec![Some(1.0), Some(2.0), Some(3.0), None]);
        let fsl = FixedSizeListArray::try_new_from_values(values, 2).unwrap();
        assert_eq!(mask(&fsl), vec![true, false]);
    }

    #[test]
    fn test_is_finite_non_float_child_checks_nulls_only() {
        let values = UInt8Array::from(vec![Some(1), Some(2), Some(3), None, Some(5), Some(6)]);
        let fsl = FixedSizeListArray::try_new_from_values(values, 2).unwrap();
        assert_eq!(mask(&fsl), vec![true, false, true]);
    }

    #[test]
    fn test_is_finite_sliced() {
        // A slice starts mid-array: rows are indexed from the slice, not the
        // underlying buffer.
        let values = Float32Array::from(vec![f32::NAN, 0.0, 1.0, 2.0, 3.0, 4.0, f32::NAN, 0.0]);
        let fsl = FixedSizeListArray::try_new_from_values(values, 2).unwrap();
        assert_eq!(mask(&fsl), vec![false, true, true, false]);
        assert_eq!(mask(&fsl.slice(1, 2)), vec![true, true]);
        assert_eq!(mask(&fsl.slice(2, 2)), vec![true, false]);
    }

    #[test]
    fn test_is_finite_empty() {
        let values = Float32Array::from(Vec::<f32>::new());
        let fsl = FixedSizeListArray::try_new_from_values(values, 4).unwrap();
        assert!(is_finite(&fsl).is_empty());
    }

    #[test]
    fn test_is_finite_zero_dim() {
        let field = Arc::new(Field::new("item", DataType::Float32, true));
        let fsl = FixedSizeListArray::try_new(
            field.clone(),
            0,
            Arc::new(Float32Array::from(Vec::<f32>::new())),
            None,
        )
        .unwrap();
        assert!(is_finite(&fsl).is_empty());

        let row_nulls = NullBuffer::from(vec![true, false, true]);
        let fsl_with_rows = FixedSizeListArray::try_new(
            field,
            0,
            Arc::new(Float32Array::from(Vec::<f32>::new())),
            Some(row_nulls),
        )
        .unwrap();
        assert_eq!(mask(&fsl_with_rows), vec![true, false, true]);

        let u8_field = Arc::new(Field::new("item", DataType::UInt8, true));
        let u8_fsl = FixedSizeListArray::try_new(
            u8_field,
            0,
            Arc::new(UInt8Array::from(Vec::<u8>::new())),
            Some(NullBuffer::from(vec![false, true])),
        )
        .unwrap();
        assert_eq!(mask(&u8_fsl), vec![false, true]);
    }

    #[test]
    fn test_is_finite_all_valid_null_buffers() {
        let rows = 10;
        let dim = 13;
        let n = rows * dim;
        let all_valid_parent = NullBuffer::new_valid(rows);
        let all_valid_child = NullBuffer::new_valid(n);

        // Float32 with all-valid parent and child NullBuffers.
        let mut data = vec![1.0_f32; n];
        data[3 * dim + 7] = f32::NAN;
        let f32_values = Float32Array::new(data.into(), Some(all_valid_child.clone()));
        let f32_fsl = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            dim as i32,
            Arc::new(f32_values),
            Some(all_valid_parent.clone()),
        )
        .unwrap();
        let mut expected = vec![true; rows];
        expected[3] = false;
        assert_eq!(mask(&f32_fsl), expected);

        // Non-float (UInt8 and Int8) with all-valid NullBuffers.
        let u8_values = UInt8Array::new(vec![1u8; n].into(), Some(all_valid_child.clone()));
        let u8_fsl = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::UInt8, true)),
            dim as i32,
            Arc::new(u8_values),
            Some(all_valid_parent.clone()),
        )
        .unwrap();
        assert_eq!(mask(&u8_fsl), vec![true; rows]);

        let i8_values = Int8Array::new(vec![-1i8; n].into(), Some(all_valid_child));
        let i8_fsl = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Int8, true)),
            dim as i32,
            Arc::new(i8_values),
            Some(all_valid_parent),
        )
        .unwrap();
        assert_eq!(mask(&i8_fsl), vec![true; rows]);
    }

    #[test]
    fn test_is_finite_non_float_parent_nulls_only_sliced() {
        let dim = 13;
        let rows = 8;
        let values = UInt8Array::from(vec![7u8; rows * dim]);
        let row_nulls = NullBuffer::from(vec![true, false, true, true, false, false, true, true]);
        let fsl = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::UInt8, true)),
            dim as i32,
            Arc::new(values),
            Some(row_nulls),
        )
        .unwrap();
        let sliced = fsl.slice(2, 5);
        assert_eq!(mask(&sliced), vec![true, true, false, false, true]);
        assert_eq!(is_finite(&sliced).null_count(), 0);
    }

    #[test]
    fn test_is_finite_child_nulls_unaligned_and_sliced() {
        // Test dims that span partial words, exact bytes, and multiple u64 words.
        for dim in [13usize, 24, 128] {
            let rows = 11;
            let n = rows * dim;
            let mut expected = vec![true; rows];
            let mut child_vals: Vec<Option<f32>> = vec![Some(1.0); n];
            // Put nulls at word boundary edges and mid-row positions.
            for (row, col) in [(0, 0), (2, dim - 1), (5, dim / 2), (9, 0)] {
                child_vals[row * dim + col] = None;
                expected[row] = false;
            }
            // Combine with parent null and non-finite float values.
            let mut parent_valid = vec![true; rows];
            parent_valid[4] = false;
            expected[4] = false;
            child_vals[7 * dim + (dim - 1)] = Some(f32::NEG_INFINITY);
            expected[7] = false;

            let fsl = FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float32, true)),
                dim as i32,
                Arc::new(Float32Array::from(child_vals)),
                Some(NullBuffer::from(parent_valid)),
            )
            .unwrap();
            assert_eq!(mask(&fsl), expected, "full dim={dim}");
            // Non-zero slice offsets exercise non-byte-aligned child bit offsets.
            for (off, len) in [(1, 6), (2, 7), (3, 5)] {
                assert_eq!(
                    mask(&fsl.slice(off, len)),
                    expected[off..off + len].to_vec(),
                    "sliced dim={dim} off={off} len={len}"
                );
            }
        }
    }

    /// Reference bit-by-bit implementation matching pre-fast-path semantics.
    fn is_finite_reference(fsl: &FixedSizeListArray) -> BooleanArray {
        let dim = fsl.value_length() as usize;
        let values = fsl.values();
        let child_nulls = values.nulls();
        let out: Vec<bool> = (0..fsl.len())
            .map(|row| {
                let start = row * dim;
                let nulls_ok = fsl.is_valid(row)
                    && child_nulls.is_none_or(|n| (start..start + dim).all(|i| n.is_valid(i)));
                if !nulls_ok {
                    return false;
                }
                match values.data_type() {
                    DataType::Float16 => values.as_primitive::<Float16Type>().values()
                        [start..start + dim]
                        .iter()
                        .all(|v| v.is_finite()),
                    DataType::Float32 => values.as_primitive::<Float32Type>().values()
                        [start..start + dim]
                        .iter()
                        .all(|v| v.is_finite()),
                    DataType::Float64 => values.as_primitive::<Float64Type>().values()
                        [start..start + dim]
                        .iter()
                        .all(|v| v.is_finite()),
                    _ => true,
                }
            })
            .collect();
        BooleanArray::from(out)
    }

    #[test]
    fn test_is_finite_matches_reference_randomized() {
        let mut rng = SmallRng::seed_from_u64(42);
        for dim in [0usize, 1, 7, 13, 24, 63, 64, 65, 128] {
            let rows = 20;
            let n = rows * dim;
            for (parent_mode, child_mode) in [
                (0, 0), // none / none
                (1, 1), // all-valid nullbuf / all-valid nullbuf
                (2, 0), // sparse parent / none
                (0, 2), // none / sparse child
                (2, 2), // sparse parent / sparse child
            ] {
                let parent_nulls = match parent_mode {
                    0 => None,
                    1 => Some(NullBuffer::new_valid(rows)),
                    _ => Some(NullBuffer::from_iter(
                        (0..rows).map(|_| rng.random_bool(0.85)),
                    )),
                };
                let child_nulls = match child_mode {
                    0 => None,
                    1 => Some(NullBuffer::new_valid(n)),
                    _ => Some(NullBuffer::from_iter((0..n).map(|_| rng.random_bool(0.98)))),
                };

                // Float32
                let f32_data: Vec<f32> = (0..n)
                    .map(|_| match rng.random_range(0..100) {
                        0 => f32::NAN,
                        1 => f32::INFINITY,
                        2 => f32::NEG_INFINITY,
                        _ => rng.random_range(-10.0..10.0),
                    })
                    .collect();
                let f32_fsl = FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    dim as i32,
                    Arc::new(Float32Array::new(f32_data.into(), child_nulls.clone())),
                    parent_nulls.clone(),
                )
                .unwrap();
                assert_eq!(is_finite(&f32_fsl), is_finite_reference(&f32_fsl));
                if f32_fsl.len() >= 14 {
                    assert_eq!(
                        is_finite(&f32_fsl.slice(3, 11)),
                        is_finite_reference(&f32_fsl.slice(3, 11))
                    );
                }

                // Float16
                let f16_data: Vec<f16> = (0..n)
                    .map(|_| match rng.random_range(0..100) {
                        0 => f16::NAN,
                        1 => f16::INFINITY,
                        _ => f16::from_f32(1.0),
                    })
                    .collect();
                let f16_fsl = FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::Float16, true)),
                    dim as i32,
                    Arc::new(Float16Array::new(f16_data.into(), child_nulls.clone())),
                    parent_nulls.clone(),
                )
                .unwrap();
                assert_eq!(is_finite(&f16_fsl), is_finite_reference(&f16_fsl));

                // Float64
                let f64_data: Vec<f64> = (0..n)
                    .map(|_| match rng.random_range(0..100) {
                        0 => f64::NAN,
                        1 => f64::NEG_INFINITY,
                        _ => 2.0,
                    })
                    .collect();
                let f64_fsl = FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::Float64, true)),
                    dim as i32,
                    Arc::new(Float64Array::new(f64_data.into(), child_nulls.clone())),
                    parent_nulls.clone(),
                )
                .unwrap();
                assert_eq!(is_finite(&f64_fsl), is_finite_reference(&f64_fsl));

                // UInt8
                let u8_fsl = FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::UInt8, true)),
                    dim as i32,
                    Arc::new(UInt8Array::new(vec![1u8; n].into(), child_nulls)),
                    parent_nulls,
                )
                .unwrap();
                assert_eq!(is_finite(&u8_fsl), is_finite_reference(&u8_fsl));
                if u8_fsl.len() >= 14 {
                    assert_eq!(
                        is_finite(&u8_fsl.slice(3, 11)),
                        is_finite_reference(&u8_fsl.slice(3, 11))
                    );
                }
            }
        }
    }

    #[test]
    fn test_is_finite_across_parallel_jobs() {
        // 1 KiB rows, so a rayon job covers 1024 rows and this array splits
        // into ten. Bad rows sit on job edges and are scattered between them.
        const DIM: usize = 256;
        const ROWS: usize = 10_240;
        let rows_per_job = IS_FINITE_JOB_BYTES / (DIM * size_of::<f32>());
        assert_eq!(rows_per_job, 1024);

        let mut data = vec![0.0_f32; ROWS * DIM];
        let mut expected = vec![true; ROWS];
        let bad_rows = (0..ROWS)
            .step_by(997)
            .chain([0, 1023, 1024, 2047, 2048, ROWS - 1]);
        for row in bad_rows {
            // Alternate where in the row the bad value sits.
            let col = if row % 2 == 0 { 0 } else { DIM - 1 };
            data[row * DIM + col] = if row % 3 == 0 {
                f32::NAN
            } else {
                f32::INFINITY
            };
            expected[row] = false;
        }
        let fsl =
            FixedSizeListArray::try_new_from_values(Float32Array::from(data), DIM as i32).unwrap();
        assert_eq!(mask(&fsl), expected);
    }

    /// The previous per-row-slicing implementation, kept for comparison.
    fn is_finite_baseline(fsl: &FixedSizeListArray) -> BooleanArray {
        let v = fsl
            .iter()
            .map(|v| match v {
                Some(v) => match v.data_type() {
                    DataType::Float32 => {
                        let v = v.as_primitive::<Float32Type>();
                        Array::null_count(v) == 0 && v.values().iter().all(|v| v.is_finite())
                    }
                    _ => Array::null_count(&v) == 0,
                },
                None => false,
            })
            .collect::<Vec<_>>();
        BooleanArray::from(v)
    }

    /// `cargo test -p lance-index --release is_finite_bench -- --ignored --nocapture`
    #[test]
    #[ignore]
    #[allow(clippy::print_stdout)]
    fn bench_is_finite() {
        let (rows, dim) = (1_000_000usize, 2048usize);
        let values: Vec<f32> = (0..rows * dim).map(|i| (i % 1000) as f32).collect();
        let fsl = FixedSizeListArray::try_new_from_values(Float32Array::from(values), dim as i32)
            .unwrap();
        for _ in 0..3 {
            let t = Instant::now();
            let a = is_finite_baseline(&fsl);
            let base = t.elapsed();
            let t = Instant::now();
            let b = is_finite(&fsl);
            let new = t.elapsed();
            assert_eq!(a, b);
            println!(
                "{rows}x{dim}: baseline {base:?}, flat {new:?} ({} rayon threads)",
                rayon::current_num_threads()
            );
        }
    }
}
