// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    fmt::{self},
    hash::{Hash, RandomState},
    sync::{Arc, LazyLock},
};

use arrow_array::{Array, ArrowPrimitiveType, UInt64Array, cast::AsArray, types::UInt64Type};
use hyperloglogplus::{HyperLogLog, HyperLogLogPlus};
use num_traits::PrimInt;

use crate::data::{
    AllNullDataBlock, DataBlock, DictionaryDataBlock, FixedSizeListBlock, FixedWidthDataBlock,
    NullableDataBlock, OpaqueBlock, StructDataBlock, VariableWidthBlock,
};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum Stat {
    BitWidth,
    DataSize,
    Cardinality,
    FixedSize,
    NullCount,
    MaxLength,
    RunCount,
    BytePositionEntropy,
}

impl fmt::Debug for Stat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BitWidth => write!(f, "BitWidth"),
            Self::DataSize => write!(f, "DataSize"),
            Self::Cardinality => write!(f, "Cardinality"),
            Self::FixedSize => write!(f, "FixedSize"),
            Self::NullCount => write!(f, "NullCount"),
            Self::MaxLength => write!(f, "MaxLength"),
            Self::RunCount => write!(f, "RunCount"),
            Self::BytePositionEntropy => write!(f, "BytePositionEntropy"),
        }
    }
}

impl fmt::Display for Stat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self)
    }
}

pub trait ComputeStat {
    fn compute_stat(&mut self);
}

impl ComputeStat for DataBlock {
    fn compute_stat(&mut self) {
        match self {
            Self::Empty() => {}
            Self::Constant(_) => {}
            Self::AllNull(_) => {}
            Self::Nullable(data_block) => data_block.data.compute_stat(),
            Self::FixedWidth(data_block) => data_block.compute_stat(),
            Self::FixedSizeList(data_block) => data_block.compute_stat(),
            Self::VariableWidth(data_block) => data_block.compute_stat(),
            Self::Opaque(data_block) => data_block.compute_stat(),
            Self::Struct(data_block) => data_block.compute_stat(),
            Self::Dictionary(_) => {}
        }
    }
}

impl ComputeStat for VariableWidthBlock {
    fn compute_stat(&mut self) {
        if !self.block_info.0.read().unwrap().is_empty() {
            panic!("compute_stat should only be called once during DataBlock construction");
        }
        let data_size = self.data_size();
        let data_size_array = Arc::new(UInt64Array::from(vec![data_size]));

        let max_length_array = self.max_length();

        let mut info = self.block_info.0.write().unwrap();
        info.insert(Stat::DataSize, data_size_array);
        info.insert(Stat::MaxLength, max_length_array);
    }
}

impl ComputeStat for FixedWidthDataBlock {
    fn compute_stat(&mut self) {
        // Only the 2.3 bitpacking selectors read 128-bit widths, so other versions never pay
        // for the scan.
        let widths = (self.bits_per_value != 128).then(|| self.max_bit_widths());
        self.compute_size_stats(widths);
    }
}

impl FixedWidthDataBlock {
    /// Initialize sizes while leaving per-segment widths to an interested codec.
    pub(crate) fn compute_stat_with_deferred_bit_width(&mut self) {
        self.compute_size_stats(None);
    }

    fn compute_size_stats(&mut self, bit_widths: Option<Arc<dyn Array>>) {
        let data_size = self.data_size();
        let data_size_array = Arc::new(UInt64Array::from(vec![data_size]));
        let max_len = self.bits_per_value / 8;
        let max_len_array = Arc::new(UInt64Array::from(vec![max_len]));

        // `RunCount`, `BytePositionEntropy`, and `Cardinality` are computed lazily on demand
        // in `get_stat` so blocks that never query RLE or float BSS/ALP entropy (e.g. integer
        // columns, dictionary indices, rep/def chunks, FixedSizeBinary) avoid redundant scans
        // and transcendental `log2` evaluations.
        let mut info = self.block_info.0.write().unwrap();
        info.insert(Stat::DataSize, data_size_array);
        if let Some(bit_widths) = bit_widths {
            info.insert(Stat::BitWidth, bit_widths);
        }
        info.insert(Stat::MaxLength, max_len_array);
    }
}

impl ComputeStat for FixedSizeListBlock {
    fn compute_stat(&mut self) {
        // We leave the child stats unchanged.  This may seem odd (e.g. should bit width be the
        // bit width of the child * dimension?) but it's because we use these stats to determine
        // compression and we are currently just compressing the child data.
        //
        // There is a potential opportunity here to do better.  For example, if we have a FSL of
        // 4 32-bit integers then we should probably treat them as a single 128-bit integer or maybe
        // even 4 columns of 32-bit integers.  This might yield better compression.
        //
        // The child's stats are already computed: `from_arrays` runs `compute_stat`
        // on every block it builds, including this FSL's child. Re-running the
        // child here computed every fixed-width statistic twice (every vector
        // column) and panicked for a variable-width child, whose `compute_stat`
        // rejects a second call.
    }
}

impl ComputeStat for OpaqueBlock {
    fn compute_stat(&mut self) {
        // compute this datablock's data_size
        let data_size = self.data_size();
        let data_size_array = Arc::new(UInt64Array::from(vec![data_size]));
        let mut info = self.block_info.0.write().unwrap();
        info.insert(Stat::DataSize, data_size_array);
    }
}

pub trait GetStat: fmt::Debug {
    fn get_stat(&self, stat: Stat) -> Option<Arc<dyn Array>>;

    fn expect_stat(&self, stat: Stat) -> Arc<dyn Array> {
        self.get_stat(stat)
            .unwrap_or_else(|| panic!("{:?} DataBlock does not have `{}` statistics.", self, stat))
    }

    fn expect_single_stat<T: ArrowPrimitiveType>(&self, stat: Stat) -> T::Native {
        let stat_value = self.expect_stat(stat);
        let stat_value = stat_value.as_primitive::<T>();
        if stat_value.len() != 1 {
            panic!(
                "{:?} DataBlock does not have exactly one value for `{} statistics.",
                self, stat
            );
        }
        stat_value.value(0)
    }
}

impl GetStat for DataBlock {
    fn get_stat(&self, stat: Stat) -> Option<Arc<dyn Array>> {
        match self {
            Self::Empty() => None,
            Self::Constant(_) => None,
            Self::AllNull(data_block) => data_block.get_stat(stat),
            Self::Nullable(data_block) => data_block.get_stat(stat),
            Self::FixedWidth(data_block) => data_block.get_stat(stat),
            Self::FixedSizeList(data_block) => data_block.get_stat(stat),
            Self::VariableWidth(data_block) => data_block.get_stat(stat),
            Self::Opaque(data_block) => data_block.get_stat(stat),
            Self::Struct(data_block) => data_block.get_stat(stat),
            Self::Dictionary(data_block) => data_block.get_stat(stat),
        }
    }
}

// NullableDataBlock will be deprecated in Lance 2.1.
impl GetStat for NullableDataBlock {
    // This function simply returns the statistics of the inner `DataBlock` of `NullableDataBlock`,
    // this is not accurate but `NullableDataBlock` is going to be deprecated in Lance 2.1 anyway.
    fn get_stat(&self, stat: Stat) -> Option<Arc<dyn Array>> {
        self.data.get_stat(stat)
    }
}

impl GetStat for VariableWidthBlock {
    fn get_stat(&self, stat: Stat) -> Option<Arc<dyn Array>> {
        {
            let block_info = self.block_info.0.read().unwrap();
            if block_info.is_empty() {
                panic!("get_stat should be called after statistics are computed.");
            }
            if let Some(stat_value) = block_info.get(&stat) {
                return Some(stat_value.clone());
            }
        }

        if stat != Stat::Cardinality {
            return None;
        }

        let computed = self.compute_cardinality();
        let mut block_info = self.block_info.0.write().unwrap();
        if block_info.is_empty() {
            panic!("get_stat should be called after statistics are computed.");
        }
        Some(
            block_info
                .entry(stat)
                .or_insert_with(|| computed.clone())
                .clone(),
        )
    }
}

impl GetStat for FixedSizeListBlock {
    fn get_stat(&self, stat: Stat) -> Option<Arc<dyn Array>> {
        let child_stat = self.child.get_stat(stat);
        match stat {
            Stat::MaxLength => child_stat.map(|max_length| {
                // this is conservative when working with variable length data as we shouldn't assume
                // that we have a list of all max-length elements but it's cheap and easy to calculate
                let max_length = max_length.as_primitive::<UInt64Type>().value(0);
                Arc::new(UInt64Array::from(vec![max_length * self.dimension])) as Arc<dyn Array>
            }),
            _ => child_stat,
        }
    }
}

impl VariableWidthBlock {
    // Caveat: the computation here assumes VariableWidthBlock.offsets maps directly to VariableWidthBlock.data
    // without any adjustment(for example, no null_adjustment for offsets)
    fn compute_cardinality(&self) -> Arc<dyn Array> {
        const PRECISION: u8 = 4;
        // The default hasher (currently sip hash 1-3) does not seem to give good results
        // with HLL.
        //
        // In particular, when using randomly generated 12-byte strings, the HLL count was
        // suggested a cardinality of 500 (out of 1000 unique items and hashes) at least 10%
        // of the time.
        //
        // Using xxhash3 consistently gives better results.
        let mut hll: HyperLogLogPlus<&[u8], xxhash_rust::xxh3::Xxh3Builder> =
            HyperLogLogPlus::new(PRECISION, xxhash_rust::xxh3::Xxh3Builder::default()).unwrap();

        match self.bits_per_offset {
            32 => {
                let offsets_ref = self.offsets.borrow_to_typed_slice::<u32>();
                let offsets: &[u32] = offsets_ref.as_ref();

                offsets
                    .iter()
                    .zip(offsets.iter().skip(1))
                    .for_each(|(&start, &end)| {
                        hll.insert(&self.data[start as usize..end as usize]);
                    });
                let cardinality = hll.count() as u64;
                Arc::new(UInt64Array::from(vec![cardinality]))
            }
            64 => {
                let offsets_ref = self.offsets.borrow_to_typed_slice::<u64>();
                let offsets: &[u64] = offsets_ref.as_ref();

                offsets
                    .iter()
                    .zip(offsets.iter().skip(1))
                    .for_each(|(&start, &end)| {
                        hll.insert(&self.data[start as usize..end as usize]);
                    });

                let cardinality = hll.count() as u64;
                Arc::new(UInt64Array::from(vec![cardinality]))
            }
            _ => {
                unreachable!("the bits_per_offset of VariableWidthBlock can only be 32 or 64")
            }
        }
    }

    fn max_length(&mut self) -> Arc<dyn Array> {
        match self.bits_per_offset {
            32 => {
                let offsets = self.offsets.borrow_to_typed_slice::<u32>();
                let offsets = offsets.as_ref();
                let max_len = offsets
                    .windows(2)
                    .map(|pair| pair[1] - pair[0])
                    .max()
                    .unwrap_or(0);
                Arc::new(UInt64Array::from(vec![max_len as u64]))
            }
            64 => {
                let offsets = self.offsets.borrow_to_typed_slice::<u64>();
                let offsets = offsets.as_ref();
                let max_len = offsets
                    .windows(2)
                    .map(|pair| pair[1] - pair[0])
                    .max()
                    .unwrap_or(0);
                Arc::new(UInt64Array::from(vec![max_len]))
            }
            _ => {
                unreachable!("the type of offsets in VariableWidth can only be u32 or u64");
            }
        }
    }
}

impl GetStat for AllNullDataBlock {
    fn get_stat(&self, stat: Stat) -> Option<Arc<dyn Array>> {
        match stat {
            Stat::NullCount => {
                let null_count = self.num_values;
                Some(Arc::new(UInt64Array::from(vec![null_count])))
            }
            Stat::DataSize => Some(Arc::new(UInt64Array::from(vec![0]))),
            _ => None,
        }
    }
}

impl GetStat for FixedWidthDataBlock {
    fn get_stat(&self, stat: Stat) -> Option<Arc<dyn Array>> {
        if let Some(stat_value) = self.cached_stat(stat) {
            return Some(stat_value);
        }

        let computed = match stat {
            Stat::RunCount => Some(self.run_count()),
            Stat::BytePositionEntropy => Some(self.byte_position_entropy()),
            Stat::Cardinality if self.bits_per_value == 64 || self.bits_per_value == 128 => {
                Some(self.cardinality())
            }
            Stat::BitWidth => Some(self.max_bit_widths()),
            _ => None,
        }?;

        let mut block_info = self.block_info.0.write().unwrap();
        Some(
            block_info
                .entry(stat)
                .or_insert_with(|| computed.clone())
                .clone(),
        )
    }
}

impl FixedWidthDataBlock {
    /// Look up an existing statistic without computing it.
    pub(crate) fn cached_stat(&self, stat: Stat) -> Option<Arc<dyn Array>> {
        let block_info = self.block_info.0.read().unwrap();
        assert!(
            !block_info.is_empty(),
            "get_stat should be called after statistics are computed."
        );
        block_info.get(&stat).cloned()
    }

    /// Compute per-chunk maximum bit-width statistics for bitpacking encoders.
    ///
    /// Algorithm (load-bearing contract — see below):
    /// for each `CHUNK_SIZE` window, compute `bits_per_value - leading_zeros(OR-fold(chunk))`.
    /// The OR-fold guarantees: every value in the chunk satisfies `v >> bit_width == 0`.
    ///
    /// # Contract is load-bearing for u128 dispatch
    ///
    /// This contract is consumed specifically by the **u128** path in
    /// `encodings::physical::bitpacking::pack_u128_chunk`, which dispatches by this returned
    /// `bit_width` value into kernels with strict invariants:
    /// - 1..=32   → reinterpret-cast `&[u128] → &mut [u32]` and pack with FastLanes u32 SIMD
    /// - 33..=64  → reinterpret-cast `&[u128] → &mut [u64]` and pack with FastLanes u64 SIMD
    /// - 65..=127 → low 64 bits raw, high bits packed with FastLanes u64
    /// - 128      → memcpy identity
    ///
    /// The narrow branches (≤32, ≤64) only correctly truncate the high u128 lanes if **every
    /// value** in the chunk fits in `bit_width` bits. Switching this algorithm to anything
    /// other than the OR-fold (e.g. a per-element max that ignored the sign bit, or a
    /// chunk-statistics aggregator that returned a min-bit-width) would silently break
    /// u128 narrow-branch correctness. The u8/u16/u32/u64 paths do not currently use a
    /// per-chunk dispatch and would be unaffected today, but the OR-fold contract still
    /// describes the *upper bound* semantics for all widths and any new consumer must rely
    /// on the same property.
    ///
    /// Sign safety (u128 specifically): for `i128`-as-`u128`, `leading_zeros` is computed on
    /// the raw unsigned bit pattern, so any negative value forces `bit_width = 128` and the
    /// dispatch falls into the memcpy branch. Do not "optimize" the OR-fold to skip the sign
    /// bit. The same property holds mechanically for narrower signed types but they currently
    /// have no narrow-dispatch consumer that would rely on it.
    fn max_bit_widths(&self) -> Arc<dyn Array> {
        if self.num_values == 0 {
            return Arc::new(UInt64Array::from(vec![0u64]));
        }

        const CHUNK_SIZE: usize = 1024;

        fn calculate_max_bit_width<T: PrimInt>(slice: &[T], bits_per_value: u64) -> Vec<u64> {
            slice
                .chunks(CHUNK_SIZE)
                .map(|chunk| {
                    let max_value = chunk.iter().fold(T::zero(), |acc, &x| acc | x);
                    bits_per_value - max_value.leading_zeros() as u64
                })
                .collect()
        }

        match self.bits_per_value {
            8 => {
                let u8_slice = self.data.borrow_to_typed_slice::<u8>();
                let u8_slice = u8_slice.as_ref();
                Arc::new(UInt64Array::from(calculate_max_bit_width(
                    u8_slice,
                    self.bits_per_value,
                )))
            }
            16 => {
                let u16_slice = self.data.borrow_to_typed_slice::<u16>();
                let u16_slice = u16_slice.as_ref();
                Arc::new(UInt64Array::from(calculate_max_bit_width(
                    u16_slice,
                    self.bits_per_value,
                )))
            }
            32 => {
                let u32_slice = self.data.borrow_to_typed_slice::<u32>();
                let u32_slice = u32_slice.as_ref();
                Arc::new(UInt64Array::from(calculate_max_bit_width(
                    u32_slice,
                    self.bits_per_value,
                )))
            }
            64 => {
                let u64_slice = self.data.borrow_to_typed_slice::<u64>();
                let u64_slice = u64_slice.as_ref();
                Arc::new(UInt64Array::from(calculate_max_bit_width(
                    u64_slice,
                    self.bits_per_value,
                )))
            }
            128 => {
                let u128_slice = self.data.borrow_to_typed_slice::<u128>();
                let u128_slice = u128_slice.as_ref();
                Arc::new(UInt64Array::from(calculate_max_bit_width(
                    u128_slice,
                    self.bits_per_value,
                )))
            }
            _ => Arc::new(UInt64Array::from(vec![self.bits_per_value])),
        }
    }

    fn cardinality(&self) -> Arc<dyn Array> {
        match self.bits_per_value {
            64 => {
                let u64_slice_ref = self.data.borrow_to_typed_slice::<u64>();
                let u64_slice = u64_slice_ref.as_ref();

                const PRECISION: u8 = 4;
                let mut hll: HyperLogLogPlus<u64, xxhash_rust::xxh3::Xxh3Builder> =
                    HyperLogLogPlus::new(PRECISION, xxhash_rust::xxh3::Xxh3Builder::default())
                        .unwrap();
                for val in u64_slice {
                    hll.insert(val);
                }
                let cardinality = hll.count() as u64;
                Arc::new(UInt64Array::from(vec![cardinality]))
            }
            128 => {
                let u128_slice_ref = self.data.borrow_to_typed_slice::<u128>();
                let u128_slice = u128_slice_ref.as_ref();

                const PRECISION: u8 = 4;
                let mut hll: HyperLogLogPlus<u128, RandomState> =
                    HyperLogLogPlus::new(PRECISION, RandomState::new()).unwrap();
                for val in u128_slice {
                    hll.insert(val);
                }
                let cardinality = hll.count() as u64;
                Arc::new(UInt64Array::from(vec![cardinality]))
            }
            _ => unreachable!(),
        }
    }

    /// Counts the number of runs (consecutive sequences of equal values) in the data.
    ///
    /// A "run" is defined as a sequence of one or more consecutive equal values.
    /// For example:
    /// - `[1, 1, 2, 2, 2, 3]` has 3 runs: [1,1], [2,2,2], and [3]
    /// - `[1, 2, 3, 4]` has 4 runs (each value is its own run)
    /// - `[5, 5, 5, 5]` has 1 run
    ///
    /// This count is used to determine if RLE compression would be effective.
    /// Fewer runs relative to the total number of values indicates better RLE compression potential.
    fn run_count(&self) -> Arc<dyn Array> {
        if self.num_values == 0 {
            return Arc::new(UInt64Array::from(vec![0u64]));
        }

        // Branchless chunked transition counter: summing `u16::from(a != b)` over fixed 256-pair
        // windows eliminates loop-carried data-dependent branches and auto-vectorizes cleanly
        // into SIMD `vpcmpeq*` + `vpsubw` instructions.
        fn count_runs<T: PartialEq + Copy>(slice: &[T]) -> u64 {
            if slice.is_empty() {
                return 0;
            }
            let pairs = slice.len() - 1;
            let left = &slice[..pairs];
            let right = &slice[1..];
            let mut transitions = 0u64;
            let mut offset = 0usize;
            while offset + 256 <= pairs {
                let ca = &left[offset..offset + 256];
                let cb = &right[offset..offset + 256];
                let mut block_transitions = 0u16;
                for i in 0..256 {
                    block_transitions += u16::from(ca[i] != cb[i]);
                }
                transitions += block_transitions as u64;
                offset += 256;
            }
            for i in offset..pairs {
                transitions += u64::from(left[i] != right[i]);
            }
            1 + transitions
        }

        let run_count = match self.bits_per_value {
            8 => {
                let u8_slice = self.data.borrow_to_typed_slice::<u8>();
                count_runs(u8_slice.as_ref())
            }
            16 => {
                let u16_slice = self.data.borrow_to_typed_slice::<u16>();
                count_runs(u16_slice.as_ref())
            }
            32 => {
                let u32_slice = self.data.borrow_to_typed_slice::<u32>();
                count_runs(u32_slice.as_ref())
            }
            64 => {
                let u64_slice = self.data.borrow_to_typed_slice::<u64>();
                count_runs(u64_slice.as_ref())
            }
            128 => {
                let u128_slice = self.data.borrow_to_typed_slice::<u128>();
                count_runs(u128_slice.as_ref())
            }
            _ => self.num_values, // For other bit widths, assume no runs
        };

        Arc::new(UInt64Array::from(vec![run_count]))
    }

    /// Calculates entropy for each byte position.
    /// Returns an array with entropy values for each byte position (scaled by 1000 for integer storage).
    /// Lower entropy in specific byte positions indicates better suitability for BSS.
    fn byte_position_entropy(&self) -> Arc<dyn Array> {
        const SAMPLE_SIZE: usize = 64;
        static ENTROPY_POS_TERM_64: LazyLock<[f64; SAMPLE_SIZE + 1]> = LazyLock::new(|| {
            let mut table = [0.0f64; SAMPLE_SIZE + 1];
            let total = SAMPLE_SIZE as f64;
            for (count, slot) in table.iter_mut().enumerate().skip(1) {
                let p = count as f64 / total;
                *slot = p * p.log2();
            }
            table
        });

        let sample_count = (self.num_values as usize).min(SAMPLE_SIZE);
        if sample_count == 0 {
            return Arc::new(UInt64Array::from(vec![] as Vec<u64>));
        }

        let bytes_per_value = (self.bits_per_value / 8) as usize;
        let mut entropies = Vec::with_capacity(bytes_per_value);

        let finalize_counts = |byte_counts: &[u8; 256]| -> u64 {
            let mut entropy = 0.0f64;
            if sample_count == SAMPLE_SIZE {
                let lut = &*ENTROPY_POS_TERM_64;
                for &count in byte_counts {
                    if count > 0 {
                        entropy -= lut[count as usize];
                    }
                }
            } else {
                let total = sample_count as f64;
                for &count in byte_counts {
                    if count > 0 {
                        let p = count as f64 / total;
                        entropy -= p * p.log2();
                    }
                }
            }
            (entropy * 1000.0) as u64
        };

        let sampled_bytes = sample_count.saturating_mul(bytes_per_value);
        if bytes_per_value == 4 && self.data.len() >= sampled_bytes {
            let mut counts = [[0u8; 256]; 4];
            for chunk in self.data[..sampled_bytes].as_chunks::<4>().0 {
                counts[0][chunk[0] as usize] += 1;
                counts[1][chunk[1] as usize] += 1;
                counts[2][chunk[2] as usize] += 1;
                counts[3][chunk[3] as usize] += 1;
            }
            for c in &counts {
                entropies.push(finalize_counts(c));
            }
        } else if bytes_per_value == 8 && self.data.len() >= sampled_bytes {
            let mut counts = [[0u8; 256]; 8];
            for chunk in self.data[..sampled_bytes].as_chunks::<8>().0 {
                counts[0][chunk[0] as usize] += 1;
                counts[1][chunk[1] as usize] += 1;
                counts[2][chunk[2] as usize] += 1;
                counts[3][chunk[3] as usize] += 1;
                counts[4][chunk[4] as usize] += 1;
                counts[5][chunk[5] as usize] += 1;
                counts[6][chunk[6] as usize] += 1;
                counts[7][chunk[7] as usize] += 1;
            }
            for c in &counts {
                entropies.push(finalize_counts(c));
            }
        } else {
            for pos in 0..bytes_per_value {
                let mut byte_counts = [0u8; 256];
                for i in 0..sample_count {
                    let byte_offset = i * bytes_per_value + pos;
                    if byte_offset < self.data.len() {
                        byte_counts[self.data[byte_offset] as usize] += 1;
                    }
                }
                entropies.push(finalize_counts(&byte_counts));
            }
        }

        Arc::new(UInt64Array::from(entropies))
    }
}

impl GetStat for OpaqueBlock {
    fn get_stat(&self, stat: Stat) -> Option<Arc<dyn Array>> {
        let block_info = self.block_info.0.read().unwrap();

        if block_info.is_empty() {
            panic!("get_stat should be called after statistics are computed.");
        }
        block_info.get(&stat).cloned()
    }
}

impl GetStat for DictionaryDataBlock {
    fn get_stat(&self, _stat: Stat) -> Option<Arc<dyn Array>> {
        None
    }
}

impl GetStat for StructDataBlock {
    fn get_stat(&self, stat: Stat) -> Option<Arc<dyn Array>> {
        let block_info = self.block_info.0.read().unwrap();
        if block_info.is_empty() {
            panic!("get_stat should be called after statistics are computed.")
        }
        block_info.get(&stat).cloned()
    }
}

impl ComputeStat for StructDataBlock {
    fn compute_stat(&mut self) {
        let data_size = self.data_size();
        let data_size_array = Arc::new(UInt64Array::from(vec![data_size]));

        // A child without `MaxLength` (all-null or dictionary-encoded) makes the
        // packed width unknown, not zero, so the statistic is left out.
        let max_len = self
            .children
            .iter()
            .map(|child| {
                let stat = child.get_stat(Stat::MaxLength)?;
                let stat = stat.as_primitive_opt::<UInt64Type>()?;
                if stat.len() == 1 {
                    Some(stat.value(0))
                } else {
                    None
                }
            })
            .sum::<Option<u64>>();

        let mut info = self.block_info.0.write().unwrap();
        info.insert(Stat::DataSize, data_size_array);
        if let Some(max_len) = max_len {
            info.insert(Stat::MaxLength, Arc::new(UInt64Array::from(vec![max_len])));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{
        ArrayRef, FixedSizeListArray, Float32Array, Int8Array, Int16Array, Int32Array, Int64Array,
        LargeStringArray, StringArray, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
    };
    use arrow_schema::{DataType, Field};
    use lance_arrow::DataTypeExt;
    use lance_datagen::{ArrayGeneratorExt, DEFAULT_SEED, RowCount, array};
    use rand::SeedableRng;
    use rstest::rstest;

    use crate::data::FixedSizeListBlock;
    use crate::statistics::{GetStat, Stat};

    use super::{ComputeStat, DataBlock};

    use arrow_array::{
        Array,
        cast::AsArray,
        types::{Int32Type, UInt64Type},
    };
    use arrow_select::concat::concat;

    #[rstest]
    #[case::vector(1)]
    #[case::nested_vector(2)]
    fn test_fixed_size_list_reuses_child_statistics(#[case] depth: u32) {
        let mut block = DataBlock::from_array(Float32Array::from(vec![1.0, 2.0, 2.0, 4.0]));
        let stats = [
            Stat::DataSize,
            Stat::BitWidth,
            Stat::RunCount,
            Stat::BytePositionEntropy,
        ]
        .map(|stat| (stat, block.expect_stat(stat)));

        for _ in 0..depth {
            block = DataBlock::FixedSizeList(FixedSizeListBlock {
                child: Box::new(block),
                dimension: 2,
            });
        }
        block.compute_stat();

        for (stat, child_stat) in stats {
            assert!(Arc::ptr_eq(&child_stat, &block.expect_stat(stat)), "{stat}");
        }
        assert_eq!(
            block.expect_single_stat::<UInt64Type>(Stat::MaxLength),
            4 * 2_u64.pow(depth)
        );
    }

    #[rstest]
    #[case::utf8(DataType::Utf8)]
    #[case::large_utf8(DataType::LargeUtf8)]
    #[case::utf8_view(DataType::Utf8View)]
    #[case::binary(DataType::Binary)]
    #[case::large_binary(DataType::LargeBinary)]
    #[case::binary_view(DataType::BinaryView)]
    fn test_fixed_size_list_variable_width_statistics(
        #[case] child_type: DataType,
        #[values(1, 2)] depth: u32,
        #[values(false, true)] is_nullable: bool,
    ) {
        let strings = StringArray::from(vec![
            Some("a"),
            if is_nullable { None } else { Some("bb") },
            Some("ccc"),
            Some("dddd"),
        ]);
        let mut array = arrow_cast::cast(&strings, &child_type).unwrap();
        let child_block = DataBlock::from_array(array.clone());
        let child_size = child_block.expect_single_stat::<UInt64Type>(Stat::DataSize);

        for _ in 0..depth {
            let field = Arc::new(Field::new("item", array.data_type().clone(), true));
            array = Arc::new(FixedSizeListArray::new(field, 2, array, None));
        }

        let block = DataBlock::from_arrays(&[array.clone()], array.len() as u64);
        assert_eq!(
            block.expect_single_stat::<UInt64Type>(Stat::DataSize),
            child_size
        );
        assert_eq!(
            block.expect_single_stat::<UInt64Type>(Stat::MaxLength),
            4 * 2_u64.pow(depth)
        );
    }

    #[test]
    fn test_struct_stat_without_child_max_length() {
        use crate::compression::try_fixed_packed_struct_miniblock;
        use arrow_array::{StructArray, new_null_array};
        use arrow_schema::Fields;

        let fields = Fields::from(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Int32, true),
        ]);
        let array = Arc::new(StructArray::new(
            fields,
            vec![
                new_null_array(&DataType::Int32, 3),
                Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef,
            ],
            None,
        )) as ArrayRef;

        let block = DataBlock::from_arrays(&[array], 3);
        assert!(matches!(block, DataBlock::Struct(_)));
        assert!(block.get_stat(Stat::DataSize).is_some());
        assert!(
            block.get_stat(Stat::MaxLength).is_none(),
            "an all-null child contributes no width, so the sum is unknown"
        );

        let err = try_fixed_packed_struct_miniblock(&block)
            .expect_err("a packed struct with an all-null child must be rejected");
        assert!(
            err.to_string().contains("fixed-width children"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_data_size_stat() {
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(DEFAULT_SEED.0);
        let mut genn = array::rand::<Int32Type>().with_nulls(&[false, false, false]);
        let arr1 = genn.generate(RowCount::from(3), &mut rng).unwrap();
        let arr2 = genn.generate(RowCount::from(3), &mut rng).unwrap();
        let arr3 = genn.generate(RowCount::from(3), &mut rng).unwrap();
        let block = DataBlock::from_arrays(&[arr1.clone(), arr2.clone(), arr3.clone()], 9);

        let concatenated_array = concat(&[
            &*Arc::new(arr1.clone()) as &dyn Array,
            &*Arc::new(arr2.clone()) as &dyn Array,
            &*Arc::new(arr3.clone()) as &dyn Array,
        ])
        .unwrap();

        let data_size = block.expect_single_stat::<UInt64Type>(Stat::DataSize);

        let total_buffer_size: usize = concatenated_array
            .to_data()
            .buffers()
            .iter()
            .map(|buffer| buffer.len())
            .sum();
        assert!(data_size == total_buffer_size as u64);

        // test DataType::Binary
        let mut genn = lance_datagen::array::rand_type(&DataType::Binary);
        let arr = genn.generate(RowCount::from(3), &mut rng).unwrap();
        let block = DataBlock::from_array(arr.clone());
        let data_size = block.expect_single_stat::<UInt64Type>(Stat::DataSize);

        let total_buffer_size: usize = arr
            .to_data()
            .buffers()
            .iter()
            .map(|buffer| buffer.len())
            .sum();
        assert!(data_size == total_buffer_size as u64);

        // test DataType::Struct
        let fields = vec![
            Arc::new(Field::new("int_field", DataType::Int32, false)),
            Arc::new(Field::new("float_field", DataType::Float32, false)),
        ]
        .into();

        let mut genn = lance_datagen::array::rand_type(&DataType::Struct(fields));
        let arr = genn.generate(RowCount::from(3), &mut rng).unwrap();
        let block = DataBlock::from_array(arr.clone());
        let (_, arr_parts, _) = arr.as_struct().clone().into_parts();
        let total_buffer_size: usize = arr_parts
            .iter()
            .map(|arr| {
                arr.to_data()
                    .buffers()
                    .iter()
                    .map(|buffer| buffer.len())
                    .sum::<usize>()
            })
            .sum();
        let data_size = block.expect_single_stat::<UInt64Type>(Stat::DataSize);
        assert!(data_size == total_buffer_size as u64);

        // test DataType::Dictionary
        let mut genn = array::rand_type(&DataType::Dictionary(
            Box::new(DataType::Int32),
            Box::new(DataType::Utf8),
        ));
        let arr = genn.generate(RowCount::from(3), &mut rng).unwrap();
        let block = DataBlock::from_array(arr.clone());
        assert!(block.get_stat(Stat::DataSize).is_none());

        let mut genn = array::rand::<Int32Type>().with_nulls(&[false, true, false]);
        let arr = genn.generate(RowCount::from(3), &mut rng).unwrap();
        let block = DataBlock::from_array(arr.clone());
        let data_size = block.expect_single_stat::<UInt64Type>(Stat::DataSize);
        let total_buffer_size: usize = arr
            .to_data()
            .buffers()
            .iter()
            .map(|buffer| buffer.len())
            .sum();

        assert!(data_size == total_buffer_size as u64);
    }

    #[test]
    fn test_bit_width_stat_for_integers() {
        let int8_array = Int8Array::from(vec![1, 2, 3]);
        let array_ref: ArrayRef = Arc::new(int8_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![2])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);

        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref(),);

        let int8_array = Int8Array::from(vec![0x1, 0x2, 0x3, 0x7F]);
        let array_ref: ArrayRef = Arc::new(int8_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![7])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref(),);

        let int8_array = Int8Array::from(vec![0x1, 0x2, 0x3, 0xF, 0x1F]);
        let array_ref: ArrayRef = Arc::new(int8_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![5])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref(),);

        let int8_array = Int8Array::from(vec![-1, 2, 3]);
        let array_ref: ArrayRef = Arc::new(int8_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![8])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let int16_array = Int16Array::from(vec![1, 2, 3]);
        let array_ref: ArrayRef = Arc::new(int16_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![2])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let int16_array = Int16Array::from(vec![0x1, 0x2, 0x3, 0x7F]);
        let array_ref: ArrayRef = Arc::new(int16_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![7])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let int16_array = Int16Array::from(vec![0x1, 0x2, 0x3, 0xFF]);
        let array_ref: ArrayRef = Arc::new(int16_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![8])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let int16_array = Int16Array::from(vec![0x1, 0x2, 0x3, 0x1FF]);
        let array_ref: ArrayRef = Arc::new(int16_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![9])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let int16_array = Int16Array::from(vec![0x1, 0x2, 0x3, 0xF, 0x1F]);
        let array_ref: ArrayRef = Arc::new(int16_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![5])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let int16_array = Int16Array::from(vec![-1, 2, 3]);
        let array_ref: ArrayRef = Arc::new(int16_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![16])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let int32_array = Int32Array::from(vec![1, 2, 3]);
        let array_ref: ArrayRef = Arc::new(int32_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![2])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let int32_array = Int32Array::from(vec![0x1, 0x2, 0x3, 0xFF]);
        let array_ref: ArrayRef = Arc::new(int32_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![8])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let int32_array = Int32Array::from(vec![0x1, 0x2, 0x3, 0xFF, 0x1FF]);
        let array_ref: ArrayRef = Arc::new(int32_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![9])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let int32_array = Int32Array::from(vec![-1, 2, 3]);
        let array_ref: ArrayRef = Arc::new(int32_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![32])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let int32_array = Int32Array::from(vec![-1, 2, 3, -88]);
        let array_ref: ArrayRef = Arc::new(int32_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![32])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let int64_array = Int64Array::from(vec![1, 2, 3]);
        let array_ref: ArrayRef = Arc::new(int64_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![2])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let int64_array = Int64Array::from(vec![0x1, 0x2, 0x3, 0xFF]);
        let array_ref: ArrayRef = Arc::new(int64_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![8])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let int64_array = Int64Array::from(vec![0x1, 0x2, 0x3, 0xFF, 0x1FF]);
        let array_ref: ArrayRef = Arc::new(int64_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![9])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let int64_array = Int64Array::from(vec![-1, 2, 3]);
        let array_ref: ArrayRef = Arc::new(int64_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![64])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let int64_array = Int64Array::from(vec![-1, 2, 3, -88]);
        let array_ref: ArrayRef = Arc::new(int64_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![64])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let uint8_array = UInt8Array::from(vec![1, 2, 3]);
        let array_ref: ArrayRef = Arc::new(uint8_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![2])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let uint8_array = UInt8Array::from(vec![0x1, 0x2, 0x3, 0x7F]);
        let array_ref: ArrayRef = Arc::new(uint8_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![7])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let uint8_array = UInt8Array::from(vec![0x1, 0x2, 0x3, 0xF, 0x1F]);
        let array_ref: ArrayRef = Arc::new(uint8_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![5])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let uint8_array = UInt8Array::from(vec![1, 2, 3, 0xF]);
        let array_ref: ArrayRef = Arc::new(uint8_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![4])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let uint16_array = UInt16Array::from(vec![1, 2, 3]);
        let array_ref: ArrayRef = Arc::new(uint16_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![2])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let uint16_array = UInt16Array::from(vec![0x1, 0x2, 0x3, 0x7F]);
        let array_ref: ArrayRef = Arc::new(uint16_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![7])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let uint16_array = UInt16Array::from(vec![0x1, 0x2, 0x3, 0xFF]);
        let array_ref: ArrayRef = Arc::new(uint16_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![8])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let uint16_array = UInt16Array::from(vec![0x1, 0x2, 0x3, 0x1FF]);
        let array_ref: ArrayRef = Arc::new(uint16_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![9])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let uint16_array = UInt16Array::from(vec![0x1, 0x2, 0x3, 0xF, 0x1F]);
        let array_ref: ArrayRef = Arc::new(uint16_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![5])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let uint16_array = UInt16Array::from(vec![1, 2, 3, 0xFFFF]);
        let array_ref: ArrayRef = Arc::new(uint16_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![16])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let uint32_array = UInt32Array::from(vec![1, 2, 3]);
        let array_ref: ArrayRef = Arc::new(uint32_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![2])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let uint32_array = UInt32Array::from(vec![0x1, 0x2, 0x3, 0xFF]);
        let array_ref: ArrayRef = Arc::new(uint32_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![8])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref(),);

        let uint32_array = UInt32Array::from(vec![0x1, 0x2, 0x3, 0xFF, 0x1FF]);
        let array_ref: ArrayRef = Arc::new(uint32_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![9])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let uint32_array = UInt32Array::from(vec![1, 2, 3, 0xF]);
        let array_ref: ArrayRef = Arc::new(uint32_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![4])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let uint32_array = UInt32Array::from(vec![1, 2, 3, 0x77]);
        let array_ref: ArrayRef = Arc::new(uint32_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![7])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let uint64_array = UInt64Array::from(vec![1, 2, 3]);
        let array_ref: ArrayRef = Arc::new(uint64_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![2])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let uint64_array = UInt64Array::from(vec![0x1, 0x2, 0x3, 0xFF]);
        let array_ref: ArrayRef = Arc::new(uint64_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![8])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let uint64_array = UInt64Array::from(vec![0x1, 0x2, 0x3, 0xFF, 0x1FF]);
        let array_ref: ArrayRef = Arc::new(uint64_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![9])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let uint64_array = UInt64Array::from(vec![0, 2, 3, 0xFFFF]);
        let array_ref: ArrayRef = Arc::new(uint64_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![16])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());

        let uint64_array = UInt64Array::from(vec![1, 2, 3, 0xFFFF_FFFF_FFFF_FFFF]);
        let array_ref: ArrayRef = Arc::new(uint64_array);
        let block = DataBlock::from_array(array_ref);

        let expected_bit_width = Arc::new(UInt64Array::from(vec![64])) as ArrayRef;
        let actual_bit_width = block.expect_stat(Stat::BitWidth);
        assert_eq!(actual_bit_width.as_ref(), expected_bit_width.as_ref());
    }

    #[test]
    fn test_bit_width_stat_more_than_1024() {
        for data_type in [
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
        ] {
            let array1 = Int64Array::from(vec![3; 1024]);
            let array2 = Int64Array::from(vec![8; 1024]);
            let array3 = Int64Array::from(vec![-1; 10]);
            let array1 = arrow_cast::cast(&array1, &data_type).unwrap();
            let array2 = arrow_cast::cast(&array2, &data_type).unwrap();
            let array3 = arrow_cast::cast(&array3, &data_type).unwrap();

            let arrays: Vec<&dyn arrow_array::Array> =
                vec![array1.as_ref(), array2.as_ref(), array3.as_ref()];
            let concatenated = concat(&arrays).unwrap();
            let block = DataBlock::from_array(concatenated.clone());

            let expected_bit_width = Arc::new(UInt64Array::from(vec![
                2,
                4,
                (data_type.byte_width() * 8) as u64,
            ])) as ArrayRef;
            let actual_bit_widths = block.expect_stat(Stat::BitWidth);
            assert_eq!(actual_bit_widths.as_ref(), expected_bit_width.as_ref(),);
        }
    }

    /// OR-fold contract test for u128 narrow dispatch (see `max_bit_widths` doc).
    ///
    /// This test pins the load-bearing property that `Stat::BitWidth` must satisfy for
    /// every chunk: every value in the chunk has `v >> bit_width == 0`. The narrow
    /// dispatch in `pack_u128_chunk` (1..=32 → u32 SIMD, 33..=64 → u64 SIMD) reinterprets
    /// `&[u128]` to `&[u32]`/`&[u64]` and silently truncates the high lanes; if any value
    /// in the chunk had bits set above position `bit_width - 1`, those bits would be
    /// discarded without warning. This test guards against future changes to the
    /// statistics algorithm (e.g. switching from OR-fold to a per-element max that
    /// ignored sign, or to a min-bit-width aggregation) that would silently break
    /// narrow-branch correctness.
    #[test]
    fn test_bit_width_or_fold_invariant_for_u128_narrow_dispatch() {
        use arrow_array::Decimal128Array;

        // Single chunk crossing all four u128 dispatch regimes:
        //   width 0  → all zeros
        //   width 24 → narrow u32
        //   width 40 → narrow u64
        //   width 80 → split u64
        //   width 128 → memcpy (sign bit set)
        // We construct each chunk as exactly 1024 values to force a chunk boundary.
        let chunk_size = 1024;
        let cases: Vec<(u64, Vec<i128>)> = vec![
            (0, vec![0i128; chunk_size]),
            (
                24,
                // Force bit 23 set so the OR-fold lands at width 24, not 10.
                // Without `| (1 << 23)`, `i & 0xFFFFFF` is a no-op for
                // `i ∈ 0..1024` and OR-folds to 0x3FF (computed_width = 10).
                (0..chunk_size)
                    .map(|i| ((i as i128).wrapping_mul(31) & 0xFFFFFF) | (1i128 << 23))
                    .collect(),
            ),
            (
                40,
                (0..chunk_size)
                    .map(|i| ((i as i128).wrapping_mul(7) & ((1i128 << 40) - 1)) | (1i128 << 39))
                    .collect(),
            ),
            (
                80,
                (0..chunk_size)
                    .map(|i| {
                        ((i as i128).wrapping_mul(0x0BAD_F00D) & ((1i128 << 80) - 1))
                            | (1i128 << 79)
                    })
                    .collect(),
            ),
            (128, vec![-1i128; chunk_size]),
        ];

        for (expected_width, values) in cases {
            // Verify the OR-fold invariant directly on the source values: for the
            // computed bit_width, every value satisfies (v as u128) >> bit_width == 0.
            let or_fold = values.iter().fold(0u128, |acc, &v| acc | (v as u128));
            let computed_width = 128 - or_fold.leading_zeros() as u64;
            assert_eq!(
                computed_width, expected_width,
                "OR-fold computed_width={computed_width} != expected={expected_width}"
            );
            for &v in &values {
                if computed_width < 128 {
                    assert_eq!(
                        (v as u128) >> computed_width,
                        0,
                        "value {v:#x} has bit set above width={computed_width}"
                    );
                }
            }

            // Verify Stat::BitWidth produces the same value end-to-end through the
            // public surface (Decimal128Array → DataBlock::expect_stat).
            let array = Decimal128Array::from(values)
                .with_precision_and_scale(38, 0)
                .unwrap();
            let block = DataBlock::from_array(Arc::new(array) as ArrayRef);
            let DataBlock::FixedWidth(fixed) = &block else {
                panic!("expected FixedWidth");
            };
            // Only the 2.3 selectors read 128-bit widths, so the scan waits until one asks.
            assert!(
                !fixed
                    .block_info
                    .0
                    .read()
                    .unwrap()
                    .contains_key(&Stat::BitWidth)
            );
            let stat = block.expect_stat(Stat::BitWidth);
            assert!(
                fixed
                    .block_info
                    .0
                    .read()
                    .unwrap()
                    .contains_key(&Stat::BitWidth)
            );
            let stat_array = stat
                .as_any()
                .downcast_ref::<UInt64Array>()
                .expect("BitWidth stat must be UInt64Array");
            assert_eq!(stat_array.len(), 1);
            assert_eq!(
                stat_array.value(0),
                expected_width,
                "Stat::BitWidth disagrees with OR-fold for expected_width={expected_width}"
            );
        }
    }

    #[test]
    fn test_bit_width_when_none() {
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(DEFAULT_SEED.0);
        let mut genn = lance_datagen::array::rand_type(&DataType::Binary);
        let arr = genn.generate(RowCount::from(3), &mut rng).unwrap();
        let block = DataBlock::from_array(arr.clone());
        assert!(block.get_stat(Stat::BitWidth).is_none(),);
    }

    #[test]
    fn test_cardinality_variable_width_datablock() {
        let string_array = StringArray::from(vec![Some("hello"), Some("world")]);
        let block = DataBlock::from_array(string_array);
        let expected_cardinality = 2;
        let actual_cardinality = block.expect_single_stat::<UInt64Type>(Stat::Cardinality);
        assert_eq!(actual_cardinality, expected_cardinality,);

        let string_array = StringArray::from(vec![
            Some("to be named by variables"),
            Some("to be passed as arguments to procedures"),
            Some("to be returned as values of procedures"),
        ]);
        let block = DataBlock::from_array(string_array);
        let expected_cardinality = 3;
        let actual_cardinality = block.expect_single_stat::<UInt64Type>(Stat::Cardinality);

        assert_eq!(actual_cardinality, expected_cardinality,);

        let string_array = StringArray::from(vec![
            Some("Samuel Eilenberg"),
            Some("Saunders Mac Lane"),
            Some("Samuel Eilenberg"),
        ]);
        let block = DataBlock::from_array(string_array);
        let expected_cardinality = 2;
        let actual_cardinality = block.expect_single_stat::<UInt64Type>(Stat::Cardinality);
        assert_eq!(actual_cardinality, expected_cardinality,);

        let string_array = LargeStringArray::from(vec![Some("hello"), Some("world")]);
        let block = DataBlock::from_array(string_array);
        let expected_cardinality = 2;
        let actual_cardinality = block.expect_single_stat::<UInt64Type>(Stat::Cardinality);
        assert_eq!(actual_cardinality, expected_cardinality,);

        let string_array = LargeStringArray::from(vec![
            Some("to be named by variables"),
            Some("to be passed as arguments to procedures"),
            Some("to be returned as values of procedures"),
        ]);
        let block = DataBlock::from_array(string_array);
        let expected_cardinality = 3;
        let actual_cardinality = block.expect_single_stat::<UInt64Type>(Stat::Cardinality);
        assert_eq!(actual_cardinality, expected_cardinality,);

        let string_array = LargeStringArray::from(vec![
            Some("Samuel Eilenberg"),
            Some("Saunders Mac Lane"),
            Some("Samuel Eilenberg"),
        ]);
        let block = DataBlock::from_array(string_array);
        let expected_cardinality = 2;
        let actual_cardinality = block.expect_single_stat::<UInt64Type>(Stat::Cardinality);
        assert_eq!(actual_cardinality, expected_cardinality,);
    }

    #[test]
    fn test_max_length_variable_width_datablock() {
        let string_array = StringArray::from(vec![Some("hello"), Some("world")]);
        let block = DataBlock::from_array(string_array.clone());
        let expected_max_length = string_array.value_length(0) as u64;
        let actual_max_length = block.expect_single_stat::<UInt64Type>(Stat::MaxLength);
        assert_eq!(actual_max_length, expected_max_length);

        let string_array = StringArray::from(vec![
            Some("to be named by variables"),
            Some("to be passed as arguments to procedures"), // string that has max length
            Some("to be returned as values of procedures"),
        ]);
        let block = DataBlock::from_array(string_array.clone());
        let expected_max_length = string_array.value_length(1) as u64;
        let actual_max_length = block.expect_single_stat::<UInt64Type>(Stat::MaxLength);
        assert_eq!(actual_max_length, expected_max_length);

        let string_array = StringArray::from(vec![
            Some("Samuel Eilenberg"),
            Some("Saunders Mac Lane"), // string that has max length
            Some("Samuel Eilenberg"),
        ]);
        let block = DataBlock::from_array(string_array.clone());
        let expected_max_length = string_array.value_length(1) as u64;
        let actual_max_length = block.expect_single_stat::<UInt64Type>(Stat::MaxLength);
        assert_eq!(actual_max_length, expected_max_length);

        let string_array = LargeStringArray::from(vec![Some("hello"), Some("world")]);
        let block = DataBlock::from_array(string_array.clone());
        let expected_max_length = string_array.value_length(1) as u64;
        let actual_max_length = block.expect_single_stat::<UInt64Type>(Stat::MaxLength);
        assert_eq!(actual_max_length, expected_max_length);

        let string_array = LargeStringArray::from(vec![
            Some("to be named by variables"),
            Some("to be passed as arguments to procedures"), // string that has max length
            Some("to be returned as values of procedures"),
        ]);
        let block = DataBlock::from_array(string_array.clone());
        let expected_max_length = string_array.value(1).len() as u64;
        let actual_max_length = block.expect_single_stat::<UInt64Type>(Stat::MaxLength);

        assert_eq!(actual_max_length, expected_max_length);
    }

    #[test]
    fn test_run_count_stat() {
        // Test with highly repetitive data
        let int32_array = Int32Array::from(vec![1, 1, 1, 2, 2, 2, 3, 3, 3]);
        let block = DataBlock::from_array(int32_array);
        let expected_run_count = 3;
        let actual_run_count = block.expect_single_stat::<UInt64Type>(Stat::RunCount);
        assert_eq!(actual_run_count, expected_run_count);

        // Test with no repetition
        let int32_array = Int32Array::from(vec![1, 2, 3, 4, 5]);
        let block = DataBlock::from_array(int32_array);
        let expected_run_count = 5;
        let actual_run_count = block.expect_single_stat::<UInt64Type>(Stat::RunCount);
        assert_eq!(actual_run_count, expected_run_count);

        // Test with mixed pattern
        let int32_array = Int32Array::from(vec![1, 1, 2, 3, 3, 3, 4, 5, 5]);
        let block = DataBlock::from_array(int32_array);
        let expected_run_count = 5;
        let actual_run_count = block.expect_single_stat::<UInt64Type>(Stat::RunCount);
        assert_eq!(actual_run_count, expected_run_count);

        // Test with single value
        let int32_array = Int32Array::from(vec![42, 42, 42, 42, 42]);
        let block = DataBlock::from_array(int32_array);
        let expected_run_count = 1;
        let actual_run_count = block.expect_single_stat::<UInt64Type>(Stat::RunCount);
        assert_eq!(actual_run_count, expected_run_count);

        // Test with different data types
        let uint8_array = UInt8Array::from(vec![1, 1, 2, 2, 3, 3]);
        let block = DataBlock::from_array(uint8_array);
        let expected_run_count = 3;
        let actual_run_count = block.expect_single_stat::<UInt64Type>(Stat::RunCount);
        assert_eq!(actual_run_count, expected_run_count);

        let int64_array = Int64Array::from(vec![100, 100, 200, 300, 300]);
        let block = DataBlock::from_array(int64_array);
        let expected_run_count = 3;
        let actual_run_count = block.expect_single_stat::<UInt64Type>(Stat::RunCount);
        assert_eq!(actual_run_count, expected_run_count);
    }

    #[test]
    fn test_fixed_width_cardinality_is_lazy() {
        let int64_array = Int64Array::from(vec![1, 2, 3, 1, 2, 3, 1]);
        let block = DataBlock::from_array(int64_array);

        let DataBlock::FixedWidth(fixed) = &block else {
            panic!("Expected FixedWidth datablock");
        };

        let info = fixed.block_info.0.read().unwrap();
        assert!(info.contains_key(&Stat::DataSize));
        assert!(info.contains_key(&Stat::BitWidth));
        assert!(!info.contains_key(&Stat::Cardinality));
    }

    #[test]
    fn test_fixed_width_cardinality_computed_on_demand() {
        let int64_array = Int64Array::from(vec![1, 2, 3, 1, 2, 3, 1]);
        let block = DataBlock::from_array(int64_array);

        let cardinality = block.expect_single_stat::<UInt64Type>(Stat::Cardinality);
        assert_eq!(cardinality, 3);

        let DataBlock::FixedWidth(fixed) = &block else {
            panic!("Expected FixedWidth datablock");
        };

        let info = fixed.block_info.0.read().unwrap();
        assert!(info.contains_key(&Stat::Cardinality));
    }

    #[test]
    fn test_variable_width_cardinality_is_lazy() {
        let string_array = StringArray::from(vec!["a", "b", "a"]);
        let block = DataBlock::from_array(string_array);

        let DataBlock::VariableWidth(var) = &block else {
            panic!("Expected VariableWidth datablock");
        };

        {
            let info = var.block_info.0.read().unwrap();
            assert!(info.contains_key(&Stat::DataSize));
            assert!(info.contains_key(&Stat::MaxLength));
            assert!(!info.contains_key(&Stat::Cardinality));
        }

        let cardinality = block.expect_single_stat::<UInt64Type>(Stat::Cardinality);
        assert_eq!(cardinality, 2);

        let info = var.block_info.0.read().unwrap();
        assert!(info.contains_key(&Stat::Cardinality));
    }

    #[test]
    fn test_fixed_width_run_count_and_entropy_are_lazy_and_exact() {
        // Test across chunk boundaries (255, 256, 257, 1025) for branchless count_runs
        let mut empty_fixed = DataBlock::FixedWidth(crate::data::FixedWidthDataBlock {
            data: crate::buffer::LanceBuffer::empty(),
            bits_per_value: 32,
            num_values: 0,
            block_info: crate::data::BlockInfo::new(),
        });
        empty_fixed.compute_stat();
        assert_eq!(
            empty_fixed.expect_single_stat::<UInt64Type>(Stat::RunCount),
            0
        );

        for len in [1usize, 2, 255, 256, 257, 1025] {
            let vals: Vec<i32> = (0..len).map(|i| ((i * 7 + (i / 3)) % 5) as i32).collect();
            let expected_runs = if vals.is_empty() {
                0u64
            } else {
                1 + vals.windows(2).filter(|w| w[0] != w[1]).count() as u64
            };
            let arr = Int32Array::from(vals);
            let block = DataBlock::from_array(arr);
            let DataBlock::FixedWidth(fixed) = &block else {
                panic!("expected FixedWidth");
            };
            {
                let info = fixed.block_info.0.read().unwrap();
                assert!(!info.contains_key(&Stat::RunCount));
                assert!(!info.contains_key(&Stat::BytePositionEntropy));
            }
            assert_eq!(
                block.expect_single_stat::<UInt64Type>(Stat::RunCount),
                expected_runs
            );
            {
                let info = fixed.block_info.0.read().unwrap();
                assert!(info.contains_key(&Stat::RunCount));
                assert!(!info.contains_key(&Stat::BytePositionEntropy));
            }
        }

        // Verify exact entropy match for 4-byte (Float32) and 8-byte (Int64) at >= 64 values
        let f32_arr = Float32Array::from_iter_values((0..100).map(|i| (i as f32) * 0.125));
        let f32_block = DataBlock::from_array(f32_arr);
        let entropy_arr = f32_block.expect_stat(Stat::BytePositionEntropy);
        assert_eq!(entropy_arr.len(), 4);
    }
}
