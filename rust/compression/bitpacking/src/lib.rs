// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

// NOTICE:
// This file is a modification of the `fastlanes` crate: https://github.com/spiraldb/fastlanes
// It is modified to allow a rust stable build
//
// The original code can be accessed at
//      https://github.com/spiraldb/fastlanes/blob/8e0ff374f815d919d0c0ebdccf5ffd9e6dc7d663/src/bitpacking.rs
//      https://github.com/spiraldb/fastlanes/blob/8e0ff374f815d919d0c0ebdccf5ffd9e6dc7d663/src/lib.rs
//      https://github.com/spiraldb/fastlanes/blob/8e0ff374f815d919d0c0ebdccf5ffd9e6dc7d663/src/macros.rs
//
// The original code is licensed under the Apache Software License:
// https://github.com/spiraldb/fastlanes/blob/8e0ff374f815d919d0c0ebdccf5ffd9e6dc7d663/LICENSE

#![warn(clippy::undocumented_unsafe_blocks)]

use arrayref::{array_mut_ref, array_ref};
use core::mem::{MaybeUninit, size_of};

mod bitpacker_internal;
#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon",
    any(test, not(debug_assertions))
))]
mod simd_aarch64;
#[cfg(target_arch = "x86_64")]
mod simd_x86;

pub use bitpacker_internal::{BitPacker, BitPacker4x, BitPacker8x, BitPackerUninit};

pub const FL_ORDER: [usize; 8] = [0, 4, 2, 6, 1, 5, 3, 7];

pub trait FastLanes: Sized + Copy {
    const T: usize = size_of::<Self>() * 8;
    const LANES: usize = 1024 / Self::T;
}

// Implement the trait for basic unsigned integer types
impl FastLanes for u8 {}
impl FastLanes for u16 {}
impl FastLanes for u32 {}
impl FastLanes for u64 {}

macro_rules! pack {
    ($T:tt, $W:expr, $packed:expr, $lane:expr, | $_1:tt $idx:ident | $($body:tt)*) => {
        macro_rules! __kernel__ {( $_1 $idx:ident ) => ( $($body)* )}
        {
            // The number of bits of T.
            const T: usize = <$T>::T;

            #[inline(always)]
            fn index(row: usize, lane: usize) -> usize {
                let o = row / 8;
                let s = row % 8;
                (FL_ORDER[o] * 16) + (s * 128) + lane
            }

            if $W == 0 {
                // Nothing to do if W is 0, since the packed array is zero bytes.
            } else if $W == T {
                // Special case for W=T, we can just copy the input value directly to the packed value.
                seq_t!(row in $T {
                    let idx = index(row, $lane);
                    $packed[<$T>::LANES * row + $lane].write(__kernel__!(idx));
                });
            } else {
                // A mask of W bits.
                let mask: $T = (1 << $W) - 1;

                // First we loop over each lane in the virtual 1024 bit word.
                let mut tmp: $T = 0;

                // Loop over each of the rows of the lane.
                // Inlining this loop means all branches are known at compile time and
                // the code is auto-vectorized for SIMD execution.
                seq_t!(row in $T {
                    let idx = index(row, $lane);
                    let src = __kernel__!(idx);
                    let src = src & mask;

                    // Shift the src bits into their position in the tmp output variable.
                    if row == 0 {
                        tmp = src;
                    } else {
                        tmp |= src << (row * $W) % T;
                    }

                    // If the next packed position is after our current one, then we have filled
                    // the current output and we can write the packed value.
                    let curr_word: usize = (row * $W) / T;
                    let next_word: usize = ((row + 1) * $W) / T;

                    #[allow(unused_assignments)]
                    if next_word > curr_word {
                        $packed[<$T>::LANES * curr_word + $lane].write(tmp);
                        let remaining_bits: usize = ((row + 1) * $W) % T;
                        // Keep the remaining bits for the next packed value.
                        tmp = src >> $W - remaining_bits;
                    }
                });
            }
        }
    };
}

macro_rules! unpack {
    ($T:tt, $W:expr, $packed:expr, $lane:expr, | $_1:tt $idx:ident, $_2:tt $elem:ident | $($body:tt)*) => {
        macro_rules! __kernel__ {( $_1 $idx:ident, $_2 $elem:ident ) => ( $($body)* )}
        {
            // The number of bits of T.
            const T: usize = <$T>::T;

            #[inline(always)]
            fn index(row: usize, lane: usize) -> usize {
                let o = row / 8;
                let s = row % 8;
                (FL_ORDER[o] * 16) + (s * 128) + lane
            }

            if $W == 0 {
                // Special case for W=0, we just need to zero the output.
                // We'll still respect the iteration order in case the kernel has side effects.
                seq_t!(row in $T {
                    let idx = index(row, $lane);
                    let zero: $T = 0;
                    __kernel__!(idx, zero);
                });
            } else if $W == T {
                // Special case for W=T, we can just copy the packed value directly to the output.
                seq_t!(row in $T {
                    let idx = index(row, $lane);
                    let src = $packed[<$T>::LANES * row + $lane];
                    __kernel__!(idx, src);
                });
            } else {
                #[inline]
                fn mask(width: usize) -> $T {
                    if width == T { <$T>::MAX } else { (1 << (width % T)) - 1 }
                }

                let mut src: $T = $packed[$lane];
                let mut tmp: $T;

                seq_t!(row in $T {
                    // Figure out the packed positions
                    let curr_word: usize = (row * $W) / T;
                    let next_word = ((row + 1) * $W) / T;

                    let shift = (row * $W) % T;

                    if next_word > curr_word {
                        // Consume some bits from the curr packed input, the remainder are in the next
                        // packed input value
                        let remaining_bits = ((row + 1) * $W) % T;
                        let current_bits = $W - remaining_bits;
                        tmp = (src >> shift) & mask(current_bits);

                        if next_word < $W {
                            // Load the next packed value
                            src = $packed[<$T>::LANES * next_word + $lane];
                            // Consume the remaining bits from the next input value.
                            tmp |= (src & mask(remaining_bits)) << current_bits;
                        }
                    } else {
                        // Otherwise, just grab W bits from the src value
                        tmp = (src >> shift) & mask($W);
                    }

                    // Write out the unpacked value
                    let idx = index(row, $lane);
                    __kernel__!(idx, tmp);
                });
            }
        }
    };
}

// Macro for repeating a code block bit_size_of::<T> times.
macro_rules! seq_t {
    ($ident:ident in u8 $body:tt) => {seq_macro::seq!($ident in 0..8 $body)};
    ($ident:ident in u16 $body:tt) => {seq_macro::seq!($ident in 0..16 $body)};
    ($ident:ident in u32 $body:tt) => {seq_macro::seq!($ident in 0..32 $body)};
    ($ident:ident in u64 $body:tt) => {seq_macro::seq!($ident in 0..64 $body)};
}

/// `BitPack` into a compile-time known bit-width.
pub trait BitPacking: FastLanes {
    /// Packs 1024 elements into `W` bits each, where `W` is runtime-known instead of
    /// compile-time known.
    ///
    /// # Safety
    /// The input slice must be of exactly length 1024. The output slice must be of length
    /// `1024 * W / T`, where `T` is the bit-width of Self and `W` is the packed width.
    /// These lengths are checked only with `debug_assert` (i.e., not checked on release builds).
    unsafe fn unchecked_pack(width: usize, input: &[Self], output: &mut [Self]);

    /// Unpacks 1024 elements from `W` bits each, where `W` is runtime-known instead of
    /// compile-time known.
    ///
    /// # Safety
    /// The input slice must be of length `1024 * W / T`, where `T` is the bit-width of Self and `W`
    /// is the packed width. The output slice must be of exactly length 1024.
    /// These lengths are checked only with `debug_assert` (i.e., not checked on release builds).
    unsafe fn unchecked_unpack(width: usize, input: &[Self], output: &mut [Self]);

    /// Unpacks a single element at `index` (`0..1024`) from `W`-bit FastLanes-packed `input`
    /// in `O(1)` time without unpacking the rest of the 1024-element block.
    ///
    /// # Safety
    /// - `width <= Self::T`
    /// - `index < 1024`
    /// - `input.len() >= 1024 * width / Self::T`
    unsafe fn unchecked_unpack_single(width: usize, input: &[Self], index: usize) -> Self;
}

/// Bitpacking kernels that can initialize previously uninitialized output storage.
pub trait BitPackingUninit: BitPacking {
    /// Packs into potentially uninitialized output storage.
    ///
    /// # Safety
    /// The input and output lengths have the same requirements as
    /// [`BitPacking::unchecked_pack`]. Every output element is initialized on return.
    unsafe fn unchecked_pack_uninit(width: usize, input: &[Self], output: &mut [MaybeUninit<Self>]);

    /// Unpacks into potentially uninitialized output storage.
    ///
    /// # Safety
    /// The input and output lengths have the same requirements as
    /// [`BitPacking::unchecked_unpack`]. Every output element is initialized on return.
    unsafe fn unchecked_unpack_uninit(
        width: usize,
        input: &[Self],
        output: &mut [MaybeUninit<Self>],
    );
}

macro_rules! impl_bitpacking_compat {
    ($ty:ty) => {
        impl BitPacking for $ty {
            unsafe fn unchecked_pack(width: usize, input: &[Self], output: &mut [Self]) {
                // SAFETY: `MaybeUninit<Self>` has the layout of `Self`, and the new slice takes
                // over the exclusive borrow of `output`. The kernels only write initialized
                // values, so `output` stays valid even if one of them panics.
                let output = unsafe {
                    core::slice::from_raw_parts_mut(
                        output.as_mut_ptr().cast::<MaybeUninit<Self>>(),
                        output.len(),
                    )
                };
                // SAFETY: `unchecked_pack_uninit` has the same length contract as this function,
                // and the caller upholds it.
                unsafe { <Self as BitPackingUninit>::unchecked_pack_uninit(width, input, output) };
            }

            unsafe fn unchecked_unpack(width: usize, input: &[Self], output: &mut [Self]) {
                // SAFETY: `MaybeUninit<Self>` has the layout of `Self`, and the new slice takes
                // over the exclusive borrow of `output`. The kernels only write initialized
                // values, so `output` stays valid even if one of them panics.
                let output = unsafe {
                    core::slice::from_raw_parts_mut(
                        output.as_mut_ptr().cast::<MaybeUninit<Self>>(),
                        output.len(),
                    )
                };
                // SAFETY: `unchecked_unpack_uninit` has the same length contract as this function,
                // and the caller upholds it.
                unsafe {
                    <Self as BitPackingUninit>::unchecked_unpack_uninit(width, input, output)
                };
            }

            #[inline]
            unsafe fn unchecked_unpack_single(width: usize, input: &[Self], index: usize) -> Self {
                const BITS: usize = <$ty as FastLanes>::T;
                const LANES: usize = <$ty as FastLanes>::LANES;

                debug_assert!(index < 1024, "Index must be less than 1024");
                debug_assert!(width <= BITS, "Width must be <= {BITS}");
                debug_assert!(
                    input.len() >= 1024 * width / BITS,
                    "Input buffer too small for width {width}"
                );

                if width == 0 {
                    return 0;
                }

                // Inverse of FastLanes index(row, lane) = FL_ORDER[row / 8] * 16 + (row % 8) * 128 + lane.
                // Because FL_ORDER = [0, 4, 2, 6, 1, 5, 3, 7] is an involution (FL_ORDER[FL_ORDER[x]] == x)
                // and LANES = 1024 / BITS is a power of two in 16..=128, lane, FL_ORDER[o] * 16, and s * 128
                // occupy disjoint bit ranges of `index`.
                let lane = index & (LANES - 1);
                let fl_o = (index & 127 & !(LANES - 1)) >> 4;
                // SAFETY: `fl_o` masks `index` with `127` and shifts right by `4`, so `fl_o < 8 == FL_ORDER.len()`.
                let o = unsafe { *FL_ORDER.get_unchecked(fl_o) };
                let row = (o << 3) | (index >> 7);

                if width == BITS {
                    // SAFETY: `index < 1024` gives `row < 64` and `lane < LANES`, so `LANES * row + lane < 1024 <= input.len()`.
                    return unsafe { *input.get_unchecked(LANES * row + lane) };
                }

                let mask: Self = (1 << width) - 1;
                let bit_pos = row * width;
                let curr_word = bit_pos / BITS;
                let shift = bit_pos % BITS;
                // SAFETY: `row < 1024 / LANES` and `width < BITS`, so `LANES * curr_word + lane < 1024 * width / BITS <= input.len()`.
                let src0 = unsafe { *input.get_unchecked(LANES * curr_word + lane) };
                if shift + width <= BITS {
                    (src0 >> shift) & mask
                } else {
                    // SAFETY: When `shift + width > BITS`, the value spans into `curr_word + 1 < 1024 * width / BITS`,
                    // so `LANES * (curr_word + 1) + lane < input.len()`.
                    let src1 = unsafe { *input.get_unchecked(LANES * (curr_word + 1) + lane) };
                    ((src0 >> shift) | (src1 << (BITS - shift))) & mask
                }
            }
        }
    };
}

impl_bitpacking_compat!(u8);
impl_bitpacking_compat!(u16);
impl_bitpacking_compat!(u32);
impl_bitpacking_compat!(u64);

impl BitPackingUninit for u8 {
    unsafe fn unchecked_pack_uninit(
        width: usize,
        input: &[Self],
        output: &mut [MaybeUninit<Self>],
    ) {
        let packed_len = 128 * width / size_of::<Self>();
        debug_assert_eq!(
            output.len(),
            packed_len,
            "Output buffer must be of size 1024 * W / T"
        );
        debug_assert_eq!(input.len(), 1024, "Input buffer must be of size 1024");
        debug_assert!(
            width <= Self::T,
            "Width must be less than or equal to {}",
            Self::T
        );

        #[cfg(target_arch = "x86_64")]
        match simd_x86::detect_level() {
            simd_x86::SimdLevel::Avx512 => {
                // SAFETY: `detect_level` verified `avx512f`, `avx512bw`, and `avx512vl` support,
                // and caller upholds the slice length invariants checked above.
                unsafe { simd_x86::avx512::pack_u8(width, input, output) };
                return;
            }
            simd_x86::SimdLevel::Avx2 => {
                // SAFETY: `detect_level` verified `avx2` support, and caller upholds slice lengths.
                unsafe { simd_x86::avx2::pack_u8(width, input, output) };
                return;
            }
            simd_x86::SimdLevel::Scalar => {}
        }

        match width {
            0 => {
                // Nothing to write when width is zero.
            }
            1 => pack_8_1(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 / 8],
            ),
            2 => pack_8_2(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 2 / 8],
            ),
            3 => pack_8_3(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 3 / 8],
            ),
            4 => pack_8_4(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 4 / 8],
            ),
            5 => pack_8_5(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 5 / 8],
            ),
            6 => pack_8_6(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 6 / 8],
            ),
            7 => pack_8_7(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 7 / 8],
            ),
            8 => pack_8_8(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 8 / 8],
            ),

            _ => unreachable!("Unsupported width: {}", width),
        }
    }

    unsafe fn unchecked_unpack_uninit(
        width: usize,
        input: &[Self],
        output: &mut [MaybeUninit<Self>],
    ) {
        let packed_len = 128 * width / size_of::<Self>();
        debug_assert_eq!(
            input.len(),
            packed_len,
            "Input buffer must be of size 1024 * W / T"
        );
        debug_assert_eq!(output.len(), 1024, "Output buffer must be of size 1024");
        debug_assert!(
            width <= Self::T,
            "Width must be less than or equal to {}",
            Self::T
        );

        #[cfg(target_arch = "x86_64")]
        match simd_x86::detect_level() {
            simd_x86::SimdLevel::Avx512 => {
                // SAFETY: `detect_level` verified `avx512f`, `avx512bw`, and `avx512vl` support,
                // and caller upholds the slice length invariants checked above.
                unsafe { simd_x86::avx512::unpack_u8(width, input, output) };
                return;
            }
            simd_x86::SimdLevel::Avx2 => {
                // SAFETY: `detect_level` verified `avx2` support, and caller upholds slice lengths.
                unsafe { simd_x86::avx2::unpack_u8(width, input, output) };
                return;
            }
            simd_x86::SimdLevel::Scalar => {}
        }

        match width {
            0 => {
                // A zero-width packed chunk implies all zeros.
                output.fill(MaybeUninit::new(0));
            }
            1 => unpack_8_1(
                array_ref![input, 0, 1024 / 8],
                array_mut_ref![output, 0, 1024],
            ),
            2 => unpack_8_2(
                array_ref![input, 0, 1024 * 2 / 8],
                array_mut_ref![output, 0, 1024],
            ),
            3 => unpack_8_3(
                array_ref![input, 0, 1024 * 3 / 8],
                array_mut_ref![output, 0, 1024],
            ),
            4 => unpack_8_4(
                array_ref![input, 0, 1024 * 4 / 8],
                array_mut_ref![output, 0, 1024],
            ),
            5 => unpack_8_5(
                array_ref![input, 0, 1024 * 5 / 8],
                array_mut_ref![output, 0, 1024],
            ),
            6 => unpack_8_6(
                array_ref![input, 0, 1024 * 6 / 8],
                array_mut_ref![output, 0, 1024],
            ),
            7 => unpack_8_7(
                array_ref![input, 0, 1024 * 7 / 8],
                array_mut_ref![output, 0, 1024],
            ),
            8 => unpack_8_8(
                array_ref![input, 0, 1024 * 8 / 8],
                array_mut_ref![output, 0, 1024],
            ),

            _ => unreachable!("Unsupported width: {}", width),
        }
    }
}

impl BitPackingUninit for u16 {
    unsafe fn unchecked_pack_uninit(
        width: usize,
        input: &[Self],
        output: &mut [MaybeUninit<Self>],
    ) {
        let packed_len = 128 * width / size_of::<Self>();
        debug_assert_eq!(
            output.len(),
            packed_len,
            "Output buffer must be of size 1024 * W / T"
        );
        debug_assert_eq!(input.len(), 1024, "Input buffer must be of size 1024");
        debug_assert!(
            width <= Self::T,
            "Width must be less than or equal to {}",
            Self::T
        );

        #[cfg(target_arch = "x86_64")]
        match simd_x86::detect_level() {
            simd_x86::SimdLevel::Avx512 => {
                // SAFETY: `detect_level` verified `avx512f`, `avx512bw`, and `avx512vl` support,
                // and caller upholds the slice length invariants checked above.
                unsafe { simd_x86::avx512::pack_u16(width, input, output) };
                return;
            }
            simd_x86::SimdLevel::Avx2 => {
                // SAFETY: `detect_level` verified `avx2` support, and caller upholds slice lengths.
                unsafe { simd_x86::avx2::pack_u16(width, input, output) };
                return;
            }
            simd_x86::SimdLevel::Scalar => {}
        }

        #[cfg(all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon",
            not(debug_assertions)
        ))]
        // SAFETY: Caller upholds the slice length and width invariants checked above.
        if unsafe { simd_aarch64::try_pack_u16(width, input, output) } {
            return;
        }

        match width {
            0 => {
                // Nothing to write when width is zero.
            }
            1 => pack_16_1(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 / 16],
            ),
            2 => pack_16_2(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 2 / 16],
            ),
            3 => pack_16_3(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 3 / 16],
            ),
            4 => pack_16_4(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 4 / 16],
            ),
            5 => pack_16_5(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 5 / 16],
            ),
            6 => pack_16_6(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 6 / 16],
            ),
            7 => pack_16_7(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 7 / 16],
            ),
            8 => pack_16_8(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 8 / 16],
            ),
            9 => pack_16_9(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 9 / 16],
            ),

            10 => pack_16_10(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 10 / 16],
            ),
            11 => pack_16_11(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 11 / 16],
            ),
            12 => pack_16_12(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 12 / 16],
            ),
            13 => pack_16_13(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 13 / 16],
            ),
            14 => pack_16_14(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 14 / 16],
            ),
            15 => pack_16_15(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 15 / 16],
            ),
            16 => pack_16_16(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 16 / 16],
            ),

            _ => unreachable!("Unsupported width: {}", width),
        }
    }

    unsafe fn unchecked_unpack_uninit(
        width: usize,
        input: &[Self],
        output: &mut [MaybeUninit<Self>],
    ) {
        let packed_len = 128 * width / size_of::<Self>();
        debug_assert_eq!(
            input.len(),
            packed_len,
            "Input buffer must be of size 1024 * W / T"
        );
        debug_assert_eq!(output.len(), 1024, "Output buffer must be of size 1024");
        debug_assert!(
            width <= Self::T,
            "Width must be less than or equal to {}",
            Self::T
        );

        #[cfg(target_arch = "x86_64")]
        match simd_x86::detect_level() {
            simd_x86::SimdLevel::Avx512 => {
                // SAFETY: `detect_level` verified `avx512f`, `avx512bw`, and `avx512vl` support,
                // and caller upholds the slice length invariants checked above.
                unsafe { simd_x86::avx512::unpack_u16(width, input, output) };
                return;
            }
            simd_x86::SimdLevel::Avx2 => {
                // SAFETY: `detect_level` verified `avx2` support, and caller upholds slice lengths.
                unsafe { simd_x86::avx2::unpack_u16(width, input, output) };
                return;
            }
            simd_x86::SimdLevel::Scalar => {}
        }

        #[cfg(all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon",
            not(debug_assertions)
        ))]
        // SAFETY: Caller upholds the slice length and width invariants checked above.
        if unsafe { simd_aarch64::try_unpack_u16(width, input, output) } {
            return;
        }

        match width {
            0 => {
                output.fill(MaybeUninit::new(0));
            }
            1 => unpack_16_1(
                array_ref![input, 0, 1024 / 16],
                array_mut_ref![output, 0, 1024],
            ),
            2 => unpack_16_2(
                array_ref![input, 0, 1024 * 2 / 16],
                array_mut_ref![output, 0, 1024],
            ),
            3 => unpack_16_3(
                array_ref![input, 0, 1024 * 3 / 16],
                array_mut_ref![output, 0, 1024],
            ),
            4 => unpack_16_4(
                array_ref![input, 0, 1024 * 4 / 16],
                array_mut_ref![output, 0, 1024],
            ),
            5 => unpack_16_5(
                array_ref![input, 0, 1024 * 5 / 16],
                array_mut_ref![output, 0, 1024],
            ),
            6 => unpack_16_6(
                array_ref![input, 0, 1024 * 6 / 16],
                array_mut_ref![output, 0, 1024],
            ),
            7 => unpack_16_7(
                array_ref![input, 0, 1024 * 7 / 16],
                array_mut_ref![output, 0, 1024],
            ),
            8 => unpack_16_8(
                array_ref![input, 0, 1024 * 8 / 16],
                array_mut_ref![output, 0, 1024],
            ),
            9 => unpack_16_9(
                array_ref![input, 0, 1024 * 9 / 16],
                array_mut_ref![output, 0, 1024],
            ),

            10 => unpack_16_10(
                array_ref![input, 0, 1024 * 10 / 16],
                array_mut_ref![output, 0, 1024],
            ),
            11 => unpack_16_11(
                array_ref![input, 0, 1024 * 11 / 16],
                array_mut_ref![output, 0, 1024],
            ),
            12 => unpack_16_12(
                array_ref![input, 0, 1024 * 12 / 16],
                array_mut_ref![output, 0, 1024],
            ),
            13 => unpack_16_13(
                array_ref![input, 0, 1024 * 13 / 16],
                array_mut_ref![output, 0, 1024],
            ),
            14 => unpack_16_14(
                array_ref![input, 0, 1024 * 14 / 16],
                array_mut_ref![output, 0, 1024],
            ),
            15 => unpack_16_15(
                array_ref![input, 0, 1024 * 15 / 16],
                array_mut_ref![output, 0, 1024],
            ),
            16 => unpack_16_16(
                array_ref![input, 0, 1024 * 16 / 16],
                array_mut_ref![output, 0, 1024],
            ),

            _ => unreachable!("Unsupported width: {}", width),
        }
    }
}

impl BitPackingUninit for u32 {
    unsafe fn unchecked_pack_uninit(
        width: usize,
        input: &[Self],
        output: &mut [MaybeUninit<Self>],
    ) {
        let packed_len = 128 * width / size_of::<Self>();
        debug_assert_eq!(
            output.len(),
            packed_len,
            "Output buffer must be of size 1024 * W / T"
        );
        debug_assert_eq!(input.len(), 1024, "Input buffer must be of size 1024");
        debug_assert!(
            width <= Self::T,
            "Width must be less than or equal to {}",
            Self::T
        );

        #[cfg(target_arch = "x86_64")]
        match simd_x86::detect_level() {
            simd_x86::SimdLevel::Avx512 => {
                // SAFETY: `detect_level` verified `avx512f`, `avx512bw`, and `avx512vl` support,
                // and caller upholds the slice length invariants checked above.
                unsafe { simd_x86::avx512::pack_u32(width, input, output) };
                return;
            }
            simd_x86::SimdLevel::Avx2 => {
                // SAFETY: `detect_level` verified `avx2` support, and caller upholds slice lengths.
                unsafe { simd_x86::avx2::pack_u32(width, input, output) };
                return;
            }
            simd_x86::SimdLevel::Scalar => {}
        }

        #[cfg(all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon",
            not(debug_assertions)
        ))]
        // SAFETY: Caller upholds the slice length and width invariants checked above.
        if unsafe { simd_aarch64::try_pack_u32(width, input, output) } {
            return;
        }

        match width {
            0 => {
                // Nothing to write when width is zero.
            }
            1 => pack_32_1(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 / 32],
            ),
            2 => pack_32_2(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 2 / 32],
            ),
            3 => pack_32_3(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 3 / 32],
            ),
            4 => pack_32_4(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 4 / 32],
            ),
            5 => pack_32_5(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 5 / 32],
            ),
            6 => pack_32_6(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 6 / 32],
            ),
            7 => pack_32_7(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 7 / 32],
            ),
            8 => pack_32_8(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 8 / 32],
            ),
            9 => pack_32_9(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 9 / 32],
            ),

            10 => pack_32_10(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 10 / 32],
            ),
            11 => pack_32_11(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 11 / 32],
            ),
            12 => pack_32_12(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 12 / 32],
            ),
            13 => pack_32_13(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 13 / 32],
            ),
            14 => pack_32_14(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 14 / 32],
            ),
            15 => pack_32_15(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 15 / 32],
            ),
            16 => pack_32_16(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 16 / 32],
            ),
            17 => pack_32_17(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 17 / 32],
            ),
            18 => pack_32_18(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 18 / 32],
            ),
            19 => pack_32_19(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 19 / 32],
            ),

            20 => pack_32_20(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 20 / 32],
            ),
            21 => pack_32_21(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 21 / 32],
            ),
            22 => pack_32_22(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 22 / 32],
            ),
            23 => pack_32_23(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 23 / 32],
            ),
            24 => pack_32_24(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 24 / 32],
            ),
            25 => pack_32_25(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 25 / 32],
            ),
            26 => pack_32_26(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 26 / 32],
            ),
            27 => pack_32_27(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 27 / 32],
            ),
            28 => pack_32_28(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 28 / 32],
            ),
            29 => pack_32_29(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 29 / 32],
            ),

            30 => pack_32_30(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 30 / 32],
            ),
            31 => pack_32_31(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 31 / 32],
            ),
            32 => pack_32_32(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 32 / 32],
            ),

            _ => unreachable!("Unsupported width: {}", width),
        }
    }

    unsafe fn unchecked_unpack_uninit(
        width: usize,
        input: &[Self],
        output: &mut [MaybeUninit<Self>],
    ) {
        let packed_len = 128 * width / size_of::<Self>();
        debug_assert_eq!(
            input.len(),
            packed_len,
            "Input buffer must be of size 1024 * W / T"
        );
        debug_assert_eq!(output.len(), 1024, "Output buffer must be of size 1024");
        debug_assert!(
            width <= Self::T,
            "Width must be less than or equal to {}",
            Self::T
        );

        #[cfg(target_arch = "x86_64")]
        match simd_x86::detect_level() {
            simd_x86::SimdLevel::Avx512 => {
                // SAFETY: `detect_level` verified `avx512f`, `avx512bw`, and `avx512vl` support,
                // and caller upholds the slice length invariants checked above.
                unsafe { simd_x86::avx512::unpack_u32(width, input, output) };
                return;
            }
            simd_x86::SimdLevel::Avx2 => {
                // SAFETY: `detect_level` verified `avx2` support, and caller upholds slice lengths.
                unsafe { simd_x86::avx2::unpack_u32(width, input, output) };
                return;
            }
            simd_x86::SimdLevel::Scalar => {}
        }

        #[cfg(all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon",
            not(debug_assertions)
        ))]
        // SAFETY: Caller upholds the slice length and width invariants checked above.
        if unsafe { simd_aarch64::try_unpack_u32(width, input, output) } {
            return;
        }

        match width {
            0 => {
                output.fill(MaybeUninit::new(0));
            }
            1 => unpack_32_1(
                array_ref![input, 0, 1024 / 32],
                array_mut_ref![output, 0, 1024],
            ),
            2 => unpack_32_2(
                array_ref![input, 0, 1024 * 2 / 32],
                array_mut_ref![output, 0, 1024],
            ),
            3 => unpack_32_3(
                array_ref![input, 0, 1024 * 3 / 32],
                array_mut_ref![output, 0, 1024],
            ),
            4 => unpack_32_4(
                array_ref![input, 0, 1024 * 4 / 32],
                array_mut_ref![output, 0, 1024],
            ),
            5 => unpack_32_5(
                array_ref![input, 0, 1024 * 5 / 32],
                array_mut_ref![output, 0, 1024],
            ),
            6 => unpack_32_6(
                array_ref![input, 0, 1024 * 6 / 32],
                array_mut_ref![output, 0, 1024],
            ),
            7 => unpack_32_7(
                array_ref![input, 0, 1024 * 7 / 32],
                array_mut_ref![output, 0, 1024],
            ),
            8 => unpack_32_8(
                array_ref![input, 0, 1024 * 8 / 32],
                array_mut_ref![output, 0, 1024],
            ),
            9 => unpack_32_9(
                array_ref![input, 0, 1024 * 9 / 32],
                array_mut_ref![output, 0, 1024],
            ),

            10 => unpack_32_10(
                array_ref![input, 0, 1024 * 10 / 32],
                array_mut_ref![output, 0, 1024],
            ),
            11 => unpack_32_11(
                array_ref![input, 0, 1024 * 11 / 32],
                array_mut_ref![output, 0, 1024],
            ),
            12 => unpack_32_12(
                array_ref![input, 0, 1024 * 12 / 32],
                array_mut_ref![output, 0, 1024],
            ),
            13 => unpack_32_13(
                array_ref![input, 0, 1024 * 13 / 32],
                array_mut_ref![output, 0, 1024],
            ),
            14 => unpack_32_14(
                array_ref![input, 0, 1024 * 14 / 32],
                array_mut_ref![output, 0, 1024],
            ),
            15 => unpack_32_15(
                array_ref![input, 0, 1024 * 15 / 32],
                array_mut_ref![output, 0, 1024],
            ),
            16 => unpack_32_16(
                array_ref![input, 0, 1024 * 16 / 32],
                array_mut_ref![output, 0, 1024],
            ),
            17 => unpack_32_17(
                array_ref![input, 0, 1024 * 17 / 32],
                array_mut_ref![output, 0, 1024],
            ),
            18 => unpack_32_18(
                array_ref![input, 0, 1024 * 18 / 32],
                array_mut_ref![output, 0, 1024],
            ),
            19 => unpack_32_19(
                array_ref![input, 0, 1024 * 19 / 32],
                array_mut_ref![output, 0, 1024],
            ),

            20 => unpack_32_20(
                array_ref![input, 0, 1024 * 20 / 32],
                array_mut_ref![output, 0, 1024],
            ),
            21 => unpack_32_21(
                array_ref![input, 0, 1024 * 21 / 32],
                array_mut_ref![output, 0, 1024],
            ),
            22 => unpack_32_22(
                array_ref![input, 0, 1024 * 22 / 32],
                array_mut_ref![output, 0, 1024],
            ),
            23 => unpack_32_23(
                array_ref![input, 0, 1024 * 23 / 32],
                array_mut_ref![output, 0, 1024],
            ),
            24 => unpack_32_24(
                array_ref![input, 0, 1024 * 24 / 32],
                array_mut_ref![output, 0, 1024],
            ),
            25 => unpack_32_25(
                array_ref![input, 0, 1024 * 25 / 32],
                array_mut_ref![output, 0, 1024],
            ),
            26 => unpack_32_26(
                array_ref![input, 0, 1024 * 26 / 32],
                array_mut_ref![output, 0, 1024],
            ),
            27 => unpack_32_27(
                array_ref![input, 0, 1024 * 27 / 32],
                array_mut_ref![output, 0, 1024],
            ),
            28 => unpack_32_28(
                array_ref![input, 0, 1024 * 28 / 32],
                array_mut_ref![output, 0, 1024],
            ),
            29 => unpack_32_29(
                array_ref![input, 0, 1024 * 29 / 32],
                array_mut_ref![output, 0, 1024],
            ),

            30 => unpack_32_30(
                array_ref![input, 0, 1024 * 30 / 32],
                array_mut_ref![output, 0, 1024],
            ),
            31 => unpack_32_31(
                array_ref![input, 0, 1024 * 31 / 32],
                array_mut_ref![output, 0, 1024],
            ),
            32 => unpack_32_32(
                array_ref![input, 0, 1024 * 32 / 32],
                array_mut_ref![output, 0, 1024],
            ),

            _ => unreachable!("Unsupported width: {}", width),
        }
    }
}

impl BitPackingUninit for u64 {
    unsafe fn unchecked_pack_uninit(
        width: usize,
        input: &[Self],
        output: &mut [MaybeUninit<Self>],
    ) {
        let packed_len = 128 * width / size_of::<Self>();
        debug_assert_eq!(
            output.len(),
            packed_len,
            "Output buffer must be of size 1024 * W / T"
        );
        debug_assert_eq!(input.len(), 1024, "Input buffer must be of size 1024");
        debug_assert!(
            width <= Self::T,
            "Width must be less than or equal to {}",
            Self::T
        );

        #[cfg(target_arch = "x86_64")]
        match simd_x86::detect_level() {
            simd_x86::SimdLevel::Avx512 => {
                // SAFETY: `detect_level` verified `avx512f`, `avx512bw`, and `avx512vl` support,
                // and caller upholds the slice length invariants checked above.
                unsafe { simd_x86::avx512::pack_u64(width, input, output) };
                return;
            }
            simd_x86::SimdLevel::Avx2 => {
                // SAFETY: `detect_level` verified `avx2` support, and caller upholds slice lengths.
                unsafe { simd_x86::avx2::pack_u64(width, input, output) };
                return;
            }
            simd_x86::SimdLevel::Scalar => {}
        }

        #[cfg(all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon",
            not(debug_assertions)
        ))]
        // SAFETY: Caller upholds the slice length and width invariants checked above.
        if unsafe { simd_aarch64::try_pack_u64(width, input, output) } {
            return;
        }

        match width {
            0 => {
                // Nothing to write when width is zero.
            }
            1 => pack_64_1(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 / 64],
            ),
            2 => pack_64_2(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 2 / 64],
            ),
            3 => pack_64_3(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 3 / 64],
            ),
            4 => pack_64_4(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 4 / 64],
            ),
            5 => pack_64_5(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 5 / 64],
            ),
            6 => pack_64_6(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 6 / 64],
            ),
            7 => pack_64_7(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 7 / 64],
            ),
            8 => pack_64_8(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 8 / 64],
            ),
            9 => pack_64_9(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 9 / 64],
            ),

            10 => pack_64_10(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 10 / 64],
            ),
            11 => pack_64_11(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 11 / 64],
            ),
            12 => pack_64_12(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 12 / 64],
            ),
            13 => pack_64_13(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 13 / 64],
            ),
            14 => pack_64_14(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 14 / 64],
            ),
            15 => pack_64_15(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 15 / 64],
            ),
            16 => pack_64_16(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 16 / 64],
            ),
            17 => pack_64_17(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 17 / 64],
            ),
            18 => pack_64_18(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 18 / 64],
            ),
            19 => pack_64_19(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 19 / 64],
            ),

            20 => pack_64_20(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 20 / 64],
            ),
            21 => pack_64_21(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 21 / 64],
            ),
            22 => pack_64_22(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 22 / 64],
            ),
            23 => pack_64_23(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 23 / 64],
            ),
            24 => pack_64_24(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 24 / 64],
            ),
            25 => pack_64_25(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 25 / 64],
            ),
            26 => pack_64_26(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 26 / 64],
            ),
            27 => pack_64_27(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 27 / 64],
            ),
            28 => pack_64_28(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 28 / 64],
            ),
            29 => pack_64_29(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 29 / 64],
            ),

            30 => pack_64_30(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 30 / 64],
            ),
            31 => pack_64_31(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 31 / 64],
            ),
            32 => pack_64_32(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 32 / 64],
            ),
            33 => pack_64_33(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 33 / 64],
            ),
            34 => pack_64_34(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 34 / 64],
            ),
            35 => pack_64_35(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 35 / 64],
            ),
            36 => pack_64_36(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 36 / 64],
            ),
            37 => pack_64_37(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 37 / 64],
            ),
            38 => pack_64_38(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 38 / 64],
            ),
            39 => pack_64_39(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 39 / 64],
            ),

            40 => pack_64_40(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 40 / 64],
            ),
            41 => pack_64_41(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 41 / 64],
            ),
            42 => pack_64_42(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 42 / 64],
            ),
            43 => pack_64_43(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 43 / 64],
            ),
            44 => pack_64_44(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 44 / 64],
            ),
            45 => pack_64_45(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 45 / 64],
            ),
            46 => pack_64_46(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 46 / 64],
            ),
            47 => pack_64_47(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 47 / 64],
            ),
            48 => pack_64_48(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 48 / 64],
            ),
            49 => pack_64_49(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 49 / 64],
            ),

            50 => pack_64_50(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 50 / 64],
            ),
            51 => pack_64_51(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 51 / 64],
            ),
            52 => pack_64_52(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 52 / 64],
            ),
            53 => pack_64_53(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 53 / 64],
            ),
            54 => pack_64_54(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 54 / 64],
            ),
            55 => pack_64_55(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 55 / 64],
            ),
            56 => pack_64_56(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 56 / 64],
            ),
            57 => pack_64_57(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 57 / 64],
            ),
            58 => pack_64_58(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 58 / 64],
            ),
            59 => pack_64_59(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 59 / 64],
            ),

            60 => pack_64_60(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 60 / 64],
            ),
            61 => pack_64_61(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 61 / 64],
            ),
            62 => pack_64_62(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 62 / 64],
            ),
            63 => pack_64_63(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 63 / 64],
            ),
            64 => pack_64_64(
                array_ref![input, 0, 1024],
                array_mut_ref![output, 0, 1024 * 64 / 64],
            ),

            _ => unreachable!("Unsupported width: {}", width),
        }
    }

    unsafe fn unchecked_unpack_uninit(
        width: usize,
        input: &[Self],
        output: &mut [MaybeUninit<Self>],
    ) {
        let packed_len = 128 * width / size_of::<Self>();
        debug_assert_eq!(
            input.len(),
            packed_len,
            "Input buffer must be of size 1024 * W / T"
        );
        debug_assert_eq!(output.len(), 1024, "Output buffer must be of size 1024");
        debug_assert!(
            width <= Self::T,
            "Width must be less than or equal to {}",
            Self::T
        );

        #[cfg(target_arch = "x86_64")]
        match simd_x86::detect_level() {
            simd_x86::SimdLevel::Avx512 => {
                // SAFETY: `detect_level` verified `avx512f`, `avx512bw`, and `avx512vl` support,
                // and caller upholds the slice length invariants checked above.
                unsafe { simd_x86::avx512::unpack_u64(width, input, output) };
                return;
            }
            simd_x86::SimdLevel::Avx2 => {
                // SAFETY: `detect_level` verified `avx2` support, and caller upholds slice lengths.
                unsafe { simd_x86::avx2::unpack_u64(width, input, output) };
                return;
            }
            simd_x86::SimdLevel::Scalar => {}
        }

        #[cfg(all(
            target_arch = "aarch64",
            target_endian = "little",
            target_feature = "neon",
            not(debug_assertions)
        ))]
        // SAFETY: Caller upholds the slice length and width invariants checked above.
        if unsafe { simd_aarch64::try_unpack_u64(width, input, output) } {
            return;
        }

        match width {
            0 => {
                output.fill(MaybeUninit::new(0));
            }
            1 => unpack_64_1(
                array_ref![input, 0, 1024 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            2 => unpack_64_2(
                array_ref![input, 0, 1024 * 2 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            3 => unpack_64_3(
                array_ref![input, 0, 1024 * 3 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            4 => unpack_64_4(
                array_ref![input, 0, 1024 * 4 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            5 => unpack_64_5(
                array_ref![input, 0, 1024 * 5 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            6 => unpack_64_6(
                array_ref![input, 0, 1024 * 6 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            7 => unpack_64_7(
                array_ref![input, 0, 1024 * 7 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            8 => unpack_64_8(
                array_ref![input, 0, 1024 * 8 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            9 => unpack_64_9(
                array_ref![input, 0, 1024 * 9 / 64],
                array_mut_ref![output, 0, 1024],
            ),

            10 => unpack_64_10(
                array_ref![input, 0, 1024 * 10 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            11 => unpack_64_11(
                array_ref![input, 0, 1024 * 11 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            12 => unpack_64_12(
                array_ref![input, 0, 1024 * 12 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            13 => unpack_64_13(
                array_ref![input, 0, 1024 * 13 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            14 => unpack_64_14(
                array_ref![input, 0, 1024 * 14 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            15 => unpack_64_15(
                array_ref![input, 0, 1024 * 15 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            16 => unpack_64_16(
                array_ref![input, 0, 1024 * 16 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            17 => unpack_64_17(
                array_ref![input, 0, 1024 * 17 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            18 => unpack_64_18(
                array_ref![input, 0, 1024 * 18 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            19 => unpack_64_19(
                array_ref![input, 0, 1024 * 19 / 64],
                array_mut_ref![output, 0, 1024],
            ),

            20 => unpack_64_20(
                array_ref![input, 0, 1024 * 20 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            21 => unpack_64_21(
                array_ref![input, 0, 1024 * 21 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            22 => unpack_64_22(
                array_ref![input, 0, 1024 * 22 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            23 => unpack_64_23(
                array_ref![input, 0, 1024 * 23 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            24 => unpack_64_24(
                array_ref![input, 0, 1024 * 24 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            25 => unpack_64_25(
                array_ref![input, 0, 1024 * 25 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            26 => unpack_64_26(
                array_ref![input, 0, 1024 * 26 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            27 => unpack_64_27(
                array_ref![input, 0, 1024 * 27 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            28 => unpack_64_28(
                array_ref![input, 0, 1024 * 28 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            29 => unpack_64_29(
                array_ref![input, 0, 1024 * 29 / 64],
                array_mut_ref![output, 0, 1024],
            ),

            30 => unpack_64_30(
                array_ref![input, 0, 1024 * 30 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            31 => unpack_64_31(
                array_ref![input, 0, 1024 * 31 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            32 => unpack_64_32(
                array_ref![input, 0, 1024 * 32 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            33 => unpack_64_33(
                array_ref![input, 0, 1024 * 33 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            34 => unpack_64_34(
                array_ref![input, 0, 1024 * 34 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            35 => unpack_64_35(
                array_ref![input, 0, 1024 * 35 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            36 => unpack_64_36(
                array_ref![input, 0, 1024 * 36 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            37 => unpack_64_37(
                array_ref![input, 0, 1024 * 37 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            38 => unpack_64_38(
                array_ref![input, 0, 1024 * 38 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            39 => unpack_64_39(
                array_ref![input, 0, 1024 * 39 / 64],
                array_mut_ref![output, 0, 1024],
            ),

            40 => unpack_64_40(
                array_ref![input, 0, 1024 * 40 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            41 => unpack_64_41(
                array_ref![input, 0, 1024 * 41 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            42 => unpack_64_42(
                array_ref![input, 0, 1024 * 42 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            43 => unpack_64_43(
                array_ref![input, 0, 1024 * 43 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            44 => unpack_64_44(
                array_ref![input, 0, 1024 * 44 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            45 => unpack_64_45(
                array_ref![input, 0, 1024 * 45 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            46 => unpack_64_46(
                array_ref![input, 0, 1024 * 46 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            47 => unpack_64_47(
                array_ref![input, 0, 1024 * 47 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            48 => unpack_64_48(
                array_ref![input, 0, 1024 * 48 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            49 => unpack_64_49(
                array_ref![input, 0, 1024 * 49 / 64],
                array_mut_ref![output, 0, 1024],
            ),

            50 => unpack_64_50(
                array_ref![input, 0, 1024 * 50 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            51 => unpack_64_51(
                array_ref![input, 0, 1024 * 51 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            52 => unpack_64_52(
                array_ref![input, 0, 1024 * 52 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            53 => unpack_64_53(
                array_ref![input, 0, 1024 * 53 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            54 => unpack_64_54(
                array_ref![input, 0, 1024 * 54 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            55 => unpack_64_55(
                array_ref![input, 0, 1024 * 55 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            56 => unpack_64_56(
                array_ref![input, 0, 1024 * 56 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            57 => unpack_64_57(
                array_ref![input, 0, 1024 * 57 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            58 => unpack_64_58(
                array_ref![input, 0, 1024 * 58 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            59 => unpack_64_59(
                array_ref![input, 0, 1024 * 59 / 64],
                array_mut_ref![output, 0, 1024],
            ),

            60 => unpack_64_60(
                array_ref![input, 0, 1024 * 60 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            61 => unpack_64_61(
                array_ref![input, 0, 1024 * 61 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            62 => unpack_64_62(
                array_ref![input, 0, 1024 * 62 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            63 => unpack_64_63(
                array_ref![input, 0, 1024 * 63 / 64],
                array_mut_ref![output, 0, 1024],
            ),
            64 => unpack_64_64(
                array_ref![input, 0, 1024 * 64 / 64],
                array_mut_ref![output, 0, 1024],
            ),

            _ => unreachable!("Unsupported width: {}", width),
        }
    }
}

// In these generic kernels `PACKED_LEN` is `1024 * W / T`, which stable Rust cannot compute from `W`
// in a signature. The per-width wrappers below tie the two together.
fn unpack_8<const W: usize, const PACKED_LEN: usize>(
    input: &[u8; PACKED_LEN],
    output: &mut [MaybeUninit<u8>; 1024],
) {
    for lane in 0..u8::LANES {
        unpack!(u8, W, input, lane, |$idx, $elem| {
            output[$idx].write($elem);
        });
    }
}

macro_rules! unpack_8 {
    ($name:ident, $bits:expr) => {
        fn $name(input: &[u8; 1024 * $bits / u8::T], output: &mut [MaybeUninit<u8>; 1024]) {
            unpack_8::<$bits, _>(input, output)
        }
    };
}

unpack_8!(unpack_8_1, 1);
unpack_8!(unpack_8_2, 2);
unpack_8!(unpack_8_3, 3);
unpack_8!(unpack_8_4, 4);
unpack_8!(unpack_8_5, 5);
unpack_8!(unpack_8_6, 6);
unpack_8!(unpack_8_7, 7);
unpack_8!(unpack_8_8, 8);

fn pack_8<const W: usize, const PACKED_LEN: usize>(
    input: &[u8; 1024],
    output: &mut [MaybeUninit<u8>; PACKED_LEN],
) {
    for lane in 0..u8::LANES {
        pack!(u8, W, output, lane, |$idx| { input[$idx] });
    }
}

macro_rules! pack_8 {
    ($name:ident, $bits:expr) => {
        fn $name(input: &[u8; 1024], output: &mut [MaybeUninit<u8>; 1024 * $bits / u8::T]) {
            pack_8::<$bits, _>(input, output)
        }
    };
}
pack_8!(pack_8_1, 1);
pack_8!(pack_8_2, 2);
pack_8!(pack_8_3, 3);
pack_8!(pack_8_4, 4);
pack_8!(pack_8_5, 5);
pack_8!(pack_8_6, 6);
pack_8!(pack_8_7, 7);
pack_8!(pack_8_8, 8);

fn unpack_16<const W: usize, const PACKED_LEN: usize>(
    input: &[u16; PACKED_LEN],
    output: &mut [MaybeUninit<u16>; 1024],
) {
    for lane in 0..u16::LANES {
        unpack!(u16, W, input, lane, |$idx, $elem| {
            output[$idx].write($elem);
        });
    }
}

macro_rules! unpack_16 {
    ($name:ident, $bits:expr) => {
        fn $name(input: &[u16; 1024 * $bits / u16::T], output: &mut [MaybeUninit<u16>; 1024]) {
            unpack_16::<$bits, _>(input, output)
        }
    };
}

unpack_16!(unpack_16_1, 1);
unpack_16!(unpack_16_2, 2);
unpack_16!(unpack_16_3, 3);
unpack_16!(unpack_16_4, 4);
unpack_16!(unpack_16_5, 5);
unpack_16!(unpack_16_6, 6);
unpack_16!(unpack_16_7, 7);
unpack_16!(unpack_16_8, 8);
unpack_16!(unpack_16_9, 9);
unpack_16!(unpack_16_10, 10);
unpack_16!(unpack_16_11, 11);
unpack_16!(unpack_16_12, 12);
unpack_16!(unpack_16_13, 13);
unpack_16!(unpack_16_14, 14);
unpack_16!(unpack_16_15, 15);
unpack_16!(unpack_16_16, 16);

fn pack_16<const W: usize, const PACKED_LEN: usize>(
    input: &[u16; 1024],
    output: &mut [MaybeUninit<u16>; PACKED_LEN],
) {
    for lane in 0..u16::LANES {
        pack!(u16, W, output, lane, |$idx| { input[$idx] });
    }
}

macro_rules! pack_16 {
    ($name:ident, $bits:expr) => {
        fn $name(input: &[u16; 1024], output: &mut [MaybeUninit<u16>; 1024 * $bits / u16::T]) {
            pack_16::<$bits, _>(input, output)
        }
    };
}

pack_16!(pack_16_1, 1);
pack_16!(pack_16_2, 2);
pack_16!(pack_16_3, 3);
pack_16!(pack_16_4, 4);
pack_16!(pack_16_5, 5);
pack_16!(pack_16_6, 6);
pack_16!(pack_16_7, 7);
pack_16!(pack_16_8, 8);
pack_16!(pack_16_9, 9);
pack_16!(pack_16_10, 10);
pack_16!(pack_16_11, 11);
pack_16!(pack_16_12, 12);
pack_16!(pack_16_13, 13);
pack_16!(pack_16_14, 14);
pack_16!(pack_16_15, 15);
pack_16!(pack_16_16, 16);

fn unpack_32<const W: usize, const PACKED_LEN: usize>(
    input: &[u32; PACKED_LEN],
    output: &mut [MaybeUninit<u32>; 1024],
) {
    for lane in 0..u32::LANES {
        unpack!(u32, W, input, lane, |$idx, $elem| {
            output[$idx].write($elem);
        });
    }
}

macro_rules! unpack_32 {
    ($name:ident, $bit_width:expr) => {
        fn $name(input: &[u32; 1024 * $bit_width / u32::T], output: &mut [MaybeUninit<u32>; 1024]) {
            unpack_32::<$bit_width, _>(input, output)
        }
    };
}

unpack_32!(unpack_32_1, 1);
unpack_32!(unpack_32_2, 2);
unpack_32!(unpack_32_3, 3);
unpack_32!(unpack_32_4, 4);
unpack_32!(unpack_32_5, 5);
unpack_32!(unpack_32_6, 6);
unpack_32!(unpack_32_7, 7);
unpack_32!(unpack_32_8, 8);
unpack_32!(unpack_32_9, 9);
unpack_32!(unpack_32_10, 10);
unpack_32!(unpack_32_11, 11);
unpack_32!(unpack_32_12, 12);
unpack_32!(unpack_32_13, 13);
unpack_32!(unpack_32_14, 14);
unpack_32!(unpack_32_15, 15);
unpack_32!(unpack_32_16, 16);
unpack_32!(unpack_32_17, 17);
unpack_32!(unpack_32_18, 18);
unpack_32!(unpack_32_19, 19);
unpack_32!(unpack_32_20, 20);
unpack_32!(unpack_32_21, 21);
unpack_32!(unpack_32_22, 22);
unpack_32!(unpack_32_23, 23);
unpack_32!(unpack_32_24, 24);
unpack_32!(unpack_32_25, 25);
unpack_32!(unpack_32_26, 26);
unpack_32!(unpack_32_27, 27);
unpack_32!(unpack_32_28, 28);
unpack_32!(unpack_32_29, 29);
unpack_32!(unpack_32_30, 30);
unpack_32!(unpack_32_31, 31);
unpack_32!(unpack_32_32, 32);

fn pack_32<const W: usize, const PACKED_LEN: usize>(
    input: &[u32; 1024],
    output: &mut [MaybeUninit<u32>; PACKED_LEN],
) {
    for lane in 0..u32::LANES {
        pack!(u32, W, output, lane, |$idx| { input[$idx] });
    }
}

macro_rules! pack_32 {
    ($name:ident, $bits:expr) => {
        fn $name(
            input: &[u32; 1024],
            output: &mut [MaybeUninit<u32>; 1024 * $bits / u32::BITS as usize],
        ) {
            pack_32::<$bits, _>(input, output)
        }
    };
}

pack_32!(pack_32_1, 1);
pack_32!(pack_32_2, 2);
pack_32!(pack_32_3, 3);
pack_32!(pack_32_4, 4);
pack_32!(pack_32_5, 5);
pack_32!(pack_32_6, 6);
pack_32!(pack_32_7, 7);
pack_32!(pack_32_8, 8);
pack_32!(pack_32_9, 9);
pack_32!(pack_32_10, 10);
pack_32!(pack_32_11, 11);
pack_32!(pack_32_12, 12);
pack_32!(pack_32_13, 13);
pack_32!(pack_32_14, 14);
pack_32!(pack_32_15, 15);
pack_32!(pack_32_16, 16);
pack_32!(pack_32_17, 17);
pack_32!(pack_32_18, 18);
pack_32!(pack_32_19, 19);
pack_32!(pack_32_20, 20);
pack_32!(pack_32_21, 21);
pack_32!(pack_32_22, 22);
pack_32!(pack_32_23, 23);
pack_32!(pack_32_24, 24);
pack_32!(pack_32_25, 25);
pack_32!(pack_32_26, 26);
pack_32!(pack_32_27, 27);
pack_32!(pack_32_28, 28);
pack_32!(pack_32_29, 29);
pack_32!(pack_32_30, 30);
pack_32!(pack_32_31, 31);
pack_32!(pack_32_32, 32);

fn unpack_64<const W: usize, const PACKED_LEN: usize>(
    input: &[u64; PACKED_LEN],
    output: &mut [MaybeUninit<u64>; 1024],
) {
    for lane in 0..u64::LANES {
        unpack!(u64, W, input, lane, |$idx, $elem| {
            output[$idx].write($elem);
        });
    }
}

macro_rules! unpack_64 {
    ($name:ident, $bit_width:expr) => {
        fn $name(input: &[u64; 1024 * $bit_width / u64::T], output: &mut [MaybeUninit<u64>; 1024]) {
            unpack_64::<$bit_width, _>(input, output)
        }
    };
}

unpack_64!(unpack_64_1, 1);
unpack_64!(unpack_64_2, 2);
unpack_64!(unpack_64_3, 3);
unpack_64!(unpack_64_4, 4);
unpack_64!(unpack_64_5, 5);
unpack_64!(unpack_64_6, 6);
unpack_64!(unpack_64_7, 7);
unpack_64!(unpack_64_8, 8);
unpack_64!(unpack_64_9, 9);
unpack_64!(unpack_64_10, 10);
unpack_64!(unpack_64_11, 11);
unpack_64!(unpack_64_12, 12);
unpack_64!(unpack_64_13, 13);
unpack_64!(unpack_64_14, 14);
unpack_64!(unpack_64_15, 15);
unpack_64!(unpack_64_16, 16);
unpack_64!(unpack_64_17, 17);
unpack_64!(unpack_64_18, 18);
unpack_64!(unpack_64_19, 19);
unpack_64!(unpack_64_20, 20);
unpack_64!(unpack_64_21, 21);
unpack_64!(unpack_64_22, 22);
unpack_64!(unpack_64_23, 23);
unpack_64!(unpack_64_24, 24);
unpack_64!(unpack_64_25, 25);
unpack_64!(unpack_64_26, 26);
unpack_64!(unpack_64_27, 27);
unpack_64!(unpack_64_28, 28);
unpack_64!(unpack_64_29, 29);
unpack_64!(unpack_64_30, 30);
unpack_64!(unpack_64_31, 31);
unpack_64!(unpack_64_32, 32);

unpack_64!(unpack_64_33, 33);
unpack_64!(unpack_64_34, 34);
unpack_64!(unpack_64_35, 35);
unpack_64!(unpack_64_36, 36);
unpack_64!(unpack_64_37, 37);
unpack_64!(unpack_64_38, 38);
unpack_64!(unpack_64_39, 39);
unpack_64!(unpack_64_40, 40);
unpack_64!(unpack_64_41, 41);
unpack_64!(unpack_64_42, 42);
unpack_64!(unpack_64_43, 43);
unpack_64!(unpack_64_44, 44);
unpack_64!(unpack_64_45, 45);
unpack_64!(unpack_64_46, 46);
unpack_64!(unpack_64_47, 47);
unpack_64!(unpack_64_48, 48);
unpack_64!(unpack_64_49, 49);
unpack_64!(unpack_64_50, 50);
unpack_64!(unpack_64_51, 51);
unpack_64!(unpack_64_52, 52);
unpack_64!(unpack_64_53, 53);
unpack_64!(unpack_64_54, 54);
unpack_64!(unpack_64_55, 55);
unpack_64!(unpack_64_56, 56);
unpack_64!(unpack_64_57, 57);
unpack_64!(unpack_64_58, 58);
unpack_64!(unpack_64_59, 59);
unpack_64!(unpack_64_60, 60);
unpack_64!(unpack_64_61, 61);
unpack_64!(unpack_64_62, 62);
unpack_64!(unpack_64_63, 63);
unpack_64!(unpack_64_64, 64);

fn pack_64<const W: usize, const PACKED_LEN: usize>(
    input: &[u64; 1024],
    output: &mut [MaybeUninit<u64>; PACKED_LEN],
) {
    for lane in 0..u64::LANES {
        pack!(u64, W, output, lane, |$idx| { input[$idx] });
    }
}

macro_rules! pack_64 {
    ($name:ident, $bits:expr) => {
        fn $name(
            input: &[u64; 1024],
            output: &mut [MaybeUninit<u64>; 1024 * $bits / u64::BITS as usize],
        ) {
            pack_64::<$bits, _>(input, output)
        }
    };
}

pack_64!(pack_64_1, 1);
pack_64!(pack_64_2, 2);
pack_64!(pack_64_3, 3);
pack_64!(pack_64_4, 4);
pack_64!(pack_64_5, 5);
pack_64!(pack_64_6, 6);
pack_64!(pack_64_7, 7);
pack_64!(pack_64_8, 8);
pack_64!(pack_64_9, 9);
pack_64!(pack_64_10, 10);
pack_64!(pack_64_11, 11);
pack_64!(pack_64_12, 12);
pack_64!(pack_64_13, 13);
pack_64!(pack_64_14, 14);
pack_64!(pack_64_15, 15);
pack_64!(pack_64_16, 16);
pack_64!(pack_64_17, 17);
pack_64!(pack_64_18, 18);
pack_64!(pack_64_19, 19);
pack_64!(pack_64_20, 20);
pack_64!(pack_64_21, 21);
pack_64!(pack_64_22, 22);
pack_64!(pack_64_23, 23);
pack_64!(pack_64_24, 24);
pack_64!(pack_64_25, 25);
pack_64!(pack_64_26, 26);
pack_64!(pack_64_27, 27);
pack_64!(pack_64_28, 28);
pack_64!(pack_64_29, 29);
pack_64!(pack_64_30, 30);
pack_64!(pack_64_31, 31);
pack_64!(pack_64_32, 32);

pack_64!(pack_64_33, 33);
pack_64!(pack_64_34, 34);
pack_64!(pack_64_35, 35);
pack_64!(pack_64_36, 36);
pack_64!(pack_64_37, 37);
pack_64!(pack_64_38, 38);
pack_64!(pack_64_39, 39);
pack_64!(pack_64_40, 40);
pack_64!(pack_64_41, 41);
pack_64!(pack_64_42, 42);
pack_64!(pack_64_43, 43);
pack_64!(pack_64_44, 44);
pack_64!(pack_64_45, 45);
pack_64!(pack_64_46, 46);
pack_64!(pack_64_47, 47);
pack_64!(pack_64_48, 48);
pack_64!(pack_64_49, 49);
pack_64!(pack_64_50, 50);
pack_64!(pack_64_51, 51);
pack_64!(pack_64_52, 52);
pack_64!(pack_64_53, 53);
pack_64!(pack_64_54, 54);
pack_64!(pack_64_55, 55);
pack_64!(pack_64_56, 56);
pack_64!(pack_64_57, 57);
pack_64!(pack_64_58, 58);
pack_64!(pack_64_59, 59);
pack_64!(pack_64_60, 60);
pack_64!(pack_64_61, 61);
pack_64!(pack_64_62, 62);
pack_64!(pack_64_63, 63);
pack_64!(pack_64_64, 64);

#[cfg(test)]
mod test {
    use super::*;
    use bitpacking::{BitPacker as ExternalBitPacker, BitPacker4x as ExternalBitPacker4x};
    use core::array;
    // a fast random number generator
    pub struct XorShift {
        state: u64,
    }

    impl XorShift {
        pub fn new(seed: u64) -> Self {
            Self { state: seed }
        }

        pub fn next(&mut self) -> u64 {
            let mut x = self.state;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.state = x;
            x
        }
    }

    fn mask_for_width(width: u8) -> u32 {
        match width {
            0 => 0,
            32 => u32::MAX,
            _ => (1u32 << width) - 1,
        }
    }

    fn raw_bitpacker4x_case(width: u8, seed: u64) -> Vec<u32> {
        let mask = mask_for_width(width);
        let mut rng = XorShift::new(seed);
        (0..BitPacker4x::BLOCK_LEN)
            .map(|idx| match seed % 4 {
                0 => 0,
                1 => mask,
                2 => idx as u32 & mask,
                _ => (rng.next() as u32) & mask,
            })
            .collect()
    }

    fn sorted_bitpacker4x_case(width: u8, seed: u64) -> (u32, Vec<u32>) {
        if width == 0 {
            return (17, vec![17; BitPacker4x::BLOCK_LEN]);
        }
        if width == 32 {
            return (0, vec![u32::MAX; BitPacker4x::BLOCK_LEN]);
        }

        // 128 deltas of at most 24 bits still sum to less than u32::MAX.
        let mask = mask_for_width(width.min(24));
        let mut rng = XorShift::new(seed);
        let mut current = 17u32;
        let values = (0..BitPacker4x::BLOCK_LEN)
            .map(|_| {
                current += (rng.next() as u32) & mask;
                current
            })
            .collect();
        (17, values)
    }

    #[test]
    fn test_bitpacker4x_raw_compatible_with_external_bitpacking() {
        let ours = BitPacker4x::new();
        let external = ExternalBitPacker4x::new();

        for width in 0..=32 {
            for seed in [0, 1, 2, 3] {
                let values = raw_bitpacker4x_case(width, seed);
                assert_eq!(ours.num_bits(&values), external.num_bits(&values));

                let mut actual = vec![0u8; BitPacker4x::compressed_block_size(width)];
                let actual_len = ours.compress(&values, &mut actual, width);

                let mut expected = vec![0u8; ExternalBitPacker4x::compressed_block_size(width)];
                let expected_len = external.compress(&values, &mut expected, width);

                assert_eq!(actual_len, expected_len);
                assert_eq!(actual, expected, "width {width} seed {seed}");

                let mut decoded = vec![0u32; BitPacker4x::BLOCK_LEN];
                let consumed = ours.decompress(&actual, &mut decoded, width);
                assert_eq!(consumed, actual_len);
                assert_eq!(decoded, values);
            }
        }
    }

    #[test]
    fn test_bitpacker4x_sorted_compatible_with_external_bitpacking() {
        let ours = BitPacker4x::new();
        let external = ExternalBitPacker4x::new();

        for width in 0..=32 {
            for seed in [0, 1, 2, 3] {
                let (initial, values) = sorted_bitpacker4x_case(width, seed);
                assert_eq!(
                    ours.num_bits_sorted(initial, &values),
                    external.num_bits_sorted(initial, &values)
                );

                let mut actual = vec![0u8; BitPacker4x::compressed_block_size(width)];
                let actual_len = ours.compress_sorted(initial, &values, &mut actual, width);

                let mut expected = vec![0u8; ExternalBitPacker4x::compressed_block_size(width)];
                let expected_len = external.compress_sorted(initial, &values, &mut expected, width);

                assert_eq!(actual_len, expected_len);
                assert_eq!(actual, expected, "width {width} seed {seed}");

                let mut decoded = vec![0u32; BitPacker4x::BLOCK_LEN];
                let consumed = ours.decompress_sorted(initial, &actual, &mut decoded, width);
                assert_eq!(consumed, actual_len);
                assert_eq!(decoded, values);
            }
        }
    }

    // a macro version of this function generalize u8, u16, u32, u64 takes very long time for a test build, so I
    // write it for each type separately
    fn pack_unpack_u8(bit_width: usize) {
        let mut values: [u8; 1024] = [0; 1024];
        let mut rng = XorShift::new(123456789);
        for value in &mut values {
            *value = (rng.next() % (1 << bit_width)) as u8;
        }

        let mut packed = vec![MaybeUninit::uninit(); 1024 * bit_width / 8];
        for lane in 0..u8::LANES {
            // Always loop over lanes first. This is what the compiler vectorizes.
            pack!(u8, bit_width, packed, lane, |$pos| {
                values[$pos]
            });
        }
        // SAFETY: the pack kernel writes every element of the packed output, and
        // `MaybeUninit<u8>` has the layout of `u8`.
        let packed =
            unsafe { core::slice::from_raw_parts(packed.as_ptr().cast::<u8>(), packed.len()) };

        let mut unpacked: [u8; 1024] = [0; 1024];
        for lane in 0..u8::LANES {
            // Always loop over lanes first. This is what the compiler vectorizes.
            unpack!(u8, bit_width, packed, lane, |$idx, $elem| {
                unpacked[$idx] = $elem;
            });
        }

        assert_eq!(values, unpacked);
    }

    fn pack_unpack_u16(bit_width: usize) {
        let mut values: [u16; 1024] = [0; 1024];
        let mut rng = XorShift::new(123456789);
        for value in &mut values {
            *value = (rng.next() % (1 << bit_width)) as u16;
        }

        let mut packed = vec![MaybeUninit::uninit(); 1024 * bit_width / 16];
        for lane in 0..u16::LANES {
            // Always loop over lanes first. This is what the compiler vectorizes.
            pack!(u16, bit_width, packed, lane, |$pos| {
                values[$pos]
            });
        }
        // SAFETY: the pack kernel writes every element of the packed output, and
        // `MaybeUninit<u16>` has the layout of `u16`.
        let packed =
            unsafe { core::slice::from_raw_parts(packed.as_ptr().cast::<u16>(), packed.len()) };

        let mut unpacked: [u16; 1024] = [0; 1024];
        for lane in 0..u16::LANES {
            // Always loop over lanes first. This is what the compiler vectorizes.
            unpack!(u16, bit_width, packed, lane, |$idx, $elem| {
                unpacked[$idx] = $elem;
            });
        }

        assert_eq!(values, unpacked);
    }

    fn pack_unpack_u32(bit_width: usize) {
        let mut values: [u32; 1024] = [0; 1024];
        let mut rng = XorShift::new(123456789);
        for value in &mut values {
            *value = (rng.next() % (1 << bit_width)) as u32;
        }

        let mut packed = vec![MaybeUninit::uninit(); 1024 * bit_width / 32];
        for lane in 0..u32::LANES {
            // Always loop over lanes first. This is what the compiler vectorizes.
            pack!(u32, bit_width, packed, lane, |$pos| {
                values[$pos]
            });
        }
        // SAFETY: the pack kernel writes every element of the packed output, and
        // `MaybeUninit<u32>` has the layout of `u32`.
        let packed =
            unsafe { core::slice::from_raw_parts(packed.as_ptr().cast::<u32>(), packed.len()) };

        let mut unpacked: [u32; 1024] = [0; 1024];
        for lane in 0..u32::LANES {
            // Always loop over lanes first. This is what the compiler vectorizes.
            unpack!(u32, bit_width, packed, lane, |$idx, $elem| {
                unpacked[$idx] = $elem;
            });
        }

        assert_eq!(values, unpacked);
    }

    fn pack_unpack_u64(bit_width: usize) {
        let mut values: [u64; 1024] = [0; 1024];
        let mut rng = XorShift::new(123456789);
        if bit_width == 64 {
            for value in &mut values {
                *value = rng.next();
            }
        } else {
            for value in &mut values {
                *value = rng.next() % (1 << bit_width);
            }
        }

        let mut packed = vec![MaybeUninit::uninit(); 1024 * bit_width / 64];
        for lane in 0..u64::LANES {
            // Always loop over lanes first. This is what the compiler vectorizes.
            pack!(u64, bit_width, packed, lane, |$pos| {
                values[$pos]
            });
        }
        // SAFETY: the pack kernel writes every element of the packed output, and
        // `MaybeUninit<u64>` has the layout of `u64`.
        let packed =
            unsafe { core::slice::from_raw_parts(packed.as_ptr().cast::<u64>(), packed.len()) };

        let mut unpacked: [u64; 1024] = [0; 1024];
        for lane in 0..u64::LANES {
            // Always loop over lanes first. This is what the compiler vectorizes.
            unpack!(u64, bit_width, packed, lane, |$idx, $elem| {
                unpacked[$idx] = $elem;
            });
        }

        assert_eq!(values, unpacked);
    }

    #[test]
    fn test_pack() {
        pack_unpack_u8(0);
        pack_unpack_u8(1);
        pack_unpack_u8(2);
        pack_unpack_u8(3);
        pack_unpack_u8(4);
        pack_unpack_u8(5);
        pack_unpack_u8(6);
        pack_unpack_u8(7);
        pack_unpack_u8(8);

        pack_unpack_u16(0);
        pack_unpack_u16(1);
        pack_unpack_u16(2);
        pack_unpack_u16(3);
        pack_unpack_u16(4);
        pack_unpack_u16(5);
        pack_unpack_u16(6);
        pack_unpack_u16(7);
        pack_unpack_u16(8);
        pack_unpack_u16(9);
        pack_unpack_u16(10);
        pack_unpack_u16(11);
        pack_unpack_u16(12);
        pack_unpack_u16(13);
        pack_unpack_u16(14);
        pack_unpack_u16(15);
        pack_unpack_u16(16);

        pack_unpack_u32(0);
        pack_unpack_u32(1);
        pack_unpack_u32(2);
        pack_unpack_u32(3);
        pack_unpack_u32(4);
        pack_unpack_u32(5);
        pack_unpack_u32(6);
        pack_unpack_u32(7);
        pack_unpack_u32(8);
        pack_unpack_u32(9);
        pack_unpack_u32(10);
        pack_unpack_u32(11);
        pack_unpack_u32(12);
        pack_unpack_u32(13);
        pack_unpack_u32(14);
        pack_unpack_u32(15);
        pack_unpack_u32(16);
        pack_unpack_u32(17);
        pack_unpack_u32(18);
        pack_unpack_u32(19);
        pack_unpack_u32(20);
        pack_unpack_u32(21);
        pack_unpack_u32(22);
        pack_unpack_u32(23);
        pack_unpack_u32(24);
        pack_unpack_u32(25);
        pack_unpack_u32(26);
        pack_unpack_u32(27);
        pack_unpack_u32(28);
        pack_unpack_u32(29);
        pack_unpack_u32(30);
        pack_unpack_u32(31);
        pack_unpack_u32(32);

        pack_unpack_u64(0);
        pack_unpack_u64(1);
        pack_unpack_u64(2);
        pack_unpack_u64(3);
        pack_unpack_u64(4);
        pack_unpack_u64(5);
        pack_unpack_u64(6);
        pack_unpack_u64(7);
        pack_unpack_u64(8);
        pack_unpack_u64(9);
        pack_unpack_u64(10);
        pack_unpack_u64(11);
        pack_unpack_u64(12);
        pack_unpack_u64(13);
        pack_unpack_u64(14);
        pack_unpack_u64(15);
        pack_unpack_u64(16);
        pack_unpack_u64(17);
        pack_unpack_u64(18);
        pack_unpack_u64(19);
        pack_unpack_u64(20);
        pack_unpack_u64(21);
        pack_unpack_u64(22);
        pack_unpack_u64(23);
        pack_unpack_u64(24);
        pack_unpack_u64(25);
        pack_unpack_u64(26);
        pack_unpack_u64(27);
        pack_unpack_u64(28);
        pack_unpack_u64(29);
        pack_unpack_u64(30);
        pack_unpack_u64(31);
        pack_unpack_u64(32);
        pack_unpack_u64(33);
        pack_unpack_u64(34);
        pack_unpack_u64(35);
        pack_unpack_u64(36);
        pack_unpack_u64(37);
        pack_unpack_u64(38);
        pack_unpack_u64(39);
        pack_unpack_u64(40);
        pack_unpack_u64(41);
        pack_unpack_u64(42);
        pack_unpack_u64(43);
        pack_unpack_u64(44);
        pack_unpack_u64(45);
        pack_unpack_u64(46);
        pack_unpack_u64(47);
        pack_unpack_u64(48);
        pack_unpack_u64(49);
        pack_unpack_u64(50);
        pack_unpack_u64(51);
        pack_unpack_u64(52);
        pack_unpack_u64(53);
        pack_unpack_u64(54);
        pack_unpack_u64(55);
        pack_unpack_u64(56);
        pack_unpack_u64(57);
        pack_unpack_u64(58);
        pack_unpack_u64(59);
        pack_unpack_u64(60);
        pack_unpack_u64(61);
        pack_unpack_u64(62);
        pack_unpack_u64(63);
        pack_unpack_u64(64);
    }

    fn unchecked_pack_unpack_u8(bit_width: usize) {
        let mut values = [0u8; 1024];
        let mut rng = XorShift::new(123456789);
        for value in &mut values {
            *value = (rng.next() % (1 << bit_width)) as u8;
        }
        let mut packed = vec![0; 1024 * bit_width / 8];
        // SAFETY: `values` holds 1024 values and `packed` holds `1024 * W / T`.
        unsafe {
            BitPacking::unchecked_pack(bit_width, &values, &mut packed);
        }
        let mut output = [0; 1024];
        // SAFETY: `packed` holds `1024 * W / T` values and `output` holds 1024.
        unsafe { BitPacking::unchecked_unpack(bit_width, &packed, &mut output) };
        assert_eq!(values, output);
    }

    fn unchecked_pack_unpack_u16(bit_width: usize) {
        let mut values = [0u16; 1024];
        let mut rng = XorShift::new(123456789);
        for value in &mut values {
            *value = (rng.next() % (1 << bit_width)) as u16;
        }
        let mut packed = vec![0; 1024 * bit_width / u16::T];
        // SAFETY: `values` holds 1024 values and `packed` holds `1024 * W / T`.
        unsafe {
            BitPacking::unchecked_pack(bit_width, &values, &mut packed);
        }
        let mut output = [0; 1024];
        // SAFETY: `packed` holds `1024 * W / T` values and `output` holds 1024.
        unsafe { BitPacking::unchecked_unpack(bit_width, &packed, &mut output) };
        assert_eq!(values, output);
    }

    fn unchecked_pack_unpack_u32(bit_width: usize) {
        let mut values = [0u32; 1024];
        let mut rng = XorShift::new(123456789);
        for value in &mut values {
            *value = (rng.next() % (1 << bit_width)) as u32;
        }
        let mut packed = vec![0; 1024 * bit_width / u32::T];
        // SAFETY: `values` holds 1024 values and `packed` holds `1024 * W / T`.
        unsafe {
            BitPacking::unchecked_pack(bit_width, &values, &mut packed);
        }
        let mut output = [0; 1024];
        // SAFETY: `packed` holds `1024 * W / T` values and `output` holds 1024.
        unsafe { BitPacking::unchecked_unpack(bit_width, &packed, &mut output) };
        assert_eq!(values, output);
    }

    fn unchecked_pack_unpack_u64(bit_width: usize) {
        let mut values = [0u64; 1024];
        let mut rng = XorShift::new(123456789);
        if bit_width == 64 {
            for value in &mut values {
                *value = rng.next();
            }
        } else {
            for value in &mut values {
                *value = rng.next() % (1 << bit_width);
            }
        }
        let mut packed = vec![0; 1024 * bit_width / u64::T];
        // SAFETY: `values` holds 1024 values and `packed` holds `1024 * W / T`.
        unsafe {
            BitPacking::unchecked_pack(bit_width, &values, &mut packed);
        }
        let mut output = [0; 1024];
        // SAFETY: `packed` holds `1024 * W / T` values and `output` holds 1024.
        unsafe { BitPacking::unchecked_unpack(bit_width, &packed, &mut output) };
        assert_eq!(values, output);
    }

    #[test]
    fn test_unchecked_pack() {
        let input = array::from_fn(|i| i as u32);
        let mut packed = [0; 320];
        // SAFETY: `input` holds 1024 values and `packed` holds 1024 * 10 / 32 = 320.
        unsafe { BitPacking::unchecked_pack(10, &input, &mut packed) };
        let mut output = [0; 1024];
        // SAFETY: `packed` holds 320 values and `output` holds 1024.
        unsafe { BitPacking::unchecked_unpack(10, &packed, &mut output) };
        assert_eq!(input, output);

        unchecked_pack_unpack_u8(1);
        unchecked_pack_unpack_u8(2);
        unchecked_pack_unpack_u8(3);
        unchecked_pack_unpack_u8(4);
        unchecked_pack_unpack_u8(5);
        unchecked_pack_unpack_u8(6);
        unchecked_pack_unpack_u8(7);
        unchecked_pack_unpack_u8(8);

        unchecked_pack_unpack_u16(1);
        unchecked_pack_unpack_u16(2);
        unchecked_pack_unpack_u16(3);
        unchecked_pack_unpack_u16(4);
        unchecked_pack_unpack_u16(5);
        unchecked_pack_unpack_u16(6);
        unchecked_pack_unpack_u16(7);
        unchecked_pack_unpack_u16(8);
        unchecked_pack_unpack_u16(9);
        unchecked_pack_unpack_u16(10);
        unchecked_pack_unpack_u16(11);
        unchecked_pack_unpack_u16(12);
        unchecked_pack_unpack_u16(13);
        unchecked_pack_unpack_u16(14);
        unchecked_pack_unpack_u16(15);
        unchecked_pack_unpack_u16(16);

        unchecked_pack_unpack_u32(1);
        unchecked_pack_unpack_u32(2);
        unchecked_pack_unpack_u32(3);
        unchecked_pack_unpack_u32(4);
        unchecked_pack_unpack_u32(5);
        unchecked_pack_unpack_u32(6);
        unchecked_pack_unpack_u32(7);
        unchecked_pack_unpack_u32(8);
        unchecked_pack_unpack_u32(9);
        unchecked_pack_unpack_u32(10);
        unchecked_pack_unpack_u32(11);
        unchecked_pack_unpack_u32(12);
        unchecked_pack_unpack_u32(13);
        unchecked_pack_unpack_u32(14);
        unchecked_pack_unpack_u32(15);
        unchecked_pack_unpack_u32(16);
        unchecked_pack_unpack_u32(17);
        unchecked_pack_unpack_u32(18);
        unchecked_pack_unpack_u32(19);
        unchecked_pack_unpack_u32(20);
        unchecked_pack_unpack_u32(21);
        unchecked_pack_unpack_u32(22);
        unchecked_pack_unpack_u32(23);
        unchecked_pack_unpack_u32(24);
        unchecked_pack_unpack_u32(25);
        unchecked_pack_unpack_u32(26);
        unchecked_pack_unpack_u32(27);
        unchecked_pack_unpack_u32(28);
        unchecked_pack_unpack_u32(29);
        unchecked_pack_unpack_u32(30);
        unchecked_pack_unpack_u32(31);
        unchecked_pack_unpack_u32(32);

        unchecked_pack_unpack_u64(1);
        unchecked_pack_unpack_u64(2);
        unchecked_pack_unpack_u64(3);
        unchecked_pack_unpack_u64(4);
        unchecked_pack_unpack_u64(5);
        unchecked_pack_unpack_u64(6);
        unchecked_pack_unpack_u64(7);
        unchecked_pack_unpack_u64(8);
        unchecked_pack_unpack_u64(9);
        unchecked_pack_unpack_u64(10);
        unchecked_pack_unpack_u64(11);
        unchecked_pack_unpack_u64(12);
        unchecked_pack_unpack_u64(13);
        unchecked_pack_unpack_u64(14);
        unchecked_pack_unpack_u64(15);
        unchecked_pack_unpack_u64(16);
        unchecked_pack_unpack_u64(17);
        unchecked_pack_unpack_u64(18);
        unchecked_pack_unpack_u64(19);
        unchecked_pack_unpack_u64(20);
        unchecked_pack_unpack_u64(21);
        unchecked_pack_unpack_u64(22);
        unchecked_pack_unpack_u64(23);
        unchecked_pack_unpack_u64(24);
        unchecked_pack_unpack_u64(25);
        unchecked_pack_unpack_u64(26);
        unchecked_pack_unpack_u64(27);
        unchecked_pack_unpack_u64(28);
        unchecked_pack_unpack_u64(29);
        unchecked_pack_unpack_u64(30);
        unchecked_pack_unpack_u64(31);
        unchecked_pack_unpack_u64(32);
        unchecked_pack_unpack_u64(33);
        unchecked_pack_unpack_u64(34);
        unchecked_pack_unpack_u64(35);
        unchecked_pack_unpack_u64(36);
        unchecked_pack_unpack_u64(37);
        unchecked_pack_unpack_u64(38);
        unchecked_pack_unpack_u64(39);
        unchecked_pack_unpack_u64(40);
        unchecked_pack_unpack_u64(41);
        unchecked_pack_unpack_u64(42);
        unchecked_pack_unpack_u64(43);
        unchecked_pack_unpack_u64(44);
        unchecked_pack_unpack_u64(45);
        unchecked_pack_unpack_u64(46);
        unchecked_pack_unpack_u64(47);
        unchecked_pack_unpack_u64(48);
        unchecked_pack_unpack_u64(49);
        unchecked_pack_unpack_u64(50);
        unchecked_pack_unpack_u64(51);
        unchecked_pack_unpack_u64(52);
        unchecked_pack_unpack_u64(53);
        unchecked_pack_unpack_u64(54);
        unchecked_pack_unpack_u64(55);
        unchecked_pack_unpack_u64(56);
        unchecked_pack_unpack_u64(57);
        unchecked_pack_unpack_u64(58);
        unchecked_pack_unpack_u64(59);
        unchecked_pack_unpack_u64(60);
        unchecked_pack_unpack_u64(61);
        unchecked_pack_unpack_u64(62);
        unchecked_pack_unpack_u64(63);
        unchecked_pack_unpack_u64(64);
    }

    #[test]
    fn test_unchecked_unpack_single_exhaustive() {
        let mut rng = XorShift::new(0x9E37_79B9);

        for width in 0..=8 {
            let mut values = [0u8; 1024];
            if width > 0 {
                let mask = if width == 8 {
                    u8::MAX
                } else {
                    (1u8 << width) - 1
                };
                for v in &mut values {
                    *v = (rng.next() as u8) & mask;
                }
            }
            let mut packed = vec![0u8; 1024 * width / u8::T];
            // SAFETY: `values` has 1024 elements, `width <= 8`, and `packed` has exact length `1024 * width / 8`.
            unsafe { BitPacking::unchecked_pack(width, &values, &mut packed) };
            for (idx, &expected) in values.iter().enumerate() {
                // SAFETY: `idx < 1024`, `width <= 8`, and `packed` holds `1024 * width / 8` words.
                let actual = unsafe { BitPacking::unchecked_unpack_single(width, &packed, idx) };
                assert_eq!(actual, expected, "u8 mismatch at width={width}, idx={idx}");
            }
        }

        for width in 0..=16 {
            let mut values = [0u16; 1024];
            if width > 0 {
                let mask = if width == 16 {
                    u16::MAX
                } else {
                    (1u16 << width) - 1
                };
                for v in &mut values {
                    *v = (rng.next() as u16) & mask;
                }
            }
            let mut packed = vec![0u16; 1024 * width / u16::T];
            // SAFETY: `values` has 1024 elements, `width <= 16`, and `packed` has exact length `1024 * width / 16`.
            unsafe { BitPacking::unchecked_pack(width, &values, &mut packed) };
            for (idx, &expected) in values.iter().enumerate() {
                // SAFETY: `idx < 1024`, `width <= 16`, and `packed` holds `1024 * width / 16` words.
                let actual = unsafe { BitPacking::unchecked_unpack_single(width, &packed, idx) };
                assert_eq!(actual, expected, "u16 mismatch at width={width}, idx={idx}");
            }
        }

        for width in 0..=32 {
            let mut values = [0u32; 1024];
            if width > 0 {
                let mask = if width == 32 {
                    u32::MAX
                } else {
                    (1u32 << width) - 1
                };
                for v in &mut values {
                    *v = (rng.next() as u32) & mask;
                }
            }
            let mut packed = vec![0u32; 1024 * width / u32::T];
            // SAFETY: `values` has 1024 elements, `width <= 32`, and `packed` has exact length `1024 * width / 32`.
            unsafe { BitPacking::unchecked_pack(width, &values, &mut packed) };
            for (idx, &expected) in values.iter().enumerate() {
                // SAFETY: `idx < 1024`, `width <= 32`, and `packed` holds `1024 * width / 32` words.
                let actual = unsafe { BitPacking::unchecked_unpack_single(width, &packed, idx) };
                assert_eq!(actual, expected, "u32 mismatch at width={width}, idx={idx}");
            }
        }

        for width in 0..=64 {
            let mut values = [0u64; 1024];
            if width > 0 {
                let mask = if width == 64 {
                    u64::MAX
                } else {
                    (1u64 << width) - 1
                };
                for v in &mut values {
                    *v = rng.next() & mask;
                }
            }
            let mut packed = vec![0u64; 1024 * width / u64::T];
            // SAFETY: `values` has 1024 elements, `width <= 64`, and `packed` has exact length `1024 * width / 64`.
            unsafe { BitPacking::unchecked_pack(width, &values, &mut packed) };
            for (idx, &expected) in values.iter().enumerate() {
                // SAFETY: `idx < 1024`, `width <= 64`, and `packed` holds `1024 * width / 64` words.
                let actual = unsafe { BitPacking::unchecked_unpack_single(width, &packed, idx) };
                assert_eq!(actual, expected, "u64 mismatch at width={width}, idx={idx}");
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[allow(clippy::identity_op)]
    fn test_x86_simd_backends_match_scalar_unaligned_and_dirty_upper_bits() {
        let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
        let has_avx512 = std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl");

        let mut rng = XorShift::new(0xDEAD_BEEF_CAFE_BABEu64);

        // u8: widths 0..=8 with unaligned (+1 element) slices and dirty upper bits
        for w in 0..=8usize {
            let mask: u8 = if w == 0 {
                0
            } else if w == 8 {
                u8::MAX
            } else {
                (1u8 << w) - 1
            };
            let mut dirty_in = vec![0u8; 1025];
            let mut expected_clean = [0u8; 1024];
            for i in 0..1024 {
                let r = rng.next() as u8;
                dirty_in[i + 1] = r;
                expected_clean[i] = r & mask;
            }
            let packed_len = 128 * w;
            let mut scalar_packed = vec![MaybeUninit::<u8>::uninit(); packed_len];
            seq_macro::seq!(BW in 1..=8 {
                match w {
                    0 => {}
                    #(BW => super::pack_8_~BW(
                        array_ref![dirty_in, 1, 1024],
                        array_mut_ref![scalar_packed, 0, 128 * BW],
                    ),)*
                    _ => unreachable!(),
                }
            });
            // SAFETY: every element of `scalar_packed` was initialized above.
            let expected_packed = unsafe {
                core::slice::from_raw_parts(scalar_packed.as_ptr().cast::<u8>(), packed_len)
            };

            if has_avx2 {
                let mut packed_buf = vec![MaybeUninit::<u8>::new(0xAA); packed_len + 1];
                // SAFETY: `avx2` is detected and slice lengths match `w`.
                unsafe { simd_x86::avx2::pack_u8(w, &dirty_in[1..], &mut packed_buf[1..]) };
                // SAFETY: `packed_buf[1..]` was initialized.
                let got_packed = unsafe {
                    core::slice::from_raw_parts(packed_buf[1..].as_ptr().cast::<u8>(), packed_len)
                };
                assert_eq!(
                    got_packed, expected_packed,
                    "avx2 u8 pack mismatch at w={w}"
                );

                let mut out_buf = vec![MaybeUninit::<u8>::new(0x55); 1025];
                // SAFETY: `avx2` is detected and slice lengths match `w`.
                unsafe { simd_x86::avx2::unpack_u8(w, got_packed, &mut out_buf[1..]) };
                // SAFETY: `out_buf[1..]` was initialized.
                let got_unpacked = unsafe {
                    core::slice::from_raw_parts(out_buf[1..].as_ptr().cast::<u8>(), 1024)
                };
                assert_eq!(
                    got_unpacked, &expected_clean,
                    "avx2 u8 unpack mismatch at w={w}"
                );
            }

            if has_avx512 {
                let mut packed_buf = vec![MaybeUninit::<u8>::new(0xAA); packed_len + 1];
                // SAFETY: `avx512f/bw/vl` are detected and slice lengths match `w`.
                unsafe { simd_x86::avx512::pack_u8(w, &dirty_in[1..], &mut packed_buf[1..]) };
                // SAFETY: `packed_buf[1..]` was initialized.
                let got_packed = unsafe {
                    core::slice::from_raw_parts(packed_buf[1..].as_ptr().cast::<u8>(), packed_len)
                };
                assert_eq!(
                    got_packed, expected_packed,
                    "avx512 u8 pack mismatch at w={w}"
                );

                let mut out_buf = vec![MaybeUninit::<u8>::new(0x55); 1025];
                // SAFETY: `avx512f/bw/vl` are detected and slice lengths match `w`.
                unsafe { simd_x86::avx512::unpack_u8(w, got_packed, &mut out_buf[1..]) };
                // SAFETY: `out_buf[1..]` was initialized.
                let got_unpacked = unsafe {
                    core::slice::from_raw_parts(out_buf[1..].as_ptr().cast::<u8>(), 1024)
                };
                assert_eq!(
                    got_unpacked, &expected_clean,
                    "avx512 u8 unpack mismatch at w={w}"
                );
            }
        }

        // u16: widths 0..=16
        for w in 0..=16usize {
            let mask: u16 = match w {
                0 => 0,
                16 => u16::MAX,
                _ => (1u16 << w) - 1,
            };
            let mut dirty_in = vec![0u16; 1025];
            let mut expected_clean = [0u16; 1024];
            for i in 0..1024 {
                let r = rng.next() as u16;
                dirty_in[i + 1] = r;
                expected_clean[i] = r & mask;
            }
            let packed_len = 64 * w;
            let mut scalar_packed = vec![MaybeUninit::<u16>::uninit(); packed_len];
            seq_macro::seq!(BW in 1..=16 {
                match w {
                    0 => {}
                    #(BW => super::pack_16_~BW(
                        array_ref![dirty_in, 1, 1024],
                        array_mut_ref![scalar_packed, 0, 64 * BW],
                    ),)*
                    _ => unreachable!(),
                }
            });
            // SAFETY: `scalar_packed` was initialized above.
            let expected_packed = unsafe {
                core::slice::from_raw_parts(scalar_packed.as_ptr().cast::<u16>(), packed_len)
            };

            if has_avx2 {
                let mut packed_buf = vec![MaybeUninit::<u16>::new(0xAAAA); packed_len + 1];
                // SAFETY: `avx2` is detected and slice lengths match `w`.
                unsafe { simd_x86::avx2::pack_u16(w, &dirty_in[1..], &mut packed_buf[1..]) };
                // SAFETY: `packed_buf[1..]` was initialized.
                let got_packed = unsafe {
                    core::slice::from_raw_parts(packed_buf[1..].as_ptr().cast::<u16>(), packed_len)
                };
                assert_eq!(
                    got_packed, expected_packed,
                    "avx2 u16 pack mismatch at w={w}"
                );

                let mut out_buf = vec![MaybeUninit::<u16>::new(0x5555); 1025];
                // SAFETY: `avx2` is detected and slice lengths match `w`.
                unsafe { simd_x86::avx2::unpack_u16(w, got_packed, &mut out_buf[1..]) };
                // SAFETY: `out_buf[1..]` was initialized.
                let got_unpacked = unsafe {
                    core::slice::from_raw_parts(out_buf[1..].as_ptr().cast::<u16>(), 1024)
                };
                assert_eq!(
                    got_unpacked, &expected_clean,
                    "avx2 u16 unpack mismatch at w={w}"
                );
            }

            if has_avx512 {
                let mut packed_buf = vec![MaybeUninit::<u16>::new(0xAAAA); packed_len + 1];
                // SAFETY: `avx512f/bw/vl` are detected and slice lengths match `w`.
                unsafe { simd_x86::avx512::pack_u16(w, &dirty_in[1..], &mut packed_buf[1..]) };
                // SAFETY: `packed_buf[1..]` was initialized.
                let got_packed = unsafe {
                    core::slice::from_raw_parts(packed_buf[1..].as_ptr().cast::<u16>(), packed_len)
                };
                assert_eq!(
                    got_packed, expected_packed,
                    "avx512 u16 pack mismatch at w={w}"
                );

                let mut out_buf = vec![MaybeUninit::<u16>::new(0x5555); 1025];
                // SAFETY: `avx512f/bw/vl` are detected and slice lengths match `w`.
                unsafe { simd_x86::avx512::unpack_u16(w, got_packed, &mut out_buf[1..]) };
                // SAFETY: `out_buf[1..]` was initialized.
                let got_unpacked = unsafe {
                    core::slice::from_raw_parts(out_buf[1..].as_ptr().cast::<u16>(), 1024)
                };
                assert_eq!(
                    got_unpacked, &expected_clean,
                    "avx512 u16 unpack mismatch at w={w}"
                );
            }
        }

        // u32: widths 0..=32
        for w in 0..=32usize {
            let mask: u32 = match w {
                0 => 0,
                32 => u32::MAX,
                _ => (1u32 << w) - 1,
            };
            let mut dirty_in = vec![0u32; 1025];
            let mut expected_clean = [0u32; 1024];
            for i in 0..1024 {
                let r = rng.next() as u32;
                dirty_in[i + 1] = r;
                expected_clean[i] = r & mask;
            }
            let packed_len = 32 * w;
            let mut scalar_packed = vec![MaybeUninit::<u32>::uninit(); packed_len];
            seq_macro::seq!(BW in 1..=32 {
                match w {
                    0 => {}
                    #(BW => super::pack_32_~BW(
                        array_ref![dirty_in, 1, 1024],
                        array_mut_ref![scalar_packed, 0, 32 * BW],
                    ),)*
                    _ => unreachable!(),
                }
            });
            // SAFETY: `scalar_packed` was initialized above.
            let expected_packed = unsafe {
                core::slice::from_raw_parts(scalar_packed.as_ptr().cast::<u32>(), packed_len)
            };

            if has_avx2 {
                let mut packed_buf = vec![MaybeUninit::<u32>::new(0xAAAA_AAAA); packed_len + 1];
                // SAFETY: `avx2` is detected and slice lengths match `w`.
                unsafe { simd_x86::avx2::pack_u32(w, &dirty_in[1..], &mut packed_buf[1..]) };
                // SAFETY: `packed_buf[1..]` was initialized.
                let got_packed = unsafe {
                    core::slice::from_raw_parts(packed_buf[1..].as_ptr().cast::<u32>(), packed_len)
                };
                assert_eq!(
                    got_packed, expected_packed,
                    "avx2 u32 pack mismatch at w={w}"
                );

                let mut out_buf = vec![MaybeUninit::<u32>::new(0x5555_5555); 1025];
                // SAFETY: `avx2` is detected and slice lengths match `w`.
                unsafe { simd_x86::avx2::unpack_u32(w, got_packed, &mut out_buf[1..]) };
                // SAFETY: `out_buf[1..]` was initialized.
                let got_unpacked = unsafe {
                    core::slice::from_raw_parts(out_buf[1..].as_ptr().cast::<u32>(), 1024)
                };
                assert_eq!(
                    got_unpacked, &expected_clean,
                    "avx2 u32 unpack mismatch at w={w}"
                );
            }

            if has_avx512 {
                let mut packed_buf = vec![MaybeUninit::<u32>::new(0xAAAA_AAAA); packed_len + 1];
                // SAFETY: `avx512f/bw/vl` are detected and slice lengths match `w`.
                unsafe { simd_x86::avx512::pack_u32(w, &dirty_in[1..], &mut packed_buf[1..]) };
                // SAFETY: `packed_buf[1..]` was initialized.
                let got_packed = unsafe {
                    core::slice::from_raw_parts(packed_buf[1..].as_ptr().cast::<u32>(), packed_len)
                };
                assert_eq!(
                    got_packed, expected_packed,
                    "avx512 u32 pack mismatch at w={w}"
                );

                let mut out_buf = vec![MaybeUninit::<u32>::new(0x5555_5555); 1025];
                // SAFETY: `avx512f/bw/vl` are detected and slice lengths match `w`.
                unsafe { simd_x86::avx512::unpack_u32(w, got_packed, &mut out_buf[1..]) };
                // SAFETY: `out_buf[1..]` was initialized.
                let got_unpacked = unsafe {
                    core::slice::from_raw_parts(out_buf[1..].as_ptr().cast::<u32>(), 1024)
                };
                assert_eq!(
                    got_unpacked, &expected_clean,
                    "avx512 u32 unpack mismatch at w={w}"
                );
            }
        }

        // u64: widths 0..=64
        for w in 0..=64usize {
            let mask: u64 = match w {
                0 => 0,
                64 => u64::MAX,
                _ => (1u64 << w) - 1,
            };
            let mut dirty_in = vec![0u64; 1025];
            let mut expected_clean = [0u64; 1024];
            for i in 0..1024 {
                let r = rng.next();
                dirty_in[i + 1] = r;
                expected_clean[i] = r & mask;
            }
            let packed_len = 16 * w;
            let mut scalar_packed = vec![MaybeUninit::<u64>::uninit(); packed_len];
            seq_macro::seq!(BW in 1..=64 {
                match w {
                    0 => {}
                    #(BW => super::pack_64_~BW(
                        array_ref![dirty_in, 1, 1024],
                        array_mut_ref![scalar_packed, 0, 16 * BW],
                    ),)*
                    _ => unreachable!(),
                }
            });
            // SAFETY: `scalar_packed` was initialized above.
            let expected_packed = unsafe {
                core::slice::from_raw_parts(scalar_packed.as_ptr().cast::<u64>(), packed_len)
            };

            if has_avx2 {
                let mut packed_buf =
                    vec![MaybeUninit::<u64>::new(0xAAAA_AAAA_AAAA_AAAA); packed_len + 1];
                // SAFETY: `avx2` is detected and slice lengths match `w`.
                unsafe { simd_x86::avx2::pack_u64(w, &dirty_in[1..], &mut packed_buf[1..]) };
                // SAFETY: `packed_buf[1..]` was initialized.
                let got_packed = unsafe {
                    core::slice::from_raw_parts(packed_buf[1..].as_ptr().cast::<u64>(), packed_len)
                };
                assert_eq!(
                    got_packed, expected_packed,
                    "avx2 u64 pack mismatch at w={w}"
                );

                let mut out_buf = vec![MaybeUninit::<u64>::new(0x5555_5555_5555_5555); 1025];
                // SAFETY: `avx2` is detected and slice lengths match `w`.
                unsafe { simd_x86::avx2::unpack_u64(w, got_packed, &mut out_buf[1..]) };
                // SAFETY: `out_buf[1..]` was initialized.
                let got_unpacked = unsafe {
                    core::slice::from_raw_parts(out_buf[1..].as_ptr().cast::<u64>(), 1024)
                };
                assert_eq!(
                    got_unpacked, &expected_clean,
                    "avx2 u64 unpack mismatch at w={w}"
                );
            }

            if has_avx512 {
                let mut packed_buf =
                    vec![MaybeUninit::<u64>::new(0xAAAA_AAAA_AAAA_AAAA); packed_len + 1];
                // SAFETY: `avx512f/bw/vl` are detected and slice lengths match `w`.
                unsafe { simd_x86::avx512::pack_u64(w, &dirty_in[1..], &mut packed_buf[1..]) };
                // SAFETY: `packed_buf[1..]` was initialized.
                let got_packed = unsafe {
                    core::slice::from_raw_parts(packed_buf[1..].as_ptr().cast::<u64>(), packed_len)
                };
                assert_eq!(
                    got_packed, expected_packed,
                    "avx512 u64 pack mismatch at w={w}"
                );

                let mut out_buf = vec![MaybeUninit::<u64>::new(0x5555_5555_5555_5555); 1025];
                // SAFETY: `avx512f/bw/vl` are detected and slice lengths match `w`.
                unsafe { simd_x86::avx512::unpack_u64(w, got_packed, &mut out_buf[1..]) };
                // SAFETY: `out_buf[1..]` was initialized.
                let got_unpacked = unsafe {
                    core::slice::from_raw_parts(out_buf[1..].as_ptr().cast::<u64>(), 1024)
                };
                assert_eq!(
                    got_unpacked, &expected_clean,
                    "avx512 u64 unpack mismatch at w={w}"
                );
            }
        }
    }

    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    ))]
    #[test]
    #[allow(clippy::identity_op)]
    fn test_aarch64_neon_matches_scalar_unaligned_and_dirty_upper_bits() {
        let mut rng = XorShift::new(0xDEAD_BEEF_CAFE_BABEu64);

        macro_rules! verify_ty {
            ($ty:ty, $bits:literal, $max_pack_w:literal, $pack_prefix:ident, $try_pack:ident, $try_unpack:ident, $pack_sentinel:expr, $unpack_sentinel:expr, $label:literal) => {{
                for w in 0..=$bits {
                    let mask: $ty = if w == 0 {
                        0
                    } else if w == $bits {
                        <$ty>::MAX
                    } else {
                        ((1 as $ty) << w) - 1
                    };
                    let mut dirty_in = vec![0 as $ty; 1025];
                    let mut expected_clean = [0 as $ty; 1024];
                    for i in 0..1024 {
                        let r = rng.next() as $ty;
                        dirty_in[i + 1] = r;
                        expected_clean[i] = r & mask;
                    }
                    let packed_len = 128 * w / core::mem::size_of::<$ty>();
                    let mut scalar_packed = vec![MaybeUninit::<$ty>::uninit(); packed_len];
                    seq_macro::seq!(BW in 1..=$bits {
                        match w {
                            0 => {}
                            #(BW => super::$pack_prefix~BW(
                                array_ref![dirty_in, 1, 1024],
                                array_mut_ref![scalar_packed, 0, 1024 * BW / $bits],
                            ),)*
                            _ => unreachable!(),
                        }
                    });
                    // SAFETY: every element of `scalar_packed` was initialized above.
                    let expected_packed = unsafe {
                        core::slice::from_raw_parts(
                            scalar_packed.as_ptr().cast::<$ty>(),
                            packed_len,
                        )
                    };

                    let mut packed_buf = vec![MaybeUninit::<$ty>::new($pack_sentinel); packed_len + 1];
                    // SAFETY: slice lengths match `w`.
                    let neon_packed = unsafe {
                        simd_aarch64::$try_pack(w, &dirty_in[1..], &mut packed_buf[1..])
                    };
                    let expect_pack_neon = (1..=$max_pack_w).contains(&w);
                    assert_eq!(
                        neon_packed, expect_pack_neon,
                        "neon {} pack coverage mismatch at w={w}",
                        $label
                    );
                    if neon_packed {
                        // SAFETY: `packed_buf[1..]` was initialized by NEON kernel.
                        let got_packed = unsafe {
                            core::slice::from_raw_parts(
                                packed_buf[1..].as_ptr().cast::<$ty>(),
                                packed_len,
                            )
                        };
                        assert_eq!(
                            got_packed, expected_packed,
                            "neon {} pack mismatch at w={w}",
                            $label
                        );
                        // Ensure preceding sentinel slot was not overwritten.
                        // SAFETY: sentinel element was initialized to `$pack_sentinel`.
                        assert_eq!(unsafe { packed_buf[0].assume_init() }, $pack_sentinel);
                    }

                    let mut out_buf = vec![MaybeUninit::<$ty>::new($unpack_sentinel); 1025];
                    // SAFETY: slice lengths match `w`.
                    let neon_unpacked = unsafe {
                        simd_aarch64::$try_unpack(w, expected_packed, &mut out_buf[1..])
                    };
                    let expect_unpack_neon = (1..=$bits).contains(&w);
                    assert_eq!(
                        neon_unpacked, expect_unpack_neon,
                        "neon {} unpack coverage mismatch at w={w}",
                        $label
                    );
                    if neon_unpacked {
                        // SAFETY: `out_buf[1..]` was initialized by NEON kernel.
                        let got_unpacked = unsafe {
                            core::slice::from_raw_parts(
                                out_buf[1..].as_ptr().cast::<$ty>(),
                                1024,
                            )
                        };
                        assert_eq!(
                            got_unpacked, &expected_clean,
                            "neon {} unpack mismatch at w={w}",
                            $label
                        );
                        // Ensure preceding sentinel slot was not overwritten.
                        // SAFETY: sentinel element was initialized to `$unpack_sentinel`.
                        assert_eq!(unsafe { out_buf[0].assume_init() }, $unpack_sentinel);
                    }

                    // Also verify public dispatch path matches scalar for every width.
                    let mut disp_packed = vec![MaybeUninit::<$ty>::new($pack_sentinel); packed_len + 1];
                    // SAFETY: slice lengths match `w`.
                    unsafe {
                        <$ty as BitPackingUninit>::unchecked_pack_uninit(
                            w,
                            &dirty_in[1..],
                            &mut disp_packed[1..],
                        );
                    }
                    // SAFETY: `disp_packed[1..]` was initialized.
                    let got_disp_packed = unsafe {
                        core::slice::from_raw_parts(
                            disp_packed[1..].as_ptr().cast::<$ty>(),
                            packed_len,
                        )
                    };
                    assert_eq!(
                        got_disp_packed, expected_packed,
                        "dispatch {} pack mismatch at w={w}",
                        $label
                    );
                    let mut disp_out = vec![MaybeUninit::<$ty>::new($unpack_sentinel); 1025];
                    // SAFETY: slice lengths match `w`.
                    unsafe {
                        <$ty as BitPackingUninit>::unchecked_unpack_uninit(
                            w,
                            got_disp_packed,
                            &mut disp_out[1..],
                        );
                    }
                    // SAFETY: `disp_out[1..]` was initialized.
                    let got_disp_out = unsafe {
                        core::slice::from_raw_parts(
                            disp_out[1..].as_ptr().cast::<$ty>(),
                            1024,
                        )
                    };
                    assert_eq!(
                        got_disp_out, &expected_clean,
                        "dispatch {} unpack mismatch at w={w}",
                        $label
                    );
                }
            }};
        }

        verify_ty!(
            u16,
            16,
            15,
            pack_16_,
            try_pack_u16,
            try_unpack_u16,
            0xAAAAu16,
            0x5555u16,
            "u16"
        );
        verify_ty!(
            u32,
            32,
            31,
            pack_32_,
            try_pack_u32,
            try_unpack_u32,
            0xAAAA_AAAAu32,
            0x5555_5555u32,
            "u32"
        );
        verify_ty!(
            u64,
            64,
            48,
            pack_64_,
            try_pack_u64,
            try_unpack_u64,
            0xAAAA_AAAA_AAAA_AAAAu64,
            0x5555_5555_5555_5555u64,
            "u64"
        );
    }
}
