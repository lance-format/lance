// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Explicit aarch64 little-endian NEON FastLanes bitpacking kernels for `u16`, `u32`, and `u64`.
//!
//! Each FastLanes virtual row spans 1024 bits (128 bytes) regardless of lane width
//! (`64 x u16`, `32 x u32`, or `16 x u64`). Representing a 128-byte row explicitly as
//! eight 128-bit NEON registers lets the compiler keep the running accumulator, current
//! input row, and shared bitmask live in the 32 architectural vector registers using fused
//! `SLI` (shift-left-and-insert) instructions.
//!
//! Only bit-widths that beat the scalar/LLVM-auto-vectorized fallback on aarch64 are
//! dispatched here:
//! - `u16`: pack `1..=15`, unpack `1..=16`
//! - `u32`: pack `1..=31`, unpack `1..=32`
//! - `u64`: pack `1..=48`, unpack `1..=64`
//!
//! `u8` (only 8 rows total) and wide `u64` pack widths (`49..=64`) stay on the scalar path.

use core::arch::aarch64::{
    uint16x8_t, uint32x4_t, uint64x2_t, vandq_u16, vandq_u32, vandq_u64, vdupq_n_u16, vdupq_n_u32,
    vdupq_n_u64, vld1q_u8, vreinterpretq_u8_u16, vreinterpretq_u8_u32, vreinterpretq_u8_u64,
    vreinterpretq_u16_u8, vreinterpretq_u32_u8, vreinterpretq_u64_u8, vshrq_n_u16, vshrq_n_u32,
    vshrq_n_u64, vsliq_n_u16, vsliq_n_u32, vsliq_n_u64, vst1q_u8,
};
use core::mem::MaybeUninit;

#[inline(always)]
const fn row_base(row: usize) -> usize {
    (crate::FL_ORDER[row / 8] * 16) + ((row % 8) * 128)
}

macro_rules! impl_neon_row_ops {
    (
        $vec:ident,
        $bits:literal,
        $reint_from_u8:ident,
        $reint_to_u8:ident,
        $and:ident,
        $shr:ident,
        $sli:ident,
        $load:ident,
        $store:ident,
        $and_row:ident,
        $shr_row:ident,
        $sli_row:ident
    ) => {
        #[inline(always)]
        unsafe fn $load<T>(base: *const T, offset: usize) -> [$vec; 8] {
            // SAFETY: Caller guarantees `base.add(offset)` has 128 readable bytes.
            // Loading through `*const u8` avoids stricter alignment assumptions on `T`.
            let p = unsafe { base.add(offset) }.cast::<u8>();
            // SAFETY: `p..p+128` is valid for reads; `vld1q_u8` accepts arbitrary byte alignment.
            unsafe {
                [
                    $reint_from_u8(vld1q_u8(p)),
                    $reint_from_u8(vld1q_u8(p.add(16))),
                    $reint_from_u8(vld1q_u8(p.add(32))),
                    $reint_from_u8(vld1q_u8(p.add(48))),
                    $reint_from_u8(vld1q_u8(p.add(64))),
                    $reint_from_u8(vld1q_u8(p.add(80))),
                    $reint_from_u8(vld1q_u8(p.add(96))),
                    $reint_from_u8(vld1q_u8(p.add(112))),
                ]
            }
        }

        #[inline(always)]
        unsafe fn $store<T>(base: *mut MaybeUninit<T>, offset: usize, v: [$vec; 8]) {
            // SAFETY: Caller guarantees `base.add(offset)` has 128 writable bytes.
            // Storing through `*mut u8` avoids stricter alignment assumptions on `T`.
            let p = unsafe { base.add(offset) }.cast::<u8>();
            // SAFETY: `p..p+128` is valid for writes; `vst1q_u8` accepts arbitrary byte alignment.
            unsafe {
                vst1q_u8(p, $reint_to_u8(v[0]));
                vst1q_u8(p.add(16), $reint_to_u8(v[1]));
                vst1q_u8(p.add(32), $reint_to_u8(v[2]));
                vst1q_u8(p.add(48), $reint_to_u8(v[3]));
                vst1q_u8(p.add(64), $reint_to_u8(v[4]));
                vst1q_u8(p.add(80), $reint_to_u8(v[5]));
                vst1q_u8(p.add(96), $reint_to_u8(v[6]));
                vst1q_u8(p.add(112), $reint_to_u8(v[7]));
            }
        }

        #[inline(always)]
        fn $and_row(a: [$vec; 8], mask: $vec) -> [$vec; 8] {
            let mut out = a;
            for v in &mut out {
                // SAFETY: NEON is guaranteed by the module `target_feature = "neon"` gate.
                *v = unsafe { $and(*v, mask) };
            }
            out
        }

        // NEON shifts only take immediates. Every caller passes a count that is constant
        // after inlining, so LLVM folds the `match` to a single `ushr`.
        #[inline(always)]
        fn $shr_row(a: [$vec; 8], count: usize) -> [$vec; 8] {
            let mut out = a;
            for v in &mut out {
                seq_macro::seq!(N in 1..$bits {
                    // SAFETY: NEON is guaranteed by the module gate.
                    *v = unsafe {
                        match count {
                            #(N => $shr::<N>(*v),)*
                            _ => unreachable!("shift count {count} out of range"),
                        }
                    };
                });
            }
            out
        }

        // Shift-left-and-insert: bits of `t` below `count` are kept. Folds like `$shr_row`.
        #[inline(always)]
        fn $sli_row(t: [$vec; 8], s: [$vec; 8], count: usize) -> [$vec; 8] {
            let mut out = t;
            for (v, s) in out.iter_mut().zip(s) {
                seq_macro::seq!(N in 1..$bits {
                    // SAFETY: NEON is guaranteed by the module gate.
                    *v = unsafe {
                        match count {
                            #(N => $sli::<N>(*v, s),)*
                            _ => unreachable!("shift count {count} out of range"),
                        }
                    };
                });
            }
            out
        }
    };
}

impl_neon_row_ops!(
    uint16x8_t,
    16,
    vreinterpretq_u16_u8,
    vreinterpretq_u8_u16,
    vandq_u16,
    vshrq_n_u16,
    vsliq_n_u16,
    load_row_u16,
    store_row_u16,
    and_row_u16,
    shr_row_u16,
    sli_row_u16
);
impl_neon_row_ops!(
    uint32x4_t,
    32,
    vreinterpretq_u32_u8,
    vreinterpretq_u8_u32,
    vandq_u32,
    vshrq_n_u32,
    vsliq_n_u32,
    load_row_u32,
    store_row_u32,
    and_row_u32,
    shr_row_u32,
    sli_row_u32
);
impl_neon_row_ops!(
    uint64x2_t,
    64,
    vreinterpretq_u64_u8,
    vreinterpretq_u8_u64,
    vandq_u64,
    vshrq_n_u64,
    vsliq_n_u64,
    load_row_u64,
    store_row_u64,
    and_row_u64,
    shr_row_u64,
    sli_row_u64
);

macro_rules! impl_neon_word_type {
    (
        $ty:ty,
        $bits:literal,
        $max_pack_w:literal,
        $lanes:literal,
        $load:ident,
        $store:ident,
        $splat:ident,
        $and_row:ident,
        $shr_row:ident,
        $sli_row:ident,
        $pack_fn:ident,
        $unpack_fn:ident,
        $unpack_full:ident,
        $pack_partial:ident,
        $unpack_partial:ident
    ) => {
        #[inline]
        unsafe fn $unpack_full(input: *const $ty, output: *mut MaybeUninit<$ty>) {
            seq_macro::seq!(row in 0..$bits {
                // SAFETY: `input` and `output` each hold 1024 elements, and both
                // `$lanes * row + $lanes` and `row_base(row) + $lanes` are `<= 1024`.
                unsafe {
                    let v = $load(input, $lanes * row);
                    $store(output, row_base(row), v);
                }
            });
        }

        // One generic function rather than one per width: the row arithmetic below is
        // constant for each `W`, so LLVM folds it and the unused branches.
        #[allow(unused_assignments)]
        #[inline]
        unsafe fn $pack_partial<const W: usize>(input: *const $ty, output: *mut MaybeUninit<$ty>) {
            const { assert!(W > 0 && W < $bits) };
            // SAFETY: NEON is guaranteed by the module `target_feature = "neon"` gate.
            let mask_w = unsafe { $splat(((1 as $ty) << W) - 1) };
            // SAFETY: `input` holds 1024 elements.
            let mut tmp = $and_row(unsafe { $load(input, 0) }, mask_w);

            seq_macro::seq!(row in 1..$bits {
                {
                    let curr_word = (row * W) / $bits;
                    let next_word = ((row + 1) * W) / $bits;
                    let shift = (row * W) % $bits;
                    let rem_bits = ((row + 1) * W) % $bits;
                    let low_shift = W.saturating_sub(rem_bits);

                    // SAFETY: `input` holds 1024 elements and `row_base(row) + $lanes <= 1024`.
                    let raw = unsafe { $load(input, row_base(row)) };
                    if shift == 0 {
                        tmp = $and_row(raw, mask_w);
                    } else if next_word == curr_word {
                        // `tmp` holds valid bits below `shift`; `src` is masked to `W` bits.
                        tmp = $sli_row(tmp, $and_row(raw, mask_w), shift);
                    } else if rem_bits == 0 {
                        // `shift + W == $bits`: `sli` naturally discards bits `>= W`.
                        let packed_word = $sli_row(tmp, raw, shift);
                        // SAFETY: `output` holds `$lanes * W` elements and `curr_word < W`.
                        unsafe { $store(output, $lanes * curr_word, packed_word) };
                    } else {
                        let src = $and_row(raw, mask_w);
                        let packed_word = $sli_row(tmp, src, shift);
                        // SAFETY: `output` holds `$lanes * W` elements and `curr_word < W`.
                        unsafe { $store(output, $lanes * curr_word, packed_word) };
                        // `low_shift` is in `1..W` when `shift != 0 && rem_bits != 0`.
                        tmp = $shr_row(src, low_shift);
                    }
                }
            });
        }

        #[allow(unused_assignments)]
        #[inline]
        unsafe fn $unpack_partial<const W: usize>(input: *const $ty, output: *mut MaybeUninit<$ty>) {
            const { assert!(W > 0 && W < $bits) };
            // SAFETY: NEON is guaranteed by the module `target_feature = "neon"` gate.
            let mask_w = unsafe { $splat(((1 as $ty) << W) - 1) };
            // SAFETY: `input` holds `$lanes * W` elements (`W >= 1`).
            let mut src = unsafe { $load(input, 0) };
            // SAFETY: `output` holds 1024 elements.
            unsafe { $store(output, 0, $and_row(src, mask_w)) };

            seq_macro::seq!(row in 1..$bits {
                {
                    let curr_word = (row * W) / $bits;
                    let next_word = ((row + 1) * W) / $bits;
                    let shift = (row * W) % $bits;
                    let rem_bits = ((row + 1) * W) % $bits;
                    let cur_shift = W.saturating_sub(rem_bits);

                    if next_word == curr_word {
                        let elem = if shift == 0 {
                            $and_row(src, mask_w)
                        } else {
                            $and_row($shr_row(src, shift), mask_w)
                        };
                        // SAFETY: `output` holds 1024 elements and `row_base(row) + $lanes <= 1024`.
                        unsafe { $store(output, row_base(row), elem) };
                    } else if rem_bits == 0 {
                        // `shift + W == $bits`: logical right shift leaves exact `W` low bits.
                        let elem = $shr_row(src, shift);
                        // SAFETY: `output` holds 1024 elements and `row_base(row) + $lanes <= 1024`.
                        unsafe { $store(output, row_base(row), elem) };
                        if next_word < W {
                            // SAFETY: `input` holds `$lanes * W` elements and `next_word < W`.
                            src = unsafe { $load(input, $lanes * next_word) };
                        }
                    } else {
                        let low = $shr_row(src, shift);
                        // SAFETY: `input` holds `$lanes * W` elements and `next_word < W`.
                        src = unsafe { $load(input, $lanes * next_word) };
                        // `cur_shift` is in `1..W`; masking clears bits `>= W`.
                        let elem = $and_row($sli_row(low, src, cur_shift), mask_w);
                        // SAFETY: `output` holds 1024 elements and `row_base(row) + $lanes <= 1024`.
                        unsafe { $store(output, row_base(row), elem) };
                    }
                }
            });
        }

        /// Packs 1024 elements if `width` is covered by NEON; returns `false` to fall back to scalar.
        ///
        /// # Safety
        /// Caller must ensure `input.len() == 1024`, `output.len() == 128 * width / size_of::<T>()`,
        /// and `width <= T`.
        #[inline]
        pub unsafe fn $pack_fn(width: usize, input: &[$ty], output: &mut [MaybeUninit<$ty>]) -> bool {
            seq_macro::seq!(W in 1..=$max_pack_w {
                match width {
                    #(
                        W => {
                            // SAFETY: Caller verified slice lengths match `W`.
                            unsafe { $pack_partial::<W>(input.as_ptr(), output.as_mut_ptr()) };
                            true
                        }
                    )*
                    _ => false,
                }
            })
        }

        /// Unpacks 1024 elements if `width` is covered by NEON; returns `false` to fall back to scalar.
        ///
        /// # Safety
        /// Caller must ensure `input.len() == 128 * width / size_of::<T>()`, `output.len() == 1024`,
        /// and `width <= T`.
        #[inline]
        pub unsafe fn $unpack_fn(
            width: usize,
            input: &[$ty],
            output: &mut [MaybeUninit<$ty>],
        ) -> bool {
            seq_macro::seq!(W in 1..$bits {
                match width {
                    #(
                        W => {
                            // SAFETY: Caller verified slice lengths match `W`.
                            unsafe { $unpack_partial::<W>(input.as_ptr(), output.as_mut_ptr()) };
                            true
                        }
                    )*
                    $bits => {
                        // SAFETY: Caller verified slice lengths equal 1024.
                        unsafe { $unpack_full(input.as_ptr(), output.as_mut_ptr()) };
                        true
                    }
                    _ => false,
                }
            })
        }
    };
}

impl_neon_word_type!(
    u16,
    16,
    15,
    64,
    load_row_u16,
    store_row_u16,
    vdupq_n_u16,
    and_row_u16,
    shr_row_u16,
    sli_row_u16,
    try_pack_u16,
    try_unpack_u16,
    unpack_16_full,
    pack_16_partial,
    unpack_16_partial
);

impl_neon_word_type!(
    u32,
    32,
    31,
    32,
    load_row_u32,
    store_row_u32,
    vdupq_n_u32,
    and_row_u32,
    shr_row_u32,
    sli_row_u32,
    try_pack_u32,
    try_unpack_u32,
    unpack_32_full,
    pack_32_partial,
    unpack_32_partial
);

impl_neon_word_type!(
    u64,
    64,
    48,
    16,
    load_row_u64,
    store_row_u64,
    vdupq_n_u64,
    and_row_u64,
    shr_row_u64,
    sli_row_u64,
    try_pack_u64,
    try_unpack_u64,
    unpack_64_full,
    pack_64_partial,
    unpack_64_partial
);
