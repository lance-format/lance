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
    ($vec:ident, $reint_from_u8:ident, $reint_to_u8:ident, $load:ident, $store:ident) => {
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
    };
}

impl_neon_row_ops!(
    uint16x8_t,
    vreinterpretq_u16_u8,
    vreinterpretq_u8_u16,
    load_row_u16,
    store_row_u16
);
impl_neon_row_ops!(
    uint32x4_t,
    vreinterpretq_u32_u8,
    vreinterpretq_u8_u32,
    load_row_u32,
    store_row_u32
);
impl_neon_row_ops!(
    uint64x2_t,
    vreinterpretq_u64_u8,
    vreinterpretq_u8_u64,
    load_row_u64,
    store_row_u64
);

macro_rules! map8 {
    ($a:expr, |$x:ident| $body:expr) => {{
        let a = $a;
        [
            {
                let $x = a[0];
                $body
            },
            {
                let $x = a[1];
                $body
            },
            {
                let $x = a[2];
                $body
            },
            {
                let $x = a[3];
                $body
            },
            {
                let $x = a[4];
                $body
            },
            {
                let $x = a[5];
                $body
            },
            {
                let $x = a[6];
                $body
            },
            {
                let $x = a[7];
                $body
            },
        ]
    }};
    ($a:expr, $b:expr, |$x:ident, $y:ident| $body:expr) => {{
        let a = $a;
        let b = $b;
        [
            {
                let $x = a[0];
                let $y = b[0];
                $body
            },
            {
                let $x = a[1];
                let $y = b[1];
                $body
            },
            {
                let $x = a[2];
                let $y = b[2];
                $body
            },
            {
                let $x = a[3];
                let $y = b[3];
                $body
            },
            {
                let $x = a[4];
                let $y = b[4];
                $body
            },
            {
                let $x = a[5];
                let $y = b[5];
                $body
            },
            {
                let $x = a[6];
                let $y = b[6];
                $body
            },
            {
                let $x = a[7];
                let $y = b[7];
                $body
            },
        ]
    }};
}

macro_rules! impl_neon_word_type {
    (
        $ty:ty,
        $bits:literal,
        $max_pack_w:literal,
        $lanes:literal,
        $load:ident,
        $store:ident,
        $splat:ident,
        $and:ident,
        $shr:ident,
        $sli:ident,
        $pack_fn:ident,
        $unpack_fn:ident,
        $unpack_full:ident,
        $pack_prefix:ident,
        $unpack_prefix:ident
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

        seq_macro::seq!(W in 1..=$max_pack_w {
            #[allow(unused_assignments)]
            #[inline]
            unsafe fn $pack_prefix~W(input: *const $ty, output: *mut MaybeUninit<$ty>) {
                // SAFETY: NEON is guaranteed by the module `target_feature = "neon"` gate.
                let mask_w = unsafe { $splat(((1 as $ty) << W) - 1) };
                // SAFETY: `input` holds 1024 elements; `vandq_*` is safe under NEON gate.
                let mut tmp = map8!(unsafe { $load(input, 0) }, |x| unsafe { $and(x, mask_w) });

                seq_macro::seq!(row in 1..$bits {
                    {
                        const CURR_WORD: usize = (row * W) / $bits;
                        const NEXT_WORD: usize = ((row + 1) * W) / $bits;
                        const SHIFT: i32 = ((row * W) % $bits) as i32;
                        const REM_BITS: usize = ((row + 1) * W) % $bits;
                        const LOW_SHIFT: i32 = (W as usize).saturating_sub(REM_BITS) as i32;
                        const SAFE_SHIFT: i32 = if SHIFT == 0 { 1 } else { SHIFT };
                        const SAFE_LOW_SHIFT: i32 = if LOW_SHIFT == 0 { 1 } else { LOW_SHIFT };

                        // SAFETY: `input` holds 1024 elements and `row_base(row) + $lanes <= 1024`.
                        let raw = unsafe { $load(input, row_base(row)) };
                        if SHIFT == 0 {
                            // SAFETY: NEON is guaranteed by the module gate.
                            tmp = map8!(raw, |x| unsafe { $and(x, mask_w) });
                        } else if NEXT_WORD == CURR_WORD {
                            // SAFETY: `SAFE_SHIFT` is in `1..$bits` whenever `SHIFT != 0`.
                            let src = map8!(raw, |x| unsafe { $and(x, mask_w) });
                            // SAFETY: `tmp` holds valid bits below `SHIFT`; `src` is masked to `W` bits.
                            tmp = map8!(tmp, src, |t, s| unsafe { $sli::<SAFE_SHIFT>(t, s) });
                        } else if REM_BITS == 0 {
                            // `SHIFT + W == $bits`: `sli` naturally discards bits `>= W`.
                            // SAFETY: `SAFE_SHIFT` is in `1..$bits` whenever `SHIFT != 0`.
                            let packed_word = map8!(tmp, raw, |t, s| unsafe { $sli::<SAFE_SHIFT>(t, s) });
                            // SAFETY: `output` holds `$lanes * W` elements and `CURR_WORD < W`.
                            unsafe { $store(output, $lanes * CURR_WORD, packed_word) };
                        } else {
                            // SAFETY: NEON is guaranteed by the module gate.
                            let src = map8!(raw, |x| unsafe { $and(x, mask_w) });
                            // SAFETY: `SAFE_SHIFT` is in `1..$bits` whenever `SHIFT != 0`.
                            let packed_word = map8!(tmp, src, |t, s| unsafe { $sli::<SAFE_SHIFT>(t, s) });
                            // SAFETY: `output` holds `$lanes * W` elements and `CURR_WORD < W`.
                            unsafe { $store(output, $lanes * CURR_WORD, packed_word) };
                            // SAFETY: `SAFE_LOW_SHIFT` is in `1..W` when `SHIFT != 0 && REM_BITS != 0`.
                            tmp = map8!(src, |s| unsafe { $shr::<SAFE_LOW_SHIFT>(s) });
                        }
                    }
                });
            }
        });

        seq_macro::seq!(W in 1..$bits {
            #[allow(unused_assignments)]
            #[inline]
            unsafe fn $unpack_prefix~W(input: *const $ty, output: *mut MaybeUninit<$ty>) {
                // SAFETY: NEON is guaranteed by the module `target_feature = "neon"` gate.
                let mask_w = unsafe { $splat(((1 as $ty) << W) - 1) };
                // SAFETY: `input` holds `$lanes * W` elements (`W >= 1`) and `output` holds 1024.
                let mut src = unsafe { $load(input, 0) };
                // SAFETY: `output` holds 1024 elements; `vandq_*` is safe under NEON gate.
                unsafe { $store(output, 0, map8!(src, |s| $and(s, mask_w))) };

                seq_macro::seq!(row in 1..$bits {
                    {
                        const CURR_WORD: usize = (row * W) / $bits;
                        const NEXT_WORD: usize = ((row + 1) * W) / $bits;
                        const SHIFT: i32 = ((row * W) % $bits) as i32;
                        const REM_BITS: usize = ((row + 1) * W) % $bits;
                        const CUR_SHIFT: i32 = (W as usize).saturating_sub(REM_BITS) as i32;
                        const SAFE_SHIFT: i32 = if SHIFT == 0 { 1 } else { SHIFT };
                        const SAFE_CUR_SHIFT: i32 = if CUR_SHIFT == 0 { 1 } else { CUR_SHIFT };

                        if NEXT_WORD == CURR_WORD {
                            let elem = if SHIFT == 0 {
                                // SAFETY: NEON is guaranteed by the module gate.
                                map8!(src, |s| unsafe { $and(s, mask_w) })
                            } else {
                                // SAFETY: `SAFE_SHIFT` is in `1..$bits` whenever `SHIFT != 0`.
                                map8!(src, |s| unsafe { $and($shr::<SAFE_SHIFT>(s), mask_w) })
                            };
                            // SAFETY: `output` holds 1024 elements and `row_base(row) + $lanes <= 1024`.
                            unsafe { $store(output, row_base(row), elem) };
                        } else if REM_BITS == 0 {
                            // `SHIFT + W == $bits`: logical right shift leaves exact `W` low bits.
                            // SAFETY: `SAFE_SHIFT` is in `1..$bits` whenever `NEXT_WORD > CURR_WORD`.
                            let elem = map8!(src, |s| unsafe { $shr::<SAFE_SHIFT>(s) });
                            // SAFETY: `output` holds 1024 elements and `row_base(row) + $lanes <= 1024`.
                            unsafe { $store(output, row_base(row), elem) };
                            if NEXT_WORD < W {
                                // SAFETY: `input` holds `$lanes * W` elements and `NEXT_WORD < W`.
                                src = unsafe { $load(input, $lanes * NEXT_WORD) };
                            }
                        } else {
                            // SAFETY: `SAFE_SHIFT` is in `1..$bits` whenever `NEXT_WORD > CURR_WORD`.
                            let low = map8!(src, |s| unsafe { $shr::<SAFE_SHIFT>(s) });
                            // SAFETY: `input` holds `$lanes * W` elements and `NEXT_WORD < W`.
                            src = unsafe { $load(input, $lanes * NEXT_WORD) };
                            // SAFETY: `SAFE_CUR_SHIFT` is in `1..W`; `and(mask_w)` clears bits `>= W`.
                            let elem = map8!(low, src, |l, h| unsafe {
                                $and($sli::<SAFE_CUR_SHIFT>(l, h), mask_w)
                            });
                            // SAFETY: `output` holds 1024 elements and `row_base(row) + $lanes <= 1024`.
                            unsafe { $store(output, row_base(row), elem) };
                        }
                    }
                });
            }
        });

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
                            unsafe { $pack_prefix~W(input.as_ptr(), output.as_mut_ptr()) };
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
                            unsafe { $unpack_prefix~W(input.as_ptr(), output.as_mut_ptr()) };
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
    vandq_u16,
    vshrq_n_u16,
    vsliq_n_u16,
    try_pack_u16,
    try_unpack_u16,
    unpack_16_full,
    pack_16_,
    unpack_16_
);

impl_neon_word_type!(
    u32,
    32,
    31,
    32,
    load_row_u32,
    store_row_u32,
    vdupq_n_u32,
    vandq_u32,
    vshrq_n_u32,
    vsliq_n_u32,
    try_pack_u32,
    try_unpack_u32,
    unpack_32_full,
    pack_32_,
    unpack_32_
);

impl_neon_word_type!(
    u64,
    64,
    48,
    16,
    load_row_u64,
    store_row_u64,
    vdupq_n_u64,
    vandq_u64,
    vshrq_n_u64,
    vsliq_n_u64,
    try_pack_u64,
    try_unpack_u64,
    unpack_64_full,
    pack_64_,
    unpack_64_
);
