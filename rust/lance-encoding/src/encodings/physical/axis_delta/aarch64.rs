// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Integer prediction with vector prefix sums for short strides and independent
//! lane arithmetic for long strides. Every span resets the predictor.

use std::arch::aarch64::*;

#[inline]
fn update_tail<const DECODE: bool, const WIDTH: usize>(
    span: &mut [u8],
    stride: usize,
    offset: usize,
) {
    let mut current = [0; 8];
    let mut previous = [0; 8];
    current[..WIDTH].copy_from_slice(&span[offset..offset + WIDTH]);
    previous[..WIDTH].copy_from_slice(&span[offset - stride..offset - stride + WIDTH]);
    let current = u64::from_le_bytes(current);
    let previous = u64::from_le_bytes(previous);
    let value = if DECODE {
        current.wrapping_add(previous)
    } else {
        current.wrapping_sub(previous)
    };
    span[offset..offset + WIDTH].copy_from_slice(&value.to_le_bytes()[..WIDTH]);
}

#[inline]
unsafe fn combine128<const DECODE: bool, const WIDTH: usize>(
    current: uint8x16_t,
    previous: uint8x16_t,
) -> uint8x16_t {
    // SAFETY: Caller ensures NEON is available. Width is validated by the
    // dispatch below; each instruction wraps at the corresponding bit width.
    unsafe {
        match (DECODE, WIDTH) {
            (true, 1) => vaddq_u8(current, previous),
            (true, 2) => vreinterpretq_u8_u16(vaddq_u16(
                vreinterpretq_u16_u8(current),
                vreinterpretq_u16_u8(previous),
            )),
            (true, 4) => vreinterpretq_u8_u32(vaddq_u32(
                vreinterpretq_u32_u8(current),
                vreinterpretq_u32_u8(previous),
            )),
            (true, 8) => vreinterpretq_u8_u64(vaddq_u64(
                vreinterpretq_u64_u8(current),
                vreinterpretq_u64_u8(previous),
            )),
            (false, 1) => vsubq_u8(current, previous),
            (false, 2) => vreinterpretq_u8_u16(vsubq_u16(
                vreinterpretq_u16_u8(current),
                vreinterpretq_u16_u8(previous),
            )),
            (false, 4) => vreinterpretq_u8_u32(vsubq_u32(
                vreinterpretq_u32_u8(current),
                vreinterpretq_u32_u8(previous),
            )),
            (false, 8) => vreinterpretq_u8_u64(vsubq_u64(
                vreinterpretq_u64_u8(current),
                vreinterpretq_u64_u8(previous),
            )),
            _ => unreachable!("validated element width"),
        }
    }
}

/// Transform complete predictor spans without touching neighboring bytes.
///
/// # Safety
/// Must be called on little-endian aarch64 with NEON available. Width must be
/// 1, 2, 4, or 8; stride and span size must be positive multiples of width,
/// with stride dividing span size. The buffer must contain complete spans.
/// Unaligned buffers are supported.
pub(super) unsafe fn transform<const DECODE: bool>(
    bytes: &mut [u8],
    span_bytes: usize,
    stride: usize,
    width: usize,
) {
    // SAFETY: The caller validates the architecture and layout; dispatch fixes
    // the lane width outside all element loops.
    unsafe {
        match width {
            1 => transform_width::<DECODE, 1>(bytes, span_bytes, stride),
            2 => transform_width::<DECODE, 2>(bytes, span_bytes, stride),
            4 => transform_width::<DECODE, 4>(bytes, span_bytes, stride),
            8 => transform_width::<DECODE, 8>(bytes, span_bytes, stride),
            _ => unreachable!("validated element width"),
        }
    }
}

unsafe fn transform_width<const DECODE: bool, const WIDTH: usize>(
    bytes: &mut [u8],
    span_bytes: usize,
    stride: usize,
) {
    // A short stride creates dependencies within a vector. Doubling the shift
    // computes an inclusive prefix sum for each interleaved predecessor chain.
    // The preceding vector contributes only its last `stride` bytes. This also
    // handles strides (e.g. RGB's three bytes) that do not divide vector width.
    macro_rules! prefix {
        ($stride:literal) => {{
            let zero = vdupq_n_u8(0);
            for span in bytes.chunks_exact_mut(span_bytes) {
                let end = span.len() / 16 * 16;
                let mut previous = zero;
                for offset in (0..end).step_by(16) {
                    // SAFETY: `end` excludes partial vectors. Both accesses
                    // cover exactly 16 bytes inside this span, without alignment
                    // requirements. `vextq_u8` immediates are strictly in 1..16.
                    unsafe {
                        let dest = span.as_mut_ptr().add(offset);
                        let mut value = vld1q_u8(dest);
                        value = combine128::<true, WIDTH>(
                            value,
                            vextq_u8::<{ 16 - $stride }>(previous, zero),
                        );
                        value = combine128::<true, WIDTH>(
                            value,
                            vextq_u8::<{ 16 - $stride }>(zero, value),
                        );
                        // `if` is evaluated per monomorphized stride literal, so
                        // mask the dead-branch immediate into 0..16 to satisfy
                        // `vextq_u8`'s compile-time range check.
                        if $stride * 2 < 16 {
                            value = combine128::<true, WIDTH>(
                                value,
                                vextq_u8::<{ (16 - $stride * 2) & 15 }>(zero, value),
                            );
                        }
                        if $stride * 4 < 16 {
                            value = combine128::<true, WIDTH>(
                                value,
                                vextq_u8::<{ (16 - $stride * 4) & 15 }>(zero, value),
                            );
                        }
                        if $stride * 8 < 16 {
                            value = combine128::<true, WIDTH>(
                                value,
                                vextq_u8::<{ (16 - $stride * 8) & 15 }>(zero, value),
                            );
                        }
                        vst1q_u8(dest, value);
                        previous = value;
                    }
                }
                for offset in (end.max(stride)..span.len()).step_by(WIDTH) {
                    update_tail::<true, WIDTH>(span, stride, offset);
                }
            }
        }};
    }
    if DECODE && stride < 16 {
        match stride {
            1 => prefix!(1),
            2 => prefix!(2),
            3 => prefix!(3),
            4 => prefix!(4),
            5 => prefix!(5),
            6 => prefix!(6),
            7 => prefix!(7),
            8 => prefix!(8),
            9 => prefix!(9),
            10 => prefix!(10),
            11 => prefix!(11),
            12 => prefix!(12),
            13 => prefix!(13),
            14 => prefix!(14),
            15 => prefix!(15),
            _ => unreachable!("validated nonzero stride"),
        }
        return;
    }
    // Hoist direction and stride-class dispatch outside the span loop.
    if DECODE {
        if stride >= 32 {
            for span in bytes.chunks_exact_mut(span_bytes) {
                let mut offset = stride;
                while offset + 32 <= span.len() {
                    // SAFETY: stride >= 32 keeps every predecessor in already
                    // decoded bytes. The bounds keep both 32-byte windows inside
                    // this span. NEON loads/stores support unaligned addresses.
                    unsafe {
                        let dest = span.as_mut_ptr().add(offset);
                        let src = dest.sub(stride);
                        let v0 = combine128::<true, WIDTH>(vld1q_u8(dest), vld1q_u8(src));
                        let v1 = combine128::<true, WIDTH>(
                            vld1q_u8(dest.add(16)),
                            vld1q_u8(src.add(16)),
                        );
                        vst1q_u8(dest, v0);
                        vst1q_u8(dest.add(16), v1);
                    }
                    offset += 32;
                }
                if offset + 16 <= span.len() {
                    // SAFETY: Same bounds and alignment guarantees as above for
                    // the remaining 16-byte window.
                    unsafe {
                        let dest = span.as_mut_ptr().add(offset);
                        let value =
                            combine128::<true, WIDTH>(vld1q_u8(dest), vld1q_u8(dest.sub(stride)));
                        vst1q_u8(dest, value);
                    }
                    offset += 16;
                }
                for offset in (offset..span.len()).step_by(WIDTH) {
                    update_tail::<true, WIDTH>(span, stride, offset);
                }
            }
        } else if stride == 16 {
            for span in bytes.chunks_exact_mut(span_bytes) {
                let mut offset = 16;
                // SAFETY: Complete spans hold a positive multiple of 16 bytes.
                unsafe {
                    let mut previous = vld1q_u8(span.as_ptr());
                    while offset < span.len() {
                        let dest = span.as_mut_ptr().add(offset);
                        previous = combine128::<true, WIDTH>(vld1q_u8(dest), previous);
                        vst1q_u8(dest, previous);
                        offset += 16;
                    }
                }
            }
        } else {
            let tail = stride - 16;
            for span in bytes.chunks_exact_mut(span_bytes) {
                let mut offset = stride;
                // Retain the complete preceding step in registers. Reloading
                // recently stored bytes is especially costly for steps such as
                // 24 bytes that do not divide the vector width.
                // SAFETY: This path has stride in 17..32 and complete spans
                // whose length is a positive multiple of stride.
                unsafe {
                    let mut previous = vld1q_u8(span.as_ptr());
                    let mut previous_tail = vld1q_u8(span.as_ptr().add(tail));
                    while offset < span.len() {
                        let dest = span.as_mut_ptr().add(offset);
                        // The two windows overlap, but both compute identical
                        // values there. Load both before either store.
                        let first = vld1q_u8(dest);
                        let last = vld1q_u8(dest.add(tail));
                        previous = combine128::<true, WIDTH>(first, previous);
                        previous_tail = combine128::<true, WIDTH>(last, previous_tail);
                        vst1q_u8(dest, previous);
                        vst1q_u8(dest.add(tail), previous_tail);
                        offset += stride;
                    }
                }
            }
        }
    } else {
        for span in bytes.chunks_exact_mut(span_bytes) {
            let mut end = span.len();
            while end - stride >= 16 {
                end -= 16;
                // SAFETY: The descending traversal retains original predecessors.
                // Both complete 16-byte windows lie inside the span; load both
                // before storing because they may overlap when stride < 16.
                unsafe {
                    let dest = span.as_mut_ptr().add(end);
                    let value = vld1q_u8(dest);
                    let previous = vld1q_u8(dest.sub(stride));
                    vst1q_u8(dest, combine128::<false, WIDTH>(value, previous));
                }
            }
            for offset in (stride..end).step_by(WIDTH).rev() {
                update_tail::<false, WIDTH>(span, stride, offset);
            }
        }
    }
}
