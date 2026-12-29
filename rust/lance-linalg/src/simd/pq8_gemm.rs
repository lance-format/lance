// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Batched PQ8 online-decode and AMX-BF16 / AMX-FP16 / AVX-512 BF16 / AVX-512 FP16 GEMM kernels.
//!
//! Designed for grouped IVF-PQ batch search where `B_list` queries probe the
//! same inverted list of `N_list` PQ8 codes stored in Lance's transposed
//! `[M, N_list]` layout. Decoding a tile of `N_blk` candidates once into
//! `[N_blk, D]` (`bf16` or native `f16`) and scoring all `B_list` queries via a
//! matrix multiply amortizes decode bandwidth across the batch and replaces
//! scalar LUT lookups with AMX / AVX-512 tensor/SIMD throughput.
//!
//! ## Safety & Format Isolation
//!
//! - Every SIMD / AMX entry point is registered as a [`lance_core::utils::cpu::Candidate`]
//!   with the exact [`CpuFeatures`] its C translation unit is compiled for.
//!   [`Pq8GemmKernel`] wraps a [`Kernel`] token that can only be produced once
//!   [`CpuFeatures::host`] confirms support (including Linux `XTILEDATA` permission
//!   for AMX), so safe code cannot execute unsupported instructions in any build profile.
//! - Decoded candidate blocks ([`Pq8DecodedBlock<T>`]), packed query panels
//!   ([`Pq8PackedQueries<T>`]), and kernel handles ([`Pq8GemmKernel<T>`]) are
//!   parameterized by their half-precision element type `T` ([`half::bf16`] or [`half::f16`]),
//!   preventing `bf16` and `f16` operands from being mixed at compile time.
//!
//! Kernel C symbols are named in plain code spans rather than intra-doc links
//! because they are `kernel_support`-gated and absent on builds without the
//! corresponding C compiler support.

use std::fmt;
use std::sync::OnceLock;

use half::{bf16, f16};
use lance_core::utils::cpu::{Candidate, CpuFeatures, Kernel};

use crate::distance::dot_f16::strided_len;

mod private {
    pub trait Sealed {}
    impl Sealed for half::bf16 {}
    impl Sealed for half::f16 {}
}

/// Half-precision element type supported by PQ8 online-decode + GEMM kernels
/// ([`half::bf16`] or [`half::f16`]).
///
/// Sealed so every implementor is guaranteed to be a `#[repr(transparent)]`
/// 16-bit IEEE/bfloat value whose all-zero bit pattern is `+0.0`.
///
/// # Safety
///
/// Implementors must have `size_of::<Self>() == 2`, `align_of::<Self>() == 2`,
/// all bit patterns valid, and `0x0000` representing `+0.0`.
pub unsafe trait Pq8Half:
    private::Sealed + Copy + Default + Send + Sync + fmt::Debug + 'static
{
    /// `+0.0` in this half-precision representation.
    fn zero() -> Self;
    /// Raw 16-bit representation.
    fn to_bits_u16(self) -> u16;
    /// Construct from raw 16-bit representation.
    fn from_bits_u16(bits: u16) -> Self;
}

// SAFETY: `half::bf16` is `#[repr(transparent)]` over `u16`, valid for all bit patterns,
// and `0x0000` is `+0.0`.
unsafe impl Pq8Half for bf16 {
    #[inline(always)]
    fn zero() -> Self {
        Self::ZERO
    }
    #[inline(always)]
    fn to_bits_u16(self) -> u16 {
        self.to_bits()
    }
    #[inline(always)]
    fn from_bits_u16(bits: u16) -> Self {
        Self::from_bits(bits)
    }
}

// SAFETY: `half::f16` is `#[repr(transparent)]` over `u16`, valid for all bit patterns,
// and `0x0000` is `+0.0`.
unsafe impl Pq8Half for f16 {
    #[inline(always)]
    fn zero() -> Self {
        Self::ZERO
    }
    #[inline(always)]
    fn to_bits_u16(self) -> u16 {
        self.to_bits()
    }
    #[inline(always)]
    fn from_bits_u16(bits: u16) -> Self {
        Self::from_bits(bits)
    }
}

#[inline(always)]
fn as_u16_slice<T: Pq8Half>(slice: &[T]) -> &[u16] {
    const {
        assert!(std::mem::size_of::<bf16>() == std::mem::size_of::<u16>());
        assert!(std::mem::align_of::<bf16>() == std::mem::align_of::<u16>());
        assert!(std::mem::size_of::<f16>() == std::mem::size_of::<u16>());
        assert!(std::mem::align_of::<f16>() == std::mem::align_of::<u16>());
    }
    assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<u16>());
    assert_eq!(std::mem::align_of::<T>(), std::mem::align_of::<u16>());
    // SAFETY: `Pq8Half` is sealed to `bf16` and `f16`, both `#[repr(transparent)]` over `u16`.
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u16>(), slice.len()) }
}

#[inline(always)]
fn as_u16_mut_slice<T: Pq8Half>(slice: &mut [T]) -> &mut [u16] {
    assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<u16>());
    assert_eq!(std::mem::align_of::<T>(), std::mem::align_of::<u16>());
    // SAFETY: `Pq8Half` is sealed to `bf16` and `f16`, both `#[repr(transparent)]` over `u16`.
    unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<u16>(), slice.len()) }
}

/// Identifier of an active PQ8 GEMM microkernel backend (for diagnostics,
/// metrics, and tests).
///
/// Holding a `Pq8GemmBackend` value does **not** grant permission to execute a
/// kernel; actual execution goes exclusively through a capability-checked
/// [`Pq8GemmKernel<T>`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pq8GemmBackend {
    /// AVX-512 BF16 (`VDPBF16PS`) register-blocked 8x16 GEMM (`x86-64-v4 + avx512bf16`).
    Avx512Bf16,
    /// AVX-512 FP16->FP32 widening (`VCVTPH2PS + VFMADD231PS`) register-blocked 8x16 GEMM (`x86-64-v4`).
    Avx512Fp16,
    /// AMX-BF16 (`TDPBF16PS`) tile GEMM (Sapphire Rapids+).
    AmxBf16,
    /// AMX-FP16 (`TDPFP16PS`) tile GEMM (Granite Rapids+, zero conversion on native `f16`).
    AmxFp16,
}

impl Pq8GemmBackend {
    #[inline]
    pub const fn uses_fp16(self) -> bool {
        matches!(self, Self::AmxFp16 | Self::Avx512Fp16)
    }

    #[inline]
    pub const fn is_amx(self) -> bool {
        matches!(self, Self::AmxBf16 | Self::AmxFp16)
    }
}

// ---------------------------------------------------------------------------
// Target feature masks matching `build.rs` compilation flags 1-to-1
// ---------------------------------------------------------------------------

/// `-march=x86-64-v4` (AVX-512F/CD/BW/DQ/VL + AVX2/FMA/F16C + BMI1/BMI2).
#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
const X86_64_V4: CpuFeatures = CpuFeatures::from_target_features(&[
    "avx512cd", "avx512bw", "avx512dq", "avx512vl", "bmi1", "bmi2",
]);

/// `-march=x86-64-v4 -mavx512bf16` (Cooper Lake, Sapphire Rapids+, Zen 4+).
#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
const X86_64_V4_BF16: CpuFeatures = CpuFeatures::from_target_features(&[
    "avx512bf16",
    "avx512cd",
    "avx512dq",
    "avx512vl",
    "bmi1",
    "bmi2",
]);

/// `-march=x86-64-v4 -mavx512bf16 -mamx-bf16 -mamx-tile`.
#[cfg(all(
    kernel_support = "amx_bf16_pq8",
    target_arch = "x86_64",
    target_os = "linux"
))]
const AMX_BF16_FEATURES: CpuFeatures = X86_64_V4_BF16.union(CpuFeatures::AMX_BF16);

/// `-march=x86-64-v4 -mamx-fp16 -mamx-tile`.
#[cfg(all(
    kernel_support = "amx_fp16_pq8",
    target_arch = "x86_64",
    target_os = "linux"
))]
const AMX_FP16_FEATURES: CpuFeatures = X86_64_V4.union(CpuFeatures::AMX_FP16);

// ---------------------------------------------------------------------------
// FFI declarations
// ---------------------------------------------------------------------------

#[cfg(all(
    kernel_support = "amx_bf16_pq8",
    target_arch = "x86_64",
    target_os = "linux"
))]
unsafe extern "C" {
    fn lance_pq8_amx_bf16_gemm(
        a: *const u16,
        m: usize,
        a_stride: usize,
        b_packed: *const u16,
        n: usize,
        k: usize,
        c: *mut f32,
        c_stride: usize,
    );
}

#[cfg(all(
    kernel_support = "amx_fp16_pq8",
    target_arch = "x86_64",
    target_os = "linux"
))]
unsafe extern "C" {
    fn lance_pq8_amx_fp16_gemm(
        a: *const u16,
        m: usize,
        a_stride: usize,
        b_packed: *const u16,
        n: usize,
        k: usize,
        c: *mut f32,
        c_stride: usize,
    );
}

#[cfg(all(kernel_support = "avx512_pq8", target_arch = "x86_64"))]
unsafe extern "C" {
    fn lance_pq8_f32_to_bf16_avx512(src: *const f32, dst: *mut u16, count: usize);
    fn lance_pq8_decode_transposed_u16_avx512(
        codes: *const u8,
        n_list: usize,
        blk_start: usize,
        n_blk: usize,
        m_sub: usize,
        dsub: usize,
        cb_u16: *const u16,
        cb_norm2: *const f32,
        a_out: *mut u16,
        a_stride: usize,
        k_pad: usize,
        m_pad: usize,
        cand_norm2_out: *mut f32,
    );
    fn lance_pq8_avx512_bf16_gemm(
        a: *const u16,
        m: usize,
        a_stride: usize,
        b_packed: *const u16,
        n: usize,
        k: usize,
        c: *mut f32,
        c_stride: usize,
    );
}

#[cfg(all(kernel_support = "avx512_fp16_pq8", target_arch = "x86_64"))]
unsafe extern "C" {
    fn lance_pq8_avx512_fp16_gemm(
        a: *const u16,
        m: usize,
        a_stride: usize,
        b_packed: *const u16,
        n: usize,
        k: usize,
        c: *mut f32,
        c_stride: usize,
    );
}

// ---------------------------------------------------------------------------
// Checked geometry helpers
// ---------------------------------------------------------------------------

#[inline]
fn round_up_checked(x: usize, multiple: usize) -> Option<usize> {
    debug_assert!(multiple.is_power_of_two());
    if x == 0 {
        return Some(0);
    }
    let rem = x % multiple;
    if rem == 0 {
        Some(x)
    } else {
        x.checked_add(multiple - rem)
    }
}

/// K dimension rounded up to the 32-element AMX/AVX-512 k-block boundary.
///
/// # Panics
///
/// Panics if rounding `dim` up to a multiple of 32 overflows `usize`.
#[inline]
pub fn pq8_padded_dim(dim: usize) -> usize {
    round_up_checked(dim, 32).unwrap_or_else(|| panic!("dim = {dim} overflows 32-aligned k_pad"))
}

/// Row stride (in 16-bit elements) for decoded matrix `A`.
///
/// Adds 32 elements (64 B = 1 cache line) whenever `k_pad` is a multiple of 64
/// to avoid L1D 4 KB set-associativity aliasing at dims like 512, 768, 1024, 1536.
///
/// # Panics
///
/// Panics if computing the stride overflows `usize`.
#[inline]
pub fn pq8_a_stride(dim: usize) -> usize {
    let k = pq8_padded_dim(dim);
    if k > 0 && k.is_multiple_of(64) {
        k.checked_add(32)
            .unwrap_or_else(|| panic!("a_stride for dim = {dim} overflows usize"))
    } else {
        k
    }
}

#[inline]
fn packed_b_len(n_pad: usize, k_pad: usize) -> Option<usize> {
    (n_pad / 16).checked_mul(k_pad / 32)?.checked_mul(512)
}

#[inline]
fn validate_gemm_buffers<T: Pq8Half>(
    a: &[T],
    m_pad: usize,
    a_stride: usize,
    b_packed: &[T],
    n_pad: usize,
    k_pad: usize,
    c: &[f32],
) {
    assert!(
        m_pad.is_multiple_of(16),
        "m_pad ({m_pad}) must be a multiple of 16"
    );
    assert!(
        n_pad.is_multiple_of(16),
        "n_pad ({n_pad}) must be a multiple of 16"
    );
    assert!(
        k_pad.is_multiple_of(32),
        "k_pad ({k_pad}) must be a multiple of 32"
    );
    assert!(
        a_stride >= k_pad,
        "a_stride ({a_stride}) must be >= k_pad ({k_pad})"
    );
    let min_a = strided_len(m_pad, a_stride, k_pad)
        .unwrap_or_else(|| panic!("A shape m_pad={m_pad} x a_stride={a_stride} overflows usize"));
    assert!(
        a.len() >= min_a,
        "A buffer length {} is smaller than required {min_a}",
        a.len()
    );
    let min_b = packed_b_len(n_pad, k_pad)
        .unwrap_or_else(|| panic!("B_packed shape n_pad={n_pad} x k_pad={k_pad} overflows usize"));
    assert!(
        b_packed.len() >= min_b,
        "B_packed buffer length {} is smaller than required {min_b}",
        b_packed.len()
    );
    let min_c = m_pad
        .checked_mul(n_pad)
        .unwrap_or_else(|| panic!("C shape m_pad={m_pad} x n_pad={n_pad} overflows usize"));
    assert!(
        c.len() >= min_c,
        "C buffer length {} is smaller than required {min_c}",
        c.len()
    );
}

// ---------------------------------------------------------------------------
// GEMM Candidates & Capability-Checked Kernel Handles
// ---------------------------------------------------------------------------

type RawGemmFn<T> = unsafe fn(&[T], usize, usize, &[T], usize, usize, &mut [f32]);

#[cfg(all(
    kernel_support = "amx_bf16_pq8",
    target_arch = "x86_64",
    target_os = "linux"
))]
unsafe fn gemm_amx_bf16_checked(
    a: &[bf16],
    m_pad: usize,
    a_stride: usize,
    b_packed: &[bf16],
    n_pad: usize,
    k_pad: usize,
    c: &mut [f32],
) {
    validate_gemm_buffers(a, m_pad, a_stride, b_packed, n_pad, k_pad, c);
    if m_pad == 0 || n_pad == 0 || k_pad == 0 {
        return;
    }
    // SAFETY: Caller satisfies `AMX_BF16_FEATURES` per `Candidate` contract, and
    // `validate_gemm_buffers` checked every tile multiple, stride, and slice bound.
    unsafe {
        lance_pq8_amx_bf16_gemm(
            as_u16_slice(a).as_ptr(),
            m_pad,
            a_stride,
            as_u16_slice(b_packed).as_ptr(),
            n_pad,
            k_pad,
            c.as_mut_ptr(),
            n_pad,
        );
    }
}

#[cfg(all(
    kernel_support = "amx_fp16_pq8",
    target_arch = "x86_64",
    target_os = "linux"
))]
unsafe fn gemm_amx_fp16_checked(
    a: &[f16],
    m_pad: usize,
    a_stride: usize,
    b_packed: &[f16],
    n_pad: usize,
    k_pad: usize,
    c: &mut [f32],
) {
    validate_gemm_buffers(a, m_pad, a_stride, b_packed, n_pad, k_pad, c);
    if m_pad == 0 || n_pad == 0 || k_pad == 0 {
        return;
    }
    // SAFETY: Caller satisfies `AMX_FP16_FEATURES` per `Candidate` contract, and
    // `validate_gemm_buffers` checked every tile multiple, stride, and slice bound.
    unsafe {
        lance_pq8_amx_fp16_gemm(
            as_u16_slice(a).as_ptr(),
            m_pad,
            a_stride,
            as_u16_slice(b_packed).as_ptr(),
            n_pad,
            k_pad,
            c.as_mut_ptr(),
            n_pad,
        );
    }
}

#[cfg(all(kernel_support = "avx512_pq8", target_arch = "x86_64"))]
unsafe fn gemm_avx512_bf16_checked(
    a: &[bf16],
    m_pad: usize,
    a_stride: usize,
    b_packed: &[bf16],
    n_pad: usize,
    k_pad: usize,
    c: &mut [f32],
) {
    validate_gemm_buffers(a, m_pad, a_stride, b_packed, n_pad, k_pad, c);
    if m_pad == 0 || n_pad == 0 || k_pad == 0 {
        return;
    }
    // SAFETY: Caller satisfies `X86_64_V4_BF16` per `Candidate` contract, and
    // `validate_gemm_buffers` checked every tile multiple, stride, and slice bound.
    unsafe {
        lance_pq8_avx512_bf16_gemm(
            as_u16_slice(a).as_ptr(),
            m_pad,
            a_stride,
            as_u16_slice(b_packed).as_ptr(),
            n_pad,
            k_pad,
            c.as_mut_ptr(),
            n_pad,
        );
    }
}

#[cfg(all(kernel_support = "avx512_fp16_pq8", target_arch = "x86_64"))]
unsafe fn gemm_avx512_fp16_checked(
    a: &[f16],
    m_pad: usize,
    a_stride: usize,
    b_packed: &[f16],
    n_pad: usize,
    k_pad: usize,
    c: &mut [f32],
) {
    validate_gemm_buffers(a, m_pad, a_stride, b_packed, n_pad, k_pad, c);
    if m_pad == 0 || n_pad == 0 || k_pad == 0 {
        return;
    }
    // SAFETY: Caller satisfies `X86_64_V4` per `Candidate` contract, and
    // `validate_gemm_buffers` checked every tile multiple, stride, and slice bound.
    unsafe {
        lance_pq8_avx512_fp16_gemm(
            as_u16_slice(a).as_ptr(),
            m_pad,
            a_stride,
            as_u16_slice(b_packed).as_ptr(),
            n_pad,
            k_pad,
            c.as_mut_ptr(),
            n_pad,
        );
    }
}

const BF16_GEMM_CANDIDATES: &[(Pq8GemmBackend, Candidate<RawGemmFn<bf16>>)] = &[
    #[cfg(all(
        kernel_support = "amx_bf16_pq8",
        target_arch = "x86_64",
        target_os = "linux"
    ))]
    (
        Pq8GemmBackend::AmxBf16,
        // SAFETY: `gemm_amx_bf16_checked` validates all buffer preconditions; its
        // only remaining precondition is `AMX_BF16_FEATURES`.
        unsafe {
            Candidate::new(
                "pq8_amx_bf16_gemm",
                AMX_BF16_FEATURES,
                gemm_amx_bf16_checked,
            )
        },
    ),
    #[cfg(all(kernel_support = "avx512_pq8", target_arch = "x86_64"))]
    (
        Pq8GemmBackend::Avx512Bf16,
        // SAFETY: `gemm_avx512_bf16_checked` validates all buffer preconditions; its
        // only remaining precondition is `X86_64_V4_BF16`.
        unsafe {
            Candidate::new(
                "pq8_avx512_bf16_gemm",
                X86_64_V4_BF16,
                gemm_avx512_bf16_checked,
            )
        },
    ),
];

const F16_GEMM_CANDIDATES: &[(Pq8GemmBackend, Candidate<RawGemmFn<f16>>)] = &[
    #[cfg(all(
        kernel_support = "amx_fp16_pq8",
        target_arch = "x86_64",
        target_os = "linux"
    ))]
    (
        Pq8GemmBackend::AmxFp16,
        // SAFETY: `gemm_amx_fp16_checked` validates all buffer preconditions; its
        // only remaining precondition is `AMX_FP16_FEATURES`.
        unsafe {
            Candidate::new(
                "pq8_amx_fp16_gemm",
                AMX_FP16_FEATURES,
                gemm_amx_fp16_checked,
            )
        },
    ),
    #[cfg(all(kernel_support = "avx512_fp16_pq8", target_arch = "x86_64"))]
    (
        Pq8GemmBackend::Avx512Fp16,
        // SAFETY: `gemm_avx512_fp16_checked` validates all buffer preconditions; its
        // only remaining precondition is `X86_64_V4`.
        unsafe { Candidate::new("pq8_avx512_fp16_gemm", X86_64_V4, gemm_avx512_fp16_checked) },
    ),
];

/// Decoded `[m_pad, a_stride]` candidate block tagged with its half-precision
/// element type `T` ([`half::bf16`] or [`half::f16`]).
///
/// Reusing a single `Pq8DecodedBlock<T>` across candidate tiles reuses its
/// underlying `Vec<T>` allocation with zero per-tile heap traffic.
#[derive(Debug, Clone)]
pub struct Pq8DecodedBlock<T: Pq8Half> {
    buf: Vec<T>,
    n_blk: usize,
    m_pad: usize,
    a_stride: usize,
    k_pad: usize,
}

impl<T: Pq8Half> Default for Pq8DecodedBlock<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Pq8Half> Pq8DecodedBlock<T> {
    #[inline]
    pub const fn new() -> Self {
        Self {
            buf: Vec::new(),
            n_blk: 0,
            m_pad: 0,
            a_stride: 0,
            k_pad: 0,
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        &self.buf
    }

    #[inline]
    pub const fn n_blk(&self) -> usize {
        self.n_blk
    }

    #[inline]
    pub const fn m_pad(&self) -> usize {
        self.m_pad
    }

    #[inline]
    pub const fn a_stride(&self) -> usize {
        self.a_stride
    }

    #[inline]
    pub const fn k_pad(&self) -> usize {
        self.k_pad
    }

    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.buf.capacity() * std::mem::size_of::<T>()
    }

    /// Populate from contiguous row-major `[n_rows, dim]` elements, zero-padding
    /// row tails to `a_stride` and trailing rows to `m_pad = round_up(n_rows, 16)`.
    #[inline]
    pub fn load_rows(&mut self, rows: &[T], n_rows: usize, dim: usize) -> (usize, usize) {
        self.load_strided(rows, n_rows, dim, dim)
    }

    /// Populate from strided row-major `[n_rows, row_stride]` elements where
    /// the first `dim` elements of each row are active (`row_stride >= dim`).
    pub fn load_strided(
        &mut self,
        rows: &[T],
        n_rows: usize,
        dim: usize,
        row_stride: usize,
    ) -> (usize, usize) {
        assert!(
            row_stride >= dim,
            "row_stride ({row_stride}) must be >= dim ({dim})"
        );
        let min_len = strided_len(n_rows, row_stride, dim).unwrap_or_else(|| {
            panic!("strided block shape n_rows={n_rows} x row_stride={row_stride} overflows usize")
        });
        assert!(
            rows.len() >= min_len,
            "rows length {} is smaller than required {min_len}",
            rows.len()
        );
        let k_pad = pq8_padded_dim(dim);
        let a_stride = pq8_a_stride(dim);
        if n_rows == 0 || dim == 0 {
            self.buf.clear();
            self.n_blk = 0;
            self.m_pad = 0;
            self.a_stride = a_stride;
            self.k_pad = k_pad;
            return (0, a_stride);
        }
        let m_pad = round_up_checked(n_rows, 16)
            .unwrap_or_else(|| panic!("n_rows = {n_rows} overflows 16-aligned m_pad"));
        let total = m_pad
            .checked_mul(a_stride)
            .unwrap_or_else(|| panic!("A shape m_pad={m_pad} x a_stride={a_stride} overflows"));

        self.buf.clear();
        self.buf.resize(total, T::zero());
        for i in 0..n_rows {
            let src = &rows[i * row_stride..i * row_stride + dim];
            let dst = &mut self.buf[i * a_stride..i * a_stride + dim];
            dst.copy_from_slice(src);
        }
        self.n_blk = n_rows;
        self.m_pad = m_pad;
        self.a_stride = a_stride;
        self.k_pad = k_pad;
        (m_pad, a_stride)
    }
}

/// Panel-major VNNI-packed `[n_pad/16, k_pad/32, 16, 32]` queries tagged with
/// their half-precision element type `T` ([`half::bf16`] or [`half::f16`]).
#[derive(Debug, Clone)]
pub struct Pq8PackedQueries<T: Pq8Half> {
    buf: Vec<T>,
    n_queries: usize,
    n_pad: usize,
    k_pad: usize,
}

impl<T: Pq8Half> Default for Pq8PackedQueries<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Pq8Half> Pq8PackedQueries<T> {
    #[inline]
    pub const fn new() -> Self {
        Self {
            buf: Vec::new(),
            n_queries: 0,
            n_pad: 0,
            k_pad: 0,
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        &self.buf
    }

    #[inline]
    pub const fn n_queries(&self) -> usize {
        self.n_queries
    }

    #[inline]
    pub const fn n_pad(&self) -> usize {
        self.n_pad
    }

    #[inline]
    pub const fn k_pad(&self) -> usize {
        self.k_pad
    }

    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.buf.capacity() * std::mem::size_of::<T>()
    }

    /// Populate directly from row-major `[n_rows, row_stride]` elements where
    /// the first `dim` elements of each row are active (`row_stride >= dim`),
    /// avoiding an intermediate contiguous copy when packing already-strided rows.
    pub fn pack_strided(&mut self, rows: &[T], n_rows: usize, dim: usize, row_stride: usize) {
        assert!(
            row_stride >= dim,
            "row_stride ({row_stride}) must be >= dim ({dim})"
        );
        let min_len = strided_len(n_rows, row_stride, dim).unwrap_or_else(|| {
            panic!("strided query shape n_rows={n_rows} x row_stride={row_stride} overflows usize")
        });
        assert!(
            rows.len() >= min_len,
            "rows length {} is smaller than required {min_len}",
            rows.len()
        );
        let k_pad = pq8_padded_dim(dim);
        let n_pad = round_up_checked(n_rows, 16)
            .unwrap_or_else(|| panic!("n_rows = {n_rows} overflows 16-aligned n_pad"));
        let total = packed_b_len(n_pad, k_pad).unwrap_or_else(|| {
            panic!("packed query shape n_pad={n_pad} x k_pad={k_pad} overflows usize")
        });

        self.buf.clear();
        self.buf.resize(total, T::zero());
        self.n_queries = n_rows;
        self.n_pad = n_pad;
        self.k_pad = k_pad;
        if n_rows == 0 || dim == 0 {
            return;
        }

        let k_blocks = k_pad / 32;
        let n_panels = n_pad / 16;
        for jb in 0..n_panels {
            let q_base = jb * 16;
            let q_valid = (n_rows - q_base).min(16);
            let panel_base = jb * k_blocks * 512;
            for kb in 0..k_blocks {
                let tile = &mut self.buf[panel_base + kb * 512..panel_base + (kb + 1) * 512];
                let d_base = kb * 32;
                for nn in 0..q_valid {
                    let qrow = &rows[(q_base + nn) * row_stride..];
                    let d_end = dim.saturating_sub(d_base).min(32);
                    let full_pairs = d_end / 2;
                    for r in 0..full_pairs {
                        tile[r * 32 + nn * 2] = qrow[d_base + r * 2];
                        tile[r * 32 + nn * 2 + 1] = qrow[d_base + r * 2 + 1];
                    }
                    if d_end % 2 == 1 {
                        tile[full_pairs * 32 + nn * 2] = qrow[d_base + full_pairs * 2];
                    }
                }
            }
        }
    }
}

/// Capability-checked PQ8 GEMM kernel for half-precision element type `T`
/// ([`half::bf16`] or [`half::f16`]).
///
/// A `Pq8GemmKernel<T>` can only be obtained when [`CpuFeatures::host`] satisfies
/// the underlying [`Candidate`]'s required features, and its [`Self::score`]
/// method accepts only [`Pq8DecodedBlock<T>`] and [`Pq8PackedQueries<T>`] of the
/// matching type `T`.
#[derive(Clone, Copy)]
pub struct Pq8GemmKernel<T: Pq8Half> {
    kind: Pq8GemmBackend,
    kernel: Kernel<RawGemmFn<T>>,
}

impl<T: Pq8Half> fmt::Debug for Pq8GemmKernel<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Pq8GemmKernel")
            .field("kind", &self.kind)
            .finish()
    }
}

impl<T: Pq8Half> Pq8GemmKernel<T> {
    #[inline]
    pub const fn backend(self) -> Pq8GemmBackend {
        self.kind
    }

    /// Compute `C [m_pad, n_pad] = A [m_pad, k_pad] * B_packed^T` into `out`.
    ///
    /// # Panics
    ///
    /// Panics if `a.k_pad() != b.k_pad()` or if `a.m_pad() * b.n_pad()` overflows `usize`.
    #[inline]
    pub fn score(self, a: &Pq8DecodedBlock<T>, b: &Pq8PackedQueries<T>, out: &mut Vec<f32>) {
        assert_eq!(
            a.k_pad, b.k_pad,
            "decoded block k_pad ({}) must match packed queries k_pad ({})",
            a.k_pad, b.k_pad
        );
        let out_len = a.m_pad.checked_mul(b.n_pad).unwrap_or_else(|| {
            panic!(
                "GEMM output shape m_pad={} x n_pad={} overflows usize",
                a.m_pad, b.n_pad
            )
        });
        out.resize(out_len, 0.0);
        if a.m_pad == 0 || b.n_pad == 0 || a.k_pad == 0 {
            return;
        }
        // SAFETY: `self.kernel` was produced by `Candidate::kernel()`, which
        // verified the host CPU features, and `gemm_*_checked` re-verifies all
        // buffer lengths and tile multiples.
        unsafe {
            (self.kernel.as_fn())(&a.buf, a.m_pad, a.a_stride, &b.buf, b.n_pad, a.k_pad, out);
        }
    }
}

/// Format-tagged union of capability-checked `bf16` and `f16` PQ8 GEMM kernels.
#[derive(Debug, Clone, Copy)]
pub enum AnyPq8GemmKernel {
    Bf16(Pq8GemmKernel<bf16>),
    F16(Pq8GemmKernel<f16>),
}

impl AnyPq8GemmKernel {
    #[inline]
    pub const fn backend(self) -> Pq8GemmBackend {
        match self {
            Self::Bf16(k) => k.backend(),
            Self::F16(k) => k.backend(),
        }
    }

    #[inline]
    pub const fn uses_fp16(self) -> bool {
        matches!(self, Self::F16(_))
    }
}

fn amx_globally_disabled() -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED.get_or_init(|| {
        std::env::var("LANCE_DISABLE_AMX")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"))
    })
}

/// Enumerate all `bf16` PQ8 GEMM kernels supported by this host CPU (best first),
/// ignoring `LANCE_DISABLE_AMX`. Useful for benchmarks and side-by-side testing.
pub fn available_pq8_gemm_bf16_kernels() -> Vec<Pq8GemmKernel<bf16>> {
    BF16_GEMM_CANDIDATES
        .iter()
        .filter_map(|(kind, cand)| {
            cand.kernel().map(|kernel| Pq8GemmKernel {
                kind: *kind,
                kernel,
            })
        })
        .collect()
}

/// Enumerate all native `f16` PQ8 GEMM kernels supported by this host CPU (best first),
/// ignoring `LANCE_DISABLE_AMX`. Useful for benchmarks and side-by-side testing.
pub fn available_pq8_gemm_f16_kernels() -> Vec<Pq8GemmKernel<f16>> {
    F16_GEMM_CANDIDATES
        .iter()
        .filter_map(|(kind, cand)| {
            cand.kernel().map(|kernel| Pq8GemmKernel {
                kind: *kind,
                kernel,
            })
        })
        .collect()
}

/// Select the best supported `bf16` PQ8 GEMM kernel on this host, honoring
/// `LANCE_DISABLE_AMX`.
pub fn select_pq8_gemm_bf16() -> Option<Pq8GemmKernel<bf16>> {
    let disable_amx = amx_globally_disabled();
    BF16_GEMM_CANDIDATES
        .iter()
        .filter(|(kind, _)| !(disable_amx && kind.is_amx()))
        .find_map(|(kind, cand)| {
            cand.kernel().map(|kernel| Pq8GemmKernel {
                kind: *kind,
                kernel,
            })
        })
}

/// Select the best supported native `f16` PQ8 GEMM kernel on this host,
/// honoring `LANCE_DISABLE_AMX`.
pub fn select_pq8_gemm_f16() -> Option<Pq8GemmKernel<f16>> {
    let disable_amx = amx_globally_disabled();
    F16_GEMM_CANDIDATES
        .iter()
        .filter(|(kind, _)| !(disable_amx && kind.is_amx()))
        .find_map(|(kind, cand)| {
            cand.kernel().map(|kernel| Pq8GemmKernel {
                kind: *kind,
                kernel,
            })
        })
}

/// Select the best supported PQ8 GEMM kernel on this host.
///
/// When `prefer_f16` is `true` (native `f16` codebook and queries):
/// 1. `AMX-FP16` (if supported and AMX not disabled via `LANCE_DISABLE_AMX`)
/// 2. `AMX-BF16` (if supported and AMX not disabled — e.g. Sapphire Rapids, where
///    AMX-BF16 tile throughput exceeds vector AVX-512 FP16->FP32 FMA)
/// 3. `AVX-512 FP16` (`x86-64-v4` widening `VCVTPH2PS + VFMADD231PS`, zero `f16 -> bf16` loss)
/// 4. `AVX-512 BF16`
///
/// When `prefer_f16` is `false`: selects [`select_pq8_gemm_bf16`].
pub fn select_pq8_gemm(prefer_f16: bool) -> Option<AnyPq8GemmKernel> {
    if !prefer_f16 {
        return select_pq8_gemm_bf16().map(AnyPq8GemmKernel::Bf16);
    }
    let f16_k = select_pq8_gemm_f16();
    let bf16_k = select_pq8_gemm_bf16();
    match (f16_k, bf16_k) {
        (Some(fk), _) if fk.backend().is_amx() => Some(AnyPq8GemmKernel::F16(fk)),
        (_, Some(bk)) if bk.backend().is_amx() => Some(AnyPq8GemmKernel::Bf16(bk)),
        (Some(fk), _) => Some(AnyPq8GemmKernel::F16(fk)),
        (None, Some(bk)) => Some(AnyPq8GemmKernel::Bf16(bk)),
        (None, None) => None,
    }
}

// ---------------------------------------------------------------------------
// Conversion, VNNI Query Packing & Transposed PQ8 Block Decode
// ---------------------------------------------------------------------------

/// IEEE round-to-nearest-even `f32 -> bf16`.
#[inline(always)]
pub fn f32_to_bf16_rne(x: f32) -> bf16 {
    let bits = x.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return bf16::from_bits(((bits >> 16) as u16) | 0x0040);
    }
    let lsb = (bits >> 16) & 1;
    bf16::from_bits((bits.wrapping_add(0x7fff + lsb) >> 16) as u16)
}

type ConvertF32ToBf16Fn = unsafe fn(&[f32], &mut [bf16]);

#[cfg(all(kernel_support = "avx512_pq8", target_arch = "x86_64"))]
unsafe fn convert_f32_to_bf16_avx512_checked(src: &[f32], dst: &mut [bf16]) {
    assert_eq!(src.len(), dst.len());
    if src.is_empty() {
        return;
    }
    // SAFETY: Caller satisfies `X86_64_V4_BF16` per `Candidate` contract, and
    // `src.len() == dst.len()`.
    unsafe {
        lance_pq8_f32_to_bf16_avx512(src.as_ptr(), as_u16_mut_slice(dst).as_mut_ptr(), src.len());
    }
}

lance_core::target_kernel! {
    #[target_features()]
    #[candidate(CONVERT_F32_TO_BF16_PORTABLE: ConvertF32ToBf16Fn)]
    fn convert_f32_to_bf16_portable(src: &[f32], dst: &mut [bf16]) {
        assert_eq!(src.len(), dst.len());
        for (s, d) in src.iter().zip(dst.iter_mut()) {
            *d = f32_to_bf16_rne(*s);
        }
    }
}

lance_core::dispatch! {
    static CONVERT_F32_TO_BF16: Dispatch<ConvertF32ToBf16Fn> = &[
        #[cfg(all(kernel_support = "avx512_pq8", target_arch = "x86_64"))]
        // SAFETY: `convert_f32_to_bf16_avx512_checked` checks `src.len() == dst.len()`;
        // its only remaining precondition is `X86_64_V4_BF16`.
        unsafe {
            Candidate::new(
                "convert_f32_to_bf16_avx512",
                X86_64_V4_BF16,
                convert_f32_to_bf16_avx512_checked,
            )
        },
        CONVERT_F32_TO_BF16_PORTABLE,
    ];
}

/// Convert `f32` slice to `bf16`, using AVX-512BF16 (`VCVTNE2PS2BF16`) when available.
pub fn convert_f32_to_bf16(src: &[f32], dst: &mut Vec<bf16>) {
    dst.resize(src.len(), bf16::ZERO);
    if src.is_empty() {
        return;
    }
    let kernel = CONVERT_F32_TO_BF16.get().as_fn();
    // SAFETY: `get()` verified host features for the selected candidate, and
    // `dst` was just resized to `src.len()`.
    unsafe {
        kernel(src, dst.as_mut_slice());
    }
}

/// Convert `f16` slice to `bf16`.
pub fn convert_f16_to_bf16(src: &[f16], dst: &mut Vec<bf16>) {
    dst.resize(src.len(), bf16::ZERO);
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        *d = f32_to_bf16_rne(s.to_f32());
    }
}

/// Pack `[n_queries, dim]` row-major `bf16` or `f16` queries into the
/// panel-major VNNI-interleaved layout `[n_pad/16, k_pad/32, 16, 32]`.
///
/// Returns `n_pad = round_up(n_queries, 16)`.
pub fn pack_queries_vnni<T: Pq8Half>(
    queries: &[T],
    n_queries: usize,
    dim: usize,
    out: &mut Pq8PackedQueries<T>,
) -> usize {
    let expected = n_queries
        .checked_mul(dim)
        .unwrap_or_else(|| panic!("query shape n_queries={n_queries} x dim={dim} overflows usize"));
    assert_eq!(
        queries.len(),
        expected,
        "queries must hold n_queries * dim = {expected} elements, got {}",
        queries.len()
    );
    out.pack_strided(queries, n_queries, dim, dim);
    out.n_pad()
}

struct DecodeTransposedArgs<'a> {
    codes: &'a [u8],
    n_list: usize,
    blk_start: usize,
    n_blk: usize,
    m_sub: usize,
    dsub: usize,
    cb_u16: &'a [u16],
    norm2: Option<(&'a [f32], &'a mut [f32])>,
    a_out: &'a mut [u16],
    a_stride: usize,
    k_pad: usize,
    m_pad: usize,
}

type DecodeTransposedFn = unsafe fn(DecodeTransposedArgs<'_>);

fn validate_decode_args(args: &DecodeTransposedArgs<'_>) -> usize {
    let DecodeTransposedArgs {
        codes,
        n_list,
        blk_start,
        n_blk,
        m_sub,
        dsub,
        cb_u16,
        ref norm2,
        ref a_out,
        a_stride,
        k_pad,
        m_pad,
    } = *args;
    let dim = m_sub
        .checked_mul(dsub)
        .unwrap_or_else(|| panic!("m_sub={m_sub} x dsub={dsub} overflows usize"));
    let expected_codes = m_sub
        .checked_mul(n_list)
        .unwrap_or_else(|| panic!("m_sub={m_sub} x n_list={n_list} overflows usize"));
    assert_eq!(
        codes.len(),
        expected_codes,
        "codes length {} must equal m_sub * n_list = {expected_codes}",
        codes.len()
    );
    let blk_end = blk_start
        .checked_add(n_blk)
        .unwrap_or_else(|| panic!("blk_start={blk_start} + n_blk={n_blk} overflows usize"));
    assert!(
        blk_end <= n_list,
        "blk_start + n_blk ({blk_end}) exceeds n_list ({n_list})"
    );
    let expected_cb = m_sub
        .checked_mul(256)
        .and_then(|v| v.checked_mul(dsub))
        .unwrap_or_else(|| panic!("codebook size m_sub={m_sub} x 256 x dsub={dsub} overflows"));
    assert_eq!(
        cb_u16.len(),
        expected_cb,
        "codebook length {} must equal m_sub * 256 * dsub = {expected_cb}",
        cb_u16.len()
    );
    if let Some((cb_n2, out_n2)) = norm2.as_ref() {
        let expected_n2 = m_sub
            .checked_mul(256)
            .unwrap_or_else(|| panic!("cb_norm2 size m_sub={m_sub} x 256 overflows"));
        assert_eq!(
            cb_n2.len(),
            expected_n2,
            "cb_norm2 length {} must equal m_sub * 256 = {expected_n2}",
            cb_n2.len()
        );
        assert!(
            out_n2.len() >= n_blk,
            "cand_norm2_out length {} must be >= n_blk ({n_blk})",
            out_n2.len()
        );
    }
    assert!(k_pad >= dim, "k_pad ({k_pad}) must be >= dim ({dim})");
    assert!(
        a_stride >= k_pad,
        "a_stride ({a_stride}) must be >= k_pad ({k_pad})"
    );
    assert!(m_pad >= n_blk, "m_pad ({m_pad}) must be >= n_blk ({n_blk})");
    let min_a = strided_len(m_pad, a_stride, k_pad)
        .unwrap_or_else(|| panic!("A shape m_pad={m_pad} x a_stride={a_stride} overflows usize"));
    assert!(
        a_out.len() >= min_a,
        "a_out length {} is smaller than required {min_a}",
        a_out.len()
    );
    dim
}

#[cfg(all(kernel_support = "avx512_pq8", target_arch = "x86_64"))]
unsafe fn decode_transposed_avx512_checked(args: DecodeTransposedArgs<'_>) {
    validate_decode_args(&args);
    let DecodeTransposedArgs {
        codes,
        n_list,
        blk_start,
        n_blk,
        m_sub,
        dsub,
        cb_u16,
        norm2,
        a_out,
        a_stride,
        k_pad,
        m_pad,
    } = args;
    if n_blk == 0 || m_sub == 0 || dsub == 0 {
        if let Some((_, out_n2)) = norm2 {
            out_n2[..n_blk].fill(0.0);
        }
        return;
    }
    let (cb_n2_ptr, out_n2_ptr) = match norm2 {
        Some((cb_n2, out_n2)) => (cb_n2.as_ptr(), out_n2.as_mut_ptr()),
        None => (std::ptr::null(), std::ptr::null_mut()),
    };
    // SAFETY: Caller satisfies `X86_64_V4_BF16` per `Candidate` contract, and
    // `validate_decode_args` verified every pointer bound and stride with checked math.
    unsafe {
        lance_pq8_decode_transposed_u16_avx512(
            codes.as_ptr(),
            n_list,
            blk_start,
            n_blk,
            m_sub,
            dsub,
            cb_u16.as_ptr(),
            cb_n2_ptr,
            a_out.as_mut_ptr(),
            a_stride,
            k_pad,
            m_pad,
            out_n2_ptr,
        );
    }
}

lance_core::target_kernel! {
    #[target_features()]
    #[candidate(DECODE_TRANSPOSED_PORTABLE: DecodeTransposedFn)]
    fn decode_transposed_portable(args: DecodeTransposedArgs<'_>) {
        let dim = validate_decode_args(&args);
        let DecodeTransposedArgs {
            codes,
            n_list,
            blk_start,
            n_blk,
            m_sub,
            dsub,
            cb_u16,
            mut norm2,
            a_out,
            a_stride,
            k_pad,
            m_pad,
        } = args;
        if let Some((_, ref mut out_n2)) = norm2 {
            out_n2[..n_blk].fill(0.0);
        }
        if n_blk == 0 || m_sub == 0 || dsub == 0 {
            return;
        }
        if k_pad > dim {
            for i in 0..n_blk {
                a_out[i * a_stride + dim..i * a_stride + k_pad].fill(0);
            }
        }
        for i in n_blk..m_pad {
            a_out[i * a_stride..i * a_stride + k_pad].fill(0);
        }
        for m in 0..m_sub {
            let cm = &codes[m * n_list + blk_start..m * n_list + blk_start + n_blk];
            let cb_m = &cb_u16[m * 256 * dsub..];
            for (i, &c) in cm.iter().enumerate() {
                let c_idx = c as usize;
                let src = &cb_m[c_idx * dsub..(c_idx + 1) * dsub];
                let dst = &mut a_out[i * a_stride + m * dsub..i * a_stride + (m + 1) * dsub];
                dst.copy_from_slice(src);
            }
            if let Some((cb_n2, ref mut out_n2)) = norm2 {
                let n2_m = &cb_n2[m * 256..];
                for (i, &c) in cm.iter().enumerate() {
                    out_n2[i] += n2_m[c as usize];
                }
            }
        }
    }
}

lance_core::dispatch! {
    static DECODE_PQ8_TRANSPOSED: Dispatch<DecodeTransposedFn> = &[
        #[cfg(all(kernel_support = "avx512_pq8", target_arch = "x86_64"))]
        // SAFETY: `decode_transposed_avx512_checked` validates all buffer preconditions;
        // its only remaining precondition is `X86_64_V4_BF16`.
        unsafe {
            Candidate::new(
                "decode_pq8_transposed_avx512",
                X86_64_V4_BF16,
                decode_transposed_avx512_checked,
            )
        },
        DECODE_TRANSPOSED_PORTABLE,
    ];
}

/// Decode a candidate block `[blk_start, blk_start + n_blk)` from Lance's
/// transposed PQ8 codes `[m_sub, n_list]` into row-major `out` `[m_pad, a_stride]`,
/// and optionally accumulate per-candidate squared norms from `norm2 = Some((cb_norm2, cand_norm2_out))`.
///
/// Returns `(m_pad, a_stride)` where `m_pad = round_up(n_blk, 16)`.
#[allow(clippy::too_many_arguments)]
pub fn decode_pq8_transposed_block<T: Pq8Half>(
    codes: &[u8],
    n_list: usize,
    blk_start: usize,
    n_blk: usize,
    m_sub: usize,
    dsub: usize,
    codebook: &[T],
    norm2: Option<(&[f32], &mut Vec<f32>)>,
    out: &mut Pq8DecodedBlock<T>,
) -> (usize, usize) {
    let dim = m_sub
        .checked_mul(dsub)
        .unwrap_or_else(|| panic!("m_sub={m_sub} x dsub={dsub} overflows usize"));
    let k_pad = pq8_padded_dim(dim);
    let a_stride = pq8_a_stride(dim);
    let m_pad = round_up_checked(n_blk, 16)
        .unwrap_or_else(|| panic!("n_blk = {n_blk} overflows 16-aligned m_pad"));
    let total_a = m_pad
        .checked_mul(a_stride)
        .unwrap_or_else(|| panic!("A shape m_pad={m_pad} x a_stride={a_stride} overflows usize"));

    out.buf.resize(total_a, T::zero());
    out.n_blk = n_blk;
    out.m_pad = m_pad;
    out.a_stride = a_stride;
    out.k_pad = k_pad;

    let norm2_slices = norm2.map(|(cb_n2, cand_n2)| {
        cand_n2.resize(n_blk, 0.0);
        (cb_n2, cand_n2.as_mut_slice())
    });

    // Validate unconditionally (even when `n_blk == 0`) so malformed `blk_start`
    // or mismatched `codes` / `codebook` / `cb_norm2` lengths always panic.
    let kernel = DECODE_PQ8_TRANSPOSED.get().as_fn();
    // SAFETY: `get()` verified host features for the selected candidate, and
    // every candidate validates all slice lengths and strides with checked math.
    unsafe {
        kernel(DecodeTransposedArgs {
            codes,
            n_list,
            blk_start,
            n_blk,
            m_sub,
            dsub,
            cb_u16: as_u16_slice(codebook),
            norm2: norm2_slices,
            a_out: as_u16_mut_slice(&mut out.buf),
            a_stride,
            k_pad,
            m_pad,
        });
    }

    (m_pad, a_stride)
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    fn ref_dot_bf16(a: &[bf16], b: &[bf16]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| x.to_f32() * y.to_f32())
            .sum()
    }

    fn ref_dot_fp16(a: &[f16], b: &[f16]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| x.to_f32() * y.to_f32())
            .sum()
    }

    #[test]
    fn test_f32_to_bf16_rne_and_layout_helpers() {
        assert_eq!(pq8_padded_dim(0), 0);
        assert_eq!(pq8_padded_dim(1), 32);
        assert_eq!(pq8_padded_dim(32), 32);
        assert_eq!(pq8_padded_dim(33), 64);
        assert_eq!(pq8_padded_dim(200), 224);
        assert_eq!(pq8_padded_dim(1536), 1536);

        // 64-multiple k_pad gets +32 u16 (1 cache line) anti-aliasing stride
        assert_eq!(pq8_a_stride(32), 32);
        assert_eq!(pq8_a_stride(64), 96);
        assert_eq!(pq8_a_stride(96), 96);
        assert_eq!(pq8_a_stride(128), 160);
        assert_eq!(pq8_a_stride(1536), 1568);

        // Exact RNE tie-breaking + NaN preservation
        assert_eq!(f32_to_bf16_rne(0.0).to_bits(), 0x0000);
        assert_eq!(f32_to_bf16_rne(-0.0).to_bits(), 0x8000);
        assert_eq!(f32_to_bf16_rne(1.0).to_bits(), 0x3f80);
        // Tie with even LSB (0x3f80_8000 -> rounds to even 0x3f80)
        assert_eq!(
            f32_to_bf16_rne(f32::from_bits(0x3f80_8000)).to_bits(),
            0x3f80
        );
        // Tie with odd LSB (0x3f81_8000 -> rounds to even 0x3f82)
        assert_eq!(
            f32_to_bf16_rne(f32::from_bits(0x3f81_8000)).to_bits(),
            0x3f82
        );
        // Quiet NaN payload doesn't collapse to Inf
        let nan_bf16 = f32_to_bf16_rne(f32::from_bits(0x7fc0_0001)).to_bits();
        assert!(
            (nan_bf16 & 0x7fff) > 0x7f80,
            "NaN collapsed to Inf: {nan_bf16:#x}"
        );

        // Vectorized convert_f32_to_bf16 matches scalar RNE across tail lengths
        let vals: Vec<f32> = (0..77)
            .map(|i| (i as f32 - 38.0) * 0.137 + f32::from_bits(0x3f81_8000) * ((i & 1) as f32))
            .collect();
        let mut vec_out = Vec::new();
        convert_f32_to_bf16(&vals, &mut vec_out);
        let scalar_out: Vec<bf16> = vals.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        assert_eq!(vec_out, scalar_out);
    }

    #[test]
    fn test_decode_subrange_empty_and_norm2_consistency() {
        let m_sub = 4usize;
        let dsub = 8usize;
        let dim = m_sub * dsub;
        let n_list = 20usize;
        let codes: Vec<u8> = (0..m_sub * n_list).map(|i| (i * 13 + 7) as u8).collect();
        let cb: Vec<bf16> = (0..m_sub * 256 * dsub)
            .map(|i| bf16::from_bits((i & 0x7bff) as u16))
            .collect();
        let cb_n2: Vec<f32> = (0..m_sub * 256).map(|i| (i % 19) as f32 * 0.25).collect();

        // Empty block (n_blk == 0) must not panic or touch invalid pointers
        let mut a = Pq8DecodedBlock::<bf16>::new();
        let mut n2 = vec![99.0f32; 4];
        let (m_pad, a_stride) = decode_pq8_transposed_block(
            &codes,
            n_list,
            n_list,
            0,
            m_sub,
            dsub,
            &cb,
            Some((&cb_n2, &mut n2)),
            &mut a,
        );
        assert_eq!(m_pad, 0);
        assert_eq!(a_stride, 32);
        assert!(a.as_slice().is_empty());
        assert!(n2.is_empty());

        // Non-zero subrange [5, 14) must match full decode rows 5..14
        let mut a_full = Pq8DecodedBlock::<bf16>::new();
        let mut n2_full = Vec::new();
        decode_pq8_transposed_block(
            &codes,
            n_list,
            0,
            n_list,
            m_sub,
            dsub,
            &cb,
            Some((&cb_n2, &mut n2_full)),
            &mut a_full,
        );

        let blk_start = 5usize;
        let n_blk = 9usize;
        let mut a_sub = Pq8DecodedBlock::<bf16>::new();
        let mut n2_sub = vec![123.0f32; 16]; // stale data must be overwritten cleanly
        let (m_pad_sub, stride_sub) = decode_pq8_transposed_block(
            &codes,
            n_list,
            blk_start,
            n_blk,
            m_sub,
            dsub,
            &cb,
            Some((&cb_n2, &mut n2_sub)),
            &mut a_sub,
        );
        assert_eq!(m_pad_sub, 16);
        assert_eq!(n2_sub.len(), n_blk);
        for i in 0..n_blk {
            assert_eq!(
                &a_sub.as_slice()[i * stride_sub..i * stride_sub + dim],
                &a_full.as_slice()
                    [(blk_start + i) * stride_sub..(blk_start + i) * stride_sub + dim],
            );
            assert!((n2_sub[i] - n2_full[blk_start + i]).abs() < 1e-6);
        }
        // Padding rows [n_blk, m_pad_sub) must be zeroed
        for i in n_blk..m_pad_sub {
            assert!(
                a_sub.as_slice()[i * stride_sub..i * stride_sub + dim]
                    .iter()
                    .all(|&x| x.to_bits() == 0)
            );
        }
    }

    #[test]
    #[should_panic(expected = "overflows usize")]
    fn test_checked_bounds_reject_blk_start_overflow() {
        let codes = vec![0u8; 4 * 8];
        let cb = vec![bf16::ZERO; 4 * 256 * 8];
        let mut a = Pq8DecodedBlock::<bf16>::new();
        decode_pq8_transposed_block(&codes, 8, usize::MAX - 2, 5, 4, 8, &cb, None, &mut a);
    }

    #[test]
    #[should_panic(expected = "overflows usize")]
    fn test_checked_bounds_reject_pack_overflow() {
        let q = [bf16::ZERO; 1];
        let mut packed = Pq8PackedQueries::<bf16>::new();
        pack_queries_vnni(&q, usize::MAX, 2, &mut packed);
    }

    #[test]
    fn test_decode_and_gemm_all_backends() {
        let mut ran: Vec<Pq8GemmBackend> = Vec::new();
        let mut skipped: Vec<Pq8GemmBackend> = Vec::new();
        for (kind, cand) in BF16_GEMM_CANDIDATES {
            if cand.kernel().is_some() {
                ran.push(*kind);
            } else {
                skipped.push(*kind);
            }
        }
        for (kind, cand) in F16_GEMM_CANDIDATES {
            if cand.kernel().is_some() {
                ran.push(*kind);
            } else {
                skipped.push(*kind);
            }
        }
        // Write directly to stderr so CI logs report executed vs skipped kernels
        // even when libtest captures ordinary output on passing tests.
        writeln!(
            std::io::stderr().lock(),
            "pq8_gemm backends: ran={ran:?}, skipped={skipped:?}"
        )
        .unwrap();

        // Test shapes: non-multiples of 16/32, plus dsub in {16, 8, 24, 6, 4}
        let shapes = [
            (37usize, 19usize, 128usize, 8usize), // dsub=16, k_pad=128 (64-mult -> stride 160)
            (50usize, 33usize, 200usize, 25usize), // dsub=8,  k_pad=224 (tail k-pad!)
            (17usize, 7usize, 1536usize, 64usize), // dsub=24, k_pad=1536, single B panel (<16)
            (64usize, 32usize, 96usize, 16usize), // dsub=6,  generic dsub path, exact 64x32
            (29usize, 16usize, 64usize, 16usize), // dsub=4,  exact 16 queries
        ];

        let mut seed = 0x1234_5678_9abc_def0u64;
        fn next_f32(seed: &mut u64) -> f32 {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((*seed >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
        }

        for (n_list, n_q, dim, m_sub) in shapes {
            let dsub = dim / m_sub;
            let cb_f32: Vec<f32> = (0..m_sub * 256 * dsub)
                .map(|_| next_f32(&mut seed))
                .collect();
            let mut cb_norm2 = vec![0.0f32; m_sub * 256];
            for m in 0..m_sub {
                for c in 0..256 {
                    let sub = &cb_f32[(m * 256 + c) * dsub..(m * 256 + c + 1) * dsub];
                    cb_norm2[m * 256 + c] = sub.iter().map(|v| v * v).sum();
                }
            }

            let mut cb_bf16 = Vec::new();
            convert_f32_to_bf16(&cb_f32, &mut cb_bf16);

            let codes: Vec<u8> = (0..m_sub * n_list)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (seed >> 56) as u8
                })
                .collect();

            let q_f32: Vec<f32> = (0..n_q * dim).map(|_| next_f32(&mut seed)).collect();
            let mut q_bf16 = Vec::new();
            convert_f32_to_bf16(&q_f32, &mut q_bf16);

            let mut b_packed = Pq8PackedQueries::<bf16>::new();
            let n_pad = pack_queries_vnni(&q_bf16, n_q, dim, &mut b_packed);

            let mut a_decoded = Pq8DecodedBlock::<bf16>::new();
            let mut cand_norm2 = Vec::new();
            let (_m_pad, a_stride) = decode_pq8_transposed_block(
                &codes,
                n_list,
                0,
                n_list,
                m_sub,
                dsub,
                &cb_bf16,
                Some((&cb_norm2, &mut cand_norm2)),
                &mut a_decoded,
            );

            // Verify decoded rows & candidate norm2 against reference
            for i in 0..n_list {
                let mut ref_n2 = 0.0f32;
                for m in 0..m_sub {
                    let c = codes[m * n_list + i] as usize;
                    ref_n2 += cb_norm2[m * 256 + c];
                    let want = &cb_bf16[(m * 256 + c) * dsub..(m * 256 + c + 1) * dsub];
                    let got = &a_decoded.as_slice()
                        [i * a_stride + m * dsub..i * a_stride + (m + 1) * dsub];
                    assert_eq!(got, want, "decoded mismatch at row {i} sub {m}");
                }
                assert!(
                    (cand_norm2[i] - ref_n2).abs() < 1e-3,
                    "norm2 mismatch row {i}: got {}, want {ref_n2}",
                    cand_norm2[i]
                );
            }

            // Reference bf16 GEMM output
            let mut ref_bf16_out = vec![0.0f32; n_list * n_q];
            for i in 0..n_list {
                let a_row = &a_decoded.as_slice()[i * a_stride..i * a_stride + dim];
                for j in 0..n_q {
                    let q_row = &q_bf16[j * dim..(j + 1) * dim];
                    ref_bf16_out[i * n_q + j] = ref_dot_bf16(a_row, q_row);
                }
            }

            for (kind, cand) in BF16_GEMM_CANDIDATES {
                let Some(raw_k) = cand.kernel() else {
                    continue;
                };
                let kernel = Pq8GemmKernel {
                    kind: *kind,
                    kernel: raw_k,
                };
                let mut out = Vec::new();
                kernel.score(&a_decoded, &b_packed, &mut out);
                for i in 0..n_list {
                    for j in 0..n_q {
                        let got = out[i * n_pad + j];
                        let want = ref_bf16_out[i * n_q + j];
                        assert!(
                            (got - want).abs() < 1e-3 * (1.0 + want.abs()),
                            "{kind:?} shape ({n_list},{n_q},{dim},{m_sub}) [{i},{j}]: got {got}, want {want}"
                        );
                    }
                }
                #[cfg(all(
                    kernel_support = "amx_fp16",
                    target_arch = "x86_64",
                    target_os = "linux"
                ))]
                if kind.is_amx() {
                    assert!(
                        !crate::simd::amx_fp16::tile_config_is_live_for_test(),
                        "tile config leaked after {kind:?} GEMM"
                    );
                }
            }

            // FP16 candidates (AMX-FP16 and AVX-512 FP16->FP32 widening)
            let cb_f16: Vec<f16> = cb_f32.iter().map(|&v| f16::from_f32(v)).collect();
            let q_f16: Vec<f16> = q_f32.iter().map(|&v| f16::from_f32(v)).collect();
            let mut b_f16 = Pq8PackedQueries::<f16>::new();
            let n_pad_f16 = pack_queries_vnni(&q_f16, n_q, dim, &mut b_f16);
            let mut a_f16 = Pq8DecodedBlock::<f16>::new();
            let (_m_pad_f16, a_stride_f16) = decode_pq8_transposed_block(
                &codes, n_list, 0, n_list, m_sub, dsub, &cb_f16, None, &mut a_f16,
            );
            for (kind, cand) in F16_GEMM_CANDIDATES {
                let Some(raw_k) = cand.kernel() else {
                    continue;
                };
                let kernel = Pq8GemmKernel {
                    kind: *kind,
                    kernel: raw_k,
                };
                let mut out_f16 = Vec::new();
                kernel.score(&a_f16, &b_f16, &mut out_f16);
                for i in 0..n_list {
                    for j in 0..n_q {
                        let got = out_f16[i * n_pad_f16 + j];
                        let want = ref_dot_fp16(
                            &a_f16.as_slice()[i * a_stride_f16..i * a_stride_f16 + dim],
                            &q_f16[j * dim..(j + 1) * dim],
                        );
                        assert!(
                            (got - want).abs() < 1e-3 * (1.0 + want.abs()),
                            "{kind:?} shape ({n_list},{n_q},{dim},{m_sub}) [{i},{j}]: got {got}, want {want}"
                        );
                    }
                }
                #[cfg(all(
                    kernel_support = "amx_fp16",
                    target_arch = "x86_64",
                    target_os = "linux"
                ))]
                if kind.is_amx() {
                    assert!(
                        !crate::simd::amx_fp16::tile_config_is_live_for_test(),
                        "tile config leaked after {kind:?} GEMM"
                    );
                }
            }
        }
    }

    /// Regression test for large finite `f16` inputs whose partial sum exceeds
    /// `f16::MAX` (65,504): every FP16 backend must widen to `f32` before
    /// accumulating rather than overflowing to `Inf`.
    #[test]
    fn test_fp16_large_finite_values_do_not_overflow() {
        let mut ran: Vec<Pq8GemmBackend> = Vec::new();
        let mut skipped: Vec<Pq8GemmBackend> = Vec::new();

        for (val, dim, m_sub) in [(64.0f32, 128usize, 16usize), (256.0f32, 512usize, 32usize)] {
            let dsub = dim / m_sub;
            let n_list = 19usize;
            let n_q = 17usize;
            let elem = f16::from_f32(val);
            let cb_f16 = vec![elem; m_sub * 256 * dsub];
            let codes = vec![0u8; m_sub * n_list];
            let q_f16 = vec![elem; n_q * dim];

            let mut a_f16 = Pq8DecodedBlock::<f16>::new();
            let (_m_pad, _a_stride) = decode_pq8_transposed_block(
                &codes, n_list, 0, n_list, m_sub, dsub, &cb_f16, None, &mut a_f16,
            );
            let mut b_f16 = Pq8PackedQueries::<f16>::new();
            let n_pad = pack_queries_vnni(&q_f16, n_q, dim, &mut b_f16);

            let want = ref_dot_fp16(&a_f16.as_slice()[..dim], &q_f16[..dim]);
            assert!(
                want.is_finite() && want > f16::MAX.to_f32(),
                "expected finite reference dot > f16::MAX, got {want}"
            );

            for (kind, cand) in F16_GEMM_CANDIDATES {
                let Some(raw_k) = cand.kernel() else {
                    if !skipped.contains(kind) {
                        skipped.push(*kind);
                    }
                    continue;
                };
                if !ran.contains(kind) {
                    ran.push(*kind);
                }
                let kernel = Pq8GemmKernel {
                    kind: *kind,
                    kernel: raw_k,
                };
                let mut out = Vec::new();
                kernel.score(&a_f16, &b_f16, &mut out);
                for i in 0..n_list {
                    for j in 0..n_q {
                        let got = out[i * n_pad + j];
                        assert!(
                            got.is_finite(),
                            "{kind:?} overflowed to {got} on val={val}, dim={dim} [{i},{j}]"
                        );
                        assert!(
                            (got - want).abs() <= 1e-4 * want.abs(),
                            "{kind:?} val={val}, dim={dim} [{i},{j}]: got {got}, want {want}"
                        );
                    }
                }
            }
        }
        writeln!(
            std::io::stderr().lock(),
            "pq8_gemm fp16 large-finite test: ran={ran:?}, skipped={skipped:?}"
        )
        .unwrap();
    }

    #[test]
    fn test_load_rows_dense_gemm() {
        let m_rows = 21usize;
        let n_cols = 37usize;
        let dim = 68usize;

        let a_f32: Vec<f32> = (0..m_rows * dim)
            .map(|i| (((i * 23 + 7) % 101) as f32 - 50.0) * 0.05)
            .collect();
        let b_f32: Vec<f32> = (0..n_cols * dim)
            .map(|i| (((i * 19 + 11) % 97) as f32 - 48.0) * 0.05)
            .collect();

        let mut a_bf16_vec = Vec::new();
        let mut b_bf16_vec = Vec::new();
        convert_f32_to_bf16(&a_f32, &mut a_bf16_vec);
        convert_f32_to_bf16(&b_f32, &mut b_bf16_vec);

        let mut a_blk = Pq8DecodedBlock::<bf16>::new();
        let (_m_pad, a_stride) = a_blk.load_rows(&a_bf16_vec, m_rows, dim);
        let mut b_packed = Pq8PackedQueries::<bf16>::new();
        let n_pad = pack_queries_vnni(&b_bf16_vec, n_cols, dim, &mut b_packed);

        for kernel in available_pq8_gemm_bf16_kernels() {
            let mut out = Vec::new();
            kernel.score(&a_blk, &b_packed, &mut out);
            for i in 0..m_rows {
                let a_row = &a_blk.as_slice()[i * a_stride..i * a_stride + dim];
                for j in 0..n_cols {
                    let b_row = &b_bf16_vec[j * dim..(j + 1) * dim];
                    let want = ref_dot_bf16(a_row, b_row);
                    let got = out[i * n_pad + j];
                    assert!(
                        (got - want).abs() <= 1e-4 * (1.0 + want.abs()),
                        "{:?} load_rows [{i},{j}]: got {got}, want {want}",
                        kernel.backend()
                    );
                }
            }
        }
    }
}
