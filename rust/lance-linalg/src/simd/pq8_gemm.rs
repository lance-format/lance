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
//! Kernel symbols are named in plain code spans rather than intra-doc links
//! because they are `kernel_support`-gated and absent on builds without the
//! corresponding C compiler support.

use std::sync::OnceLock;

use half::f16;

/// Active compute backend for batched PQ8 decode + GEMM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pq8GemmBackend {
    /// Disabled; fall back to Lance's per-query LUT scan.
    Off,
    /// AVX-512 BF16 (`VDPBF16PS`) register-blocked 8x16 GEMM.
    Avx512Bf16,
    /// AVX-512 FP16 (`VFMADD231PH`) register-blocked 8x16 GEMM (native f16 with periodic FP32 flush).
    Avx512Fp16,
    /// AMX-BF16 (`TDPBF16PS`) tile GEMM (SPR / EMR / GNR+).
    AmxBf16,
    /// AMX-FP16 (`TDPFP16PS`) tile GEMM (GNR+, zero conversion on native f16 codebooks).
    AmxFp16,
}

impl Pq8GemmBackend {
    #[inline]
    pub fn uses_fp16(self) -> bool {
        matches!(self, Self::AmxFp16 | Self::Avx512Fp16)
    }

    #[inline]
    pub fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }
}

#[cfg(all(
    kernel_support = "amx_bf16_pq8",
    target_arch = "x86_64",
    target_os = "linux"
))]
unsafe extern "C" {
    fn lance_pq8_amx_request_perm() -> i32;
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

/// Hardware + OS capability probe for AMX-BF16 (`TDPBF16PS`).
/// Ignores `LANCE_DISABLE_AMX` so unit tests can always exercise the kernel.
pub fn amx_bf16_supported() -> bool {
    #[cfg(all(
        kernel_support = "amx_bf16_pq8",
        target_arch = "x86_64",
        target_os = "linux"
    ))]
    {
        static SUPPORTED: OnceLock<bool> = OnceLock::new();
        return *SUPPORTED.get_or_init(|| {
            use std::arch::x86_64::__cpuid_count;
            // SAFETY: CPUID is always available on x86_64 and accesses no memory.
            #[allow(unused_unsafe)]
            let leaf7_0 = unsafe { __cpuid_count(7, 0) };
            let amx_tile = (leaf7_0.edx & (1 << 24)) != 0;
            let amx_bf16 = (leaf7_0.edx & (1 << 22)) != 0;
            if !(amx_tile && amx_bf16) {
                return false;
            }
            // SAFETY: The C wrapper issues only the idempotent Linux
            // `arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)` syscall.
            unsafe { lance_pq8_amx_request_perm() == 0 }
        });
    }
    #[allow(unreachable_code)]
    false
}

/// Hardware + OS capability probe for AMX-FP16 PQ8 GEMM (`TDPFP16PS`).
pub fn amx_fp16_pq8_supported() -> bool {
    #[cfg(all(
        kernel_support = "amx_fp16_pq8",
        kernel_support = "amx_fp16",
        target_arch = "x86_64",
        target_os = "linux"
    ))]
    {
        return crate::simd::amx_fp16::amx_supported();
    }
    #[allow(unreachable_code)]
    false
}

/// Hardware capability probe for AVX-512 BF16 PQ8 GEMM (`VDPBF16PS`).
pub fn avx512_bf16_pq8_supported() -> bool {
    #[cfg(all(kernel_support = "avx512_pq8", target_arch = "x86_64"))]
    {
        static SUPPORTED: OnceLock<bool> = OnceLock::new();
        return *SUPPORTED.get_or_init(|| {
            std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("avx512bf16")
        });
    }
    #[allow(unreachable_code)]
    false
}

/// Hardware capability probe for AVX-512 FP16 PQ8 GEMM (`VFMADD231PH`).
pub fn avx512_fp16_pq8_supported() -> bool {
    #[cfg(all(kernel_support = "avx512_fp16_pq8", target_arch = "x86_64"))]
    {
        static SUPPORTED: OnceLock<bool> = OnceLock::new();
        return *SUPPORTED.get_or_init(|| {
            if !(std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl"))
            {
                return false;
            }
            use std::arch::x86_64::__cpuid_count;
            // SAFETY: CPUID is always available on x86_64 and accesses no memory.
            #[allow(unused_unsafe)]
            let leaf7_0 = unsafe { __cpuid_count(7, 0) };
            (leaf7_0.edx & (1 << 23)) != 0
        });
    }
    #[allow(unreachable_code)]
    false
}

fn amx_globally_disabled() -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED.get_or_init(|| {
        std::env::var("LANCE_DISABLE_AMX")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"))
    })
}

fn select_pq8_gemm_backend_with(
    is_f16_native: bool,
    amx_disabled: bool,
    has_amx_fp16: bool,
    has_amx_bf16: bool,
    has_avx512_fp16: bool,
    has_avx512_bf16: bool,
) -> Pq8GemmBackend {
    if !amx_disabled {
        if is_f16_native && has_amx_fp16 {
            return Pq8GemmBackend::AmxFp16;
        }
        if has_amx_bf16 {
            return Pq8GemmBackend::AmxBf16;
        }
    }
    if is_f16_native && has_avx512_fp16 {
        return Pq8GemmBackend::Avx512Fp16;
    }
    if has_avx512_bf16 {
        Pq8GemmBackend::Avx512Bf16
    } else {
        Pq8GemmBackend::Off
    }
}

/// Select the runtime backend for batched PQ8 decode + GEMM.
///
/// Honors `LANCE_DISABLE_AMX=1|true|on` (consistent with `amx_fp16_available`),
/// falling back to AVX-512 FP16 (for native `f16` codebooks) or AVX-512 BF16.
pub fn select_pq8_gemm_backend(is_f16_native: bool) -> Pq8GemmBackend {
    select_pq8_gemm_backend_with(
        is_f16_native,
        amx_globally_disabled(),
        amx_fp16_pq8_supported(),
        amx_bf16_supported(),
        avx512_fp16_pq8_supported(),
        avx512_bf16_pq8_supported(),
    )
}

/// Minimum number of queries probing the same partition to route to decode+GEMM.
pub fn pq8_min_batch_for_gemm(backend: Pq8GemmBackend, dsub: usize) -> usize {
    match backend {
        Pq8GemmBackend::Off => usize::MAX,
        Pq8GemmBackend::AmxBf16 | Pq8GemmBackend::AmxFp16 => {
            if dsub <= 8 {
                2
            } else if dsub <= 16 {
                4
            } else {
                6
            }
        }
        // AVX-512 BF16 / FP16 compute 16-wide query panels at ~1/8 AMX peak, so they
        // need higher B_list to amortize decode expansion over LUT lookups.
        Pq8GemmBackend::Avx512Bf16 | Pq8GemmBackend::Avx512Fp16 => {
            if dsub <= 8 {
                6
            } else if dsub <= 16 {
                10
            } else {
                12
            }
        }
    }
}

/// K dimension rounded up to AMX/AVX-512 32-element k-block boundary.
#[inline]
pub const fn pq8_padded_dim(dim: usize) -> usize {
    dim.div_ceil(32) * 32
}

/// Row stride (in u16 elements) for decoded matrix `A`.
/// Adds 32 u16s (64 B = 1 cache line) whenever `k_pad` is a multiple of 64 to
/// avoid L1D 4 KB set-associativity aliasing at dims like 512, 768, 1024, 1536.
#[inline]
pub const fn pq8_a_stride(dim: usize) -> usize {
    let k = pq8_padded_dim(dim);
    if k.is_multiple_of(64) { k + 32 } else { k }
}

/// IEEE round-to-nearest-even `f32 -> bf16` bit pattern.
#[inline(always)]
pub fn f32_to_bf16_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
}

/// Convert `f32` slice to `bf16` (`u16` bit patterns), using AVX-512BF16 when available.
pub fn convert_f32_to_bf16(src: &[f32], dst: &mut Vec<u16>) {
    dst.resize(src.len(), 0);
    if src.is_empty() {
        return;
    }
    #[cfg(all(kernel_support = "avx512_pq8", target_arch = "x86_64"))]
    if avx512_bf16_pq8_supported() {
        // SAFETY: `avx512_bf16_pq8_supported()` guarantees AVX-512F/BW/VL/BF16,
        // and `dst` was just resized to `src.len()`.
        unsafe {
            lance_pq8_f32_to_bf16_avx512(src.as_ptr(), dst.as_mut_ptr(), src.len());
        }
        return;
    }
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        *d = f32_to_bf16_rne(*s);
    }
}

/// Convert `f16` slice to `bf16` (`u16` bit patterns).
pub fn convert_f16_to_bf16(src: &[f16], dst: &mut Vec<u16>) {
    dst.resize(src.len(), 0);
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        *d = f32_to_bf16_rne(s.to_f32());
    }
}

/// Pack `[n_queries, dim]` row-major `u16` (bf16 or fp16) queries into the
/// panel-major VNNI-interleaved layout `[n_pad/16, k_pad/32, 16, 32]`.
/// Returns `n_pad = round_up(n_queries, 16)`.
pub fn pack_queries_vnni_u16(
    queries_u16: &[u16],
    n_queries: usize,
    dim: usize,
    out: &mut Vec<u16>,
) -> usize {
    assert_eq!(queries_u16.len(), n_queries * dim);
    let k_pad = pq8_padded_dim(dim);
    let n_pad = n_queries.div_ceil(16) * 16;
    let k_blocks = k_pad / 32;
    let n_panels = n_pad / 16;
    let total = n_panels * k_blocks * 512;
    out.clear();
    out.resize(total, 0);

    for jb in 0..n_panels {
        let q_base = jb * 16;
        let q_valid = (n_queries - q_base).min(16);
        let panel_base = jb * k_blocks * 512;
        for kb in 0..k_blocks {
            let tile = &mut out[panel_base + kb * 512..panel_base + (kb + 1) * 512];
            let d_base = kb * 32;
            for nn in 0..q_valid {
                let qrow = &queries_u16[(q_base + nn) * dim..];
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
    n_pad
}

/// Decode a candidate block `[blk_start, blk_start + n_blk)` from Lance's
/// transposed PQ8 codes `[m_sub, n_list]` into row-major `a_out` `[m_pad, a_stride]`,
/// and optionally accumulate per-candidate squared norms into `cand_norm2_out`.
///
/// Returns `(m_pad, a_stride)` where `m_pad = round_up(n_blk, 16)`.
#[allow(clippy::too_many_arguments)]
pub fn decode_pq8_transposed_block_u16(
    codes: &[u8],
    n_list: usize,
    blk_start: usize,
    n_blk: usize,
    m_sub: usize,
    dsub: usize,
    cb_u16: &[u16],
    cb_norm2: Option<&[f32]>,
    a_out: &mut Vec<u16>,
    mut cand_norm2_out: Option<&mut Vec<f32>>,
) -> (usize, usize) {
    let dim = m_sub * dsub;
    assert_eq!(codes.len(), m_sub * n_list);
    assert!(blk_start + n_blk <= n_list);
    assert_eq!(cb_u16.len(), m_sub * 256 * dsub);
    if let Some(n2) = cb_norm2 {
        assert_eq!(n2.len(), m_sub * 256);
    }

    let k_pad = pq8_padded_dim(dim);
    let a_stride = pq8_a_stride(dim);
    let m_pad = n_blk.div_ceil(16) * 16;
    a_out.resize(m_pad * a_stride, 0);
    if let Some(ref mut out_n2) = cand_norm2_out {
        out_n2.resize(n_blk, 0.0);
    }
    if n_blk == 0 || m_sub == 0 || dsub == 0 {
        return (m_pad, a_stride);
    }

    #[cfg(all(kernel_support = "avx512_pq8", target_arch = "x86_64"))]
    if avx512_bf16_pq8_supported() {
        let cb_n2_ptr = cb_norm2.map_or(std::ptr::null(), |s| s.as_ptr());
        let out_n2_ptr = cand_norm2_out
            .as_deref_mut()
            .map_or(std::ptr::null_mut(), |v| v.as_mut_ptr());
        // SAFETY: `avx512_bf16_pq8_supported()` guarantees AVX-512F/BW/VL/BF16;
        // assertions above guarantee `codes.len() == m_sub * n_list`,
        // `blk_start + n_blk <= n_list`, `cb_u16.len() == m_sub * 256 * dsub`,
        // optional `cb_norm2.len() == m_sub * 256`, `a_out.len() == m_pad * a_stride`,
        // and optional `cand_norm2_out.len() == n_blk`.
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
        return (m_pad, a_stride);
    }

    // Portable fallback
    if let Some(ref mut out_n2) = cand_norm2_out {
        out_n2.fill(0.0);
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
        let n2_m = cb_norm2.map(|s| &s[m * 256..]);
        for (i, &c) in cm.iter().enumerate() {
            let c_idx = c as usize;
            let src = &cb_m[c_idx * dsub..(c_idx + 1) * dsub];
            let dst = &mut a_out[i * a_stride + m * dsub..i * a_stride + (m + 1) * dsub];
            dst.copy_from_slice(src);
            if let (Some(n2_table), Some(out_n2)) = (n2_m, cand_norm2_out.as_deref_mut()) {
                out_n2[i] += n2_table[c_idx];
            }
        }
    }
    (m_pad, a_stride)
}

/// Compute `C [m_pad, n_pad] = A [m_pad, k_pad] * B_packed^T` using `backend`.
///
/// Preconditions:
/// - `m_pad % 16 == 0`, `n_pad % 16 == 0`, `k_pad % 32 == 0`
/// - `a_u16.len() >= m_pad * a_stride`, `a_stride >= k_pad`
/// - `b_packed.len() >= (n_pad / 16) * (k_pad / 32) * 512`
#[allow(clippy::too_many_arguments)]
pub fn pq8_gemm_u16(
    backend: Pq8GemmBackend,
    a_u16: &[u16],
    m_pad: usize,
    a_stride: usize,
    b_packed: &[u16],
    n_pad: usize,
    k_pad: usize,
    out: &mut Vec<f32>,
) {
    assert!(m_pad.is_multiple_of(16));
    assert!(n_pad.is_multiple_of(16));
    assert!(k_pad.is_multiple_of(32));
    assert!(a_stride >= k_pad);
    assert!(a_u16.len() >= m_pad * a_stride);
    assert!(b_packed.len() >= (n_pad / 16) * (k_pad / 32) * 512);

    out.resize(m_pad * n_pad, 0.0);
    if m_pad == 0 || n_pad == 0 || k_pad == 0 {
        return;
    }

    match backend {
        Pq8GemmBackend::AmxBf16 => {
            #[cfg(all(
                kernel_support = "amx_bf16_pq8",
                target_arch = "x86_64",
                target_os = "linux"
            ))]
            {
                debug_assert!(amx_bf16_supported());
                // SAFETY: Caller selected `AmxBf16` (requiring `amx_bf16_supported()`),
                // and assertions above validate alignment, tile multiples, and slice lengths.
                unsafe {
                    lance_pq8_amx_bf16_gemm(
                        a_u16.as_ptr(),
                        m_pad,
                        a_stride,
                        b_packed.as_ptr(),
                        n_pad,
                        k_pad,
                        out.as_mut_ptr(),
                        n_pad,
                    );
                }
            }
            #[cfg(not(all(
                kernel_support = "amx_bf16_pq8",
                target_arch = "x86_64",
                target_os = "linux"
            )))]
            unreachable!("AmxBf16 backend selected on unsupported target");
        }
        Pq8GemmBackend::AmxFp16 => {
            #[cfg(all(
                kernel_support = "amx_fp16_pq8",
                kernel_support = "amx_fp16",
                target_arch = "x86_64",
                target_os = "linux"
            ))]
            {
                debug_assert!(amx_fp16_pq8_supported());
                // SAFETY: Caller selected `AmxFp16` (requiring `amx_fp16_pq8_supported()`),
                // and assertions above validate tile multiples and buffer lengths.
                unsafe {
                    lance_pq8_amx_fp16_gemm(
                        a_u16.as_ptr(),
                        m_pad,
                        a_stride,
                        b_packed.as_ptr(),
                        n_pad,
                        k_pad,
                        out.as_mut_ptr(),
                        n_pad,
                    );
                }
            }
            #[cfg(not(all(
                kernel_support = "amx_fp16_pq8",
                kernel_support = "amx_fp16",
                target_arch = "x86_64",
                target_os = "linux"
            )))]
            unreachable!("AmxFp16 backend selected on unsupported target");
        }
        Pq8GemmBackend::Avx512Bf16 => {
            #[cfg(all(kernel_support = "avx512_pq8", target_arch = "x86_64"))]
            {
                debug_assert!(avx512_bf16_pq8_supported());
                // SAFETY: Caller selected `Avx512Bf16` (requiring `avx512_bf16_pq8_supported()`),
                // and assertions above validate tile multiples and buffer lengths.
                unsafe {
                    lance_pq8_avx512_bf16_gemm(
                        a_u16.as_ptr(),
                        m_pad,
                        a_stride,
                        b_packed.as_ptr(),
                        n_pad,
                        k_pad,
                        out.as_mut_ptr(),
                        n_pad,
                    );
                }
            }
            #[cfg(not(all(kernel_support = "avx512_pq8", target_arch = "x86_64")))]
            unreachable!("Avx512Bf16 backend selected on unsupported target");
        }
        Pq8GemmBackend::Avx512Fp16 => {
            #[cfg(all(kernel_support = "avx512_fp16_pq8", target_arch = "x86_64"))]
            {
                debug_assert!(avx512_fp16_pq8_supported());
                // SAFETY: Caller selected `Avx512Fp16` (requiring `avx512_fp16_pq8_supported()`),
                // and assertions above validate tile multiples and buffer lengths.
                unsafe {
                    lance_pq8_avx512_fp16_gemm(
                        a_u16.as_ptr(),
                        m_pad,
                        a_stride,
                        b_packed.as_ptr(),
                        n_pad,
                        k_pad,
                        out.as_mut_ptr(),
                        n_pad,
                    );
                }
            }
            #[cfg(not(all(kernel_support = "avx512_fp16_pq8", target_arch = "x86_64")))]
            unreachable!("Avx512Fp16 backend selected on unsupported target");
        }
        Pq8GemmBackend::Off => {
            unreachable!("pq8_gemm_u16 must not be called with Pq8GemmBackend::Off");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_dot_bf16(a_u16: &[u16], b_u16: &[u16]) -> f32 {
        a_u16
            .iter()
            .zip(b_u16.iter())
            .map(|(&x, &y)| {
                let xf = f32::from_bits((x as u32) << 16);
                let yf = f32::from_bits((y as u32) << 16);
                xf * yf
            })
            .sum()
    }

    fn ref_dot_fp16(a_u16: &[u16], b_u16: &[u16]) -> f32 {
        a_u16
            .iter()
            .zip(b_u16.iter())
            .map(|(&x, &y)| f16::from_bits(x).to_f32() * f16::from_bits(y).to_f32())
            .sum()
    }

    #[test]
    fn test_select_pq8_gemm_backend_matrix() {
        // Native f16 prefers AMX-FP16 -> AMX-BF16 -> AVX-512 FP16 -> AVX-512 BF16 -> Off.
        assert_eq!(
            select_pq8_gemm_backend_with(true, false, true, true, true, true),
            Pq8GemmBackend::AmxFp16
        );
        assert_eq!(
            select_pq8_gemm_backend_with(true, false, false, true, true, true),
            Pq8GemmBackend::AmxBf16
        );
        // When AMX is disabled, native f16 must select AVX-512 FP16 over AVX-512 BF16.
        assert_eq!(
            select_pq8_gemm_backend_with(true, true, true, true, true, true),
            Pq8GemmBackend::Avx512Fp16
        );
        assert_eq!(
            select_pq8_gemm_backend_with(true, true, true, true, false, true),
            Pq8GemmBackend::Avx512Bf16
        );
        // Non-f16 (f32 codebooks) never pick FP16 backends.
        assert_eq!(
            select_pq8_gemm_backend_with(false, false, true, true, true, true),
            Pq8GemmBackend::AmxBf16
        );
        assert_eq!(
            select_pq8_gemm_backend_with(false, true, true, true, true, true),
            Pq8GemmBackend::Avx512Bf16
        );
        assert_eq!(
            select_pq8_gemm_backend_with(true, false, false, false, false, false),
            Pq8GemmBackend::Off
        );
    }

    #[test]
    fn test_f32_to_bf16_rne_and_layout_helpers() {
        assert_eq!(f32_to_bf16_rne(0.0), 0x0000);
        assert_eq!(f32_to_bf16_rne(-0.0), 0x8000);
        assert_eq!(f32_to_bf16_rne(1.0), 0x3f80);
        assert_eq!(f32_to_bf16_rne(f32::INFINITY), 0x7f80);
        assert_eq!(f32_to_bf16_rne(f32::NEG_INFINITY), 0xff80);
        // NaN must remain NaN with quiet bit set.
        let nan_bits = f32_to_bf16_rne(f32::NAN);
        assert_eq!(nan_bits & 0x7fc0, 0x7fc0);
        // Tie-to-even check: 1.0 + 2^-8 rounds to even (1.0), 1.0 + 3*2^-8 rounds up.
        assert_eq!(
            f32_to_bf16_rne(f32::from_bits(0x3f80_8000)),
            0x3f80,
            "halfway to even should round down"
        );
        assert_eq!(
            f32_to_bf16_rne(f32::from_bits(0x3f81_8000)),
            0x3f82,
            "halfway to odd should round up to even"
        );

        assert_eq!(pq8_padded_dim(200), 224);
        assert_eq!(pq8_a_stride(200), 224);
        assert_eq!(pq8_padded_dim(1536), 1536);
        assert_eq!(pq8_a_stride(1536), 1568);
        assert_eq!(pq8_min_batch_for_gemm(Pq8GemmBackend::Off, 16), usize::MAX);
        assert!(
            pq8_min_batch_for_gemm(Pq8GemmBackend::AmxBf16, 16)
                < pq8_min_batch_for_gemm(Pq8GemmBackend::Avx512Bf16, 16)
        );
    }

    #[test]
    fn test_decode_subrange_and_empty_block() {
        let m_sub = 4usize;
        let dsub = 5usize; // dim = 20, non-32-divisible
        let n_list = 25usize;
        let cb_u16: Vec<u16> = (0..m_sub * 256 * dsub)
            .map(|i| (i as u16) ^ 0x5a5a)
            .collect();
        let cb_norm2: Vec<f32> = (0..m_sub * 256).map(|i| (i % 97) as f32 * 0.25).collect();
        let codes: Vec<u8> = (0..m_sub * n_list)
            .map(|i| ((i * 37) % 256) as u8)
            .collect();

        // Empty block
        let mut a_out = Vec::new();
        let mut n2_out = Vec::new();
        let (m_pad, a_stride) = decode_pq8_transposed_block_u16(
            &codes,
            n_list,
            5,
            0,
            m_sub,
            dsub,
            &cb_u16,
            Some(&cb_norm2),
            &mut a_out,
            Some(&mut n2_out),
        );
        assert_eq!(m_pad, 0);
        assert_eq!(a_stride, 32);
        assert!(a_out.is_empty());
        assert!(n2_out.is_empty());

        // Non-zero blk_start subrange
        let blk_start = 7;
        let n_blk = 11;
        let (m_pad, a_stride) = decode_pq8_transposed_block_u16(
            &codes,
            n_list,
            blk_start,
            n_blk,
            m_sub,
            dsub,
            &cb_u16,
            Some(&cb_norm2),
            &mut a_out,
            Some(&mut n2_out),
        );
        assert_eq!(m_pad, 16);
        assert_eq!(a_stride, 32);
        for i in 0..n_blk {
            let mut want_n2 = 0.0f32;
            for m in 0..m_sub {
                let c = codes[m * n_list + blk_start + i] as usize;
                want_n2 += cb_norm2[m * 256 + c];
                for d in 0..dsub {
                    assert_eq!(
                        a_out[i * a_stride + m * dsub + d],
                        cb_u16[(m * 256 + c) * dsub + d]
                    );
                }
            }
            assert!((n2_out[i] - want_n2).abs() < 1e-5);
            // Zero-padded tail columns
            for d in m_sub * dsub..32 {
                assert_eq!(a_out[i * a_stride + d], 0);
            }
        }
        // Zero-padded tail rows
        for i in n_blk..m_pad {
            for d in 0..32 {
                assert_eq!(a_out[i * a_stride + d], 0);
            }
        }
    }

    #[test]
    fn test_decode_and_gemm_all_backends() {
        let shapes = [
            (17usize, 3usize, 128usize, 16usize), // dsub=8, short m/n
            (48, 16, 200, 25),                    // non-32-divisible dim=200, dsub=8
            (64, 20, 256, 64),                    // dsub=4
            (128, 37, 768, 48),                   // dsub=16, odd n_panels
            (65, 32, 1536, 96),                   // dsub=16, OpenAI 1536d
            (32, 16, 512, 16),                    // dsub=32
        ];

        struct Lcg(u64);
        impl Lcg {
            fn next_f32(&mut self) -> f32 {
                self.0 = self
                    .0
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((self.0 >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
            }
            fn next_u8(&mut self) -> u8 {
                self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
                (self.0 >> 56) as u8
            }
        }

        for (n_list, n_q, dim, m_sub) in shapes {
            let dsub = dim / m_sub;
            let mut rng = Lcg(0x1234_5678_9abc_def0);

            let cb_f32: Vec<f32> = (0..m_sub * 256 * dsub).map(|_| rng.next_f32()).collect();
            let mut cb_norm2 = vec![0.0f32; m_sub * 256];
            for m in 0..m_sub {
                for c in 0..256 {
                    let s = &cb_f32[(m * 256 + c) * dsub..(m * 256 + c + 1) * dsub];
                    cb_norm2[m * 256 + c] = s.iter().map(|v| v * v).sum();
                }
            }
            let codes: Vec<u8> = (0..m_sub * n_list).map(|_| rng.next_u8()).collect();
            let q_f32: Vec<f32> = (0..n_q * dim).map(|_| rng.next_f32()).collect();

            // BF16 path
            let mut cb_bf16 = Vec::new();
            convert_f32_to_bf16(&cb_f32, &mut cb_bf16);
            let mut q_bf16 = Vec::new();
            convert_f32_to_bf16(&q_f32, &mut q_bf16);
            let mut b_packed = Vec::new();
            let n_pad = pack_queries_vnni_u16(&q_bf16, n_q, dim, &mut b_packed);
            let mut a_u16 = Vec::new();
            let mut cand_norm2 = Vec::new();
            let (m_pad, a_stride) = decode_pq8_transposed_block_u16(
                &codes,
                n_list,
                0,
                n_list,
                m_sub,
                dsub,
                &cb_bf16,
                Some(&cb_norm2),
                &mut a_u16,
                Some(&mut cand_norm2),
            );
            let k_pad = pq8_padded_dim(dim);

            // Verify decoded norm2 exact match
            for i in 0..n_list {
                let mut ref_n2 = 0.0f32;
                for m in 0..m_sub {
                    let c = codes[m * n_list + i] as usize;
                    ref_n2 += cb_norm2[m * 256 + c];
                }
                assert!(
                    (cand_norm2[i] - ref_n2).abs() < 1e-4,
                    "norm2 mismatch at i={i}: got {}, ref {ref_n2}",
                    cand_norm2[i]
                );
            }

            let mut ref_bf16_out = vec![0.0f32; n_list * n_q];
            for i in 0..n_list {
                for j in 0..n_q {
                    ref_bf16_out[i * n_q + j] = ref_dot_bf16(
                        &a_u16[i * a_stride..i * a_stride + dim],
                        &q_bf16[j * dim..(j + 1) * dim],
                    );
                }
            }

            for backend in [Pq8GemmBackend::Avx512Bf16, Pq8GemmBackend::AmxBf16] {
                let supported = match backend {
                    Pq8GemmBackend::Avx512Bf16 => avx512_bf16_pq8_supported(),
                    Pq8GemmBackend::AmxBf16 => amx_bf16_supported(),
                    _ => false,
                };
                if !supported {
                    continue;
                }
                let mut out = Vec::new();
                pq8_gemm_u16(
                    backend, &a_u16, m_pad, a_stride, &b_packed, n_pad, k_pad, &mut out,
                );
                for i in 0..n_list {
                    for j in 0..n_q {
                        let got = out[i * n_pad + j];
                        let want = ref_bf16_out[i * n_q + j];
                        assert!(
                            (got - want).abs() < 1e-3 * (1.0 + want.abs()),
                            "{backend:?} shape ({n_list},{n_q},{dim},{m_sub}) [{i},{j}]: got {got}, want {want}"
                        );
                    }
                }
                // Ensure AMX tiles were released after every call
                #[cfg(all(
                    kernel_support = "amx_fp16",
                    target_arch = "x86_64",
                    target_os = "linux"
                ))]
                if backend == Pq8GemmBackend::AmxBf16 {
                    assert!(
                        !crate::simd::amx_fp16::tile_config_is_live_for_test(),
                        "tile config leaked after AmxBf16 GEMM"
                    );
                }
            }

            // FP16 path (AMX-FP16 and AVX-512 FP16)
            if amx_fp16_pq8_supported() || avx512_fp16_pq8_supported() {
                // Scale down by 1/sqrt(dim) to mirror unit-norm embeddings while still
                // exercising full dynamic range and FP16 accumulation flush boundaries.
                let inv_scale = 1.0f32 / (dim as f32).sqrt();
                let cb_f16: Vec<u16> = cb_f32
                    .iter()
                    .map(|&v| f16::from_f32(v * inv_scale).to_bits())
                    .collect();
                let q_f16: Vec<u16> = q_f32
                    .iter()
                    .map(|&v| f16::from_f32(v * inv_scale).to_bits())
                    .collect();
                let mut b_f16_packed = Vec::new();
                let n_pad_f16 = pack_queries_vnni_u16(&q_f16, n_q, dim, &mut b_f16_packed);
                let mut a_f16 = Vec::new();
                let (m_pad_f16, a_stride_f16) = decode_pq8_transposed_block_u16(
                    &codes, n_list, 0, n_list, m_sub, dsub, &cb_f16, None, &mut a_f16, None,
                );
                for backend in [Pq8GemmBackend::Avx512Fp16, Pq8GemmBackend::AmxFp16] {
                    let supported = match backend {
                        Pq8GemmBackend::Avx512Fp16 => avx512_fp16_pq8_supported(),
                        Pq8GemmBackend::AmxFp16 => amx_fp16_pq8_supported(),
                        _ => false,
                    };
                    if !supported {
                        continue;
                    }
                    let mut out_f16 = Vec::new();
                    pq8_gemm_u16(
                        backend,
                        &a_f16,
                        m_pad_f16,
                        a_stride_f16,
                        &b_f16_packed,
                        n_pad_f16,
                        k_pad,
                        &mut out_f16,
                    );
                    let tol = if backend == Pq8GemmBackend::Avx512Fp16 {
                        2e-3
                    } else {
                        1e-3
                    };
                    for i in 0..n_list {
                        for j in 0..n_q {
                            let got = out_f16[i * n_pad_f16 + j];
                            let want = ref_dot_fp16(
                                &a_f16[i * a_stride_f16..i * a_stride_f16 + dim],
                                &q_f16[j * dim..(j + 1) * dim],
                            );
                            assert!(
                                (got - want).abs() < tol * (1.0 + want.abs()),
                                "{backend:?} shape ({n_list},{n_q},{dim},{m_sub}) [{i},{j}]: got {got}, want {want}"
                            );
                        }
                    }
                    #[cfg(all(
                        kernel_support = "amx_fp16",
                        target_arch = "x86_64",
                        target_os = "linux"
                    ))]
                    if backend == Pq8GemmBackend::AmxFp16 {
                        assert!(
                            !crate::simd::amx_fp16::tile_config_is_live_for_test(),
                            "tile config leaked after AmxFp16 GEMM"
                        );
                    }
                }
            }
        }
    }
}
