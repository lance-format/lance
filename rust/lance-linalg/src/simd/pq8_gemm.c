// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

// Batched PQ8 online-decode and AMX-BF16 / AMX-FP16 / AVX-512 BF16 / AVX-512 FP16 GEMM kernels.
//
// Compiled up to four times by `build.rs` with isolated target flags so no
// instruction set leaks across CPU generations:
//   * LANCE_PQ8_TARGET_AMX_BF16    : `-march=sapphirerapids -mamx-bf16 -mamx-tile`
//   * LANCE_PQ8_TARGET_AMX_FP16    : `-march=sapphirerapids -mamx-fp16 -mamx-tile`
//   * LANCE_PQ8_TARGET_AVX512      : `-march=sapphirerapids -mavx512f -mavx512bw -mavx512vl -mavx512bf16`
//   * LANCE_PQ8_TARGET_AVX512_FP16 : `-march=sapphirerapids -mavx512f -mavx512bw -mavx512vl -mavx512fp16`
//
// All four GEMM backends share the exact same operand layouts:
//   * A        : [m_pad, k_pad] row-major u16 (bf16 or fp16), stride `a_stride` u16s,
//                m_pad % 16 == 0, k_pad % 32 == 0.
//   * B_packed : panel-major [n_pad/16, k_pad/32, 16, 32] VNNI-interleaved u16,
//                n_pad % 16 == 0. Within panel `jb` and k-block `kb`:
//                  tile[r * 32 + nn * 2 + p] == Q[(jb*16 + nn), kb*32 + 2*r + p]
//                for r in 0..16, nn in 0..16, p in 0..2.
//   * C        : [m_pad, n_pad] row-major f32, stride `c_stride` floats.

#define _GNU_SOURCE

#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __linux__
#include <sys/syscall.h>
#include <unistd.h>
#endif

// ===========================================================================
// Shared AMX tile configuration helpers (compiled for AMX targets only)
// ===========================================================================
#if defined(LANCE_PQ8_TARGET_AMX_BF16) || defined(LANCE_PQ8_TARGET_AMX_FP16)

typedef struct __attribute__((packed, aligned(64))) {
  uint8_t palette_id;
  uint8_t start_row;
  uint8_t reserved[14];
  uint16_t colsb[16];
  uint8_t rows[16];
} lance_pq8_tilecfg;

_Static_assert(sizeof(lance_pq8_tilecfg) == 64,
               "LDTILECFG image must be exactly 64 bytes");

#define PQ8_TMM_C00 0
#define PQ8_TMM_C01 1
#define PQ8_TMM_C10 2
#define PQ8_TMM_C11 3
#define PQ8_TMM_A0 4
#define PQ8_TMM_A1 5
#define PQ8_TMM_B0 6
#define PQ8_TMM_B1 7

// Halfwords per packed 16x32 VNNI B tile: 16 rows * 32 u16 = 512 u16 = 1024 B.
#define PQ8_B_TILE_U16 512

static inline void lance_pq8_tile_load_gemm_cfg(void) {
  lance_pq8_tilecfg cfg;
  memset(&cfg, 0, sizeof(cfg));
  cfg.palette_id = 1;
  for (int t = 0; t < 8; t++) {
    cfg.rows[t] = 16;
    cfg.colsb[t] = 64;
  }
  // Dead-store barrier (same workaround as amx_fp16.c for GCC LDTILECFG).
  __asm__ volatile("" : : "m"(cfg) : "memory");
  _tile_loadconfig(&cfg);
}

static inline void lance_pq8_tile_release(void) { _tile_release(); }

#endif  // AMX targets

// ===========================================================================
// Target 1: AMX-BF16 (TDPBF16PS) — SPR / EMR / GNR+
// ===========================================================================
#ifdef LANCE_PQ8_TARGET_AMX_BF16

int lance_pq8_amx_request_perm(void) {
#ifdef __linux__
  const unsigned long ARCH_REQ_XCOMP_PERM = 0x1023;
  const unsigned long XFEATURE_XTILEDATA = 18;
  return (int)syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA);
#else
  return -1;
#endif
}

void lance_pq8_amx_bf16_gemm(const uint16_t *A, size_t m, size_t a_stride,
                             const uint16_t *B_packed, size_t n, size_t k,
                             float *C, size_t c_stride) {
  if (m == 0 || n == 0 || k == 0) {
    return;
  }
  const size_t k_blocks = k / 32;
  const size_t a_stride_bytes = a_stride * sizeof(uint16_t);
  const size_t c_stride_bytes = c_stride * sizeof(float);

  lance_pq8_tile_load_gemm_cfg();

  // Panel-major B_packed: panel jb starts at jb * k_blocks * 512 u16, so
  // walking kb = 0..k_blocks is a contiguous sequential 1 KB/step stream.
  size_t j = 0;
  for (; j + 32 <= n; j += 32) {
    const uint16_t *b0_base = B_packed + (j / 16) * k_blocks * PQ8_B_TILE_U16;
    const uint16_t *b1_base = b0_base + k_blocks * PQ8_B_TILE_U16;

    size_t i = 0;
    for (; i + 32 <= m; i += 32) {
      const uint16_t *a0 = A + i * a_stride;
      const uint16_t *a1 = a0 + 16 * a_stride;
      float *c0 = C + i * c_stride + j;
      float *c1 = c0 + 16 * c_stride;

      _tile_zero(PQ8_TMM_C00);
      _tile_zero(PQ8_TMM_C01);
      _tile_zero(PQ8_TMM_C10);
      _tile_zero(PQ8_TMM_C11);

      const uint16_t *b0 = b0_base;
      const uint16_t *b1 = b1_base;
      for (size_t kb = 0; kb < k_blocks; kb++) {
        const size_t koff = kb * 32;
        _tile_loadd(PQ8_TMM_A0, a0 + koff, a_stride_bytes);
        _tile_loadd(PQ8_TMM_B0, b0, 64);
        _tile_loadd(PQ8_TMM_A1, a1 + koff, a_stride_bytes);
        _tile_loadd(PQ8_TMM_B1, b1, 64);
        _tile_dpbf16ps(PQ8_TMM_C00, PQ8_TMM_A0, PQ8_TMM_B0);
        _tile_dpbf16ps(PQ8_TMM_C01, PQ8_TMM_A0, PQ8_TMM_B1);
        _tile_dpbf16ps(PQ8_TMM_C10, PQ8_TMM_A1, PQ8_TMM_B0);
        _tile_dpbf16ps(PQ8_TMM_C11, PQ8_TMM_A1, PQ8_TMM_B1);
        b0 += PQ8_B_TILE_U16;
        b1 += PQ8_B_TILE_U16;
      }

      _tile_stored(PQ8_TMM_C00, c0, c_stride_bytes);
      _tile_stored(PQ8_TMM_C01, c0 + 16, c_stride_bytes);
      _tile_stored(PQ8_TMM_C10, c1, c_stride_bytes);
      _tile_stored(PQ8_TMM_C11, c1 + 16, c_stride_bytes);
    }

    if (i + 16 <= m) {
      const uint16_t *a0 = A + i * a_stride;
      float *c0 = C + i * c_stride + j;
      _tile_zero(PQ8_TMM_C00);
      _tile_zero(PQ8_TMM_C01);
      const uint16_t *b0 = b0_base;
      const uint16_t *b1 = b1_base;
      for (size_t kb = 0; kb < k_blocks; kb++) {
        const size_t koff = kb * 32;
        _tile_loadd(PQ8_TMM_A0, a0 + koff, a_stride_bytes);
        _tile_loadd(PQ8_TMM_B0, b0, 64);
        _tile_loadd(PQ8_TMM_B1, b1, 64);
        _tile_dpbf16ps(PQ8_TMM_C00, PQ8_TMM_A0, PQ8_TMM_B0);
        _tile_dpbf16ps(PQ8_TMM_C01, PQ8_TMM_A0, PQ8_TMM_B1);
        b0 += PQ8_B_TILE_U16;
        b1 += PQ8_B_TILE_U16;
      }
      _tile_stored(PQ8_TMM_C00, c0, c_stride_bytes);
      _tile_stored(PQ8_TMM_C01, c0 + 16, c_stride_bytes);
    }
  }

  // Remaining 16-query panel (critical for B_list in 1..16 or odd multiples of 16)
  if (j + 16 <= n) {
    const uint16_t *b0_base = B_packed + (j / 16) * k_blocks * PQ8_B_TILE_U16;
    size_t i = 0;
    for (; i + 32 <= m; i += 32) {
      const uint16_t *a0 = A + i * a_stride;
      const uint16_t *a1 = a0 + 16 * a_stride;
      float *c0 = C + i * c_stride + j;
      float *c1 = c0 + 16 * c_stride;

      _tile_zero(PQ8_TMM_C00);
      _tile_zero(PQ8_TMM_C10);

      const uint16_t *b0 = b0_base;
      for (size_t kb = 0; kb < k_blocks; kb++) {
        const size_t koff = kb * 32;
        _tile_loadd(PQ8_TMM_A0, a0 + koff, a_stride_bytes);
        _tile_loadd(PQ8_TMM_B0, b0, 64);
        _tile_loadd(PQ8_TMM_A1, a1 + koff, a_stride_bytes);
        _tile_dpbf16ps(PQ8_TMM_C00, PQ8_TMM_A0, PQ8_TMM_B0);
        _tile_dpbf16ps(PQ8_TMM_C10, PQ8_TMM_A1, PQ8_TMM_B0);
        b0 += PQ8_B_TILE_U16;
      }

      _tile_stored(PQ8_TMM_C00, c0, c_stride_bytes);
      _tile_stored(PQ8_TMM_C10, c1, c_stride_bytes);
    }

    if (i + 16 <= m) {
      const uint16_t *a0 = A + i * a_stride;
      float *c0 = C + i * c_stride + j;
      _tile_zero(PQ8_TMM_C00);
      const uint16_t *b0 = b0_base;
      for (size_t kb = 0; kb < k_blocks; kb++) {
        const size_t koff = kb * 32;
        _tile_loadd(PQ8_TMM_A0, a0 + koff, a_stride_bytes);
        _tile_loadd(PQ8_TMM_B0, b0, 64);
        _tile_dpbf16ps(PQ8_TMM_C00, PQ8_TMM_A0, PQ8_TMM_B0);
        b0 += PQ8_B_TILE_U16;
      }
      _tile_stored(PQ8_TMM_C00, c0, c_stride_bytes);
    }
  }

  lance_pq8_tile_release();
}

#endif  // LANCE_PQ8_TARGET_AMX_BF16

// ===========================================================================
// Target 2: AMX-FP16 (TDPFP16PS) — GNR+ (zero conversion on native f16 indices)
// ===========================================================================
#ifdef LANCE_PQ8_TARGET_AMX_FP16

void lance_pq8_amx_fp16_gemm(const uint16_t *A, size_t m, size_t a_stride,
                             const uint16_t *B_packed, size_t n, size_t k,
                             float *C, size_t c_stride) {
  if (m == 0 || n == 0 || k == 0) {
    return;
  }
  const size_t k_blocks = k / 32;
  const size_t a_stride_bytes = a_stride * sizeof(uint16_t);
  const size_t c_stride_bytes = c_stride * sizeof(float);

  lance_pq8_tile_load_gemm_cfg();

  size_t j = 0;
  for (; j + 32 <= n; j += 32) {
    const uint16_t *b0_base = B_packed + (j / 16) * k_blocks * PQ8_B_TILE_U16;
    const uint16_t *b1_base = b0_base + k_blocks * PQ8_B_TILE_U16;

    size_t i = 0;
    for (; i + 32 <= m; i += 32) {
      const uint16_t *a0 = A + i * a_stride;
      const uint16_t *a1 = a0 + 16 * a_stride;
      float *c0 = C + i * c_stride + j;
      float *c1 = c0 + 16 * c_stride;

      _tile_zero(PQ8_TMM_C00);
      _tile_zero(PQ8_TMM_C01);
      _tile_zero(PQ8_TMM_C10);
      _tile_zero(PQ8_TMM_C11);

      const uint16_t *b0 = b0_base;
      const uint16_t *b1 = b1_base;
      for (size_t kb = 0; kb < k_blocks; kb++) {
        const size_t koff = kb * 32;
        _tile_loadd(PQ8_TMM_A0, a0 + koff, a_stride_bytes);
        _tile_loadd(PQ8_TMM_B0, b0, 64);
        _tile_loadd(PQ8_TMM_A1, a1 + koff, a_stride_bytes);
        _tile_loadd(PQ8_TMM_B1, b1, 64);
        _tile_dpfp16ps(PQ8_TMM_C00, PQ8_TMM_A0, PQ8_TMM_B0);
        _tile_dpfp16ps(PQ8_TMM_C01, PQ8_TMM_A0, PQ8_TMM_B1);
        _tile_dpfp16ps(PQ8_TMM_C10, PQ8_TMM_A1, PQ8_TMM_B0);
        _tile_dpfp16ps(PQ8_TMM_C11, PQ8_TMM_A1, PQ8_TMM_B1);
        b0 += PQ8_B_TILE_U16;
        b1 += PQ8_B_TILE_U16;
      }

      _tile_stored(PQ8_TMM_C00, c0, c_stride_bytes);
      _tile_stored(PQ8_TMM_C01, c0 + 16, c_stride_bytes);
      _tile_stored(PQ8_TMM_C10, c1, c_stride_bytes);
      _tile_stored(PQ8_TMM_C11, c1 + 16, c_stride_bytes);
    }

    if (i + 16 <= m) {
      const uint16_t *a0 = A + i * a_stride;
      float *c0 = C + i * c_stride + j;
      _tile_zero(PQ8_TMM_C00);
      _tile_zero(PQ8_TMM_C01);
      const uint16_t *b0 = b0_base;
      const uint16_t *b1 = b1_base;
      for (size_t kb = 0; kb < k_blocks; kb++) {
        const size_t koff = kb * 32;
        _tile_loadd(PQ8_TMM_A0, a0 + koff, a_stride_bytes);
        _tile_loadd(PQ8_TMM_B0, b0, 64);
        _tile_loadd(PQ8_TMM_B1, b1, 64);
        _tile_dpfp16ps(PQ8_TMM_C00, PQ8_TMM_A0, PQ8_TMM_B0);
        _tile_dpfp16ps(PQ8_TMM_C01, PQ8_TMM_A0, PQ8_TMM_B1);
        b0 += PQ8_B_TILE_U16;
        b1 += PQ8_B_TILE_U16;
      }
      _tile_stored(PQ8_TMM_C00, c0, c_stride_bytes);
      _tile_stored(PQ8_TMM_C01, c0 + 16, c_stride_bytes);
    }
  }

  if (j + 16 <= n) {
    const uint16_t *b0_base = B_packed + (j / 16) * k_blocks * PQ8_B_TILE_U16;
    size_t i = 0;
    for (; i + 32 <= m; i += 32) {
      const uint16_t *a0 = A + i * a_stride;
      const uint16_t *a1 = a0 + 16 * a_stride;
      float *c0 = C + i * c_stride + j;
      float *c1 = c0 + 16 * c_stride;

      _tile_zero(PQ8_TMM_C00);
      _tile_zero(PQ8_TMM_C10);

      const uint16_t *b0 = b0_base;
      for (size_t kb = 0; kb < k_blocks; kb++) {
        const size_t koff = kb * 32;
        _tile_loadd(PQ8_TMM_A0, a0 + koff, a_stride_bytes);
        _tile_loadd(PQ8_TMM_B0, b0, 64);
        _tile_loadd(PQ8_TMM_A1, a1 + koff, a_stride_bytes);
        _tile_dpfp16ps(PQ8_TMM_C00, PQ8_TMM_A0, PQ8_TMM_B0);
        _tile_dpfp16ps(PQ8_TMM_C10, PQ8_TMM_A1, PQ8_TMM_B0);
        b0 += PQ8_B_TILE_U16;
      }

      _tile_stored(PQ8_TMM_C00, c0, c_stride_bytes);
      _tile_stored(PQ8_TMM_C10, c1, c_stride_bytes);
    }

    if (i + 16 <= m) {
      const uint16_t *a0 = A + i * a_stride;
      float *c0 = C + i * c_stride + j;
      _tile_zero(PQ8_TMM_C00);
      const uint16_t *b0 = b0_base;
      for (size_t kb = 0; kb < k_blocks; kb++) {
        const size_t koff = kb * 32;
        _tile_loadd(PQ8_TMM_A0, a0 + koff, a_stride_bytes);
        _tile_loadd(PQ8_TMM_B0, b0, 64);
        _tile_dpfp16ps(PQ8_TMM_C00, PQ8_TMM_A0, PQ8_TMM_B0);
        b0 += PQ8_B_TILE_U16;
      }
      _tile_stored(PQ8_TMM_C00, c0, c_stride_bytes);
    }
  }

  lance_pq8_tile_release();
}

#endif  // LANCE_PQ8_TARGET_AMX_FP16

// ===========================================================================
// Target 3: AVX-512 BF16 GEMM + fast transposed PQ8 decode + f32->bf16 convert
// ===========================================================================
#ifdef LANCE_PQ8_TARGET_AVX512

#define PQ8_B_TILE_U16 512

void lance_pq8_f32_to_bf16_avx512(const float *src, uint16_t *dst,
                                  size_t count) {
  size_t i = 0;
  for (; i + 32 <= count; i += 32) {
    __m512 lo = _mm512_loadu_ps(src + i);
    __m512 hi = _mm512_loadu_ps(src + i + 16);
    __m512bh bf = _mm512_cvtne2ps_pbh(hi, lo);
    _mm512_storeu_si512((__m512i *)(dst + i), (__m512i)bf);
  }
  for (; i + 16 <= count; i += 16) {
    __m512 v = _mm512_loadu_ps(src + i);
    __m256bh bf = _mm512_cvtneps_pbh(v);
    _mm256_storeu_si256((__m256i *)(dst + i), (__m256i)bf);
  }
  for (; i < count; i++) {
    uint32_t bits;
    memcpy(&bits, &src[i], sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
      dst[i] = (uint16_t)((bits >> 16) | 0x0040u);
    } else {
      uint32_t lsb = (bits >> 16) & 1u;
      dst[i] = (uint16_t)((bits + 0x7fffu + lsb) >> 16);
    }
  }
}

// Decode a slice [blk_start, blk_start + n_blk) from Lance's transposed PQ8
// codes [m_sub, n_list] into row-major A_out [m_pad, a_stride] (u16), and
// optionally accumulate per-candidate squared L2 norm from cb_norm2 [m_sub, 256].
void lance_pq8_decode_transposed_u16_avx512(
    const uint8_t *codes, size_t n_list, size_t blk_start, size_t n_blk,
    size_t m_sub, size_t dsub, const uint16_t *cb_u16, const float *cb_norm2,
    uint16_t *A_out, size_t a_stride, size_t k_pad, size_t m_pad,
    float *cand_norm2_out) {
  if (n_blk == 0 || m_sub == 0 || dsub == 0) {
    return;
  }
  const size_t dim = m_sub * dsub;

  if (cb_norm2 != NULL && cand_norm2_out != NULL) {
    memset(cand_norm2_out, 0, n_blk * sizeof(float));
  }

  // Zero trailing dim padding [dim, k_pad) for active rows if dim % 32 != 0.
  if (k_pad > dim) {
    const size_t tail_bytes = (k_pad - dim) * sizeof(uint16_t);
    for (size_t i = 0; i < n_blk; i++) {
      memset(A_out + i * a_stride + dim, 0, tail_bytes);
    }
  }
  // Zero padding rows [n_blk, m_pad) if n_blk is not a multiple of 16.
  if (m_pad > n_blk) {
    for (size_t i = n_blk; i < m_pad; i++) {
      memset(A_out + i * a_stride, 0, k_pad * sizeof(uint16_t));
    }
  }

  // Specialize common sub-vector widths for single-register load/store.
  if (dsub == 16) {
    for (size_t m = 0; m < m_sub; m++) {
      const uint8_t *cm = codes + m * n_list + blk_start;
      const uint16_t *cb_m = cb_u16 + m * (256 * 16);
      uint16_t *dst_base = A_out + m * 16;
      if (cb_norm2 != NULL && cand_norm2_out != NULL) {
        const float *n2_m = cb_norm2 + m * 256;
        size_t i = 0;
        for (; i + 4 <= n_blk; i += 4) {
          uint8_t c0 = cm[i], c1 = cm[i + 1], c2 = cm[i + 2], c3 = cm[i + 3];
          __m256i v0 = _mm256_loadu_si256((const __m256i *)(cb_m + (size_t)c0 * 16));
          __m256i v1 = _mm256_loadu_si256((const __m256i *)(cb_m + (size_t)c1 * 16));
          __m256i v2 = _mm256_loadu_si256((const __m256i *)(cb_m + (size_t)c2 * 16));
          __m256i v3 = _mm256_loadu_si256((const __m256i *)(cb_m + (size_t)c3 * 16));
          _mm256_storeu_si256((__m256i *)(dst_base + (i + 0) * a_stride), v0);
          _mm256_storeu_si256((__m256i *)(dst_base + (i + 1) * a_stride), v1);
          _mm256_storeu_si256((__m256i *)(dst_base + (i + 2) * a_stride), v2);
          _mm256_storeu_si256((__m256i *)(dst_base + (i + 3) * a_stride), v3);
          cand_norm2_out[i + 0] += n2_m[c0];
          cand_norm2_out[i + 1] += n2_m[c1];
          cand_norm2_out[i + 2] += n2_m[c2];
          cand_norm2_out[i + 3] += n2_m[c3];
        }
        for (; i < n_blk; i++) {
          uint8_t c = cm[i];
          __m256i v = _mm256_loadu_si256((const __m256i *)(cb_m + (size_t)c * 16));
          _mm256_storeu_si256((__m256i *)(dst_base + i * a_stride), v);
          cand_norm2_out[i] += n2_m[c];
        }
      } else {
        size_t i = 0;
        for (; i + 4 <= n_blk; i += 4) {
          __m256i v0 = _mm256_loadu_si256((const __m256i *)(cb_m + (size_t)cm[i + 0] * 16));
          __m256i v1 = _mm256_loadu_si256((const __m256i *)(cb_m + (size_t)cm[i + 1] * 16));
          __m256i v2 = _mm256_loadu_si256((const __m256i *)(cb_m + (size_t)cm[i + 2] * 16));
          __m256i v3 = _mm256_loadu_si256((const __m256i *)(cb_m + (size_t)cm[i + 3] * 16));
          _mm256_storeu_si256((__m256i *)(dst_base + (i + 0) * a_stride), v0);
          _mm256_storeu_si256((__m256i *)(dst_base + (i + 1) * a_stride), v1);
          _mm256_storeu_si256((__m256i *)(dst_base + (i + 2) * a_stride), v2);
          _mm256_storeu_si256((__m256i *)(dst_base + (i + 3) * a_stride), v3);
        }
        for (; i < n_blk; i++) {
          __m256i v = _mm256_loadu_si256((const __m256i *)(cb_m + (size_t)cm[i] * 16));
          _mm256_storeu_si256((__m256i *)(dst_base + i * a_stride), v);
        }
      }
    }
    return;
  }

  if (dsub == 8) {
    for (size_t m = 0; m < m_sub; m++) {
      const uint8_t *cm = codes + m * n_list + blk_start;
      const uint16_t *cb_m = cb_u16 + m * (256 * 8);
      uint16_t *dst_base = A_out + m * 8;
      if (cb_norm2 != NULL && cand_norm2_out != NULL) {
        const float *n2_m = cb_norm2 + m * 256;
        for (size_t i = 0; i < n_blk; i++) {
          uint8_t c = cm[i];
          __m128i v = _mm_loadu_si128((const __m128i *)(cb_m + (size_t)c * 8));
          _mm_storeu_si128((__m128i *)(dst_base + i * a_stride), v);
          cand_norm2_out[i] += n2_m[c];
        }
      } else {
        for (size_t i = 0; i < n_blk; i++) {
          __m128i v = _mm_loadu_si128((const __m128i *)(cb_m + (size_t)cm[i] * 8));
          _mm_storeu_si128((__m128i *)(dst_base + i * a_stride), v);
        }
      }
    }
    return;
  }

  if (dsub == 4) {
    for (size_t m = 0; m < m_sub; m++) {
      const uint8_t *cm = codes + m * n_list + blk_start;
      const uint16_t *cb_m = cb_u16 + m * (256 * 4);
      uint16_t *dst_base = A_out + m * 4;
      if (cb_norm2 != NULL && cand_norm2_out != NULL) {
        const float *n2_m = cb_norm2 + m * 256;
        for (size_t i = 0; i < n_blk; i++) {
          uint8_t c = cm[i];
          uint64_t v;
          memcpy(&v, cb_m + (size_t)c * 4, 8);
          memcpy(dst_base + i * a_stride, &v, 8);
          cand_norm2_out[i] += n2_m[c];
        }
      } else {
        for (size_t i = 0; i < n_blk; i++) {
          uint64_t v;
          memcpy(&v, cb_m + (size_t)cm[i] * 4, 8);
          memcpy(dst_base + i * a_stride, &v, 8);
        }
      }
    }
    return;
  }

  if (dsub == 32) {
    for (size_t m = 0; m < m_sub; m++) {
      const uint8_t *cm = codes + m * n_list + blk_start;
      const uint16_t *cb_m = cb_u16 + m * (256 * 32);
      uint16_t *dst_base = A_out + m * 32;
      if (cb_norm2 != NULL && cand_norm2_out != NULL) {
        const float *n2_m = cb_norm2 + m * 256;
        for (size_t i = 0; i < n_blk; i++) {
          uint8_t c = cm[i];
          __m512i v = _mm512_loadu_si512((const __m512i *)(cb_m + (size_t)c * 32));
          _mm512_storeu_si512((__m512i *)(dst_base + i * a_stride), v);
          cand_norm2_out[i] += n2_m[c];
        }
      } else {
        for (size_t i = 0; i < n_blk; i++) {
          __m512i v = _mm512_loadu_si512((const __m512i *)(cb_m + (size_t)cm[i] * 32));
          _mm512_storeu_si512((__m512i *)(dst_base + i * a_stride), v);
        }
      }
    }
    return;
  }

  // Generic sub-vector width
  const size_t sub_bytes = dsub * sizeof(uint16_t);
  for (size_t m = 0; m < m_sub; m++) {
    const uint8_t *cm = codes + m * n_list + blk_start;
    const uint16_t *cb_m = cb_u16 + m * (256 * dsub);
    uint16_t *dst_base = A_out + m * dsub;
    if (cb_norm2 != NULL && cand_norm2_out != NULL) {
      const float *n2_m = cb_norm2 + m * 256;
      for (size_t i = 0; i < n_blk; i++) {
        uint8_t c = cm[i];
        memcpy(dst_base + i * a_stride, cb_m + (size_t)c * dsub, sub_bytes);
        cand_norm2_out[i] += n2_m[c];
      }
    } else {
      for (size_t i = 0; i < n_blk; i++) {
        memcpy(dst_base + i * a_stride, cb_m + (size_t)cm[i] * dsub, sub_bytes);
      }
    }
  }
}

// Register-blocked 8x16 AVX-512 BF16 GEMM (VDPBF16PS) sharing the exact
// panel-major VNNI-B layout with AMX-BF16.
void lance_pq8_avx512_bf16_gemm(const uint16_t *A, size_t m, size_t a_stride,
                                const uint16_t *B_packed, size_t n, size_t k,
                                float *C, size_t c_stride) {
  if (m == 0 || n == 0 || k == 0) {
    return;
  }
  const size_t k_blocks = k / 32;

  for (size_t j = 0; j < n; j += 16) {
    const uint16_t *b_panel = B_packed + (j / 16) * k_blocks * PQ8_B_TILE_U16;

    size_t i = 0;
    for (; i + 8 <= m; i += 8) {
      __m512 c0 = _mm512_setzero_ps();
      __m512 c1 = _mm512_setzero_ps();
      __m512 c2 = _mm512_setzero_ps();
      __m512 c3 = _mm512_setzero_ps();
      __m512 c4 = _mm512_setzero_ps();
      __m512 c5 = _mm512_setzero_ps();
      __m512 c6 = _mm512_setzero_ps();
      __m512 c7 = _mm512_setzero_ps();

      const uint16_t *a0 = A + (i + 0) * a_stride;
      const uint16_t *a1 = A + (i + 1) * a_stride;
      const uint16_t *a2 = A + (i + 2) * a_stride;
      const uint16_t *a3 = A + (i + 3) * a_stride;
      const uint16_t *a4 = A + (i + 4) * a_stride;
      const uint16_t *a5 = A + (i + 5) * a_stride;
      const uint16_t *a6 = A + (i + 6) * a_stride;
      const uint16_t *a7 = A + (i + 7) * a_stride;

      const uint16_t *bp = b_panel;
      for (size_t kb = 0; kb < k_blocks; kb++) {
        const size_t koff = kb * 32;
        for (size_t r = 0; r < 16; r++) {
          __m512bh b = (__m512bh)_mm512_loadu_si512((const __m512i *)(bp + r * 32));
          int32_t p0, p1, p2, p3, p4, p5, p6, p7;
          memcpy(&p0, a0 + koff + r * 2, 4);
          memcpy(&p1, a1 + koff + r * 2, 4);
          memcpy(&p2, a2 + koff + r * 2, 4);
          memcpy(&p3, a3 + koff + r * 2, 4);
          memcpy(&p4, a4 + koff + r * 2, 4);
          memcpy(&p5, a5 + koff + r * 2, 4);
          memcpy(&p6, a6 + koff + r * 2, 4);
          memcpy(&p7, a7 + koff + r * 2, 4);
          c0 = _mm512_dpbf16_ps(c0, (__m512bh)_mm512_set1_epi32(p0), b);
          c1 = _mm512_dpbf16_ps(c1, (__m512bh)_mm512_set1_epi32(p1), b);
          c2 = _mm512_dpbf16_ps(c2, (__m512bh)_mm512_set1_epi32(p2), b);
          c3 = _mm512_dpbf16_ps(c3, (__m512bh)_mm512_set1_epi32(p3), b);
          c4 = _mm512_dpbf16_ps(c4, (__m512bh)_mm512_set1_epi32(p4), b);
          c5 = _mm512_dpbf16_ps(c5, (__m512bh)_mm512_set1_epi32(p5), b);
          c6 = _mm512_dpbf16_ps(c6, (__m512bh)_mm512_set1_epi32(p6), b);
          c7 = _mm512_dpbf16_ps(c7, (__m512bh)_mm512_set1_epi32(p7), b);
        }
        bp += PQ8_B_TILE_U16;
      }

      _mm512_storeu_ps(C + (i + 0) * c_stride + j, c0);
      _mm512_storeu_ps(C + (i + 1) * c_stride + j, c1);
      _mm512_storeu_ps(C + (i + 2) * c_stride + j, c2);
      _mm512_storeu_ps(C + (i + 3) * c_stride + j, c3);
      _mm512_storeu_ps(C + (i + 4) * c_stride + j, c4);
      _mm512_storeu_ps(C + (i + 5) * c_stride + j, c5);
      _mm512_storeu_ps(C + (i + 6) * c_stride + j, c6);
      _mm512_storeu_ps(C + (i + 7) * c_stride + j, c7);
    }

    for (; i < m; i++) {
      __m512 c0 = _mm512_setzero_ps();
      const uint16_t *a0 = A + i * a_stride;
      const uint16_t *bp = b_panel;
      for (size_t kb = 0; kb < k_blocks; kb++) {
        const size_t koff = kb * 32;
        for (size_t r = 0; r < 16; r++) {
          __m512bh b = (__m512bh)_mm512_loadu_si512((const __m512i *)(bp + r * 32));
          int32_t p0;
          memcpy(&p0, a0 + koff + r * 2, 4);
          c0 = _mm512_dpbf16_ps(c0, (__m512bh)_mm512_set1_epi32(p0), b);
        }
        bp += PQ8_B_TILE_U16;
      }
      _mm512_storeu_ps(C + i * c_stride + j, c0);
    }
  }
}

#endif  // LANCE_PQ8_TARGET_AVX512

// ===========================================================================
// Target 4: AVX-512 FP16 GEMM (VFMADD231PH) — SPR / EMR / GNR+
// ===========================================================================
#ifdef LANCE_PQ8_TARGET_AVX512_FP16

#define PQ8_B_TILE_U16 512

// Flush 32 interleaved FP16 partial sums [e0,o0, e1,o1, ..., e15,o15] in `h`
// into 16 FP32 accumulators `c` without losing precision in FP16 horizontal sum.
static inline __m512 lance_pq8_flush_fp16_to_f32(__m512 c, __m512h h) {
  __m512i hi = _mm512_castph_si512(h);
  __m256i ev = _mm512_cvtepi32_epi16(hi);
  __m256i od = _mm512_cvtepi32_epi16(_mm512_srli_epi32(hi, 16));
  c = _mm512_add_ps(c, _mm512_cvtph_ps(ev));
  c = _mm512_add_ps(c, _mm512_cvtph_ps(od));
  return c;
}

// Register-blocked 8x16 AVX-512 FP16 GEMM (VFMADD231PH) sharing the exact
// panel-major VNNI-B layout with AMX-FP16 (zero shuffles in the inner loop).
// Accumulates 2 k-blocks (64 dims = 32 FP16 FMAs per lane) in FP16 registers
// before flushing to FP32 accumulators to limit FP16 accumulation drift.
void lance_pq8_avx512_fp16_gemm(const uint16_t *A, size_t m, size_t a_stride,
                                const uint16_t *B_packed, size_t n, size_t k,
                                float *C, size_t c_stride) {
  if (m == 0 || n == 0 || k == 0) {
    return;
  }
  const size_t k_blocks = k / 32;
  const size_t flush_kb = 2;

  for (size_t j = 0; j < n; j += 16) {
    const uint16_t *b_panel = B_packed + (j / 16) * k_blocks * PQ8_B_TILE_U16;

    size_t i = 0;
    for (; i + 8 <= m; i += 8) {
      __m512 c0 = _mm512_setzero_ps();
      __m512 c1 = _mm512_setzero_ps();
      __m512 c2 = _mm512_setzero_ps();
      __m512 c3 = _mm512_setzero_ps();
      __m512 c4 = _mm512_setzero_ps();
      __m512 c5 = _mm512_setzero_ps();
      __m512 c6 = _mm512_setzero_ps();
      __m512 c7 = _mm512_setzero_ps();

      const uint16_t *a0 = A + (i + 0) * a_stride;
      const uint16_t *a1 = A + (i + 1) * a_stride;
      const uint16_t *a2 = A + (i + 2) * a_stride;
      const uint16_t *a3 = A + (i + 3) * a_stride;
      const uint16_t *a4 = A + (i + 4) * a_stride;
      const uint16_t *a5 = A + (i + 5) * a_stride;
      const uint16_t *a6 = A + (i + 6) * a_stride;
      const uint16_t *a7 = A + (i + 7) * a_stride;

      const uint16_t *bp = b_panel;
      for (size_t kb_outer = 0; kb_outer < k_blocks; kb_outer += flush_kb) {
        size_t kb_end = kb_outer + flush_kb;
        if (kb_end > k_blocks) {
          kb_end = k_blocks;
        }
        __m512h h0 = _mm512_setzero_ph();
        __m512h h1 = _mm512_setzero_ph();
        __m512h h2 = _mm512_setzero_ph();
        __m512h h3 = _mm512_setzero_ph();
        __m512h h4 = _mm512_setzero_ph();
        __m512h h5 = _mm512_setzero_ph();
        __m512h h6 = _mm512_setzero_ph();
        __m512h h7 = _mm512_setzero_ph();

        for (size_t kb = kb_outer; kb < kb_end; kb++) {
          const size_t koff = kb * 32;
          for (size_t r = 0; r < 16; r++) {
            __m512h b = _mm512_loadu_ph((const void *)(bp + r * 32));
            int32_t p0, p1, p2, p3, p4, p5, p6, p7;
            memcpy(&p0, a0 + koff + r * 2, 4);
            memcpy(&p1, a1 + koff + r * 2, 4);
            memcpy(&p2, a2 + koff + r * 2, 4);
            memcpy(&p3, a3 + koff + r * 2, 4);
            memcpy(&p4, a4 + koff + r * 2, 4);
            memcpy(&p5, a5 + koff + r * 2, 4);
            memcpy(&p6, a6 + koff + r * 2, 4);
            memcpy(&p7, a7 + koff + r * 2, 4);
            h0 = _mm512_fmadd_ph(_mm512_castsi512_ph(_mm512_set1_epi32(p0)), b, h0);
            h1 = _mm512_fmadd_ph(_mm512_castsi512_ph(_mm512_set1_epi32(p1)), b, h1);
            h2 = _mm512_fmadd_ph(_mm512_castsi512_ph(_mm512_set1_epi32(p2)), b, h2);
            h3 = _mm512_fmadd_ph(_mm512_castsi512_ph(_mm512_set1_epi32(p3)), b, h3);
            h4 = _mm512_fmadd_ph(_mm512_castsi512_ph(_mm512_set1_epi32(p4)), b, h4);
            h5 = _mm512_fmadd_ph(_mm512_castsi512_ph(_mm512_set1_epi32(p5)), b, h5);
            h6 = _mm512_fmadd_ph(_mm512_castsi512_ph(_mm512_set1_epi32(p6)), b, h6);
            h7 = _mm512_fmadd_ph(_mm512_castsi512_ph(_mm512_set1_epi32(p7)), b, h7);
          }
          bp += PQ8_B_TILE_U16;
        }

        c0 = lance_pq8_flush_fp16_to_f32(c0, h0);
        c1 = lance_pq8_flush_fp16_to_f32(c1, h1);
        c2 = lance_pq8_flush_fp16_to_f32(c2, h2);
        c3 = lance_pq8_flush_fp16_to_f32(c3, h3);
        c4 = lance_pq8_flush_fp16_to_f32(c4, h4);
        c5 = lance_pq8_flush_fp16_to_f32(c5, h5);
        c6 = lance_pq8_flush_fp16_to_f32(c6, h6);
        c7 = lance_pq8_flush_fp16_to_f32(c7, h7);
      }

      _mm512_storeu_ps(C + (i + 0) * c_stride + j, c0);
      _mm512_storeu_ps(C + (i + 1) * c_stride + j, c1);
      _mm512_storeu_ps(C + (i + 2) * c_stride + j, c2);
      _mm512_storeu_ps(C + (i + 3) * c_stride + j, c3);
      _mm512_storeu_ps(C + (i + 4) * c_stride + j, c4);
      _mm512_storeu_ps(C + (i + 5) * c_stride + j, c5);
      _mm512_storeu_ps(C + (i + 6) * c_stride + j, c6);
      _mm512_storeu_ps(C + (i + 7) * c_stride + j, c7);
    }

    for (; i < m; i++) {
      __m512 c0 = _mm512_setzero_ps();
      const uint16_t *a0 = A + i * a_stride;
      const uint16_t *bp = b_panel;
      for (size_t kb_outer = 0; kb_outer < k_blocks; kb_outer += flush_kb) {
        size_t kb_end = kb_outer + flush_kb;
        if (kb_end > k_blocks) {
          kb_end = k_blocks;
        }
        __m512h h0 = _mm512_setzero_ph();
        for (size_t kb = kb_outer; kb < kb_end; kb++) {
          const size_t koff = kb * 32;
          for (size_t r = 0; r < 16; r++) {
            __m512h b = _mm512_loadu_ph((const void *)(bp + r * 32));
            int32_t p0;
            memcpy(&p0, a0 + koff + r * 2, 4);
            h0 = _mm512_fmadd_ph(_mm512_castsi512_ph(_mm512_set1_epi32(p0)), b, h0);
          }
          bp += PQ8_B_TILE_U16;
        }
        c0 = lance_pq8_flush_fp16_to_f32(c0, h0);
      }
      _mm512_storeu_ps(C + i * c_stride + j, c0);
    }
  }
}

#endif  // LANCE_PQ8_TARGET_AVX512_FP16
