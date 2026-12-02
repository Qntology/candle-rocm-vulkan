// Ternary Bonsai (`Q2_0_G128`: 2-bit symmetric `{-1, 0, +1}` + FP16 scale = 34 B per 128 weights)
// and signed Block-128 Fast Walsh-Hadamard Transform (`H(s ⊙ x)`) shared across CUDA (NVRTC) and ROCm (hipcc).
//
// Constraints shared with `w8a16_impl.h`:
//   * No `<cmath>` / `<math.h>` includes (prevents MSVC 14.51+ `__clang_hip_cmath.h` overload clashes).
//   * Pure bitwise / inline-PTX FP16 decode (`__half` free).
//   * Portable 32-lane sub-warp shuffle reduction (CUDA warp32, HIP wave32 & wave64).
#pragma once

#if defined(__HIP__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define B_IS_HIP 1
#else
#define B_IS_HIP 0
#endif

typedef unsigned char b_u8;
typedef unsigned short b_u16;
typedef unsigned int b_u32;

#define B_DEV __device__ __forceinline__
#define BONSAI_INV_SQRT_128 0.08838834764831845f

B_DEV float b_warp32_sum(float v) {
#if B_IS_HIP
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
#endif
    return v;
}

#if B_IS_HIP
B_DEV float b_h2f(b_u16 h) {
    const b_u32 e = (h >> 10) & 0x1fu;
    const b_u32 m = h & 0x3ffu;
    const float sub = (float)m * 5.9604644775390625e-8f;
    const b_u32 big = (e == 31u ? 0x7f800000u : ((e + 112u) << 23)) | (m << 13);
    const float v = e == 0u ? sub : __uint_as_float(big);
    return (h & 0x8000u) ? -v : v;
}
#else
B_DEV float b_h2f(b_u16 h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
#endif

B_DEV float b_apply_code(b_u32 c, float x) {
    // 0 -> 0.0f, 1 -> +x, 2 -> -x, 3 -> 0.0f (zero multiplication)
    const b_u32 nz = (c ^ (c >> 1)) & 1u;
    if (!nz) return 0.0f;
    const b_u32 sign_bit = (c & 2u) << 30;
    return __uint_as_float(__float_as_uint(x) ^ sign_bit);
}

// Grid:  (K / 128, M, 1)
// Block: (64, 1, 1)
// Computes x_rot[M, K] = H_128(s * x) where bit j of sign_bits (1 -> -1, 0 -> +1) signs element j.
#define BONSAI_FWHT128_KERNEL(name)                                                               \
    extern "C" __global__ void __launch_bounds__(64)                                              \
        name(const float *__restrict__ x, const b_u8 *__restrict__ sign_bits,                     \
             float *__restrict__ x_rot, int M, int K) {                                           \
        __shared__ float s[128];                                                                  \
        const int blk_k = (int)blockIdx.x * 128;                                                  \
        const int row = (int)blockIdx.y;                                                          \
        const int tid = (int)threadIdx.x;                                                         \
        if (row >= M || blk_k >= K) return;                                                       \
        const size_t row_off = (size_t)row * (size_t)K + (size_t)blk_k;                           \
        const float *xr = x + row_off;                                                            \
        float *orow = x_rot + row_off;                                                            \
        const int i0 = tid;                                                                       \
        const int i1 = tid + 64;                                                                  \
        const int g0 = blk_k + i0;                                                                \
        const int g1 = blk_k + i1;                                                                \
        const b_u32 b0 = (sign_bits[g0 >> 3] >> (g0 & 7)) & 1u;                                   \
        const b_u32 b1 = (sign_bits[g1 >> 3] >> (g1 & 7)) & 1u;                                   \
        s[i0] = b0 ? -xr[i0] : xr[i0];                                                            \
        s[i1] = b1 ? -xr[i1] : xr[i1];                                                            \
        __syncthreads();                                                                          \
        for (int st = 0; st < 6; ++st) {                                                          \
            const int h = 1 << st;                                                                \
            const int pair = tid & (h - 1);                                                       \
            const int grp = tid >> st;                                                            \
            const int p0 = grp * (2 * h) + pair;                                                  \
            const int p1 = p0 + h;                                                                \
            const float a = s[p0];                                                                \
            const float b = s[p1];                                                                \
            __syncthreads();                                                                      \
            s[p0] = a + b;                                                                        \
            s[p1] = a - b;                                                                        \
            __syncthreads();                                                                      \
        }                                                                                         \
        const float a = s[tid];                                                                   \
        const float b = s[tid + 64];                                                              \
        orow[tid] = (a + b) * BONSAI_INV_SQRT_128;                                                \
        orow[tid + 64] = (a - b) * BONSAI_INV_SQRT_128;                                           \
    }

// Grid:  (ceil(N / 4), ceil(M / 4), 1)
// Block: (128, 1, 1) -> 4 warps of 32 lanes, each handling 1 output row x up to 4 input rows.
// Computes y[M, N] = x_rot[M, K] * dequant(blocks)^T.
#define BONSAI_Q2_MATMUL_KERNEL(name)                                                             \
    extern "C" __global__ void __launch_bounds__(128)                                             \
        name(const float *__restrict__ x_rot, const b_u8 *__restrict__ blocks,                    \
             float *__restrict__ y, int M, int N, int K) {                                        \
        const int tid = (int)threadIdx.x;                                                         \
        const int wg = tid >> 5;                                                                  \
        const int lane = tid & 31;                                                                \
        const int out_row = (int)blockIdx.x * 4 + wg;                                             \
        const int m_base = (int)blockIdx.y * 4;                                                   \
        if (out_row >= N || m_base >= M) return;                                                  \
        const int tm = (M - m_base < 4) ? (M - m_base) : 4;                                       \
        const int nb = K >> 7;                                                                    \
        const size_t row_bytes = (size_t)nb * 34u;                                                \
        const b_u8 *wrow = blocks + (size_t)out_row * row_bytes;                                  \
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;                                 \
        const float *xr0 = x_rot + (size_t)m_base * (size_t)K + lane * 4;                         \
        const float *xr1 = (tm > 1) ? (xr0 + K) : xr0;                                            \
        const float *xr2 = (tm > 2) ? (xr0 + 2 * (size_t)K) : xr0;                                \
        const float *xr3 = (tm > 3) ? (xr0 + 3 * (size_t)K) : xr0;                                \
        for (int bi = 0; bi < nb; ++bi) {                                                         \
            const b_u8 *blk = wrow + (size_t)bi * 34u;                                            \
            const float d = b_h2f((b_u16)((b_u32)blk[0] | ((b_u32)blk[1] << 8)));                 \
            const b_u32 qbyte = blk[2 + lane];                                                    \
            const b_u32 c0 = qbyte & 3u;                                                          \
            const b_u32 c1 = (qbyte >> 2) & 3u;                                                   \
            const b_u32 c2 = (qbyte >> 4) & 3u;                                                   \
            const b_u32 c3 = (qbyte >> 6) & 3u;                                                   \
            const size_t koff = (size_t)bi * 128u;                                                \
            const float4 v0 = *reinterpret_cast<const float4 *>(xr0 + koff);                      \
            float s0 = b_apply_code(c0, v0.x) + b_apply_code(c1, v0.y)                            \
                     + b_apply_code(c2, v0.z) + b_apply_code(c3, v0.w);                           \
            acc0 = fmaf(d, s0, acc0);                                                             \
            if (tm > 1) {                                                                         \
                const float4 v1 = *reinterpret_cast<const float4 *>(xr1 + koff);                  \
                float s1 = b_apply_code(c0, v1.x) + b_apply_code(c1, v1.y)                        \
                         + b_apply_code(c2, v1.z) + b_apply_code(c3, v1.w);                       \
                acc1 = fmaf(d, s1, acc1);                                                         \
            }                                                                                     \
            if (tm > 2) {                                                                         \
                const float4 v2 = *reinterpret_cast<const float4 *>(xr2 + koff);                  \
                float s2 = b_apply_code(c0, v2.x) + b_apply_code(c1, v2.y)                        \
                         + b_apply_code(c2, v2.z) + b_apply_code(c3, v2.w);                       \
                acc2 = fmaf(d, s2, acc2);                                                         \
            }                                                                                     \
            if (tm > 3) {                                                                         \
                const float4 v3 = *reinterpret_cast<const float4 *>(xr3 + koff);                  \
                float s3 = b_apply_code(c0, v3.x) + b_apply_code(c1, v3.y)                        \
                         + b_apply_code(c2, v3.z) + b_apply_code(c3, v3.w);                       \
                acc3 = fmaf(d, s3, acc3);                                                         \
            }                                                                                     \
        }                                                                                         \
        acc0 = b_warp32_sum(acc0);                                                                \
        if (tm > 1) acc1 = b_warp32_sum(acc1);                                                    \
        if (tm > 2) acc2 = b_warp32_sum(acc2);                                                    \
        if (tm > 3) acc3 = b_warp32_sum(acc3);                                                    \
        if (lane == 0) {                                                                          \
            y[(size_t)m_base * (size_t)N + out_row] = acc0;                                       \
            if (tm > 1) y[(size_t)(m_base + 1) * (size_t)N + out_row] = acc1;                     \
            if (tm > 2) y[(size_t)(m_base + 2) * (size_t)N + out_row] = acc2;                     \
            if (tm > 3) y[(size_t)(m_base + 3) * (size_t)N + out_row] = acc3;                     \
        }                                                                                         \
    }

// Grid:  (clamp(ceil(N * (K / 128) / 256), 1, 65535), 1, 1)
// Block: (256, 1, 1)
// Dequantizes Q2_0_G128 blocks `[N, (K/128)*34]` into rotated F32 weights `[N, K]`.
#define BONSAI_Q2_DEQUANT_KERNEL(name)                                                            \
    extern "C" __global__ void __launch_bounds__(256)                                             \
        name(const b_u8 *__restrict__ blocks, float *__restrict__ out, int N, int K) {            \
        const int nb = K >> 7;                                                                    \
        const size_t total = (size_t)N * (size_t)nb;                                              \
        for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;             \
             idx += (size_t)gridDim.x * blockDim.x) {                                             \
            const b_u8 *blk = blocks + idx * 34u;                                                 \
            const float d = b_h2f((b_u16)((b_u32)blk[0] | ((b_u32)blk[1] << 8)));                 \
            float *dst = out + idx * 128u;                                                        \
            for (int bi = 0; bi < 32; ++bi) {                                                     \
                const b_u32 qb = blk[2 + bi];                                                     \
                dst[bi * 4 + 0] = b_apply_code(qb & 3u, d);                                       \
                dst[bi * 4 + 1] = b_apply_code((qb >> 2) & 3u, d);                                \
                dst[bi * 4 + 2] = b_apply_code((qb >> 4) & 3u, d);                                \
                dst[bi * 4 + 3] = b_apply_code((qb >> 6) & 3u, d);                                \
            }                                                                                     \
        }                                                                                         \
    }

#if B_IS_HIP
B_DEV b_u16 b_f2h(float f) {
    const b_u32 x = __float_as_uint(f);
    const b_u32 s = (x >> 16) & 0x8000u;
    const b_u32 ax = x & 0x7fffffffu;
    if (ax > 0x7f800000u) return (b_u16)(s | 0x7e00u);
    if (ax >= 0x477ff000u) return (b_u16)(s | 0x7c00u);
    if (ax < 0x38800000u) {
        const float v = rintf(__uint_as_float(ax) * 16777216.0f);
        return (b_u16)(s | (b_u32)v);
    }
    const b_u32 r = ax + 0xfffu + ((ax >> 13) & 1u);
    return (b_u16)(s | ((r >> 13) - (112u << 10)));
}
#else
B_DEV b_u16 b_f2h(float f) {
    b_u16 h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}
#endif

B_DEV b_u16 b_f2bf(float f) {
    b_u32 u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (b_u16)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (b_u16)(u >> 16);
}

// Grid:  (clamp(ceil(nrows * (K / 128) / 256), 1, 65535), 1, 1)
// Block: (256, 1, 1)
// Dequantizes row range `[row0..row0 + nrows)` of Q2_0_G128 blocks `[N, (K/128)*34]` into
// BF16 / F16 row-major `[nrows, K]` for tiled Tensor Core GEMM.
#define BONSAI_Q2_DEQUANT_ROWS_16_KERNEL(name, CVT_FN)                                            \
    extern "C" __global__ void __launch_bounds__(256)                                             \
        name(const b_u8 *__restrict__ blocks, b_u16 *__restrict__ out, int row0, int nrows,       \
             int K) {                                                                             \
        const int nb = K >> 7;                                                                    \
        const size_t total = (size_t)nrows * (size_t)nb;                                          \
        const b_u8 *base = blocks + (size_t)row0 * (size_t)nb * 34u;                              \
        for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;             \
             idx += (size_t)gridDim.x * blockDim.x) {                                             \
            const b_u8 *blk = base + idx * 34u;                                                   \
            const float d = b_h2f((b_u16)((b_u32)blk[0] | ((b_u32)blk[1] << 8)));                 \
            b_u16 *dst = out + idx * 128u;                                                        \
            for (int bi = 0; bi < 32; ++bi) {                                                     \
                const b_u32 qb = blk[2 + bi];                                                     \
                dst[bi * 4 + 0] = CVT_FN(b_apply_code(qb & 3u, d));                               \
                dst[bi * 4 + 1] = CVT_FN(b_apply_code((qb >> 2) & 3u, d));                        \
                dst[bi * 4 + 2] = CVT_FN(b_apply_code((qb >> 4) & 3u, d));                        \
                dst[bi * 4 + 3] = CVT_FN(b_apply_code((qb >> 6) & 3u, d));                        \
            }                                                                                     \
        }                                                                                         \
    }
