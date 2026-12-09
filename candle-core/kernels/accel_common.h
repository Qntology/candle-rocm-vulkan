// Portable prelude of the fused attention and TurboQuant kernels.
//
// The same sources build as
//   * HIP: hipcc at build time (candle-core/build.rs, `flash_attn.hip`, `turbo_quant.hip`);
//   * CUDA: NVRTC at run time (candle-core/src/cuda_backend/accel.rs). NVRTC has no standard
//     headers, so nothing here includes one on that path;
//   * plain C++ (CANDLE_ACCEL_HOST): every workgroup lane runs as a host thread, which lets
//     candle-core/tests/accel_kernels_host.rs check the kernels without a GPU.
//
// Workgroup reductions use a 2-stage shared-memory + 32-lane warp/wave shuffle tree on GPU
// targets (identical binary-tree pairing order to the pure shared-memory tree on the host
// emulator, preserving bit-exact plain vs GQA-packed parity). Floating point formats are
// converted with integer code, bit exact with the CPU codec in candle-core/src/accel/formats.rs.
#pragma once

#if defined(CANDLE_ACCEL_HOST)
#include <atomic>
#include <math.h>
#include "accel_host_emu.h"
#define AX_KERNEL extern "C"
#define AX_BOUNDS(n)
#define AX_DEV static inline
#define AX_TID (candle_emu::tid)
#define AX_BID_X (candle_emu::bid[0])
#define AX_BID_Y (candle_emu::bid[1])
#define AX_BID_Z (candle_emu::bid[2])
#define AX_NBLK_X (candle_emu::nblk[0])
#define AX_SYNC() candle_emu::sync()
AX_DEV float *ax_smem() { return reinterpret_cast<float *>(candle_emu::smem); }
#elif defined(__HIP__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define AX_KERNEL extern "C" __global__
#define AX_BOUNDS(n) __launch_bounds__(n)
#define AX_DEV __device__ __forceinline__
#define AX_TID ((unsigned)threadIdx.x)
#define AX_BID_X ((unsigned)blockIdx.x)
#define AX_BID_Y ((unsigned)blockIdx.y)
#define AX_BID_Z ((unsigned)blockIdx.z)
#define AX_NBLK_X ((unsigned)gridDim.x)
#define AX_SYNC() __syncthreads()
AX_DEV float *ax_smem() {
    extern __shared__ float ax_dyn_smem[];
    return ax_dyn_smem;
}
#else // CUDA (NVRTC, nvcc, clang -x cuda)
#define AX_KERNEL extern "C" __global__
#define AX_BOUNDS(n) __launch_bounds__(n)
#define AX_DEV __device__ __forceinline__
#define AX_TID ((unsigned)threadIdx.x)
#define AX_BID_X ((unsigned)blockIdx.x)
#define AX_BID_Y ((unsigned)blockIdx.y)
#define AX_BID_Z ((unsigned)blockIdx.z)
#define AX_NBLK_X ((unsigned)gridDim.x)
#define AX_SYNC() __syncthreads()
AX_DEV float *ax_smem() {
    extern __shared__ float ax_dyn_smem[];
    return ax_dyn_smem;
}
#endif

// Full unrolling of the loops over register arrays (keeps them out of local memory).
#if defined(CANDLE_ACCEL_HOST)
#define AX_UNROLL
#else
#define AX_UNROLL _Pragma("unroll")
#endif

typedef unsigned int ax_u32;
typedef unsigned long long ax_u64;
typedef unsigned short ax_u16;
typedef unsigned char ax_u8;

// Storage types of the element dtypes (layout compatible with candle's f16 / bf16 / F8E4M3).
struct ax_f16 {
    ax_u16 b;
};
struct ax_bf16 {
    ax_u16 b;
};
struct ax_fp8 {
    ax_u8 b;
};

union ax_fu {
    float f;
    ax_u32 u;
};

AX_DEV float ax_u2f(ax_u32 u) {
    ax_fu c;
    c.u = u;
    return c.f;
}

AX_DEV ax_u32 ax_f2u(float f) {
    ax_fu c;
    c.f = f;
    return c.u;
}

#define AX_INF ax_u2f(0x7f800000u)

AX_DEV long long ax_min_ll(long long a, long long b) { return a < b ? a : b; }
AX_DEV long long ax_max_ll(long long a, long long b) { return a > b ? a : b; }

// ---------------------------------------------------------------------------
// Paged K/V (block table passed by value, keep in sync with accel::attention::PageTable)
// ---------------------------------------------------------------------------

#define AX_MAX_PAGES 128

// Block i holds rows[i] keys: element / word pointers k[i] / v[i] of its (batch 0, kv head 0,
// row 0), laid out (batch, kv head, capacity, row) with a row stride shared by every block,
// head stride k_cap[i] (v_cap[i]) rows and batch stride Hkv head strides. The keys of the call
// are the concatenation of the blocks in order.
struct ax_pages {
    ax_u64 k[AX_MAX_PAGES];
    ax_u64 v[AX_MAX_PAGES];
    ax_u32 rows[AX_MAX_PAGES];
    ax_u32 k_cap[AX_MAX_PAGES];
    ax_u32 v_cap[AX_MAX_PAGES];
    ax_u32 n;
    ax_u32 pad;
};

// ---------------------------------------------------------------------------
// 16 bit floats
// ---------------------------------------------------------------------------

// Exact f16 -> f32 without branches (selects only): subnormals as m * 2^-24, infinities and
// NaNs keep their payload, the sign is applied last (also to zero and NaN).
AX_DEV float ax_h2f(ax_u16 h) {
    const ax_u32 e = (h >> 10) & 0x1fu;
    const ax_u32 m = h & 0x3ffu;
    const float sub = (float)m * 5.9604644775390625e-8f; // m * 2^-24
    const ax_u32 big = (e == 31u ? 0x7f800000u : ((e + 112u) << 23)) | (m << 13);
    const float v = e == 0u ? sub : ax_u2f(big);
    return (h & 0x8000u) ? -v : v;
}

AX_DEV ax_u16 ax_f2h(float f) {
    const ax_u32 x = ax_f2u(f);
    const ax_u32 s = (x >> 16) & 0x8000u;
    const ax_u32 ax = x & 0x7fffffffu;
    if (ax > 0x7f800000u) return (ax_u16)(s | 0x7e00u);
    if (ax >= 0x477ff000u) return (ax_u16)(s | 0x7c00u); // rounds to infinity
    if (ax < 0x38800000u) {                               // half subnormal (or zero)
        const float v = rintf(ax_u2f(ax) * 16777216.0f);  // units of 2^-24
        return (ax_u16)(s | (ax_u32)v);
    }
    const ax_u32 r = ax + 0xfffu + ((ax >> 13) & 1u);
    return (ax_u16)(s | ((r >> 13) - (112u << 10)));
}

AX_DEV float ax_bf2f(ax_u16 b) { return ax_u2f(((ax_u32)b) << 16); }

AX_DEV ax_u16 ax_f2bf(float f) {
    ax_u32 u = ax_f2u(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (ax_u16)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (ax_u16)(u >> 16);
}

// ---------------------------------------------------------------------------
// 8 / 4 bit floats (OCP E4M3FN, E2M1, E8M0)
// ---------------------------------------------------------------------------

AX_DEV float ax_e4m3_to_f(ax_u32 c) {
    const ax_u32 e = (c >> 3) & 0xfu;
    const ax_u32 m = c & 7u;
    if (e == 15u && m == 7u) return ax_u2f(0x7fc00000u);
    const float v = e == 0 ? (float)m * 0.001953125f : ax_u2f(((e + 120u) << 23) | (m << 20));
    return (c & 0x80u) ? -v : v;
}

// Branch-free ax_e4m3_to_f for the decode loops: the same value, bit for bit, for all 256 codes
// (normals rebias the exponent with one add, subnormals use the same m * 2^-9 product, and the
// NaN code keeps the positive quiet NaN of ax_e4m3_to_f). No float subnormal is formed, so the
// result does not depend on flush-to-zero settings.
AX_DEV float ax_e4m3_to_f_fast(ax_u32 c) {
    const ax_u32 mag = c & 0x7fu;
    const float nrm = ax_u2f((mag << 20) + (120u << 23));
    const float sub = (float)mag * 0.001953125f;
    float v = mag >= 8u ? nrm : sub;
    v = (c & 0x80u) ? -v : v;
    return mag == 0x7fu ? ax_u2f(0x7fc00000u) : v;
}

AX_DEV ax_u32 ax_f_to_e4m3(float f) {
    const ax_u32 x = ax_f2u(f);
    const ax_u32 s = (x >> 24) & 0x80u;
    const ax_u32 ax = x & 0x7fffffffu;
    if (ax > 0x7f800000u) return s | 0x7fu;
    const float a = ax_u2f(ax);
    if (a >= 448.0f) return s | 0x7eu;
    if (a < 0.015625f) return s | (ax_u32)rintf(a * 512.0f);
    const ax_u32 r = ax + 0x7ffffu + ((ax >> 20) & 1u);
    ax_u32 code = (((r >> 23) - 120u) << 3) | ((r >> 20) & 7u);
    if (code > 0x7eu) code = 0x7eu;
    return s | code;
}

AX_DEV float ax_fp4_to_f(ax_u32 c) {
    const ax_u32 e = (c >> 1) & 3u;
    const ax_u32 m = c & 1u;
    const float v = e == 0 ? 0.5f * (float)m : ax_u2f(((e + 126u) << 23) | (m << 22));
    return (c & 8u) ? -v : v;
}

AX_DEV ax_u32 ax_f_to_fp4(float f) {
    const ax_u32 s = (ax_f2u(f) >> 28) & 8u;
    const float a = fabsf(f);
    ax_u32 c;
    if (!(a > 0.25f)) c = 0; // also NaN
    else if (a < 0.75f) c = 1;
    else if (a <= 1.25f) c = 2;
    else if (a < 1.75f) c = 3;
    else if (a <= 2.5f) c = 4;
    else if (a < 3.5f) c = 5;
    else if (a <= 5.0f) c = 6;
    else c = 7;
    return s | c;
}

AX_DEV float ax_e8m0_to_f(ax_u32 c) { return c == 0 ? ax_u2f(0x00400000u) : ax_u2f(c << 23); }

// OCP MX shared exponent of a block with maximum magnitude `amax` (emax_elem: 2 for E2M1, 8
// for E4M3), as the E8M0 code.
AX_DEV ax_u32 ax_mx_scale_code(float amax, int emax_elem) {
    int e = -127;
    const ax_u32 bits = ax_f2u(amax);
    const int be = (int)((bits >> 23) & 0xffu);
    if (amax > 0.0f && be != 0xff && be != 0) e = be - 127 - emax_elem;
    if (e < -127) e = -127;
    if (e > 127) e = 127;
    return (ax_u32)(e + 127);
}

// ---------------------------------------------------------------------------
// Element loads / stores
// ---------------------------------------------------------------------------

AX_DEV float ax_load(const float *p, ax_u64 i) { return p[i]; }
AX_DEV float ax_load(const ax_f16 *p, ax_u64 i) { return ax_h2f(p[i].b); }
AX_DEV float ax_load(const ax_bf16 *p, ax_u64 i) { return ax_bf2f(p[i].b); }
AX_DEV float ax_load(const ax_fp8 *p, ax_u64 i) { return ax_e4m3_to_f_fast(p[i].b); }

AX_DEV void ax_store(float *p, ax_u64 i, float v) { p[i] = v; }
AX_DEV void ax_store(ax_f16 *p, ax_u64 i, float v) { p[i].b = ax_f2h(v); }
AX_DEV void ax_store(ax_bf16 *p, ax_u64 i, float v) { p[i].b = ax_f2bf(v); }

AX_DEV void ax_atomic_add_f32(float *addr, float val) {
#if defined(CANDLE_ACCEL_HOST)
    std::atomic_ref<ax_u32> ref(*reinterpret_cast<ax_u32 *>(addr));
    ax_u32 old_bits = ref.load(std::memory_order_relaxed);
    for (;;) {
        const float updated = ax_u2f(old_bits) + val;
        const ax_u32 new_bits = ax_f2u(updated);
        if (ref.compare_exchange_weak(old_bits, new_bits, std::memory_order_relaxed, std::memory_order_relaxed)) {
            break;
        }
    }
#else
    atomicAdd(addr, val);
#endif
}

// ---------------------------------------------------------------------------
// Portable 32-lane warp / wave shuffles (CUDA warp32, HIP wave32 & wave64)
// ---------------------------------------------------------------------------

#if defined(CANDLE_ACCEL_HOST)
#if defined(CANDLE_ACCEL_HOST_SHFL) && CANDLE_ACCEL_HOST_SHFL
#define AX_HAS_WARP32_SHFL 1
AX_DEV float ax_shfl_xor32(float v, int mask) { return candle_emu::shfl_xor_f32(v, (unsigned)mask); }
AX_DEV ax_u32 ax_shfl_xor32_u32(ax_u32 v, int mask) {
    return candle_emu::shfl_xor_u32(v, (unsigned)mask);
}
#else
#define AX_HAS_WARP32_SHFL 0
#endif
#elif defined(__HIP__) || defined(__HIPCC__)
#define AX_HAS_WARP32_SHFL 1
AX_DEV float ax_shfl_xor32(float v, int mask) { return __shfl_xor(v, mask, 32); }
AX_DEV ax_u32 ax_shfl_xor32_u32(ax_u32 v, int mask) {
    return (ax_u32)__shfl_xor((int)v, mask, 32);
}
#else
#define AX_HAS_WARP32_SHFL 1
AX_DEV float ax_shfl_xor32(float v, int mask) { return __shfl_xor_sync(0xffffffffu, v, mask, 32); }
AX_DEV ax_u32 ax_shfl_xor32_u32(ax_u32 v, int mask) {
    return __shfl_xor_sync(0xffffffffu, v, mask, 32);
}
#endif

#if AX_HAS_WARP32_SHFL
AX_DEV float ax_warp32_sum(float v) {
    AX_UNROLL
    for (int s = 16; s > 0; s >>= 1) v = v + ax_shfl_xor32(v, s);
    return v;
}

AX_DEV float ax_warp32_max(float v) {
    AX_UNROLL
    for (int s = 16; s > 0; s >>= 1) v = fmaxf(v, ax_shfl_xor32(v, s));
    return v;
}

// Deterministic warp-32 argmax: ties always prefer the smaller index.
AX_DEV void ax_warp32_argmax(float &val, ax_u32 &idx) {
    AX_UNROLL
    for (int s = 16; s > 0; s >>= 1) {
        const float o_val = ax_shfl_xor32(val, s);
        const ax_u32 o_idx = ax_shfl_xor32_u32(idx, s);
        if ((o_val > val) || (o_val == val && o_idx < idx)) {
            val = o_val;
            idx = o_idx;
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// On-chip Fast Walsh-Hadamard Transform (Sylvester H * diag(signs) / sqrt(D))
// Matches candle-core/src/accel/turbo.rs::rotation_matrix for RotationKind::Hadamard.
// ---------------------------------------------------------------------------

AX_DEV float ax_sign_mul(float v, const ax_u32 *sign_bits, ax_u32 j) {
    const ax_u32 neg = (sign_bits[j >> 5] >> (j & 31u)) & 1u;
    return neg ? -v : v;
}

// In-place FWHT over buf[0..D] (D a power of two).
// forward = true : y = (H * (signs (.) x)) * inv_sqrt_d  (matches x @ Pi^T)
// forward = false: z = signs (.) (H * y) * inv_sqrt_d    (matches y @ Pi)
template <ax_u32 NT>
AX_DEV void ax_fwht_inplace(float *buf, ax_u32 D, const ax_u32 *sign_bits, float inv_sqrt_d,
                            bool forward) {
    const ax_u32 t = AX_TID;
    if (forward) {
        for (ax_u32 j = t; j < D; j += NT) {
            buf[j] = ax_sign_mul(buf[j], sign_bits, j) * inv_sqrt_d;
        }
    }
    AX_SYNC();

    const ax_u32 half = D >> 1;
    for (ax_u32 h = 1u; h < D; h <<= 1u) {
        for (ax_u32 p = t; p < half; p += NT) {
            const ax_u32 i0 = ((p & ~(h - 1u)) << 1u) | (p & (h - 1u));
            const ax_u32 i1 = i0 + h;
            const float a = buf[i0];
            const float b = buf[i1];
            buf[i0] = a + b;
            buf[i1] = a - b;
        }
        AX_SYNC();
    }

    if (!forward) {
        for (ax_u32 j = t; j < D; j += NT) {
            buf[j] = ax_sign_mul(buf[j], sign_bits, j) * inv_sqrt_d;
        }
        AX_SYNC();
    }
}

// ---------------------------------------------------------------------------
// Workgroup reductions (NT threads, NT a power of two, `red` holds NT floats)
// ---------------------------------------------------------------------------

template <int NT>
AX_DEV float ax_block_sum(float v, float *red) {
    static_assert(NT >= 32 && (NT & (NT - 1)) == 0, "ax_block_sum: NT must be a power of two >= 32");
    const ax_u32 t = AX_TID;
    red[t] = v;
    AX_SYNC();
#if AX_HAS_WARP32_SHFL
    for (ax_u32 s = NT / 2; s >= 64u; s >>= 1) {
        if (t < s) red[t] = red[t] + red[t + s];
        AX_SYNC();
    }
    if (t < 32u) {
        float w = (NT >= 64) ? (red[t] + red[t + 32u]) : red[t];
        w = ax_warp32_sum(w);
        if (t == 0u) red[0] = w;
    }
    AX_SYNC();
    const float r = red[0];
    AX_SYNC();
    return r;
#else
    for (ax_u32 s = NT / 2; s > 0; s >>= 1) {
        if (t < s) red[t] = red[t] + red[t + s];
        AX_SYNC();
    }
    const float r = red[0];
    AX_SYNC();
    return r;
#endif
}

template <int NT>
AX_DEV float ax_block_max(float v, float *red) {
    static_assert(NT >= 32 && (NT & (NT - 1)) == 0, "ax_block_max: NT must be a power of two >= 32");
    const ax_u32 t = AX_TID;
    red[t] = v;
    AX_SYNC();
#if AX_HAS_WARP32_SHFL
    for (ax_u32 s = NT / 2; s >= 64u; s >>= 1) {
        if (t < s) red[t] = fmaxf(red[t], red[t + s]);
        AX_SYNC();
    }
    if (t < 32u) {
        float w = (NT >= 64) ? fmaxf(red[t], red[t + 32u]) : red[t];
        w = ax_warp32_max(w);
        if (t == 0u) red[0] = w;
    }
    AX_SYNC();
    const float r = red[0];
    AX_SYNC();
    return r;
#else
    for (ax_u32 s = NT / 2; s > 0; s >>= 1) {
        if (t < s) red[t] = fmaxf(red[t], red[t + s]);
        AX_SYNC();
    }
    const float r = red[0];
    AX_SYNC();
    return r;
#endif
}

// G maxima / sums over the workgroup in one tree (red: G * NT floats, the trees of
// ax_block_max / ax_block_sum per head, bit-identical pairing order).
template <int NT, int G, bool MAX>
AX_DEV void ax_block_reduce_g(const float *v, float *red, float *out) {
    static_assert(NT >= 32 && (NT & (NT - 1)) == 0, "ax_block_reduce_g: NT must be a power of two >= 32");
    const ax_u32 t = AX_TID;
    AX_UNROLL
    for (int g = 0; g < G; ++g) red[g * NT + t] = v[g];
    AX_SYNC();
#if AX_HAS_WARP32_SHFL
    for (ax_u32 s = NT / 2; s >= 64u; s >>= 1) {
        if (t < s) {
            AX_UNROLL
            for (int g = 0; g < G; ++g) {
                float *r = red + g * NT;
                r[t] = MAX ? fmaxf(r[t], r[t + s]) : r[t] + r[t + s];
            }
        }
        AX_SYNC();
    }
    const ax_u32 lane = t & 31u;
    const ax_u32 wid = t >> 5;
    const ax_u32 nwarps = NT >> 5;
    for (ax_u32 g = wid; g < (ax_u32)G; g += nwarps) {
        float *r = red + g * NT;
        float w = (NT >= 64)
                      ? (MAX ? fmaxf(r[lane], r[lane + 32u]) : r[lane] + r[lane + 32u])
                      : r[lane];
        w = MAX ? ax_warp32_max(w) : ax_warp32_sum(w);
        if (lane == 0u) r[0] = w;
    }
    AX_SYNC();
    AX_UNROLL
    for (int g = 0; g < G; ++g) out[g] = red[g * NT];
    AX_SYNC();
#else
    for (ax_u32 s = NT / 2; s > 0; s >>= 1) {
        if (t < s) {
            AX_UNROLL
            for (int g = 0; g < G; ++g) {
                float *r = red + g * NT;
                r[t] = MAX ? fmaxf(r[t], r[t + s]) : r[t] + r[t + s];
            }
        }
        AX_SYNC();
    }
    AX_UNROLL
    for (int g = 0; g < G; ++g) out[g] = red[g * NT];
    AX_SYNC();
#endif
}
