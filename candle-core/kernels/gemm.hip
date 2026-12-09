// GEMM used when rocBLAS cannot run on this GPU (no rocBLAS kernels for the target in the
// installed ROCm release, see `RocmDevice::gemm`), or when CANDLE_ROCM_GEMM=hip.
//
// Same contract as rocBLAS `<t>gemm_strided_batched` with alpha = 1 and beta = 0, column-major:
//   C[i + j*ldc] = sum_p op(A)(i, p) * op(B)(p, j)        for i < m, j < n, p < k
//   op(A)(i, p) = transa ? A[p + i*lda] : A[i + p*lda]
//   op(B)(p, j) = transb ? B[j + p*ldb] : B[p + j*ldb]
// for every batch b with A + b*stride_a, B + b*stride_b and C + b*stride_c.
//
// Tiled in shared memory: 256 threads compute a 64 x 64 tile of C, 4 x 4 values per thread,
// accumulating in f32 (f64 for double). Plain `__syncthreads` only, so it runs unchanged on wave32
// (RDNA) and wave64 (GCN / CDNA) GPUs.
#include "common.h"

#define GEMM_BM 64
#define GEMM_BN 64
#define GEMM_BK 16
#define GEMM_TM 4
#define GEMM_TN 4
#define GEMM_THREADS ((GEMM_BM / GEMM_TM) * (GEMM_BN / GEMM_TN))

template <typename T>
DEVFN void gemm_impl(const T *A, const T *B, T *C, const uint32_t transa, const uint32_t transb, const size_t m,
                     const size_t n, const size_t k, const size_t lda, const size_t ldb, const size_t ldc,
                     const int64_t stride_a, const int64_t stride_b, const int64_t stride_c, const size_t batch) {
    typedef typename Ty<T>::acc Acc;
    __shared__ Acc As[GEMM_BK][GEMM_BM + 1];
    __shared__ Acc Bs[GEMM_BK][GEMM_BN + 1];
    const size_t tid = threadIdx.x;
    const size_t tx = tid % (GEMM_BM / GEMM_TM);
    const size_t ty = tid / (GEMM_BM / GEMM_TM);
    const size_t tiles_m = (m + GEMM_BM - 1) / GEMM_BM;
    const size_t tiles_n = (n + GEMM_BN - 1) / GEMM_BN;
    constexpr size_t GROUP_M = 8;
    for (size_t bz = blockIdx.z; bz < batch; bz += gridDim.z) {
        const T *a = A + (int64_t)bz * stride_a;
        const T *b = B + (int64_t)bz * stride_b;
        T *c = C + (int64_t)bz * stride_c;
        for (size_t raw_j = blockIdx.y; raw_j < tiles_n; raw_j += gridDim.y) {
            for (size_t raw_i = blockIdx.x; raw_i < tiles_m; raw_i += gridDim.x) {
                // 2D CTA tile swizzling (GROUP_M = 8): consecutive workgroups reuse A/B stripes in L2.
                const size_t pid = raw_j * tiles_m + raw_i;
                const size_t num_pid_in_group = GROUP_M * tiles_n;
                const size_t group_id = pid / num_pid_in_group;
                const size_t first_pid_m = group_id * GROUP_M;
                const size_t group_size_m =
                    (tiles_m - first_pid_m) < GROUP_M ? (tiles_m - first_pid_m) : GROUP_M;
                const size_t rem = pid - group_id * num_pid_in_group;
                const size_t ti = first_pid_m + (rem % group_size_m);
                const size_t tj = rem / group_size_m;
                const size_t i0 = ti * GEMM_BM;
                const size_t j0 = tj * GEMM_BN;
                Acc acc[GEMM_TM][GEMM_TN];
                for (int r = 0; r < GEMM_TM; ++r) {
                    for (int s = 0; s < GEMM_TN; ++s) {
                        acc[r][s] = (Acc)0;
                    }
                }
                for (size_t p0 = 0; p0 < k; p0 += GEMM_BK) {
                    // op(A)(i0 .. i0+BM, p0 .. p0+BK) -> As[p][i], reading along the contiguous dim.
                    for (size_t e = tid; e < GEMM_BM * GEMM_BK; e += GEMM_THREADS) {
                        const size_t ii = transa ? e / GEMM_BK : e % GEMM_BM;
                        const size_t kk = transa ? e % GEMM_BK : e / GEMM_BM;
                        const size_t i = i0 + ii;
                        const size_t p = p0 + kk;
                        Acc v = (Acc)0;
                        if (i < m && p < k) {
                            v = (Acc)Ty<T>::to(transa ? a[p + i * lda] : a[i + p * lda]);
                        }
                        As[kk][ii] = v;
                    }
                    // op(B)(p0 .. p0+BK, j0 .. j0+BN) -> Bs[p][j].
                    for (size_t e = tid; e < GEMM_BN * GEMM_BK; e += GEMM_THREADS) {
                        const size_t jj = transb ? e % GEMM_BN : e / GEMM_BK;
                        const size_t kk = transb ? e / GEMM_BN : e % GEMM_BK;
                        const size_t j = j0 + jj;
                        const size_t p = p0 + kk;
                        Acc v = (Acc)0;
                        if (j < n && p < k) {
                            v = (Acc)Ty<T>::to(transb ? b[j + p * ldb] : b[p + j * ldb]);
                        }
                        Bs[kk][jj] = v;
                    }
                    __syncthreads();
                    for (int kk = 0; kk < GEMM_BK; ++kk) {
                        Acc av[GEMM_TM];
                        Acc bv[GEMM_TN];
                        for (int r = 0; r < GEMM_TM; ++r) {
                            av[r] = As[kk][tx + r * (GEMM_BM / GEMM_TM)];
                        }
                        for (int s = 0; s < GEMM_TN; ++s) {
                            bv[s] = Bs[kk][ty + s * (GEMM_BN / GEMM_TN)];
                        }
                        for (int r = 0; r < GEMM_TM; ++r) {
                            for (int s = 0; s < GEMM_TN; ++s) {
                                acc[r][s] += av[r] * bv[s];
                            }
                        }
                    }
                    __syncthreads();
                }
                for (int s = 0; s < GEMM_TN; ++s) {
                    const size_t j = j0 + ty + s * (GEMM_BN / GEMM_TN);
                    if (j >= n) {
                        continue;
                    }
                    for (int r = 0; r < GEMM_TM; ++r) {
                        const size_t i = i0 + tx + r * (GEMM_BM / GEMM_TM);
                        if (i < m) {
                            c[i + j * ldc] = Ty<T>::from(acc[r][s]);
                        }
                    }
                }
            }
        }
    }
}

DEVFN float gemm_warp32_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

DEVFN double gemm_warp32_sum(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        int lo = __double2loint(v);
        int hi = __double2hiint(v);
        lo = __shfl_xor(lo, off, 32);
        hi = __shfl_xor(hi, off, 32);
        v += __hiloint2double(hi, lo);
    }
    return v;
}

// Skinny-M / Skinny-N GEMM (min(m, n) <= 8 && k >= 256):
// Wave-per-output design: 256 threads = 8 sub-warps of 32 lanes, zero LDS, zero barriers.
// - When n <= 8 (standard decode X[M,K] @ W[N,K]^T in col-major -> C[N,M] has n=M<=8):
//   each block covers 8 rows of m for one column j (grid = (ceil(m/8), n, batch)), so all 8
//   sub-warps share b[:, j] in L1 and reduce across K via 32-lane __shfl_xor (portable across
//   wave32 RDNA and wave64 CDNA).
// - When n > 8 (m <= 8): each block covers 8 cols of n for one row i (grid = (m, ceil(n/8), batch)).
template <typename T>
DEVFN void gemm_skinny_impl(const T *A, const T *B, T *C, const uint32_t transa, const uint32_t transb,
                            const size_t m, const size_t n, const size_t k, const size_t lda, const size_t ldb,
                            const size_t ldc, const int64_t stride_a, const int64_t stride_b,
                            const int64_t stride_c, const size_t batch) {
    typedef typename Ty<T>::acc Acc;
    const size_t tid = threadIdx.x;
    const size_t lane = tid & 31u;
    const size_t wid = tid >> 5; // 0..7 (8 outputs per 256-thread block)
    const bool tile_m = (n <= 8);
    const size_t m_tiles = tile_m ? ((m + 7) / 8) : m;
    const size_t n_tiles = tile_m ? n : ((n + 7) / 8);

    for (size_t bz = blockIdx.z; bz < batch; bz += gridDim.z) {
        const T *a = A + (int64_t)bz * stride_a;
        const T *b = B + (int64_t)bz * stride_b;
        T *c = C + (int64_t)bz * stride_c;
        for (size_t tj = blockIdx.y; tj < n_tiles; tj += gridDim.y) {
            const size_t j = tile_m ? tj : (tj * 8 + wid);
            for (size_t ti = blockIdx.x; ti < m_tiles; ti += gridDim.x) {
                const size_t i = tile_m ? (ti * 8 + wid) : ti;
                if (i >= m || j >= n) continue;
                Acc acc = (Acc)0;
                for (size_t p = lane; p < k; p += 32) {
                    const Acc av = (Acc)Ty<T>::to(transa ? a[p + i * lda] : a[i + p * lda]);
                    const Acc bv = (Acc)Ty<T>::to(transb ? b[j + p * ldb] : b[p + j * ldb]);
                    acc += av * bv;
                }
                acc = gemm_warp32_sum(acc);
                if (lane == 0) {
                    c[i + j * ldc] = Ty<T>::from(acc);
                }
            }
        }
    }
}

// 128B XOR bank-conflict-free LDS swizzle F16 GEMM (K1c):
// Stores F16 tiles in LDS (4 KiB total vs 8.3 KiB F32) with bijective 4-element bank group XOR
// `(col & 3) | (((col >> 2) ^ (kk & 15)) << 2)` and accumulates pairwise in F32 (rounding once
// on store). Compatible with all wave32/wave64 targets and identical `gemm_f16` ABI.
DEVFN size_t gemm_swz16(size_t kk, size_t col) {
    return (col & 3u) | (((col >> 2) ^ (kk & 15u)) << 2);
}

DEVFN void gemm_f16_xor_impl(const f16_t *A, const f16_t *B, f16_t *C, const uint32_t transa,
                              const uint32_t transb, const size_t m, const size_t n, const size_t k,
                              const size_t lda, const size_t ldb, const size_t ldc,
                              const int64_t stride_a, const int64_t stride_b, const int64_t stride_c,
                              const size_t batch) {
    __shared__ uint16_t As[GEMM_BK][GEMM_BM];
    __shared__ uint16_t Bs[GEMM_BK][GEMM_BN];
    const size_t tid = threadIdx.x;
    const size_t tx = tid % (GEMM_BM / GEMM_TM);
    const size_t ty = tid / (GEMM_BM / GEMM_TM);
    const size_t tiles_m = (m + GEMM_BM - 1) / GEMM_BM;
    const size_t tiles_n = (n + GEMM_BN - 1) / GEMM_BN;
    constexpr size_t GROUP_M = 8;
    for (size_t bz = blockIdx.z; bz < batch; bz += gridDim.z) {
        const f16_t *a = A + (int64_t)bz * stride_a;
        const f16_t *b = B + (int64_t)bz * stride_b;
        f16_t *c = C + (int64_t)bz * stride_c;
        for (size_t raw_j = blockIdx.y; raw_j < tiles_n; raw_j += gridDim.y) {
            for (size_t raw_i = blockIdx.x; raw_i < tiles_m; raw_i += gridDim.x) {
                const size_t pid = raw_j * tiles_m + raw_i;
                const size_t num_pid_in_group = GROUP_M * tiles_n;
                const size_t group_id = pid / num_pid_in_group;
                const size_t first_pid_m = group_id * GROUP_M;
                const size_t group_size_m =
                    (tiles_m - first_pid_m) < GROUP_M ? (tiles_m - first_pid_m) : GROUP_M;
                const size_t rem = pid - group_id * num_pid_in_group;
                const size_t ti = first_pid_m + (rem % group_size_m);
                const size_t tj = rem / group_size_m;
                const size_t i0 = ti * GEMM_BM;
                const size_t j0 = tj * GEMM_BN;
                float acc[GEMM_TM][GEMM_TN];
                for (int r = 0; r < GEMM_TM; ++r) {
                    for (int s = 0; s < GEMM_TN; ++s) {
                        acc[r][s] = 0.0f;
                    }
                }
                for (size_t p0 = 0; p0 < k; p0 += GEMM_BK) {
                    for (size_t e = tid; e < GEMM_BM * GEMM_BK; e += GEMM_THREADS) {
                        const size_t ii = transa ? e / GEMM_BK : e % GEMM_BM;
                        const size_t kk = transa ? e % GEMM_BK : e / GEMM_BM;
                        const size_t i = i0 + ii;
                        const size_t p = p0 + kk;
                        uint16_t v = 0;
                        if (i < m && p < k) {
                            v = (transa ? a[p + i * lda] : a[i + p * lda]).bits;
                        }
                        As[kk][gemm_swz16(kk, ii)] = v;
                    }
                    for (size_t e = tid; e < GEMM_BN * GEMM_BK; e += GEMM_THREADS) {
                        const size_t jj = transb ? e % GEMM_BN : e / GEMM_BK;
                        const size_t kk = transb ? e / GEMM_BN : e % GEMM_BK;
                        const size_t j = j0 + jj;
                        const size_t p = p0 + kk;
                        uint16_t v = 0;
                        if (j < n && p < k) {
                            v = (transb ? b[j + p * ldb] : b[p + j * ldb]).bits;
                        }
                        Bs[kk][gemm_swz16(kk, jj)] = v;
                    }
                    __syncthreads();
                    // Paired k-unroll by 2 mapping cleanly to RDNA2 v_dot2_f32_f16 / F32 FMA
                    for (int kk = 0; kk < GEMM_BK; kk += 2) {
                        float av0[GEMM_TM], av1[GEMM_TM];
                        float bv0[GEMM_TN], bv1[GEMM_TN];
                        for (int r = 0; r < GEMM_TM; ++r) {
                            const size_t ii = tx + r * (GEMM_BM / GEMM_TM);
                            av0[r] = f16_to_float(As[kk][gemm_swz16((size_t)kk, ii)]);
                            av1[r] = f16_to_float(As[kk + 1][gemm_swz16((size_t)(kk + 1), ii)]);
                        }
                        for (int s = 0; s < GEMM_TN; ++s) {
                            const size_t jj = ty + s * (GEMM_BN / GEMM_TN);
                            bv0[s] = f16_to_float(Bs[kk][gemm_swz16((size_t)kk, jj)]);
                            bv1[s] = f16_to_float(Bs[kk + 1][gemm_swz16((size_t)(kk + 1), jj)]);
                        }
                        for (int r = 0; r < GEMM_TM; ++r) {
                            for (int s = 0; s < GEMM_TN; ++s) {
                                acc[r][s] = fmaf(av0[r], bv0[s], acc[r][s]);
                                acc[r][s] = fmaf(av1[r], bv1[s], acc[r][s]);
                            }
                        }
                    }
                    __syncthreads();
                }
                for (int s = 0; s < GEMM_TN; ++s) {
                    const size_t j = j0 + ty + s * (GEMM_BN / GEMM_TN);
                    if (j >= n) {
                        continue;
                    }
                    for (int r = 0; r < GEMM_TM; ++r) {
                        const size_t i = i0 + tx + r * (GEMM_BM / GEMM_TM);
                        if (i < m) {
                            c[i + j * ldc] = Ty<f16_t>::from(acc[r][s]);
                        }
                    }
                }
            }
        }
    }
}

#define GEMM_FNS(T, SFX)                                                                                       \
    extern "C" __global__ void __launch_bounds__(GEMM_THREADS)                                                 \
        gemm_##SFX(const T *A, const T *B, T *C, const uint32_t transa, const uint32_t transb, const size_t m, \
                   const size_t n, const size_t k, const size_t lda, const size_t ldb, const size_t ldc,       \
                   const int64_t stride_a, const int64_t stride_b, const int64_t stride_c,                     \
                   const size_t batch) {                                                                       \
        gemm_impl<T>(A, B, C, transa, transb, m, n, k, lda, ldb, ldc, stride_a, stride_b, stride_c, batch);   \
    }                                                                                                          \
    CANDLE_REGISTER(gemm_##SFX)                                                                                \
    extern "C" __global__ void __launch_bounds__(256)                                                          \
        gemm_skinny_##SFX(const T *A, const T *B, T *C, const uint32_t transa, const uint32_t transb,          \
                          const size_t m, const size_t n, const size_t k, const size_t lda, const size_t ldb,  \
                          const size_t ldc, const int64_t stride_a, const int64_t stride_b,                    \
                          const int64_t stride_c, const size_t batch) {                                        \
        gemm_skinny_impl<T>(A, B, C, transa, transb, m, n, k, lda, ldb, ldc, stride_a, stride_b, stride_c,     \
                            batch);                                                                            \
    }                                                                                                          \
    CANDLE_REGISTER(gemm_skinny_##SFX)

GEMM_FNS(float, f32)
GEMM_FNS(double, f64)
GEMM_FNS(bf16_t, bf16)

extern "C" __global__ void __launch_bounds__(GEMM_THREADS)
    gemm_f16(const f16_t *A, const f16_t *B, f16_t *C, const uint32_t transa, const uint32_t transb, const size_t m,
             const size_t n, const size_t k, const size_t lda, const size_t ldb, const size_t ldc,
             const int64_t stride_a, const int64_t stride_b, const int64_t stride_c, const size_t batch) {
    gemm_f16_xor_impl(A, B, C, transa, transb, m, n, k, lda, ldb, ldc, stride_a, stride_b, stride_c, batch);
}
CANDLE_REGISTER(gemm_f16)

extern "C" __global__ void __launch_bounds__(256)
    gemm_skinny_f16(const f16_t *A, const f16_t *B, f16_t *C, const uint32_t transa, const uint32_t transb,
                    const size_t m, const size_t n, const size_t k, const size_t lda, const size_t ldb,
                    const size_t ldc, const int64_t stride_a, const int64_t stride_b, const int64_t stride_c,
                    const size_t batch) {
    gemm_skinny_impl<f16_t>(A, B, C, transa, transb, m, n, k, lda, ldb, ldc, stride_a, stride_b, stride_c, batch);
}
CANDLE_REGISTER(gemm_skinny_f16)
