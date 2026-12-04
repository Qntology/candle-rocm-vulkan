// Fused lm_head Tile Argmax + Mean-Centered Cauchy-Schwarz (CS) Guard kernels.
//
// Eliminates [M, V] logits materialization in HBM for greedy decoding (Dense F32/F16/BF16)
// and avoids full-vocab expansion / FP32 casting for quantized QMatMul sub-logits.
//
// Built from one source by:
//   * ROCm / HIP: hipcc at build time (kernels/lm_head_argmax.hip)
//   * CUDA: NVRTC at run time (accel/sources.rs -> cuda_backend/lm_head.rs, --std=c++17, no fast-math)
//   * Host emulator: plain C++20 (CANDLE_ACCEL_HOST=1)
//
// Uses only accel_common.h primitives (dynamic shared memory + AX_SYNC + portable 32-lane
// warp shuffle reductions on GPU, no standard headers on CUDA NVRTC). Deterministic tie-break
// always prefers smaller index.
#pragma once
#include "accel_common.h"

#define LM_NT         256u
#define LM_DECODE_BN  32u
#define LM_PREFILL_BM 32u
#define LM_PREFILL_BN 64u
#define LM_PREFILL_BK 32u

AX_DEV bool lm_better(float v_cand, ax_u32 i_cand, float v_curr, ax_u32 i_curr) {
    return (v_cand > v_curr) || (v_cand == v_curr && i_cand < i_curr);
}

// Unified 4 KiB shared-memory + warp-32 shuffle tree reduction for (val, idx) argmax + (xx, xm).
// Preserves the exact binary-tree pairing order of the host emulator (deterministic tie-break).
AX_DEV void lm_reduce_argmax_and_cs(
    float my_val,
    ax_u32 my_idx,
    float my_xx,
    float my_xm,
    bool check_cs,
    float *s_val,
    ax_u32 *s_idx,
    float *s_xx,
    float *s_xm
) {
    const ax_u32 tid = AX_TID;
    s_val[tid] = my_val;
    s_idx[tid] = my_idx;
    if (check_cs) {
        s_xx[tid] = my_xx;
        s_xm[tid] = my_xm;
    }
    AX_SYNC();

#if AX_HAS_WARP32_SHFL
    for (ax_u32 s = LM_NT >> 1; s >= 64u; s >>= 1) {
        if (tid < s) {
            if (lm_better(s_val[tid + s], s_idx[tid + s], s_val[tid], s_idx[tid])) {
                s_val[tid] = s_val[tid + s];
                s_idx[tid] = s_idx[tid + s];
            }
            if (check_cs) {
                s_xx[tid] += s_xx[tid + s];
                s_xm[tid] += s_xm[tid + s];
            }
        }
        AX_SYNC();
    }
    if (tid < 32u) {
        float v = s_val[tid];
        ax_u32 idx = s_idx[tid];
        if (lm_better(s_val[tid + 32u], s_idx[tid + 32u], v, idx)) {
            v = s_val[tid + 32u];
            idx = s_idx[tid + 32u];
        }
        ax_warp32_argmax(v, idx);
        if (tid == 0u) {
            s_val[0] = v;
            s_idx[0] = idx;
        }
        if (check_cs) {
            float xx = ax_warp32_sum(s_xx[tid] + s_xx[tid + 32u]);
            float xm = ax_warp32_sum(s_xm[tid] + s_xm[tid + 32u]);
            if (tid == 0u) {
                s_xx[0] = xx;
                s_xm[0] = xm;
            }
        }
    }
    AX_SYNC();
#else
    for (ax_u32 s = LM_NT >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            if (lm_better(s_val[tid + s], s_idx[tid + s], s_val[tid], s_idx[tid])) {
                s_val[tid] = s_val[tid + s];
                s_idx[tid] = s_idx[tid + s];
            }
            if (check_cs) {
                s_xx[tid] += s_xx[tid + s];
                s_xm[tid] += s_xm[tid + s];
            }
        }
        AX_SYNC();
    }
#endif
}

// ---------------------------------------------------------------------------
// Kernel 1a (Decode: M <= MAX_M <= 8, BN = 32)
// Grid: (n_tiles, 1, 1), Block: (256, 1, 1)
// Shared memory: (LM_NT * 4 + MAX_M * LM_DECODE_BN) * sizeof(float)
// ---------------------------------------------------------------------------
template <typename TX, ax_u32 MAX_M>
AX_DEV void lm_stage1_decode_impl(
    const TX *x,
    const TX *w,
    const float *bias,
    float *part_val,
    ax_u32 *part_idx,
    ax_u32 M,
    ax_u32 V_valid,
    ax_u32 K,
    ax_u32 n_tiles
) {
    const ax_u32 tile_id = AX_BID_X;
    if (tile_id >= n_tiles || M == 0u || M > MAX_M) return;

    const ax_u32 tid = AX_TID;
    const ax_u32 grp = tid >> 5;   // 0..7 (8 groups of 32 lanes)
    const ax_u32 lane = tid & 31u; // 0..31
    const ax_u32 col0 = tile_id * LM_DECODE_BN + grp * 4u;

    float acc[MAX_M][4];
    AX_UNROLL
    for (ax_u32 m = 0u; m < MAX_M; ++m) {
        acc[m][0] = 0.0f;
        acc[m][1] = 0.0f;
        acc[m][2] = 0.0f;
        acc[m][3] = 0.0f;
    }

    for (ax_u32 k = lane; k < K; k += 32u) {
        float xv[MAX_M];
        for (ax_u32 m = 0u; m < M; ++m) {
            xv[m] = ax_load(x, (ax_u64)m * (ax_u64)K + k);
        }
        AX_UNROLL
        for (ax_u32 c = 0u; c < 4u; ++c) {
            const ax_u32 n = col0 + c;
            if (n < V_valid) {
                const float wv = ax_load(w, (ax_u64)n * (ax_u64)K + k);
                for (ax_u32 m = 0u; m < M; ++m) {
                    acc[m][c] = fmaf(xv[m], wv, acc[m][c]);
                }
            }
        }
    }

    float *smem = ax_smem();
    float *col_logits = smem + LM_NT * 4u;

#if AX_HAS_WARP32_SHFL
    for (ax_u32 m = 0u; m < M; ++m) {
        AX_UNROLL
        for (ax_u32 c = 0u; c < 4u; ++c) {
            const float sum = ax_warp32_sum(acc[m][c]);
            if (lane == 0u) {
                const ax_u32 local_col = grp * 4u + c;
                const ax_u32 global_col = col0 + c;
                float v = -AX_INF;
                if (global_col < V_valid) {
                    v = sum;
                    if (bias != nullptr) {
                        v += bias[global_col];
                    }
                }
                col_logits[m * LM_DECODE_BN + local_col] = v;
            }
        }
    }
    AX_SYNC();
#else
    for (ax_u32 m = 0u; m < M; ++m) {
        AX_UNROLL
        for (ax_u32 c = 0u; c < 4u; ++c) {
            smem[tid * 4u + c] = acc[m][c];
        }
        AX_SYNC();

        for (ax_u32 s = 16u; s > 0u; s >>= 1) {
            if (lane < s) {
                const ax_u32 base = (grp * 32u + lane) * 4u;
                const ax_u32 peer = (grp * 32u + lane + s) * 4u;
                AX_UNROLL
                for (ax_u32 c = 0u; c < 4u; ++c) {
                    smem[base + c] += smem[peer + c];
                }
            }
            AX_SYNC();
        }

        if (lane == 0u) {
            AX_UNROLL
            for (ax_u32 c = 0u; c < 4u; ++c) {
                const ax_u32 local_col = grp * 4u + c;
                const ax_u32 global_col = col0 + c;
                float v = -AX_INF;
                if (global_col < V_valid) {
                    v = smem[(grp * 32u) * 4u + c];
                    if (bias != nullptr) {
                        v += bias[global_col];
                    }
                }
                col_logits[m * LM_DECODE_BN + local_col] = v;
            }
        }
        AX_SYNC();
    }
#endif

    if (tid < M) {
        float best_v = -AX_INF;
        ax_u32 best_i = 0xffffffffu;
        for (ax_u32 lc = 0u; lc < LM_DECODE_BN; ++lc) {
            const ax_u32 gc = tile_id * LM_DECODE_BN + lc;
            if (gc < V_valid) {
                const float v = col_logits[tid * LM_DECODE_BN + lc];
                if (lm_better(v, gc, best_v, best_i)) {
                    best_v = v;
                    best_i = gc;
                }
            }
        }
        part_val[(ax_u64)tid * (ax_u64)n_tiles + tile_id] = best_v;
        part_idx[(ax_u64)tid * (ax_u64)n_tiles + tile_id] = best_i;
    }
}

// ---------------------------------------------------------------------------
// Kernel 1b (Prefill / Multi-Crop: M > 8, BM = 32, BN = 64, BK = 32)
// Grid: (n_tiles_n, ceil(M / 32), 1), Block: (256, 1, 1)
// Shared memory: (32 * 32 + 64 * 32) * sizeof(float) = 12 KiB
// ---------------------------------------------------------------------------
template <typename TX>
AX_DEV void lm_stage1_prefill_impl(
    const TX *x,
    const TX *w,
    const float *bias,
    float *part_val,
    ax_u32 *part_idx,
    ax_u32 M,
    ax_u32 V_valid,
    ax_u32 K,
    ax_u32 n_tiles_n
) {
    const ax_u32 tile_n = AX_BID_X;
    const ax_u32 tile_m = AX_BID_Y;
    const ax_u32 m0 = tile_m * LM_PREFILL_BM;
    const ax_u32 n0 = tile_n * LM_PREFILL_BN;
    if (tile_n >= n_tiles_n || m0 >= M) return;

    const ax_u32 tid = AX_TID;
    const ax_u32 ty = tid >> 4;  // 0..15 (2 rows each -> 32 rows)
    const ax_u32 tx = tid & 15u; // 0..15 (4 cols each -> 64 cols)

    float *smem = ax_smem();
    float *sA = smem;                                 // [32 * 32]
    float *sB = smem + LM_PREFILL_BM * LM_PREFILL_BK; // [64 * 32]

    float acc[2][4];
    AX_UNROLL
    for (ax_u32 dr = 0u; dr < 2u; ++dr) {
        AX_UNROLL
        for (ax_u32 dc = 0u; dc < 4u; ++dc) {
            acc[dr][dc] = 0.0f;
        }
    }

    for (ax_u32 k0 = 0u; k0 < K; k0 += LM_PREFILL_BK) {
        // Load sA[32, 32]: 1024 elements / 256 threads = 4 elements per thread
        for (ax_u32 idx = tid; idx < LM_PREFILL_BM * LM_PREFILL_BK; idx += LM_NT) {
            const ax_u32 lr = idx / LM_PREFILL_BK;
            const ax_u32 lk = idx - lr * LM_PREFILL_BK;
            const ax_u32 gr = m0 + lr;
            const ax_u32 gk = k0 + lk;
            sA[idx] = (gr < M && gk < K) ? ax_load(x, (ax_u64)gr * (ax_u64)K + gk) : 0.0f;
        }
        // Load sB[64, 32]: 2048 elements / 256 threads = 8 elements per thread
        for (ax_u32 idx = tid; idx < LM_PREFILL_BN * LM_PREFILL_BK; idx += LM_NT) {
            const ax_u32 ln = idx / LM_PREFILL_BK;
            const ax_u32 lk = idx - ln * LM_PREFILL_BK;
            const ax_u32 gn = n0 + ln;
            const ax_u32 gk = k0 + lk;
            sB[idx] = (gn < V_valid && gk < K) ? ax_load(w, (ax_u64)gn * (ax_u64)K + gk) : 0.0f;
        }
        AX_SYNC();

        const ax_u32 k_lim = (k0 + LM_PREFILL_BK <= K) ? LM_PREFILL_BK : (K - k0);
        for (ax_u32 kk = 0u; kk < k_lim; ++kk) {
            const float a0 = sA[(ty * 2u + 0u) * LM_PREFILL_BK + kk];
            const float a1 = sA[(ty * 2u + 1u) * LM_PREFILL_BK + kk];
            AX_UNROLL
            for (ax_u32 dc = 0u; dc < 4u; ++dc) {
                const float bv = sB[(tx * 4u + dc) * LM_PREFILL_BK + kk];
                acc[0][dc] = fmaf(a0, bv, acc[0][dc]);
                acc[1][dc] = fmaf(a1, bv, acc[1][dc]);
            }
        }
        AX_SYNC();
    }

    // Reuse smem as sOut[32, 64] (8 KiB <= 12 KiB) for in-block row argmax.
    float *sOut = smem;
    AX_UNROLL
    for (ax_u32 dr = 0u; dr < 2u; ++dr) {
        const ax_u32 lr = ty * 2u + dr;
        AX_UNROLL
        for (ax_u32 dc = 0u; dc < 4u; ++dc) {
            const ax_u32 lc = tx * 4u + dc;
            const ax_u32 gn = n0 + lc;
            float v = -AX_INF;
            if (gn < V_valid) {
                v = acc[dr][dc];
                if (bias != nullptr) {
                    v += bias[gn];
                }
            }
            sOut[lr * LM_PREFILL_BN + lc] = v;
        }
    }
    AX_SYNC();

    if (tid < LM_PREFILL_BM) {
        const ax_u32 gr = m0 + tid;
        if (gr < M) {
            float best_v = -AX_INF;
            ax_u32 best_i = 0xffffffffu;
            for (ax_u32 lc = 0u; lc < LM_PREFILL_BN; ++lc) {
                const ax_u32 gn = n0 + lc;
                if (gn < V_valid) {
                    const float v = sOut[tid * LM_PREFILL_BN + lc];
                    if (lm_better(v, gn, best_v, best_i)) {
                        best_v = v;
                        best_i = gn;
                    }
                }
            }
            part_val[(ax_u64)gr * (ax_u64)n_tiles_n + tile_n] = best_v;
            part_idx[(ax_u64)gr * (ax_u64)n_tiles_n + tile_n] = best_i;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Stage 2 Tile Reduction + Core-ID Remap + Mean-Centered CS Guard
// Grid: (M, 1, 1), Block: (256, 1, 1), Shared memory: 4 * 256 * 4 = 4 KiB
// ---------------------------------------------------------------------------
template <typename TX>
AX_DEV void lm_stage2_reduce_cs_impl(
    const float *part_val,
    const ax_u32 *part_idx,
    const ax_u32 *core_ids,
    const TX *hidden,
    const float *mu_rest,
    float w_rest_bound,
    float b_rest_max,
    ax_u32 *out_id,
    float *out_val,
    ax_u8 *out_rescue,
    ax_u32 M,
    ax_u32 n_tiles,
    ax_u32 K,
    ax_u32 check_cs
) {
    const ax_u32 m = AX_BID_X;
    if (m >= M) return;

    float *s_val = ax_smem();
    ax_u32 *s_idx = reinterpret_cast<ax_u32 *>(s_val + LM_NT);
    float *s_xx = reinterpret_cast<float *>(s_idx + LM_NT);
    float *s_xm = s_xx + LM_NT;

    float my_v = -AX_INF;
    ax_u32 my_i = 0xffffffffu;
    const ax_u64 p_base = (ax_u64)m * (ax_u64)n_tiles;
    for (ax_u32 t = AX_TID; t < n_tiles; t += LM_NT) {
        const float v = part_val[p_base + t];
        const ax_u32 i = part_idx[p_base + t];
        if (lm_better(v, i, my_v, my_i)) {
            my_v = v;
            my_i = i;
        }
    }

    float my_xx = 0.0f;
    float my_xm = 0.0f;
    const bool do_cs = (check_cs != 0u) && (hidden != nullptr);
    if (do_cs) {
        const ax_u64 h_base = (ax_u64)m * (ax_u64)K;
        for (ax_u32 k = AX_TID; k < K; k += LM_NT) {
            const float hv = ax_load(hidden, h_base + k);
            my_xx = fmaf(hv, hv, my_xx);
            if (mu_rest != nullptr) {
                my_xm = fmaf(hv, mu_rest[k], my_xm);
            }
        }
    }

    lm_reduce_argmax_and_cs(my_v, my_i, my_xx, my_xm, do_cs, s_val, s_idx, s_xx, s_xm);

    if (AX_TID == 0u) {
        const float best_v = s_val[0];
        const ax_u32 best_local = s_idx[0];
        out_id[m] = (core_ids != nullptr) ? core_ids[best_local] : best_local;
        if (out_val != nullptr) {
            out_val[m] = best_v;
        }
        if (out_rescue != nullptr) {
            if (do_cs) {
                const float upper = fmaf(sqrtf(s_xx[0]), w_rest_bound, s_xm[0]) + b_rest_max;
                out_rescue[m] = (best_v < upper) ? 1u : 0u;
            } else {
                out_rescue[m] = 0u;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: 1-Stage Sub-Logits Argmax + Core-ID Remap + CS Guard (GGUF QMatMul)
// Grid: (M, 1, 1), Block: (256, 1, 1), Shared memory: 4 * 256 * 4 = 4 KiB
// ---------------------------------------------------------------------------
template <typename TL, typename TH>
AX_DEV void lm_logits_argmax_cs_impl(
    const TL *sub_logits,
    ax_u64 logits_row_stride,
    const ax_u32 *core_ids,
    const TH *hidden,
    const float *mu_rest,
    float w_rest_bound,
    float b_rest_max,
    ax_u32 *out_id,
    float *out_val,
    ax_u8 *out_rescue,
    ax_u32 M,
    ax_u32 V_valid,
    ax_u32 K,
    ax_u32 check_cs
) {
    const ax_u32 m = AX_BID_X;
    if (m >= M) return;

    float *s_val = ax_smem();
    ax_u32 *s_idx = reinterpret_cast<ax_u32 *>(s_val + LM_NT);
    float *s_xx = reinterpret_cast<float *>(s_idx + LM_NT);
    float *s_xm = s_xx + LM_NT;

    float my_v = -AX_INF;
    ax_u32 my_i = 0xffffffffu;
    const ax_u64 l_base = (ax_u64)m * logits_row_stride;
    for (ax_u32 j = AX_TID; j < V_valid; j += LM_NT) {
        const float v = ax_load(sub_logits, l_base + j);
        if (lm_better(v, j, my_v, my_i)) {
            my_v = v;
            my_i = j;
        }
    }

    float my_xx = 0.0f;
    float my_xm = 0.0f;
    const bool do_cs = (check_cs != 0u) && (hidden != nullptr);
    if (do_cs) {
        const ax_u64 h_base = (ax_u64)m * (ax_u64)K;
        for (ax_u32 k = AX_TID; k < K; k += LM_NT) {
            const float hv = ax_load(hidden, h_base + k);
            my_xx = fmaf(hv, hv, my_xx);
            if (mu_rest != nullptr) {
                my_xm = fmaf(hv, mu_rest[k], my_xm);
            }
        }
    }

    lm_reduce_argmax_and_cs(my_v, my_i, my_xx, my_xm, do_cs, s_val, s_idx, s_xx, s_xm);

    if (AX_TID == 0u) {
        const float best_v = s_val[0];
        const ax_u32 best_local = s_idx[0];
        out_id[m] = (core_ids != nullptr) ? core_ids[best_local] : best_local;
        if (out_val != nullptr) {
            out_val[m] = best_v;
        }
        if (out_rescue != nullptr) {
            if (do_cs) {
                const float upper = fmaf(sqrtf(s_xx[0]), w_rest_bound, s_xm[0]) + b_rest_max;
                out_rescue[m] = (best_v < upper) ? 1u : 0u;
            } else {
                out_rescue[m] = 0u;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 3b: Graph-Safe GPU Conditional REST Rescue (0 HBM reads when mask == 0)
// Grid: (M, 1, 1), Block: (256, 1, 1), Shared memory: 2 * 256 * 4 = 2 KiB
// ---------------------------------------------------------------------------
// Always queued in the stream/CUDA/HIP graph after Stage-2; on >= 95% of decode
// steps `d_rescue_mask[m] == 0u` returns immediately without touching `w_rest`.
// When `d_rescue_mask[m] != 0u`, evaluates `w_rest` on-device and updates
// `io_id[m]` and `io_val[m]` if a REST row beats the CORE winner (tie -> smaller ID).
template <typename TX>
AX_DEV void lm_rest_conditional_rescue_impl(
    const TX *hidden,
    const TX *w_rest,
    const float *b_rest,
    const ax_u32 *rest_ids,
    const ax_u8 *d_rescue_mask,
    ax_u32 *io_id,
    float *io_val,
    ax_u32 M,
    ax_u32 V_rest,
    ax_u32 K
) {
    const ax_u32 m = AX_BID_X;
    if (m >= M) return;
    if (d_rescue_mask[m] == 0u) return;

    const ax_u32 tid = AX_TID;
    const ax_u32 wid = tid >> 5;
    const ax_u32 lane = tid & 31u;
    constexpr ax_u32 NWARPS = LM_NT >> 5;
    const ax_u64 h_base = (ax_u64)m * (ax_u64)K;

    float best_v = -AX_INF;
    ax_u32 best_i = 0xffffffffu;

    // Each warp evaluates rows r = wid, wid + NWARPS, ... cooperatively over K.
    for (ax_u32 r = wid; r < V_rest; r += NWARPS) {
        const ax_u64 w_base = (ax_u64)r * (ax_u64)K;
        float dot = 0.0f;
        for (ax_u32 k = lane; k < K; k += 32u) {
            dot = fmaf(ax_load(hidden, h_base + k), ax_load(w_rest, w_base + k), dot);
        }
#if AX_HAS_WARP32_SHFL
        dot = ax_warp32_sum(dot);
#else
        float *s_tmp = ax_smem() + LM_NT * 2u;
        s_tmp[tid] = dot;
        AX_SYNC();
        for (ax_u32 s = 16u; s > 0u; s >>= 1u) {
            if (lane < s) s_tmp[tid] += s_tmp[tid + s];
            AX_SYNC();
        }
        dot = s_tmp[wid * 32u];
        AX_SYNC();
#endif
        if (lane == 0u) {
            if (b_rest != nullptr) dot += b_rest[r];
            const ax_u32 gid = (rest_ids != nullptr) ? rest_ids[r] : r;
            if (lm_better(dot, gid, best_v, best_i)) {
                best_v = dot;
                best_i = gid;
            }
        }
    }

    float *s_val = ax_smem();
    ax_u32 *s_idx = reinterpret_cast<ax_u32 *>(s_val + LM_NT);
    if (lane == 0u) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    AX_SYNC();

    if (tid == 0u) {
        float rv = s_val[0];
        ax_u32 ri = s_idx[0];
        for (ax_u32 w = 1u; w < NWARPS; ++w) {
            if (lm_better(s_val[w], s_idx[w], rv, ri)) {
                rv = s_val[w];
                ri = s_idx[w];
            }
        }
        const float cv = io_val[m];
        const ax_u32 ci = io_id[m];
        if (lm_better(rv, ri, cv, ci)) {
            io_val[m] = rv;
            io_id[m] = ri;
        }
    }
}

// ---------------------------------------------------------------------------
// PR 1: 0-Byte Domain Bank Top-2 + Parallel Chan-Welford + CS Guard
// Grid/Block/Shared:
//   - Stage 1: Grid (ceil(V/32), ceil(M/4), 1), Block (256,1,1), Smem (128+256)*4 = 1.5 KiB
//   - Stage 2 / Logits: Grid (M,1,1), Block (256,1,1), Smem 9*256*4 = 9 KiB
//   - Output packed: [M, 7] u32 = [i1, f2u(v1), i2, f2u(v2), f2u(mean), f2u(sd), rescue_cold]
// ---------------------------------------------------------------------------
struct BankTop2Stats {
    float  v1; ax_u32 i1;
    float  v2; ax_u32 i2;
    float  mean; float m2; float cnt;
};

AX_DEV BankTop2Stats bank_empty_stats() {
    BankTop2Stats s = { -AX_INF, 0xffffffffu, -AX_INF, 0xffffffffu, 0.0f, 0.0f, 0.0f };
    return s;
}

AX_DEV void bank_push_one(BankTop2Stats &s, float val, ax_u32 idx) {
    if (lm_better(val, idx, s.v1, s.i1)) {
        s.v2 = s.v1; s.i2 = s.i1;
        s.v1 = val;  s.i1 = idx;
    } else if (idx != s.i1 && lm_better(val, idx, s.v2, s.i2)) {
        s.v2 = val;  s.i2 = idx;
    }
    const float n1 = s.cnt + 1.0f;
    const float delta = val - s.mean;
    s.mean += delta / n1;
    s.m2   += delta * (val - s.mean);
    s.cnt   = n1;
}

AX_DEV BankTop2Stats bank_merge(const BankTop2Stats &a, const BankTop2Stats &b) {
    if (b.cnt <= 0.0f) return a;
    if (a.cnt <= 0.0f) return b;
    BankTop2Stats o;
    if (lm_better(a.v1, a.i1, b.v1, b.i1)) {
        o.v1 = a.v1; o.i1 = a.i1;
        if (lm_better(a.v2, a.i2, b.v1, b.i1)) { o.v2 = a.v2; o.i2 = a.i2; }
        else                                   { o.v2 = b.v1; o.i2 = b.i1; }
    } else {
        o.v1 = b.v1; o.i1 = b.i1;
        if (lm_better(b.v2, b.i2, a.v1, a.i1)) { o.v2 = b.v2; o.i2 = b.i2; }
        else                                   { o.v2 = a.v1; o.i2 = a.i1; }
    }
    const float tot = a.cnt + b.cnt;
    const float delta = b.mean - a.mean;
    o.mean = a.mean + delta * (b.cnt / tot);
    o.m2   = a.m2 + b.m2 + (delta * delta) * (a.cnt * b.cnt / tot);
    o.cnt  = tot;
    return o;
}

template <typename TX>
AX_DEV void lm_bank_top2_stage1_impl(
    const TX *x,
    const TX *w,
    const float *bias,
    ax_u32 *part_stats,
    ax_u32 M,
    ax_u32 V_valid,
    ax_u32 K,
    ax_u32 n_tiles
) {
    const ax_u32 tile = AX_BID_X;
    const ax_u32 r0 = AX_BID_Y * 4u;
    if (tile >= n_tiles || r0 >= M) return;

    const ax_u32 tid = AX_TID;
    const ax_u32 wid = tid >> 5;
    const ax_u32 lane = tid & 31u;
    const ax_u32 rm = ((M - r0) < 4u) ? (M - r0) : 4u;
    const ax_u32 col0 = tile * LM_DECODE_BN;

    float *tile_val = ax_smem(); // [4 * 32 = 128]
#if !AX_HAS_WARP32_SHFL
    float *red = tile_val + 128u; // [256]
#endif

    for (ax_u32 pass = 0u; pass < 4u; ++pass) {
        const ax_u32 lc = pass * 8u + wid;
        const ax_u32 col = col0 + lc;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (col < V_valid) {
            const ax_u64 wb = (ax_u64)col * (ax_u64)K;
            const ax_u64 xb0 = (ax_u64)r0 * (ax_u64)K;
            for (ax_u32 kk = lane; kk < K; kk += 32u) {
                const float wv = ax_load(w, wb + kk);
                acc[0] = fmaf(ax_load(x, xb0 + kk), wv, acc[0]);
                if (rm > 1u) acc[1] = fmaf(ax_load(x, xb0 + (ax_u64)K + kk), wv, acc[1]);
                if (rm > 2u) acc[2] = fmaf(ax_load(x, xb0 + (ax_u64)2u * K + kk), wv, acc[2]);
                if (rm > 3u) acc[3] = fmaf(ax_load(x, xb0 + (ax_u64)3u * K + kk), wv, acc[3]);
            }
        }
        const float bv = (bias != nullptr && col < V_valid) ? bias[col] : 0.0f;
        for (ax_u32 rr = 0u; rr < rm; ++rr) {
#if AX_HAS_WARP32_SHFL
            const float sum = ax_warp32_sum(acc[rr]);
#else
            red[tid] = acc[rr];
            AX_SYNC();
            for (ax_u32 s = 16u; s > 0u; s >>= 1u) {
                if (lane < s) red[tid] += red[tid + s];
                AX_SYNC();
            }
            const float sum = red[wid * 32u];
            AX_SYNC();
#endif
            if (lane == 0u) {
                tile_val[rr * 32u + lc] = (col < V_valid) ? (sum + bv) : -AX_INF;
            }
        }
    }
    AX_SYNC();

    if (tid < rm) {
        BankTop2Stats st = bank_empty_stats();
        const ax_u32 row_off = tid * 32u;
        for (ax_u32 c = 0u; c < 32u; ++c) {
            const ax_u32 gi = col0 + c;
            if (gi < V_valid) {
                bank_push_one(st, tile_val[row_off + c], gi);
            }
        }
        const ax_u64 out_off = ((ax_u64)(r0 + tid) * (ax_u64)n_tiles + (ax_u64)tile) * 7u;
        part_stats[out_off + 0u] = ax_f2u(st.v1);
        part_stats[out_off + 1u] = st.i1;
        part_stats[out_off + 2u] = ax_f2u(st.v2);
        part_stats[out_off + 3u] = st.i2;
        part_stats[out_off + 4u] = ax_f2u(st.mean);
        part_stats[out_off + 5u] = ax_f2u(st.m2);
        part_stats[out_off + 6u] = ax_f2u(st.cnt);
    }
}

AX_DEV void lm_bank_top2_reduce_and_pack(
    BankTop2Stats my_st,
    float my_xx,
    float my_xm,
    bool do_cs,
    ax_u32 guard_top2,
    const ax_u32 *core_ids,
    ax_u32 V_valid,
    float w_rest_bound,
    float b_rest_max,
    ax_u32 *out_row
) {
    const ax_u32 tid = AX_TID;
    float *smem = ax_smem(); // 9 * 256 * 4 = 9216 B (9 KiB)
    float  *s_v1   = smem;
    ax_u32 *s_i1   = reinterpret_cast<ax_u32 *>(smem + LM_NT);
    float  *s_v2   = smem + LM_NT * 2u;
    ax_u32 *s_i2   = reinterpret_cast<ax_u32 *>(smem + LM_NT * 3u);
    float  *s_mean = smem + LM_NT * 4u;
    float  *s_m2   = smem + LM_NT * 5u;
    float  *s_cnt  = smem + LM_NT * 6u;
    float  *s_xx   = smem + LM_NT * 7u;
    float  *s_xm   = smem + LM_NT * 8u;

    s_v1[tid]   = my_st.v1;
    s_i1[tid]   = my_st.i1;
    s_v2[tid]   = my_st.v2;
    s_i2[tid]   = my_st.i2;
    s_mean[tid] = my_st.mean;
    s_m2[tid]   = my_st.m2;
    s_cnt[tid]  = my_st.cnt;
    s_xx[tid]   = my_xx;
    s_xm[tid]   = my_xm;
    AX_SYNC();

    for (ax_u32 s = LM_NT >> 1; s > 0u; s >>= 1u) {
        if (tid < s) {
            BankTop2Stats a = { s_v1[tid], s_i1[tid], s_v2[tid], s_i2[tid], s_mean[tid], s_m2[tid], s_cnt[tid] };
            BankTop2Stats b = { s_v1[tid + s], s_i1[tid + s], s_v2[tid + s], s_i2[tid + s], s_mean[tid + s], s_m2[tid + s], s_cnt[tid + s] };
            BankTop2Stats m = bank_merge(a, b);
            s_v1[tid]   = m.v1;
            s_i1[tid]   = m.i1;
            s_v2[tid]   = m.v2;
            s_i2[tid]   = m.i2;
            s_mean[tid] = m.mean;
            s_m2[tid]   = m.m2;
            s_cnt[tid]  = m.cnt;
            if (do_cs) {
                s_xx[tid] += s_xx[tid + s];
                s_xm[tid] += s_xm[tid + s];
            }
        }
        AX_SYNC();
    }

    if (tid == 0u) {
        const ax_u32 raw_i1 = s_i1[0];
        const ax_u32 raw_i2 = s_i2[0];
        const ax_u32 i1 = (core_ids != nullptr && raw_i1 < V_valid) ? core_ids[raw_i1] : raw_i1;
        const ax_u32 i2 = (core_ids != nullptr && raw_i2 < V_valid) ? core_ids[raw_i2] : raw_i2;
        const float v1 = s_v1[0];
        const float v2 = s_v2[0];
        const float mean = (s_cnt[0] > 0.0f) ? s_mean[0] : 0.0f;
        const float sd = (s_cnt[0] > 0.0f) ? sqrtf(fmaxf(s_m2[0] / s_cnt[0], 0.0f)) : 0.0f;
        ax_u32 rescue = 0u;
        if (do_cs && s_cnt[0] > 0.0f) {
            const float upper = fmaf(sqrtf(s_xx[0]), w_rest_bound, s_xm[0]) + b_rest_max;
            const float cmp_v = (guard_top2 != 0u && s_cnt[0] >= 2.0f) ? v2 : v1;
            rescue = (cmp_v < upper) ? 1u : 0u;
        }
        out_row[0] = i1;
        out_row[1] = ax_f2u(v1);
        out_row[2] = i2;
        out_row[3] = ax_f2u(v2);
        out_row[4] = ax_f2u(mean);
        out_row[5] = ax_f2u(sd);
        out_row[6] = rescue;
    }
}

template <typename TX>
AX_DEV void lm_bank_top2_stage2_cs_impl(
    const ax_u32 *part_stats,
    const ax_u32 *core_ids,
    const TX *hidden,
    const float *mu_rest,
    float w_rest_bound,
    float b_rest_max,
    ax_u32 *out_packed,
    ax_u32 M,
    ax_u32 n_tiles,
    ax_u32 V_valid,
    ax_u32 K,
    ax_u32 check_cs,
    ax_u32 guard_top2
) {
    const ax_u32 m = AX_BID_X;
    if (m >= M) return;

    const ax_u32 tid = AX_TID;
    BankTop2Stats my_st = bank_empty_stats();
    const ax_u64 row_base = (ax_u64)m * (ax_u64)n_tiles;
    for (ax_u32 t = tid; t < n_tiles; t += LM_NT) {
        const ax_u64 off = (row_base + (ax_u64)t) * 7u;
        BankTop2Stats tile_st = {
            ax_u2f(part_stats[off + 0u]),
            part_stats[off + 1u],
            ax_u2f(part_stats[off + 2u]),
            part_stats[off + 3u],
            ax_u2f(part_stats[off + 4u]),
            ax_u2f(part_stats[off + 5u]),
            ax_u2f(part_stats[off + 6u])
        };
        my_st = bank_merge(my_st, tile_st);
    }

    float my_xx = 0.0f;
    float my_xm = 0.0f;
    const bool do_cs = (check_cs != 0u) && (hidden != nullptr);
    if (do_cs) {
        const ax_u64 h_base = (ax_u64)m * (ax_u64)K;
        for (ax_u32 k = tid; k < K; k += LM_NT) {
            const float hv = ax_load(hidden, h_base + k);
            my_xx = fmaf(hv, hv, my_xx);
            if (mu_rest != nullptr) {
                my_xm = fmaf(hv, mu_rest[k], my_xm);
            }
        }
    }

    lm_bank_top2_reduce_and_pack(
        my_st, my_xx, my_xm, do_cs, guard_top2,
        core_ids, V_valid, w_rest_bound, b_rest_max,
        out_packed + (ax_u64)m * 7u
    );
}

template <typename TL, typename TH>
AX_DEV void lm_bank_top2_cs_logits_impl(
    const TL *sub_logits,
    ax_u64 logits_row_stride,
    const ax_u32 *core_ids,
    const TH *hidden,
    const float *mu_rest,
    float w_rest_bound,
    float b_rest_max,
    ax_u32 *out_packed,
    ax_u32 M,
    ax_u32 V_valid,
    ax_u32 K,
    ax_u32 check_cs,
    ax_u32 guard_top2
) {
    const ax_u32 m = AX_BID_X;
    if (m >= M) return;

    const ax_u32 tid = AX_TID;
    BankTop2Stats my_st = bank_empty_stats();
    const ax_u64 l_base = (ax_u64)m * logits_row_stride;
    for (ax_u32 j = tid; j < V_valid; j += LM_NT) {
        const float v = ax_load(sub_logits, l_base + j);
        bank_push_one(my_st, v, j);
    }

    float my_xx = 0.0f;
    float my_xm = 0.0f;
    const bool do_cs = (check_cs != 0u) && (hidden != nullptr);
    if (do_cs) {
        const ax_u64 h_base = (ax_u64)m * (ax_u64)K;
        for (ax_u32 k = tid; k < K; k += LM_NT) {
            const float hv = ax_load(hidden, h_base + k);
            my_xx = fmaf(hv, hv, my_xx);
            if (mu_rest != nullptr) {
                my_xm = fmaf(hv, mu_rest[k], my_xm);
            }
        }
    }

    lm_bank_top2_reduce_and_pack(
        my_st, my_xx, my_xm, do_cs, guard_top2,
        core_ids, V_valid, w_rest_bound, b_rest_max,
        out_packed + (ax_u64)m * 7u
    );
}

#define LM_HEAD_DENSE_INSTANTIATE(SFX, TX) \
AX_KERNEL void AX_BOUNDS(LM_NT) lm_stage1_decode1_##SFX( \
    const TX *x, const TX *w, const float *bias, \
    float *part_val, ax_u32 *part_idx, \
    ax_u32 M, ax_u32 V_valid, ax_u32 K, ax_u32 n_tiles) { \
    lm_stage1_decode_impl<TX, 1u>(x, w, bias, part_val, part_idx, M, V_valid, K, n_tiles); \
} \
AX_KERNEL void AX_BOUNDS(LM_NT) lm_stage1_decode8_##SFX( \
    const TX *x, const TX *w, const float *bias, \
    float *part_val, ax_u32 *part_idx, \
    ax_u32 M, ax_u32 V_valid, ax_u32 K, ax_u32 n_tiles) { \
    lm_stage1_decode_impl<TX, 8u>(x, w, bias, part_val, part_idx, M, V_valid, K, n_tiles); \
} \
AX_KERNEL void AX_BOUNDS(LM_NT) lm_stage1_prefill_##SFX( \
    const TX *x, const TX *w, const float *bias, \
    float *part_val, ax_u32 *part_idx, \
    ax_u32 M, ax_u32 V_valid, ax_u32 K, ax_u32 n_tiles_n) { \
    lm_stage1_prefill_impl<TX>(x, w, bias, part_val, part_idx, M, V_valid, K, n_tiles_n); \
} \
AX_KERNEL void AX_BOUNDS(LM_NT) lm_stage2_reduce_cs_##SFX( \
    const float *part_val, const ax_u32 *part_idx, const ax_u32 *core_ids, \
    const TX *hidden, const float *mu_rest, float w_rest_bound, float b_rest_max, \
    ax_u32 *out_id, float *out_val, ax_u8 *out_rescue, \
    ax_u32 M, ax_u32 n_tiles, ax_u32 K, ax_u32 check_cs) { \
    lm_stage2_reduce_cs_impl<TX>(part_val, part_idx, core_ids, hidden, mu_rest, \
        w_rest_bound, b_rest_max, out_id, out_val, out_rescue, M, n_tiles, K, check_cs); \
} \
AX_KERNEL void AX_BOUNDS(LM_NT) lm_rest_conditional_rescue_##SFX( \
    const TX *hidden, const TX *w_rest, const float *b_rest, const ax_u32 *rest_ids, \
    const ax_u8 *d_rescue_mask, ax_u32 *io_id, float *io_val, \
    ax_u32 M, ax_u32 V_rest, ax_u32 K) { \
    lm_rest_conditional_rescue_impl<TX>(hidden, w_rest, b_rest, rest_ids, d_rescue_mask, \
        io_id, io_val, M, V_rest, K); \
} \
AX_KERNEL void AX_BOUNDS(LM_NT) lm_bank_top2_stage1_##SFX( \
    const TX *x, const TX *w, const float *bias, ax_u32 *part_stats, \
    ax_u32 M, ax_u32 V_valid, ax_u32 K, ax_u32 n_tiles) { \
    lm_bank_top2_stage1_impl<TX>(x, w, bias, part_stats, M, V_valid, K, n_tiles); \
} \
AX_KERNEL void AX_BOUNDS(LM_NT) lm_bank_top2_stage2_cs_##SFX( \
    const ax_u32 *part_stats, const ax_u32 *core_ids, const TX *hidden, \
    const float *mu_rest, float w_rest_bound, float b_rest_max, ax_u32 *out_packed, \
    ax_u32 M, ax_u32 n_tiles, ax_u32 V_valid, ax_u32 K, ax_u32 check_cs, ax_u32 guard_top2) { \
    lm_bank_top2_stage2_cs_impl<TX>(part_stats, core_ids, hidden, mu_rest, \
        w_rest_bound, b_rest_max, out_packed, M, n_tiles, V_valid, K, check_cs, guard_top2); \
}

#define LM_HEAD_LOGITS_INSTANTIATE(LSFX, TL, HSFX, TH) \
AX_KERNEL void AX_BOUNDS(LM_NT) lm_logits_argmax_cs_##LSFX##_##HSFX( \
    const TL *sub_logits, ax_u64 logits_row_stride, const ax_u32 *core_ids, \
    const TH *hidden, const float *mu_rest, float w_rest_bound, float b_rest_max, \
    ax_u32 *out_id, float *out_val, ax_u8 *out_rescue, \
    ax_u32 M, ax_u32 V_valid, ax_u32 K, ax_u32 check_cs) { \
    lm_logits_argmax_cs_impl<TL, TH>(sub_logits, logits_row_stride, core_ids, hidden, mu_rest, \
        w_rest_bound, b_rest_max, out_id, out_val, out_rescue, M, V_valid, K, check_cs); \
} \
AX_KERNEL void AX_BOUNDS(LM_NT) lm_bank_top2_cs_logits_##LSFX##_##HSFX( \
    const TL *sub_logits, ax_u64 logits_row_stride, const ax_u32 *core_ids, \
    const TH *hidden, const float *mu_rest, float w_rest_bound, float b_rest_max, \
    ax_u32 *out_packed, ax_u32 M, ax_u32 V_valid, ax_u32 K, ax_u32 check_cs, ax_u32 guard_top2) { \
    lm_bank_top2_cs_logits_impl<TL, TH>(sub_logits, logits_row_stride, core_ids, hidden, mu_rest, \
        w_rest_bound, b_rest_max, out_packed, M, V_valid, K, check_cs, guard_top2); \
}
