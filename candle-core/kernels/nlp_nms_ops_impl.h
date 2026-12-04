// Portable NLP-NMS kernels shared by ROCm (hipcc), CUDA (NVRTC), and Host C++20 emulator.
// - PR 2: Bidirectional symmetric zero-padded multi-scale DWConv1D (k=3, d=1,2,4) + local gate + SiLU + residual + F32 RMSNorm.
// - PR 3: GGML BlockQ8_0 direct decode + SIF + stem sigmoid gate CSR segment pooling + conditional OOV hash residual,
//         plus Direction A frozen backbone hidden segment pooling with prompt prefix skip.
#pragma once
#include "accel_common.h"

#define NLP_NT       128u
#define NLP_MAX_CPT  8u
#define NLP_Q8_BYTES 34u

AX_DEV float nlp_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

AX_DEV float nlp_silu(float x) {
    return x / (1.0f + expf(-x));
}

AX_DEV float nlp_q8_0_elem(const ax_u8 *wq, ax_u32 vocab_id, ax_u32 c, ax_u32 nb) {
    const ax_u8 *blk = wq + ((ax_u64)vocab_id * (ax_u64)nb + (ax_u64)(c >> 5)) * NLP_Q8_BYTES;
    const float d = ax_h2f((ax_u16)blk[0] | ((ax_u16)blk[1] << 8));
    return d * (float)(reinterpret_cast<const signed char *>(blk + 2)[c & 31u]);
}

// ---------------------------------------------------------------------------
// PR 2: Bidirectional symmetric zero-padded multi-scale DWConv1D + F32 RMSNorm
// Grid: (B * W, 1, 1), Block: (128, 1, 1), Shared memory: 128 * 4 = 512 B
// ---------------------------------------------------------------------------
template <typename TX>
AX_DEV void nlp_bidir_dwconv1d_norm_impl(
    const TX *x,
    const ax_u32 *word_lens,
    const float *dw_weight,
    const float *dw_bias,
    const float *local_gate,
    const float *rms_weight,
    float *y_out,
    ax_u32 B,
    ax_u32 W,
    ax_u32 D,
    float eps
) {
    const ax_u64 bw = (ax_u64)AX_BID_X;
    const ax_u64 total_bw = (ax_u64)B * (ax_u64)W;
    if (bw >= total_bw || D == 0u || D > NLP_NT * NLP_MAX_CPT) return;

    const ax_u32 tid = AX_TID;
    const ax_u32 b = (ax_u32)(bw / (ax_u64)W);
    const ax_u32 w = (ax_u32)(bw - (ax_u64)b * (ax_u64)W);
    const ax_u32 Lb = (word_lens != nullptr) ? word_lens[b] : W;
    const ax_u32 L = (Lb < W) ? Lb : W;
    const ax_u64 row_off = bw * (ax_u64)D;

    if (w >= L) {
        for (ax_u32 c = tid; c < D; c += NLP_NT) {
            y_out[row_off + c] = 0.0f;
        }
        return;
    }

    float *smem = ax_smem();
    float r_reg[NLP_MAX_CPT];
    float sq_sum = 0.0f;
    const ax_u64 b_base = (ax_u64)b * (ax_u64)W * (ax_u64)D;
    const int dilations[3] = {1, 2, 4};

    ax_u32 slot = 0u;
    for (ax_u32 c = tid; c < D; c += NLP_NT, ++slot) {
        const float xc = ax_load(x, row_off + c);
        float acc = (dw_bias != nullptr) ? dw_bias[c] : 0.0f;
        AX_UNROLL
        for (int s = 0; s < 3; ++s) {
            const int dil = dilations[s];
            const ax_u32 wb = (ax_u32)(s * 3) * D + c;
            const int tl = (int)w - dil;
            const int tr = (int)w + dil;
            const float xl = (tl >= 0) ? ax_load(x, b_base + (ax_u64)tl * (ax_u64)D + c) : 0.0f;
            const float xr = (tr < (int)L) ? ax_load(x, b_base + (ax_u64)tr * (ax_u64)D + c) : 0.0f;
            acc += dw_weight[wb] * xl + dw_weight[wb + D] * xc + dw_weight[wb + 2u * D] * xr;
        }
        const float g = (local_gate != nullptr) ? nlp_sigmoid(local_gate[c]) : 1.0f;
        const float r = xc + g * nlp_silu(acc);
        r_reg[slot] = r;
        sq_sum += r * r;
    }

    const float tot_sq = ax_block_sum<NLP_NT>(sq_sum, smem);
    const float inv_rms = 1.0f / sqrtf(tot_sq / (float)D + eps);
    slot = 0u;
    for (ax_u32 c = tid; c < D; c += NLP_NT, ++slot) {
        const float rw = (rms_weight != nullptr) ? rms_weight[c] : 1.0f;
        y_out[row_off + c] = (r_reg[slot] * inv_rms) * rw;
    }
}

// ---------------------------------------------------------------------------
// PR 3a: GGML BlockQ8_0 direct decode + SIF + stem sigmoid gate CSR pool + OOV residual
// Grid: (B * W, 1, 1), Block: (128, 1, 1), Shared memory: 128 * 4 = 512 B
// ---------------------------------------------------------------------------
AX_DEV void nlp_q8_sif_segpool_impl(
    const ax_u8 *vocab_q8,
    const ax_u32 *sub_ids,
    const ax_u32 *word_ptr,
    const float *sif_weights,
    const float *subword_gate,
    const float *word_feats,      // [B * W, 2] = (oov_frac, tag_density) or nullptr
    const float *oov_vec,         // [B * W, D] or nullptr
    const float *oov_char_scale,  // [D] or nullptr
    float beta0,
    float beta1,
    float beta2,
    float beta3,
    float *y_out,
    ax_u32 B,
    ax_u32 W,
    ax_u32 D,
    ax_u32 V,
    ax_u32 has_oov
) {
    const ax_u64 bw = (ax_u64)AX_BID_X;
    const ax_u64 total_bw = (ax_u64)B * (ax_u64)W;
    if (bw >= total_bw || D == 0u || (D & 31u) != 0u || D > NLP_NT * NLP_MAX_CPT) return;

    const ax_u32 tid = AX_TID;
    const ax_u32 start = word_ptr[bw];
    const ax_u32 end = word_ptr[bw + 1u];
    const ax_u64 row_off = bw * (ax_u64)D;
    if (start >= end) {
        for (ax_u32 c = tid; c < D; c += NLP_NT) {
            y_out[row_off + c] = 0.0f;
        }
        return;
    }
    const ax_u32 nb = D >> 5;
    float *smem = ax_smem();

    float acc_reg[NLP_MAX_CPT];
    for (ax_u32 s = 0u; s < NLP_MAX_CPT; ++s) acc_reg[s] = 0.0f;
    float weight_sum = 0.0f;

    for (ax_u32 p = start; p < end; ++p) {
        const ax_u32 vid = sub_ids[p];
        const float sif = (sif_weights != nullptr && vid < V) ? sif_weights[vid] : 1.0f;
        float v_slot[NLP_MAX_CPT];
        float gdot = 0.0f;
        ax_u32 slot = 0u;
        for (ax_u32 c = tid; c < D; c += NLP_NT, ++slot) {
            const float val = (vid < V) ? nlp_q8_0_elem(vocab_q8, vid, c, nb) : 0.0f;
            v_slot[slot] = val;
            if (subword_gate != nullptr) {
                gdot = fmaf(val, subword_gate[c], gdot);
            }
        }
        float alpha = 1.0f;
        if (subword_gate != nullptr) {
            alpha = nlp_sigmoid(ax_block_sum<NLP_NT>(gdot, smem));
        }
        const float w_sub = sif * alpha;
        weight_sum += w_sub;
        slot = 0u;
        for (ax_u32 c = tid; c < D; c += NLP_NT, ++slot) {
            acc_reg[slot] = fmaf(w_sub, v_slot[slot], acc_reg[slot]);
        }
    }

    const float inv_w = (weight_sum > 1e-6f) ? (1.0f / weight_sum) : 0.0f;
    float sq_static = 0.0f;
    ax_u32 slot = 0u;
    for (ax_u32 c = tid; c < D; c += NLP_NT, ++slot) {
        const float vs = acc_reg[slot] * inv_w;
        acc_reg[slot] = vs;
        sq_static = fmaf(vs, vs, sq_static);
    }

    float og = 0.0f;
    if (has_oov != 0u && oov_vec != nullptr) {
        const float tot_sq = ax_block_sum<NLP_NT>(sq_static, smem);
        const float static_norm = sqrtf(tot_sq);
        const float oov_frac = (word_feats != nullptr) ? word_feats[bw * 2u] : 0.0f;
        const float tag_dens = (word_feats != nullptr) ? word_feats[bw * 2u + 1u] : 0.0f;
        og = nlp_sigmoid(beta0 * oov_frac + beta1 * tag_dens + beta2 * static_norm + beta3);
    }

    const ax_u64 row_off_keep = row_off;
    slot = 0u;
    for (ax_u32 c = tid; c < D; c += NLP_NT, ++slot) {
        float out_v = acc_reg[slot];
        if (has_oov != 0u && oov_vec != nullptr) {
            const float cs = (oov_char_scale != nullptr) ? oov_char_scale[c] : 1.0f;
            out_v = fmaf(og * cs, oov_vec[row_off_keep + c], out_v);
        }
        y_out[row_off_keep + c] = out_v;
    }
}

// ---------------------------------------------------------------------------
// PR 3b: Direction A frozen backbone hidden [B, S, D] -> word [B, W, D]
// Skips prompt prefix tokens (`prefix_len`) and applies stem sigmoid gate CSR pool.
// Grid: (B * W, 1, 1), Block: (128, 1, 1), Shared memory: 128 * 4 = 512 B
// ---------------------------------------------------------------------------
template <typename TX>
AX_DEV void nlp_hidden_segpool_gate_impl(
    const TX *hidden,
    const ax_u32 *word_ptr,
    const float *subword_gate,
    float *y_out,
    ax_u32 B,
    ax_u32 W,
    ax_u32 S,
    ax_u32 D,
    ax_u32 prefix_len
) {
    const ax_u64 bw = (ax_u64)AX_BID_X;
    const ax_u64 total_bw = (ax_u64)B * (ax_u64)W;
    if (bw >= total_bw || D == 0u || D > NLP_NT * NLP_MAX_CPT) return;

    const ax_u32 tid = AX_TID;
    const ax_u32 b = (ax_u32)(bw / (ax_u64)W);
    const ax_u32 start = word_ptr[bw];
    const ax_u32 end = word_ptr[bw + 1u];
    const ax_u64 b_base = (ax_u64)b * (ax_u64)S * (ax_u64)D;
    float *smem = ax_smem();

    float acc_reg[NLP_MAX_CPT];
    for (ax_u32 s = 0u; s < NLP_MAX_CPT; ++s) acc_reg[s] = 0.0f;
    float weight_sum = 0.0f;

    for (ax_u32 p = start; p < end; ++p) {
        const ax_u32 tok = prefix_len + p;
        if (tok >= S) continue;
        const ax_u64 tok_off = b_base + (ax_u64)tok * (ax_u64)D;
        float v_slot[NLP_MAX_CPT];
        float gdot = 0.0f;
        ax_u32 slot = 0u;
        for (ax_u32 c = tid; c < D; c += NLP_NT, ++slot) {
            const float val = ax_load(hidden, tok_off + c);
            v_slot[slot] = val;
            if (subword_gate != nullptr) {
                gdot = fmaf(val, subword_gate[c], gdot);
            }
        }
        float alpha = 1.0f;
        if (subword_gate != nullptr) {
            alpha = nlp_sigmoid(ax_block_sum<NLP_NT>(gdot, smem));
        }
        weight_sum += alpha;
        slot = 0u;
        for (ax_u32 c = tid; c < D; c += NLP_NT, ++slot) {
            acc_reg[slot] = fmaf(alpha, v_slot[slot], acc_reg[slot]);
        }
    }

    const float inv_w = (weight_sum > 1e-6f) ? (1.0f / weight_sum) : 0.0f;
    const ax_u64 row_off = bw * (ax_u64)D;
    ax_u32 slot = 0u;
    for (ax_u32 c = tid; c < D; c += NLP_NT, ++slot) {
        y_out[row_off + c] = acc_reg[slot] * inv_w;
    }
}

#define NLP_NMS_INSTANTIATE_TYPED(SFX, TX) \
AX_KERNEL void AX_BOUNDS(NLP_NT) nlp_bidir_dwconv1d_norm_##SFX( \
    const TX *x, const ax_u32 *word_lens, const float *dw_weight, const float *dw_bias, \
    const float *local_gate, const float *rms_weight, float *y_out, \
    ax_u32 B, ax_u32 W, ax_u32 D, float eps) { \
    nlp_bidir_dwconv1d_norm_impl<TX>(x, word_lens, dw_weight, dw_bias, local_gate, rms_weight, y_out, B, W, D, eps); \
} \
AX_KERNEL void AX_BOUNDS(NLP_NT) nlp_hidden_segpool_gate_##SFX( \
    const TX *hidden, const ax_u32 *word_ptr, const float *subword_gate, float *y_out, \
    ax_u32 B, ax_u32 W, ax_u32 S, ax_u32 D, ax_u32 prefix_len) { \
    nlp_hidden_segpool_gate_impl<TX>(hidden, word_ptr, subword_gate, y_out, B, W, S, D, prefix_len); \
}

#define NLP_NMS_INSTANTIATE_COMMON \
AX_KERNEL void AX_BOUNDS(NLP_NT) nlp_q8_sif_segpool( \
    const ax_u8 *vocab_q8, const ax_u32 *sub_ids, const ax_u32 *word_ptr, \
    const float *sif_weights, const float *subword_gate, const float *word_feats, \
    const float *oov_vec, const float *oov_char_scale, \
    float beta0, float beta1, float beta2, float beta3, float *y_out, \
    ax_u32 B, ax_u32 W, ax_u32 D, ax_u32 V, ax_u32 has_oov) { \
    nlp_q8_sif_segpool_impl(vocab_q8, sub_ids, word_ptr, sif_weights, subword_gate, \
        word_feats, oov_vec, oov_char_scale, beta0, beta1, beta2, beta3, y_out, B, W, D, V, has_oov); \
}
