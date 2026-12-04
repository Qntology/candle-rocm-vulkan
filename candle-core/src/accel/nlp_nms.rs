//! Shared planning, NVRTC CUDA source synthesis, and CPU FP32 oracles for Stanza
//! synthetic distillation NLP-NMS kernels (`kernels/nlp_nms_ops_impl.h` / `kernels/nlp_nms_ops.hip`).

use super::sources::{strip_includes, ACCEL_COMMON_H};
use half::f16;
use std::sync::OnceLock;

pub const NLP_NMS_IMPL_H: &str = include_str!("../../kernels/nlp_nms_ops_impl.h");

pub const NLP_NT: u32 = 128;
pub const NLP_MAX_CPT: usize = 8;
pub const NLP_MAX_D: usize = (NLP_NT as usize) * NLP_MAX_CPT; // 1024
pub const NLP_SMEM_BYTES: u32 = NLP_NT * 4; // 512 B
pub const NLP_Q8_BLOCK_BYTES: usize = 34;

/// Adaptive bypass threshold (`min_gpu_batch`): standalone micro-batches smaller than this on
/// discrete GPUs bypass GPU kernel launch overhead in favor of host L2 SIMD / CPU oracle.
/// Snapshotted once from `CANDLE_NLP_NMS_MIN_GPU_BATCH` (default `4`).
pub fn min_gpu_batch() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("CANDLE_NLP_NMS_MIN_GPU_BATCH")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(4)
    })
}

/// Complete headerless NVRTC CUDA source for the `candle_nlp_nms_ops` module.
pub fn nlp_nms_cuda_source() -> String {
    format!(
        "{}\n{}\n\
         NLP_NMS_INSTANTIATE_TYPED(f32, float)\n\
         NLP_NMS_INSTANTIATE_TYPED(f16, ax_f16)\n\
         NLP_NMS_INSTANTIATE_TYPED(bf16, ax_bf16)\n\
         NLP_NMS_INSTANTIATE_COMMON\n",
        strip_includes(ACCEL_COMMON_H),
        strip_includes(NLP_NMS_IMPL_H),
    )
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn q8_0_elem(wq: &[u8], vocab_id: usize, c: usize, nb: usize) -> f32 {
    let blk_off = (vocab_id * nb + (c >> 5)) * NLP_Q8_BLOCK_BYTES;
    let d = f16::from_le_bytes([wq[blk_off], wq[blk_off + 1]]).to_f32();
    let q = wq[blk_off + 2 + (c & 31)] as i8;
    d * (q as f32)
}

/// CPU FP32 oracle for PR 2: bidirectional symmetric zero-padded multi-scale DWConv1D
/// (`k=3, dilation=1,2,4`) + local sigmoid gate + SiLU + residual + F32 RMSNorm.
#[allow(clippy::too_many_arguments)]
pub fn bidir_dwconv1d_norm_cpu(
    x: &[f32],
    word_lens: Option<&[u32]>,
    dw_weight: &[f32],
    dw_bias: Option<&[f32]>,
    local_gate: Option<&[f32]>,
    rms_weight: Option<&[f32]>,
    b: usize,
    w: usize,
    d: usize,
    eps: f32,
) -> Vec<f32> {
    let mut y_out = vec![0.0f32; b * w * d];
    if b == 0 || w == 0 || d == 0 {
        return y_out;
    }
    const DILATIONS: [isize; 3] = [1, 2, 4];
    for bi in 0..b {
        let lb = word_lens.map_or(w, |wl| (wl[bi] as usize).min(w));
        let b_base = bi * w * d;
        for wi in 0..lb {
            let row_off = b_base + wi * d;
            let mut r_buf = vec![0.0f32; d];
            let mut sq_sum = 0.0f32;
            for c in 0..d {
                let xc = x[row_off + c];
                let mut acc = dw_bias.map_or(0.0f32, |bs| bs[c]);
                for (s, &dil) in DILATIONS.iter().enumerate() {
                    let wb = (s * 3) * d + c;
                    let tl = wi as isize - dil;
                    let tr = wi as isize + dil;
                    let xl = if tl >= 0 {
                        x[b_base + (tl as usize) * d + c]
                    } else {
                        0.0f32
                    };
                    let xr = if tr < lb as isize {
                        x[b_base + (tr as usize) * d + c]
                    } else {
                        0.0f32
                    };
                    acc += dw_weight[wb] * xl
                        + dw_weight[wb + d] * xc
                        + dw_weight[wb + 2 * d] * xr;
                }
                let g = local_gate.map_or(1.0f32, |lg| sigmoid_f32(lg[c]));
                let r = xc + g * silu_f32(acc);
                r_buf[c] = r;
                sq_sum += r * r;
            }
            let inv_rms = 1.0f32 / (sq_sum / (d as f32) + eps).sqrt();
            for c in 0..d {
                let rw = rms_weight.map_or(1.0f32, |rw| rw[c]);
                y_out[row_off + c] = (r_buf[c] * inv_rms) * rw;
            }
        }
    }
    y_out
}

/// CPU FP32 oracle for PR 3a: GGML BlockQ8_0 direct decode + SIF + stem gate CSR segment
/// pooling + conditional OOV hash residual.
#[allow(clippy::too_many_arguments)]
pub fn q8_sif_segpool_cpu(
    vocab_q8: &[u8],
    sub_ids: &[u32],
    word_ptr: &[u32],
    sif_weights: Option<&[f32]>,
    subword_gate: Option<&[f32]>,
    word_feats: Option<&[f32]>,
    oov_vec: Option<&[f32]>,
    oov_char_scale: Option<&[f32]>,
    gate_beta: [f32; 4],
    b: usize,
    w: usize,
    d: usize,
    v: usize,
) -> Vec<f32> {
    let mut y_out = vec![0.0f32; b * w * d];
    if b == 0 || w == 0 || d == 0 || d % 32 != 0 {
        return y_out;
    }
    let nb = d / 32;
    let has_oov = oov_vec.is_some();
    for bw in 0..(b * w) {
        let start = word_ptr[bw] as usize;
        let end = word_ptr[bw + 1] as usize;
        if start >= end {
            continue;
        }
        let row_off = bw * d;
        let mut acc = vec![0.0f32; d];
        let mut weight_sum = 0.0f32;
        for &vid_u32 in &sub_ids[start..end] {
            let vid = vid_u32 as usize;
            let sif = sif_weights
                .filter(|_| vid < v)
                .map_or(1.0f32, |sw| sw[vid]);
            let mut gdot = 0.0f32;
            let mut tmp = vec![0.0f32; d];
            for c in 0..d {
                let val = if vid < v {
                    q8_0_elem(vocab_q8, vid, c, nb)
                } else {
                    0.0f32
                };
                tmp[c] = val;
                if let Some(sg) = subword_gate {
                    gdot = val.mul_add(sg[c], gdot);
                }
            }
            let alpha = if subword_gate.is_some() {
                sigmoid_f32(gdot)
            } else {
                1.0f32
            };
            let w_sub = sif * alpha;
            weight_sum += w_sub;
            for c in 0..d {
                acc[c] = w_sub.mul_add(tmp[c], acc[c]);
            }
        }
        let inv_w = if weight_sum > 1e-6 {
            1.0f32 / weight_sum
        } else {
            0.0f32
        };
        let mut sq_static = 0.0f32;
        for c in 0..d {
            acc[c] *= inv_w;
            sq_static = acc[c].mul_add(acc[c], sq_static);
        }
        let og = if has_oov {
            let static_norm = sq_static.sqrt();
            let (oov_frac, tag_dens) = word_feats
                .map_or((0.0f32, 0.0f32), |wf| (wf[bw * 2], wf[bw * 2 + 1]));
            sigmoid_f32(
                gate_beta[0] * oov_frac
                    + gate_beta[1] * tag_dens
                    + gate_beta[2] * static_norm
                    + gate_beta[3],
            )
        } else {
            0.0f32
        };
        for c in 0..d {
            let mut out_v = acc[c];
            if let Some(ov) = oov_vec {
                let cs = oov_char_scale.map_or(1.0f32, |s| s[c]);
                out_v = (og * cs).mul_add(ov[row_off + c], out_v);
            }
            y_out[row_off + c] = out_v;
        }
    }
    y_out
}

/// CPU FP32 oracle for PR 3b: Direction A frozen backbone hidden segment pooling with prefix skip.
pub fn hidden_segpool_gate_cpu(
    hidden: &[f32],
    word_ptr: &[u32],
    subword_gate: Option<&[f32]>,
    b: usize,
    w: usize,
    s: usize,
    d: usize,
    prefix_len: usize,
) -> Vec<f32> {
    let mut y_out = vec![0.0f32; b * w * d];
    if b == 0 || w == 0 || s == 0 || d == 0 {
        return y_out;
    }
    for bw in 0..(b * w) {
        let bi = bw / w;
        let start = word_ptr[bw] as usize;
        let end = word_ptr[bw + 1] as usize;
        let b_base = bi * s * d;
        let mut acc = vec![0.0f32; d];
        let mut weight_sum = 0.0f32;
        for p in start..end {
            let tok = prefix_len + p;
            if tok >= s {
                continue;
            }
            let tok_off = b_base + tok * d;
            let mut gdot = 0.0f32;
            if let Some(sg) = subword_gate {
                for c in 0..d {
                    gdot = hidden[tok_off + c].mul_add(sg[c], gdot);
                }
            }
            let alpha = if subword_gate.is_some() {
                sigmoid_f32(gdot)
            } else {
                1.0f32
            };
            weight_sum += alpha;
            for c in 0..d {
                acc[c] = alpha.mul_add(hidden[tok_off + c], acc[c]);
            }
        }
        let inv_w = if weight_sum > 1e-6 {
            1.0f32 / weight_sum
        } else {
            0.0f32
        };
        let row_off = bw * d;
        for c in 0..d {
            y_out[row_off + c] = acc[c] * inv_w;
        }
    }
    y_out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_source_has_no_includes_and_matches_hip() {
        let src = nlp_nms_cuda_source();
        assert!(!src.contains("#include \""));
        assert!(!src.contains("#pragma once"));
        let hip = include_str!("../../kernels/nlp_nms_ops.hip");
        for line in [
            "NLP_NMS_INSTANTIATE_TYPED(f32, float)",
            "NLP_NMS_INSTANTIATE_TYPED(f16, ax_f16)",
            "NLP_NMS_INSTANTIATE_TYPED(bf16, ax_bf16)",
            "NLP_NMS_INSTANTIATE_COMMON",
        ] {
            assert!(src.contains(line), "cuda source missing {line}");
            assert!(hip.contains(line), "nlp_nms_ops.hip missing {line}");
        }
    }
}
