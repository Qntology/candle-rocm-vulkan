//! NLP-NMS fused compute shaders on the Vulkan backend (`naga` GLSL -> SPIR-V).
//!
//! - PR 2 (`vk_nlp_bidir_dwconv1d_norm_*`): bidirectional symmetric zero-padded multi-scale
//!   DWConv1D (`k=3, d=1,2,4`) + local sigmoid gate + SiLU + residual + F32 RMSNorm (512 B smem).
//! - PR 3a (`vk_nlp_q8_sif_segpool`): direct BlockQ8_0 (`GpuQuant` qs + FP32 aux) CSR pooling +
//!   SIF + stem sigmoid gate + conditional OOV hash residual (bypasses `index_select` CPU fallback).
//! - PR 3b (`vk_nlp_hidden_segpool_gate_*`): Direction A frozen backbone CSR segment pooling.

use super::decoder_ops::vk_fused_ready;
use super::qgpu;
use super::shaders::{kernel, run_ops_with_flops, Bind, Op, GLSL_PACK16_HELPERS};
use super::VulkanStorage;
use crate::accel::nlp_nms::NLP_MAX_D;
use crate::quantized::vulkan::QVulkanStorage;
use crate::quantized::GgmlDType;
use crate::{bail, DType, Result};

const MAX_GROUPS: usize = 65535;

fn fits(n: usize) -> Result<u32> {
    if n > u32::MAX as usize {
        bail!("vulkan nlp_nms: index {n} exceeds 32-bit kernel range")
    }
    Ok(n as u32)
}

fn dtype_tag(dt: DType) -> Result<&'static str> {
    match dt {
        DType::F32 => Ok("f32"),
        DType::F16 => Ok("f16"),
        DType::BF16 => Ok("bf16"),
        other => bail!("vulkan nlp_nms: unsupported dtype {other:?}"),
    }
}

fn load_spec(dt: DType, buf: &str) -> (&'static str, String) {
    match dt {
        DType::F32 => ("float", format!("{buf}[idx]")),
        DType::F16 => ("uint", format!("ld_f16({buf}[idx >> 1u], idx)")),
        DType::BF16 => ("uint", format!("ld_bf16({buf}[idx >> 1u], idx)")),
        _ => unreachable!(),
    }
}

const WG_SUM_128: &str = r#"
shared float smem[128];
float wg_sum128(float v) {
    uint t = gl_LocalInvocationID.x;
    smem[t] = v;
    barrier();
    for (uint s = 64u; s > 0u; s >>= 1u) {
        if (t < s) { smem[t] = smem[t] + smem[t + s]; }
        barrier();
    }
    float tot = smem[0];
    barrier();
    return tot;
}
"#;

// PR 2: Bidirectional symmetric zero-padded multi-scale DWConv1D + F32 RMSNorm
// Bindings: 0 x, 1 word_lens, 2 dw_w, 3 dw_b, 4 local_gate, 5 rms_w, 6 y_out, 7 prm
fn bidir_dwconv1d_norm_src(dtype: DType) -> String {
    let (x_decl, ld_x) = load_spec(dtype, "x");
    format!(
        r#"#version 450
layout(local_size_x = 128) in;
layout(set = 0, binding = 0) readonly buffer Xb {{ {x_decl} x[]; }};
layout(set = 0, binding = 1) readonly buffer WLb {{ uint word_lens[]; }};
layout(set = 0, binding = 2) readonly buffer DWb {{ float dw_w[]; }};
layout(set = 0, binding = 3) readonly buffer DBb {{ float dw_b[]; }};
layout(set = 0, binding = 4) readonly buffer LGb {{ float local_gate[]; }};
layout(set = 0, binding = 5) readonly buffer RWb {{ float rms_w[]; }};
layout(set = 0, binding = 6) buffer Yb {{ float y_out[]; }};
layout(set = 0, binding = 7) readonly buffer Pb {{ uint prm[]; }};
{GLSL_PACK16_HELPERS}
{WG_SUM_128}
float load_x(uint idx) {{ return {ld_x}; }}
float sigmoid_f(float v) {{ return 1.0 / (1.0 + exp(-v)); }}
float silu_f(float v) {{ return v / (1.0 + exp(-v)); }}
void main() {{
    uint tid = gl_LocalInvocationID.x;
    uint B = prm[0]; uint W = prm[1]; uint D = prm[2]; uint x_off = prm[3];
    bool has_wl = prm[4] != 0u; uint wl_off = prm[5];
    uint dw_off = prm[6];
    bool has_db = prm[7] != 0u; uint db_off = prm[8];
    bool has_lg = prm[9] != 0u; uint lg_off = prm[10];
    bool has_rw = prm[11] != 0u; uint rw_off = prm[12];
    float eps = uintBitsToFloat(prm[13]);
    uint total_bw = B * W;
    if (D == 0u || D > 1024u) {{ return; }}
    int dilations[3] = int[3](1, 2, 4);

    for (uint bw = gl_WorkGroupID.x; bw < total_bw; bw += gl_NumWorkGroups.x) {{
        uint b = bw / W;
        uint w = bw - b * W;
        uint Lb = has_wl ? word_lens[wl_off + b] : W;
        uint L = min(Lb, W);
        uint row_off = bw * D;
        if (w >= L) {{
            for (uint c = tid; c < D; c += 128u) {{
                y_out[row_off + c] = 0.0;
            }}
        }} else {{
            float r_reg[8];
            float sq_sum = 0.0;
            uint b_base = x_off + b * W * D;
            uint x_row = x_off + row_off;
            uint slot = 0u;
            for (uint c = tid; c < D; c += 128u) {{
                float xc = load_x(x_row + c);
                float acc = has_db ? dw_b[db_off + c] : 0.0;
                for (int s = 0; s < 3; s++) {{
                    int dil = dilations[s];
                    uint wb = dw_off + uint(s * 3) * D + c;
                    int tl = int(w) - dil;
                    int tr = int(w) + dil;
                    float xl = (tl >= 0) ? load_x(b_base + uint(tl) * D + c) : 0.0;
                    float xr = (tr < int(L)) ? load_x(b_base + uint(tr) * D + c) : 0.0;
                    acc += dw_w[wb] * xl + dw_w[wb + D] * xc + dw_w[wb + 2u * D] * xr;
                }}
                float g = has_lg ? sigmoid_f(local_gate[lg_off + c]) : 1.0;
                float r = xc + g * silu_f(acc);
                r_reg[slot] = r;
                sq_sum += r * r;
                slot += 1u;
            }}
            float inv_rms = 1.0 / sqrt(wg_sum128(sq_sum) / float(D) + eps);
            slot = 0u;
            for (uint c = tid; c < D; c += 128u) {{
                float rw = has_rw ? rms_w[rw_off + c] : 1.0;
                y_out[row_off + c] = (r_reg[slot] * inv_rms) * rw;
                slot += 1u;
            }}
        }}
        barrier();
    }}
}}
"#
    )
}

// PR 3a: Q8_0 GpuQuant direct decode + SIF + stem gate CSR pool + conditional OOV residual
// Bindings (11): 0 wq, 1 wd, 2 sub_ids, 3 word_ptr, 4 sif_w, 5 sub_gate, 6 word_feats,
//                7 oov_vec, 8 oov_scale, 9 y_out, 10 prm
fn q8_sif_segpool_src() -> String {
    format!(
        r#"#version 450
layout(local_size_x = 128) in;
layout(set = 0, binding = 0) readonly buffer WQb {{ uint wq[]; }};
layout(set = 0, binding = 1) readonly buffer WDb {{ float wd[]; }};
layout(set = 0, binding = 2) readonly buffer SIb {{ uint sub_ids[]; }};
layout(set = 0, binding = 3) readonly buffer WPb {{ uint word_ptr[]; }};
layout(set = 0, binding = 4) readonly buffer SFb {{ float sif_w[]; }};
layout(set = 0, binding = 5) readonly buffer SGb {{ float sub_gate[]; }};
layout(set = 0, binding = 6) readonly buffer WFb {{ float word_feats[]; }};
layout(set = 0, binding = 7) readonly buffer OVb {{ float oov_vec[]; }};
layout(set = 0, binding = 8) readonly buffer OSb {{ float oov_scale[]; }};
layout(set = 0, binding = 9) buffer Yb {{ float y_out[]; }};
layout(set = 0, binding = 10) readonly buffer Pb {{ uint prm[]; }};
{WG_SUM_128}
float sigmoid_f(float v) {{ return 1.0 / (1.0 + exp(-v)); }}
float q8_elem(uint vid, uint c, uint D) {{
    uint e = vid * D + c;
    uint w = wq[e >> 2u];
    uint sh = (e & 3u) * 8u;
    return wd[e >> 5u] * float(int(w << (24u - sh)) >> 24u);
}}
void main() {{
    uint tid = gl_LocalInvocationID.x;
    uint B = prm[0]; uint W = prm[1]; uint D = prm[2]; uint V = prm[3];
    uint sid_off = prm[4]; uint wp_off = prm[5];
    bool has_sif = prm[6] != 0u; uint sif_off = prm[7];
    bool has_sg = prm[8] != 0u; uint sg_off = prm[9];
    bool has_wf = prm[10] != 0u; uint wf_off = prm[11];
    bool has_oov = prm[12] != 0u; uint ov_off = prm[13];
    bool has_ocs = prm[14] != 0u; uint ocs_off = prm[15];
    float b0 = uintBitsToFloat(prm[16]);
    float b1 = uintBitsToFloat(prm[17]);
    float b2 = uintBitsToFloat(prm[18]);
    float b3 = uintBitsToFloat(prm[19]);
    uint total_bw = B * W;
    if (D == 0u || (D & 31u) != 0u || D > 1024u) {{ return; }}

    for (uint bw = gl_WorkGroupID.x; bw < total_bw; bw += gl_NumWorkGroups.x) {{
        uint start = word_ptr[wp_off + bw];
        uint end = word_ptr[wp_off + bw + 1u];
        uint row_off = bw * D;
        if (start >= end) {{
            for (uint c = tid; c < D; c += 128u) {{
                y_out[row_off + c] = 0.0;
            }}
        }} else {{
            float acc[8];
            for (uint s = 0u; s < 8u; s++) {{ acc[s] = 0.0; }}
            float weight_sum = 0.0;
            for (uint p = start; p < end; p++) {{
                uint vid = sub_ids[sid_off + p];
                float sif = (has_sif && vid < V) ? sif_w[sif_off + vid] : 1.0;
                float v_slot[8];
                float gdot = 0.0;
                uint slot = 0u;
                for (uint c = tid; c < D; c += 128u) {{
                    float val = (vid < V) ? q8_elem(vid, c, D) : 0.0;
                    v_slot[slot] = val;
                    if (has_sg) {{ gdot += val * sub_gate[sg_off + c]; }}
                    slot += 1u;
                }}
                float alpha = has_sg ? sigmoid_f(wg_sum128(gdot)) : 1.0;
                float w_sub = sif * alpha;
                weight_sum += w_sub;
                slot = 0u;
                for (uint c = tid; c < D; c += 128u) {{
                    acc[slot] += w_sub * v_slot[slot];
                    slot += 1u;
                }}
            }}
            float inv_w = (weight_sum > 1e-6) ? (1.0 / weight_sum) : 0.0;
            float sq_static = 0.0;
            uint slot = 0u;
            for (uint c = tid; c < D; c += 128u) {{
                float vs = acc[slot] * inv_w;
                acc[slot] = vs;
                sq_static += vs * vs;
                slot += 1u;
            }}
            float og = 0.0;
            if (has_oov) {{
                float static_norm = sqrt(wg_sum128(sq_static));
                float oov_frac = has_wf ? word_feats[wf_off + bw * 2u] : 0.0;
                float tag_dens = has_wf ? word_feats[wf_off + bw * 2u + 1u] : 0.0;
                og = sigmoid_f(b0 * oov_frac + b1 * tag_dens + b2 * static_norm + b3);
            }}
            slot = 0u;
            for (uint c = tid; c < D; c += 128u) {{
                float out_v = acc[slot];
                if (has_oov) {{
                    float cs = has_ocs ? oov_scale[ocs_off + c] : 1.0;
                    out_v += og * cs * oov_vec[ov_off + row_off + c];
                }}
                y_out[row_off + c] = out_v;
                slot += 1u;
            }}
        }}
        barrier();
    }}
}}
"#
    )
}

// PR 3b: Direction A frozen backbone hidden CSR pooling with prefix skip
// Bindings (5): 0 hidden, 1 word_ptr, 2 sub_gate, 3 y_out, 4 prm
fn hidden_segpool_gate_src(dtype: DType) -> String {
    let (h_decl, ld_h) = load_spec(dtype, "hidden");
    format!(
        r#"#version 450
layout(local_size_x = 128) in;
layout(set = 0, binding = 0) readonly buffer Hb {{ {h_decl} hidden[]; }};
layout(set = 0, binding = 1) readonly buffer WPb {{ uint word_ptr[]; }};
layout(set = 0, binding = 2) readonly buffer SGb {{ float sub_gate[]; }};
layout(set = 0, binding = 3) buffer Yb {{ float y_out[]; }};
layout(set = 0, binding = 4) readonly buffer Pb {{ uint prm[]; }};
{GLSL_PACK16_HELPERS}
{WG_SUM_128}
float load_h(uint idx) {{ return {ld_h}; }}
float sigmoid_f(float v) {{ return 1.0 / (1.0 + exp(-v)); }}
void main() {{
    uint tid = gl_LocalInvocationID.x;
    uint B = prm[0]; uint W = prm[1]; uint S = prm[2]; uint D = prm[3];
    uint prefix_len = prm[4]; uint h_off = prm[5]; uint wp_off = prm[6];
    bool has_sg = prm[7] != 0u; uint sg_off = prm[8];
    uint total_bw = B * W;
    if (D == 0u || D > 1024u) {{ return; }}

    for (uint bw = gl_WorkGroupID.x; bw < total_bw; bw += gl_NumWorkGroups.x) {{
        uint b = bw / W;
        uint start = word_ptr[wp_off + bw];
        uint end = word_ptr[wp_off + bw + 1u];
        uint b_base = h_off + b * S * D;
        uint row_off = bw * D;
        float acc[8];
        for (uint s = 0u; s < 8u; s++) {{ acc[s] = 0.0; }}
        float weight_sum = 0.0;
        for (uint p = start; p < end; p++) {{
            uint tok = prefix_len + p;
            if (tok < S) {{
                uint tok_off = b_base + tok * D;
                float v_slot[8];
                float gdot = 0.0;
                uint slot = 0u;
                for (uint c = tid; c < D; c += 128u) {{
                    float val = load_h(tok_off + c);
                    v_slot[slot] = val;
                    if (has_sg) {{ gdot += val * sub_gate[sg_off + c]; }}
                    slot += 1u;
                }}
                float alpha = has_sg ? sigmoid_f(wg_sum128(gdot)) : 1.0;
                weight_sum += alpha;
                slot = 0u;
                for (uint c = tid; c < D; c += 128u) {{
                    acc[slot] += alpha * v_slot[slot];
                    slot += 1u;
                }}
            }}
        }}
        float inv_w = (weight_sum > 1e-6) ? (1.0 / weight_sum) : 0.0;
        uint slot = 0u;
        for (uint c = tid; c < D; c += 128u) {{
            y_out[row_off + c] = acc[slot] * inv_w;
            slot += 1u;
        }}
        barrier();
    }}
}}
"#
    )
}

impl VulkanStorage {
    #[allow(clippy::too_many_arguments)]
    pub fn bidir_dwconv1d_norm(
        &self,
        x_off: usize,
        word_lens: Option<(&Self, usize)>,
        dw_weight: (&Self, usize),
        dw_bias: Option<(&Self, usize)>,
        local_gate: Option<(&Self, usize)>,
        rms_weight: Option<(&Self, usize)>,
        b: usize,
        w: usize,
        d: usize,
        eps: f32,
    ) -> Result<Option<Self>> {
        let dev = &self.device;
        if !vk_fused_ready(dev) {
            return Ok(None);
        }
        if d == 0 || d > NLP_MAX_D {
            bail!("vulkan nlp_nms bidir_dwconv1d_norm: d={d} out of range (1..={NLP_MAX_D})");
        }
        let dtype = self.dtype;
        let tag = dtype_tag(dtype)?;
        let out = dev.alloc_buffer((b * w * d).max(1), DType::F32)?;
        if b == 0 || w == 0 {
            return Ok(Some(out));
        }
        fits(x_off + b * w * d)?;
        fits(dw_weight.1 + 9 * d)?;
        let (wl_s, wl_off, has_wl) = match word_lens {
            Some((s, o)) => {
                fits(o + b)?;
                (s, o, 1u32)
            }
            None => (&out, 0, 0u32),
        };
        let (db_s, db_off, has_db) = match dw_bias {
            Some((s, o)) => {
                fits(o + d)?;
                (s, o, 1u32)
            }
            None => (&out, 0, 0u32),
        };
        let (lg_s, lg_off, has_lg) = match local_gate {
            Some((s, o)) => {
                fits(o + d)?;
                (s, o, 1u32)
            }
            None => (&out, 0, 0u32),
        };
        let (rw_s, rw_off, has_rw) = match rms_weight {
            Some((s, o)) => {
                fits(o + d)?;
                (s, o, 1u32)
            }
            None => (&out, 0, 0u32),
        };
        let kern = kernel(dev, &format!("vk_nlp_bidir_dwconv1d_norm_{tag}"), 8, 0, || {
            bidir_dwconv1d_norm_src(dtype)
        })?;
        let prm = dev.upload_u32_slice(&[
            b as u32,
            w as u32,
            d as u32,
            x_off as u32,
            has_wl,
            wl_off as u32,
            dw_weight.1 as u32,
            has_db,
            db_off as u32,
            has_lg,
            lg_off as u32,
            has_rw,
            rw_off as u32,
            eps.to_bits(),
        ])?;
        let gx = (b * w).clamp(1, MAX_GROUPS) as u32;
        let est_flops = (b * w * d * 24) as u64;
        run_ops_with_flops(
            dev,
            &[Op::Dispatch {
                kernel: kern.as_ref(),
                binds: vec![
                    qgpu::storage_bind(self),
                    qgpu::storage_bind(wl_s),
                    qgpu::storage_bind(dw_weight.0),
                    qgpu::storage_bind(db_s),
                    qgpu::storage_bind(lg_s),
                    qgpu::storage_bind(rw_s),
                    qgpu::storage_bind(&out),
                    qgpu::storage_bind(&prm),
                ],
                push: Vec::new(),
                groups: [gx, 1, 1],
            }],
            est_flops,
        )?;
        Ok(Some(out))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q8_sif_segpool(
        vocab_q8: &QVulkanStorage,
        v: usize,
        sub_ids: (&Self, usize),
        word_ptr: (&Self, usize),
        sif_weights: Option<(&Self, usize)>,
        subword_gate: Option<(&Self, usize)>,
        word_feats: Option<(&Self, usize)>,
        oov_vec: Option<(&Self, usize)>,
        oov_char_scale: Option<(&Self, usize)>,
        gate_beta: [f32; 4],
        b: usize,
        w: usize,
        d: usize,
    ) -> Result<Option<Self>> {
        let dev = vocab_q8.device();
        if !vk_fused_ready(dev) || dev.limits().max_storage_bindings < 11 {
            return Ok(None);
        }
        if vocab_q8.dtype() != GgmlDType::Q8_0 {
            bail!(
                "vulkan nlp_nms q8_sif_segpool: expected Q8_0 vocab, got {:?}",
                vocab_q8.dtype()
            );
        }
        if d == 0 || !d.is_multiple_of(32) || d > NLP_MAX_D {
            bail!(
                "vulkan nlp_nms q8_sif_segpool: d={d} must be a multiple of 32 in 32..={NLP_MAX_D}"
            );
        }
        let Some(gq) = vocab_q8.gpu_quant() else {
            // Small table / ExecMode::Host / VRAM full: caller cleanly uses CPU oracle without panic.
            return Ok(None);
        };
        let out = dev.alloc_buffer((b * w * d).max(1), DType::F32)?;
        if b == 0 || w == 0 {
            return Ok(Some(out));
        }
        fits(sub_ids.1)?;
        fits(word_ptr.1 + b * w + 1)?;
        let (sif_s, sif_off, has_sif) = match sif_weights {
            Some((s, o)) => {
                fits(o + v)?;
                (s, o, 1u32)
            }
            None => (&out, 0, 0u32),
        };
        let (sg_s, sg_off, has_sg) = match subword_gate {
            Some((s, o)) => {
                fits(o + d)?;
                (s, o, 1u32)
            }
            None => (&out, 0, 0u32),
        };
        let (wf_s, wf_off, has_wf) = match word_feats {
            Some((s, o)) => {
                fits(o + b * w * 2)?;
                (s, o, 1u32)
            }
            None => (&out, 0, 0u32),
        };
        let (ov_s, ov_off, has_oov) = match oov_vec {
            Some((s, o)) => {
                fits(o + b * w * d)?;
                (s, o, 1u32)
            }
            None => (&out, 0, 0u32),
        };
        let (ocs_s, ocs_off, has_ocs) = match oov_char_scale {
            Some((s, o)) => {
                fits(o + d)?;
                (s, o, 1u32)
            }
            None => (&out, 0, 0u32),
        };

        let kern = kernel(dev, "vk_nlp_q8_sif_segpool", 11, 0, q8_sif_segpool_src)?;
        let prm = dev.upload_u32_slice(&[
            b as u32,
            w as u32,
            d as u32,
            v as u32,
            sub_ids.1 as u32,
            word_ptr.1 as u32,
            has_sif,
            sif_off as u32,
            has_sg,
            sg_off as u32,
            has_wf,
            wf_off as u32,
            has_oov,
            ov_off as u32,
            has_ocs,
            ocs_off as u32,
            gate_beta[0].to_bits(),
            gate_beta[1].to_bits(),
            gate_beta[2].to_bits(),
            gate_beta[3].to_bits(),
        ])?;
        let gx = (b * w).clamp(1, MAX_GROUPS) as u32;
        let est_flops = (b * w * d * 8) as u64;
        let binds: Vec<Bind> = vec![
            gq.qs_bind(),
            gq.aux_bind(),
            qgpu::storage_bind(sub_ids.0),
            qgpu::storage_bind(word_ptr.0),
            qgpu::storage_bind(sif_s),
            qgpu::storage_bind(sg_s),
            qgpu::storage_bind(wf_s),
            qgpu::storage_bind(ov_s),
            qgpu::storage_bind(ocs_s),
            qgpu::storage_bind(&out),
            qgpu::storage_bind(&prm),
        ];
        run_ops_with_flops(
            dev,
            &[Op::Dispatch {
                kernel: kern.as_ref(),
                binds,
                push: Vec::new(),
                groups: [gx, 1, 1],
            }],
            est_flops,
        )?;
        Ok(Some(out))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hidden_segpool_gate(
        &self,
        h_off: usize,
        word_ptr: (&Self, usize),
        subword_gate: Option<(&Self, usize)>,
        b: usize,
        w: usize,
        s: usize,
        d: usize,
        prefix_len: usize,
    ) -> Result<Option<Self>> {
        let dev = &self.device;
        if !vk_fused_ready(dev) {
            return Ok(None);
        }
        if d == 0 || d > NLP_MAX_D {
            bail!("vulkan nlp_nms hidden_segpool_gate: d={d} out of range (1..={NLP_MAX_D})");
        }
        let dtype = self.dtype;
        let tag = dtype_tag(dtype)?;
        let out = dev.alloc_buffer((b * w * d).max(1), DType::F32)?;
        if b == 0 || w == 0 {
            return Ok(Some(out));
        }
        fits(h_off + b * s * d)?;
        fits(word_ptr.1 + b * w + 1)?;
        let (sg_s, sg_off, has_sg) = match subword_gate {
            Some((st, o)) => {
                fits(o + d)?;
                (st, o, 1u32)
            }
            None => (&out, 0, 0u32),
        };
        let kern = kernel(dev, &format!("vk_nlp_hidden_segpool_gate_{tag}"), 5, 0, || {
            hidden_segpool_gate_src(dtype)
        })?;
        let prm = dev.upload_u32_slice(&[
            b as u32,
            w as u32,
            s as u32,
            d as u32,
            prefix_len as u32,
            h_off as u32,
            word_ptr.1 as u32,
            has_sg,
            sg_off as u32,
        ])?;
        let gx = (b * w).clamp(1, MAX_GROUPS) as u32;
        let est_flops = (b * w * d * 4) as u64;
        run_ops_with_flops(
            dev,
            &[Op::Dispatch {
                kernel: kern.as_ref(),
                binds: vec![
                    qgpu::storage_bind(self),
                    qgpu::storage_bind(word_ptr.0),
                    qgpu::storage_bind(sg_s),
                    qgpu::storage_bind(&out),
                    qgpu::storage_bind(&prm),
                ],
                push: Vec::new(),
                groups: [gx, 1, 1],
            }],
            est_flops,
        )?;
        Ok(Some(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(src: &str) {
        use naga::front::glsl::{Frontend, Options};
        use naga::valid::{Capabilities, ValidationFlags, Validator};
        let module = Frontend::default()
            .parse(&Options::from(naga::ShaderStage::Compute), src)
            .unwrap_or_else(|e| panic!("parse failed: {e:?}\n{src}"));
        Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("validation failed: {e:?}"));
    }

    #[test]
    fn nlp_nms_shaders_validate() {
        for dt in [DType::F32, DType::F16, DType::BF16] {
            validate(&bidir_dwconv1d_norm_src(dt));
            validate(&hidden_segpool_gate_src(dt));
        }
        validate(&q8_sif_segpool_src());
    }
}
