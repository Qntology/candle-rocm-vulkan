//! NLP-NMS fused kernels (`bidir_dwconv1d_norm`, `q8_sif_segpool`, `hidden_segpool_gate`)
//! on the ROCm / HIP backend (`kernels/nlp_nms_ops.hip`).

use super::kernels::Module;
use super::utils::LaunchArgs;
use super::RocmStorage;
use crate::accel::nlp_nms::{NLP_MAX_D, NLP_NT, NLP_SMEM_BYTES};
use crate::quantized::rocm::QRocmStorage;
use crate::quantized::GgmlDType;
use crate::{bail, DType, Result};

fn null() -> *const u8 {
    std::ptr::null()
}

fn float_sfx(dtype: DType) -> Result<&'static str> {
    match dtype {
        DType::F32 => Ok("f32"),
        DType::F16 => Ok("f16"),
        DType::BF16 => Ok("bf16"),
        d => bail!("nlp_nms: unsupported dtype {d:?} on the ROCm backend"),
    }
}

impl RocmStorage {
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
    ) -> Result<Self> {
        if d == 0 || d > NLP_MAX_D {
            bail!("nlp_nms bidir_dwconv1d_norm: d={d} out of range (1..={NLP_MAX_D})");
        }
        let sfx = float_sfx(self.dtype)?;
        let dev = &self.device;
        let out = dev.alloc((b * w * d).max(1) * 4)?;
        if b > 0 && w > 0 {
            let func = dev.get_func(Module::NlpNmsOps, &format!("nlp_bidir_dwconv1d_norm_{sfx}"))?;
            let mut la = LaunchArgs::new();
            la.ptr(self.ptr_at(x_off))
                .ptr(word_lens.map(|(s, o)| s.ptr_at(o)).unwrap_or(null()))
                .ptr(dw_weight.0.ptr_at(dw_weight.1))
                .ptr(dw_bias.map(|(s, o)| s.ptr_at(o)).unwrap_or(null()))
                .ptr(local_gate.map(|(s, o)| s.ptr_at(o)).unwrap_or(null()))
                .ptr(rms_weight.map(|(s, o)| s.ptr_at(o)).unwrap_or(null()))
                .ptr(out.as_ptr())
                .u32(b as u32)
                .u32(w as u32)
                .u32(d as u32)
                .f32(eps);
            dev.launch(
                func,
                ((b * w) as u32, 1, 1),
                (NLP_NT, 1, 1),
                NLP_SMEM_BYTES,
                &mut la,
            )?;
        }
        Ok(Self::new(out, DType::F32, dev.clone()))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q8_sif_segpool(
        vocab_q8: &QRocmStorage,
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
    ) -> Result<Self> {
        if vocab_q8.dtype() != GgmlDType::Q8_0 {
            bail!("nlp_nms q8_sif_segpool: expected Q8_0 vocab, got {:?}", vocab_q8.dtype());
        }
        if d == 0 || !d.is_multiple_of(32) || d > NLP_MAX_D {
            bail!("nlp_nms q8_sif_segpool: d={d} must be a multiple of 32 in 32..={NLP_MAX_D}");
        }
        let dev = vocab_q8.device();
        let out = dev.alloc((b * w * d).max(1) * 4)?;
        if b > 0 && w > 0 {
            let func = dev.get_func(Module::NlpNmsOps, "nlp_q8_sif_segpool")?;
            let has_oov = u32::from(oov_vec.is_some());
            let mut la = LaunchArgs::new();
            la.ptr(vocab_q8.device_ptr()?)
                .ptr(sub_ids.0.ptr_at(sub_ids.1))
                .ptr(word_ptr.0.ptr_at(word_ptr.1))
                .ptr(sif_weights.map(|(s, o)| s.ptr_at(o)).unwrap_or(null()))
                .ptr(subword_gate.map(|(s, o)| s.ptr_at(o)).unwrap_or(null()))
                .ptr(word_feats.map(|(s, o)| s.ptr_at(o)).unwrap_or(null()))
                .ptr(oov_vec.map(|(s, o)| s.ptr_at(o)).unwrap_or(null()))
                .ptr(oov_char_scale.map(|(s, o)| s.ptr_at(o)).unwrap_or(null()))
                .f32(gate_beta[0])
                .f32(gate_beta[1])
                .f32(gate_beta[2])
                .f32(gate_beta[3])
                .ptr(out.as_ptr())
                .u32(b as u32)
                .u32(w as u32)
                .u32(d as u32)
                .u32(v as u32)
                .u32(has_oov);
            dev.launch(
                func,
                ((b * w) as u32, 1, 1),
                (NLP_NT, 1, 1),
                NLP_SMEM_BYTES,
                &mut la,
            )?;
        }
        Ok(Self::new(out, DType::F32, dev.clone()))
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
    ) -> Result<Self> {
        if d == 0 || d > NLP_MAX_D {
            bail!("nlp_nms hidden_segpool_gate: d={d} out of range (1..={NLP_MAX_D})");
        }
        let sfx = float_sfx(self.dtype)?;
        let dev = &self.device;
        let out = dev.alloc((b * w * d).max(1) * 4)?;
        if b > 0 && w > 0 {
            let func = dev.get_func(Module::NlpNmsOps, &format!("nlp_hidden_segpool_gate_{sfx}"))?;
            let mut la = LaunchArgs::new();
            la.ptr(self.ptr_at(h_off))
                .ptr(word_ptr.0.ptr_at(word_ptr.1))
                .ptr(subword_gate.map(|(st, o)| st.ptr_at(o)).unwrap_or(null()))
                .ptr(out.as_ptr())
                .u32(b as u32)
                .u32(w as u32)
                .u32(s as u32)
                .u32(d as u32)
                .u32(prefix_len as u32);
            dev.launch(
                func,
                ((b * w) as u32, 1, 1),
                (NLP_NT, 1, 1),
                NLP_SMEM_BYTES,
                &mut la,
            )?;
        }
        Ok(Self::new(out, DType::F32, dev.clone()))
    }
}
