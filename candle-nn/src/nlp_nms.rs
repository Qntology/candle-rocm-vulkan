//! PR 0 (`PackedSyntaxHead`) & PR 3 (`StaticNmsEncoder`) for Stanza synthetic distillation.
//!
//! - [`PackedSyntaxHead`]: loads `head.w_packed.q8_0` (`[832, D_in]` zero-re-quantization via
//!   `QStorage::from_data(..., GgmlDType::Q8_0)`) or `head.w_packed.bf16`, runs a single `832`-ch
//!   (`26 x 32` NR=32 panel-aligned) projection via [`QMatMul::forward_exact`], slices head/mod/
//!   polar/clause/Biaffine/discrete-head outputs, and computes arc scores + head-conditioned
//!   `deprel_8` scores (evaluating `[8, 64, 64]` only on decoded `(child, head)` pairs).
//! - [`StaticNmsEncoder`]: executes PR 3 (`q8_sif_segpool`) -> PR 2 (`bidir_dwconv1d_norm`) ->
//!   PR 0 (`PackedSyntaxHead`) with zero intermediate host synchronization.

use std::borrow::Cow;
use std::path::Path;
use std::sync::Arc;

use candle::nlp_nms::{bidir_dwconv1d_norm, q8_sif_segpool};
use candle::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
use candle::safetensors::MmapedSafetensors;
use candle::{bail, DType, Device, Result, Tensor};

pub const PACKED_OUT_DIM: usize = 832; // 26 * 32 (NR=32 panel aligned)
pub const SEM_DIM: usize = 256;
pub const POLAR_DIM: usize = 16;
pub const CLAUSE_DIM: usize = 16;
pub const BIAFFINE_RANK: usize = 64;
pub const REL_BIAS_WINDOW: isize = 16;
pub const NUM_DEPREL: usize = 8;
pub const QK8_0: usize = 32;
pub const Q8_BLOCK_BYTES: usize = 34;

/// Copies raw bytes into a 2-byte aligned buffer (`align_of::<u16>() >= align_of::<BlockQ8_0>()`)
/// after validating exact length so `QStorage::from_data` never trips `as_t_slice` asserts.
fn load_q8_tensor_checked(
    st: &MmapedSafetensors,
    name: &str,
    rows: usize,
    cols: usize,
    device: &Device,
) -> Result<Arc<QTensor>> {
    if cols == 0 || !cols.is_multiple_of(QK8_0) {
        bail!("load_q8_tensor_checked({name}): cols ({cols}) must be a positive multiple of {QK8_0}");
    }
    let view = st.load(name, &Device::Cpu)?;
    let raw_bytes = view.flatten_all()?.to_vec1::<u8>()?;
    let expected_bytes = rows * (cols / QK8_0) * Q8_BLOCK_BYTES;
    if raw_bytes.len() != expected_bytes {
        bail!(
            "load_q8_tensor_checked({name}): byte len {} != expected {} for [{rows}, {cols}] Q8_0",
            raw_bytes.len(),
            expected_bytes
        );
    }
    // Guarantee >= 2-byte alignment for `as_t_slice::<BlockQ8_0>` inside `QStorage::from_data`.
    let n_u16 = expected_bytes.div_ceil(2);
    let mut aligned = vec![0u16; n_u16];
    let dst = unsafe { std::slice::from_raw_parts_mut(aligned.as_mut_ptr() as *mut u8, expected_bytes) };
    dst.copy_from_slice(&raw_bytes);
    let qstorage = QStorage::from_data(Cow::Borrowed(dst), device, GgmlDType::Q8_0)?;
    Ok(Arc::new(QTensor::new(qstorage, (rows, cols))?))
}

/// FP64-accumulated L2 normalization matching `premium_discount_distill::mrl::unit_64`.
pub fn unit_64(v: &[f32]) -> Vec<f32> {
    let norm_sq: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let inv = 1.0 / norm_sq.sqrt().max(1e-12);
    v.iter().map(|&x| ((x as f64) * inv) as f32).collect()
}

#[derive(Clone)]
pub enum PackedProjWeight {
    QuantQ8(Arc<QTensor>, QMatMul),
    Dense(Tensor),
}

impl PackedProjWeight {
    pub fn forward_2d(&self, x_2d: &Tensor) -> Result<Tensor> {
        let xc = x_2d.contiguous()?;
        match self {
            Self::QuantQ8(_, qmm) => {
                let xf = if xc.dtype() == DType::F32 {
                    xc
                } else {
                    xc.to_dtype(DType::F32)?
                };
                // Use `forward_exact` across all backends (CUDA, ROCm, Metal, Vulkan, CPU) so
                // activation dynamic range is preserved without Q8_0 activation quantization.
                qmm.forward_exact(&xf)
            }
            Self::Dense(w) => {
                let x_cast = if xc.dtype() == w.dtype() {
                    xc
                } else {
                    xc.to_dtype(w.dtype())?
                };
                let y = x_cast.matmul(&w.t()?)?;
                if y.dtype() == DType::F32 {
                    Ok(y)
                } else {
                    y.to_dtype(DType::F32)
                }
            }
        }
    }
}

/// Output slices of [`PackedSyntaxHead::forward_words`] for `[B, W, D_in]` input.
#[derive(Clone, Debug)]
pub struct PackedWordOutputs {
    pub p_head: Tensor,      // [B, W, 256]
    pub p_mod: Tensor,       // [B, W, 256]
    pub aux_polar: Tensor,   // [B, W, 16]
    pub aux_clause: Tensor,  // [B, W, 16]
    pub q_arc: Tensor,       // [B, W, 64]
    pub k_arc: Tensor,       // [B, W, 64]
    pub q_rel: Tensor,       // [B, W, 64]
    pub k_rel: Tensor,       // [B, W, 64]
    pub upos_8: Tensor,      // [B, W, 8]
    pub role_6: Tensor,      // [B, W, 6]
    pub lemma_op_8: Tensor,  // [B, W, 8]
    pub clause_4: Tensor,    // [B, W, 4]
    pub polarity_3: Tensor,  // [B, W, 3]
    pub bio_2: Tensor,       // [B, W, 2]
}

#[derive(Clone)]
pub struct PackedSyntaxHead {
    pub d_in: usize,
    pub w_packed: PackedProjWeight,
    pub b_packed: Tensor,        // [832] F32
    pub root_arc_k: Tensor,      // [1, 1, 64] F32
    pub root_rel_k: Tensor,      // [1, 1, 64] F32
    pub arc_rel_bias: Vec<f32>,  // [33] F32
    pub deprel_u: Tensor,        // [8, 64, 64] F32
    pub calib_scalars: Vec<f32>, // [6] F32 if present
    device: Device,
}

impl PackedSyntaxHead {
    /// Loads `head.*` (and optional `calib.scalars`) from a `.safetensors` file without re-quantizing Q8_0.
    ///
    /// # Safety
    /// Uses memory-mapped file I/O via `MmapedSafetensors::new`; caller must ensure the backing
    /// file is not truncated or modified concurrently while mapped.
    pub unsafe fn load_mmap(path: &Path, d_in: usize, device: &Device) -> Result<Self> {
        if d_in == 0 || !d_in.is_multiple_of(QK8_0) {
            bail!("PackedSyntaxHead: d_in ({d_in}) must be a positive multiple of {QK8_0}");
        }
        let st = MmapedSafetensors::new(path)?;
        let names: Vec<String> = st.tensors().into_iter().map(|(n, _)| n).collect();
        let w_packed = if names.iter().any(|n| n == "head.w_packed.q8_0") {
            let qtensor = load_q8_tensor_checked(&st, "head.w_packed.q8_0", PACKED_OUT_DIM, d_in, device)?;
            let qmm = QMatMul::from_arc(qtensor.clone())?;
            PackedProjWeight::QuantQ8(qtensor, qmm)
        } else if names.iter().any(|n| n == "head.w_packed.bf16") {
            let dt = if device.is_cpu() { DType::F32 } else { DType::BF16 };
            PackedProjWeight::Dense(st.load("head.w_packed.bf16", device)?.to_dtype(dt)?)
        } else {
            PackedProjWeight::Dense(st.load("head.w_packed", device)?.to_dtype(DType::F32)?)
        };
        let arc_rel_bias = st
            .load("head.arc_rel_bias", &Device::Cpu)?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        if arc_rel_bias.len() != (REL_BIAS_WINDOW as usize) * 2 + 1 {
            bail!(
                "PackedSyntaxHead: arc_rel_bias len {} != {}",
                arc_rel_bias.len(),
                (REL_BIAS_WINDOW as usize) * 2 + 1
            );
        }
        let calib_scalars = if names.iter().any(|n| n == "calib.scalars") {
            st.load("calib.scalars", &Device::Cpu)?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?
        } else {
            Vec::new()
        };
        Ok(Self {
            d_in,
            w_packed,
            b_packed: st.load("head.b_packed", device)?.to_dtype(DType::F32)?,
            root_arc_k: st
                .load("head.root_arc_k", device)?
                .to_dtype(DType::F32)?
                .reshape((1, 1, BIAFFINE_RANK))?,
            root_rel_k: st
                .load("head.root_rel_k", device)?
                .to_dtype(DType::F32)?
                .reshape((1, 1, BIAFFINE_RANK))?,
            arc_rel_bias,
            deprel_u: st.load("head.deprel_biaffine", device)?.to_dtype(DType::F32)?,
            calib_scalars,
            device: device.clone(),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Runs 1 packed GEMM (`[B*W, D_in] -> [B*W, 832]`) + bias and narrows all output slices.
    pub fn forward_words(&self, x_bwd: &Tensor) -> Result<PackedWordOutputs> {
        let (b, w, d) = x_bwd.dims3()?;
        if d != self.d_in {
            bail!("PackedSyntaxHead: expected input dim {}, got {d}", self.d_in);
        }
        let flat = x_bwd.reshape((b * w, d))?;
        let proj = self
            .w_packed
            .forward_2d(&flat)?
            .broadcast_add(&self.b_packed.unsqueeze(0)?)?
            .reshape((b, w, PACKED_OUT_DIM))?;

        Ok(PackedWordOutputs {
            p_head: proj.narrow(2, 0, SEM_DIM)?,
            p_mod: proj.narrow(2, 256, SEM_DIM)?,
            aux_polar: proj.narrow(2, 512, POLAR_DIM)?,
            aux_clause: proj.narrow(2, 528, CLAUSE_DIM)?,
            q_arc: proj.narrow(2, 544, BIAFFINE_RANK)?,
            k_arc: proj.narrow(2, 608, BIAFFINE_RANK)?,
            q_rel: proj.narrow(2, 672, BIAFFINE_RANK)?,
            k_rel: proj.narrow(2, 736, BIAFFINE_RANK)?,
            upos_8: proj.narrow(2, 800, 8)?,
            role_6: proj.narrow(2, 808, 6)?,
            lemma_op_8: proj.narrow(2, 814, 8)?,
            clause_4: proj.narrow(2, 822, 4)?,
            polarity_3: proj.narrow(2, 826, 3)?,
            bio_2: proj.narrow(2, 829, 2)?,
        })
    }

    /// Computes `[B, W, W+1]` arc log-potentials where head column `0` is virtual ROOT.
    pub fn score_arcs(&self, q_arc: &Tensor, k_arc: &Tensor) -> Result<Tensor> {
        let (b, w, r) = q_arc.dims3()?;
        let scale = 1.0 / (r as f64).sqrt();
        let root_k = self.root_arc_k.broadcast_as((b, 1, r))?;
        let all_k = Tensor::cat(&[&root_k, k_arc], 1)?;
        let scores = (q_arc.matmul(&all_k.transpose(1, 2)?)? * scale)?;

        // Relative distance bias over clip(j - i, -16, +16), index 0 is ROOT (bias 0).
        let mut rel = vec![0.0f32; w * (w + 1)];
        for i in 0..w {
            for j in 0..w {
                let d = ((j as isize) - (i as isize)).clamp(-REL_BIAS_WINDOW, REL_BIAS_WINDOW);
                rel[i * (w + 1) + (j + 1)] = self.arc_rel_bias[(d + REL_BIAS_WINDOW) as usize];
            }
        }
        let rel_t = Tensor::from_vec(rel, (1, w, w + 1), q_arc.device())?;
        scores.broadcast_add(&rel_t)
    }

    /// Evaluates `[8, 64, 64]` bilinear `deprel_8` logits strictly on decoded `(child, head)`
    /// pairs (`W` per sentence instead of `W^2`), avoiding a 3D intermediate allocation.
    pub fn score_deprel_for_heads(
        &self,
        q_rel: &Tensor,
        k_rel: &Tensor,
        heads: &[Vec<usize>],
    ) -> Result<Vec<Vec<[f32; NUM_DEPREL]>>> {
        let (b, w, r) = q_rel.dims3()?;
        if heads.len() != b {
            bail!("score_deprel_for_heads: batch {} != heads {}", b, heads.len());
        }
        let q_cpu = q_rel.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
        let k_cpu = k_rel.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
        let root_cpu = self
            .root_rel_k
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .reshape((r,))?
            .to_vec1::<f32>()?;
        let u_cpu = self
            .deprel_u
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .reshape((NUM_DEPREL, r * r))?;
        let q_vec = q_cpu.flatten_all()?.to_vec1::<f32>()?;
        let k_vec = k_cpu.flatten_all()?.to_vec1::<f32>()?;
        let u_vec = u_cpu.flatten_all()?.to_vec1::<f32>()?;

        let mut out = Vec::with_capacity(b);
        for (bi, h_row) in heads.iter().enumerate() {
            let wc = h_row.len().min(w);
            let mut sent = Vec::with_capacity(wc);
            for (ci, &head_1based) in h_row.iter().take(wc).enumerate() {
                let q = &q_vec[(bi * w + ci) * r..(bi * w + ci + 1) * r];
                let k: &[f32] = if head_1based == 0 {
                    &root_cpu
                } else {
                    let hi = (head_1based - 1).min(w - 1);
                    &k_vec[(bi * w + hi) * r..(bi * w + hi + 1) * r]
                };
                let mut logits = [0.0f32; NUM_DEPREL];
                for (rel_idx, slot) in logits.iter_mut().enumerate() {
                    let u_mat = &u_vec[rel_idx * r * r..(rel_idx + 1) * r * r];
                    let mut acc = 0.0f32;
                    for a in 0..r {
                        let qa = q[a];
                        let row = &u_mat[a * r..(a + 1) * r];
                        let mut dot = 0.0f32;
                        for j in 0..r {
                            dot = row[j].mul_add(k[j], dot);
                        }
                        acc = qa.mul_add(dot, acc);
                    }
                    *slot = acc;
                }
                sent.push(logits);
            }
            out.push(sent);
        }
        Ok(out)
    }
}

/// Full Direction B runtime encoder: PR 3 (`q8_sif_segpool`) -> PR 2 (`bidir_dwconv1d_norm`) ->
/// PR 0 (`PackedSyntaxHead`) with zero intermediate host roundtrips.
#[derive(Clone)]
pub struct StaticNmsEncoder {
    pub d_model: usize,
    pub vocab_size: usize,
    pub vocab_q8: Arc<QTensor>,
    pub sif_weights: Tensor,
    pub oov_char_scale: Tensor,
    pub gate_beta: [f32; 4],
    pub subword_gate: Tensor,
    pub dw_weight: Tensor,
    pub dw_bias: Tensor,
    pub local_gate: Tensor,
    pub rms_weight: Tensor,
    pub head: PackedSyntaxHead,
    pub norm_eps: f32,
}

impl StaticNmsEncoder {
    /// Loads all Direction B tensors from `stanza_static_nms_v2.safetensors`.
    ///
    /// # Safety
    /// Uses memory-mapped file I/O via `MmapedSafetensors::new`.
    pub unsafe fn load_mmap(path: &Path, device: &Device) -> Result<Self> {
        let st = MmapedSafetensors::new(path)?;
        let sif_weights = st.load("vocab.sif_weights", device)?.to_dtype(DType::F32)?;
        let vocab_size = sif_weights.dim(0)?;
        let subword_gate = st
            .load("stem.subword_gate.weight", device)?
            .to_dtype(DType::F32)?;
        let d_model = subword_gate.dim(0)?;
        let vocab_q8 = load_q8_tensor_checked(&st, "vocab.table.q8_0", vocab_size, d_model, device)?;
        let oov_char_scale = st.load("oov.char_scale", device)?.to_dtype(DType::F32)?;
        let beta_v = st
            .load("oov.gate_beta", &Device::Cpu)?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        if beta_v.len() != 4 {
            bail!("StaticNmsEncoder: oov.gate_beta len {} != 4", beta_v.len());
        }
        let gate_beta = [beta_v[0], beta_v[1], beta_v[2], beta_v[3]];
        let dw_weight = st.load("conv.dw_taps.weight", device)?.to_dtype(DType::F32)?;
        let dw_bias = st.load("conv.dw_taps.bias", device)?.to_dtype(DType::F32)?;
        let local_gate = st.load("conv.local_gate", device)?.to_dtype(DType::F32)?;
        let rms_weight = st.load("conv.rms_norm.weight", device)?.to_dtype(DType::F32)?;
        drop(st);
        let head = PackedSyntaxHead::load_mmap(path, d_model, device)?;
        Ok(Self {
            d_model,
            vocab_size,
            vocab_q8,
            sif_weights,
            oov_char_scale,
            gate_beta,
            subword_gate,
            dw_weight,
            dw_bias,
            local_gate,
            rms_weight,
            head,
            norm_eps: 1e-6,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch(
        &self,
        sub_ids: &Tensor,
        word_ptr: &Tensor,
        word_lens: Option<&Tensor>,
        word_feats: Option<&Tensor>,
        oov_vec: Option<&Tensor>,
        b: usize,
        w: usize,
    ) -> Result<PackedWordOutputs> {
        let pooled = q8_sif_segpool(
            &self.vocab_q8,
            sub_ids,
            word_ptr,
            Some(&self.sif_weights),
            Some(&self.subword_gate),
            word_feats,
            oov_vec,
            Some(&self.oov_char_scale),
            self.gate_beta,
            b,
            w,
        )?;
        let conv = bidir_dwconv1d_norm(
            &pooled,
            word_lens,
            &self.dw_weight,
            Some(&self.dw_bias),
            Some(&self.local_gate),
            Some(&self.rms_weight),
            self.norm_eps,
        )?;
        self.head.forward_words(&conv)
    }
}
