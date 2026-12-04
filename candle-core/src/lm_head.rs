//! Lossless `lm_head` Fused Tile Argmax + Mean-Centered Cauchy-Schwarz (CS) Guard.
//!
//! - Mode A (`fused_linear_argmax_cs`): 2-Stage dense tile matmul + in-register argmax + CS guard
//!   with **0 bytes** of `[M, V]` logits materialization on CUDA and ROCm.
//! - Mode B (`logits_argmax_cs`): 1-Stage argmax + `core_ids` remap + CS guard directly over
//!   quantized `QMatMul` sub-logits `[M, V_core]` without expanding to `[M, V_full]`.

use crate::accel::lm_head::{
    self as lmh, better_argmax, cpu_fused_bank_top2_cs_f32, cpu_logits_bank_top2_cs_f32,
    pack_bank_top2_row, unpack_bank_top2_u32, BankTop2Row,
};
#[cfg(any(feature = "cuda", feature = "rocm", feature = "vulkan"))]
use crate::op::BackpropOp;
#[cfg(any(feature = "cuda", feature = "rocm", feature = "vulkan"))]
use crate::storage::Storage;
#[cfg(any(feature = "cuda", feature = "rocm", feature = "vulkan"))]
use crate::tensor::from_storage;
use crate::{bail, DType, Device, Layout, Result, Tensor};

/// Precomputed Mean-Centered Cauchy-Schwarz (CS) upper bound over the pruned REST vocabulary.
///
/// For any hidden state `x`:
///   `max_{r in R} (x · w_r + b_r) <= x · mu_rest + ||x||_2 * w_rest_bound + b_rest_max`
#[derive(Clone, Debug)]
pub struct CsGuardParams {
    /// Mean weight vector of REST vocab rows: shape `[K]`, `DType::F32`.
    pub mu_rest: Tensor,
    /// `(1 + safety_margin) * max_{r in R} ||w_r - mu_rest||_2` (rounding safety margin >= 1e-3).
    pub w_rest_bound: f32,
    /// Maximum bias across REST vocab rows (`0.0` when there is no bias).
    pub b_rest_max: f32,
}

impl CsGuardParams {
    /// Precomputes `mu_rest`, centered max norm bound (with `safety_margin.max(1e-3)`),
    /// and `b_rest_max` once from dense REST weight `[V_rest, K]`.
    pub fn from_rest_weight(
        w_rest: &Tensor,
        b_rest: Option<&Tensor>,
        safety_margin: f32,
    ) -> Result<Self> {
        let (v_rest, _k) = w_rest.dims2()?;
        if v_rest == 0 {
            bail!("CsGuardParams::from_rest_weight: w_rest must have at least 1 row");
        }
        let w_f32 = w_rest.to_dtype(DType::F32)?;
        let mu_rest = w_f32.mean(0)?.contiguous()?;
        let centered = w_f32.broadcast_sub(&mu_rest)?;
        let max_norm = centered
            .sqr()?
            .sum(1)?
            .sqrt()?
            .max(0)?
            .to_scalar::<f32>()?;
        let b_rest_max = match b_rest {
            Some(b) => b.to_dtype(DType::F32)?.max(0)?.to_scalar::<f32>()?,
            None => 0.0,
        };
        Ok(Self {
            mu_rest,
            w_rest_bound: max_norm * (1.0 + safety_margin.max(1e-3)),
            b_rest_max,
        })
    }

    /// Precomputes `mu_rest` and `w_rest_bound` from a quantized REST weight `[V_rest, K]` using
    /// the exact dequantized rows (`dequantize_rows_to` in bounded chunks), guaranteeing zero
    /// false-negative REST rescues even with quantized weights.
    pub fn from_quant_rest_weight(
        q_rest: &crate::quantized::QTensor,
        b_rest: Option<&Tensor>,
        safety_margin: f32,
        device: &Device,
    ) -> Result<Self> {
        let (v_rest, k) = q_rest.shape().dims2()?;
        if v_rest == 0 {
            bail!("CsGuardParams::from_quant_rest_weight: q_rest must have at least 1 row");
        }
        const CHUNK: usize = 4096;
        // Backends without native row-range dequantization (Vulkan/Metal) would otherwise
        // dequantize the full matrix on every chunk (2 * ceil(V/4096) times); dequantize once
        // and slice chunks from it (`Q5-F02` / `Q5-O03`).
        let supports_row_range = matches!(
            q_rest.storage(),
            crate::quantized::QStorage::Cuda(_)
                | crate::quantized::QStorage::Rocm(_)
                | crate::quantized::QStorage::Cpu(_)
        );
        let full_w = if supports_row_range {
            None
        } else {
            Some(q_rest.dequantize_to(DType::F32, device)?)
        };
        let get_chunk = |r0: usize, rn: usize| -> Result<Tensor> {
            match &full_w {
                Some(w) => w.narrow(0, r0, rn),
                None => q_rest.dequantize_rows_to(r0, rn, DType::F32, device),
            }
        };
        let mut sum = Tensor::zeros((k,), DType::F32, device)?;
        let mut r0 = 0usize;
        while r0 < v_rest {
            let rn = (v_rest - r0).min(CHUNK);
            let w_chunk = get_chunk(r0, rn)?;
            sum = (sum + w_chunk.sum(0)?)?;
            r0 += rn;
        }
        let mu_rest = (sum / (v_rest as f64))?.contiguous()?;
        let mut max_chunks: Vec<Tensor> = Vec::with_capacity(v_rest.div_ceil(CHUNK));
        let mut r0 = 0usize;
        while r0 < v_rest {
            let rn = (v_rest - r0).min(CHUNK);
            let w_chunk = get_chunk(r0, rn)?;
            let c_max = w_chunk
                .broadcast_sub(&mu_rest)?
                .sqr()?
                .sum(1)?
                .sqrt()?
                .max(0)?;
            max_chunks.push(c_max);
            r0 += rn;
        }
        let max_norm = if max_chunks.len() == 1 {
            max_chunks[0].to_scalar::<f32>()?
        } else {
            Tensor::stack(&max_chunks, 0)?.max(0)?.to_scalar::<f32>()?
        };
        let b_rest_max = match b_rest {
            Some(b) => b.to_dtype(DType::F32)?.max(0)?.to_scalar::<f32>()?,
            None => 0.0,
        };
        Ok(Self {
            mu_rest,
            w_rest_bound: max_norm * (1.0 + safety_margin.max(1e-3)),
            b_rest_max,
        })
    }
}

/// Output of `fused_linear_argmax_cs` and `logits_argmax_cs`.
#[derive(Clone, Debug)]
pub struct ArgmaxCsOutput {
    /// Selected (or `core_ids`-remapped) token IDs: shape `[M]`, `DType::U32`.
    pub ids: Tensor,
    /// Winning CORE logit value per row: shape `[M]`, `DType::F32`.
    pub max_vals: Option<Tensor>,
    /// Per-row REST rescue flag (`0` = guaranteed exact, `1` = must evaluate REST): `[M]`, `DType::U8`.
    pub rescue_mask: Option<Tensor>,
}

impl ArgmaxCsOutput {
    /// Downloads `ids` and (when present) `rescue_mask` in a single D2H transfer by concatenating
    /// `[ids, mask.to_dtype(U32)]` on-device before calling `to_vec1::<u32>()` (`P1-5` / `Q5-O02`).
    /// Eliminates one host-device synchronization round-trip per decode token on the common
    /// no-rescue fast path.
    pub fn download_ids_and_mask(&self) -> Result<(Vec<u32>, Option<Vec<u8>>)> {
        match self.rescue_mask.as_ref() {
            None => Ok((self.ids.to_vec1::<u32>()?, None)),
            Some(mask_t) => {
                let m = self.ids.elem_count();
                if m == 0 {
                    return Ok((Vec::new(), Some(Vec::new())));
                }
                let packed = Tensor::cat(
                    &[
                        &self.ids.flatten_all()?,
                        &mask_t.flatten_all()?.to_dtype(DType::U32)?,
                    ],
                    0,
                )?
                .to_vec1::<u32>()?;
                let ids = packed[..m].to_vec();
                let mask: Vec<u8> = packed[m..].iter().map(|&v| u8::from(v != 0)).collect();
                Ok((ids, Some(mask)))
            }
        }
    }
}

fn check_float_dtype(dt: DType, op: &str) -> Result<()> {
    match dt {
        DType::F32 | DType::F16 | DType::BF16 => Ok(()),
        other => bail!("{op}: unsupported dtype {other:?}"),
    }
}

fn uniform_row_stride(layout: &Layout) -> Option<usize> {
    let dims = layout.dims();
    let strides = layout.stride();
    let rank = dims.len();
    if rank == 0 || strides[rank - 1] != 1 {
        return None;
    }
    if rank == 1 {
        return Some(dims[0]);
    }
    let row_stride = strides[rank - 2];
    let mut expected = row_stride;
    for axis in (0..rank - 2).rev() {
        expected = expected.checked_mul(dims[axis + 1])?;
        if strides[axis] != expected {
            return None;
        }
    }
    Some(row_stride)
}

/// Mode A: Dense `lm_head` fused tile matmul + in-register argmax + optional CS guard.
///
/// - `hidden`: `[..., K]` (`F32` / `F16` / `BF16`).
/// - `weight`: `[V_core, K]` (`F32` / `F16` / `BF16`).
/// - `bias`: optional `[V_core]`.
/// - `core_ids`: optional `[V_core]` (`U32`) mapping local core indices to full vocabulary IDs.
/// - `cs_guard`: optional [`CsGuardParams`] for lossless REST rescue detection.
pub fn fused_linear_argmax_cs(
    hidden: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    core_ids: Option<&Tensor>,
    cs_guard: Option<&CsGuardParams>,
) -> Result<ArgmaxCsOutput> {
    let dev = hidden.device().clone();
    let dtype = hidden.dtype();
    check_float_dtype(dtype, "fused_linear_argmax_cs")?;
    let (v_valid, k) = weight.dims2()?;
    if hidden.dims().is_empty() || *hidden.dims().last().unwrap() != k {
        bail!(
            "fused_linear_argmax_cs: hidden shape {:?} incompatible with weight [{v_valid}, {k}]",
            hidden.dims()
        );
    }
    let m = hidden.elem_count() / k.max(1);

    let x_c = hidden.contiguous()?;
    let w_c = if weight.dtype() == dtype && weight.device().location() == dev.location() {
        weight.contiguous()?
    } else {
        weight.to_device(&dev)?.to_dtype(dtype)?.contiguous()?
    };
    let bias_f32 = match bias {
        Some(b) => {
            if b.dims() != [v_valid] {
                bail!(
                    "fused_linear_argmax_cs: bias shape {:?} != [{v_valid}]",
                    b.dims()
                );
            }
            Some(b.to_device(&dev)?.to_dtype(DType::F32)?.contiguous()?)
        }
        None => None,
    };
    let cids_u32 = match core_ids {
        Some(c) => {
            if c.dims() != [v_valid] {
                bail!(
                    "fused_linear_argmax_cs: core_ids shape {:?} != [{v_valid}]",
                    c.dims()
                );
            }
            Some(c.to_device(&dev)?.to_dtype(DType::U32)?.contiguous()?)
        }
        None => None,
    };
    let (mu_f32, w_bound, b_max, check_cs) = match cs_guard {
        Some(g) => {
            if g.mu_rest.dims() != [k] {
                bail!(
                    "fused_linear_argmax_cs: mu_rest shape {:?} != [{k}]",
                    g.mu_rest.dims()
                );
            }
            (
                Some(g.mu_rest.to_device(&dev)?.to_dtype(DType::F32)?.contiguous()?),
                g.w_rest_bound,
                g.b_rest_max,
                true,
            )
        }
        None => (None, 0.0f32, 0.0f32, false),
    };

    match &dev {
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => {
            let (xs, xl) = x_c.storage_and_layout();
            let (ws, wl) = w_c.storage_and_layout();
            let (Storage::Cuda(xc), Storage::Cuda(wc)) = (&*xs, &*ws) else {
                unreachable!()
            };
            let bg = bias_f32.as_ref().map(|t| t.storage_and_layout());
            let cg = cids_u32.as_ref().map(|t| t.storage_and_layout());
            let mg = mu_f32.as_ref().map(|t| t.storage_and_layout());
            let b_arg = bg.as_ref().map(|(s, l)| match &**s {
                Storage::Cuda(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let c_arg = cg.as_ref().map(|(s, l)| match &**s {
                Storage::Cuda(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let m_arg = mg.as_ref().map(|(s, l)| match &**s {
                Storage::Cuda(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let (id_s, val_s, res_s) = xc.fused_linear_argmax_cs(
                xl.start_offset(),
                wc,
                wl.start_offset(),
                b_arg,
                c_arg,
                m_arg,
                w_bound,
                b_max,
                check_cs,
                m,
                v_valid,
                k,
            )?;
            Ok(ArgmaxCsOutput {
                ids: from_storage(Storage::Cuda(id_s), (m,), BackpropOp::none(), false),
                max_vals: Some(from_storage(
                    Storage::Cuda(val_s),
                    (m,),
                    BackpropOp::none(),
                    false,
                )),
                rescue_mask: if check_cs {
                    Some(from_storage(
                        Storage::Cuda(res_s),
                        (m,),
                        BackpropOp::none(),
                        false,
                    ))
                } else {
                    None
                },
            })
        }
        #[cfg(feature = "rocm")]
        Device::Rocm(_) => {
            let (xs, xl) = x_c.storage_and_layout();
            let (ws, wl) = w_c.storage_and_layout();
            let (Storage::Rocm(xr), Storage::Rocm(wr)) = (&*xs, &*ws) else {
                unreachable!()
            };
            let bg = bias_f32.as_ref().map(|t| t.storage_and_layout());
            let cg = cids_u32.as_ref().map(|t| t.storage_and_layout());
            let mg = mu_f32.as_ref().map(|t| t.storage_and_layout());
            let b_arg = bg.as_ref().map(|(s, l)| match &**s {
                Storage::Rocm(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let c_arg = cg.as_ref().map(|(s, l)| match &**s {
                Storage::Rocm(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let m_arg = mg.as_ref().map(|(s, l)| match &**s {
                Storage::Rocm(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let (id_s, val_s, res_s) = xr.fused_linear_argmax_cs(
                xl.start_offset(),
                wr,
                wl.start_offset(),
                b_arg,
                c_arg,
                m_arg,
                w_bound,
                b_max,
                check_cs,
                m,
                v_valid,
                k,
            )?;
            Ok(ArgmaxCsOutput {
                ids: from_storage(Storage::Rocm(id_s), (m,), BackpropOp::none(), false),
                max_vals: Some(from_storage(
                    Storage::Rocm(val_s),
                    (m,),
                    BackpropOp::none(),
                    false,
                )),
                rescue_mask: if check_cs {
                    Some(from_storage(
                        Storage::Rocm(res_s),
                        (m,),
                        BackpropOp::none(),
                        false,
                    ))
                } else {
                    None
                },
            })
        }
        #[cfg(feature = "vulkan")]
        Device::Vulkan(vdev) if crate::vulkan_backend::decoder_ops::vk_fused_ready(vdev) => {
            let (xs, xl) = x_c.storage_and_layout();
            let (ws, wl) = w_c.storage_and_layout();
            let (Storage::Vulkan(xv), Storage::Vulkan(wv)) = (&*xs, &*ws) else {
                unreachable!()
            };
            let bg = bias_f32.as_ref().map(|t| t.storage_and_layout());
            let cg = cids_u32.as_ref().map(|t| t.storage_and_layout());
            let mg = mu_f32.as_ref().map(|t| t.storage_and_layout());
            let b_arg = bg.as_ref().map(|(s, l)| match &**s {
                Storage::Vulkan(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let c_arg = cg.as_ref().map(|(s, l)| match &**s {
                Storage::Vulkan(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let m_arg = mg.as_ref().map(|(s, l)| match &**s {
                Storage::Vulkan(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let (id_s, val_s, res_s) = xv.fused_linear_argmax_cs(
                xl.start_offset(),
                wv,
                wl.start_offset(),
                b_arg,
                c_arg,
                m_arg,
                w_bound,
                b_max,
                check_cs,
                m,
                v_valid,
                k,
            )?;
            Ok(ArgmaxCsOutput {
                ids: from_storage(Storage::Vulkan(id_s), (m,), BackpropOp::none(), false),
                max_vals: Some(from_storage(
                    Storage::Vulkan(val_s),
                    (m,),
                    BackpropOp::none(),
                    false,
                )),
                rescue_mask: if check_cs {
                    Some(from_storage(
                        Storage::Vulkan(res_s),
                        (m,),
                        BackpropOp::none(),
                        false,
                    ))
                } else {
                    None
                },
            })
        }
        _ => {
            // Chunked matmul + deterministic tie-break fallback (keeps logits memory tiny).
            let x_2d = x_c.reshape((m, k))?.to_dtype(DType::F32)?;
            let mut best_v = vec![f32::NEG_INFINITY; m];
            let mut best_i = vec![u32::MAX; m];
            const CHUNK_V: usize = 4096;
            let mut v0 = 0usize;
            while v0 < v_valid {
                let vn = (v_valid - v0).min(CHUNK_V);
                let wt = w_c.narrow(0, v0, vn)?.to_dtype(DType::F32)?.t()?;
                let mut chunk = x_2d.matmul(&wt)?;
                if let Some(ref b) = bias_f32 {
                    chunk = chunk.broadcast_add(&b.narrow(0, v0, vn)?.unsqueeze(0)?)?;
                }
                let cvec = chunk
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                for r in 0..m {
                    let row = &cvec[r * vn..(r + 1) * vn];
                    for (j, &val) in row.iter().enumerate() {
                        let gi = (v0 + j) as u32;
                        if better_argmax(val, gi, best_v[r], best_i[r]) {
                            best_v[r] = val;
                            best_i[r] = gi;
                        }
                    }
                }
                v0 += vn;
            }
            let cids_vec = match &cids_u32 {
                Some(c) => Some(c.to_device(&Device::Cpu)?.to_vec1::<u32>()?),
                None => None,
            };
            let out_ids: Vec<u32> = best_i
                .iter()
                .map(|&idx| match &cids_vec {
                    Some(c) if (idx as usize) < c.len() => c[idx as usize],
                    _ => idx,
                })
                .collect();
            let rescue = if check_cs {
                let x_cpu = x_2d.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
                let mu_cpu = match &mu_f32 {
                    Some(mu) => Some(mu.to_device(&Device::Cpu)?.to_vec1::<f32>()?),
                    None => None,
                };
                let mut mask = vec![0u8; m];
                for r in 0..m {
                    let xr = &x_cpu[r * k..(r + 1) * k];
                    let mut xx = 0.0f32;
                    let mut xm = 0.0f32;
                    for kk in 0..k {
                        let hv = xr[kk];
                        xx = hv.mul_add(hv, xx);
                        if let Some(ref mu) = mu_cpu {
                            xm = hv.mul_add(mu[kk], xm);
                        }
                    }
                    let upper = xx.sqrt().mul_add(w_bound, xm) + b_max;
                    mask[r] = u8::from(best_v[r] < upper);
                }
                Some(Tensor::from_vec(mask, (m,), &dev)?)
            } else {
                None
            };
            Ok(ArgmaxCsOutput {
                ids: Tensor::from_vec(out_ids, (m,), &dev)?,
                max_vals: Some(Tensor::from_vec(best_v, (m,), &dev)?),
                rescue_mask: rescue,
            })
        }
    }
}

/// Quantized Mode A: Fused quantized `lm_head` matmul + in-register argmax + optional CS guard.
///
/// - On CUDA and ROCm with `Q8_0 | Q4_0 | Q4K | Q5K | Q6K` weights, executes the single-source
///   `w8a16_lm{1,8}_*` (tiled in 8-row strips for `M > 8`) + `lm_stage2_reduce_cs_*` kernels with
///   **0 bytes** of `[M, V]` logits materialization.
/// - On other backends or formats, computes exact quantized sub-logits via `QTensor::forward_exact`
///   and reduces them via [`logits_argmax_cs`] (Mode B, GPU-accelerated on CUDA, ROCm, and Vulkan).
pub fn fused_quant_argmax_cs(
    hidden: &Tensor,
    qweight: &crate::quantized::QTensor,
    bias: Option<&Tensor>,
    core_ids: Option<&Tensor>,
    cs_guard: Option<&CsGuardParams>,
) -> Result<ArgmaxCsOutput> {
    let dev = hidden.device().clone();
    let dtype = hidden.dtype();
    check_float_dtype(dtype, "fused_quant_argmax_cs")?;
    let (v_valid, k) = qweight.shape().dims2()?;
    if hidden.dims().is_empty() || *hidden.dims().last().unwrap() != k {
        bail!(
            "fused_quant_argmax_cs: hidden shape {:?} incompatible with weight [{v_valid}, {k}]",
            hidden.dims()
        );
    }
    let m = hidden.elem_count() / k.max(1);

    #[cfg(feature = "rocm")]
    if let (Device::Rocm(_), crate::quantized::QStorage::Rocm(qr)) = (&dev, qweight.storage()) {
        let q_sfx = match qr.dtype() {
            crate::quantized::GgmlDType::Q8_0 => Some("q8_0"),
            crate::quantized::GgmlDType::Q4_0 => Some("q4_0"),
            crate::quantized::GgmlDType::Q4K => Some("q4k"),
            crate::quantized::GgmlDType::Q5K => Some("q5k"),
            crate::quantized::GgmlDType::Q6K => Some("q6k"),
            _ => None,
        };
        let bs = qr.dtype().block_size();
        if let Some(q_sfx) = q_sfx {
            if k.is_multiple_of(bs) && qweight.device().same_device(&dev) {
                let esz = dtype.size_in_bytes();
                let x_c = if hidden.is_contiguous()
                    && (hidden.layout().start_offset() * esz).is_multiple_of(16)
                {
                    hidden.clone()
                } else {
                    hidden.force_contiguous()?
                };
                let bias_f32 = match bias {
                    Some(b) => {
                        if b.dims() != [v_valid] {
                            bail!("fused_quant_argmax_cs: bias shape {:?} != [{v_valid}]", b.dims());
                        }
                        Some(b.to_device(&dev)?.to_dtype(DType::F32)?.contiguous()?)
                    }
                    None => None,
                };
                let cids_u32 = match core_ids {
                    Some(c) => {
                        if c.dims() != [v_valid] {
                            bail!("fused_quant_argmax_cs: core_ids shape {:?} != [{v_valid}]", c.dims());
                        }
                        Some(c.to_device(&dev)?.to_dtype(DType::U32)?.contiguous()?)
                    }
                    None => None,
                };
                let (mu_f32, w_bound, b_max, check_cs) = match cs_guard {
                    Some(g) => {
                        if g.mu_rest.dims() != [k] {
                            bail!("fused_quant_argmax_cs: mu_rest shape {:?} != [{k}]", g.mu_rest.dims());
                        }
                        (
                            Some(g.mu_rest.to_device(&dev)?.to_dtype(DType::F32)?.contiguous()?),
                            g.w_rest_bound,
                            g.b_rest_max,
                            true,
                        )
                    }
                    None => (None, 0.0f32, 0.0f32, false),
                };

                let (xs, xl) = x_c.storage_and_layout();
                let Storage::Rocm(xr) = &*xs else {
                    unreachable!()
                };
                let bg = bias_f32.as_ref().map(|t| t.storage_and_layout());
                let cg = cids_u32.as_ref().map(|t| t.storage_and_layout());
                let mg = mu_f32.as_ref().map(|t| t.storage_and_layout());
                let b_arg = bg.as_ref().map(|(s, l)| match &**s {
                    Storage::Rocm(c) => (c, l.start_offset()),
                    _ => unreachable!(),
                });
                let c_arg = cg.as_ref().map(|(s, l)| match &**s {
                    Storage::Rocm(c) => (c, l.start_offset()),
                    _ => unreachable!(),
                });
                let m_arg = mg.as_ref().map(|(s, l)| match &**s {
                    Storage::Rocm(c) => (c, l.start_offset()),
                    _ => unreachable!(),
                });
                let row_bytes = (k / bs) * qr.dtype().type_size();
                let (id_s, val_s, res_s) = xr.fused_quant_argmax_cs(
                    xl.start_offset(),
                    qr.device_ptr()?,
                    q_sfx,
                    row_bytes,
                    b_arg,
                    c_arg,
                    m_arg,
                    w_bound,
                    b_max,
                    check_cs,
                    m,
                    v_valid,
                    k,
                )?;
                return Ok(ArgmaxCsOutput {
                    ids: from_storage(Storage::Rocm(id_s), (m,), BackpropOp::none(), false),
                    max_vals: Some(from_storage(
                        Storage::Rocm(val_s),
                        (m,),
                        BackpropOp::none(),
                        false,
                    )),
                    rescue_mask: if check_cs {
                        Some(from_storage(
                            Storage::Rocm(res_s),
                            (m,),
                            BackpropOp::none(),
                            false,
                        ))
                    } else {
                        None
                    },
                });
            }
        }
    }

    #[cfg(feature = "cuda")]
    if let (Device::Cuda(_), crate::quantized::QStorage::Cuda(qc)) = (&dev, qweight.storage()) {
        if crate::quantized::w8a16::mv_supported(qc.dtype())
            && k.is_multiple_of(qc.dtype().block_size())
            && qweight.device().same_device(&dev)
        {
            let esz = dtype.size_in_bytes();
            let x_c = if hidden.is_contiguous()
                && (hidden.layout().start_offset() * esz).is_multiple_of(16)
            {
                hidden.clone()
            } else {
                hidden.force_contiguous()?
            };
            let bias_f32 = match bias {
                Some(b) => {
                    if b.dims() != [v_valid] {
                        bail!("fused_quant_argmax_cs: bias shape {:?} != [{v_valid}]", b.dims());
                    }
                    Some(b.to_device(&dev)?.to_dtype(DType::F32)?.contiguous()?)
                }
                None => None,
            };
            let cids_u32 = match core_ids {
                Some(c) => {
                    if c.dims() != [v_valid] {
                        bail!("fused_quant_argmax_cs: core_ids shape {:?} != [{v_valid}]", c.dims());
                    }
                    Some(c.to_device(&dev)?.to_dtype(DType::U32)?.contiguous()?)
                }
                None => None,
            };
            let (mu_f32, w_bound, b_max, check_cs) = match cs_guard {
                Some(g) => {
                    if g.mu_rest.dims() != [k] {
                        bail!("fused_quant_argmax_cs: mu_rest shape {:?} != [{k}]", g.mu_rest.dims());
                    }
                    (
                        Some(g.mu_rest.to_device(&dev)?.to_dtype(DType::F32)?.contiguous()?),
                        g.w_rest_bound,
                        g.b_rest_max,
                        true,
                    )
                }
                None => (None, 0.0f32, 0.0f32, false),
            };

            let (xs, xl) = x_c.storage_and_layout();
            let Storage::Cuda(xc) = &*xs else {
                unreachable!()
            };
            let bg = bias_f32.as_ref().map(|t| t.storage_and_layout());
            let cg = cids_u32.as_ref().map(|t| t.storage_and_layout());
            let mg = mu_f32.as_ref().map(|t| t.storage_and_layout());
            let b_arg = bg.as_ref().map(|(s, l)| match &**s {
                Storage::Cuda(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let c_arg = cg.as_ref().map(|(s, l)| match &**s {
                Storage::Cuda(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let m_arg = mg.as_ref().map(|(s, l)| match &**s {
                Storage::Cuda(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let bs = qc.dtype().block_size();
            let row_bytes = (k / bs) * qc.dtype().type_size();
            let (id_s, val_s, res_s) = xc.fused_quant_argmax_cs(
                xl.start_offset(),
                qc.data_slice(),
                qc.dtype(),
                row_bytes,
                b_arg,
                c_arg,
                m_arg,
                w_bound,
                b_max,
                check_cs,
                m,
                v_valid,
                k,
            )?;
            return Ok(ArgmaxCsOutput {
                ids: from_storage(Storage::Cuda(id_s), (m,), BackpropOp::none(), false),
                max_vals: Some(from_storage(
                    Storage::Cuda(val_s),
                    (m,),
                    BackpropOp::none(),
                    false,
                )),
                rescue_mask: if check_cs {
                    Some(from_storage(
                        Storage::Cuda(res_s),
                        (m,),
                        BackpropOp::none(),
                        false,
                    ))
                } else {
                    None
                },
            });
        }
    }

    let x_2d = hidden.contiguous()?.reshape((m, k))?;
    let mut sub_logits = qweight.forward_exact(&x_2d)?;
    if let Some(b) = bias {
        if b.dims() != [v_valid] {
            bail!("fused_quant_argmax_cs: bias shape {:?} != [{v_valid}]", b.dims());
        }
        let b_dev = b.to_device(&dev)?.to_dtype(sub_logits.dtype())?;
        sub_logits = sub_logits.broadcast_add(&b_dev.unsqueeze(0)?)?;
    }
    logits_argmax_cs(&sub_logits, Some(&x_2d), core_ids, cs_guard)
}

/// Mode B: 1-Stage Argmax + `core_ids` Remap + Mean-Centered CS Guard directly over
/// precomputed `sub_logits [..., V_core]` (e.g. GGUF `QMatMul` output).
pub fn logits_argmax_cs(
    sub_logits: &Tensor,
    hidden: Option<&Tensor>,
    core_ids: Option<&Tensor>,
    cs_guard: Option<&CsGuardParams>,
) -> Result<ArgmaxCsOutput> {
    let dev = sub_logits.device().clone();
    let l_dtype = sub_logits.dtype();
    check_float_dtype(l_dtype, "logits_argmax_cs")?;
    if sub_logits.dims().is_empty() {
        bail!("logits_argmax_cs: sub_logits must have rank >= 1");
    }
    let v_valid = *sub_logits.dims().last().unwrap();
    let m = sub_logits.elem_count() / v_valid.max(1);

    let l_owned;
    #[allow(unused_variables)]
    let (l_ref, l_stride) = match uniform_row_stride(sub_logits.layout()) {
        Some(s) => (sub_logits, s),
        None => {
            l_owned = sub_logits.contiguous()?;
            (&l_owned, v_valid)
        }
    };

    let cids_u32 = match core_ids {
        Some(c) => {
            if c.dims() != [v_valid] {
                bail!(
                    "logits_argmax_cs: core_ids shape {:?} != [{v_valid}]",
                    c.dims()
                );
            }
            Some(c.to_device(&dev)?.to_dtype(DType::U32)?.contiguous()?)
        }
        None => None,
    };

    let check_cs = cs_guard.is_some();
    let (h_c, k) = match hidden {
        Some(h) => {
            check_float_dtype(h.dtype(), "logits_argmax_cs(hidden)")?;
            if h.dims().is_empty() {
                bail!("logits_argmax_cs: hidden must have rank >= 1");
            }
            let k = *h.dims().last().unwrap();
            let hm = h.elem_count() / k.max(1);
            if hm != m {
                bail!("logits_argmax_cs: hidden rows {hm} != logits rows {m}");
            }
            // Match supported (TL, TH) kernel combinations: (f32, f32|f16|bf16) or same dtype.
            let target_h_dt = if l_dtype == DType::F32 || h.dtype() == l_dtype {
                h.dtype()
            } else {
                l_dtype
            };
            let hc = if h.device().location() == dev.location() && h.dtype() == target_h_dt {
                h.contiguous()?
            } else {
                h.to_device(&dev)?.to_dtype(target_h_dt)?.contiguous()?
            };
            (Some(hc), k)
        }
        None => {
            if check_cs {
                bail!("logits_argmax_cs: hidden is required when cs_guard is Some");
            }
            (None, 0)
        }
    };

    let (mu_f32, w_bound, b_max) = match cs_guard {
        Some(g) => {
            if g.mu_rest.dims() != [k] {
                bail!(
                    "logits_argmax_cs: mu_rest shape {:?} != [{k}]",
                    g.mu_rest.dims()
                );
            }
            (
                Some(g.mu_rest.to_device(&dev)?.to_dtype(DType::F32)?.contiguous()?),
                g.w_rest_bound,
                g.b_rest_max,
            )
        }
        None => (None, 0.0f32, 0.0f32),
    };

    match &dev {
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => {
            let (ls, ll) = l_ref.storage_and_layout();
            let Storage::Cuda(lc) = &*ls else {
                unreachable!()
            };
            let cg = cids_u32.as_ref().map(|t| t.storage_and_layout());
            let hg = h_c.as_ref().map(|t| t.storage_and_layout());
            let mg = mu_f32.as_ref().map(|t| t.storage_and_layout());
            let c_arg = cg.as_ref().map(|(s, l)| match &**s {
                Storage::Cuda(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let h_arg = hg.as_ref().map(|(s, l)| match &**s {
                Storage::Cuda(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let m_arg = mg.as_ref().map(|(s, l)| match &**s {
                Storage::Cuda(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let (id_s, val_s, res_s) = lc.logits_argmax_cs(
                ll.start_offset(),
                l_stride,
                c_arg,
                h_arg,
                m_arg,
                w_bound,
                b_max,
                check_cs,
                m,
                v_valid,
                k,
            )?;
            Ok(ArgmaxCsOutput {
                ids: from_storage(Storage::Cuda(id_s), (m,), BackpropOp::none(), false),
                max_vals: Some(from_storage(
                    Storage::Cuda(val_s),
                    (m,),
                    BackpropOp::none(),
                    false,
                )),
                rescue_mask: if check_cs {
                    Some(from_storage(
                        Storage::Cuda(res_s),
                        (m,),
                        BackpropOp::none(),
                        false,
                    ))
                } else {
                    None
                },
            })
        }
        #[cfg(feature = "rocm")]
        Device::Rocm(_) => {
            let (ls, ll) = l_ref.storage_and_layout();
            let Storage::Rocm(lr) = &*ls else {
                unreachable!()
            };
            let cg = cids_u32.as_ref().map(|t| t.storage_and_layout());
            let hg = h_c.as_ref().map(|t| t.storage_and_layout());
            let mg = mu_f32.as_ref().map(|t| t.storage_and_layout());
            let c_arg = cg.as_ref().map(|(s, l)| match &**s {
                Storage::Rocm(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let h_arg = hg.as_ref().map(|(s, l)| match &**s {
                Storage::Rocm(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let m_arg = mg.as_ref().map(|(s, l)| match &**s {
                Storage::Rocm(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let (id_s, val_s, res_s) = lr.logits_argmax_cs(
                ll.start_offset(),
                l_stride,
                c_arg,
                h_arg,
                m_arg,
                w_bound,
                b_max,
                check_cs,
                m,
                v_valid,
                k,
            )?;
            Ok(ArgmaxCsOutput {
                ids: from_storage(Storage::Rocm(id_s), (m,), BackpropOp::none(), false),
                max_vals: Some(from_storage(
                    Storage::Rocm(val_s),
                    (m,),
                    BackpropOp::none(),
                    false,
                )),
                rescue_mask: if check_cs {
                    Some(from_storage(
                        Storage::Rocm(res_s),
                        (m,),
                        BackpropOp::none(),
                        false,
                    ))
                } else {
                    None
                },
            })
        }
        #[cfg(feature = "vulkan")]
        Device::Vulkan(vdev) if crate::vulkan_backend::decoder_ops::vk_fused_ready(vdev) => {
            let (ls, ll) = l_ref.storage_and_layout();
            let Storage::Vulkan(lv) = &*ls else {
                unreachable!()
            };
            let cg = cids_u32.as_ref().map(|t| t.storage_and_layout());
            let hg = h_c.as_ref().map(|t| t.storage_and_layout());
            let mg = mu_f32.as_ref().map(|t| t.storage_and_layout());
            let c_arg = cg.as_ref().map(|(s, l)| match &**s {
                Storage::Vulkan(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let h_arg = hg.as_ref().map(|(s, l)| match &**s {
                Storage::Vulkan(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let m_arg = mg.as_ref().map(|(s, l)| match &**s {
                Storage::Vulkan(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let (id_s, val_s, res_s) = lv.logits_argmax_cs(
                ll.start_offset(),
                l_stride,
                c_arg,
                h_arg,
                m_arg,
                w_bound,
                b_max,
                check_cs,
                m,
                v_valid,
                k,
            )?;
            Ok(ArgmaxCsOutput {
                ids: from_storage(Storage::Vulkan(id_s), (m,), BackpropOp::none(), false),
                max_vals: Some(from_storage(
                    Storage::Vulkan(val_s),
                    (m,),
                    BackpropOp::none(),
                    false,
                )),
                rescue_mask: if check_cs {
                    Some(from_storage(
                        Storage::Vulkan(res_s),
                        (m,),
                        BackpropOp::none(),
                        false,
                    ))
                } else {
                    None
                },
            })
        }
        _ => {
            let l_cpu = l_ref
                .contiguous()?
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let c_cpu = match &cids_u32 {
                Some(c) => Some(c.to_device(&Device::Cpu)?.to_vec1::<u32>()?),
                None => None,
            };
            let h_cpu = match &h_c {
                Some(h) => Some(
                    h.to_device(&Device::Cpu)?
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?,
                ),
                None => None,
            };
            let mu_cpu = match &mu_f32 {
                Some(mu) => Some(mu.to_device(&Device::Cpu)?.to_vec1::<f32>()?),
                None => None,
            };
            let (ids, vals, mask) = lmh::cpu_logits_argmax_cs_f32(
                &l_cpu,
                v_valid,
                c_cpu.as_deref(),
                h_cpu.as_deref(),
                mu_cpu.as_deref(),
                w_bound,
                b_max,
                check_cs,
                m,
                v_valid,
                k,
            );
            Ok(ArgmaxCsOutput {
                ids: Tensor::from_vec(ids, (m,), &dev)?,
                max_vals: Some(Tensor::from_vec(vals, (m,), &dev)?),
                rescue_mask: if check_cs {
                    Some(Tensor::from_vec(mask, (m,), &dev)?)
                } else {
                    None
                },
            })
        }
    }
}

/// PR 1 Output: `[M, 7]` U32 packed device tensor (28 B per row) for 0-byte domain bank scoring.
#[derive(Clone, Debug)]
pub struct BankTop2Output {
    /// Shape `[M, 7]`, `DType::U32`: `[top1_id, f2u(top1_val), top2_id, f2u(top2_val), f2u(mean), f2u(sd), rescue_cold]`.
    pub packed: Tensor,
}

impl BankTop2Output {
    /// Downloads all `[M, 7]` words in a single 28 B/row D2H transfer and unpacks them.
    pub fn download_rows(&self) -> Result<Vec<BankTop2Row>> {
        if self.packed.elem_count() == 0 {
            return Ok(Vec::new());
        }
        let raw = self.packed.flatten_all()?.to_vec1::<u32>()?;
        unpack_bank_top2_u32(&raw)
    }
}

/// PR 1 Mode A: 0-byte `[M, V_bank]` dense matmul + Top-2 + parallel Chan-Welford + CS Guard.
pub fn fused_bank_top2_cs(
    hidden: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    core_ids: Option<&Tensor>,
    cs_guard: Option<&CsGuardParams>,
    guard_top2: bool,
) -> Result<BankTop2Output> {
    let dev = hidden.device().clone();
    let dtype = hidden.dtype();
    check_float_dtype(dtype, "fused_bank_top2_cs")?;
    let (v_valid, k) = weight.dims2()?;
    if hidden.dims().is_empty() || *hidden.dims().last().unwrap() != k {
        bail!(
            "fused_bank_top2_cs: hidden shape {:?} incompatible with weight [{v_valid}, {k}]",
            hidden.dims()
        );
    }
    let m = hidden.elem_count() / k.max(1);
    if m == 0 || v_valid == 0 {
        return Ok(BankTop2Output {
            packed: Tensor::zeros((m, 7), DType::U32, &dev)?,
        });
    }

    let x_c = hidden.contiguous()?;
    let w_c = if weight.dtype() == dtype && weight.device().location() == dev.location() {
        weight.contiguous()?
    } else {
        weight.to_device(&dev)?.to_dtype(dtype)?.contiguous()?
    };
    let bias_f32 = match bias {
        Some(b) => {
            if b.dims() != [v_valid] {
                bail!("fused_bank_top2_cs: bias shape {:?} != [{v_valid}]", b.dims());
            }
            Some(b.to_device(&dev)?.to_dtype(DType::F32)?.contiguous()?)
        }
        None => None,
    };
    let cids_u32 = match core_ids {
        Some(c) => {
            if c.dims() != [v_valid] {
                bail!("fused_bank_top2_cs: core_ids shape {:?} != [{v_valid}]", c.dims());
            }
            Some(c.to_device(&dev)?.to_dtype(DType::U32)?.contiguous()?)
        }
        None => None,
    };
    let (mu_f32, w_bound, b_max, check_cs) = match cs_guard {
        Some(g) => {
            if g.mu_rest.dims() != [k] {
                bail!("fused_bank_top2_cs: mu_rest shape {:?} != [{k}]", g.mu_rest.dims());
            }
            (
                Some(g.mu_rest.to_device(&dev)?.to_dtype(DType::F32)?.contiguous()?),
                g.w_rest_bound,
                g.b_rest_max,
                true,
            )
        }
        None => (None, 0.0f32, 0.0f32, false),
    };

    match &dev {
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => {
            let (xs, xl) = x_c.storage_and_layout();
            let (ws, wl) = w_c.storage_and_layout();
            let (Storage::Cuda(xc), Storage::Cuda(wc)) = (&*xs, &*ws) else { unreachable!() };
            let bg = bias_f32.as_ref().map(|t| t.storage_and_layout());
            let cg = cids_u32.as_ref().map(|t| t.storage_and_layout());
            let mg = mu_f32.as_ref().map(|t| t.storage_and_layout());
            let b_arg = bg.as_ref().map(|(s, l)| match &**s {
                Storage::Cuda(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let c_arg = cg.as_ref().map(|(s, l)| match &**s {
                Storage::Cuda(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let m_arg = mg.as_ref().map(|(s, l)| match &**s {
                Storage::Cuda(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let ps = xc.fused_bank_top2_cs(
                xl.start_offset(),
                wc,
                wl.start_offset(),
                b_arg,
                c_arg,
                m_arg,
                w_bound,
                b_max,
                check_cs,
                guard_top2,
                m,
                v_valid,
                k,
            )?;
            Ok(BankTop2Output {
                packed: from_storage(Storage::Cuda(ps), (m, 7), BackpropOp::none(), false),
            })
        }
        #[cfg(feature = "rocm")]
        Device::Rocm(_) => {
            let (xs, xl) = x_c.storage_and_layout();
            let (ws, wl) = w_c.storage_and_layout();
            let (Storage::Rocm(xr), Storage::Rocm(wr)) = (&*xs, &*ws) else { unreachable!() };
            let bg = bias_f32.as_ref().map(|t| t.storage_and_layout());
            let cg = cids_u32.as_ref().map(|t| t.storage_and_layout());
            let mg = mu_f32.as_ref().map(|t| t.storage_and_layout());
            let b_arg = bg.as_ref().map(|(s, l)| match &**s {
                Storage::Rocm(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let c_arg = cg.as_ref().map(|(s, l)| match &**s {
                Storage::Rocm(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let m_arg = mg.as_ref().map(|(s, l)| match &**s {
                Storage::Rocm(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let ps = xr.fused_bank_top2_cs(
                xl.start_offset(),
                wr,
                wl.start_offset(),
                b_arg,
                c_arg,
                m_arg,
                w_bound,
                b_max,
                check_cs,
                guard_top2,
                m,
                v_valid,
                k,
            )?;
            Ok(BankTop2Output {
                packed: from_storage(Storage::Rocm(ps), (m, 7), BackpropOp::none(), false),
            })
        }
        #[cfg(feature = "vulkan")]
        Device::Vulkan(vdev) if crate::vulkan_backend::decoder_ops::vk_fused_ready(vdev) => {
            let (xs, xl) = x_c.storage_and_layout();
            let (ws, wl) = w_c.storage_and_layout();
            let (Storage::Vulkan(xv), Storage::Vulkan(wv)) = (&*xs, &*ws) else { unreachable!() };
            let bg = bias_f32.as_ref().map(|t| t.storage_and_layout());
            let cg = cids_u32.as_ref().map(|t| t.storage_and_layout());
            let mg = mu_f32.as_ref().map(|t| t.storage_and_layout());
            let b_arg = bg.as_ref().map(|(s, l)| match &**s {
                Storage::Vulkan(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let c_arg = cg.as_ref().map(|(s, l)| match &**s {
                Storage::Vulkan(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let m_arg = mg.as_ref().map(|(s, l)| match &**s {
                Storage::Vulkan(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let ps = xv.fused_bank_top2_cs(
                xl.start_offset(),
                wv,
                wl.start_offset(),
                b_arg,
                c_arg,
                m_arg,
                w_bound,
                b_max,
                check_cs,
                guard_top2,
                m,
                v_valid,
                k,
            )?;
            Ok(BankTop2Output {
                packed: from_storage(Storage::Vulkan(ps), (m, 7), BackpropOp::none(), false),
            })
        }
        _ => {
            let x_cpu = x_c.to_device(&Device::Cpu)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let w_cpu = w_c.to_device(&Device::Cpu)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let b_cpu = match &bias_f32 {
                Some(b) => Some(b.to_device(&Device::Cpu)?.to_vec1::<f32>()?),
                None => None,
            };
            let c_cpu = match &cids_u32 {
                Some(c) => Some(c.to_device(&Device::Cpu)?.to_vec1::<u32>()?),
                None => None,
            };
            let mu_cpu = match &mu_f32 {
                Some(mu) => Some(mu.to_device(&Device::Cpu)?.to_vec1::<f32>()?),
                None => None,
            };
            let rows = cpu_fused_bank_top2_cs_f32(
                &x_cpu,
                &w_cpu,
                b_cpu.as_deref(),
                c_cpu.as_deref(),
                mu_cpu.as_deref(),
                w_bound,
                b_max,
                check_cs,
                guard_top2,
                m,
                v_valid,
                k,
            );
            let mut packed_u32 = Vec::with_capacity(m * 7);
            for r in &rows {
                packed_u32.extend_from_slice(&pack_bank_top2_row(r));
            }
            Ok(BankTop2Output {
                packed: Tensor::from_vec(packed_u32, (m, 7), &dev)?,
            })
        }
    }
}

/// PR 1 Mode B: 1-Stage Top-2 + parallel Chan-Welford + CS Guard over precomputed `sub_logits`.
pub fn logits_bank_top2_cs(
    sub_logits: &Tensor,
    hidden: Option<&Tensor>,
    core_ids: Option<&Tensor>,
    cs_guard: Option<&CsGuardParams>,
    guard_top2: bool,
) -> Result<BankTop2Output> {
    let dev = sub_logits.device().clone();
    let l_dtype = sub_logits.dtype();
    check_float_dtype(l_dtype, "logits_bank_top2_cs")?;
    if sub_logits.dims().is_empty() {
        bail!("logits_bank_top2_cs: sub_logits must have rank >= 1");
    }
    let v_valid = *sub_logits.dims().last().unwrap();
    let m = sub_logits.elem_count() / v_valid.max(1);
    if m == 0 || v_valid == 0 {
        return Ok(BankTop2Output {
            packed: Tensor::zeros((m, 7), DType::U32, &dev)?,
        });
    }

    let l_owned;
    #[allow(unused_variables)]
    let (l_ref, l_stride) = match uniform_row_stride(sub_logits.layout()) {
        Some(s) => (sub_logits, s),
        None => {
            l_owned = sub_logits.contiguous()?;
            (&l_owned, v_valid)
        }
    };
    let cids_u32 = match core_ids {
        Some(c) => {
            if c.dims() != [v_valid] {
                bail!("logits_bank_top2_cs: core_ids shape {:?} != [{v_valid}]", c.dims());
            }
            Some(c.to_device(&dev)?.to_dtype(DType::U32)?.contiguous()?)
        }
        None => None,
    };
    let (h_c, k) = match hidden {
        Some(h) => {
            check_float_dtype(h.dtype(), "logits_bank_top2_cs(hidden)")?;
            let k = *h.dims().last().unwrap_or(&0);
            if h.elem_count() != m * k || k == 0 {
                bail!("logits_bank_top2_cs: hidden shape {:?} incompatible with M={m}", h.dims());
            }
            (Some(h.to_device(&dev)?.contiguous()?), k)
        }
        None => (None, 0),
    };
    let (mu_f32, w_bound, b_max, check_cs) = match cs_guard {
        Some(g) => {
            if h_c.is_none() {
                bail!("logits_bank_top2_cs: cs_guard requires hidden");
            }
            if g.mu_rest.dims() != [k] {
                bail!("logits_bank_top2_cs: mu_rest shape {:?} != [{k}]", g.mu_rest.dims());
            }
            (
                Some(g.mu_rest.to_device(&dev)?.to_dtype(DType::F32)?.contiguous()?),
                g.w_rest_bound,
                g.b_rest_max,
                true,
            )
        }
        None => (None, 0.0f32, 0.0f32, false),
    };

    match &dev {
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => {
            let (ls, ll) = l_ref.storage_and_layout();
            let Storage::Cuda(lc) = &*ls else { unreachable!() };
            let cg = cids_u32.as_ref().map(|t| t.storage_and_layout());
            let hg = h_c.as_ref().map(|t| t.storage_and_layout());
            let mg = mu_f32.as_ref().map(|t| t.storage_and_layout());
            let c_arg = cg.as_ref().map(|(s, l)| match &**s {
                Storage::Cuda(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let h_arg = hg.as_ref().map(|(s, l)| match &**s {
                Storage::Cuda(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let m_arg = mg.as_ref().map(|(s, l)| match &**s {
                Storage::Cuda(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let ps = lc.logits_bank_top2_cs(
                ll.start_offset(),
                l_stride,
                c_arg,
                h_arg,
                m_arg,
                w_bound,
                b_max,
                check_cs,
                guard_top2,
                m,
                v_valid,
                k,
            )?;
            Ok(BankTop2Output {
                packed: from_storage(Storage::Cuda(ps), (m, 7), BackpropOp::none(), false),
            })
        }
        #[cfg(feature = "rocm")]
        Device::Rocm(_) => {
            let (ls, ll) = l_ref.storage_and_layout();
            let Storage::Rocm(lr) = &*ls else { unreachable!() };
            let cg = cids_u32.as_ref().map(|t| t.storage_and_layout());
            let hg = h_c.as_ref().map(|t| t.storage_and_layout());
            let mg = mu_f32.as_ref().map(|t| t.storage_and_layout());
            let c_arg = cg.as_ref().map(|(s, l)| match &**s {
                Storage::Rocm(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let h_arg = hg.as_ref().map(|(s, l)| match &**s {
                Storage::Rocm(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let m_arg = mg.as_ref().map(|(s, l)| match &**s {
                Storage::Rocm(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let ps = lr.logits_bank_top2_cs(
                ll.start_offset(),
                l_stride,
                c_arg,
                h_arg,
                m_arg,
                w_bound,
                b_max,
                check_cs,
                guard_top2,
                m,
                v_valid,
                k,
            )?;
            Ok(BankTop2Output {
                packed: from_storage(Storage::Rocm(ps), (m, 7), BackpropOp::none(), false),
            })
        }
        #[cfg(feature = "vulkan")]
        Device::Vulkan(vdev) if crate::vulkan_backend::decoder_ops::vk_fused_ready(vdev) => {
            let (ls, ll) = l_ref.storage_and_layout();
            let Storage::Vulkan(lv) = &*ls else { unreachable!() };
            let cg = cids_u32.as_ref().map(|t| t.storage_and_layout());
            let hg = h_c.as_ref().map(|t| t.storage_and_layout());
            let mg = mu_f32.as_ref().map(|t| t.storage_and_layout());
            let c_arg = cg.as_ref().map(|(s, l)| match &**s {
                Storage::Vulkan(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let h_arg = hg.as_ref().map(|(s, l)| match &**s {
                Storage::Vulkan(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let m_arg = mg.as_ref().map(|(s, l)| match &**s {
                Storage::Vulkan(c) => (c, l.start_offset()),
                _ => unreachable!(),
            });
            let ps = lv.logits_bank_top2_cs(
                ll.start_offset(),
                l_stride,
                c_arg,
                h_arg,
                m_arg,
                w_bound,
                b_max,
                check_cs,
                guard_top2,
                m,
                v_valid,
                k,
            )?;
            Ok(BankTop2Output {
                packed: from_storage(Storage::Vulkan(ps), (m, 7), BackpropOp::none(), false),
            })
        }
        _ => {
            let l_cpu = l_ref.contiguous()?.to_device(&Device::Cpu)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let c_cpu = match &cids_u32 {
                Some(c) => Some(c.to_device(&Device::Cpu)?.to_vec1::<u32>()?),
                None => None,
            };
            let h_cpu = match &h_c {
                Some(h) => Some(h.to_device(&Device::Cpu)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?),
                None => None,
            };
            let mu_cpu = match &mu_f32 {
                Some(mu) => Some(mu.to_device(&Device::Cpu)?.to_vec1::<f32>()?),
                None => None,
            };
            let rows = cpu_logits_bank_top2_cs_f32(
                &l_cpu,
                v_valid,
                c_cpu.as_deref(),
                h_cpu.as_deref(),
                mu_cpu.as_deref(),
                w_bound,
                b_max,
                check_cs,
                guard_top2,
                m,
                v_valid,
                k,
            );
            let mut packed_u32 = Vec::with_capacity(m * 7);
            for r in &rows {
                packed_u32.extend_from_slice(&pack_bank_top2_row(r));
            }
            Ok(BankTop2Output {
                packed: Tensor::from_vec(packed_u32, (m, 7), &dev)?,
            })
        }
    }
}
