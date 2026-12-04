//! Top-level tensor dispatch for Stanza synthetic distillation NLP-NMS kernels (PR 2 & PR 3).
//!
//! - [`bidir_dwconv1d_norm`]: Bidirectional symmetric zero-padded multi-scale DWConv1D (`k=3, d=1,2,4`)
//!   + local gate + SiLU + residual + F32 RMSNorm (validates `D <= 1024`).
//! - [`q8_sif_segpool`]: Direct GGML `BlockQ8_0` decode + SIF + stem gate CSR pooling + conditional OOV
//!   hash residual, with `min_gpu_batch` adaptive host bypass and safe `QVulkanStorage::gpu == None` fallback.
//! - [`hidden_segpool_gate`]: Direction A frozen backbone CSR pooling with prompt prefix skip.

use crate::accel::nlp_nms::{
    bidir_dwconv1d_norm_cpu, hidden_segpool_gate_cpu, min_gpu_batch, q8_sif_segpool_cpu,
    NLP_MAX_D,
};
#[cfg(any(feature = "cuda", feature = "rocm", feature = "vulkan"))]
use crate::op::BackpropOp;
#[cfg(any(feature = "rocm", feature = "cuda", feature = "vulkan"))]
use crate::quantized::QStorage;
use crate::quantized::{GgmlDType, QTensor};
#[cfg(any(feature = "cuda", feature = "rocm", feature = "vulkan"))]
use crate::storage::Storage;
#[cfg(any(feature = "cuda", feature = "rocm", feature = "vulkan"))]
use crate::tensor::from_storage;
use crate::{bail, DType, Device, Result, Tensor};

fn check_float_dtype(dt: DType, op: &str) -> Result<()> {
    match dt {
        DType::F32 | DType::F16 | DType::BF16 => Ok(()),
        other => bail!("{op}: unsupported dtype {other:?} (expected F32, F16, or BF16)"),
    }
}

/// PR 2: Bidirectional symmetric zero-padded multi-scale DWConv1D (`k=3, dilation=1,2,4`)
/// + local sigmoid gate + SiLU + residual + F32 RMSNorm.
///
/// - `x`: `[B, W, D]` (`F32` / `F16` / `BF16`).
/// - `word_lens`: optional `[B]` (`U32`); padded slots `w >= word_lens[b]` are zeroed and excluded
///   from symmetric dilation windows.
/// - `dw_weight`: `[3, 3, D]` (`F32`, flattened scale x tap(-1,0,+1) x D).
/// - Output: `[B, W, D]` (`F32`).
#[allow(clippy::too_many_arguments)]
pub fn bidir_dwconv1d_norm(
    x: &Tensor,
    word_lens: Option<&Tensor>,
    dw_weight: &Tensor,
    dw_bias: Option<&Tensor>,
    local_gate: Option<&Tensor>,
    rms_weight: Option<&Tensor>,
    eps: f32,
) -> Result<Tensor> {
    let dev = x.device().clone();
    check_float_dtype(x.dtype(), "bidir_dwconv1d_norm")?;
    let (b, w, d) = x.dims3()?;
    if d == 0 || d > NLP_MAX_D {
        bail!("bidir_dwconv1d_norm: D={d} out of supported range 1..={NLP_MAX_D}");
    }
    if dw_weight.dims() != [3, 3, d] {
        bail!(
            "bidir_dwconv1d_norm: dw_weight shape {:?} != [3, 3, {d}]",
            dw_weight.dims()
        );
    }
    let xc = x.contiguous()?;
    let wl_u32 = match word_lens {
        Some(wl) => {
            if wl.dims() != [b] {
                bail!("bidir_dwconv1d_norm: word_lens shape {:?} != [{b}]", wl.dims());
            }
            Some(wl.to_device(&dev)?.to_dtype(DType::U32)?.contiguous()?)
        }
        None => None,
    };
    let dw_f32 = dw_weight.to_device(&dev)?.to_dtype(DType::F32)?.contiguous()?;
    let db_f32 = match dw_bias {
        Some(t) => {
            if t.dims() != [d] {
                bail!("bidir_dwconv1d_norm: dw_bias shape {:?} != [{d}]", t.dims());
            }
            Some(t.to_device(&dev)?.to_dtype(DType::F32)?.contiguous()?)
        }
        None => None,
    };
    let lg_f32 = match local_gate {
        Some(t) => {
            if t.dims() != [d] {
                bail!("bidir_dwconv1d_norm: local_gate shape {:?} != [{d}]", t.dims());
            }
            Some(t.to_device(&dev)?.to_dtype(DType::F32)?.contiguous()?)
        }
        None => None,
    };
    let rw_f32 = match rms_weight {
        Some(t) => {
            if t.dims() != [d] {
                bail!("bidir_dwconv1d_norm: rms_weight shape {:?} != [{d}]", t.dims());
            }
            Some(t.to_device(&dev)?.to_dtype(DType::F32)?.contiguous()?)
        }
        None => None,
    };

    let bypass_gpu = !dev.is_cpu() && b < min_gpu_batch();
    if !bypass_gpu {
        match &dev {
            #[cfg(feature = "rocm")]
            Device::Rocm(_) => {
                let (xs, xl) = xc.storage_and_layout();
                let Storage::Rocm(xr) = &*xs else { unreachable!() };
                let (dws, dwl) = dw_f32.storage_and_layout();
                let Storage::Rocm(dwr) = &*dws else { unreachable!() };
                let wlg = wl_u32.as_ref().map(|t| t.storage_and_layout());
                let dbg = db_f32.as_ref().map(|t| t.storage_and_layout());
                let lgg = lg_f32.as_ref().map(|t| t.storage_and_layout());
                let rwg = rw_f32.as_ref().map(|t| t.storage_and_layout());
                let wl_arg = wlg.as_ref().map(|(s, l)| match &**s {
                    Storage::Rocm(r) => (r, l.start_offset()),
                    _ => unreachable!(),
                });
                let db_arg = dbg.as_ref().map(|(s, l)| match &**s {
                    Storage::Rocm(r) => (r, l.start_offset()),
                    _ => unreachable!(),
                });
                let lg_arg = lgg.as_ref().map(|(s, l)| match &**s {
                    Storage::Rocm(r) => (r, l.start_offset()),
                    _ => unreachable!(),
                });
                let rw_arg = rwg.as_ref().map(|(s, l)| match &**s {
                    Storage::Rocm(r) => (r, l.start_offset()),
                    _ => unreachable!(),
                });
                let out_s = xr.bidir_dwconv1d_norm(
                    xl.start_offset(),
                    wl_arg,
                    (dwr, dwl.start_offset()),
                    db_arg,
                    lg_arg,
                    rw_arg,
                    b,
                    w,
                    d,
                    eps,
                )?;
                return Ok(from_storage(
                    Storage::Rocm(out_s),
                    (b, w, d),
                    BackpropOp::none(),
                    false,
                ));
            }
            #[cfg(feature = "cuda")]
            Device::Cuda(_) => {
                let (xs, xl) = xc.storage_and_layout();
                let Storage::Cuda(xc_s) = &*xs else { unreachable!() };
                let (dws, dwl) = dw_f32.storage_and_layout();
                let Storage::Cuda(dwc_s) = &*dws else { unreachable!() };
                let wlg = wl_u32.as_ref().map(|t| t.storage_and_layout());
                let dbg = db_f32.as_ref().map(|t| t.storage_and_layout());
                let lgg = lg_f32.as_ref().map(|t| t.storage_and_layout());
                let rwg = rw_f32.as_ref().map(|t| t.storage_and_layout());
                let wl_arg = wlg.as_ref().map(|(s, l)| match &**s {
                    Storage::Cuda(r) => (r, l.start_offset()),
                    _ => unreachable!(),
                });
                let db_arg = dbg.as_ref().map(|(s, l)| match &**s {
                    Storage::Cuda(r) => (r, l.start_offset()),
                    _ => unreachable!(),
                });
                let lg_arg = lgg.as_ref().map(|(s, l)| match &**s {
                    Storage::Cuda(r) => (r, l.start_offset()),
                    _ => unreachable!(),
                });
                let rw_arg = rwg.as_ref().map(|(s, l)| match &**s {
                    Storage::Cuda(r) => (r, l.start_offset()),
                    _ => unreachable!(),
                });
                let out_s = xc_s.bidir_dwconv1d_norm(
                    xl.start_offset(),
                    wl_arg,
                    (dwc_s, dwl.start_offset()),
                    db_arg,
                    lg_arg,
                    rw_arg,
                    b,
                    w,
                    d,
                    eps,
                )?;
                return Ok(from_storage(
                    Storage::Cuda(out_s),
                    (b, w, d),
                    BackpropOp::none(),
                    false,
                ));
            }
            #[cfg(feature = "vulkan")]
            Device::Vulkan(_) => {
                let (xs, xl) = xc.storage_and_layout();
                let Storage::Vulkan(xv) = &*xs else { unreachable!() };
                let (dws, dwl) = dw_f32.storage_and_layout();
                let Storage::Vulkan(dwv) = &*dws else { unreachable!() };
                let wlg = wl_u32.as_ref().map(|t| t.storage_and_layout());
                let dbg = db_f32.as_ref().map(|t| t.storage_and_layout());
                let lgg = lg_f32.as_ref().map(|t| t.storage_and_layout());
                let rwg = rw_f32.as_ref().map(|t| t.storage_and_layout());
                let wl_arg = wlg.as_ref().map(|(s, l)| match &**s {
                    Storage::Vulkan(r) => (r, l.start_offset()),
                    _ => unreachable!(),
                });
                let db_arg = dbg.as_ref().map(|(s, l)| match &**s {
                    Storage::Vulkan(r) => (r, l.start_offset()),
                    _ => unreachable!(),
                });
                let lg_arg = lgg.as_ref().map(|(s, l)| match &**s {
                    Storage::Vulkan(r) => (r, l.start_offset()),
                    _ => unreachable!(),
                });
                let rw_arg = rwg.as_ref().map(|(s, l)| match &**s {
                    Storage::Vulkan(r) => (r, l.start_offset()),
                    _ => unreachable!(),
                });
                if let Some(out_s) = xv.bidir_dwconv1d_norm(
                    xl.start_offset(),
                    wl_arg,
                    (dwv, dwl.start_offset()),
                    db_arg,
                    lg_arg,
                    rw_arg,
                    b,
                    w,
                    d,
                    eps,
                )? {
                    return Ok(from_storage(
                        Storage::Vulkan(out_s),
                        (b, w, d),
                        BackpropOp::none(),
                        false,
                    ));
                }
            }
            _ => {}
        }
    }

    let x_cpu = xc.to_device(&Device::Cpu)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let wl_cpu = match &wl_u32 {
        Some(t) => Some(t.to_device(&Device::Cpu)?.to_vec1::<u32>()?),
        None => None,
    };
    let dw_cpu = dw_f32.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
    let db_cpu = match &db_f32 {
        Some(t) => Some(t.to_device(&Device::Cpu)?.to_vec1::<f32>()?),
        None => None,
    };
    let lg_cpu = match &lg_f32 {
        Some(t) => Some(t.to_device(&Device::Cpu)?.to_vec1::<f32>()?),
        None => None,
    };
    let rw_cpu = match &rw_f32 {
        Some(t) => Some(t.to_device(&Device::Cpu)?.to_vec1::<f32>()?),
        None => None,
    };
    let y = bidir_dwconv1d_norm_cpu(
        &x_cpu,
        wl_cpu.as_deref(),
        &dw_cpu,
        db_cpu.as_deref(),
        lg_cpu.as_deref(),
        rw_cpu.as_deref(),
        b,
        w,
        d,
        eps,
    );
    Tensor::from_vec(y, (b, w, d), &dev)
}

/// PR 3a: GGML `BlockQ8_0` direct decode + SIF + stem gate CSR pooling + conditional OOV hash residual.
///
/// - `vocab_q8`: `[V, D]` `QTensor` with `GgmlDType::Q8_0` (`D` multiple of 32, `<= 1024`).
/// - `sub_ids`: `[total_subs]` (`U32`).
/// - `word_ptr`: `[B * W + 1]` (`U32` CSR offsets).
/// - `sif_weights`: optional `[V]` (`F32`).
/// - `subword_gate`: optional `[D]` (`F32`).
/// - `word_feats`: optional `[B, W, 2]` (`F32`, `(oov_frac, tag_density)`).
/// - `oov_vec`: optional `[B, W, D]` (`F32`).
/// - `oov_char_scale`: optional `[D]` (`F32`).
/// - `gate_beta`: `[4]` (`F32`, `(w_oov, w_tag, w_norm, bias)`).
#[allow(clippy::too_many_arguments)]
pub fn q8_sif_segpool(
    vocab_q8: &QTensor,
    sub_ids: &Tensor,
    word_ptr: &Tensor,
    sif_weights: Option<&Tensor>,
    subword_gate: Option<&Tensor>,
    word_feats: Option<&Tensor>,
    oov_vec: Option<&Tensor>,
    oov_char_scale: Option<&Tensor>,
    gate_beta: [f32; 4],
    b: usize,
    w: usize,
) -> Result<Tensor> {
    if vocab_q8.dtype() != GgmlDType::Q8_0 {
        bail!("q8_sif_segpool: expected Q8_0 vocab, got {:?}", vocab_q8.dtype());
    }
    let (v, d) = vocab_q8.shape().dims2()?;
    if d == 0 || !d.is_multiple_of(32) || d > NLP_MAX_D {
        bail!("q8_sif_segpool: D={d} must be a multiple of 32 in 32..={NLP_MAX_D}");
    }
    if word_ptr.elem_count() != b * w + 1 {
        bail!(
            "q8_sif_segpool: word_ptr len {} != B*W+1 ({})",
            word_ptr.elem_count(),
            b * w + 1
        );
    }
    let dev = vocab_q8.device();
    let sid_u32 = sub_ids.to_device(&dev)?.to_dtype(DType::U32)?.contiguous()?;
    let wp_u32 = word_ptr.to_device(&dev)?.to_dtype(DType::U32)?.contiguous()?;
    let sif_f32 = match sif_weights {
        Some(t) => {
            if t.dims() != [v] {
                bail!("q8_sif_segpool: sif_weights shape {:?} != [{v}]", t.dims());
            }
            Some(t.to_device(&dev)?.to_dtype(DType::F32)?.contiguous()?)
        }
        None => None,
    };
    let sg_f32 = match subword_gate {
        Some(t) => {
            if t.dims() != [d] {
                bail!("q8_sif_segpool: subword_gate shape {:?} != [{d}]", t.dims());
            }
            Some(t.to_device(&dev)?.to_dtype(DType::F32)?.contiguous()?)
        }
        None => None,
    };
    let wf_f32 = match word_feats {
        Some(t) => {
            if t.elem_count() != b * w * 2 {
                bail!(
                    "q8_sif_segpool: word_feats elem_count {} != {}",
                    t.elem_count(),
                    b * w * 2
                );
            }
            Some(t.to_device(&dev)?.to_dtype(DType::F32)?.contiguous()?)
        }
        None => None,
    };
    let ov_f32 = match oov_vec {
        Some(t) => {
            if t.elem_count() != b * w * d {
                bail!(
                    "q8_sif_segpool: oov_vec elem_count {} != {}",
                    t.elem_count(),
                    b * w * d
                );
            }
            Some(t.to_device(&dev)?.to_dtype(DType::F32)?.contiguous()?)
        }
        None => None,
    };
    let ocs_f32 = match oov_char_scale {
        Some(t) => {
            if t.dims() != [d] {
                bail!("q8_sif_segpool: oov_char_scale shape {:?} != [{d}]", t.dims());
            }
            Some(t.to_device(&dev)?.to_dtype(DType::F32)?.contiguous()?)
        }
        None => None,
    };

    let bypass_gpu = !dev.is_cpu() && b < min_gpu_batch();
    if !bypass_gpu {
        match (vocab_q8.storage(), &dev) {
            #[cfg(feature = "rocm")]
            (QStorage::Rocm(qr), Device::Rocm(_)) => {
                let (sids, sidl) = sid_u32.storage_and_layout();
                let Storage::Rocm(sidr) = &*sids else { unreachable!() };
                let (wps, wpl) = wp_u32.storage_and_layout();
                let Storage::Rocm(wpr) = &*wps else { unreachable!() };
                let sifg = sif_f32.as_ref().map(|t| t.storage_and_layout());
                let sgg = sg_f32.as_ref().map(|t| t.storage_and_layout());
                let wfg = wf_f32.as_ref().map(|t| t.storage_and_layout());
                let ovg = ov_f32.as_ref().map(|t| t.storage_and_layout());
                let ocsg = ocs_f32.as_ref().map(|t| t.storage_and_layout());
                fn as_rocm<'a>(
                    g: &'a Option<(std::sync::RwLockReadGuard<'_, Storage>, &crate::Layout)>,
                ) -> Option<(&'a crate::rocm_backend::RocmStorage, usize)> {
                    g.as_ref().map(|(s, l)| match &**s {
                        Storage::Rocm(r) => (r, l.start_offset()),
                        _ => unreachable!(),
                    })
                }
                let out_s = crate::rocm_backend::RocmStorage::q8_sif_segpool(
                    qr,
                    v,
                    (sidr, sidl.start_offset()),
                    (wpr, wpl.start_offset()),
                    as_rocm(&sifg),
                    as_rocm(&sgg),
                    as_rocm(&wfg),
                    as_rocm(&ovg),
                    as_rocm(&ocsg),
                    gate_beta,
                    b,
                    w,
                    d,
                )?;
                return Ok(from_storage(
                    Storage::Rocm(out_s),
                    (b, w, d),
                    BackpropOp::none(),
                    false,
                ));
            }
            #[cfg(feature = "cuda")]
            (QStorage::Cuda(qc), Device::Cuda(_)) => {
                let (sids, sidl) = sid_u32.storage_and_layout();
                let Storage::Cuda(sidc) = &*sids else { unreachable!() };
                let (wps, wpl) = wp_u32.storage_and_layout();
                let Storage::Cuda(wpc) = &*wps else { unreachable!() };
                let sifg = sif_f32.as_ref().map(|t| t.storage_and_layout());
                let sgg = sg_f32.as_ref().map(|t| t.storage_and_layout());
                let wfg = wf_f32.as_ref().map(|t| t.storage_and_layout());
                let ovg = ov_f32.as_ref().map(|t| t.storage_and_layout());
                let ocsg = ocs_f32.as_ref().map(|t| t.storage_and_layout());
                fn as_cuda<'a>(
                    g: &'a Option<(std::sync::RwLockReadGuard<'_, Storage>, &crate::Layout)>,
                ) -> Option<(&'a crate::cuda_backend::CudaStorage, usize)> {
                    g.as_ref().map(|(s, l)| match &**s {
                        Storage::Cuda(c) => (c, l.start_offset()),
                        _ => unreachable!(),
                    })
                }
                let out_s = crate::cuda_backend::CudaStorage::q8_sif_segpool(
                    qc,
                    v,
                    (sidc, sidl.start_offset()),
                    (wpc, wpl.start_offset()),
                    as_cuda(&sifg),
                    as_cuda(&sgg),
                    as_cuda(&wfg),
                    as_cuda(&ovg),
                    as_cuda(&ocsg),
                    gate_beta,
                    b,
                    w,
                    d,
                )?;
                return Ok(from_storage(
                    Storage::Cuda(out_s),
                    (b, w, d),
                    BackpropOp::none(),
                    false,
                ));
            }
            #[cfg(feature = "vulkan")]
            (QStorage::Vulkan(qv), Device::Vulkan(_)) => {
                let (sids, sidl) = sid_u32.storage_and_layout();
                let Storage::Vulkan(sidv) = &*sids else { unreachable!() };
                let (wps, wpl) = wp_u32.storage_and_layout();
                let Storage::Vulkan(wpv) = &*wps else { unreachable!() };
                let sifg = sif_f32.as_ref().map(|t| t.storage_and_layout());
                let sgg = sg_f32.as_ref().map(|t| t.storage_and_layout());
                let wfg = wf_f32.as_ref().map(|t| t.storage_and_layout());
                let ovg = ov_f32.as_ref().map(|t| t.storage_and_layout());
                let ocsg = ocs_f32.as_ref().map(|t| t.storage_and_layout());
                fn as_vk<'a>(
                    g: &'a Option<(std::sync::RwLockReadGuard<'_, Storage>, &crate::Layout)>,
                ) -> Option<(&'a crate::vulkan_backend::VulkanStorage, usize)> {
                    g.as_ref().map(|(s, l)| match &**s {
                        Storage::Vulkan(vk) => (vk, l.start_offset()),
                        _ => unreachable!(),
                    })
                }
                if let Some(out_s) = crate::vulkan_backend::VulkanStorage::q8_sif_segpool(
                    qv,
                    v,
                    (sidv, sidl.start_offset()),
                    (wpv, wpl.start_offset()),
                    as_vk(&sifg),
                    as_vk(&sgg),
                    as_vk(&wfg),
                    as_vk(&ovg),
                    as_vk(&ocsg),
                    gate_beta,
                    b,
                    w,
                    d,
                )? {
                    return Ok(from_storage(
                        Storage::Vulkan(out_s),
                        (b, w, d),
                        BackpropOp::none(),
                        false,
                    ));
                }
            }
            _ => {}
        }
    }

    // CPU fallback / host oracle: when QStorage::Cpu or GpuQuant absent on Vulkan or micro-batch bypass.
    let q8_bytes: Vec<u8> = vocab_q8.data()?.into_owned();
    let expected_q8_bytes = v * (d / 32) * 34;
    if q8_bytes.len() != expected_q8_bytes {
        bail!(
            "q8_sif_segpool: Q8_0 data len {} != expected {} for shape [{v}, {d}]",
            q8_bytes.len(),
            expected_q8_bytes
        );
    }
    let sid_cpu = sid_u32.to_device(&Device::Cpu)?.to_vec1::<u32>()?;
    let wp_cpu = wp_u32.to_device(&Device::Cpu)?.to_vec1::<u32>()?;
    let sif_cpu = match &sif_f32 {
        Some(t) => Some(t.to_device(&Device::Cpu)?.to_vec1::<f32>()?),
        None => None,
    };
    let sg_cpu = match &sg_f32 {
        Some(t) => Some(t.to_device(&Device::Cpu)?.to_vec1::<f32>()?),
        None => None,
    };
    let wf_cpu = match &wf_f32 {
        Some(t) => Some(t.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?),
        None => None,
    };
    let ov_cpu = match &ov_f32 {
        Some(t) => Some(t.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?),
        None => None,
    };
    let ocs_cpu = match &ocs_f32 {
        Some(t) => Some(t.to_device(&Device::Cpu)?.to_vec1::<f32>()?),
        None => None,
    };
    let y = q8_sif_segpool_cpu(
        &q8_bytes,
        &sid_cpu,
        &wp_cpu,
        sif_cpu.as_deref(),
        sg_cpu.as_deref(),
        wf_cpu.as_deref(),
        ov_cpu.as_deref(),
        ocs_cpu.as_deref(),
        gate_beta,
        b,
        w,
        d,
        v,
    );
    Tensor::from_vec(y, (b, w, d), &dev)
}

/// PR 3b: Direction A frozen backbone `[B, S, D]` -> `[B, W, D]` stem-gated CSR pooling after
/// skipping `prefix_len` prompt tokens.
pub fn hidden_segpool_gate(
    hidden: &Tensor,
    word_ptr: &Tensor,
    subword_gate: Option<&Tensor>,
    prefix_len: usize,
    b: usize,
    w: usize,
) -> Result<Tensor> {
    let dev = hidden.device().clone();
    check_float_dtype(hidden.dtype(), "hidden_segpool_gate")?;
    let (hb, s, d) = hidden.dims3()?;
    if hb != b {
        bail!("hidden_segpool_gate: batch dim {hb} != {b}");
    }
    if d == 0 || d > NLP_MAX_D {
        bail!("hidden_segpool_gate: D={d} out of supported range 1..={NLP_MAX_D}");
    }
    if word_ptr.elem_count() != b * w + 1 {
        bail!(
            "hidden_segpool_gate: word_ptr len {} != B*W+1 ({})",
            word_ptr.elem_count(),
            b * w + 1
        );
    }
    let hc = hidden.contiguous()?;
    let wp_u32 = word_ptr.to_device(&dev)?.to_dtype(DType::U32)?.contiguous()?;
    let sg_f32 = match subword_gate {
        Some(t) => {
            if t.dims() != [d] {
                bail!("hidden_segpool_gate: subword_gate shape {:?} != [{d}]", t.dims());
            }
            Some(t.to_device(&dev)?.to_dtype(DType::F32)?.contiguous()?)
        }
        None => None,
    };

    let bypass_gpu = !dev.is_cpu() && b < min_gpu_batch();
    if !bypass_gpu {
        match &dev {
            #[cfg(feature = "rocm")]
            Device::Rocm(_) => {
                let (hs, hl) = hc.storage_and_layout();
                let Storage::Rocm(hr) = &*hs else { unreachable!() };
                let (wps, wpl) = wp_u32.storage_and_layout();
                let Storage::Rocm(wpr) = &*wps else { unreachable!() };
                let sgg = sg_f32.as_ref().map(|t| t.storage_and_layout());
                let sg_arg = sgg.as_ref().map(|(st, l)| match &**st {
                    Storage::Rocm(r) => (r, l.start_offset()),
                    _ => unreachable!(),
                });
                let out_s = hr.hidden_segpool_gate(
                    hl.start_offset(),
                    (wpr, wpl.start_offset()),
                    sg_arg,
                    b,
                    w,
                    s,
                    d,
                    prefix_len,
                )?;
                return Ok(from_storage(
                    Storage::Rocm(out_s),
                    (b, w, d),
                    BackpropOp::none(),
                    false,
                ));
            }
            #[cfg(feature = "cuda")]
            Device::Cuda(_) => {
                let (hs, hl) = hc.storage_and_layout();
                let Storage::Cuda(hc_s) = &*hs else { unreachable!() };
                let (wps, wpl) = wp_u32.storage_and_layout();
                let Storage::Cuda(wpc_s) = &*wps else { unreachable!() };
                let sgg = sg_f32.as_ref().map(|t| t.storage_and_layout());
                let sg_arg = sgg.as_ref().map(|(st, l)| match &**st {
                    Storage::Cuda(r) => (r, l.start_offset()),
                    _ => unreachable!(),
                });
                let out_s = hc_s.hidden_segpool_gate(
                    hl.start_offset(),
                    (wpc_s, wpl.start_offset()),
                    sg_arg,
                    b,
                    w,
                    s,
                    d,
                    prefix_len,
                )?;
                return Ok(from_storage(
                    Storage::Cuda(out_s),
                    (b, w, d),
                    BackpropOp::none(),
                    false,
                ));
            }
            #[cfg(feature = "vulkan")]
            Device::Vulkan(_) => {
                let (hs, hl) = hc.storage_and_layout();
                let Storage::Vulkan(hv) = &*hs else { unreachable!() };
                let (wps, wpl) = wp_u32.storage_and_layout();
                let Storage::Vulkan(wpv) = &*wps else { unreachable!() };
                let sgg = sg_f32.as_ref().map(|t| t.storage_and_layout());
                let sg_arg = sgg.as_ref().map(|(st, l)| match &**st {
                    Storage::Vulkan(r) => (r, l.start_offset()),
                    _ => unreachable!(),
                });
                if let Some(out_s) = hv.hidden_segpool_gate(
                    hl.start_offset(),
                    (wpv, wpl.start_offset()),
                    sg_arg,
                    b,
                    w,
                    s,
                    d,
                    prefix_len,
                )? {
                    return Ok(from_storage(
                        Storage::Vulkan(out_s),
                        (b, w, d),
                        BackpropOp::none(),
                        false,
                    ));
                }
            }
            _ => {}
        }
    }

    let h_cpu = hc.to_device(&Device::Cpu)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let wp_cpu = wp_u32.to_device(&Device::Cpu)?.to_vec1::<u32>()?;
    let sg_cpu = match &sg_f32 {
        Some(t) => Some(t.to_device(&Device::Cpu)?.to_vec1::<f32>()?),
        None => None,
    };
    let y = hidden_segpool_gate_cpu(&h_cpu, &wp_cpu, sg_cpu.as_deref(), b, w, s, d, prefix_len);
    Tensor::from_vec(y, (b, w, d), &dev)
}
