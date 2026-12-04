//! NLP-NMS fused kernels (`bidir_dwconv1d_norm`, `q8_sif_segpool`, `hidden_segpool_gate`)
//! on the CUDA backend via runtime NVRTC (`--std=c++17`, strictly no `--use_fast_math`).

use super::{CudaDevice, CudaStorage, CudaStorageSlice, WrapErr};
use crate::accel::nlp_nms::{NLP_MAX_D, NLP_NT, NLP_SMEM_BYTES};
use crate::accel::sources::nlp_nms_cuda_source;
use crate::quantized::cuda::QCudaStorage;
use crate::quantized::GgmlDType;
use crate::{bail, DType, Result};
use cudarc::driver::{DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg, SyncOnDrop};

const MODULE_NAME: &str = "candle_nlp_nms_ops";

impl CudaDevice {
    pub(crate) fn nlp_nms_func(&self, fn_name: &str) -> Result<super::device::CudaFunc> {
        self.get_or_compile_internal_func(
            fn_name,
            || MODULE_NAME.to_string(),
            || Ok(nlp_nms_cuda_source()),
        )
    }
}

fn float_sfx(dtype: DType) -> Result<&'static str> {
    match dtype {
        DType::F32 => Ok("f32"),
        DType::F16 => Ok("f16"),
        DType::BF16 => Ok("bf16"),
        d => bail!("nlp_nms: unsupported dtype {d:?} on the CUDA backend"),
    }
}

fn dptr<'a>(
    s: &'a CudaStorage,
    elem_offset: usize,
    stream: &'a cudarc::driver::CudaStream,
) -> Result<(u64, SyncOnDrop<'a>)> {
    macro_rules! p {
        ($x:expr, $t:ty) => {{
            let (ptr, g) = $x.device_ptr(stream);
            (ptr + (elem_offset * std::mem::size_of::<$t>()) as u64, g)
        }};
    }
    Ok(match &s.slice {
        CudaStorageSlice::F32(x) => p!(x, f32),
        CudaStorageSlice::F16(x) => p!(x, half::f16),
        CudaStorageSlice::BF16(x) => p!(x, half::bf16),
        CudaStorageSlice::U32(x) => p!(x, u32),
        CudaStorageSlice::U8(x) => p!(x, u8),
        _ => bail!("nlp_nms: unsupported tensor dtype on the CUDA backend"),
    })
}

fn opt_ptr<'a>(
    opt: Option<(&'a CudaStorage, usize)>,
    stream: &'a cudarc::driver::CudaStream,
) -> Result<(u64, Option<SyncOnDrop<'a>>)> {
    match opt {
        Some((s, off)) => {
            let (p, g) = dptr(s, off, stream)?;
            Ok((p, Some(g)))
        }
        None => Ok((0u64, None)),
    }
}

impl CudaStorage {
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
        use crate::backend::BackendStorage;
        if d == 0 || d > NLP_MAX_D {
            bail!("nlp_nms bidir_dwconv1d_norm: d={d} out of range (1..={NLP_MAX_D})");
        }
        let sfx = float_sfx(self.dtype())?;
        let dev = &self.device;
        // SAFETY: kernel overwrites all `b * w * d` elements before returning.
        let mut y_out = unsafe { dev.alloc::<f32>((b * w * d).max(1))? };
        if b > 0 && w > 0 {
            let func = dev.nlp_nms_func(&format!("nlp_bidir_dwconv1d_norm_{sfx}"))?;
            let stream = dev.cuda_stream();
            let (x_p, _gx) = dptr(self, x_off, &stream)?;
            let (wl_p, _gwl) = opt_ptr(word_lens, &stream)?;
            let (dw_p, _gdw) = dptr(dw_weight.0, dw_weight.1, &stream)?;
            let (db_p, _gdb) = opt_ptr(dw_bias, &stream)?;
            let (lg_p, _glg) = opt_ptr(local_gate, &stream)?;
            let (rw_p, _grw) = opt_ptr(rms_weight, &stream)?;
            let (y_p, _gy) = y_out.device_ptr_mut(&stream);
            let b32 = b as u32;
            let w32 = w as u32;
            let d32 = d as u32;
            let mut bld = func.builder();
            bld.arg(&x_p)
                .arg(&wl_p)
                .arg(&dw_p)
                .arg(&db_p)
                .arg(&lg_p)
                .arg(&rw_p)
                .arg(&y_p)
                .arg(&b32)
                .arg(&w32)
                .arg(&d32)
                .arg(&eps);
            let cfg = LaunchConfig {
                grid_dim: ((b * w) as u32, 1, 1),
                block_dim: (NLP_NT, 1, 1),
                shared_mem_bytes: NLP_SMEM_BYTES,
            };
            unsafe { bld.launch(cfg) }.w()?;
        }
        Ok(CudaStorage {
            slice: CudaStorageSlice::F32(y_out),
            device: dev.clone(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn q8_sif_segpool(
        vocab_q8: &QCudaStorage,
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
        // SAFETY: kernel overwrites all `b * w * d` elements before returning.
        let mut y_out = unsafe { dev.alloc::<f32>((b * w * d).max(1))? };
        if b > 0 && w > 0 {
            let func = dev.nlp_nms_func("nlp_q8_sif_segpool")?;
            let stream = dev.cuda_stream();
            let (vq_ptr, _gvq) = vocab_q8.device_ptr_with_guard(&stream)?;
            let vq_u64 = vq_ptr as u64;
            let (sid_p, _gsid) = dptr(sub_ids.0, sub_ids.1, &stream)?;
            let (wp_p, _gwp) = dptr(word_ptr.0, word_ptr.1, &stream)?;
            let (sif_p, _gsif) = opt_ptr(sif_weights, &stream)?;
            let (sg_p, _gsg) = opt_ptr(subword_gate, &stream)?;
            let (wf_p, _gwf) = opt_ptr(word_feats, &stream)?;
            let (ov_p, _gov) = opt_ptr(oov_vec, &stream)?;
            let (ocs_p, _gocs) = opt_ptr(oov_char_scale, &stream)?;
            let (y_p, _gy) = y_out.device_ptr_mut(&stream);
            let b32 = b as u32;
            let w32 = w as u32;
            let d32 = d as u32;
            let v32 = v as u32;
            let has_oov = u32::from(oov_vec.is_some());
            let mut bld = func.builder();
            bld.arg(&vq_u64)
                .arg(&sid_p)
                .arg(&wp_p)
                .arg(&sif_p)
                .arg(&sg_p)
                .arg(&wf_p)
                .arg(&ov_p)
                .arg(&ocs_p)
                .arg(&gate_beta[0])
                .arg(&gate_beta[1])
                .arg(&gate_beta[2])
                .arg(&gate_beta[3])
                .arg(&y_p)
                .arg(&b32)
                .arg(&w32)
                .arg(&d32)
                .arg(&v32)
                .arg(&has_oov);
            let cfg = LaunchConfig {
                grid_dim: ((b * w) as u32, 1, 1),
                block_dim: (NLP_NT, 1, 1),
                shared_mem_bytes: NLP_SMEM_BYTES,
            };
            unsafe { bld.launch(cfg) }.w()?;
        }
        Ok(CudaStorage {
            slice: CudaStorageSlice::F32(y_out),
            device: dev.clone(),
        })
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
        use crate::backend::BackendStorage;
        if d == 0 || d > NLP_MAX_D {
            bail!("nlp_nms hidden_segpool_gate: d={d} out of range (1..={NLP_MAX_D})");
        }
        let sfx = float_sfx(self.dtype())?;
        let dev = &self.device;
        // SAFETY: kernel overwrites all `b * w * d` elements before returning.
        let mut y_out = unsafe { dev.alloc::<f32>((b * w * d).max(1))? };
        if b > 0 && w > 0 {
            let func = dev.nlp_nms_func(&format!("nlp_hidden_segpool_gate_{sfx}"))?;
            let stream = dev.cuda_stream();
            let (h_p, _gh) = dptr(self, h_off, &stream)?;
            let (wp_p, _gwp) = dptr(word_ptr.0, word_ptr.1, &stream)?;
            let (sg_p, _gsg) = opt_ptr(subword_gate, &stream)?;
            let (y_p, _gy) = y_out.device_ptr_mut(&stream);
            let b32 = b as u32;
            let w32 = w as u32;
            let s32 = s as u32;
            let d32 = d as u32;
            let pl32 = prefix_len as u32;
            let mut bld = func.builder();
            bld.arg(&h_p)
                .arg(&wp_p)
                .arg(&sg_p)
                .arg(&y_p)
                .arg(&b32)
                .arg(&w32)
                .arg(&s32)
                .arg(&d32)
                .arg(&pl32);
            let cfg = LaunchConfig {
                grid_dim: ((b * w) as u32, 1, 1),
                block_dim: (NLP_NT, 1, 1),
                shared_mem_bytes: NLP_SMEM_BYTES,
            };
            unsafe { bld.launch(cfg) }.w()?;
        }
        Ok(CudaStorage {
            slice: CudaStorageSlice::F32(y_out),
            device: dev.clone(),
        })
    }
}
