//! Quantized (GGML block format) tensors stored on a Vulkan device.
//!
use super::k_quants::{
    BlockQ2K, BlockQ3K, BlockQ4K, BlockQ4_0, BlockQ4_1, BlockQ5K, BlockQ5_0, BlockQ5_1, BlockQ6K,
    BlockQ8K, BlockQ8_0, BlockQ8_1, GgmlType,
};
use super::{GgmlDType, QStorage, QuantizedType};
use crate::backend::BackendStorage;
use crate::vulkan_backend::qgpu::{self, GpuQuant};
use crate::{CpuStorage, DType, Layout, Result, Shape, VulkanDevice, VulkanStorage};
use half::{bf16, f16};

pub struct QVulkanStorage {
    data: Option<VulkanStorage>,
    gpu: Option<GpuQuant>,
    dtype: GgmlDType,
    device: VulkanDevice,
}

macro_rules! with_blocks {
    ($dtype:expr, $bytes:expr, |$blocks:ident| $body:expr) => {
        match $dtype {
            GgmlDType::F32 => {
                let $blocks = cast::<f32>($bytes)?;
                $body
            }
            GgmlDType::F16 => {
                let $blocks = cast::<f16>($bytes)?;
                $body
            }
            GgmlDType::BF16 => {
                let $blocks = cast::<bf16>($bytes)?;
                $body
            }
            GgmlDType::Q4_0 => {
                let $blocks = cast::<BlockQ4_0>($bytes)?;
                $body
            }
            GgmlDType::Q4_1 => {
                let $blocks = cast::<BlockQ4_1>($bytes)?;
                $body
            }
            GgmlDType::Q5_0 => {
                let $blocks = cast::<BlockQ5_0>($bytes)?;
                $body
            }
            GgmlDType::Q5_1 => {
                let $blocks = cast::<BlockQ5_1>($bytes)?;
                $body
            }
            GgmlDType::Q8_0 => {
                let $blocks = cast::<BlockQ8_0>($bytes)?;
                $body
            }
            GgmlDType::Q8_1 => {
                let $blocks = cast::<BlockQ8_1>($bytes)?;
                $body
            }
            GgmlDType::Q2K => {
                let $blocks = cast::<BlockQ2K>($bytes)?;
                $body
            }
            GgmlDType::Q3K => {
                let $blocks = cast::<BlockQ3K>($bytes)?;
                $body
            }
            GgmlDType::Q4K => {
                let $blocks = cast::<BlockQ4K>($bytes)?;
                $body
            }
            GgmlDType::Q5K => {
                let $blocks = cast::<BlockQ5K>($bytes)?;
                $body
            }
            GgmlDType::Q6K => {
                let $blocks = cast::<BlockQ6K>($bytes)?;
                $body
            }
            GgmlDType::Q8K => {
                let $blocks = cast::<BlockQ8K>($bytes)?;
                $body
            }
        }
    };
}

fn cast<T>(bytes: &[u8]) -> Result<&[T]> {
    let size = std::mem::size_of::<T>();
    if bytes.len() % size != 0 {
        crate::bail!(
            "vulkan quantized storage: {} bytes is not a multiple of {size}",
            bytes.len()
        )
    }
    if bytes.is_empty() {
        return Ok(&[]);
    }
    if (bytes.as_ptr() as usize) % std::mem::align_of::<T>() != 0 {
        crate::bail!("vulkan quantized storage: misaligned block data")
    }
    Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const T, bytes.len() / size) })
}

fn dequantize_into<T: GgmlType>(blocks: &[T], out: &mut [f32]) -> Result<()> {
    let n = out.len();
    if n % T::BLCK_SIZE != 0 || n / T::BLCK_SIZE > blocks.len() {
        crate::bail!(
            "vulkan dequantize: {n} elements do not fit {} blocks of {}",
            blocks.len(),
            T::BLCK_SIZE
        )
    }
    T::to_float(&blocks[..n / T::BLCK_SIZE], out);
    Ok(())
}

impl QVulkanStorage {
    /// Whether this quantized tensor's weights live in device-local GPU VRAM (`GpuQuant`).
    pub fn is_on_gpu(&self) -> bool {
        self.gpu.is_some()
    }

    pub(crate) fn gpu_quant(&self) -> Option<&GpuQuant> {
        self.gpu.as_ref()
    }
    pub fn zeros(device: &VulkanDevice, elem_count: usize, dtype: GgmlDType) -> Result<Self> {
        let bytes = elem_count / dtype.block_size() * dtype.type_size();
        let mut data = device.alloc_buffer(bytes, DType::U8)?;
        data.as_bytes_mut().fill(0);
        Ok(Self {
            data: Some(data),
            gpu: None,
            dtype,
            device: device.clone(),
        })
    }

    pub fn from_bytes(device: &VulkanDevice, dtype: GgmlDType, bytes: &[u8]) -> Result<Self> {
        if qgpu::want_quant_on_gpu(device, dtype, bytes.len()) {
            if let Ok(g) = GpuQuant::from_ggml(device, dtype, bytes) {
                return Ok(Self {
                    data: None,
                    gpu: Some(g),
                    dtype,
                    device: device.clone(),
                });
            }
        }
        let data = device.upload_bytes(bytes, bytes.len(), DType::U8)?;
        Ok(Self {
            data: Some(data),
            gpu: None,
            dtype,
            device: device.clone(),
        })
    }

    fn maybe_promote(&mut self) {
        if self.gpu.is_some() {
            return;
        }
        let Some(data) = &self.data else { return };
        if !qgpu::want_quant_on_gpu(&self.device, self.dtype, data.capacity_bytes) {
            return;
        }
        if let Ok(g) = GpuQuant::from_ggml(&self.device, self.dtype, data.as_bytes()) {
            self.gpu = Some(g);
            self.data = None;
        }
    }

    pub fn dtype(&self) -> GgmlDType {
        self.dtype
    }

    pub fn device(&self) -> &VulkanDevice {
        &self.device
    }

    pub fn storage_size_in_bytes(&self) -> usize {
        match (&self.data, &self.gpu) {
            (Some(d), _) => d.capacity_bytes,
            (None, Some(g)) => g.ggml_bytes(),
            (None, None) => 0,
        }
    }

    fn elem_count(&self) -> usize {
        self.storage_size_in_bytes() / self.dtype.type_size() * self.dtype.block_size()
    }

    fn with_host_bytes<R>(&self, f: impl FnOnce(&[u8]) -> Result<R>) -> Result<R> {
        match (&self.data, &self.gpu) {
            (Some(d), _) => f(d.as_bytes()),
            (None, Some(g)) => {
                let v = g.to_ggml()?;
                let tmp = self.device.upload_bytes(&v, v.len(), DType::U8)?;
                f(tmp.as_bytes())
            }
            (None, None) => crate::bail!("vulkan quantized storage holds no data"),
        }
    }

    pub fn dequantize(&self, elem_count: usize) -> Result<VulkanStorage> {
        let elem_count = elem_count.min(self.elem_count());
        if let Some(g) = &self.gpu {
            match g.dequantize(elem_count, DType::F32, &self.device) {
                Ok(s) => return Ok(s),
                Err(_) => {}
            }
        }
        let mut out = self.device.alloc_buffer(elem_count, DType::F32)?;
        let dtype = self.dtype;
        self.with_host_bytes(|bytes| {
            let dst = out.as_mut_slice::<f32>()?;
            with_blocks!(dtype, bytes, |blocks| dequantize_into(blocks, dst))
        })?;
        Ok(out)
    }

    pub fn dequantize_f16(&self, elem_count: usize) -> Result<VulkanStorage> {
        if let Some(g) = &self.gpu {
            let n = elem_count.min(self.elem_count());
            match g.dequantize(n, DType::F16, &self.device) {
                Ok(s) => return Ok(s),
                Err(_) => {}
            }
        }
        let f32s = self.dequantize(elem_count)?;
        let src = f32s.as_slice::<f32>()?;
        let mut out = self.device.alloc_buffer(src.len(), DType::F16)?;
        for (d, s) in out.as_mut_slice::<f16>()?.iter_mut().zip(src.iter()) {
            *d = f16::from_f32(*s);
        }
        Ok(out)
    }

    fn write_quantized(&mut self, q: &dyn QuantizedType) -> Result<()> {
        let bytes = unsafe { std::slice::from_raw_parts(q.as_ptr(), q.storage_size_in_bytes()) };
        let expected = self.storage_size_in_bytes();
        if bytes.len() != expected {
            crate::bail!(
                "vulkan quantize: size mismatch {} vs {}",
                bytes.len(),
                expected
            )
        }
        self.gpu = None;
        match &mut self.data {
            Some(d) => d.as_bytes_mut().copy_from_slice(bytes),
            None => self.data = Some(self.device.upload_bytes(bytes, bytes.len(), DType::U8)?),
        }
        self.maybe_promote();
        Ok(())
    }

    pub fn quantize_onto(&mut self, src: &CpuStorage) -> Result<()> {
        let xs = src.as_slice::<f32>()?;
        let mut q = self.dtype.cpu_zeros(xs.len());
        q.from_float(xs);
        self.write_quantized(q.as_ref())
    }

    pub fn quantize_imatrix_onto(
        &mut self,
        src: &CpuStorage,
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        let xs = src.as_slice::<f32>()?;
        let mut q = self.dtype.cpu_zeros(xs.len());
        q.from_float_imatrix(xs, imatrix_weights, n_per_row);
        self.write_quantized(q.as_ref())
    }

    pub fn quantize(&mut self, src: &VulkanStorage) -> Result<()> {
        let xs = src.as_slice::<f32>()?;
        let mut q = self.dtype.cpu_zeros(xs.len());
        q.from_float(xs);
        self.write_quantized(q.as_ref())
    }

    pub fn quantize_imatrix(
        &mut self,
        src: &VulkanStorage,
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        let xs = src.as_slice::<f32>()?;
        let mut q = self.dtype.cpu_zeros(xs.len());
        q.from_float_imatrix(xs, imatrix_weights, n_per_row);
        self.write_quantized(q.as_ref())
    }

    pub fn data(&self) -> Result<Vec<u8>> {
        self.with_host_bytes(|b| Ok(b.to_vec()))
    }

    pub fn embedding(
        &self,
        rows: usize,
        hidden: usize,
        ids: &VulkanStorage,
        ids_l: &Layout,
    ) -> Result<VulkanStorage> {
        let ids: Vec<u32> = match ids.dtype {
            DType::U32 => {
                let s = ids.as_slice::<u32>()?;
                match ids_l.contiguous_offsets() {
                    Some((a, b)) => s[a..b].to_vec(),
                    None => ids_l.strided_index().map(|i| s[i]).collect(),
                }
            }
            dt => crate::bail!("vulkan quantized embedding expects u32 ids, got {dt:?}"),
        };
        let block = self.dtype.block_size();
        if hidden % block != 0 {
            crate::bail!(
                "quantized embedding hidden size {hidden} is not divisible by block size {block}"
            )
        }
        if let Some(g) = &self.gpu {
            match g.embedding(rows, hidden, &ids, &self.device) {
                Ok(s) => return Ok(s),
                Err(_) => {}
            }
        }
        let row_bytes = hidden / block * self.dtype.type_size();
        if self.storage_size_in_bytes() != rows * row_bytes {
            crate::bail!("vulkan quantized embedding: storage does not hold {rows}x{hidden} values")
        }
        let mut out = self.device.alloc_buffer(ids.len() * hidden, DType::F32)?;
        let dtype = self.dtype;
        self.with_host_bytes(|src| {
            let dst = out.as_mut_slice::<f32>()?;
            for (o, &id) in ids.iter().enumerate() {
                let id = id as usize;
                if id >= rows {
                    crate::bail!("embedding id {id} is out of range for {rows} rows")
                }
                let row = &src[id * row_bytes..(id + 1) * row_bytes];
                let dst = &mut dst[o * hidden..(o + 1) * hidden];
                with_blocks!(dtype, row, |blocks| dequantize_into(blocks, dst))?;
            }
            Ok(())
        })?;
        Ok(out)
    }

    /// `x @ self^T` where `self` is a `(n, k)` quantized matrix.
    pub fn fwd(
        &self,
        self_shape: &Shape,
        storage: &VulkanStorage,
        layout: &Layout,
    ) -> Result<(VulkanStorage, Shape)> {
        let (dst_shape, mkn) = qmatmul_shapes(self_shape, layout)?;
        if let Some(g) = &self.gpu {
            if let Ok(out) = g.matmul(mkn, storage, layout) {
                let in_dtype = storage.dtype();
                return match in_dtype {
                    DType::F32 => Ok((out, dst_shape)),
                    DType::F16 | DType::BF16 => Ok((
                        qgpu::f32_to_f16_bf16_gpu(&self.device, &out, in_dtype)?,
                        dst_shape,
                    )),
                    _ => {
                        let out = out.to_dtype(&Layout::contiguous(&dst_shape), in_dtype)?;
                        Ok((out, dst_shape))
                    }
                };
            }
        }
        let dtype = self.dtype;
        self.with_host_bytes(|weights| {
            qmatmul(storage, layout, &dst_shape, mkn, |lhs, dst| {
                with_blocks!(dtype, weights, |blocks| super::k_quants::matmul(
                    mkn, lhs, blocks, dst
                ))
            })
        })
    }

    pub fn indexed_moe_forward(
        &self,
        self_shape: &Shape,
        x: &VulkanStorage,
        x_l: &Layout,
        ids: &VulkanStorage,
        ids_l: &Layout,
    ) -> Result<(VulkanStorage, Shape)> {
        let (n_exp, n, k) = self_shape.dims3()?;
        let (bsz, topk) = ids_l.shape().dims2()?;
        let x_dims = x_l.dims();
        let x_stride_t = match x_dims {
            [b, k_in] if *b == bsz && *k_in == k => 1,
            [b, tk, k_in] if *b == bsz && (*tk == 1 || *tk == topk) && *k_in == k => *tk,
            _ => crate::bail!(
                "vulkan indexed_moe_forward: incompatible x shape {x_dims:?} for batch={bsz}, topk={topk}, k={k}"
            ),
        };
        let out_shape = Shape::from((bsz, topk, n));
        let in_dtype = x.dtype();
        if let Some(g) = &self.gpu {
            if let Ok(out32) = g.indexed_moe_forward((n_exp, n, k), x, x_l, ids, ids_l) {
                return match in_dtype {
                    DType::F32 => Ok((out32, out_shape)),
                    DType::F16 | DType::BF16 => Ok((
                        qgpu::f32_to_f16_bf16_gpu(&self.device, &out32, in_dtype)?,
                        out_shape,
                    )),
                    _ => Ok((
                        out32.to_dtype(&Layout::contiguous(&out_shape), in_dtype)?,
                        out_shape,
                    )),
                };
            }
        }
        // Host fallback over mapped buffers for formats/shapes not resident in GPU VRAM.
        let x_f32_cpu = x.try_host_view()?.to_dtype(x_l, DType::F32)?;
        let x_f32 = x_f32_cpu.as_slice::<f32>()?;
        let ids_u32_cpu = ids.try_host_view()?.to_dtype(ids_l, DType::U32)?;
        let ids_u32 = ids_u32_cpu.as_slice::<u32>()?;
        let exp_bytes = (n * k / self.dtype.block_size()) * self.dtype.type_size();
        let mut out = self.device.alloc_buffer(bsz * topk * n, DType::F32)?;
        let dst = out.as_mut_slice::<f32>()?;
        let dtype = self.dtype;
        self.with_host_bytes(|weights| {
            for bi in 0..bsz {
                for ti in 0..topk {
                    let eid = ids_u32[bi * topk + ti] as usize;
                    if eid >= n_exp {
                        crate::bail!("vulkan indexed_moe_forward: expert id {eid} >= {n_exp}");
                    }
                    let x_slot = bi * x_stride_t + if x_stride_t > 1 { ti } else { 0 };
                    let lhs = &x_f32[x_slot * k..(x_slot + 1) * k];
                    let w_exp = &weights[eid * exp_bytes..(eid + 1) * exp_bytes];
                    let o_slice = &mut dst[(bi * topk + ti) * n..(bi * topk + ti + 1) * n];
                    with_blocks!(dtype, w_exp, |blocks| super::k_quants::matmul(
                        (1, k, n),
                        lhs,
                        blocks,
                        o_slice,
                    ))?;
                }
            }
            Ok(())
        })?;
        if in_dtype == DType::F32 {
            Ok((out, out_shape))
        } else {
            let out = out.to_dtype(&Layout::contiguous(&out_shape), in_dtype)?;
            Ok((out, out_shape))
        }
    }
}

pub(crate) fn qmatmul_shapes(
    self_shape: &Shape,
    layout: &Layout,
) -> Result<(Shape, (usize, usize, usize))> {
    let (n, k) = self_shape.dims2()?;
    let src_shape = layout.shape();
    if src_shape.rank() < 2 {
        crate::bail!("input tensor has only one dimension {layout:?}")
    }
    let mut dst_dims = src_shape.dims().to_vec();
    let last_k = dst_dims.pop().unwrap();
    if last_k != k {
        crate::bail!("input tensor {layout:?} incompatible with {:?}", self_shape)
    }
    dst_dims.push(n);
    let dst_shape = Shape::from(dst_dims);
    let m = dst_shape.elem_count() / n.max(1);
    Ok((dst_shape, (m, k, n)))
}

/// Runs `f(lhs_f32, dst_f32)` on the input activations and returns the result
/// in the input dtype. Contiguous f32 inputs are read in place.
pub(crate) fn qmatmul(
    storage: &VulkanStorage,
    layout: &Layout,
    dst_shape: &Shape,
    (m, _k, n): (usize, usize, usize),
    f: impl FnOnce(&[f32], &mut [f32]) -> Result<()>,
) -> Result<(VulkanStorage, Shape)> {
    let dev = storage.device().clone();
    let in_dtype = storage.dtype();
    let mut out = dev.alloc_buffer(m * n, DType::F32)?;
    let owned;
    let lhs: &[f32] = match (in_dtype, layout.contiguous_offsets()) {
        (DType::F32, Some((a, b))) => &storage.as_slice::<f32>()?[a..b],
        _ => {
            let view = storage.host_view();
            owned = view.to_dtype(layout, DType::F32)?;
            owned.as_slice::<f32>()?
        }
    };
    if m > 0 && n > 0 {
        f(lhs, out.as_mut_slice::<f32>()?)?;
    }
    if in_dtype == DType::F32 {
        return Ok((out, dst_shape.clone()));
    }
    let out = out.to_dtype(&Layout::contiguous(dst_shape), in_dtype)?;
    Ok((out, dst_shape.clone()))
}

pub fn load_quantized(device: &VulkanDevice, dtype: GgmlDType, data: &[u8]) -> Result<QStorage> {
    Ok(QStorage::Vulkan(QVulkanStorage::from_bytes(
        device, dtype, data,
    )?))
}

/// Matmul of activations stored on a Vulkan device with quantized weights that
/// stayed in CPU memory.
pub fn fwd_cpu_weights(
    weights: &dyn QuantizedType,
    self_shape: &Shape,
    storage: &VulkanStorage,
    layout: &Layout,
) -> Result<(VulkanStorage, Shape)> {
    let (dst_shape, mkn) = qmatmul_shapes(self_shape, layout)?;
    qmatmul(storage, layout, &dst_shape, mkn, |lhs, dst| {
        weights.matmul_t(mkn, lhs, dst)
    })
}
