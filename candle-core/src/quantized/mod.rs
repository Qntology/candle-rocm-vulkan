use crate::{
    backend::{BackendDevice, BackendStorage}, CpuStorage, DType, Device, Result, Shape, Storage, Tensor, D,
};
use k_quants::*;
use std::{borrow::Cow, sync::OnceLock};

#[cfg(target_feature = "avx2")]
pub mod avx;
mod dummy_cuda;
mod dummy_metal;
pub mod bonsai;
pub mod ggml_file;
pub mod gguf_file;
pub mod imatrix_file;
pub mod importance;
pub mod k_quants;
pub mod nvfp;
pub use bonsai::{
    BonsaiQ2Weight, BONSAI_BLOCK_BYTES, BONSAI_BLOCK_ELEMS, BONSAI_INV_SQRT_128,
};
pub use nvfp::{
    decode_nvfp8_rows, encode_nvfp4_rows, encode_nvfp4_rows_gptq, encode_nvfp8_rows,
    encode_nvfp8_rows_gptq, NvfpEncodedParts, NvfpFormat, NvfpPlanarLayout, NvfpWeight,
};
#[cfg(feature = "metal")]
pub mod metal;
#[cfg(not(target_arch = "wasm32"))]
pub mod tokenizer;
#[cfg(not(feature = "metal"))]
mod metal {
    pub use super::dummy_metal::*;
}
#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "cuda")]
pub mod fast_mmq;
#[cfg(feature = "cuda")]
pub mod fast_mmvq;
#[cfg(feature = "cuda")]
pub mod w8a16;
#[cfg(not(feature = "cuda"))]
mod cuda {
    pub use super::dummy_cuda::*;
}
#[cfg(not(feature = "rocm"))]
mod dummy_rocm;
#[cfg(feature = "rocm")]
pub mod rocm;
#[cfg(not(feature = "rocm"))]
mod rocm {
    pub use super::dummy_rocm::*;
}
#[cfg(not(feature = "vulkan"))]
mod dummy_vulkan;
#[cfg(feature = "vulkan")]
pub mod vulkan;
#[cfg(not(feature = "vulkan"))]
mod vulkan {
    pub use super::dummy_vulkan::*;
}

#[cfg(target_feature = "neon")]
pub mod neon;
#[cfg(target_feature = "simd128")]
pub mod simd128;
pub mod utils;
use half::{bf16, f16};

pub use k_quants::GgmlType;

fn as_t_slice<T>(data: &[u8]) -> &[T] {
    let size = std::mem::size_of::<T>();
    assert_eq!(
        data.len() % size,
        0,
        "Data length must be a multiple of T's size"
    );
    let ptr = data.as_ptr();
    assert_eq!(
        (ptr as usize) % std::mem::align_of::<T>(),
        0,
        "Data pointer must be aligned to T's alignment"
    );
    unsafe { std::slice::from_raw_parts(ptr as *const T, data.len() / size) }
}

pub struct QTensor {
    storage: QStorage,
    shape: Shape,
    /// Lazily initialized storage for repacked quantized data. Currently raw bits, could be `QStorage` in the future.
    /// Not always used.
    #[allow(dead_code)]
    repacked_qs: OnceLock<Option<Vec<u8>>>,
}

impl Device {
    fn qzeros(&self, elem_count: usize, dtype: GgmlDType) -> Result<QStorage> {
        match self {
            Device::Cpu => {
                let storage = dtype.cpu_zeros(elem_count);
                Ok(QStorage::Cpu(storage))
            }
            Device::Metal(metal) => {
                let storage = metal::QMetalStorage::zeros(metal, elem_count, dtype)?;
                Ok(QStorage::Metal(storage))
            }
            Device::Cuda(cuda) => {
                let storage = cuda::QCudaStorage::zeros(cuda, elem_count, dtype)?;
                Ok(QStorage::Cuda(storage))
            }
            Device::Rocm(rocm) => {
                let storage = rocm::QRocmStorage::zeros(rocm, elem_count, dtype)?;
                Ok(QStorage::Rocm(storage))
            }
            Device::OpenCl(ocl) => {
                // M4 dense-on-OpenCl strategy: hold the weights as a dequantized
                // f32 buffer on the OpenCl device (OpenClStorage).  Block-quantized
                // dtypes other than f32 are errors here; f32 is what the deepseek4
                // mmap loader builds for a `--device opencl` run.
                let shape = crate::Shape::from(vec![elem_count, 1]);
                let storage = ocl.zeros_impl(&shape, crate::DType::F32)?;
                Ok(QStorage::OpenCl(storage))
            }
            Device::Vulkan(vk) => {
                let storage = vulkan::QVulkanStorage::zeros(vk, elem_count, dtype)?;
                Ok(QStorage::Vulkan(storage))
            }
        }
    }
}

pub enum QStorage {
    Cpu(Box<dyn QuantizedType>),
    Metal(metal::QMetalStorage),
    Cuda(cuda::QCudaStorage),
    Rocm(rocm::QRocmStorage),
    OpenCl(crate::OpenClStorage),
    Vulkan(vulkan::QVulkanStorage),
}

impl QStorage {
    pub fn from_data(data: Cow<'_, [u8]>, device: &Device, dtype: GgmlDType) -> Result<Self> {
        let data: &[u8] = &data;
        match device {
            Device::Cpu => Ok(Self::Cpu(dtype.from_data(Cow::Borrowed(data)))),
            Device::Metal(d) => match dtype {
                GgmlDType::F32 => metal::load_quantized(d, as_t_slice::<f32>(data)),
                GgmlDType::F16 => metal::load_quantized(d, as_t_slice::<f16>(data)),
                GgmlDType::Q4_0 => metal::load_quantized(d, as_t_slice::<BlockQ4_0>(data)),
                GgmlDType::Q4_1 => metal::load_quantized(d, as_t_slice::<BlockQ4_1>(data)),
                GgmlDType::Q5_0 => metal::load_quantized(d, as_t_slice::<BlockQ5_0>(data)),
                GgmlDType::Q5_1 => metal::load_quantized(d, as_t_slice::<BlockQ5_1>(data)),
                GgmlDType::Q8_0 => metal::load_quantized(d, as_t_slice::<BlockQ8_0>(data)),
                GgmlDType::Q8_1 => metal::load_quantized(d, as_t_slice::<BlockQ8_1>(data)),
                GgmlDType::Q2K => metal::load_quantized(d, as_t_slice::<BlockQ2K>(data)),
                GgmlDType::Q3K => metal::load_quantized(d, as_t_slice::<BlockQ3K>(data)),
                GgmlDType::Q4K => metal::load_quantized(d, as_t_slice::<BlockQ4K>(data)),
                GgmlDType::Q5K => metal::load_quantized(d, as_t_slice::<BlockQ5K>(data)),
                GgmlDType::Q6K => metal::load_quantized(d, as_t_slice::<BlockQ6K>(data)),
                GgmlDType::Q8K => metal::load_quantized(d, as_t_slice::<BlockQ8K>(data)),
                GgmlDType::BF16 => metal::load_quantized(d, as_t_slice::<bf16>(data)),
            },
            Device::Cuda(d) => match dtype {
                GgmlDType::F32 => cuda::load_quantized(d, as_t_slice::<f32>(data)),
                GgmlDType::F16 => cuda::load_quantized(d, as_t_slice::<f16>(data)),
                GgmlDType::Q4_0 => cuda::load_quantized(d, as_t_slice::<BlockQ4_0>(data)),
                GgmlDType::Q4_1 => cuda::load_quantized(d, as_t_slice::<BlockQ4_1>(data)),
                GgmlDType::Q5_0 => cuda::load_quantized(d, as_t_slice::<BlockQ5_0>(data)),
                GgmlDType::Q5_1 => cuda::load_quantized(d, as_t_slice::<BlockQ5_1>(data)),
                GgmlDType::Q8_0 => cuda::load_quantized(d, as_t_slice::<BlockQ8_0>(data)),
                GgmlDType::Q8_1 => cuda::load_quantized(d, as_t_slice::<BlockQ8_1>(data)),
                GgmlDType::Q2K => cuda::load_quantized(d, as_t_slice::<BlockQ2K>(data)),
                GgmlDType::Q3K => cuda::load_quantized(d, as_t_slice::<BlockQ3K>(data)),
                GgmlDType::Q4K => cuda::load_quantized(d, as_t_slice::<BlockQ4K>(data)),
                GgmlDType::Q5K => cuda::load_quantized(d, as_t_slice::<BlockQ5K>(data)),
                GgmlDType::Q6K => cuda::load_quantized(d, as_t_slice::<BlockQ6K>(data)),
                GgmlDType::Q8K => cuda::load_quantized(d, as_t_slice::<BlockQ8K>(data)),
                GgmlDType::BF16 => cuda::load_quantized(d, as_t_slice::<bf16>(data)),
            },
            Device::Rocm(d) => rocm::load_quantized(d, dtype, data),
            Device::OpenCl(d) => {
                // f32 only (dequantized dense set on the device); the deepseek4
                // mmap loader supplies f32 here.  True block dtypes are not held
                // on OpenCl in M4.
                match dtype {
                    GgmlDType::F32 => {
                        let f32s = as_t_slice::<f32>(data);
                        Ok(QStorage::OpenCl(
                            crate::OpenClStorage::from_vec(f32s.to_vec(), d)?
                        ))
                    }
                    _ => crate::bail!(
                        "opencl quantized storage is f32-only (M4); got {dtype:?}"
                    ),
                }
            }
            Device::Vulkan(d) => vulkan::load_quantized(d, dtype, data),
        }
    }

    fn block_size(&self) -> usize {
        match self {
            QStorage::Cpu(storage) => storage.block_size(),
            QStorage::Metal(storage) => storage.dtype().block_size(),
            QStorage::Cuda(storage) => storage.dtype().block_size(),
            QStorage::Rocm(storage) => storage.dtype().block_size(),
            QStorage::OpenCl(_) => 1,   // f32 block size
            QStorage::Vulkan(storage) => storage.dtype().block_size(),
        }
    }

    fn dtype(&self) -> GgmlDType {
        match self {
            QStorage::Cpu(storage) => storage.dtype(),
            QStorage::Metal(storage) => storage.dtype(),
            QStorage::Cuda(storage) => storage.dtype(),
            QStorage::Rocm(storage) => storage.dtype(),
            QStorage::OpenCl(_) => GgmlDType::F32,
            QStorage::Vulkan(storage) => storage.dtype(),
        }
    }

    fn device(&self) -> Device {
        match self {
            QStorage::Cpu(_storage) => Device::Cpu,
            QStorage::Metal(storage) => Device::Metal(storage.device().clone()),
            QStorage::Cuda(storage) => Device::Cuda(storage.device().clone()),
            QStorage::Rocm(storage) => Device::Rocm(storage.device().clone()),
            QStorage::OpenCl(storage) => Device::OpenCl(storage.device().clone()),
            QStorage::Vulkan(storage) => Device::Vulkan(storage.device().clone()),
        }
    }

    fn size_in_bytes(&self) -> usize {
        match self {
            QStorage::Cpu(storage) => storage.storage_size_in_bytes(),
            QStorage::Metal(storage) => storage.storage_size_in_bytes(),
            QStorage::Cuda(storage) => storage.storage_size_in_bytes(),
            QStorage::Rocm(storage) => storage.storage_size_in_bytes(),
            QStorage::OpenCl(storage) => storage.numel * storage.dtype.size_in_bytes(),
            QStorage::Vulkan(storage) => storage.storage_size_in_bytes(),
        }
    }

    fn quantize(&mut self, src: &Storage) -> Result<()> {
        match (self, src) {
            (QStorage::Cpu(storage), Storage::Cpu(src)) => {
                storage.from_float(src.as_slice::<f32>()?);
            }
            (QStorage::Metal(storage), Storage::Metal(src)) => storage.quantize(src)?,
            (QStorage::Cuda(storage), Storage::Cuda(src)) => storage.quantize(src)?,
            (QStorage::Rocm(storage), Storage::Rocm(src)) => storage.quantize(src)?,
            (QStorage::OpenCl(dst), Storage::OpenCl(src)) => {
                let cpu = src.to_cpu_storage()?;
                let dev = dst.device.clone();
                *dst = dev.storage_from_cpu_storage(&cpu)?;
            }
            (QStorage::OpenCl(dst), Storage::Cpu(src)) => {
                let dev = dst.device.clone();
                *dst = dev.storage_from_cpu_storage(src)?;
            }
            (QStorage::Vulkan(storage), Storage::Vulkan(src)) => storage.quantize(src)?,
            (QStorage::Vulkan(storage), Storage::Cpu(src)) => storage.quantize_onto(src)?,
            _ => crate::bail!("Invalid quantize storage locations do not match"),
        }
        Ok(())
    }

    fn quantize_imatrix(
        &mut self,
        src: &Storage,
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        match (self, src) {
            (QStorage::Cpu(storage), Storage::Cpu(src)) => {
                storage.from_float_imatrix(src.as_slice::<f32>()?, imatrix_weights, n_per_row);
            }
            (QStorage::Metal(storage), Storage::Metal(src)) => {
                storage.quantize_imatrix(src, imatrix_weights, n_per_row)?
            }
            (QStorage::Cuda(storage), Storage::Cuda(src)) => {
                storage.quantize_imatrix(src, imatrix_weights, n_per_row)?
            }
            (QStorage::Rocm(storage), Storage::Rocm(src)) => {
                storage.quantize_imatrix(src, imatrix_weights, n_per_row)?
            }
            (QStorage::OpenCl(dst), Storage::OpenCl(src)) => {
                let _ = (imatrix_weights, n_per_row);
                let cpu = src.to_cpu_storage()?;
                let dev = dst.device.clone();
                *dst = dev.storage_from_cpu_storage(&cpu)?;
            }
            (QStorage::Vulkan(storage), Storage::Vulkan(src)) => {
                storage.quantize_imatrix(src, imatrix_weights, n_per_row)?
            }
            _ => crate::bail!("Invalid quantize storage locations do not match"),
        }
        Ok(())
    }

    fn quantize_onto(&mut self, src: &Storage) -> Result<()> {
        match (self, src) {
            (QStorage::Cpu(storage), Storage::Cpu(src)) => {
                storage.from_float(src.as_slice::<f32>()?);
            }
            (QStorage::Metal(storage), Storage::Cpu(src)) => storage.quantize_onto(src)?,
            (QStorage::Cuda(storage), Storage::Cpu(src)) => storage.quantize_onto(src)?,
            (QStorage::Rocm(storage), Storage::Cpu(src)) => storage.quantize_onto(src)?,
            (QStorage::OpenCl(dst), Storage::Cpu(src)) => {
                let dev = dst.device.clone();
                *dst = dev.storage_from_cpu_storage(src)?;
            }
            (QStorage::Vulkan(storage), Storage::Cpu(src)) => storage.quantize_onto(src)?,
            _ => crate::bail!("Invalid quantize source storage locations: not on cpu"),
        }
        Ok(())
    }

    fn quantize_imatrix_onto(
        &mut self,
        src: &Storage,
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        match (self, src) {
            (QStorage::Cpu(storage), Storage::Cpu(src)) => {
                storage.from_float_imatrix(src.as_slice::<f32>()?, imatrix_weights, n_per_row);
            }
            (QStorage::Metal(storage), Storage::Cpu(src)) => {
                storage.quantize_imatrix_onto(src, imatrix_weights, n_per_row)?
            }
            (QStorage::Cuda(storage), Storage::Cpu(src)) => {
                storage.quantize_imatrix_onto(src, imatrix_weights, n_per_row)?
            }
            (QStorage::Rocm(storage), Storage::Cpu(src)) => {
                storage.quantize_imatrix_onto(src, imatrix_weights, n_per_row)?
            }
            (QStorage::OpenCl(dst), Storage::Cpu(src)) => {
                let _ = (imatrix_weights, n_per_row);
                let dev = dst.device.clone();
                *dst = dev.storage_from_cpu_storage(src)?;
            }
            (QStorage::Vulkan(storage), Storage::Cpu(src)) => {
                storage.quantize_imatrix_onto(src, imatrix_weights, n_per_row)?
            }
            _ => crate::bail!("Invalid quantize storage locations do not match"),
        }
        Ok(())
    }

    fn dequantize(&self, elem_count: usize) -> Result<Storage> {
        match self {
            QStorage::Cpu(storage) => Ok(Storage::Cpu(storage.dequantize(elem_count)?)),
            QStorage::Metal(storage) => Ok(Storage::Metal(storage.dequantize(elem_count)?)),
            QStorage::Cuda(storage) => Ok(Storage::Cuda(storage.dequantize(elem_count)?)),
            QStorage::Rocm(storage) => Ok(Storage::Rocm(
                storage.dequantize_range_to(0, elem_count, DType::F32)?,
            )),
            QStorage::OpenCl(storage) => {
                let cpu = storage.to_cpu_storage()?;
                Ok(Storage::OpenCl(storage.device.storage_from_cpu_storage(&cpu)?))
            },
            QStorage::Vulkan(storage) => Ok(Storage::Vulkan(storage.dequantize(elem_count)?)),
        }
    }

    fn data(&self) -> Result<Cow<'_, [u8]>> {
        match self {
            QStorage::Cpu(storage) => {
                let data_ptr = storage.as_ptr();
                let size_in_bytes = storage.storage_size_in_bytes();
                let data = unsafe { std::slice::from_raw_parts(data_ptr, size_in_bytes) };
                Ok(Cow::from(data))
            }
            QStorage::Cuda(storage) => Ok(Cow::from(storage.data()?)),
            QStorage::Metal(storage) => Ok(Cow::from(storage.data()?)),
            QStorage::Rocm(storage) => Ok(Cow::from(storage.data()?)),
            QStorage::OpenCl(_) => crate::bail!("opencl QStorage::data is not supported (M4)"),
            QStorage::Vulkan(storage) => Ok(Cow::from(storage.data()?)),
        }
    }

    pub fn device_ptr(&self) -> Result<*const u8> {
        match self {
            QStorage::Cuda(storage) => storage.device_ptr(),
            QStorage::Rocm(storage) => storage.device_ptr(),
            QStorage::OpenCl(_) | QStorage::Metal(_) | QStorage::Cpu(_) | QStorage::Vulkan(_) => {
                crate::bail!("not implemented");
            }
        }
    }

    #[cfg(feature = "cuda")]
    pub fn device_ptr_with_guard<'a>(
        &'a self,
        stream: &'a crate::cuda_backend::cudarc::driver::CudaStream,
    ) -> Result<(
        *const u8,
        crate::cuda_backend::cudarc::driver::SyncOnDrop<'a>,
    )> {
        match self {
            QStorage::Cuda(storage) => storage.device_ptr_with_guard(stream),
            QStorage::Metal(_)
            | QStorage::Cpu(_)
            | QStorage::Rocm(_)
            | QStorage::OpenCl(_)
            | QStorage::Vulkan(_) => {
                crate::bail!("not implemented");
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlDType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
}

impl GgmlDType {
    pub(crate) fn from_u32(u: u32) -> Result<Self> {
        let dtype = match u {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            // https://github.com/ggerganov/ggml/blob/29d87fc6676e7ed0cdfdec0804b06001d9c2bb44/include/ggml.h#L389
            30 => Self::BF16,
            _ => crate::bail!("unknown dtype for tensor {u}"),
        };
        Ok(dtype)
    }

    pub(crate) fn to_u32(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q8_1 => 9,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Q8K => 15,
            // https://github.com/ggerganov/ggml/blob/29d87fc6676e7ed0cdfdec0804b06001d9c2bb44/include/ggml.h#L389
            Self::BF16 => 30,
        }
    }

    /// The block dtype
    pub fn cpu_zeros(&self, elem_count: usize) -> Box<dyn QuantizedType> {
        match self {
            Self::F32 => Box::new(vec![f32::zeros(); elem_count]),
            Self::F16 => Box::new(vec![f16::zeros(); elem_count]),
            Self::Q4_0 => Box::new(vec![BlockQ4_0::zeros(); elem_count / BlockQ4_0::BLCK_SIZE]),
            Self::Q4_1 => Box::new(vec![BlockQ4_1::zeros(); elem_count / BlockQ4_1::BLCK_SIZE]),
            Self::Q5_0 => Box::new(vec![BlockQ5_0::zeros(); elem_count / BlockQ5_0::BLCK_SIZE]),
            Self::Q5_1 => Box::new(vec![BlockQ5_1::zeros(); elem_count / BlockQ5_1::BLCK_SIZE]),
            Self::Q8_0 => Box::new(vec![BlockQ8_0::zeros(); elem_count / BlockQ8_0::BLCK_SIZE]),
            Self::Q8_1 => Box::new(vec![BlockQ8_1::zeros(); elem_count / BlockQ8_1::BLCK_SIZE]),
            Self::Q2K => Box::new(vec![BlockQ2K::zeros(); elem_count / BlockQ2K::BLCK_SIZE]),
            Self::Q3K => Box::new(vec![BlockQ3K::zeros(); elem_count / BlockQ3K::BLCK_SIZE]),
            Self::Q4K => Box::new(vec![BlockQ4K::zeros(); elem_count / BlockQ4K::BLCK_SIZE]),
            Self::Q5K => Box::new(vec![BlockQ5K::zeros(); elem_count / BlockQ5K::BLCK_SIZE]),
            Self::Q6K => Box::new(vec![BlockQ6K::zeros(); elem_count / BlockQ6K::BLCK_SIZE]),
            Self::Q8K => Box::new(vec![BlockQ8K::zeros(); elem_count / BlockQ8K::BLCK_SIZE]),
            Self::BF16 => Box::new(vec![bf16::zeros(); elem_count]),
        }
    }

    pub fn from_data(&self, data: Cow<'_, [u8]>) -> Box<dyn QuantizedType> {
        let data: &[u8] = &data;
        match self {
            Self::F32 => Box::new(as_t_slice::<f32>(data).to_vec()),
            Self::F16 => Box::new(as_t_slice::<f16>(data).to_vec()),
            Self::Q4_0 => Box::new(as_t_slice::<BlockQ4_0>(data).to_vec()),
            Self::Q4_1 => Box::new(as_t_slice::<BlockQ4_1>(data).to_vec()),
            Self::Q5_0 => Box::new(as_t_slice::<BlockQ5_0>(data).to_vec()),
            Self::Q5_1 => Box::new(as_t_slice::<BlockQ5_1>(data).to_vec()),
            Self::Q8_0 => Box::new(as_t_slice::<BlockQ8_0>(data).to_vec()),
            Self::Q8_1 => Box::new(as_t_slice::<BlockQ8_1>(data).to_vec()),
            Self::Q2K => Box::new(as_t_slice::<BlockQ2K>(data).to_vec()),
            Self::Q3K => Box::new(as_t_slice::<BlockQ3K>(data).to_vec()),
            Self::Q4K => Box::new(as_t_slice::<BlockQ4K>(data).to_vec()),
            Self::Q5K => Box::new(as_t_slice::<BlockQ5K>(data).to_vec()),
            Self::Q6K => Box::new(as_t_slice::<BlockQ6K>(data).to_vec()),
            Self::Q8K => Box::new(as_t_slice::<BlockQ8K>(data).to_vec()),
            Self::BF16 => Box::new(as_t_slice::<bf16>(data).to_vec()),
        }
    }

    /// The type size for blocks in bytes.
    pub fn type_size(&self) -> usize {
        use k_quants::*;
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => std::mem::size_of::<BlockQ4_0>(),
            Self::Q4_1 => std::mem::size_of::<BlockQ4_1>(),
            Self::Q5_0 => std::mem::size_of::<BlockQ5_0>(),
            Self::Q5_1 => std::mem::size_of::<BlockQ5_1>(),
            // https://github.com/ggerganov/llama.cpp/blob/468ea24fb4633a0d681f7ac84089566c1c6190cb/ggml.c#L932
            Self::Q8_0 => std::mem::size_of::<BlockQ8_0>(),
            Self::Q8_1 => std::mem::size_of::<BlockQ8_1>(),
            Self::Q2K => std::mem::size_of::<BlockQ2K>(),
            Self::Q3K => std::mem::size_of::<BlockQ3K>(),
            Self::Q4K => std::mem::size_of::<BlockQ4K>(),
            Self::Q5K => std::mem::size_of::<BlockQ5K>(),
            Self::Q6K => std::mem::size_of::<BlockQ6K>(),
            Self::Q8K => std::mem::size_of::<BlockQ8K>(),
        }
    }

    /// The block size, i.e. the number of elements stored in each block.
    pub fn block_size(&self) -> usize {
        match self {
            Self::F32 => 1,
            Self::F16 | Self::BF16 => 1,
            Self::Q4_0 => k_quants::QK4_0,
            Self::Q4_1 => k_quants::QK4_1,
            Self::Q5_0 => k_quants::QK5_0,
            Self::Q5_1 => k_quants::QK5_1,
            Self::Q8_0 => k_quants::QK8_0,
            Self::Q8_1 => k_quants::QK8_1,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K | Self::Q8K => k_quants::QK_K,
        }
    }
}

// A version of GgmlType without `vec_dot` so that it can be dyn boxed.
pub trait QuantizedType: Send + Sync {
    fn dtype(&self) -> GgmlDType;
    fn matmul_t(&self, mkn: (usize, usize, usize), lhs: &[f32], dst: &mut [f32]) -> Result<()>;
    fn matmul_t_f16(&self, mkn: (usize, usize, usize), lhs: &[f16], dst: &mut [f16]) -> Result<()>;
    fn embedding(&self, ids: &[u32], rows: usize, hidden: usize) -> Result<CpuStorage>;
    fn dequantize(&self, elem_count: usize) -> Result<CpuStorage>;
    fn storage_size_in_bytes(&self) -> usize;
    fn as_ptr(&self) -> *const u8;
    fn block_size(&self) -> usize;
    #[allow(clippy::wrong_self_convention)]
    fn from_float(&mut self, xs: &[f32]);
    #[allow(clippy::wrong_self_convention)]
    fn from_float_imatrix(&mut self, xs: &[f32], imatrix_weights: &[f32], n_per_row: usize);
    fn size(&self) -> usize;
}

impl<T: k_quants::GgmlType + Send + Sync> QuantizedType for Vec<T> {
    fn matmul_t(&self, mkn: (usize, usize, usize), lhs: &[f32], dst: &mut [f32]) -> Result<()> {
        k_quants::matmul(mkn, lhs, self.as_slice(), dst)
    }
    fn matmul_t_f16(&self, mkn: (usize, usize, usize), lhs: &[f16], dst: &mut [f16]) -> Result<()> {
        k_quants::matmul_f16(mkn, lhs, self.as_slice(), dst)
    }

    fn embedding(&self, ids: &[u32], rows: usize, hidden: usize) -> Result<CpuStorage> {
        if !hidden.is_multiple_of(T::BLCK_SIZE) {
            crate::bail!(
                "quantized embedding hidden size {hidden} is not divisible by block size {}",
                T::BLCK_SIZE
            )
        }
        let row_blocks = hidden / T::BLCK_SIZE;
        if self.len() != rows * row_blocks {
            crate::bail!(
                "quantized tensor has {} blocks, expected {}",
                self.len(),
                rows * row_blocks
            )
        }
        let mut out = vec![0f32; ids.len() * hidden];
        for (out_row, &row_id) in ids.iter().enumerate() {
            let row = row_id as usize;
            if row >= rows {
                crate::bail!("embedding id {row} is out of range for {rows} rows")
            }
            let src = &self[row * row_blocks..(row + 1) * row_blocks];
            let dst = &mut out[out_row * hidden..(out_row + 1) * hidden];
            T::to_float(src, dst);
        }
        Ok(CpuStorage::F32(out))
    }

    fn size(&self) -> usize {
        self.len() * core::mem::size_of::<T>()
    }

    fn from_float(&mut self, xs: &[f32]) {
        T::from_float(xs, self)
    }

    fn from_float_imatrix(&mut self, xs: &[f32], imatrix_weights: &[f32], n_per_row: usize) {
        T::from_float_imatrix(xs, self, imatrix_weights, n_per_row)
    }

    fn dtype(&self) -> GgmlDType {
        T::DTYPE
    }

    fn block_size(&self) -> usize {
        T::BLCK_SIZE
    }

    fn dequantize(&self, elem_count: usize) -> Result<CpuStorage> {
        let mut ys = vec![0.0f32; elem_count];
        T::to_float(self.as_slice(), &mut ys);
        Ok(CpuStorage::F32(ys))
    }

    fn storage_size_in_bytes(&self) -> usize {
        self.len() * std::mem::size_of::<T>()
    }

    fn as_ptr(&self) -> *const u8 {
        self.as_ptr() as *const u8
    }
}

impl std::fmt::Debug for QTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "QTensor[{:?}; {:?}]", self.shape, self.dtype())
    }
}

fn check_shape(shape: &Shape, block_size: usize) -> Result<()> {
    let dims = shape.dims();
    if dims.is_empty() {
        crate::bail!("scalar tensor cannot be quantized {shape:?}")
    }
    if !dims[dims.len() - 1].is_multiple_of(block_size) {
        crate::bail!(
            "quantized tensor must have their last dim divisible by block size {shape:?} {}",
            block_size
        )
    }
    Ok(())
}

impl QTensor {
    pub fn new<S: Into<Shape>>(storage: QStorage, shape: S) -> Result<Self> {
        let shape = shape.into();
        check_shape(&shape, storage.block_size())?;
        Ok(Self {
            storage,
            shape,
            repacked_qs: OnceLock::new(),
        })
    }

    /// Concatenates 2D quantized weight tensors `(n_i, k)` along row dimension 0 into a single
    /// `(sum(n_i), k)` `QTensor` on the same device and `GgmlDType`.
    ///
    /// Used to fuse projections sharing an input (`q|k|v`, `gate|up`, GDN `qkv|z|b|a`) into one
    /// mat-vec kernel launch (`SPD-08` / `S5-SP03`). On CUDA this performs a direct
    /// device-to-device copy with zero host round-trip.
    pub fn cat_rows(tensors: &[&Self]) -> Result<Self> {
        let Some(first) = tensors.first() else {
            crate::bail!("QTensor::cat_rows: empty input")
        };
        let dtype = first.dtype();
        let dev = first.device();
        let bs = dtype.block_size();
        let (_, k) = first.shape().dims2()?;
        if !k.is_multiple_of(bs) {
            crate::bail!("QTensor::cat_rows: k={k} is not divisible by block size {bs}")
        }
        let mut total_rows = 0usize;
        for t in tensors {
            if t.dtype() != dtype {
                crate::bail!(
                    "QTensor::cat_rows: dtype mismatch ({:?} vs {:?})",
                    t.dtype(),
                    dtype
                )
            }
            if !t.device().same_device(&dev) {
                crate::bail!("QTensor::cat_rows: device mismatch")
            }
            let (n_i, k_i) = t.shape().dims2()?;
            if k_i != k {
                crate::bail!("QTensor::cat_rows: inner dim mismatch ({k_i} vs {k})")
            }
            total_rows += n_i;
        }
        #[cfg(feature = "cuda")]
        if matches!(&first.storage, QStorage::Cuda(_)) {
            let mut cuda_refs = Vec::with_capacity(tensors.len());
            for t in tensors {
                if let QStorage::Cuda(s) = &t.storage {
                    cuda_refs.push(s);
                } else {
                    crate::bail!("QTensor::cat_rows: device mismatch")
                }
            }
            let merged = cuda::QCudaStorage::cat_rows(&cuda_refs)?;
            return Self::new(QStorage::Cuda(merged), (total_rows, k));
        }
        let total_bytes: usize = tensors.iter().map(|t| t.storage_size_in_bytes()).sum();
        let mut buf = Vec::with_capacity(total_bytes);
        for t in tensors {
            let raw = t.storage.data()?;
            buf.extend_from_slice(&raw);
        }
        let storage = QStorage::from_data(Cow::Owned(buf), &dev, dtype)?;
        Self::new(storage, (total_rows, k))
    }

    pub fn quantize(src: &Tensor, dtype: GgmlDType) -> Result<Self> {
        let shape = src.shape();
        let block_size = dtype.block_size();
        check_shape(shape, block_size)?;
        let src = src.to_dtype(crate::DType::F32)?.flatten_all()?;
        let elem_count = shape.elem_count();
        if !elem_count.is_multiple_of(block_size) {
            crate::bail!(
                "tensor size ({shape:?}) is not divisible by block size {}",
                block_size
            )
        }
        let mut storage = src.device().qzeros(elem_count, dtype)?;
        storage.quantize(&src.storage())?;
        Ok(Self {
            storage,
            shape: shape.clone(),
            repacked_qs: OnceLock::new(),
        })
    }

    pub fn quantize_imatrix(
        src: &Tensor,
        imatrix_weights: &[f32],
        dtype: GgmlDType,
    ) -> Result<Self> {
        // (n_per_row/QK_K-1)*QK_K+(QK_K/32-1)*32+32=n_per_row
        // Size of imatrix == last dim of tensor
        let n_per_row = src.dim(D::Minus1)?;
        if imatrix_weights.len() != n_per_row {
            crate::bail!(
                "imatrix weights must have the same length {} as the last dim of src {}",
                imatrix_weights.len(),
                src.dim(D::Minus1)?
            );
        }

        let shape = src.shape();
        let block_size = dtype.block_size();
        check_shape(shape, block_size)?;
        let src = src.to_dtype(crate::DType::F32)?.flatten_all()?;
        let elem_count = shape.elem_count();
        if !elem_count.is_multiple_of(block_size) {
            crate::bail!(
                "tensor size ({shape:?}) is not divisible by block size {}",
                block_size
            );
        }
        let mut storage = src.device().qzeros(elem_count, dtype)?;
        storage.quantize_imatrix(&src.storage(), imatrix_weights, n_per_row)?;
        Ok(Self {
            storage,
            shape: shape.clone(),
            repacked_qs: OnceLock::new(),
        })
    }

    /// Quantize `src` (currently on the CPU) to a QTensor on `dev`
    pub fn quantize_imatrix_onto(
        src: &Tensor,
        imatrix_weights: &[f32],
        dtype: GgmlDType,
        dev: &Device,
    ) -> Result<Self> {
        if !src.device().is_cpu() {
            crate::bail!(
                "`quantize_onto` expects a `src` to be on the cpu, got {:?}.",
                src.device()
            )
        }
        // (n_per_row/QK_K-1)*QK_K+(QK_K/32-1)*32+32=n_per_row
        // Size of imatrix == last dim of tensor
        let n_per_row = src.dim(D::Minus1)?;
        if imatrix_weights.len() != n_per_row {
            crate::bail!(
                "imatrix weights must have the same length {} as the last dim of src {}",
                imatrix_weights.len(),
                src.dim(D::Minus1)?
            );
        }
        let shape = src.shape();
        let block_size = dtype.block_size();
        check_shape(shape, block_size)?;
        let src = src.to_dtype(crate::DType::F32)?.flatten_all()?;
        let elem_count = shape.elem_count();
        if !elem_count.is_multiple_of(block_size) {
            crate::bail!(
                "tensor size ({shape:?}) is not divisible by block size {}",
                block_size
            )
        }
        // storage is on the `dev`, src is on `cpu`
        let mut storage = dev.qzeros(elem_count, dtype)?;
        storage.quantize_imatrix_onto(&src.storage(), imatrix_weights, n_per_row)?;
        Ok(Self {
            storage,
            shape: shape.clone(),
            repacked_qs: OnceLock::new(),
        })
    }

    /// Quantize `src` (currently on the CPU) to a QTensor on `dev`
    pub fn quantize_onto(src: &Tensor, dtype: GgmlDType, dev: &Device) -> Result<Self> {
        if !src.device().is_cpu() {
            crate::bail!(
                "`quantize_onto` expects a `src` to be on the cpu, got {:?}.",
                src.device()
            )
        }
        let shape = src.shape();
        let block_size = dtype.block_size();
        check_shape(shape, block_size)?;
        let src = src.to_dtype(crate::DType::F32)?.flatten_all()?;
        let elem_count = shape.elem_count();
        if !elem_count.is_multiple_of(block_size) {
            crate::bail!(
                "tensor size ({shape:?}) is not divisible by block size {}",
                block_size
            )
        }
        // storage is on the `dev`, src is on `cpu`
        let mut storage = dev.qzeros(elem_count, dtype)?;
        storage.quantize_onto(&src.storage())?;
        Ok(Self {
            storage,
            shape: shape.clone(),
            repacked_qs: OnceLock::new(),
        })
    }

    pub fn dtype(&self) -> GgmlDType {
        self.storage.dtype()
    }

    pub fn device(&self) -> Device {
        self.storage.device()
    }

    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    #[cfg_attr(not(feature = "rocm"), allow(dead_code))]
    pub(crate) fn storage(&self) -> &QStorage {
        &self.storage
    }

    pub fn dequantize(&self, device: &Device) -> Result<Tensor> {
        let storage = self.storage.dequantize(self.shape.elem_count())?;
        let none = crate::op::BackpropOp::none();
        crate::tensor::from_storage(storage, self.shape.clone(), none, false).to_device(device)
    }

    pub fn dequantize_f16(&self, device: &Device) -> Result<Tensor> {
        // In the CUDA case, we have a specialized kernel as this can be useful for volta
        // architectures. https://github.com/huggingface/candle/issues/2136
        match &self.storage {
            QStorage::Cuda(s) => {
                let s = s.dequantize_f16(self.shape.elem_count())?;
                let none = crate::op::BackpropOp::none();
                crate::tensor::from_storage(Storage::Cuda(s), self.shape.clone(), none, false)
                    .to_device(device)
            }
            QStorage::Rocm(s) => {
                let s = s.dequantize_range_to(0, self.shape.elem_count(), DType::F16)?;
                let none = crate::op::BackpropOp::none();
                crate::tensor::from_storage(Storage::Rocm(s), self.shape.clone(), none, false)
                    .to_device(device)
            }
            QStorage::Vulkan(s) => {
                let s = s.dequantize_f16(self.shape.elem_count())?;
                let none = crate::op::BackpropOp::none();
                crate::tensor::from_storage(Storage::Vulkan(s), self.shape.clone(), none, false)
                    .to_device(device)
            }
            _ => {
                let s = self.dequantize(device)?.to_dtype(crate::DType::F16)?;
                Ok(s)
            }
        }
    }

    /// Dequantizes to a dense tensor of `dtype` (F32, F16 or BF16) placed on `device`.
    ///
    /// The conversion runs on the tensor's own device when it is a GPU. On CUDA, Q8_0 / Q4_0 /
    /// Q4K / Q5K / Q6K blocks and F32 / F16 / BF16 GGUF tensors are converted by one kernel
    /// straight to `dtype` (one rounding, no f32 intermediate and no host round trip, bit exact
    /// with `self.dequantize(&Device::Cpu)?.to_dtype(dtype)`); the other block types use the f32
    /// kernel and a device cast. ROCm / Vulkan use their f32 (or f16) dequantization kernels and
    /// a device cast; CPU / Metal dequantize to f32 and cast. The result is then moved to
    /// `device` (in `dtype`) if that is another device.
    pub fn dequantize_to(&self, dtype: DType, device: &Device) -> Result<Tensor> {
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            crate::bail!("dequantize_to: unsupported dtype {dtype:?}")
        }
        let elem_count = self.shape.elem_count();
        let none = crate::op::BackpropOp::none;
        let t = match &self.storage {
            QStorage::Cuda(s) => {
                let st = s.dequantize_to(elem_count, dtype)?;
                crate::tensor::from_storage(Storage::Cuda(st), self.shape.clone(), none(), false)
            }
            QStorage::Rocm(s) => {
                let st = s.dequantize_range_to(0, elem_count, dtype)?;
                crate::tensor::from_storage(Storage::Rocm(st), self.shape.clone(), none(), false)
            }
            QStorage::Vulkan(s) => {
                let st = if dtype == DType::F16 {
                    s.dequantize_f16(elem_count)?
                } else {
                    s.dequantize(elem_count)?
                };
                crate::tensor::from_storage(Storage::Vulkan(st), self.shape.clone(), none(), false)
                    .to_dtype(dtype)?
            }
            _ => self.dequantize(&self.device())?.to_dtype(dtype)?,
        };
        t.to_device(device)
    }

    /// Rows `row0..row0 + nrows` of a 2D quantized matrix, dequantized to `dtype` on `device`
    /// (see [`Self::dequantize_to`]). Only the selected rows are converted on CUDA, ROCm, and CPU.
    pub fn dequantize_rows_to(
        &self,
        row0: usize,
        nrows: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor> {
        let (n, k) = self.shape.dims2()?;
        if row0 + nrows > n {
            crate::bail!("dequantize_rows_to: rows {row0}..{} out of {n}", row0 + nrows)
        }
        if nrows == 0 {
            return Tensor::zeros((0, k), dtype, device);
        }
        match &self.storage {
            QStorage::Cuda(s) => {
                let st = s.dequantize_range_to(row0 * k, nrows * k, dtype)?;
                let none = crate::op::BackpropOp::none();
                crate::tensor::from_storage(Storage::Cuda(st), (nrows, k), none, false)
                    .to_device(device)
            }
            QStorage::Rocm(s) => {
                let st = s.dequantize_range_to(row0 * k, nrows * k, dtype)?;
                let none = crate::op::BackpropOp::none();
                crate::tensor::from_storage(Storage::Rocm(st), (nrows, k), none, false)
                    .to_device(device)
            }
            QStorage::Cpu(_) if k.is_multiple_of(self.dtype().block_size()) => {
                let raw = self.storage.data()?;
                let row_bytes = (k / self.dtype().block_size()) * self.dtype().type_size();
                let slice = &raw[row0 * row_bytes..(row0 + nrows) * row_bytes];
                let qsub = QStorage::from_data(
                    std::borrow::Cow::Borrowed(slice),
                    &Device::Cpu,
                    self.dtype(),
                )?;
                let st = qsub.dequantize(nrows * k)?;
                let none = crate::op::BackpropOp::none();
                crate::tensor::from_storage(st, (nrows, k), none, false)
                    .to_dtype(dtype)?
                    .to_device(device)
            }
            _ => self.dequantize_to(dtype, device)?.narrow(0, row0, nrows),
        }
    }

    /// Exact weight-only quantized matmul `xs * dequant(self)^T`: the activations are never
    /// quantized (unlike [`QMatMul::forward`], whose CUDA MMVQ / MMQ kernels round them to Q8_1
    /// and whose CPU kernels round them to Q8_0 / Q8K).
    ///
    /// `self` is an `(n, k)` weight and `xs` an F32 / F16 / BF16 tensor of shape `(.., k)` (any
    /// rank, any layout); the result has shape `(.., n)` and the dtype of `xs`.
    ///
    /// * CUDA, at most [`EXACT_MV_MAX_ROWS`] rows (`xs.elem_count() / k`, i.e. decode) and a
    ///   Q8_0 / Q4_0 / Q4K / Q5K / Q6K weight: one mat-vec kernel dequantizes the weights in f32
    ///   inside the kernel, reads `xs` in its own dtype, accumulates in f32 and rounds once to
    ///   the output dtype.
    /// * CUDA otherwise (prefill): the weight is dequantized on the device to the activation
    ///   dtype (exactly `self.dequantize_to(xs.dtype(), ..)`) in row tiles of at most
    ///   `CANDLE_W8A16_DEQUANT_TILE_MB` (default 32) MiB, a transient buffer, and multiplied by
    ///   cuBLAS with f32 accumulation and f32 split-k reductions
    ///   (`CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION`), every output rounded once to the
    ///   output dtype. That is the dense dequantize-to-bf16 layer (`Tensor::matmul`) without the
    ///   extra roundings of the split-k kernels cuBLAS picks for some bf16 shapes; set
    ///   `CANDLE_W8A16_PREFILL_GEMM=matmul` to issue the exact `Tensor::matmul` cuBLAS call
    ///   instead (bit identical to the dense layer for weights that fit one tile, e.g. every
    ///   Qwen3-0.6B projection). Weight types without a mat-vec kernel use f32 dequantization
    ///   and an f32 GEMM for at most `EXACT_MV_MAX_ROWS` rows.
    /// * ROCm: the backend's quantized matmul, which is already exact (f32 mat-vec `qmv_*` for
    ///   at most 8 rows, otherwise f32 dequantization tiles + an f32 rocBLAS GEMM).
    /// * CPU / Metal / Vulkan: dequantize + dense matmul, in f32 for at most
    ///   `EXACT_MV_MAX_ROWS` rows and in the activation dtype otherwise (the CUDA semantics;
    ///   bf16 on the CPU, which has no bf16 matmul, also uses f32).
    pub fn forward_exact(&self, xs: &Tensor) -> Result<Tensor> {
        let (_n, k) = self.shape.dims2()?;
        let dims = xs.dims();
        if dims.is_empty() || dims[dims.len() - 1] != k {
            crate::bail!(
                "forward_exact: input {:?} incompatible with weight {:?}",
                xs.shape(),
                self.shape
            )
        }
        let dtype = xs.dtype();
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            crate::bail!("forward_exact: unsupported input dtype {dtype:?}")
        }
        let rows = xs.elem_count() / k.max(1);
        match &self.storage {
            QStorage::Cuda(s) => {
                // The mat-vec kernel loads 16 byte vectors of `xs`: re-pack a misaligned view.
                let misaligned = rows <= EXACT_MV_MAX_ROWS
                    && !(xs.layout().start_offset() * dtype.size_in_bytes()).is_multiple_of(16);
                let xs = if misaligned {
                    xs.force_contiguous()?
                } else {
                    xs.contiguous()?
                };
                let (st, shape) = match &*xs.storage() {
                    Storage::Cuda(x) => s.fwd_exact(&self.shape, x, xs.layout())?,
                    _ => crate::bail!("forward_exact: the input is not on the weight's CUDA device"),
                };
                let none = crate::op::BackpropOp::none();
                Ok(crate::tensor::from_storage(Storage::Cuda(st), shape, none, false))
            }
            QStorage::Rocm(s) => {
                let xs = xs.contiguous()?;
                let (st, shape) = match &*xs.storage() {
                    Storage::Rocm(x) => s.fwd_exact(&self.shape, x, xs.layout())?,
                    _ => crate::bail!("forward_exact: the input is not on the weight's ROCm device"),
                };
                let none = crate::op::BackpropOp::none();
                Ok(crate::tensor::from_storage(Storage::Rocm(st), shape, none, false))
            }
            // VRAM-resident GpuQuant on Vulkan already performs exact weight-only F32 matmul
            // without activation quantization (avoids materializing a full dense weight matrix).
            #[cfg(feature = "vulkan")]
            QStorage::Vulkan(s) if s.is_on_gpu() => {
                let xs = xs.contiguous()?;
                let (st, shape) = match &*xs.storage() {
                    Storage::Vulkan(x) => s.fwd(&self.shape, x, xs.layout())?,
                    _ => crate::bail!("forward_exact: the input is not on the weight's Vulkan device"),
                };
                let none = crate::op::BackpropOp::none();
                Ok(crate::tensor::from_storage(Storage::Vulkan(st), shape, none, false))
            }
            // Metal's native quantized matmul/matvec accepts F32 activations directly without
            // activation quantization, avoiding materializing a full F32 weight buffer every call.
            QStorage::Metal(_) if dtype == DType::F32 && dims.len() == 1 => {
                xs.unsqueeze(0)?.apply_op1_no_bwd(self)?.squeeze(0)
            }
            QStorage::Metal(_) if dtype == DType::F32 => xs.apply_op1_no_bwd(self),
            _ => {
                // The CPU backend has no bf16 matmul: bf16 prefill runs in f32 there.
                let cpu_bf16 = dtype == DType::BF16 && xs.device().is_cpu();
                // f16 on the CPU (and on Vulkan, whose f16 matmul runs on the host gemm): the gemm
                // crate's f16 kernel accumulates in f16 on AArch64 with FEAT_FP16 (Apple Silicon:
                // max_rel 5.7e-3 vs 5.1e-4 on x86 in w8a16_generic_cpu / _cuda::vulkan). Keep the
                // CUDA semantics instead: weight rounded to f16, f32 accumulation.
                let host_gemm = xs.device().is_cpu() || xs.device().is_vulkan();
                let cpu_f16 = dtype == DType::F16 && host_gemm && rows > EXACT_MV_MAX_ROWS;
                if cpu_f16 {
                    let w = self.dequantize_to(DType::F16, xs.device())?.to_dtype(DType::F32)?;
                    return linear_forward(&xs.to_dtype(DType::F32)?, &w)?.to_dtype(dtype);
                }
                let compute = if rows <= EXACT_MV_MAX_ROWS || cpu_bf16 {
                    DType::F32
                } else {
                    dtype
                };
                let w = self.dequantize_to(compute, xs.device())?;
                linear_forward(&xs.to_dtype(compute)?, &w)?.to_dtype(dtype)
            }
        }
    }

    pub fn embedding(&self, ids: &Tensor) -> Result<Tensor> {
        let (rows, hidden) = self.shape.dims2()?;
        if !hidden.is_multiple_of(self.dtype().block_size()) {
            crate::bail!(
                "quantized embedding hidden size {hidden} is not divisible by block size {}",
                self.dtype().block_size()
            )
        }
        let mut out_shape = ids.dims().to_vec();
        out_shape.push(hidden);
        let device = self.device();
        let ids = ids
            .to_device(&device)?
            .to_dtype(DType::U32)?
            .flatten_all()?
            .contiguous()?;
        let storage = match &self.storage {
            QStorage::Cpu(storage) => {
                let ids = ids.to_vec1::<u32>()?;
                Storage::Cpu(storage.embedding(&ids, rows, hidden)?)
            }
            QStorage::Metal(storage) => match &*ids.storage() {
                Storage::Metal(ids_storage) => {
                    Storage::Metal(storage.embedding(rows, hidden, ids_storage, ids.layout())?)
                }
                _ => unreachable!("ids were moved to the QTensor device"),
            },
            QStorage::Cuda(storage) => match &*ids.storage() {
                Storage::Cuda(ids_storage) => {
                    Storage::Cuda(storage.embedding(rows, hidden, ids_storage, ids.layout())?)
                }
                _ => unreachable!("ids were moved to the QTensor device"),
            },
            QStorage::Rocm(storage) => match &*ids.storage() {
                Storage::Rocm(ids_storage) => {
                    Storage::Rocm(storage.embedding(rows, hidden, ids_storage, ids.layout())?)
                }
                _ => unreachable!("ids were moved to the QTensor device"),
            },
            QStorage::Vulkan(storage) => match &*ids.storage() {
                Storage::Vulkan(ids_storage) => {
                    Storage::Vulkan(storage.embedding(rows, hidden, ids_storage, ids.layout())?)
                }
                _ => unreachable!("ids were moved to the QTensor device"),
            },
            QStorage::OpenCl(_) => {
                crate::bail!("unreachable: opencl dense f32 uses the device-Tensor path")
            }
        };
        let none = crate::op::BackpropOp::none();
        Ok(crate::tensor::from_storage(storage, out_shape, none, false))
    }

    pub fn storage_size_in_bytes(&self) -> usize {
        self.storage.size_in_bytes()
    }

    pub fn data(&self) -> Result<Cow<'_, [u8]>> {
        self.storage.data()
    }

    pub fn indexed_moe_forward(&self, x: &Tensor, ids: &Tensor) -> Result<Tensor> {
        match &self.storage {
            QStorage::Cuda(s) => match (&*x.storage(), &*ids.storage()) {
                (Storage::Cuda(x_storage), Storage::Cuda(ids_storage)) => {
                    let (storage, out_shape) = s.indexed_moe_forward(
                        self.shape(),
                        x_storage,
                        x.layout(),
                        ids_storage,
                        ids.layout(),
                    )?;
                    Ok(crate::tensor::from_storage(
                        Storage::Cuda(storage),
                        out_shape,
                        crate::op::BackpropOp::none(),
                        false,
                    ))
                }
                _ => crate::bail!("indexed_moe_forward: inputs must be on the CUDA weight device"),
            },
            QStorage::Rocm(s) => match (&*x.storage(), &*ids.storage()) {
                (Storage::Rocm(x_storage), Storage::Rocm(ids_storage)) => {
                    let (storage, out_shape) = s.indexed_moe_forward(
                        self.shape(),
                        x_storage,
                        x.layout(),
                        ids_storage,
                        ids.layout(),
                    )?;
                    Ok(crate::tensor::from_storage(
                        Storage::Rocm(storage),
                        out_shape,
                        crate::op::BackpropOp::none(),
                        false,
                    ))
                }
                _ => crate::bail!("indexed_moe_forward: inputs must be on the ROCm weight device"),
            },
            QStorage::Vulkan(s) => match (&*x.storage(), &*ids.storage()) {
                (Storage::Vulkan(x_storage), Storage::Vulkan(ids_storage)) => {
                    let (_n_experts, _n, k) = self.shape().dims3()?;
                    let (batch, topk) = ids.dims2()?;
                    let x_dims = x.dims();
                    match x_dims {
                        [b, k_in] if *b == batch && *k_in == k => {}
                        [b, tk, k_in]
                            if *b == batch && (*tk == 1 || *tk == topk) && *k_in == k => {}
                        _ => crate::bail!("indexed_moe_forward: incompatible x shape {x_dims:?}"),
                    }
                    let (storage, out_shape) = s.indexed_moe_forward(
                        self.shape(),
                        x_storage,
                        x.layout(),
                        ids_storage,
                        ids.layout(),
                    )?;
                    Ok(crate::tensor::from_storage(
                        Storage::Vulkan(storage),
                        out_shape,
                        crate::op::BackpropOp::none(),
                        false,
                    ))
                }
                _ => crate::bail!("indexed_moe_forward: inputs must be on the Vulkan weight device"),
            },
            _ => {
                // Portable fallback (CPU / Metal / OpenCL): dequantize only the selected unique
                // experts rather than the entire `[E, n, k]` tensor (P5-F22 / P5-O17).
                let (n_experts, n, k) = self.shape().dims3()?;
                let (batch, topk) = ids.dims2()?;
                let x_dims = x.dims();
                let x_has_topk = match x_dims {
                    [b, k_in] if *b == batch && *k_in == k => false,
                    [b, tk, k_in] if *b == batch && (*tk == 1 || *tk == topk) && *k_in == k => {
                        *tk == topk
                    }
                    _ => crate::bail!("indexed_moe_forward: incompatible x shape {x_dims:?}"),
                };
                let in_dtype = x.dtype();
                if batch == 0 || topk == 0 || n == 0 {
                    return Tensor::zeros((batch, topk, n), in_dtype, x.device());
                }
                let ids_vec = ids
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::U32)?
                    .flatten_all()?
                    .to_vec1::<u32>()?;
                let x_f32 = x.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
                let x_flat = x_f32.reshape((if x_has_topk { batch * topk } else { batch }, k))?;

                let mut expert_weights: std::collections::HashMap<usize, Tensor> =
                    std::collections::HashMap::new();
                let bs = self.dtype().block_size();
                if k.is_multiple_of(bs) {
                    let raw = self.storage.data()?;
                    let exp_bytes = (n * (k / bs)) * self.dtype().type_size();
                    let none = crate::op::BackpropOp::none;
                    for &eid in &ids_vec {
                        let e = eid as usize;
                        if e >= n_experts {
                            crate::bail!(
                                "indexed_moe_forward: expert id {e} out of bounds for {n_experts}"
                            );
                        }
                        if let std::collections::hash_map::Entry::Vacant(ent) =
                            expert_weights.entry(e)
                        {
                            let slice = &raw[e * exp_bytes..(e + 1) * exp_bytes];
                            let qsub = QStorage::from_data(
                    std::borrow::Cow::Borrowed(slice),
                    &Device::Cpu,
                    self.dtype(),
                )?;
                            let st = qsub.dequantize(n * k)?;
                            let w_e = crate::tensor::from_storage(st, (n, k), none(), false);
                            ent.insert(w_e.t()?);
                        }
                    }
                } else {
                    let w_f32 = self.dequantize(&Device::Cpu)?;
                    for &eid in &ids_vec {
                        let e = eid as usize;
                        if e >= n_experts {
                            crate::bail!(
                                "indexed_moe_forward: expert id {e} out of bounds for {n_experts}"
                            );
                        }
                        if let std::collections::hash_map::Entry::Vacant(ent) =
                            expert_weights.entry(e)
                        {
                            ent.insert(w_f32.narrow(0, e, 1)?.squeeze(0)?.t()?);
                        }
                    }
                }

                let mut rows_out = Vec::with_capacity(batch * topk);
                for slot in 0..batch * topk {
                    let e = ids_vec[slot] as usize;
                    let xr = if x_has_topk { slot } else { slot / topk };
                    let w_et = &expert_weights[&e]; // [k, n]
                    let x_r = x_flat.narrow(0, xr, 1)?; // [1, k]
                    rows_out.push(x_r.matmul(w_et)?); // [1, n]
                }
                let out = Tensor::cat(&rows_out, 0)?.reshape((batch, topk, n))?;
                out.to_device(x.device())?.to_dtype(in_dtype)
            }
        }
    }

    pub fn device_ptr(&self) -> Result<*const u8> {
        match &self.storage {
            QStorage::Cuda(storage) => storage.device_ptr(),
            QStorage::Rocm(storage) => storage.device_ptr(),
            QStorage::OpenCl(_) | QStorage::Metal(_) | QStorage::Cpu(_) | QStorage::Vulkan(_) => {
                crate::bail!("not implemented");
            }
        }
    }

    #[cfg(feature = "cuda")]
    pub fn device_ptr_with_guard<'a>(
        &'a self,
        stream: &'a crate::cuda_backend::cudarc::driver::CudaStream,
    ) -> Result<(
        *const u8,
        crate::cuda_backend::cudarc::driver::SyncOnDrop<'a>,
    )> {
        self.storage.device_ptr_with_guard(stream)
    }

    /// Single-rounding fused dual-projection SwiGLU:
    /// `silu(x @ self^T) * (x @ up^T)`.
    ///
    /// On CUDA and ROCm for decode / speculative batches (`rows <= 8`), runs the fused
    /// `w8a16_gate_up_silu_mv` kernel (single `x` read, F32 gate+up accumulation and SiLU,
    /// single rounding on store, zero intermediate HBM buffer). Falls back to exact
    /// `self.forward_exact(x)?.silu()? * up.forward_exact(x)?` otherwise.
    pub fn fused_gate_up_silu(&self, up: &Self, x: &Tensor) -> Result<Tensor> {
        let x_c = x.contiguous()?;
        match (&self.storage, &up.storage, &*x_c.storage()) {
            #[cfg(feature = "cuda")]
            (QStorage::Cuda(wg), QStorage::Cuda(wu), Storage::Cuda(xs)) => {
                if let Some((storage, out_shape)) =
                    wg.fwd_gate_up_silu(self.shape(), wu, up.shape(), xs, x_c.layout())?
                {
                    return Ok(crate::tensor::from_storage(
                        Storage::Cuda(storage),
                        out_shape,
                        crate::op::BackpropOp::none(),
                        false,
                    ));
                }
            }
            #[cfg(feature = "rocm")]
            (QStorage::Rocm(wg), QStorage::Rocm(wu), Storage::Rocm(xs)) => {
                if let Some((storage, out_shape)) =
                    wg.fwd_gate_up_silu(self.shape(), wu, up.shape(), xs, x_c.layout())?
                {
                    return Ok(crate::tensor::from_storage(
                        Storage::Rocm(storage),
                        out_shape,
                        crate::op::BackpropOp::none(),
                        false,
                    ));
                }
            }
            _ => {}
        }
        let g = self.forward_exact(&x_c)?;
        let u = up.forward_exact(&x_c)?;
        g.silu()? * u
    }
}

/// Input rows up to which [`QTensor::forward_exact`] uses the exact mat-vec path.
pub const EXACT_MV_MAX_ROWS: usize = 8;

/// `x * w^T` for a dense `(n, k)` weight, the same computation as `candle_nn::Linear::forward`
/// (contiguous inputs are flattened to one 2D matmul, others use a broadcast matmul).
fn linear_forward(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    let dims = x.dims();
    match *dims {
        [k] => x.reshape((1, k))?.matmul(&w.t()?)?.squeeze(0),
        [_, _] => x.matmul(&w.t()?),
        [b1, b2, _, _] if !x.is_contiguous() => x.matmul(&w.broadcast_left((b1, b2))?.t()?),
        [bsize, _, _] if !x.is_contiguous() => x.matmul(&w.broadcast_left(bsize)?.t()?),
        _ => {
            let k = dims[dims.len() - 1];
            let rows = x.elem_count() / k.max(1);
            let mut out_dims = dims[..dims.len() - 1].to_vec();
            out_dims.push(w.dim(0)?);
            x.contiguous()?
                .reshape((rows, k))?
                .matmul(&w.t()?)?
                .reshape(out_dims)
        }
    }
}

#[derive(Clone, Debug)]
pub enum QMatMul {
    QTensor(std::sync::Arc<QTensor>),
    Tensor(Tensor),
    TensorF16(Tensor),
}

thread_local! {
    static DEQUANTIZE_ALL: bool = {
        match std::env::var("CANDLE_DEQUANTIZE_ALL") {
            Ok(s) => {
                !s.is_empty() && s != "0"
            },
            Err(_) => false,
        }
    }
}

thread_local! {
    static DEQUANTIZE_ALL_F16: bool = {
        match std::env::var("CANDLE_DEQUANTIZE_ALL_F16") {
            Ok(s) => {
                !s.is_empty() && s != "0"
            },
            Err(_) => false,
        }
    }
}

impl QMatMul {
    pub fn from_arc(qtensor: std::sync::Arc<QTensor>) -> Result<Self> {
        let dequantize = match qtensor.dtype() {
            GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16 => true,
            _ => DEQUANTIZE_ALL.with(|b| *b),
        };
        let t = if dequantize {
            let tensor = qtensor.dequantize(&qtensor.device())?;
            Self::Tensor(tensor)
        } else if DEQUANTIZE_ALL_F16.with(|b| *b) {
            let tensor = qtensor.dequantize_f16(&qtensor.device())?;
            Self::TensorF16(tensor)
        } else {
            Self::QTensor(qtensor)
        };
        Ok(t)
    }

    pub fn from_qtensor(qtensor: QTensor) -> Result<Self> {
        Self::from_arc(std::sync::Arc::new(qtensor))
    }

    pub fn dequantize_f16(&self) -> Result<Tensor> {
        match self {
            Self::QTensor(t) => t.dequantize_f16(&t.device()),
            Self::Tensor(t) => t.to_dtype(DType::F16),
            Self::TensorF16(t) => Ok(t.clone()),
        }
    }

    pub fn forward_via_f16(&self, xs: &Tensor) -> Result<Tensor> {
        if let Self::QTensor(t) = self {
            if t.device().is_vulkan() {
                return crate::Module::forward(self, xs);
            }
        }
        let w = self.dequantize_f16()?;
        let in_dtype = xs.dtype();
        let w = match *xs.dims() {
            [b1, b2, _, _] => w.broadcast_left((b1, b2))?.t()?,
            [bsize, _, _] => w.broadcast_left(bsize)?.t()?,
            _ => w.t()?,
        };
        xs.to_dtype(DType::F16)?.matmul(&w)?.to_dtype(in_dtype)
    }

    /// Exact weight-only matmul (no activation quantization), see [`QTensor::forward_exact`].
    /// The output has the dtype of `xs`.
    ///
    /// Dense variants: `Tensor` (F32 weights) runs the matmul in f32 when `xs` has another dtype;
    /// `TensorF16` (opt-in via `CANDLE_DEQUANTIZE_ALL_F16`) behaves like `forward`.
    pub fn forward_exact(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::QTensor(t) => t.forward_exact(xs),
            Self::Tensor(w) => {
                if xs.dtype() == w.dtype() {
                    crate::Module::forward(self, xs)
                } else {
                    crate::Module::forward(self, &xs.to_dtype(w.dtype())?)?.to_dtype(xs.dtype())
                }
            }
            Self::TensorF16(_) => crate::Module::forward(self, xs),
        }
    }

    pub fn indexed_moe_forward(&self, x: &Tensor, ids: &Tensor) -> Result<Tensor> {
        match self {
            Self::QTensor(t) => t.indexed_moe_forward(x, ids),
            _ => {
                panic!("Not implemented!")
            }
        }
    }

    pub fn embedding(&self, ids: &Tensor) -> Result<Tensor> {
        match self {
            Self::QTensor(t) => t.embedding(ids),
            Self::Tensor(w) | Self::TensorF16(w) => {
                let mut final_dims = ids.dims().to_vec();
                final_dims.push(w.dim(D::Minus1)?);
                let ids = ids.to_device(w.device())?.flatten_all()?;
                w.index_select(&ids, 0)?.reshape(final_dims)
            }
        }
    }
}

impl crate::CustomOp1 for QTensor {
    fn name(&self) -> &'static str {
        "qmatmul"
    }

    fn cpu_fwd(
        &self,
        storage: &crate::CpuStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::CpuStorage, Shape)> {
        if !layout.is_contiguous() {
            crate::bail!("input tensor is not contiguous {layout:?}")
        }
        let src_shape = layout.shape();
        // self is transposed so n is first then k.
        let (n, k) = self.shape.dims2()?;
        if src_shape.rank() < 2 {
            crate::bail!("input tensor has only one dimension {layout:?}")
        }
        let mut dst_shape = src_shape.dims().to_vec();
        let last_k = dst_shape.pop().unwrap();
        if last_k != k {
            crate::bail!("input tensor {layout:?} incompatible with {:?}", self.shape)
        }
        dst_shape.push(n);
        let dst_shape = Shape::from(dst_shape);
        #[allow(clippy::infallible_destructuring_match)]
        let self_storage = match &self.storage {
            QStorage::Cpu(storage) => storage,
            QStorage::OpenCl(_)
            | QStorage::Metal(_)
            | QStorage::Cuda(_)
            | QStorage::Rocm(_)
            | QStorage::Vulkan(_) => {
                crate::bail!("Invalid storage")
            }
        };
        match storage.dtype() {
            DType::F32 => {
                let slice = storage.as_slice::<f32>()?;
                let slice =
                    &slice[layout.start_offset()..layout.start_offset() + src_shape.elem_count()];
                let mut dst_storage = vec![0f32; dst_shape.elem_count()];

                // Try the 8-column BlockQ4Kx8 repacked path.
                #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
                if self_storage.dtype() == GgmlDType::Q4K && n.is_multiple_of(8) {
                    use zerocopy::{FromBytes, IntoBytes};

                    let total_blocks =
                        self_storage.storage_size_in_bytes() / std::mem::size_of::<BlockQ4K>();
                    let repacked = self.repacked_qs.get_or_init(|| {
                        let blocks = unsafe {
                            std::slice::from_raw_parts(
                                self_storage.as_ptr() as *const BlockQ4K,
                                total_blocks,
                            )
                        };
                        let packed = k_quants::pack_to_q4kx8(blocks, n);
                        Some(packed.as_bytes().to_vec())
                    });
                    if let Some(repacked_bytes) = repacked {
                        let block_x8: &[BlockQ4Kx8] =
                            <[BlockQ4Kx8]>::ref_from_bytes(repacked_bytes).map_err(|_| {
                                crate::Error::Msg(
                                    "repacked_qs alignment invariant violated".to_string(),
                                )
                            })?;

                        k_quants::matmul_q4k_x8(
                            (dst_shape.elem_count() / n, k, n),
                            slice,
                            block_x8,
                            &mut dst_storage,
                        )?;
                        return Ok((crate::CpuStorage::F32(dst_storage), dst_shape));
                    }
                }

                self_storage.matmul_t(
                    (dst_shape.elem_count() / n, k, n),
                    slice,
                    &mut dst_storage,
                )?;
                Ok((crate::CpuStorage::F32(dst_storage), dst_shape))
            }
            DType::F16 => {
                let slice = storage.as_slice::<f16>()?;
                let slice =
                    &slice[layout.start_offset()..layout.start_offset() + src_shape.elem_count()];
                let mut dst_storage = vec![f16::ZERO; dst_shape.elem_count()];
                self_storage.matmul_t_f16(
                    (dst_shape.elem_count() / n, k, n),
                    slice,
                    &mut dst_storage,
                )?;
                Ok((crate::CpuStorage::F16(dst_storage), dst_shape))
            }
            _ => crate::bail!("Expected f32/f16"),
        }
    }

    fn metal_fwd(
        &self,
        storage: &crate::MetalStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::MetalStorage, Shape)> {
        let self_storage = match &self.storage {
            QStorage::Metal(metal) => metal,
            _ => unreachable!("Cannot call metal matmul on non metal QTensor"),
        };
        self_storage.fwd(&self.shape, storage, layout)
    }

    fn cuda_fwd(
        &self,
        storage: &crate::CudaStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::CudaStorage, Shape)> {
        let self_storage = match &self.storage {
            QStorage::Cuda(cuda) => cuda,
            _ => unreachable!("Cannot call cuda matmul on non cuda QTensor"),
        };
        self_storage.fwd(&self.shape, storage, layout)
    }

    fn rocm_fwd(
        &self,
        storage: &crate::RocmStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::RocmStorage, Shape)> {
        match &self.storage {
            QStorage::Rocm(rocm) => rocm.fwd(&self.shape, storage, layout),
            _ => crate::bail!("Cannot call rocm matmul on a non rocm QTensor"),
        }
    }

    fn vulkan_fwd(
        &self,
        storage: &crate::VulkanStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::VulkanStorage, Shape)> {
        match &self.storage {
            QStorage::Vulkan(vulkan) => vulkan.fwd(&self.shape, storage, layout),
            QStorage::Cpu(weights) => {
                vulkan::fwd_cpu_weights(weights.as_ref(), &self.shape, storage, layout)
            }
            _ => crate::bail!("Cannot call vulkan matmul on a {:?} QTensor", self.device()),
        }
    }
}

impl crate::Module for QMatMul {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::QTensor(t) => xs.apply_op1_no_bwd(t.as_ref()),
            Self::Tensor(w) => {
                let w = match *xs.dims() {
                    [b1, b2, _, _] => w.broadcast_left((b1, b2))?.t()?,
                    [bsize, _, _] => w.broadcast_left(bsize)?.t()?,
                    _ => w.t()?,
                };
                xs.matmul(&w)
            }
            Self::TensorF16(w) => {
                let in_dtype = xs.dtype();
                let w = match *xs.dims() {
                    [b1, b2, _, _] => w.broadcast_left((b1, b2))?.t()?,
                    [bsize, _, _] => w.broadcast_left(bsize)?.t()?,
                    _ => w.t()?,
                };
                xs.to_dtype(DType::F16)?.matmul(&w)?.to_dtype(in_dtype)
            }
        }
    }
}

impl QMatMul {
    /// Single-rounding fused dual-projection SwiGLU: `silu(x @ self^T) * (x @ up^T)`.
    pub fn fused_gate_up_silu(&self, up: &Self, x: &Tensor) -> Result<Tensor> {
        match (self, up) {
            (Self::QTensor(g), Self::QTensor(u)) => g.fused_gate_up_silu(u, x),
            _ => {
                let g = self.forward_exact(x)?;
                let u = up.forward_exact(x)?;
                g.silu()? * u
            }
        }
    }
}
