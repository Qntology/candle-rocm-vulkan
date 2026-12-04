use crate::backend::BackendDevice;
use crate::cpu_backend::CpuDevice;
use crate::{CpuStorage, DType, Result, Shape, Storage, WithDType};

/// A `DeviceLocation` represents a physical device whereas multiple `Device`
/// can live on the same location (typically for cuda devices).
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum DeviceLocation {
    Cpu,
    Cuda { gpu_id: usize },
    Metal { gpu_id: usize },
    Rocm { gpu_id: usize },
    OpenCl { gpu_id: usize },
    Vulkan { gpu_id: usize },
}

/// Cpu, Cuda, Metal, Rocm, OpenCL, or Vulkan
#[derive(Debug, Clone)]
pub enum Device {
    Cpu,
    Cuda(crate::CudaDevice),
    Metal(crate::MetalDevice),
    Rocm(crate::RocmDevice),
    OpenCl(crate::OpenClDevice),
    Vulkan(crate::VulkanDevice),
}

pub trait NdArray {
    fn shape(&self) -> Result<Shape>;

    fn to_cpu_storage(&self) -> CpuStorage;
}

impl<S: WithDType> NdArray for S {
    fn shape(&self) -> Result<Shape> {
        Ok(Shape::from(()))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        S::to_cpu_storage(&[*self])
    }
}

impl<S: WithDType, const N: usize> NdArray for &[S; N] {
    fn shape(&self) -> Result<Shape> {
        Ok(Shape::from(self.len()))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        S::to_cpu_storage(self.as_slice())
    }
}

impl<S: WithDType> NdArray for &[S] {
    fn shape(&self) -> Result<Shape> {
        Ok(Shape::from(self.len()))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        S::to_cpu_storage(self)
    }
}

impl<S: WithDType, const N: usize, const M: usize> NdArray for &[[S; N]; M] {
    fn shape(&self) -> Result<Shape> {
        Ok(Shape::from((M, N)))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        S::to_cpu_storage_owned(self.concat())
    }
}

impl<S: WithDType, const N1: usize, const N2: usize, const N3: usize> NdArray
    for &[[[S; N3]; N2]; N1]
{
    fn shape(&self) -> Result<Shape> {
        Ok(Shape::from((N1, N2, N3)))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        let mut vec = Vec::with_capacity(N1 * N2 * N3);
        for i1 in 0..N1 {
            for i2 in 0..N2 {
                vec.extend(self[i1][i2])
            }
        }
        S::to_cpu_storage_owned(vec)
    }
}

impl<S: WithDType, const N1: usize, const N2: usize, const N3: usize, const N4: usize> NdArray
    for &[[[[S; N4]; N3]; N2]; N1]
{
    fn shape(&self) -> Result<Shape> {
        Ok(Shape::from((N1, N2, N3, N4)))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        let mut vec = Vec::with_capacity(N1 * N2 * N3 * N4);
        for i1 in 0..N1 {
            for i2 in 0..N2 {
                for i3 in 0..N3 {
                    vec.extend(self[i1][i2][i3])
                }
            }
        }
        S::to_cpu_storage_owned(vec)
    }
}

impl<S: WithDType> NdArray for Vec<S> {
    fn shape(&self) -> Result<Shape> {
        Ok(Shape::from(self.len()))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        S::to_cpu_storage(self.as_slice())
    }
}

impl<S: WithDType> NdArray for Vec<&[S]> {
    fn shape(&self) -> Result<Shape> {
        if self.is_empty() {
            crate::bail!("empty array")
        }
        let n = self.len();
        let m = self[0].len();
        for v in self.iter() {
            if v.len() != m {
                crate::bail!("two elements have different len {m} {}", v.len())
            }
        }
        Ok(Shape::from((n, m)))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        let data = self.iter().copied().flatten().copied().collect::<Vec<_>>();
        S::to_cpu_storage_owned(data)
    }
}

impl<S: WithDType> NdArray for Vec<Vec<S>> {
    fn shape(&self) -> Result<Shape> {
        if self.is_empty() {
            crate::bail!("empty array")
        }
        let n = self.len();
        let m = self[0].len();
        for v in self.iter() {
            if v.len() != m {
                crate::bail!("two elements have different len {m} {}", v.len())
            }
        }
        Ok(Shape::from((n, m)))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        let len: usize = self.iter().map(|v| v.len()).sum();
        let mut dst = Vec::with_capacity(len);
        for v in self.iter() {
            dst.extend(v.iter().copied());
        }
        S::to_cpu_storage_owned(dst)
    }
}

impl<S: WithDType> NdArray for Vec<Vec<Vec<S>>> {
    fn shape(&self) -> Result<Shape> {
        if self.is_empty() {
            crate::bail!("empty array")
        }
        let shape0 = self[0].shape()?;
        let n = self.len();
        for v in self.iter() {
            let shape = v.shape()?;
            if shape != shape0 {
                crate::bail!("two elements have different shapes {shape:?} {shape0:?}")
            }
        }
        Ok(Shape::from([[n].as_slice(), shape0.dims()].concat()))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        if self.is_empty() {
            return S::to_cpu_storage_owned(vec![]);
        }
        let len: usize = self
            .iter()
            .map(|v| v.iter().map(|v| v.len()).sum::<usize>())
            .sum();
        let mut dst = Vec::with_capacity(len);
        for v1 in self.iter() {
            for v2 in v1.iter() {
                dst.extend(v2.iter().copied());
            }
        }
        S::to_cpu_storage_owned(dst)
    }
}

impl<S: WithDType> NdArray for Vec<Vec<Vec<Vec<S>>>> {
    fn shape(&self) -> Result<Shape> {
        if self.is_empty() {
            crate::bail!("empty array")
        }
        let shape0 = self[0].shape()?;
        let n = self.len();
        for v in self.iter() {
            let shape = v.shape()?;
            if shape != shape0 {
                crate::bail!("two elements have different shapes {shape:?} {shape0:?}")
            }
        }
        Ok(Shape::from([[n].as_slice(), shape0.dims()].concat()))
    }

    fn to_cpu_storage(&self) -> CpuStorage {
        let len: usize = self
            .iter()
            .map(|v| {
                v.iter()
                    .map(|v| v.iter().map(|v| v.len()).sum::<usize>())
                    .sum::<usize>()
            })
            .sum();
        let mut dst = Vec::with_capacity(len);
        for v1 in self.iter() {
            for v2 in v1.iter() {
                for v3 in v2.iter() {
                    dst.extend(v3.iter().copied());
                }
            }
        }
        S::to_cpu_storage_owned(dst)
    }
}

impl Device {
    /// The CUDA device of `ordinal`. Every call returns a handle to the same process-wide device
    /// (one context, stream, set of loaded kernels and scratch buffers per GPU), so tensors of
    /// two handles never need a copy; use [`Self::new_cuda_with_stream`] for an independent one.
    pub fn new_cuda(ordinal: usize) -> Result<Self> {
        Ok(Self::Cuda(crate::CudaDevice::new(ordinal)?))
    }

    pub fn new_opencl(ordinal: usize) -> Result<Self> {
        Ok(Self::OpenCl(crate::OpenClDevice::new(ordinal)?))
    }

    pub fn new_vulkan(ordinal: usize) -> Result<Self> {
        Ok(Self::Vulkan(crate::VulkanDevice::new(ordinal)?))
    }

    pub fn as_cuda_device(&self) -> Result<&crate::CudaDevice> {
        match self {
            Self::Cuda(d) => Ok(d),
            Self::Cpu => crate::bail!("expected a cuda device, got cpu"),
            Self::Metal(_) => crate::bail!("expected a cuda device, got Metal"),
            Self::Rocm(_) => crate::bail!("expected a cuda device, got rocm"),
            Self::OpenCl(_) => crate::bail!("expected a cuda device, got OpenCl"),
            Self::Vulkan(_) => crate::bail!("expected a cuda device, got Vulkan"),
        }
    }

    pub fn as_opencl_device(&self) -> Result<&crate::OpenClDevice> {
        match self {
            Self::OpenCl(d) => Ok(d),
            Self::Cpu => crate::bail!("expected an opencl device, got cpu"),
            Self::Cuda(_) => crate::bail!("expected an opencl device, got cuda"),
            Self::Metal(_) => crate::bail!("expected an opencl device, got Metal"),
            Self::Rocm(_) => crate::bail!("expected an opencl device, got rocm"),
            Self::Vulkan(_) => crate::bail!("expected an opencl device, got Vulkan"),
        }
    }

    pub fn as_vulkan_device(&self) -> Result<&crate::VulkanDevice> {
        match self {
            Self::Vulkan(d) => Ok(d),
            Self::Cpu => crate::bail!("expected a vulkan device, got cpu"),
            Self::Cuda(_) => crate::bail!("expected a vulkan device, got cuda"),
            Self::Metal(_) => crate::bail!("expected a vulkan device, got Metal"),
            Self::Rocm(_) => crate::bail!("expected a vulkan device, got rocm"),
            Self::OpenCl(_) => crate::bail!("expected a vulkan device, got OpenCl"),
        }
    }

    pub fn as_metal_device(&self) -> Result<&crate::MetalDevice> {
        match self {
            Self::Cuda(_) => crate::bail!("expected a metal device, got cuda"),
            Self::Cpu => crate::bail!("expected a metal device, got cpu"),
            Self::Metal(d) => Ok(d),
            Self::Rocm(_) => crate::bail!("expected a metal device, got rocm"),
            Self::OpenCl(_) => crate::bail!("expected a metal device, got OpenCl"),
            Self::Vulkan(_) => crate::bail!("expected a metal device, got Vulkan"),
        }
    }

    pub fn new_rocm(ordinal: usize) -> Result<Self> {
        Ok(Self::Rocm(crate::RocmDevice::new(ordinal)?))
    }

    pub fn as_rocm_device(&self) -> Result<&crate::RocmDevice> {
        match self {
            Self::Rocm(d) => Ok(d),
            Self::Cpu => crate::bail!("expected a rocm device, got cpu"),
            Self::Cuda(_) => crate::bail!("expected a rocm device, got cuda"),
            Self::Metal(_) => crate::bail!("expected a rocm device, got metal"),
            Self::OpenCl(_) => crate::bail!("expected a rocm device, got opencl"),
            Self::Vulkan(_) => crate::bail!("expected a rocm device, got vulkan"),
        }
    }

    pub fn rocm_if_available(ordinal: usize) -> Result<Self> {
        if crate::utils::rocm_is_available() && crate::rocm::device_count() > ordinal {
            Self::new_rocm(ordinal)
        } else {
            Ok(Self::Cpu)
        }
    }

    pub fn new_cuda_with_stream(ordinal: usize) -> Result<Self> {
        Ok(Self::Cuda(crate::CudaDevice::new_with_stream(ordinal)?))
    }

    pub fn new_metal(ordinal: usize) -> Result<Self> {
        Ok(Self::Metal(crate::MetalDevice::new(ordinal)?))
    }

    /// Run `f` with device specific context.
    ///
    /// On CPU this installs candle's private rayon thread pool for the
    /// duration of `f`, keeping worker threads warm across the many short
    /// parallel sections in a model forward pass. Currently noop for other backends.
    pub fn with_context<F, R>(&self, f: F) -> R
    where
        F: FnOnce() -> R + Send,
        R: Send,
    {
        match self {
            Self::Cpu => crate::utils::with_threadpool(f),
            _ => f(),
        }
    }

    pub fn set_seed(&self, seed: u64) -> Result<()> {
        match self {
            Self::Cpu => CpuDevice.set_seed(seed),
            Self::Cuda(c) => c.set_seed(seed),
            Self::Metal(m) => m.set_seed(seed),
            Self::Rocm(r) => r.set_seed(seed),
            Self::OpenCl(o) => o.set_seed(seed),
            Self::Vulkan(v) => v.set_seed(seed),
        }
    }

    pub fn get_current_seed(&self) -> Result<u64> {
        match self {
            Self::Cpu => CpuDevice.get_current_seed(),
            Self::Cuda(c) => c.get_current_seed(),
            Self::Metal(m) => m.get_current_seed(),
            Self::Rocm(r) => r.get_current_seed(),
            Self::OpenCl(o) => o.get_current_seed(),
            Self::Vulkan(v) => v.get_current_seed(),
        }
    }

    pub fn same_device(&self, rhs: &Self) -> bool {
        match (self, rhs) {
            (Self::Cpu, Self::Cpu) => true,
            (Self::Cuda(lhs), Self::Cuda(rhs)) => lhs.same_device(rhs),
            (Self::Metal(lhs), Self::Metal(rhs)) => lhs.same_device(rhs),
            (Self::Rocm(lhs), Self::Rocm(rhs)) => lhs.same_device(rhs),
            (Self::OpenCl(lhs), Self::OpenCl(rhs)) => lhs.same_device(rhs),
            (Self::Vulkan(lhs), Self::Vulkan(rhs)) => lhs.same_device(rhs),
            _ => false,
        }
    }

    pub fn location(&self) -> DeviceLocation {
        match self {
            Self::Cpu => DeviceLocation::Cpu,
            Self::Cuda(device) => device.location(),
            Device::Metal(device) => device.location(),
            Device::Rocm(device) => device.location(),
            Device::OpenCl(device) => device.location(),
            Device::Vulkan(device) => device.location(),
        }
    }

    pub fn is_cpu(&self) -> bool {
        matches!(self, Self::Cpu)
    }

    pub fn is_cuda(&self) -> bool {
        matches!(self, Self::Cuda(_))
    }

    /// `(major, minor)` CUDA compute capability if this is a CUDA device, otherwise `None`.
    pub fn cuda_compute_capability(&self) -> Option<(i32, i32)> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(d) => Some(d.compute_capability()),
            _ => None,
        }
    }

    /// NVIDIA GPU architecture generation if this is a CUDA device, otherwise `None`.
    pub fn nvidia_gen(&self) -> Option<crate::accel::NvidiaGen> {
        self.cuda_compute_capability()
            .map(|(maj, min)| crate::accel::NvidiaGen::from_cc(maj as u32, min as u32))
    }

    pub fn is_metal(&self) -> bool {
        matches!(self, Self::Metal(_))
    }

    pub fn is_rocm(&self) -> bool {
        matches!(self, Self::Rocm(_))
    }

    pub fn is_opencl(&self) -> bool {
        matches!(self, Self::OpenCl(_))
    }

    pub fn is_vulkan(&self) -> bool {
        matches!(self, Self::Vulkan(_))
    }

    pub fn supports_bf16(&self) -> bool {
        match self {
            Self::Cuda(_) | Self::Metal(_) | Self::Rocm(_) => true,
            Self::Cpu => false,
            Self::OpenCl(_) => false,
            Self::Vulkan(_) => false,
        }
    }

    /// Return `BF16` for devices that support it, otherwise default to `F32`.
    pub fn bf16_default_to_f32(&self) -> DType {
        if self.supports_bf16() {
            DType::BF16
        } else {
            DType::F32
        }
    }

    pub fn cuda_if_available(ordinal: usize) -> Result<Self> {
        if crate::utils::cuda_is_available() {
            Self::new_cuda(ordinal)
        } else {
            Ok(Self::Cpu)
        }
    }

    pub fn metal_if_available(ordinal: usize) -> Result<Self> {
        if crate::utils::metal_is_available() {
            Self::new_metal(ordinal)
        } else {
            Ok(Self::Cpu)
        }
    }

    pub fn opencl_if_available(ordinal: usize) -> Result<Self> {
        if crate::utils::opencl_is_available() {
            Self::new_opencl(ordinal)
        } else {
            Ok(Self::Cpu)
        }
    }

    pub fn vulkan_if_available(ordinal: usize) -> Result<Self> {
        if crate::utils::vulkan_is_available() {
            match Self::new_vulkan(ordinal) {
                Ok(d) => Ok(d),
                Err(_) => {
                    // No usable Vulkan loader/ICD/hardware at runtime: fall back
                    // to CPU rather than failing the caller.
                    Ok(Self::Cpu)
                }
            }
        } else {
            Ok(Self::Cpu)
        }
    }

    pub(crate) fn rand_uniform_f64(
        &self,
        lo: f64,
        up: f64,
        shape: &Shape,
        dtype: DType,
    ) -> Result<Storage> {
        match self {
            Device::Cpu => {
                let storage = CpuDevice.rand_uniform(shape, dtype, lo, up)?;
                Ok(Storage::Cpu(storage))
            }
            Device::Cuda(device) => {
                // TODO: Remove the special case if we start supporting generating f16/bf16 directly.
                if dtype == DType::F16 || dtype == DType::BF16 {
                    let storage = device.rand_uniform(shape, DType::F32, lo, up)?;
                    Storage::Cuda(storage).to_dtype(&crate::Layout::contiguous(shape), dtype)
                } else {
                    let storage = device.rand_uniform(shape, dtype, lo, up)?;
                    Ok(Storage::Cuda(storage))
                }
            }
            Device::Metal(device) => {
                let storage = device.rand_uniform(shape, dtype, lo, up)?;
                Ok(Storage::Metal(storage))
            }
            Device::Rocm(device) => {
                let storage = device.rand_uniform(shape, dtype, lo, up)?;
                Ok(Storage::Rocm(storage))
            }
            Device::OpenCl(device) => {
                let storage = device.rand_uniform(shape, dtype, lo, up)?;
                Ok(Storage::OpenCl(storage))
            }
            Device::Vulkan(device) => {
                let storage = device.rand_uniform(shape, dtype, lo, up)?;
                Ok(Storage::Vulkan(storage))
            }
        }
    }

    pub(crate) fn rand_uniform<T: crate::FloatDType>(
        &self,
        lo: T,
        up: T,
        shape: &Shape,
    ) -> Result<Storage> {
        self.rand_uniform_f64(lo.to_f64(), up.to_f64(), shape, T::DTYPE)
    }

    pub(crate) fn rand_normal_f64(
        &self,
        mean: f64,
        std: f64,
        shape: &Shape,
        dtype: DType,
    ) -> Result<Storage> {
        match self {
            Device::Cpu => {
                let storage = CpuDevice.rand_normal(shape, dtype, mean, std)?;
                Ok(Storage::Cpu(storage))
            }
            Device::Cuda(device) => {
                // TODO: Remove the special case if we start supporting generating f16/bf16 directly.
                if dtype == DType::F16 || dtype == DType::BF16 {
                    let storage = device.rand_normal(shape, DType::F32, mean, std)?;
                    Storage::Cuda(storage).to_dtype(&crate::Layout::contiguous(shape), dtype)
                } else {
                    let storage = device.rand_normal(shape, dtype, mean, std)?;
                    Ok(Storage::Cuda(storage))
                }
            }
            Device::Metal(device) => {
                let storage = device.rand_normal(shape, dtype, mean, std)?;
                Ok(Storage::Metal(storage))
            }
            Device::Rocm(device) => {
                let storage = device.rand_normal(shape, dtype, mean, std)?;
                Ok(Storage::Rocm(storage))
            }
            Device::OpenCl(device) => {
                let storage = device.rand_normal(shape, dtype, mean, std)?;
                Ok(Storage::OpenCl(storage))
            }
            Device::Vulkan(device) => {
                let storage = device.rand_normal(shape, dtype, mean, std)?;
                Ok(Storage::Vulkan(storage))
            }
        }
    }

    pub(crate) fn rand_normal<T: crate::FloatDType>(
        &self,
        mean: T,
        std: T,
        shape: &Shape,
    ) -> Result<Storage> {
        self.rand_normal_f64(mean.to_f64(), std.to_f64(), shape, T::DTYPE)
    }

    pub(crate) fn zeros(&self, shape: &Shape, dtype: DType) -> Result<Storage> {
        match self {
            Device::Cpu => {
                let storage = CpuDevice.zeros_impl(shape, dtype)?;
                Ok(Storage::Cpu(storage))
            }
            Device::Cuda(device) => {
                let storage = device.zeros_impl(shape, dtype)?;
                Ok(Storage::Cuda(storage))
            }
            Device::Metal(device) => {
                let storage = device.zeros_impl(shape, dtype)?;
                Ok(Storage::Metal(storage))
            }
            Device::Rocm(device) => {
                let storage = device.zeros_impl(shape, dtype)?;
                Ok(Storage::Rocm(storage))
            }
            Device::OpenCl(device) => {
                let storage = device.zeros_impl(shape, dtype)?;
                Ok(Storage::OpenCl(storage))
            }
            Device::Vulkan(device) => {
                let storage = device.zeros_impl(shape, dtype)?;
                Ok(Storage::Vulkan(storage))
            }
        }
    }

    pub(crate) unsafe fn alloc_uninit(&self, shape: &Shape, dtype: DType) -> Result<Storage> {
        match self {
            Device::Cpu => {
                let storage = CpuDevice.alloc_uninit(shape, dtype)?;
                Ok(Storage::Cpu(storage))
            }
            Device::Cuda(device) => {
                let storage = device.alloc_uninit(shape, dtype)?;
                Ok(Storage::Cuda(storage))
            }
            Device::Metal(device) => {
                let storage = device.alloc_uninit(shape, dtype)?;
                Ok(Storage::Metal(storage))
            }
            Device::Rocm(device) => {
                let storage = device.alloc_uninit(shape, dtype)?;
                Ok(Storage::Rocm(storage))
            }
            Device::OpenCl(device) => {
                let storage = device.alloc_uninit(shape, dtype)?;
                Ok(Storage::OpenCl(storage))
            }
            Device::Vulkan(device) => {
                let storage = device.alloc_uninit(shape, dtype)?;
                Ok(Storage::Vulkan(storage))
            }
        }
    }

    pub(crate) fn storage_from_slice<D: WithDType>(&self, data: &[D]) -> Result<Storage> {
        match self {
            Device::Cpu => Ok(Storage::Cpu(data.to_cpu_storage())),
            Device::Cuda(device) => {
                let storage = device.storage_from_slice(data)?;
                Ok(Storage::Cuda(storage))
            }
            Device::Metal(device) => {
                let storage = device.storage_from_slice(data)?;
                Ok(Storage::Metal(storage))
            }
            Device::Rocm(device) => {
                let storage = device.storage_from_slice(data)?;
                Ok(Storage::Rocm(storage))
            }
            Device::OpenCl(device) => {
                let storage = device.storage_from_slice(data)?;
                Ok(Storage::OpenCl(storage))
            }
            Device::Vulkan(device) => {
                let storage = device.storage_from_slice(data)?;
                Ok(Storage::Vulkan(storage))
            }
        }
    }

    pub(crate) fn storage<A: NdArray>(&self, array: A) -> Result<Storage> {
        match self {
            Device::Cpu => Ok(Storage::Cpu(array.to_cpu_storage())),
            Device::Cuda(device) => {
                let storage = array.to_cpu_storage();
                let storage = device.storage_from_cpu_storage_owned(storage)?;
                Ok(Storage::Cuda(storage))
            }
            Device::Metal(device) => {
                let storage = array.to_cpu_storage();
                let storage = device.storage_from_cpu_storage_owned(storage)?;
                Ok(Storage::Metal(storage))
            }
            Device::Rocm(device) => {
                let storage = array.to_cpu_storage();
                let storage = device.storage_from_cpu_storage_owned(storage)?;
                Ok(Storage::Rocm(storage))
            }
            Device::OpenCl(device) => {
                let storage = array.to_cpu_storage();
                let storage = device.storage_from_cpu_storage_owned(storage)?;
                Ok(Storage::OpenCl(storage))
            }
            Device::Vulkan(device) => {
                let storage = array.to_cpu_storage();
                let storage = device.storage_from_cpu_storage_owned(storage)?;
                Ok(Storage::Vulkan(storage))
            }
        }
    }

    pub(crate) fn storage_owned<S: WithDType>(&self, data: Vec<S>) -> Result<Storage> {
        match self {
            Device::Cpu => Ok(Storage::Cpu(S::to_cpu_storage_owned(data))),
            Device::Cuda(device) => {
                let storage = S::to_cpu_storage_owned(data);
                let storage = device.storage_from_cpu_storage_owned(storage)?;
                Ok(Storage::Cuda(storage))
            }
            Device::Metal(device) => {
                let storage = S::to_cpu_storage_owned(data);
                let storage = device.storage_from_cpu_storage_owned(storage)?;
                Ok(Storage::Metal(storage))
            }
            Device::Rocm(device) => {
                let storage = S::to_cpu_storage_owned(data);
                let storage = device.storage_from_cpu_storage_owned(storage)?;
                Ok(Storage::Rocm(storage))
            }
            Device::OpenCl(device) => {
                let storage = S::to_cpu_storage_owned(data);
                let storage = device.storage_from_cpu_storage_owned(storage)?;
                Ok(Storage::OpenCl(storage))
            }
            Device::Vulkan(device) => {
                let storage = S::to_cpu_storage_owned(data);
                let storage = device.storage_from_cpu_storage_owned(storage)?;
                Ok(Storage::Vulkan(storage))
            }
        }
    }

    /// Waits for the work queued on the device's stream (on CUDA: the work of every thread, the
    /// shared device having one stream).
    pub fn synchronize(&self) -> Result<()> {
        match self {
            Self::Cpu => Ok(()),
            Self::Cuda(d) => d.synchronize(),
            Self::Metal(d) => d.synchronize(),
            Self::Rocm(d) => d.synchronize(),
            Self::OpenCl(d) => d.synchronize(),
            Self::Vulkan(d) => d.synchronize(),
        }
    }

    // ---------------------------------------------------------------------------------------
    // Device memory management. Backends without the notion return Ok / None / 0.
    // ---------------------------------------------------------------------------------------

    /// Waits for all the work queued on the device, from any thread and on any stream.
    ///
    /// CUDA: binds the context with a raw `cuCtxSetCurrent`, clears a stale deferred error and
    /// runs `cuCtxSynchronize`; ROCm: `hipDeviceSynchronize`; Vulkan: waits for the queue to idle.
    pub fn synchronize_all(&self) -> Result<()> {
        match self {
            Self::Cpu => Ok(()),
            Self::Cuda(d) => d.synchronize_all(),
            Self::Metal(d) => d.synchronize(),
            Self::Rocm(d) => d.synchronize_all(),
            Self::OpenCl(d) => d.synchronize(),
            Self::Vulkan(d) => d.synchronize(),
        }
    }

    /// Makes the device current on the calling thread (CUDA: raw `cuCtxSetCurrent`, which does
    /// not trip over cudarc's deferred errors; ROCm: `hipSetDevice`). No-op elsewhere.
    pub fn bind_to_thread(&self) -> Result<()> {
        match self {
            Self::Cuda(d) => d.bind_to_thread(),
            Self::Rocm(d) => d.bind_to_thread(),
            Self::Cpu | Self::Metal(_) | Self::OpenCl(_) | Self::Vulkan(_) => Ok(()),
        }
    }

    /// Takes the error that the backend recorded where it could not return it (CUDA: cudarc's
    /// deferred error state, filled by `Drop` impls). `None` when there is none, and on the other
    /// backends.
    pub fn take_deferred_error(&self) -> Option<String> {
        match self {
            Self::Cuda(d) => d.take_deferred_error(),
            Self::Cpu | Self::Metal(_) | Self::Rocm(_) | Self::OpenCl(_) | Self::Vulkan(_) => None,
        }
    }

    /// `(free, total)` device memory in bytes as reported by the driver, `None` on the CPU (and
    /// backends without a query). Memory reserved by a stream-ordered pool counts as used, see
    /// [`Self::effective_free_memory`].
    pub fn mem_info(&self) -> Result<Option<(usize, usize)>> {
        match self {
            Self::Cuda(d) => Ok(Some(d.mem_info()?)),
            Self::Rocm(d) => Ok(Some(d.mem_info()?)),
            Self::Vulkan(d) => Ok(Some(d.mem_info()?)),
            // Unified memory: the GPU budget is the device's recommended working set; what this
            // process has allocated on the device (buffers, heaps) counts as used.
            #[cfg(feature = "metal")]
            Self::Metal(d) => {
                let dev = d.metal_device();
                let total = dev.recommended_max_working_set_size();
                let used = dev.current_allocated_size();
                Ok(Some((total.saturating_sub(used), total)))
            }
            #[cfg(not(feature = "metal"))]
            Self::Metal(_) => Ok(None),
            Self::Cpu | Self::OpenCl(_) => Ok(None),
        }
    }

    /// Bytes reserved by the device's memory pool that no allocation uses (the pool reuses them
    /// without asking the driver). 0 when the backend has no such pool.
    pub fn pool_idle_bytes(&self) -> Result<usize> {
        match self {
            Self::Cuda(d) => d.pool_idle_bytes(),
            Self::Rocm(d) => d.pool_idle_bytes(),
            Self::Vulkan(d) => Ok(d.pooled_bytes()),
            Self::Cpu | Self::Metal(_) | Self::OpenCl(_) => Ok(0),
        }
    }

    /// Memory the process can allocate without waiting: free memory plus
    /// [`Self::pool_idle_bytes`]. `None` when [`Self::mem_info`] is `None`.
    pub fn effective_free_memory(&self) -> Result<Option<usize>> {
        match self.mem_info()? {
            None => Ok(None),
            Some((free, _)) => Ok(Some(free.saturating_add(self.pool_idle_bytes()?))),
        }
    }

    /// Waits for the device ([`Self::synchronize_all`]) and returns the pool memory above
    /// `keep_bytes` to the driver (CUDA `cuMemPoolTrimTo`, ROCm `hipMemPoolTrimTo`). Vulkan
    /// releases all its reusable buffers and scratch (`keep_bytes` is ignored).
    pub fn trim_memory_pool(&self, keep_bytes: usize) -> Result<()> {
        match self {
            Self::Cuda(d) => d.trim_memory_pool(keep_bytes),
            Self::Rocm(d) => d.trim_memory_pool_to(keep_bytes),
            Self::Vulkan(d) => {
                d.synchronize()?;
                d.trim_memory_pool()
            }
            Self::Cpu | Self::Metal(_) | Self::OpenCl(_) => Ok(()),
        }
    }

    /// Sets how much reserved memory the stream-ordered pool keeps when it releases memory at a
    /// synchronization point (`u64::MAX`: never release implicitly). CUDA and ROCm only.
    pub fn set_memory_pool_release_threshold(&self, bytes: u64) -> Result<()> {
        match self {
            Self::Cuda(d) => d.set_memory_pool_release_threshold(bytes),
            Self::Rocm(d) => d.set_memory_pool_release_threshold(bytes),
            Self::Cpu | Self::Metal(_) | Self::OpenCl(_) | Self::Vulkan(_) => Ok(()),
        }
    }

    /// Frees the scratch buffers the device keeps for quantized matmuls (they are reallocated on
    /// demand).
    pub fn release_workspaces(&self) -> Result<()> {
        match self {
            Self::Cuda(d) => d.release_workspaces(),
            Self::Rocm(d) => d.release_workspaces(),
            Self::Vulkan(d) => d.release_workspaces(),
            Self::Cpu | Self::Metal(_) | Self::OpenCl(_) => Ok(()),
        }
    }
}
