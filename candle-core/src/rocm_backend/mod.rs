//! ROCm / HIP backend for AMD GPUs.
//!
//! Kernels are written in HIP (see `kernels/*.hip`), compiled by `build.rs` with `hipcc`
//! and embedded in the binary. Matrix multiplications go through rocBLAS.
mod accel;
mod decoder_ops;
mod delta_rule;
mod device;
pub mod kernels;
mod lm_head;
mod nlp_nms;
pub mod offload;
mod storage;
pub mod utils;
mod vis_ops;

pub(crate) use device::{GemmCall, GemmOutcome};
pub use device::{GemmBackend, RocmDevice, RocmRuntimeInfo};
pub use hip_runtime;
pub use hip_sys;
pub(crate) use storage::record_cpu_fallback;
pub use storage::{cpu_fallback_count, RocmStorage, RopeKind};

#[derive(Debug, Clone)]
pub enum RocmError {
    Hip(hip_runtime::error::HipError),
    Message(String),
    UnsupportedDtype {
        dtype: crate::DType,
        op: &'static str,
    },
}

impl std::fmt::Display for RocmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Hip(e) => write!(f, "{e}"),
            Self::Message(m) => write!(f, "{m}"),
            Self::UnsupportedDtype { dtype, op } => {
                write!(f, "{op} is not supported for {dtype:?} on the ROCm backend")
            }
        }
    }
}

impl std::error::Error for RocmError {}

impl From<hip_runtime::error::HipError> for RocmError {
    fn from(e: hip_runtime::error::HipError) -> Self {
        Self::Hip(e)
    }
}

impl From<RocmError> for crate::Error {
    fn from(e: RocmError) -> Self {
        crate::Error::Rocm(Box::new(e)).bt()
    }
}

pub trait WrapErr<O> {
    fn w(self) -> crate::Result<O>;
}

impl<O, E: Into<RocmError>> WrapErr<O> for std::result::Result<O, E> {
    fn w(self) -> crate::Result<O> {
        self.map_err(|e| crate::Error::Rocm(Box::new(e.into())).bt())
    }
}

/// Number of ROCm devices visible to the HIP runtime (0 when no AMD GPU or driver is present).
pub fn device_count() -> usize {
    hip_runtime::device::HipDevice::device_count().unwrap_or(0)
}

/// `(free, total)` memory in bytes of the device `ordinal`, without creating a candle device.
pub fn mem_info(ordinal: usize) -> crate::Result<(usize, usize)> {
    let dev = hip_runtime::device::HipDevice::new(ordinal).w()?;
    dev.mem_info().w()
}

/// Marketing name of the device `ordinal`.
pub fn device_name(ordinal: usize) -> crate::Result<String> {
    let dev = hip_runtime::device::HipDevice::new(ordinal).w()?;
    dev.name().w()
}

/// GPU target (e.g. `gfx1100`) of the device `ordinal`, without creating a candle device.
pub fn device_arch(ordinal: usize) -> crate::Result<String> {
    let dev = hip_runtime::device::HipDevice::new(ordinal).w()?;
    Ok(dev.arch().w()?.name)
}

/// Version of the loaded HIP runtime (`7.2.x` for ROCm 7.2, `7.16.0` for ROCm 10.1).
pub fn hip_version() -> crate::Result<hip_runtime::track::HipVersion> {
    hip_runtime::device::runtime_hip_version().w()
}

/// HIP runtime, GPU target, kernel targets and GEMM implementation of the device `ordinal`.
pub fn runtime_info(ordinal: usize) -> crate::Result<RocmRuntimeInfo> {
    use crate::backend::BackendDevice;
    Ok(RocmDevice::new(ordinal)?.runtime_info())
}
