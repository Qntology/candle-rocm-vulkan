//! Per architecture choices: FlashAttention tier and low precision formats.
//!
//! | GPU | FA tier | native low precision | FP4 class | FP8 class |
//! | --- | --- | --- | --- | --- |
//! | NVIDIA sm < 8.0 (Volta, Turing) | V1 | - | NVFP4 (emulated) | FP8 (emulated) |
//! | NVIDIA sm 8.0 - 8.7 (Ampere) | V2 | - | NVFP4 (emulated) | FP8 (emulated) |
//! | NVIDIA sm 8.9 (Ada) | V2 | FP8 | NVFP4 (emulated) | FP8 |
//! | NVIDIA sm 9.x (Hopper) | V3 | FP8 | NVFP4 (emulated) | FP8 |
//! | NVIDIA sm 10.x / 11.x (Blackwell DC, Thor) | V3 | FP8, NVFP4, MXFP4/6/8 | NVFP4 | MXFP8 |
//! | NVIDIA sm 12.x (Blackwell RTX) | V3 | FP8, NVFP4, MXFP4/6/8 | NVFP4 | MXFP8 |
//! | AMD gfx950 (MI350) | V3 | FP8, MXFP4/6/8 | MXFP4 | MXFP8 |
//! | AMD gfx940-942 (MI300) | V3 | FP8 (FNUZ) | MXFP4 (emulated) | FP8 |
//! | AMD gfx1200/1201 (RDNA4) | V3 | FP8 | MXFP4 (emulated) | FP8 |
//! | AMD gfx90a (MI200), gfx11xx (RDNA3/3.5), gfx103x (RDNA2) | V2 | - | MXFP4 (emulated) | FP8 (emulated) |
//! | AMD gfx908, gfx101x (RDNA1), older | V1 | - | MXFP4 (emulated) | FP8 (emulated) |
//! | Vulkan | V2 if 32 KiB+ shared memory, else V1 | - | MXFP4 (emulated) | FP8 (emulated) |
//!
//! FA tiers follow Dao-AILab: FA2 needs Ampere+ (and on ROCm CDNA2+/RDNA3+, the targets of its
//! composable-kernel backend), FA3 is the Hopper generation; the FP8-capable AMD and Blackwell
//! data-center parts get the V3 tier (larger tiles + FP8 K/V). "emulated" means the format is
//! decoded in software by the kernels; on GPUs with native support the same data can also be
//! fed to the vendor block-scaled GEMM libraries.
//!
//! The automatic TurboQuant format picks the native FP4/FP8 format when the GPU has one for the
//! requested width, and TurboQuant codebooks otherwise (lower error at the same size when
//! everything is decoded in software anyway).

use super::config::{FlashAttnVersion, TurboQuantOptions};
use super::formats::QuantFormat;

/// Accelerator family of a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccelBackend {
    Cpu,
    Cuda,
    Rocm,
    Vulkan,
    Other,
}

/// NVIDIA GPU architecture generation derived from CUDA compute capability (`major.minor`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NvidiaGen {
    /// NVIDIA Blackwell (`sm_100` / `sm_110` / `sm_120+`, `cc >= 100`).
    Blackwell,
    /// NVIDIA Hopper (`sm_90`, `90 <= cc < 100`).
    Hopper,
    /// NVIDIA Ada Lovelace (`sm_89`, `89 <= cc < 90`).
    Ada,
    /// NVIDIA Ampere (`sm_80` / `sm_86` / `sm_87`, `80 <= cc < 89`).
    Ampere,
    /// NVIDIA Volta / Turing (`sm_70` / `sm_75`, `70 <= cc < 80`).
    Turing,
    /// Pre-Volta (`cc < 70`).
    PreTuring,
}

impl NvidiaGen {
    /// Classifies a CUDA compute capability `(major, minor)` into [`NvidiaGen`].
    pub const fn from_cc(major: u32, minor: u32) -> Self {
        let cc = major * 10 + minor;
        if cc >= 100 {
            Self::Blackwell
        } else if cc >= 90 {
            Self::Hopper
        } else if cc >= 89 {
            Self::Ada
        } else if cc >= 80 {
            Self::Ampere
        } else if cc >= 70 {
            Self::Turing
        } else {
            Self::PreTuring
        }
    }

    /// Canonical lowercase tier identifier used in active manifests and env overrides.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Blackwell => "blackwell",
            Self::Hopper => "hopper",
            Self::Ada => "ada",
            Self::Ampere => "ampere",
            Self::Turing => "turing",
            Self::PreTuring => "pre-turing",
        }
    }

    /// Parses a tier string (`"blackwell"`, `"hopper"`, `"ada"`, `"ampere"`, `"turing"`, `"pre-turing"`).
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "blackwell" => Some(Self::Blackwell),
            "hopper" => Some(Self::Hopper),
            "ada" | "ada_lovelace" | "ada-lovelace" => Some(Self::Ada),
            "ampere" => Some(Self::Ampere),
            "turing" | "volta" => Some(Self::Turing),
            "pre-turing" | "pascal" => Some(Self::PreTuring),
            _ => None,
        }
    }
}

impl std::fmt::Display for NvidiaGen {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// What a device supports and which variants the automatic choices use.
#[derive(Debug, Clone, PartialEq)]
pub struct AccelProfile {
    pub backend: AccelBackend,
    /// `sm_90`, `gfx942`, `vulkan:<device name>`, `cpu`.
    pub arch: String,
    /// FlashAttention tier picked when no version is forced.
    pub flash_attn_version: FlashAttnVersion,
    /// Native FP8 (e4m3) math.
    pub native_fp8: bool,
    /// Native FP4 (e2m1) math.
    pub native_fp4: bool,
    /// Native OCP microscaling (MX) block-scaled math.
    pub native_mx: bool,
    /// Format of the 4-bit class.
    pub fp4_format: QuantFormat,
    /// Format of the 8-bit class.
    pub fp8_format: QuantFormat,
    /// Shared memory available to one workgroup, in bytes.
    pub max_shared_mem: usize,
    /// Compute units / SMs (used by the split-KV heuristic).
    pub compute_units: usize,
}

impl AccelProfile {
    /// Profile of an NVIDIA GPU with compute capability `major.minor`.
    pub fn cuda(major: u32, minor: u32, max_shared_mem: usize, compute_units: usize) -> Self {
        let cc = major * 10 + minor;
        let version = if cc < 80 {
            FlashAttnVersion::V1
        } else if cc >= 90 && max_shared_mem >= 128 * 1024 {
            // Hopper (sm_90, 227 KiB) and Blackwell DC/Thor (sm_100/110, 227 KiB) fit multiple
            // 48.5-56.4 KiB V3 tiles per SM. GPUs with ~99 KiB/SM (Ada sm_89, Blackwell RTX
            // sm_120) stay on V2 (26.2 KiB d=128 tile, 3 blocks/SM) unless V3 is explicitly
            // forced via config/benchmark.
            FlashAttnVersion::V3
        } else {
            FlashAttnVersion::V2
        };
        let native_fp8 = cc >= 89;
        let blackwell = cc >= 100;
        Self {
            backend: AccelBackend::Cuda,
            arch: format!("sm_{cc}"),
            flash_attn_version: version,
            native_fp8,
            native_fp4: blackwell,
            native_mx: blackwell,
            fp4_format: QuantFormat::Nvfp4,
            fp8_format: if blackwell {
                QuantFormat::Mxfp8
            } else {
                QuantFormat::Fp8
            },
            max_shared_mem,
            compute_units,
        }
    }

    /// Profile of an AMD GPU (`gfx` processor name, target features ignored).
    pub fn rocm(arch: &str, compute_units: usize) -> Self {
        let name = arch
            .split(':')
            .next()
            .unwrap_or(arch)
            .trim()
            .to_ascii_lowercase();
        let (version, fp8, mx) = match name.as_str() {
            "gfx950" => (FlashAttnVersion::V3, true, true),
            "gfx940" | "gfx941" | "gfx942" => (FlashAttnVersion::V3, true, false),
            n if n.starts_with("gfx12") => (FlashAttnVersion::V3, true, false),
            "gfx90a" => (FlashAttnVersion::V2, false, false),
            n if n.starts_with("gfx11") => (FlashAttnVersion::V2, false, false),
            // RDNA2: the V2 tiles fit the 64 KiB LDS and run prefill 2.0-2.5x faster than the V1
            // row kernel on an RX 6600 (gfx1032, l = 2048). V3 is slower there (its 50-58 KB of LDS
            // limits occupancy). Decode keeps the row kernels either way.
            n if n.starts_with("gfx103") => (FlashAttnVersion::V2, false, false),
            _ => (FlashAttnVersion::V1, false, false),
        };
        Self {
            backend: AccelBackend::Rocm,
            arch: name,
            flash_attn_version: version,
            native_fp8: fp8,
            native_fp4: mx,
            native_mx: mx,
            fp4_format: QuantFormat::Mxfp4,
            fp8_format: if mx {
                QuantFormat::Mxfp8
            } else {
                QuantFormat::Fp8
            },
            // 64 KiB of LDS per workgroup on every GCN / CDNA / RDNA generation
            max_shared_mem: 64 * 1024,
            compute_units,
        }
    }

    /// Profile of a Vulkan device (promotes modern >= 64 KiB shared-memory GPUs to V3).
    pub fn vulkan(name: &str, max_shared_mem: usize, max_invocations: usize) -> Self {
        Self::vulkan_with_caps(
            name,
            max_shared_mem,
            max_invocations,
            max_shared_mem >= 64 * 1024 && max_invocations >= 256,
            16,
        )
    }

    /// Profile of a Vulkan device with probed subgroup & compute-unit capabilities.
    pub fn vulkan_with_caps(
        name: &str,
        max_shared_mem: usize,
        max_invocations: usize,
        subgroup_arithmetic: bool,
        compute_units: usize,
    ) -> Self {
        let version =
            if max_shared_mem >= 64 * 1024 && max_invocations >= 256 && subgroup_arithmetic {
                FlashAttnVersion::V3
            } else if max_shared_mem >= 32 * 1024 && max_invocations >= 128 {
                FlashAttnVersion::V2
            } else {
                FlashAttnVersion::V1
            };
        Self {
            backend: AccelBackend::Vulkan,
            arch: format!("vulkan:{name}"),
            flash_attn_version: version,
            native_fp8: false,
            native_fp4: false,
            native_mx: false,
            fp4_format: QuantFormat::Mxfp4,
            fp8_format: QuantFormat::Fp8,
            max_shared_mem,
            compute_units: compute_units.max(1),
        }
    }

    pub fn cpu() -> Self {
        Self {
            backend: AccelBackend::Cpu,
            arch: "cpu".into(),
            flash_attn_version: FlashAttnVersion::V2,
            native_fp8: false,
            native_fp4: false,
            native_mx: false,
            fp4_format: QuantFormat::Mxfp4,
            fp8_format: QuantFormat::Fp8,
            max_shared_mem: usize::MAX,
            compute_units: num_cpus::get(),
        }
    }

    pub fn other(name: &str) -> Self {
        Self {
            backend: AccelBackend::Other,
            arch: name.into(),
            ..Self::cpu()
        }
    }

    /// The automatic format for `bits` per element: native FP4 / FP8 when the GPU has it, else
    /// TurboQuant codebooks up to 5 bits and FP8 above.
    pub fn auto_format(&self, bits: u8, keys: bool, qjl: bool) -> QuantFormat {
        if bits >= 6 {
            return self.fp8_format;
        }
        if bits == 4 && self.native_fp4 {
            return self.fp4_format;
        }
        if keys && qjl && bits >= 2 {
            QuantFormat::TurboProd { bits: bits.min(5) }
        } else {
            QuantFormat::TurboMse { bits: bits.min(4) }
        }
    }

    /// Resolved key and value formats for a set of TurboQuant options.
    pub fn turbo_formats(&self, o: &TurboQuantOptions) -> (QuantFormat, QuantFormat) {
        let resolve = |f: Option<QuantFormat>, bits: u8, keys: bool| -> QuantFormat {
            let f = f.unwrap_or_else(|| self.auto_format(bits, keys, o.qjl));
            let f = f.with_default_bits(bits);
            match f {
                // QJL off: the prod format degrades to the MSE codebook of the same width
                QuantFormat::TurboProd { bits } if !o.qjl || !keys => {
                    QuantFormat::TurboMse { bits: bits.min(4) }
                }
                f => f,
            }
        };
        (
            resolve(o.key_format, o.key_bits, true),
            resolve(o.value_format, o.value_bits, false),
        )
    }

    /// If `self` is a CUDA GPU (`sm_<cc>`), returns its [`NvidiaGen`] classification.
    pub fn nvidia_gen(&self) -> Option<NvidiaGen> {
        if self.backend != AccelBackend::Cuda {
            return None;
        }
        let cc: u32 = self.arch.strip_prefix("sm_")?.parse().ok()?;
        Some(NvidiaGen::from_cc(cc / 10, cc % 10))
    }
}

impl std::fmt::Display for AccelProfile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} (flash-attn {}, fp8 {}, fp4 {}, mx {}, 4-bit {}, 8-bit {})",
            self.arch,
            self.flash_attn_version,
            self.native_fp8,
            self.native_fp4,
            self.native_mx,
            self.fp4_format,
            self.fp8_format
        )
    }
}

/// Profile of a device.
pub fn profile(device: &crate::Device) -> AccelProfile {
    match device {
        crate::Device::Cpu => AccelProfile::cpu(),
        #[cfg(feature = "cuda")]
        crate::Device::Cuda(d) => d.accel_profile(),
        #[cfg(feature = "rocm")]
        crate::Device::Rocm(d) => d.accel_profile(),
        #[cfg(feature = "vulkan")]
        crate::Device::Vulkan(d) => d.accel_profile(),
        #[allow(unreachable_patterns)]
        _ => AccelProfile::other("unsupported"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_tables() {
        assert_eq!(
            AccelProfile::cuda(7, 5, 64 << 10, 40).flash_attn_version,
            FlashAttnVersion::V1
        );
        assert_eq!(
            AccelProfile::cuda(8, 6, 99 << 10, 80).flash_attn_version,
            FlashAttnVersion::V2
        );
        let h100 = AccelProfile::cuda(9, 0, 227 << 10, 132);
        assert_eq!(h100.flash_attn_version, FlashAttnVersion::V3);
        assert!(h100.native_fp8 && !h100.native_fp4);
        let b200 = AccelProfile::cuda(10, 0, 227 << 10, 148);
        assert_eq!(b200.auto_format(4, false, true), QuantFormat::Nvfp4);
        assert_eq!(b200.auto_format(8, false, true), QuantFormat::Mxfp8);
        assert_eq!(
            AccelProfile::cuda(12, 0, 99 << 10, 84).flash_attn_version,
            FlashAttnVersion::V2
        );
        assert_eq!(
            AccelProfile::cuda(12, 0, 227 << 10, 84).flash_attn_version,
            FlashAttnVersion::V3
        );

        let mi355 = AccelProfile::rocm("gfx950", 256);
        assert_eq!(mi355.auto_format(4, true, true), QuantFormat::Mxfp4);
        assert_eq!(mi355.flash_attn_version, FlashAttnVersion::V3);
        let mi300 = AccelProfile::rocm("gfx942:sramecc+:xnack-", 304);
        assert_eq!(mi300.arch, "gfx942");
        assert_eq!(mi300.auto_format(8, true, true), QuantFormat::Fp8);
        assert_eq!(
            mi300.auto_format(4, true, true),
            QuantFormat::TurboProd { bits: 4 }
        );
        assert_eq!(
            AccelProfile::rocm("gfx1100", 48).flash_attn_version,
            FlashAttnVersion::V2
        );
        assert_eq!(
            AccelProfile::rocm("gfx1030", 40).flash_attn_version,
            FlashAttnVersion::V2
        );
        assert_eq!(
            AccelProfile::rocm("gfx1010", 40).flash_attn_version,
            FlashAttnVersion::V1
        );
        assert_eq!(
            AccelProfile::rocm("gfx1201", 64).flash_attn_version,
            FlashAttnVersion::V3
        );

        assert_eq!(
            AccelProfile::vulkan("x", 16 << 10, 1024).flash_attn_version,
            FlashAttnVersion::V1
        );
    }

    #[test]
    fn turbo_resolution() {
        let p = AccelProfile::rocm("gfx1100", 48);
        let o = TurboQuantOptions::default();
        assert_eq!(
            p.turbo_formats(&o),
            (
                QuantFormat::TurboMse { bits: 4 },
                QuantFormat::TurboMse { bits: 4 }
            )
        );
        let o = TurboQuantOptions {
            qjl: true,
            ..Default::default()
        };
        assert_eq!(
            p.turbo_formats(&o),
            (
                QuantFormat::TurboProd { bits: 4 },
                QuantFormat::TurboMse { bits: 4 }
            )
        );
        let o = TurboQuantOptions {
            qjl: false,
            key_bits: 3,
            ..Default::default()
        };
        assert_eq!(p.turbo_formats(&o).0, QuantFormat::TurboMse { bits: 3 });
        let o = TurboQuantOptions {
            key_format: Some(QuantFormat::Nvfp4),
            value_format: Some(QuantFormat::TurboProd { bits: 3 }),
            ..Default::default()
        };
        // values never use the QJL stage
        assert_eq!(
            p.turbo_formats(&o),
            (QuantFormat::Nvfp4, QuantFormat::TurboMse { bits: 3 })
        );
        assert_eq!(NvidiaGen::from_cc(12, 0), NvidiaGen::Blackwell);
        assert_eq!(NvidiaGen::from_cc(10, 0), NvidiaGen::Blackwell);
        assert_eq!(NvidiaGen::from_cc(9, 0), NvidiaGen::Hopper);
        assert_eq!(NvidiaGen::from_cc(8, 9), NvidiaGen::Ada);
        assert_eq!(NvidiaGen::from_cc(8, 6), NvidiaGen::Ampere);
        assert_eq!(NvidiaGen::from_cc(7, 5), NvidiaGen::Turing);
        assert_eq!(
            AccelProfile::cuda(8, 6, 99 << 10, 80).nvidia_gen(),
            Some(NvidiaGen::Ampere)
        );
    }
}
