//! HIP code objects compiled by `build.rs` and embedded in the binary.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Module {
    Unary,
    Binary,
    Cast,
    Fill,
    Indexing,
    Reduce,
    Ternary,
    Nn,
    Quantized,
    Gemm,
    /// Fused attention (`flash_attn.hip`, `flash-attn` feature).
    FlashAttn,
    /// TurboQuant / microscaling quantization (`turbo_quant.hip`, `turbo-quant` feature).
    TurboQuant,
    /// Fused Gated DeltaNet (`delta_rule.hip`).
    DeltaRule,
    /// Fused decoder ops (`decoder_ops.hip`: ResidualRmsNorm, SiluMul, RopeKvWrite).
    DecoderOps,
    /// Fused lm_head tile argmax + CS guard (`lm_head_argmax.hip`).
    LmHeadArgmax,
    /// Single-source exact weight-only W8A16, MoE, Quantized Mode A lm_head, and NVFP4/NVFP8 (`w8a16.hip`).
    W8A16,
    /// Native GPU bitonic arg_sort_last_dim (`sort.hip`).
    Sort,
    /// Dedicated Vision Encoder fused ops (`vis_ops.hip`).
    VisOps,
    /// Stanza synthetic distillation NLP-NMS kernels (`nlp_nms_ops.hip`).
    NlpNmsOps,
    /// Ternary Bonsai Q2_0_G128 + signed Block-128 FWHT (`bonsai.hip`).
    Bonsai,
}

pub const UNARY: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/unary.co"));
pub const BINARY: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/binary.co"));
pub const CAST: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/cast.co"));
pub const FILL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fill.co"));
pub const INDEXING: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/indexing.co"));
pub const REDUCE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/reduce.co"));
pub const TERNARY: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ternary.co"));
pub const NN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nn.co"));
pub const QUANTIZED: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/quantized.co"));
pub const GEMM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemm.co"));
pub const FLASH_ATTN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/flash_attn.co"));
pub const TURBO_QUANT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/turbo_quant.co"));
pub const DELTA_RULE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/delta_rule.co"));
pub const DECODER_OPS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/decoder_ops.co"));
pub const LM_HEAD_ARGMAX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/lm_head_argmax.co"));
pub const W8A16: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/w8a16.co"));
pub const SORT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/sort.co"));
pub const VIS_OPS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vis_ops.co"));
pub const NLP_NMS_OPS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nlp_nms_ops.co"));
pub const BONSAI: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/bonsai.co"));

/// GPU architectures the embedded code objects were built for.
pub const COMPILED_ARCHS: &str = env!("CANDLE_ROCM_ARCHS");

/// ROCm track of the toolchain the kernels were built with: `legacy` (ROCm / HIP SDK 6.x - 7.2)
/// or `core` (ROCm Core SDK 10.x, HIP 7.10+).
pub const BUILD_TRACK: &str = env!("CANDLE_ROCM_TRACK");

/// HIP version of the toolchain the kernels were built with (`unknown` when not found).
pub const BUILD_HIP_VERSION: &str = env!("CANDLE_ROCM_BUILD_HIP_VERSION");

/// Whether the embedded kernels contain code for `arch` (processor name, e.g. `gfx1100`).
pub fn compiled_for(arch: &str) -> bool {
    let arch = arch.split(':').next().unwrap_or(arch);
    COMPILED_ARCHS.split(',').any(|a| a.trim() == arch)
}

impl Module {
    pub const ALL: [Module; 20] = [
        Module::Unary,
        Module::Binary,
        Module::Cast,
        Module::Fill,
        Module::Indexing,
        Module::Reduce,
        Module::Ternary,
        Module::Nn,
        Module::Quantized,
        Module::Gemm,
        Module::FlashAttn,
        Module::TurboQuant,
        Module::DeltaRule,
        Module::DecoderOps,
        Module::LmHeadArgmax,
        Module::W8A16,
        Module::Sort,
        Module::VisOps,
        Module::NlpNmsOps,
        Module::Bonsai,
    ];

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            Module::Unary => "unary",
            Module::Binary => "binary",
            Module::Cast => "cast",
            Module::Fill => "fill",
            Module::Indexing => "indexing",
            Module::Reduce => "reduce",
            Module::Ternary => "ternary",
            Module::Nn => "nn",
            Module::Quantized => "quantized",
            Module::Gemm => "gemm",
            Module::FlashAttn => "flash_attn",
            Module::TurboQuant => "turbo_quant",
            Module::DeltaRule => "delta_rule",
            Module::DecoderOps => "decoder_ops",
            Module::LmHeadArgmax => "lm_head_argmax",
            Module::W8A16 => "w8a16",
            Module::Sort => "sort",
            Module::VisOps => "vis_ops",
            Module::NlpNmsOps => "nlp_nms_ops",
            Module::Bonsai => "bonsai",
        }
    }

    pub fn image(self) -> &'static [u8] {
        match self {
            Module::Unary => UNARY,
            Module::Binary => BINARY,
            Module::Cast => CAST,
            Module::Fill => FILL,
            Module::Indexing => INDEXING,
            Module::Reduce => REDUCE,
            Module::Ternary => TERNARY,
            Module::Nn => NN,
            Module::Quantized => QUANTIZED,
            Module::Gemm => GEMM,
            Module::FlashAttn => FLASH_ATTN,
            Module::TurboQuant => TURBO_QUANT,
            Module::DeltaRule => DELTA_RULE,
            Module::DecoderOps => DECODER_OPS,
            Module::LmHeadArgmax => LM_HEAD_ARGMAX,
            Module::W8A16 => W8A16,
            Module::Sort => SORT,
            Module::VisOps => VIS_OPS,
            Module::NlpNmsOps => NLP_NMS_OPS,
            Module::Bonsai => BONSAI,
        }
    }
}
